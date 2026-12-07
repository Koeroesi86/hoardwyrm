"""Token windows from the shards written by scripts/data-tokenize.py.

Sampling is stateless: a training window is a pure function of (seed, step, row), so resuming a run needs only the step number.
A window starts at a document start (or, inside a document longer than the window, at a random point with the language tag
put back in front) and runs on into the following documents of the same shard.

docsShare draws that share of the training windows from the documents of scripts/data-docs.py (documentation and coding
fundamentals), marked in <shard>.docs.npy. Those windows can still run on into the code that follows a short document.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Shard:
    tokens: np.ndarray  # memory-mapped uint16
    starts: np.ndarray  # starts of the candidate documents
    ends: np.ndarray  # ends of the candidate documents
    cumulative: np.ndarray  # running token count over the candidate documents


def docsMarks(path: Path) -> np.ndarray:
    """One bool per document of a shard: True for a document from scripts/data-docs.py."""
    marks = path.with_suffix(".docs.npy")
    if not marks.exists():
        raise ValueError(f"{marks} is missing: rebuild the shards with scripts/data-tokenize.py to sample documentation separately")
    return np.load(marks)


def openShard(path: Path, minDocTokens: int, seqLen: int, docsOnly: bool = False) -> Shard | None:
    """One .bin file with its index; None when it cannot give a window (too short, or no document long enough)."""
    if path.stat().st_size // 2 < seqLen + 1:
        return None
    offsets = np.load(path.with_suffix(".idx.npy"))
    lengths = np.diff(offsets)
    keep = lengths >= minDocTokens
    keep = keep & docsMarks(path) if docsOnly else keep
    if not keep.any():
        return None
    return Shard(np.memmap(path, dtype=np.uint16, mode="r"), offsets[:-1][keep], offsets[1:][keep], np.cumsum(lengths[keep]))


class LanguageStream:
    """The documents of one language and split, addressed by a position counted over their tokens."""

    def __init__(self, directory: Path, split: str, seqLen: int, minDocTokens: int = 0, docsOnly: bool = False):
        opened = (openShard(path, minDocTokens, seqLen, docsOnly) for path in sorted(directory.glob(f"{split}-*.bin")))
        self.shards = [shard for shard in opened if shard]
        if not self.shards:
            raise ValueError(f"no {split} shard in {directory} can give a window of {seqLen} tokens (minDocTokens={minDocTokens}, docsOnly={docsOnly})")
        self.seqLen = seqLen
        self.cumulative = np.cumsum([shard.cumulative[-1] for shard in self.shards])
        self.size = int(self.cumulative[-1])

    def window(self, position: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """seqLen + 1 tokens for the document holding this position. Without rng a long document is read from its start."""
        number = int(np.searchsorted(self.cumulative, position, side="right"))
        shard = self.shards[number]
        local = position - (int(self.cumulative[number - 1]) if number else 0)
        document = int(np.searchsorted(shard.cumulative, local, side="right"))
        start, end = int(shard.starts[document]), int(shard.ends[document])
        length = self.seqLen + 1
        offset = int(rng.integers(0, end - start - length + 1)) if rng and end - start > length else 0
        first = min(start + offset, shard.tokens.size - length)
        tokens = shard.tokens[first : first + length].astype(np.int64)
        if offset:
            tokens[0] = shard.tokens[start]  # the language tag of the document we jumped into
        return tokens


class TrainSampler:
    def __init__(self, root: Path, weights: dict[str, float], seqLen: int, seed: int = 0, minDocTokens: int = 0, docsShare: float = 0.0):
        self.languages = sorted(weights)
        self.probabilities = np.array([weights[name] for name in self.languages], dtype=np.float64)
        self.probabilities /= self.probabilities.sum()
        self.streams = {name: LanguageStream(root / name, "train", seqLen, minDocTokens) for name in self.languages}
        self.docStreams = {name: LanguageStream(root / name, "train", seqLen, minDocTokens, True) for name in self.languages} if docsShare else {}
        self.docsShare = docsShare
        self.seed = seed

    def languageAt(self, block: int) -> str:
        """One language for a whole block of steps (a mixture holds one expert on the GPU at a time)."""
        rng = np.random.default_rng([self.seed, block, 7919, 1])
        return self.languages[int(rng.choice(len(self.languages), p=self.probabilities))]

    def sample(self, step: int, row: int = 0, language: str | None = None) -> tuple[str, np.ndarray]:
        rng = np.random.default_rng([self.seed, step, row])
        language = language or self.languages[int(rng.choice(len(self.languages), p=self.probabilities))]
        # no draw when the share is 0, so those windows are the same as without the option
        fromDocs = self.docsShare > 0 and rng.random() < self.docsShare
        stream = (self.docStreams if fromDocs else self.streams)[language]
        return language, stream.window(int(rng.integers(0, stream.size)), rng)


def evalWindows(stream: LanguageStream, count: int) -> list[np.ndarray]:
    """The same windows on every call: positions evenly spaced over the eval documents."""
    return [stream.window(int((index + 0.5) * stream.size / count)) for index in range(count)]
