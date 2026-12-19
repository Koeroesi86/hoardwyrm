"""Token windows from the shards written by scripts/data-tokenize.py.

Sampling is stateless: a training window is a pure function of (seed, step, row), so resuming a run needs only the step number.
A window starts at a document start (or, inside a document longer than the window, at a random point with the language tag
put back in front) and runs on into the following documents of the same shard.

docsShare draws that share of the training windows from the documents of scripts/data-docs.py (documentation and coding
fundamentals), marked in <shard>.docs.npy. qualityShare does the same for documents of well-kept repositories: QUALITY_MIN_STARS
stars or more and at least one test file, from <shard>.signals.npy. Both default to 0.
Windows from either pool can still run on into whatever follows a short document.
retrievalShare passes that share of the windows through `plant` (hoardwyrm/retrieval.py), which puts far-back retrieval
exercises into them. Its draws are separate, so the text of every window stays the one a run without exercises reads.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import accumulate
from pathlib import Path

import numpy as np

SIGNALS = np.dtype([("stars", np.int64), ("tests", bool), ("linked", bool)])  # per document, written by data-tokenize.py
QUALITY_MIN_STARS = 10  # a guess; changing it or qualityMarks changes the windows of a run with a quality share
PLANT_DRAW = 104_729  # keeps the random numbers of planting apart from those that pick the window


@dataclass(frozen=True)
class Shard:
    tokens: np.ndarray  # memory-mapped uint16
    starts: np.ndarray  # starts of the candidate documents
    ends: np.ndarray  # ends of the candidate documents
    cumulative: np.ndarray  # running token count over the candidate documents


def loadMarks(path: Path, suffix: str) -> np.ndarray:
    """A per-document array stored next to a shard."""
    marks = path.with_suffix(suffix)
    if not marks.exists():
        raise ValueError(f"{marks} is missing: rebuild the shards with scripts/data-tokenize.py to sample a pool separately")
    return np.load(marks)


def docsMarks(path: Path) -> np.ndarray:
    """One bool per document of a shard: True for a document from scripts/data-docs.py."""
    return loadMarks(path, ".docs.npy")


def qualityMarks(path: Path) -> np.ndarray:
    """One bool per document of a shard: True when its repository is starred and has tests."""
    signals = loadMarks(path, ".signals.npy")
    return (signals["stars"] >= QUALITY_MIN_STARS) & signals["tests"]


POOLS = {"docs": docsMarks, "quality": qualityMarks}  # document subsets that can be sampled more often


@cache
def mapTokens(path: Path) -> np.ndarray:
    """One memory map per file, shared by every stream: each map holds a file descriptor, and annealing needs two samplers."""
    return np.memmap(path, dtype=np.uint16, mode="r")


def openShard(path: Path, minDocTokens: int, seqLen: int, pool: str | None = None) -> Shard | None:
    """One .bin file with its index; None when it cannot give a window (too short, or no document long enough)."""
    if path.stat().st_size // 2 < seqLen + 1:
        return None
    offsets = np.load(path.with_suffix(".idx.npy"))
    lengths = np.diff(offsets)
    keep = lengths >= minDocTokens
    keep = keep & POOLS[pool](path) if pool else keep
    if not keep.any():
        return None
    return Shard(mapTokens(path), offsets[:-1][keep], offsets[1:][keep], np.cumsum(lengths[keep]))


class LanguageStream:
    """The documents of one language and split, addressed by a position counted over their tokens."""

    def __init__(self, directory: Path, split: str, seqLen: int, minDocTokens: int = 0, pool: str | None = None):
        opened = (openShard(path, minDocTokens, seqLen, pool) for path in sorted(directory.glob(f"{split}-*.bin")))
        self.shards = [shard for shard in opened if shard]
        if not self.shards:
            raise ValueError(f"no {split} shard in {directory} can give a window of {seqLen} tokens (minDocTokens={minDocTokens}, pool={pool})")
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
    def __init__(self, root: Path, weights: dict[str, float], seqLen: int, seed: int = 0, minDocTokens: int = 0, docsShare: float = 0.0, qualityShare: float = 0.0, retrievalShare: float = 0.0, plant: Callable[[np.ndarray, str, np.random.Generator], np.ndarray] | None = None):
        if retrievalShare and not plant:
            raise ValueError("a retrieval share needs a planter")
        self.retrievalShare, self.plant = retrievalShare, plant
        self.languages = sorted(weights)
        self.probabilities = np.array([weights[name] for name in self.languages], dtype=np.float64)
        self.probabilities /= self.probabilities.sum()
        self.streams = {name: LanguageStream(root / name, "train", seqLen, minDocTokens) for name in self.languages}
        self.shares = {pool: share for pool, share in {"docs": docsShare, "quality": qualityShare}.items() if share > 0}
        self.poolStreams = {pool: {name: LanguageStream(root / name, "train", seqLen, minDocTokens, pool) for name in self.languages} for pool in self.shares}
        self.seed = seed

    def languageAt(self, block: int) -> str:
        """One language for a whole block of steps (a mixture holds one expert on the GPU at a time)."""
        rng = np.random.default_rng([self.seed, block, 7919, 1])
        return self.languages[int(rng.choice(len(self.languages), p=self.probabilities))]

    def sample(self, step: int, row: int = 0, language: str | None = None) -> tuple[str, np.ndarray]:
        rng = np.random.default_rng([self.seed, step, row])
        language = language or self.languages[int(rng.choice(len(self.languages), p=self.probabilities))]
        pool = self.drawPool(rng)
        stream = (self.poolStreams[pool] if pool else self.streams)[language]
        return language, self.withExercises(stream.window(int(rng.integers(0, stream.size)), rng), language, step, row)

    def withExercises(self, tokens: np.ndarray, language: str, step: int, row: int) -> np.ndarray:
        if not self.retrievalShare:
            return tokens
        rng = np.random.default_rng([self.seed, step, row, PLANT_DRAW])
        return self.plant(tokens, language, rng) if rng.random() < self.retrievalShare else tokens

    def drawPool(self, rng: np.random.Generator) -> str | None:
        """The pool this window comes from; None for all documents. No draw without shares, so those windows stay the same."""
        if not self.shares:
            return None
        draw = rng.random()
        return next((pool for pool, limit in zip(self.shares, accumulate(self.shares.values())) if draw < limit), None)


def evalWindows(stream: LanguageStream, count: int) -> list[np.ndarray]:
    """The same windows on every call: positions evenly spaced over the eval documents."""
    return [stream.window(int((index + 0.5) * stream.size / count)) for index in range(count)]
