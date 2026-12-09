"""Vocabulary trimming: keep only the tokens an area needs, as a smaller embedding and a matching tokenizer.

The tied embedding is also the output layer, so a dropped id costs a row of the embedding, nothing else. The trimmed tokenizer has
the kept tokens renumbered in their old order, and only the merges whose two parts and result are all kept. Its encoding of any
text whose tokens were all kept is the old encoding with the ids renumbered; text with other tokens is split into smaller kept
pieces (down to bytes), so any text still encodes.
"""

import json
from pathlib import Path

import numpy as np
import torch
from tokenizers.pre_tokenizers import ByteLevel

BASE_SPECIALS = ("<|endoftext|>", "<|pad|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>")
CHUNK = 1 << 24  # tokens counted at a time


def countTokens(directory: Path, vocabSize: int, splits: tuple[str, ...] = ("train",)) -> np.ndarray:
    """How often every id occurs in the shards of the given splits."""
    counts = np.zeros(vocabSize, dtype=np.int64)
    for path in (path for split in splits for path in sorted(directory.glob(f"{split}-*.bin"))):
        tokens = np.memmap(path, dtype=np.uint16, mode="r")
        for start in range(0, tokens.size, CHUNK):
            counts += np.bincount(tokens[start : start + CHUNK], minlength=vocabSize)
    return counts


def protectedTokens(languages: list[str]) -> set[str]:
    """Tokens kept whatever the counts say: the control tokens, the area's language tags and every byte, so any text can be encoded."""
    return {*BASE_SPECIALS, *(f"<|lang:{language}|>" for language in languages), *ByteLevel.alphabet()}


def chooseIds(counts: np.ndarray, spec: dict, protected: set[str], minCount: int) -> list[int]:
    """The ids to keep, ascending: used at least minCount times, protected, or a part of a kept token's merges."""
    vocab: dict[str, int] = spec["model"]["vocab"]
    names = {index: token for token, index in vocab.items()}
    keptNames = {names[int(index)] for index in np.flatnonzero(counts >= minCount)} | protected
    for first, second in reversed([tuple(merge) if isinstance(merge, list) else tuple(merge.split(" ")) for merge in spec["model"]["merges"]]):
        if first + second in keptNames:
            keptNames |= {first, second}
    missing = sorted(keptNames - vocab.keys())
    if missing:
        raise ValueError(f"not in the tokenizer: {missing[:5]}")
    return sorted(vocab[name] for name in keptNames)


def trimTokenizer(spec: dict, kept: list[int]) -> dict:
    """The tokenizer.json content with only the kept ids, renumbered in their old order."""
    names = {index: token for token, index in spec["model"]["vocab"].items()}
    newId = {names[old]: new for new, old in enumerate(kept)}
    merges = [merge if isinstance(merge, list) else merge.split(" ") for merge in spec["model"]["merges"]]
    keptMerges = [merge for merge in merges if merge[0] in newId and merge[1] in newId and merge[0] + merge[1] in newId]
    added = [{**token, "id": newId[token["content"]]} for token in spec["added_tokens"] if token["content"] in newId]
    return {**spec, "added_tokens": added, "model": {**spec["model"], "vocab": newId, "merges": keptMerges}}


def lookupTable(kept: list[int], oldSize: int, fallback: int) -> np.ndarray:
    """New id for every old id; ids that were dropped get the fallback."""
    table = np.full(oldSize, fallback, dtype=np.int64)
    table[kept] = np.arange(len(kept))
    return table


def remapWindows(windows: list[np.ndarray], saved: dict) -> tuple[list[np.ndarray], float]:
    """Windows of old ids in the ids of a trimmed checkpoint, and the share of their tokens that were dropped (they become <|pad|>,
    so they count as errors; the share says how much that can matter)."""
    kept = saved["vocab"]
    table = lookupTable(kept, saved["fullVocabSize"], kept.index(1))
    dropped = sum(int((~np.isin(window, kept)).sum()) for window in windows)
    return [table[window] for window in windows], dropped / sum(window.size for window in windows)


def trimCheckpoint(saved: dict, kept: list[int]) -> dict:
    """A checkpoint for inference with the smaller embedding. Optimizer states and the run's position are dropped, and "vocab"
    lists the old id of every new row."""
    weight = saved["model"]["embed.weight"][torch.tensor(kept)].clone()
    keys = ("config", "experts", "expertByLanguage", "run", "step")
    return {
        **{key: saved[key] for key in keys if key in saved},
        "config": {**saved["config"], "vocabSize": len(kept)},
        "model": {**saved["model"], "embed.weight": weight},
        "vocab": kept,
        "fullVocabSize": saved["config"]["vocabSize"],
    }


def saveTokenizer(spec: dict, path: Path) -> None:
    path.write_text(json.dumps(spec, ensure_ascii=False))
