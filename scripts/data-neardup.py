#!/usr/bin/env python3
"""How many near-duplicate files are left in data/deduped? Measures only, removes nothing.

    python scripts/data-neardup.py --languages rust --max-shards 2     # quick try
    python scripts/data-neardup.py                                     # all languages, 1 file in 20

A near-duplicate is a pair whose sets of 5-word shingles overlap by at least --threshold (Jaccard, estimated by MinHash).

Sampling: a random 5% of files would rarely hold both copies of a pair. Instead a file is picked by its smallest shingle hash:
near-copies usually share it (with probability equal to their overlap), so they are picked or skipped together and the share
measured in the sample stands for the whole language. Pairs that do not share it are missed, so the share reads slightly low.

Reported per language: redundant files and characters (everything but one file of each cluster), how many redundant files
come from another repository than the one kept, eval files with a near-copy in train, and the largest clusters.
"""

import argparse
import json
import os
import re
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "deduped"
LANGUAGES = ["typescript", "python", "rust", "go"]
WORD = re.compile(r"\w+|[^\w\s]")
SHINGLE = 5
MIN_WORDS = 20  # shorter files are mostly boilerplate and too short to compare
PERMUTATIONS = 128
ROWS_PER_BAND = 6  # 21 bands: a pair with overlap 0.8 shares at least one with probability over 0.99
HASH_CHUNK = 4096
BATCH_ROWS = 2000

SEEDS = np.random.default_rng(1)
SHINGLE_WEIGHTS = SEEDS.integers(1, 2**63, SHINGLE, dtype=np.uint64) | np.uint64(1)
MULTIPLIERS = SEEDS.integers(1, 2**63, PERMUTATIONS, dtype=np.uint64) | np.uint64(1)
OFFSETS = SEEDS.integers(0, 2**63, PERMUTATIONS, dtype=np.uint64)


@dataclass
class Sample:
    """The picked files of one shard (or of a whole language)."""

    signatures: np.ndarray  # (files, PERMUTATIONS) uint32
    sizes: list[int]  # characters
    repos: list[str]
    paths: list[str]
    splits: list[str]
    read: int  # all files looked at
    short: int  # of them, too short to compare


def mix(values: np.ndarray) -> np.ndarray:
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def shingles(content: str) -> np.ndarray | None:
    """One 64-bit hash per run of SHINGLE words; None for a file too short to compare."""
    words = WORD.findall(content)
    if len(words) < MIN_WORDS:
        return None
    hashes = np.fromiter((zlib.crc32(word.encode("utf-8", "replace")) for word in words), dtype=np.uint64, count=len(words))
    combined = sum(hashes[offset : len(hashes) - SHINGLE + 1 + offset] * SHINGLE_WEIGHTS[offset] for offset in range(SHINGLE))
    return mix(combined)


def isPicked(hashes: np.ndarray, sample: int) -> bool:
    """Decided by the smallest shingle alone, so files that share it are picked together."""
    return int(mix(hashes.min(keepdims=True) + np.uint64(1))[0]) % sample == 0


def signature(hashes: np.ndarray) -> np.ndarray:
    chunks = (hashes[start : start + HASH_CHUNK, None] * MULTIPLIERS + OFFSETS for start in range(0, len(hashes), HASH_CHUNK))
    return np.min([(chunk >> np.uint64(32)).min(axis=0) for chunk in chunks], axis=0).astype(np.uint32)


def toSample(rows: list[tuple], read: int, short: int) -> Sample:
    signatures = np.array([row[0] for row in rows], dtype=np.uint32).reshape(-1, PERMUTATIONS)
    sizes, repos, paths, splits = ([row[column] for row in rows] for column in range(1, 5))
    return Sample(signatures, sizes, repos, paths, splits, read, short)


def pickFiles(files, sample: int) -> Sample:
    """files yields (repo, path, split, content)."""
    rows, read, short = [], 0, 0
    for repo, path, split, content in files:
        read += 1
        hashes = shingles(content)
        if hashes is None:
            short += 1
            continue
        if not isPicked(hashes, sample):
            continue
        rows.append((signature(hashes), len(content), repo, path, split))
    return toSample(rows, read, short)


def shardFiles(path: Path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS, columns=["repo", "path", "split", "content"]):
        yield from zip(*(batch.column(name).to_pylist() for name in ("repo", "path", "split", "content")))


def pickShard(path: Path, sample: int) -> Sample:
    return pickFiles(shardFiles(path), sample)


def merge(parts: list[Sample]) -> Sample:
    def joined(name: str) -> list:
        return [item for part in parts for item in getattr(part, name)]

    return Sample(
        np.concatenate([part.signatures for part in parts]),
        joined("sizes"),
        joined("repos"),
        joined("paths"),
        joined("splits"),
        sum(part.read for part in parts),
        sum(part.short for part in parts),
    )


def root(parents: list[int], node: int) -> int:
    while parents[node] != node:
        parents[node] = parents[parents[node]]
        node = parents[node]
    return node


def bandPairs(signatures: np.ndarray, band: int, threshold: float) -> list[tuple[int, int]]:
    """Files equal to the first file of their band bucket and similar enough to it overall."""
    keys = np.ascontiguousarray(signatures[:, band : band + ROWS_PER_BAND])
    _, first, inverse = np.unique(keys.view(f"V{keys.itemsize * ROWS_PER_BAND}").ravel(), return_index=True, return_inverse=True)
    leader = first[inverse]
    members = np.flatnonzero(leader != np.arange(len(signatures)))
    similar = members[(signatures[members] == signatures[leader[members]]).mean(axis=1) >= threshold]
    return list(zip(leader[similar].tolist(), similar.tolist()))


def clusters(signatures: np.ndarray, threshold: float) -> list[list[int]]:
    parents = list(range(len(signatures)))
    bands = range(0, PERMUTATIONS - ROWS_PER_BAND + 1, ROWS_PER_BAND)
    for first, second in (pair for band in bands for pair in bandPairs(signatures, band, threshold)):
        parents[root(parents, second)] = root(parents, first)
    groups: dict[int, list[int]] = {}
    for node in range(len(signatures)):
        groups.setdefault(root(parents, node), []).append(node)
    return list(groups.values())


def share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def describe(picked: Sample, threshold: float, examples: int = 10) -> dict:
    groups = clusters(picked.signatures, threshold)
    redundant = [(group[0], member) for group in groups for member in group[1:]]
    leaked = sum(
        Counter(picked.splits[member] for member in group)["eval"] for group in groups if any(picked.splits[member] == "train" for member in group)
    )
    largest = sorted(groups, key=len, reverse=True)[:examples]
    return {
        "filesRead": picked.read,
        "shortFiles": picked.short,
        "filesPicked": len(picked.sizes),
        "redundantFileShare": share(len(redundant), len(picked.sizes)),
        "redundantCharShare": share(sum(picked.sizes[member] for _, member in redundant), sum(picked.sizes)),
        "otherRepoShare": share(sum(picked.repos[kept] != picked.repos[member] for kept, member in redundant), len(redundant)),
        "evalFiles": picked.splits.count("eval"),
        "evalWithTrainCopyShare": share(leaked, picked.splits.count("eval")),
        "largestClusters": [
            {"files": len(group), "examples": [f"{picked.repos[member]}:{picked.paths[member]}" for member in group[:3]]}
            for group in largest
            if len(group) > 1
        ],
    }


def measure(language: str, args: argparse.Namespace, pool: ProcessPoolExecutor) -> dict:
    shards = sorted((SRC / language).glob("*.parquet"))[: args.maxShards]
    if not shards:
        raise SystemExit(f"no shards in {SRC / language}")
    parts = []
    for number, part in enumerate(pool.map(partial(pickShard, sample=args.sample), shards), 1):
        parts.append(part)
        print(f"{language} [{number}/{len(shards)}] {part.read} files read, {len(part.sizes)} picked", flush=True)
    return describe(merge(parts), args.threshold)


def printRow(language: str, result: dict) -> None:
    print(
        f"{language:<11} {result['filesPicked']:>9,} {result['redundantFileShare']:>11.1%} {result['redundantCharShare']:>11.1%}"
        f" {result['otherRepoShare']:>11.1%} {result['evalWithTrainCopyShare']:>11.1%}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", nargs="+", default=LANGUAGES)
    parser.add_argument("--sample", type=int, default=20, help="pick about 1 file in this many")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-shards", dest="maxShards", type=int, default=None)
    args = parser.parse_args()
    os.nice(10)
    started = time.monotonic()
    target = ROOT / "results" / f"neardup-{time.strftime('%Y%m%d-%H%M%S')}.json"
    target.parent.mkdir(exist_ok=True)
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for language in args.languages:
            results[language] = measure(language, args, pool)
            target.write_text(json.dumps({"sample": args.sample, "threshold": args.threshold, "maxShards": args.maxShards, "languages": results}, indent=1))
    print(f"\n{'language':<11} {'picked':>9} {'redundant':>11} {'chars':>11} {'other repo':>11} {'eval/train':>11}")
    for language, result in results.items():
        printRow(language, result)
    print(f"\n{(time.monotonic() - started) / 60:.1f} min. Wrote {target}")


if __name__ == "__main__":
    main()
