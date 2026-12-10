#!/usr/bin/env python3
"""Dedup stage of the data pipeline (roadmap step 2): filtered shards -> deduplicated shards.

    python scripts/data-dedup.py run                    # all languages (needs every filtered shard present)
    python scripts/data-dedup.py run --workers 4
    python scripts/data-dedup.py report                 # totals per language and drop reason

Rules, in this order:
  1. benchmark-repo: files of repositories on BENCHMARK_REPOS (scripts/filters.py) are dropped. The filter stage got this rule later than
     the first runs, so it is applied here to the existing output.
  2. git-lfs-pointer, xml-in-ts: files that are not source text (NON_CODE_RULES in scripts/filters.py), applied here for the same reason.
  3. duplicate: files with an identical `contentHash` are reduced to one, across all languages and shards. An eval copy always wins
     over train copies, so no file in the eval split also sits in train (`duplicate-of-eval` counts the train copies dropped that way).
     Otherwise the first file in (language, shard, row) order is kept.
Near-duplicates are not removed: the Stack is already near-deduplicated. Check a sample before adding MinHash.

`contentHash` is a 64-bit hash, so a false match is possible but expected on the order of 1e-5 files over the whole dataset.

Input: data/filtered/<language>/*.parquet. Output: data/deduped/<language>/<shard>.parquet (same schema) plus <shard>.stats.json and
data/deduped/manifest.json. Resumable per shard (an existing output is skipped; delete data/deduped to redo after changing the input).
HOARDWYRM_BUILD=<name> writes to data/<name>/deduped instead (scripts/paths.py). Writes only under data/.
"""

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from filters import BENCHMARK_REPOS, NON_CODE_HEAD_CHARS, NON_CODE_RULES, nonCodeReason
from paths import BUILD

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "filtered"
OUT = BUILD / "deduped"
KEY_COLUMNS = ["contentHash", "split", "repo", "path", "content"]
BLOCK_REASONS = ["", "benchmark-repo", *NON_CODE_RULES]  # a row's block code indexes this list; 0 means not blocked
LANGUAGES = ["typescript", "python", "rust", "go"]


@dataclass
class Keys:
    """Dedup-relevant columns of every filtered row, in (language, shard, row) order."""

    shards: list[Path]
    rowCounts: list[int]
    hashes: np.ndarray
    isTrain: np.ndarray
    blocked: np.ndarray  # index into BLOCK_REASONS


def listShards() -> list[Path]:
    return [path for language in LANGUAGES for path in sorted((SRC / language).glob("*.parquet"))]


def shardKeys(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    table = pq.read_table(path, columns=KEY_COLUMNS)
    hashes = np.array([int(value, 16) for value in table["contentHash"].to_pylist()], dtype=np.uint64)
    isTrain = pc.equal(table["split"], "train").to_numpy(zero_copy_only=False)
    return hashes, isTrain, blockCodes(table)


def blockCodes(table: pa.Table) -> np.ndarray:
    """Why each row is blocked, as an index into BLOCK_REASONS; the benchmark rule wins over the content rules."""
    benchmark = pc.is_in(pc.utf8_lower(table["repo"]), pa.array(sorted(BENCHMARK_REPOS))).to_numpy(zero_copy_only=False)
    heads = pc.utf8_slice_codeunits(table["content"], 0, NON_CODE_HEAD_CHARS).to_pylist()
    nonCode = np.array([BLOCK_REASONS.index(nonCodeReason(head, path) or "") for head, path in zip(heads, table["path"].to_pylist())], dtype=np.uint8)
    return np.where(benchmark, BLOCK_REASONS.index("benchmark-repo"), nonCode).astype(np.uint8)


def loadKeys(workers: int) -> Keys:
    shards = listShards()
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(shardKeys, shards, chunksize=4))
    return Keys(
        shards=shards,
        rowCounts=[len(part[0]) for part in parts],
        hashes=np.concatenate([part[0] for part in parts]),
        isTrain=np.concatenate([part[1] for part in parts]),
        blocked=np.concatenate([part[2] for part in parts]),
    )


def decide(keys: Keys) -> tuple[np.ndarray, Counter]:
    """Keep mask over all rows plus drop counts. Per hash the keeper is the first eval row, else the first train row."""
    total = len(keys.hashes)
    position = np.arange(total)
    candidates = position[keys.blocked == 0]
    order = candidates[np.lexsort((candidates, keys.isTrain[candidates], keys.hashes[candidates]))]
    sortedHashes = keys.hashes[order]
    isFirst = np.concatenate([[True], sortedHashes[1:] != sortedHashes[:-1]])
    groupStart = np.maximum.accumulate(np.where(isFirst, np.arange(len(order)), 0))
    keeperIsEval = ~keys.isTrain[order][groupStart]
    keep = np.zeros(total, dtype=bool)
    keep[order[isFirst]] = True
    dropped = order[~isFirst]
    duplicateOfEval = keys.isTrain[dropped] & keeperIsEval[~isFirst]
    counts = Counter(
        {
            **{reason: int((keys.blocked == code).sum()) for code, reason in enumerate(BLOCK_REASONS) if reason},
            "duplicate-of-eval": int(duplicateOfEval.sum()),
            "duplicate": int(len(dropped) - duplicateOfEval.sum()),
        }
    )
    return keep, counts


def writeShard(source: Path, keep: np.ndarray) -> dict:
    """Write one deduplicated shard and its stats. `keep` is the mask for this shard's rows only."""
    target = OUT / source.parent.name / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    table = pq.read_table(source).filter(pa.array(keep))
    pq.write_table(table, temporary, compression="zstd")
    temporary.rename(target)
    stats = {
        "rowsIn": int(len(keep)),
        "rowsOut": int(keep.sum()),
        "bytesOut": int(pc.sum(table["size"]).as_py() or 0),
        "evalRows": int(pc.sum(pc.equal(table["split"], "eval")).as_py() or 0),
    }
    target.with_name(target.name + ".stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True))
    return stats


def run(args: argparse.Namespace) -> None:
    missing = [language for language in LANGUAGES if not (SRC / language).exists()]
    if missing:
        sys.exit(f"missing filtered data for: {', '.join(missing)} (exact dedup needs all languages)")
    print("reading hashes...", flush=True)
    keys = loadKeys(args.workers)
    keep, counts = decide(keys)
    print(f"{len(keys.hashes)} rows; keeping {int(keep.sum())}; dropped {dict(counts)}", flush=True)
    bounds = np.concatenate([[0], np.cumsum(keys.rowCounts)])
    todo = [(path, keep[bounds[number] : bounds[number + 1]]) for number, path in enumerate(keys.shards)]
    todo = [(path, mask) for path, mask in todo if not (OUT / path.parent.name / path.name).exists()]
    print(f"{len(todo)} shard(s) to write with {args.workers} worker(s)", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [(path, pool.submit(writeShard, path, mask)) for path, mask in todo]
        for number, (path, future) in enumerate(futures, 1):
            stats = future.result()
            print(f"[{number}/{len(futures)}] {path.parent.name}/{path.name}: kept {stats['rowsOut']} of {stats['rowsIn']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dropCounts.json").write_text(json.dumps(dict(counts), indent=1, sort_keys=True))
    report(args)


def languageTotals(language: str) -> Counter:
    return sum((Counter(json.loads(path.read_text())) for path in sorted((OUT / language).glob("*.stats.json"))), Counter())


def report(args: argparse.Namespace) -> None:
    totals = {language: languageTotals(language) for language in LANGUAGES if (OUT / language).exists()}
    for language, stats in totals.items():
        print(f"{language}: kept {stats['rowsOut']} of {stats['rowsIn']} files ({stats['bytesOut'] / 1e9:.2f} GB), eval {stats['evalRows']}")
    counts = OUT / "dropCounts.json"
    print("dropped over all languages:", json.loads(counts.read_text()) if counts.exists() else "unknown")
    manifest = {language: dict(stats) for language, stats in totals.items()}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="deduplicate every filtered shard")
    runner.add_argument("--workers", dest="workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    runner.set_defaults(handler=run)
    commands.add_parser("report", help="totals per language").set_defaults(handler=report)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
