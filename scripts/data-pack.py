"""Repository packing: group deduplicated files by repository and put them in dependency order (scripts/packing.py).

Input: data/deduped. Output: data/packed/<language>/pack-NNNNN.parquet, one row per repository with parallel lists
(paths, kinds, contents) in output order. Joining the files into text, adding path markers and the FIM transform happen in the tokenize
stage, so those formats can change without redoing this one.

Files of one repository sit in several shards, so the stage first spreads rows into buckets by a hash of the repository name
(`data/packed/_buckets/<language>/<bucket>/`), then orders and writes each bucket on its own.

    python scripts/data-pack.py run --languages go rust --workers 4
    python scripts/data-pack.py report
    HOARDWYRM_BUILD=v2 python scripts/data-pack.py run          # data/v2/deduped -> data/v2/packed
"""

import argparse
import json
import shutil
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from packing import SOURCE, TEST, orderRepo
from paths import BUILD

SRC = BUILD / "deduped"
OUT = BUILD / "packed"
BUCKET_BYTES = 300_000_000  # text bytes per bucket, so one bucket fits in memory with room to spare
MAX_REPO_BYTES = 2_000_000  # files past this are dropped from the end of the order; about 4x the 128k-token window
READ_COLUMNS = ["repo", "path", "content", "split", "stars"]
PACK_SCHEMA = pa.schema(
    [
        ("language", pa.string()),
        ("repo", pa.string()),
        ("split", pa.string()),
        ("paths", pa.list_(pa.string())),
        ("kinds", pa.list_(pa.string())),
        ("contents", pa.list_(pa.string())),
        ("linked", pa.bool_()),
        ("stars", pa.int64()),
    ]
)


def languageShards(language: str) -> list[Path]:
    return sorted((SRC / language).glob("*.parquet"))


def bucketCount(language: str) -> int:
    total = sum(path.stat().st_size for path in languageShards(language)) * 4  # parquet to text, rough estimate
    return max(1, -(-total // BUCKET_BYTES))


def bucketOf(repo: str, buckets: int) -> int:
    return zlib.crc32(repo.encode()) % buckets


def spreadShard(language: str, shard: Path, buckets: int) -> int:
    """Pass 1: split one shard into per-bucket parts."""
    table = pq.read_table(shard, columns=READ_COLUMNS)
    assignment = [bucketOf(repo, buckets) for repo in table.column("repo").to_pylist()]
    counts = Counter(assignment)
    parts = {bucket: [] for bucket in counts}
    for row, bucket in enumerate(assignment):
        parts[bucket].append(row)
    for bucket, rows in parts.items():
        target = OUT / "_buckets" / language / f"{bucket:05d}"
        target.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.take(rows), target / f"{shard.stem}.parquet", compression="zstd")
    return table.num_rows


def packBucket(language: str, bucket: Path, name: str) -> dict[str, int]:
    """Pass 2: group one bucket by repository, order each one, write the pack shard."""
    table = pa.concat_tables([pq.read_table(part) for part in sorted(bucket.glob("*.parquet"))])
    columns = table.to_pydict()
    repos: dict[str, list[int]] = {}
    for row, repo in enumerate(columns["repo"]):
        repos.setdefault(repo, []).append(row)
    stats: Counter[str] = Counter()
    rows = [packRepo(language, repo, members, columns, stats) for repo, members in sorted(repos.items())]
    pq.write_table(pa.Table.from_pylist(rows, schema=PACK_SCHEMA), OUT / language / f"{name}.parquet", compression="zstd")
    return dict(stats)


def packRepo(language: str, repo: str, members: list[int], columns: dict[str, list], stats: Counter[str]) -> dict:
    files = sorted({columns["path"][row]: columns["content"][row] for row in members}.items())
    stats["duplicatePaths"] += len(members) - len(files)
    ordered = orderRepo(language, files)
    kept, size = [], 0
    for position, kind, linked in ordered:
        size += len(files[position][1])
        if size > MAX_REPO_BYTES and kept:
            stats["truncatedFiles"] += 1
            continue
        kept.append((position, kind, linked))
    stats["repos"] += 1
    stats["files"] += len(kept)
    stats["testFiles"] += sum(kind == TEST for _, kind, _ in kept)
    stats["sourceFiles"] += sum(kind == SOURCE for _, kind, _ in kept)
    stats["linkedFiles"] += sum(linked for _, _, linked in kept)
    stats["truncatedRepos"] += len(kept) < len(ordered)
    return {
        "language": language,
        "repo": repo,
        "split": columns["split"][members[0]],
        "paths": [files[position][0] for position, _, _ in kept],
        "kinds": [kind for _, kind, _ in kept],
        "contents": [files[position][1] for position, _, _ in kept],
        "linked": any(linked for _, _, linked in kept),
        "stars": max(columns["stars"][row] for row in members),
    }


def packLanguage(language: str, workers: int) -> dict[str, int]:
    done = OUT / language / "stats.json"
    if done.exists():
        print(f"{language}: already packed", flush=True)
        return json.loads(done.read_text())
    buckets = bucketCount(language)
    shards = languageShards(language)
    shutil.rmtree(OUT / "_buckets" / language, ignore_errors=True)
    (OUT / language).mkdir(parents=True, exist_ok=True)
    print(f"{language}: {len(shards)} shards into {buckets} buckets", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        rows = sum(pool.map(spreadShard, [language] * len(shards), shards, [buckets] * len(shards)))
        print(f"{language}: spread {rows} files", flush=True)
        folders = sorted((OUT / "_buckets" / language).iterdir())
        results = list(pool.map(packBucket, [language] * len(folders), folders, [f"pack-{folder.name}" for folder in folders]))
    total = sum((Counter(result) for result in results), Counter())
    shutil.rmtree(OUT / "_buckets" / language)
    stats = {**total, "buckets": len(folders), "inputFiles": rows}
    done.write_text(json.dumps(stats, indent=2))
    print(f"{language}: {stats}", flush=True)
    return stats


def run(args: argparse.Namespace) -> None:
    for language in args.languages:
        packLanguage(language, args.workers)
    report(args)


def report(args: argparse.Namespace) -> None:
    languages = sorted(path.parent.name for path in OUT.glob("*/stats.json"))
    stats = {language: json.loads((OUT / language / "stats.json").read_text()) for language in languages}
    (OUT / "manifest.json").write_text(json.dumps(stats, indent=2))
    print(f"{'language':<12}{'repos':>10}{'files':>12}{'tests':>10}{'linked':>10}{'cut repos':>11}")
    for language, entry in stats.items():
        print(f"{language:<12}{entry['repos']:>10}{entry['files']:>12}{entry.get('testFiles', 0):>10}{entry.get('linkedFiles', 0):>10}{entry.get('truncatedRepos', 0):>11}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--languages", nargs="+", default=["go", "rust", "typescript", "python"])
    runner.add_argument("--workers", type=int, default=4)
    runner.set_defaults(handler=run)
    commands.add_parser("report").set_defaults(handler=report)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
