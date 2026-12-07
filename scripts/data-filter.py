#!/usr/bin/env python3
"""Filter stage of the data pipeline (roadmap step 2): raw Stack shards -> clean, tagged, split shards.

    python scripts/data-filter.py benchmarks            # fetch benchmark tasks once, for leakage removal
    python scripts/data-filter.py run                   # filter every downloaded shard of every language
    python scripts/data-filter.py run --languages rust --max-shards 1 --workers 1
    python scripts/data-filter.py report                # totals per language and drop reason

Per file, in this order: metadata filters (license allowlist, line lengths, alphanumeric share, vendor/minified paths), content filters
(tiny, huge, binary, generated, private keys, Git LFS pointers, XML in `.ts`), benchmark leakage (HumanEval, MBPP and their MultiPL-E / EvalPlus translations), then
secret and e-mail redaction. Survivors get a train/eval split by repository hash. Exact and near duplicates are NOT removed here;
that is the next stage (the output carries `contentHash` for it).

Input: data/raw-stack/<language>/*.parquet (scripts/data-download.py). Output: data/filtered/<language>/<shard>.parquet plus
<shard>.stats.json, and data/benchmarks/items.jsonl. Resumable: shards with an output file are skipped. Writes only under data/.
"""

import argparse
import json
import os
import signal
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fnmatch import fnmatch
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from filters import ALLOWED_LICENSES, BenchmarkIndex, benchmarkLines, contentDropReason, contentHash, dropReason, isEvalRepo, redact

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw-stack"
OUT = ROOT / "data" / "filtered"
BENCHMARKS = ROOT / "data" / "benchmarks" / "items.jsonl"
LANGUAGES = ["typescript", "python", "rust", "go"]  # folder names under data/raw-stack
BATCH_ROWS = 2048
READ_COLUMNS = [
    "hexsha", "size", "max_stars_repo_path", "max_stars_repo_name", "max_stars_repo_licenses", "max_stars_count",
    "max_line_length", "avg_line_length", "alphanum_fraction", "content",
]
SCHEMA = pa.schema(
    [
        ("hexsha", pa.string()), ("language", pa.string()), ("repo", pa.string()), ("path", pa.string()),
        ("licenses", pa.list_(pa.string())), ("stars", pa.int64()), ("size", pa.int64()), ("split", pa.string()),
        ("contentHash", pa.string()), ("content", pa.string()),
    ]
)
# (source name, dataset repo, file patterns). The tasks are only used to find and drop copies; they are not redistributed.
BENCHMARK_SOURCES = [
    ("humaneval", "openai/openai_humaneval", ["openai_humaneval/*.parquet"]),
    ("mbpp", "google-research-datasets/mbpp", ["full/*.parquet"]),
    ("humaneval-plus", "evalplus/humanevalplus", ["data/*.parquet"]),
    ("mbpp-plus", "evalplus/mbppplus", ["data/*.parquet"]),
    ("bigcodebench", "bigcode/bigcodebench", ["data/v0.1.4-*.parquet"]),
    *(
        (f"multipl-e-{kind}-{lang}", "nuprl/MultiPL-E", [f"{kind}-{lang}/*.parquet"])
        for kind in ("humaneval", "mbpp")
        for lang in ("ts", "rs", "go")
    ),
]

index: BenchmarkIndex | None = None


def textsOf(record: dict) -> str:
    """All text of one benchmark row: strings and lists of strings, whatever the column names are."""
    return "\n".join(
        part for value in record.values() for part in ([value] if isinstance(value, str) else value if isinstance(value, list) else [])
        if isinstance(part, str)
    )


def fetchBenchmarks(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    items = []
    for source, repo, patterns in BENCHMARK_SOURCES:
        names = [name for name in api.list_repo_files(repo, repo_type="dataset") if any(fnmatch(name, pattern) for pattern in patterns)]
        rows = [row for name in names for row in pq.read_table(hf_hub_download(repo, name, repo_type="dataset")).to_pylist()]
        items += [{"source": source, "id": f"{source}-{number}", "lines": sorted(benchmarkLines(textsOf(row)))} for number, row in enumerate(rows)]
        print(f"{source}: {len(rows)} tasks from {len(names)} file(s)")
    BENCHMARKS.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARKS.write_text("\n".join(json.dumps(item) for item in items) + "\n")
    usable = BenchmarkIndex(items)
    print(f"wrote {len(items)} tasks, {len(usable.names)} usable (>= 3 long lines) to {BENCHMARKS}")


def initWorker() -> None:
    global index
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is handled by the parent, which lets running shards finish
    index = BenchmarkIndex.load(BENCHMARKS) if BENCHMARKS.exists() else None


def outputRow(row: dict, language: str, content: str) -> dict:
    return {
        "hexsha": row["hexsha"], "language": language, "repo": row["max_stars_repo_name"], "path": row["max_stars_repo_path"],
        "licenses": list(row["max_stars_repo_licenses"]), "stars": row["max_stars_count"] or 0, "size": row["size"],
        "split": "eval" if isEvalRepo(row["max_stars_repo_name"]) else "train", "contentHash": contentHash(content), "content": content,
    }


def auditRecord(row: dict, reason: str, matches: list[tuple[str, int, int]]) -> dict:
    """One line of the benchmark audit log: which file was dropped for benchmark reasons and what it matched."""
    return {
        "reason": reason,
        "repo": row["max_stars_repo_name"],
        "path": row["max_stars_repo_path"],
        "matches": [{"item": name, "sharedLines": shared, "itemLines": total} for name, shared, total in matches[:3]],
    }


def judge(row: dict, stats: Counter, audit: list[dict]) -> str | None:
    """Drop reason for a row, or None. Counts drops and benchmark hits in stats and records benchmark drops in audit."""
    reason = dropReason(row) or contentDropReason(row["content"], row["size"], row["max_stars_repo_path"])
    if reason == "benchmark-repo":
        audit.append(auditRecord(row, reason, []))
    if reason:
        return reason
    matches = index.matches(row["content"]) if index else []
    stats.update(f"benchmark-source:{source}" for source in {name.split(":")[0] for name, _, _ in matches})
    if not matches:
        return None
    audit.append(auditRecord(row, "benchmark", matches))
    return "benchmark"


def processBatch(rows: list[dict], language: str, stats: Counter, audit: list[dict]) -> list[dict]:
    kept = []
    for row in rows:
        stats["rowsIn"] += 1
        stats["bytesIn"] += row["size"]
        reason = judge(row, stats, audit)
        if reason:
            stats[f"dropped:{reason}"] += 1
            continue
        content, redacted = redact(row["content"])
        stats.update({f"redacted:{kind}": count for kind, count in redacted.items()})
        stats["filesRedacted"] += bool(redacted)
        kept.append(outputRow(row, language, content))
    return kept


def writeAudit(target: Path, audit: list[dict]) -> None:
    """Write the benchmark audit log next to the shard, only when something was dropped."""
    path = target.with_name(target.name + ".benchmark-drops.jsonl")
    path.unlink(missing_ok=True)
    if audit:
        path.write_text("".join(json.dumps(record) + "\n" for record in audit))


def filterShard(source: str, language: str, limitRows: int) -> dict:
    """Filter one parquet shard and write the result next to its stats. Returns the stats."""
    target = OUT / language / Path(source).name
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    stats: Counter = Counter()
    audit: list[dict] = []
    seen = 0
    with pq.ParquetWriter(temporary, SCHEMA, compression="zstd") as writer:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=BATCH_ROWS, columns=READ_COLUMNS):
            kept = processBatch(batch.to_pylist(), language, stats, audit)
            writer.write_table(pa.Table.from_pylist(kept, schema=SCHEMA))
            stats["rowsOut"] += len(kept)
            stats["bytesOut"] += sum(row["size"] for row in kept)
            stats["evalRows"] += sum(row["split"] == "eval" for row in kept)
            seen += batch.num_rows
            if limitRows and seen >= limitRows:
                break
    temporary.rename(target)
    writeAudit(target, audit)
    target.with_name(target.name + ".stats.json").write_text(json.dumps(dict(stats), indent=1, sort_keys=True))
    return dict(stats)


def pendingShards(languages: list[str], maxShards: int) -> list[tuple[str, str]]:
    shards = [(str(path), language) for language in languages for path in sorted((RAW / language).glob("*.parquet"))]
    todo = [(path, language) for path, language in shards if not (OUT / language / Path(path).name).exists()]
    return todo[: maxShards or None]


def run(args: argparse.Namespace) -> None:
    if not BENCHMARKS.exists():
        print("warning: no benchmark index (run `data-filter.py benchmarks`): leakage is NOT removed", file=sys.stderr)
    todo = pendingShards(args.languages, args.maxShards)
    print(f"{len(todo)} shard(s) to filter with {args.workers} worker(s)", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=initWorker) as pool:
        futures = [(path, pool.submit(filterShard, path, language, args.limitRows)) for path, language in todo]
        for number, (path, future) in enumerate(futures, 1):
            stats = future.result()
            print(f"[{number}/{len(futures)}] {Path(path).parent.name}/{Path(path).name}: kept {stats['rowsOut']} of {stats['rowsIn']}", flush=True)
    report(args)


def loadStats(language: str) -> Counter:
    return sum((Counter(json.loads(path.read_text())) for path in sorted((OUT / language).glob("*.stats.json"))), Counter())


def report(args: argparse.Namespace) -> None:
    totals = {language: loadStats(language) for language in LANGUAGES if (OUT / language).exists()}
    for language, stats in totals.items():
        dropped = {key.split(":", 1)[1]: count for key, count in stats.items() if key.startswith("dropped:")}
        redacted = {key.split(":", 1)[1]: count for key, count in stats.items() if key.startswith("redacted:")}
        leaks = {key.split(":", 1)[1]: count for key, count in stats.items() if key.startswith("benchmark-source:")}
        print(f"\n{language}: kept {stats['rowsOut']} of {stats['rowsIn']} files ({stats['bytesOut'] / 1e9:.2f} of {stats['bytesIn'] / 1e9:.2f} GB), eval {stats['evalRows']}")
        print(f"  dropped: {dict(sorted(dropped.items(), key=lambda item: -item[1]))}")
        print(f"  redacted: {redacted} in {stats['filesRedacted']} files; benchmark hits: {leaks or 'none'}")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "input": json.loads((RAW / "manifest.json").read_text()).get("revision") if (RAW / "manifest.json").exists() else None,
        "allowedLicenses": sorted(ALLOWED_LICENSES),
        "benchmarkIndex": BENCHMARKS.exists(),
        "languages": {language: dict(stats) for language, stats in totals.items()},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("benchmarks", help="fetch benchmark tasks for leakage removal")
    commands.add_parser("report", help="print totals from the stats files")
    runner = commands.add_parser("run", help="filter downloaded shards")
    runner.add_argument("--languages", nargs="+", choices=LANGUAGES, default=LANGUAGES)
    runner.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    runner.add_argument("--max-shards", dest="maxShards", type=int, default=0, help="0 = all pending shards")
    runner.add_argument("--limit-rows", dest="limitRows", type=int, default=0, help="stop each shard after this many input rows (for tests)")
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    handlers = {"benchmarks": fetchBenchmarks, "run": run, "report": report}
    handlers[args.command](args)


if __name__ == "__main__":
    main()
