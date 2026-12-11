#!/usr/bin/env python3
"""Contamination check: which benchmark tasks share 13 consecutive words with the training data (data/deduped, train split).

    python scripts/contamination-check.py fetch      # once: benchmark texts to data/benchmarks/texts.jsonl
    python scripts/contamination-check.py run        # scan every deduplicated shard
    python scripts/contamination-check.py report     # totals per benchmark; writes data/contamination/report.json
    HOARDWYRM_BUILD=v2 python scripts/contamination-check.py run     # data/v2/deduped -> data/v2/contamination

It only reports: no data is changed. Resumable per shard (an existing result is skipped; delete data/contamination to redo after
the data or the benchmark texts change). Hits are listed per file in data/contamination/<language>/<shard>.json. Writes only under data/.
"""

import argparse
import json
import os
import signal
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq

from benchmarks import BENCHMARK_SOURCES, NgramIndex, fetchRows, textFields
from paths import BUILD

ROOT = Path(__file__).resolve().parent.parent
SRC = BUILD / "deduped"
OUT = BUILD / "contamination"
TEXTS = ROOT / "data" / "benchmarks" / "texts.jsonl"
BATCH_ROWS = 1024
LEVELS = {"any": 0.0, "fifth": 0.2, "half": 0.5}  # smallest share of a task's grams a file must hold to count at that level

index: NgramIndex | None = None


def taskName(record: dict, number: int) -> str:
    return str(record.get("task_id") or record.get("name") or number)


def fetch(args: argparse.Namespace) -> None:
    items = []
    for source, repo, patterns in BENCHMARK_SOURCES:
        rows, files = fetchRows(repo, patterns)
        items += [{"id": f"{source}:{taskName(row, number)}", "fields": textFields(row)} for number, row in enumerate(rows)]
        print(f"{source}: {len(rows)} tasks from {files} file(s)", flush=True)
    TEXTS.parent.mkdir(parents=True, exist_ok=True)
    TEXTS.write_text("".join(json.dumps(item) + "\n" for item in items))
    print(f"wrote {len(items)} tasks to {TEXTS}")


def loadIndex() -> NgramIndex:
    return NgramIndex([json.loads(line) for line in TEXTS.read_text().splitlines()])


def initWorker() -> None:
    global index
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is handled by the parent
    index = loadIndex()


def hitRecord(repo: str, path: str, matches: list[tuple[str, int, int, str]]) -> dict:
    return {"repo": repo, "path": path, "matches": [dict(zip(("task", "shared", "total", "sample"), match)) for match in matches]}


def resultPath(shard: Path) -> Path:
    return OUT / shard.parent.name / f"{shard.stem}.json"


def scanShard(shard: Path) -> tuple[int, int]:
    """Write the hits of one shard's train files; returns (files scanned, files with a hit)."""
    files, hits = 0, []
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=BATCH_ROWS, columns=["repo", "path", "split", "content"]):
        rows = [row for row in batch.to_pylist() if row["split"] == "train"]
        files += len(rows)
        found = ((row, index.matches(row["content"])) for row in rows)
        hits += [hitRecord(row["repo"], row["path"], matches) for row, matches in found if matches]
    target = resultPath(shard)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps({"files": files, "hits": hits}))
    temporary.replace(target)
    return files, len(hits)


def run(args: argparse.Namespace) -> None:
    if not TEXTS.exists():
        raise SystemExit("no benchmark texts: run `contamination-check.py fetch` first")
    todo = [path for path in sorted(SRC.glob("*/*.parquet")) if not resultPath(path).exists()]
    print(f"{len(todo)} shard(s) to scan with {args.workers} worker(s)", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=initWorker) as pool:
        futures = {pool.submit(scanShard, path): path for path in todo}
        for number, future in enumerate(as_completed(futures), 1):
            files, hits = future.result()
            path = futures[future]
            print(f"[{number}/{len(futures)}] {path.parent.name}/{path.name}: {hits} of {files} files hit", flush=True)
    report(args)


def summarise(source: str, tasks: list[str], hits: list[dict]) -> dict:
    """Files and tasks of one benchmark source at every level, from the hit records of all shards."""
    own = [(hit, match) for hit in hits for match in hit["matches"] if match["task"].startswith(f"{source}:")]

    def atLevel(share: float) -> dict:
        chosen = [(hit, match) for hit, match in own if match["shared"] >= share * match["total"]]
        return {
            "files": len({(hit["language"], hit["repo"], hit["path"]) for hit, _ in chosen}),
            "tasks": sorted({match["task"] for _, match in chosen}),
        }

    return {"tasks": len(tasks), **{level: atLevel(share) for level, share in LEVELS.items()}}


def readResults() -> tuple[int, list[dict]]:
    results = [(path.parent.name, json.loads(path.read_text())) for path in sorted(OUT.glob("*/*.json"))]
    return sum(result["files"] for _, result in results), [{"language": language, **hit} for language, result in results for hit in result["hits"]]


def report(args: argparse.Namespace) -> None:
    checked = loadIndex()
    files, hits = readResults()
    byRepo = Counter(f"{hit['language']} {hit['repo']}" for hit in hits if any(m["shared"] >= LEVELS["half"] * m["total"] for m in hit["matches"]))
    sources = {
        source: summarise(source, [name for name in checked.names if name.startswith(f"{source}:")], hits)
        for source, _, _ in BENCHMARK_SOURCES
    }
    shards = len(list(SRC.glob("*/*.parquet")))
    print(f"\n{files} train files from {len(list(OUT.glob('*/*.json')))} of {shards} shards; {len(hits)} files share a 13-gram with a task")
    print(f"{len(checked.unchecked)} tasks are too short or too generic to check")
    print(f"\n{'benchmark':<28}{'tasks':>6}" + "".join(f"{f'{level}: tasks/files':>22}" for level in LEVELS))
    for source, entry in sources.items():
        print(f"{source:<28}{entry['tasks']:>6}" + "".join(f"{len(entry[level]['tasks']):>14} /{entry[level]['files']:>6}" for level in LEVELS))
    print("\nrepositories with the most files holding half of a task:", dict(byRepo.most_common(15)))
    (OUT / "report.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps({"trainFiles": files, "unchecked": checked.unchecked, "sources": sources}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("fetch", help="download the benchmark texts").set_defaults(handler=fetch)
    runner = commands.add_parser("run", help="scan the deduplicated shards")
    runner.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    runner.set_defaults(handler=run)
    commands.add_parser("report", help="totals per benchmark").set_defaults(handler=report)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
