#!/usr/bin/env python3
"""Code changes with their commit messages, from CommitPackFT (bigcode/commitpackft, not gated).

    python -I scripts/data-commits.py fetch                  # data/commits-raw/<language>.jsonl, 2 MB/s
    python -I scripts/data-commits.py import                 # data/filtered/<language>/commits.parquet (needs pyarrow)

A document is the file before the change, the commit message and the change as a unified diff. Every record carries the license
of its repository: only those in ALLOWED_LICENSES are kept ("unknown" and copyleft are dropped). Records of eval and benchmark
repositories are dropped, then the content filters, the benchmark leakage check and redaction apply.
"""

import argparse
import difflib
import json
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script folder off the path

from filters import ALLOWED_LICENSES, BENCHMARK_REPOS, BenchmarkIndex, contentDropReason, contentHash, isEvalRepo, redact  # noqa: E402
from paths import DATA  # noqa: E402

REPO = "bigcode/commitpackft"
REVISION = "fc56fe33c030c6daa414c2b112c932b8eed085e6"
LANGUAGES = ("go", "python", "rust", "typescript")  # also the folder names in the dataset
RAW = DATA / "commits-raw"
OUT = DATA / "filtered"
BENCHMARKS = DATA / "benchmarks" / "items.jsonl"
SPDX = {license.lower(): license for license in ALLOWED_LICENSES}  # the dataset writes them in lower case
MAX_CHARS = 20_000
CHUNK_BYTES = 1 << 20
BYTES_PER_SECOND = 2_000_000


def rawFile(language: str) -> Path:
    return RAW / f"{language}.jsonl"


def fetchLanguage(language: str) -> None:
    target = rawFile(language)
    if target.exists():
        print(f"{language}: already fetched", flush=True)
        return
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data/{language}/data.jsonl"
    partial = target.with_name(target.name + ".tmp")
    request = urllib.request.Request(url, headers={"User-Agent": "hoardwyrm-data-download"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as handle:
        for block in iter(lambda: response.read(CHUNK_BYTES), b""):
            handle.write(block)
            time.sleep(len(block) / BYTES_PER_SECOND)
    partial.rename(target)
    print(f"{language}: {target.stat().st_size / 1e6:.1f} MB", flush=True)


def document(record: dict) -> str:
    before, after = (record[key].rstrip("\n").split("\n") for key in ("old_contents", "new_contents"))
    diff = "\n".join(difflib.unified_diff(before, after, record["old_file"], record["new_file"], lineterm=""))
    return f"{record['old_contents'].rstrip()}\n\nCommit message: {record['message'].strip()}\n\n{diff}\n"


def dropReason(record: dict, content: str, index: BenchmarkIndex) -> str | None:
    """repos may name several repositories, separated by commas; any one of them can disqualify the record."""
    repos = record["repos"].split(",")
    checks = [
        ("license", record["license"] not in SPDX),
        ("eval-repo", any(map(isEvalRepo, repos))),
        ("benchmark-repo", any(repo.lower() in BENCHMARK_REPOS for repo in repos)),
        ("no-change", record["old_contents"] == record["new_contents"]),
        ("too-long", len(content) > MAX_CHARS),
    ]
    reason = next((name for name, failed in checks if failed), None)
    return reason or contentDropReason(content, len(content.encode()), record["new_file"]) or ("benchmark" if index.matches(record["new_contents"]) else None)


def commitRow(record: dict, language: str, content: str) -> dict:
    repo = record["repos"].split(",")[0]
    return {
        "hexsha": record["commit"], "language": language, "repo": f"commit:{repo}@{record['commit'][:12]}", "path": record["new_file"],
        "licenses": [SPDX[record["license"]]], "stars": 0, "size": len(content.encode()), "split": "train",
        "contentHash": contentHash(content), "content": content,
    }


def buildRows(records: Iterable[dict], language: str, index: BenchmarkIndex, stats: Counter) -> Iterator[dict]:
    for record in records:
        stats["in"] += 1
        content = document(record)
        reason = dropReason(record, content, index)
        if reason:
            stats[f"dropped:{reason}"] += 1
            continue
        cleaned, _ = redact(content)
        stats["kept"] += 1
        stats["chars"] += len(cleaned)
        yield commitRow(record, language, cleaned)


def importLanguage(language: str, index: BenchmarkIndex) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    stats: Counter = Counter()
    with rawFile(language).open() as handle:
        rows = list(buildRows(map(json.loads, handle), language, index, stats))
    target = OUT / language / "commits.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows), temporary, compression="zstd")
    temporary.rename(target)
    print(f"{language}: {dict(stats)}", flush=True)
    return dict(stats)


def fetch(args: argparse.Namespace) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for language in LANGUAGES:
        fetchLanguage(language)


def importCommits(args: argparse.Namespace) -> None:
    if not BENCHMARKS.exists():
        sys.exit("no benchmark index: run `data-filter.py benchmarks` first")
    index = BenchmarkIndex.load(BENCHMARKS)
    manifest = {"repo": REPO, "revision": REVISION, "languages": {language: importLanguage(language, index) for language in LANGUAGES}}
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for name, handler in {"fetch": fetch, "import": importCommits}.items():
        commands.add_parser(name).set_defaults(handler=handler)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
