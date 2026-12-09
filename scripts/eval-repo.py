#!/usr/bin/env python3
"""Repository-level completion: does the model use the rest of the repository to write a line?

  python scripts/eval-repo.py --checkpoint checkpoints/<run>/step-XXXXXXXX.pt

Each task is one line of a file of an eval repository (data/packed, split "eval", never seen in training). The model gets the file up to
that line and has to write the line. Three conditions per context length, in the training document format:
  none     only the file's beginning;
  repo     the other files of the same repository in front of it, the ones nearest in the directory tree last, as many as fit;
  foreign  the same number of tokens of files from other eval repositories (the control: any code in front helps a little).
The line to write starts with the line break that ends the previous line (so the model also has to get the indentation right) and ends
with its own. Reported: exact match of the greedy line and the loss of the true line in nats (one forward pass gives both). "cross-file" tasks
are the ones where the line uses an identifier that is not in the file before it but is defined in one to MAX_DEFINING_FILES other
files of the repository (a rough version of the CrossCodeEval idea); they are where the repository should help. The tasks are the
same on every run as long as data/packed and --tasks are unchanged.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import random
import re
import statistics
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from collections import Counter
from itertools import chain, takewhile
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq
import torch

from hoardwyrm.encoding import Encoder, splitValue, tokenizerFor
from hoardwyrm.generate import continuationScore, loadForInference, useLanguage
from hoardwyrm.model import Model, buildMasks

ROOT = Path(__file__).resolve().parent.parent
LINE_CHARS = range(12, 121)
MIN_PREFIX_LINES = 10  # a line needs this much of its file before it
MAX_LINE_TOKENS = 64
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{4,}")
MAX_DEFINING_FILES = 3  # an identifier in more other files than this is probably a common word
COMMENTS = ("#", "//", "/*", "*", "--")
PREFIX_SHARE = 2  # at most 1/2 of the context is the file's own beginning
MAX_FILE_SHARE = 4  # context files longer than 1/4 of the context are left out...
MIN_FILE_LIMIT = 4096  # ...but never below this many tokens
CHARS_PER_TOKEN_LIMIT = 12  # a file with more characters per allowed token is skipped without encoding it
MAX_ENCODED = 200  # files encoded per task and length while looking for ones that fit
STOP_SHARE = 0.01
CONDITIONS = ("none", "repo", "foreign")
FOREIGN_REPOS = 3


@dataclass(frozen=True)
class Task:
    path: str
    prefix: str
    line: str  # the line break before it, the line and its own line break
    crossFile: bool
    others: tuple[tuple[str, str], ...]  # the other files of the repository, as (path, content)
    foreign: tuple[tuple[str, str], ...] = ()  # files of other repositories


def codeLine(line: str) -> bool:
    return len(line.strip()) in LINE_CHARS and line.endswith("\n") and not line.lstrip().startswith(COMMENTS)


def identifiers(text: str) -> set[str]:
    return set(IDENTIFIER.findall(text))


def crossIdentifiers(line: str, seen: set[str], fileCount: Counter[str]) -> set[str]:
    """Identifiers of the line that are not in the file before it (`seen`) but are in one to MAX_DEFINING_FILES other files.
    fileCount is the number of files of the repository that hold each identifier, this file included."""
    return {name for name in identifiers(line) - seen if 1 <= fileCount[name] - 1 <= MAX_DEFINING_FILES}


def chooseLine(content: str, fileCount: Counter[str], rng: random.Random) -> tuple[int, bool] | None:
    """(line number, uses a cross-file identifier); a line that does, when there is one."""
    seen: set[str] = set()
    eligible: list[int] = []
    cross: list[int] = []
    for number, line in enumerate(content.splitlines(keepends=True)):
        if number >= MIN_PREFIX_LINES and codeLine(line):
            eligible.append(number)
            cross.extend([number] if crossIdentifiers(line, seen, fileCount) else [])
        seen |= identifiers(line)
    pool = cross or eligible
    return (rng.choice(pool), bool(cross)) if pool else None


def repoTask(row: dict) -> Task | None:
    rng = random.Random(zlib.crc32(row["repo"].encode()))
    files = list(zip(row["paths"], row["contents"]))
    rng.shuffle(files)
    fileCount = Counter(name for _, content in files for name in identifiers(content))
    for number, (path, content) in enumerate(files):
        chosen = chooseLine(content, fileCount, rng) if len(files) > 1 else None
        if chosen:
            lines = content.splitlines(keepends=True)
            before = "".join(lines[: chosen[0]])
            prefix = before.rstrip("\r\n")  # the line break moves into the line: it often merges with the indentation into one token
            return Task(path, prefix, before[len(prefix) :] + lines[chosen[0]], chosen[1], tuple(files[:number] + files[number + 1 :]))
    return None


def evalRows(directory: Path) -> Iterator[dict]:
    shards = sorted(directory.glob("pack-*.parquet"))
    if not shards:
        raise SystemExit(f"no packed shards in {directory}")
    for shard in shards:
        rows = pq.read_table(shard, columns=["repo", "split", "paths", "contents"]).to_pylist()
        yield from (row for row in rows if row["split"] == "eval")


def buildTasks(directory: Path, count: int) -> list[Task]:
    """One task per repository, in shard order; each gets the files of the next repositories as its foreign context."""
    tasks = []
    repos = []
    for row in evalRows(directory):
        task = repoTask(row)
        if not task:
            continue
        tasks.append(task)
        repos.append(list(zip(row["paths"], row["contents"])))
        if len(tasks) == count + FOREIGN_REPOS:
            break
    if len(tasks) < count:
        raise SystemExit(f"only {len(tasks)} usable tasks in {directory}")
    wrapped = tasks[:count]
    return [
        Task(task.path, task.prefix, task.line, task.crossFile, task.others, tuple(chain.from_iterable(repos[(index + 1 + offset) % len(repos)] for offset in range(FOREIGN_REPOS))))
        for index, task in enumerate(wrapped)
    ]


def commonDepth(path: str, target: str) -> int:
    """Leading directories two paths share."""
    return len(list(takewhile(lambda pair: pair[0] == pair[1], zip(PurePosixPath(path).parent.parts, PurePosixPath(target).parent.parts))))


class FileCache:
    """Files as tokens, encoded once per task whatever the context length."""

    def __init__(self, encoder: Encoder):
        self.encoder = encoder
        self.cache: dict[str, list[int]] = {}

    def ids(self, path: str, content: str) -> list[int]:
        if path not in self.cache:
            self.cache[path] = [*self.encoder.header(path), *self.encoder.encode(content)]
        return self.cache[path]


def selectFiles(cache: FileCache, files: Sequence[tuple[str, str]], budget: int, maxFile: int) -> list[list[int]]:
    """Files in the given order while they fit in `budget` tokens; a file that is too long, or does not fit, is skipped."""
    selected: list[list[int]] = []
    used = 0
    candidates = (file for file in files if len(file[1]) <= maxFile * CHARS_PER_TOKEN_LIMIT)
    for path, content in list(candidates)[:MAX_ENCODED]:
        ids = cache.ids(path, content)
        if len(ids) > maxFile or used + len(ids) > budget:
            continue
        selected.append(ids)
        used += len(ids)
        if budget - used < STOP_SHARE * budget:
            break
    return selected


def prompts(encoder: Encoder, cache: FileCache, task: Task, split: tuple[list[int], list[int]], length: int) -> dict[str, list[int]]:
    """The three prompts for one length. The file part is the same in all of them, so only the context in front differs."""
    prefix, line = split
    own = [*encoder.header(task.path), *prefix[-(length // PREFIX_SHARE) :]]
    budget = length - 1 - len(own) - len(line)
    maxFile = max(length // MAX_FILE_SHARE, MIN_FILE_LIMIT)
    nearest = sorted(task.others, key=lambda file: (-commonDepth(file[0], task.path), file[0]))
    repo = selectFiles(cache, nearest, budget, maxFile)
    size = sum(map(len, repo))
    foreign = selectFiles(cache, task.foreign, size, maxFile)
    return {
        "none": [encoder.tag, *own],
        "repo": [encoder.tag, *chain.from_iterable(reversed(repo)), *own],  # nearest file last, next to the one being written
        "foreign": [encoder.tag, *chain.from_iterable(foreign), *own],
    }


def summarize(scores: list[tuple[float, bool]]) -> dict[str, float]:
    if not scores:
        return {"tasks": 0, "exact": 0.0, "loss": 0.0}
    return {"tasks": len(scores), "exact": statistics.fmean(float(exact) for _, exact in scores), "loss": statistics.fmean(loss for loss, _ in scores)}


def evaluate(model: Model, saved: dict, language: str, args: argparse.Namespace, device: torch.device) -> dict:
    useLanguage(model, saved, language)
    encoder = Encoder(language, tokenizerFor(args.checkpoint, saved))
    maskFor = {length: buildMasks(length, model.cfg.window, device) for length in args.lengths}
    scores = {length: {condition: [] for condition in CONDITIONS} for length in args.lengths}  # (loss, exact, crossFile, context tokens)
    for task in buildTasks(args.data / language, args.tasks):
        split = splitValue(encoder, task.prefix, task.line)
        if split is None or len(split[1]) > MAX_LINE_TOKENS:
            continue
        cache = FileCache(encoder)
        for length in args.lengths:
            for condition, prompt in prompts(encoder, cache, task, split, length).items():
                loss, exact = continuationScore(model, prompt, split[1], maskFor[length], length)
                scores[length][condition].append((loss, exact, task.crossFile, len(prompt)))
    return {
        str(length): {
            condition: {
                "all": summarize([(loss, exact) for loss, exact, _, _ in found]),
                "crossFile": summarize([(loss, exact) for loss, exact, cross, _ in found if cross]),
                "meanPromptTokens": statistics.fmean(size for *_, size in found) if found else 0.0,
            }
            for condition, found in byCondition.items()
        }
        for length, byCondition in scores.items()
    }


def printTable(language: str, results: dict) -> None:
    print(f"\n{language}   (exact match / loss in nats)")
    print(f"{'length':<8}{'context':<9}{'prompt':>9}{'all':>9}{'':>14}{'cross-file':>12}{'':>12}")
    for length, byCondition in results.items():
        for condition, entry in byCondition.items():
            everything, cross = entry["all"], entry["crossFile"]
            print(f"{int(length):<8}{condition:<9}{entry['meanPromptTokens']:>9,.0f}{everything['tasks']:>7}  {everything['exact']:>5.1%} /{everything['loss']:5.2f}{cross['tasks']:>8}  {cross['exact']:>5.1%} /{cross['loss']:5.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "packed")
    parser.add_argument("--languages", nargs="+", default=["go", "python", "rust", "typescript"])
    parser.add_argument("--tasks", type=int, default=100, help="lines per language (one per repository)")
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 32768])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    if any(length % 128 for length in args.lengths):
        raise SystemExit("--lengths must be multiples of 128 (FlexAttention block size)")
    device = torch.device("cuda")
    model, saved = loadForInference(args.checkpoint)
    model.to(device).eval()
    results = {}
    for language in args.languages:
        results[language] = evaluate(model, saved, language, args, device)
        printTable(language, results[language])
    output = args.output or ROOT / "results" / f"repo-{datetime.now():%Y%m%d-%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "tasks": args.tasks, "languages": results}, indent=2))
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
