#!/usr/bin/env python3
"""Long-context retrieval: does the model use a fact that is far back in its context?

  python scripts/eval-retrieval.py --checkpoint checkpoints/<run>/step-XXXXXXXX.pt

Each task is a stretch of eval code (whole files from data/packed, split "eval", the training document format) with one extra
file hidden in it that defines a constant under a random name, for example `LIMIT_QXVT = 48213`. The text ends with a test file
that imports the constant and compares it with a number. The model has to write the number it saw `depth` of the way into
the text. Reported for each context length and depth: how often the greedy completion is exactly the value, and the loss of the true
value in nats. A control run of the same text without the hidden file gives the loss of guessing (the value is random, so
exact match there is chance); the gap is what the context contributed.

Lengths longer than the model has been trained on are expected to fail: the 32k and 128k stages come last (docs/training.md).
Speed (estimate, not measured): one forward pass per task and depth, no generation, so a 128k pass takes seconds, not minutes.
Memory at 128k without training state is also not measured yet.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import random
import statistics
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from itertools import accumulate, chain
from pathlib import Path

import pyarrow.parquet as pq
import torch

from hoardwyrm.encoding import Encoder
from hoardwyrm.generate import continuationScore, loadForInference, useLanguage
from hoardwyrm.model import Model, buildMasks

ROOT = Path(__file__).resolve().parent.parent
POOL_CHARS_PER_TOKEN = 16  # eval text loaded per token of the longest context and task: code is about 4 characters a token, and long files are skipped
MIN_FILL = 0.9  # share of the haystack budget that must be filled with real files
STOP_SHARE = 0.01  # stop adding files when less than this share of the budget is left
MAX_FILE_SHARE = 8  # files longer than 1/8 of the context are left out, so the text is many files, not one
MIN_FILE_LIMIT = 2048  # ...but never below this many tokens, or short contexts would have no files to use
NAME_PREFIXES = ("LIMIT", "BUDGET", "QUOTA", "SEED", "RETRIES", "CAPACITY", "TIMEOUT")
VALUES = range(10_000, 100_000)


@dataclass(frozen=True)
class Template:
    needlePath: str
    needle: str  # {name} {value}
    queryPath: str
    query: str  # {name}; ends where the value starts


# One entry per language: adding a language means adding its template here.
TEMPLATES = {
    "python": Template(
        "constants.py", "{name} = {value}\n",
        "test_constants.py", "from constants import {name}\n\n\ndef test_value():\n    assert {name} ==",
    ),
    "typescript": Template(
        "constants.ts", "export const {name} = {value};\n",
        "constants.test.ts", 'import { {name} } from "./constants";\n\nconsole.assert({name} ===',
    ),
    "go": Template(
        "constants.go", "package main\n\nconst {name} = {value}\n",
        "constants_test.go", 'package main\n\nimport "testing"\n\nfunc TestValue(t *testing.T) {\n\tif {name} !=',
    ),
    "rust": Template(
        "constants.rs", "pub const {name}: u32 = {value};\n",
        "tests.rs", "use crate::constants::{name};\n\n#[test]\nfn value() {\n    assert_eq!({name},",
    ),
}


@dataclass(frozen=True)
class Case:
    needle: list[int]  # the hidden file, header included
    query: list[int]  # the test file up to the value
    value: list[int]  # the value's tokens


def render(text: str, name: str, value: str = "") -> str:
    """Fill {name} and {value} without touching the other braces of code."""
    return text.replace("{name}", name).replace("{value}", value)


def splitValue(encoder: Encoder, query: str, value: str) -> tuple[list[int], list[int]] | None:
    """The query's tokens and the value's, tokenized together as they would be in a file; None if the boundary merges a token."""
    before, whole = encoder.encode(query), encoder.encode(query + value)
    return (before, whole[len(before) :]) if whole[: len(before)] == before and len(whole) > len(before) else None


def makeCase(encoder: Encoder, template: Template, language: str, index: int) -> Case | None:
    """The same case for every length and depth: its random name and value depend only on the language and the index."""
    rng = random.Random(zlib.crc32(f"{language}:{index}".encode()))
    name = f"{rng.choice(NAME_PREFIXES)}_{''.join(rng.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ', k=5))}"
    value = str(rng.choice(VALUES))
    split = splitValue(encoder, render(template.query, name), f" {value}")
    if split is None:
        return None
    needle = [*encoder.header(template.needlePath), *encoder.encode(render(template.needle, name, value))]
    return Case(needle, [*encoder.header(template.queryPath), *split[0]], split[1])


def shardRepos(shard: Path) -> Iterator[list[tuple[str, str]]]:
    rows = pq.read_table(shard, columns=["split", "paths", "contents"]).to_pylist()
    return (list(zip(row["paths"], row["contents"])) for row in rows if row["split"] == "eval")


def evalRepos(directory: Path, chars: int) -> list[list[tuple[str, str]]]:
    """Eval repositories, as (path, content) lists in shard order, until they hold `chars` characters."""
    shards = sorted(directory.glob("pack-*.parquet"))
    if not shards:
        raise SystemExit(f"no packed shards in {directory}")
    enough = list(takeUntil(chain.from_iterable(shardRepos(shard) for shard in shards), chars))
    if sum(len(content) for repo in enough for _, content in repo) < chars:
        raise SystemExit(f"{directory} has less than {chars:,} characters of eval text")
    return enough


def takeUntil(repos: Iterator[list[tuple[str, str]]], chars: int) -> Iterator[list[tuple[str, str]]]:
    total = 0
    for repo in repos:
        yield repo
        total += sum(len(content) for _, content in repo)
        if total >= chars:
            return


def haystackFiles(encoder: Encoder, repos: list[list[tuple[str, str]]], start: int, budget: int, maxFile: int) -> list[list[int]]:
    """Whole files (header and content as tokens), repository by repository from `start` on and wrapping around, up to `budget`
    tokens. A file that is too long, or does not fit, is skipped."""
    files: list[list[int]] = []
    used = 0
    for path, content in chain.from_iterable(repos[start:] + repos[:start]):
        ids = [*encoder.header(path), *encoder.encode(content)]
        if len(ids) > maxFile or used + len(ids) > budget:
            continue
        files.append(ids)
        used += len(ids)
        if budget - used < STOP_SHARE * budget:
            break
    if used < MIN_FILL * budget:
        raise SystemExit(f"only {used:,} of {budget:,} tokens of eval text found: raise the amount loaded or use shorter lengths")
    return files


def assemble(tag: int, files: list[list[int]], needle: list[int] | None, depth: float, query: list[int]) -> list[int]:
    """The tag, the files, the hidden file at the file boundary nearest `depth` (0 = first, 1 = last) of the text, then the query.
    Without a needle this is the control."""
    boundaries = [0, *accumulate(len(ids) for ids in files)]
    index = min(range(len(boundaries)), key=lambda position: abs(boundaries[position] - depth * boundaries[-1]))
    placed = files if needle is None else [*files[:index], needle, *files[index:]]
    return [tag, *chain.from_iterable(placed), *query]


def summarize(scores: list[tuple[float, bool]]) -> dict[str, float]:
    return {"exact": statistics.fmean(float(exact) for _, exact in scores), "loss": statistics.fmean(loss for loss, _ in scores)}


def evaluateLength(model: Model, encoder: Encoder, cases: list[Case], repos: list, length: int, args: argparse.Namespace, device: torch.device) -> dict:
    masks = buildMasks(length, model.cfg.window, device)
    control: list[tuple[float, bool]] = []
    byDepth: dict[float, list[tuple[float, bool]]] = {depth: [] for depth in args.depths}
    for number, case in enumerate(cases):
        budget = length - 1 - len(case.needle) - len(case.query) - len(case.value)
        files = haystackFiles(encoder, repos, number * len(repos) // len(cases), budget, max(length // MAX_FILE_SHARE, MIN_FILE_LIMIT))
        control.append(continuationScore(model, assemble(encoder.tag, files, None, 0.0, case.query), case.value, masks, length))
        for depth in args.depths:
            byDepth[depth].append(continuationScore(model, assemble(encoder.tag, files, case.needle, depth, case.query), case.value, masks, length))
    return {"control": summarize(control), "depths": {str(depth): summarize(scores) for depth, scores in byDepth.items()}}


def evaluate(model: Model, saved: dict, language: str, args: argparse.Namespace, device: torch.device) -> dict:
    useLanguage(model, saved, language)
    encoder = Encoder(language)
    cases = [case for case in (makeCase(encoder, TEMPLATES[language], language, index) for index in range(args.tasks)) if case]
    if not cases:
        raise SystemExit(f"no usable cases for {language}")
    repos = evalRepos(args.data / language, args.tasks * max(args.lengths) * POOL_CHARS_PER_TOKEN)
    return {str(length): evaluateLength(model, encoder, cases, repos, length, args, device) for length in args.lengths}


def printTable(language: str, results: dict, depths: list[float]) -> None:
    print(f"\n{language}   (exact match / loss in nats; the control has no hidden file)")
    print(f"{'length':<9}{'control':>14}" + "".join(f"{f'depth {depth:g}':>14}" for depth in depths))
    for length, entry in results.items():
        cells = [entry["control"], *(entry["depths"][str(depth)] for depth in depths)]
        print(f"{int(length):<9}" + "".join(f"{cell['exact']:>8.0%} /{cell['loss']:5.2f}" for cell in cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "packed")
    parser.add_argument("--languages", nargs="+", choices=TEMPLATES, default=list(TEMPLATES))
    parser.add_argument("--tasks", type=int, default=10, help="cases per language (each is run at every length and depth)")
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 32768, 131072])
    parser.add_argument("--depths", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    if any(length % 128 for length in args.lengths):
        raise SystemExit("--lengths must be multiples of 128 (FlexAttention block size)")
    if any(not 0 <= depth <= 1 for depth in args.depths):
        raise SystemExit("--depths must be between 0 and 1")
    device = torch.device("cuda")
    model, saved = loadForInference(args.checkpoint)
    model.to(device).eval()
    results = {}
    for language in args.languages:
        results[language] = evaluate(model, saved, language, args, device)
        printTable(language, results[language], args.depths)
    output = args.output or ROOT / "results" / f"retrieval-{datetime.now():%Y%m%d-%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "tasks": args.tasks, "languages": results}, indent=2))
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
