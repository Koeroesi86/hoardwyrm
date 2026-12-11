#!/usr/bin/env python3
"""Reasoning probes for a base model: predict what a function returns, and tell a line from a broken copy of it.

  python scripts/eval-reasoning.py --checkpoint checkpoints/<run>/step-XXXXXXXX.pt

output  Small generated Python functions, one kind per row from copying the argument to a loop. The prompt ends with
        `assert f(7) ==` and the model has to write the value. The control hides the function body, so the gap between the
        two is what the model took from reading the code.
bug     A line from a file of an eval repository (data/packed, never seen in training) and a copy with one operator swapped
        (the swaps of scripts/data-synth.py). The model "picks" the one it finds more likely, together with the lines after
        it; guessing gets 50%. The control drops the file before the line, so it shows how far habit alone gets (`==` is more
        common than `!=`). A few swaps do not change behaviour.

The tasks are the same on every run while the code, data/packed and --tasks are unchanged. Each score is one forward pass
(no generation, no generated code is run).
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import importlib.util
import json
import random
import statistics
import zlib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
import torch

from hoardwyrm.encoding import Encoder, splitValue, tokenizerFor
from hoardwyrm.generate import continuationScore, loadForInference, useLanguage
from hoardwyrm.model import Model, buildMasks

ROOT = Path(__file__).resolve().parent.parent
HIDDEN_BODY = "    ...\n"
LINES_BEFORE = 5  # a bug line needs this much of its file before it
LINES_AFTER = 5  # scored together with the line: later uses can show which version is right
MAX_SCORED_TOKENS = 192


def loadScript(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", ""), ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


synth = loadScript("data-synth")


@dataclass(frozen=True)
class OutputTask:
    body: str
    argument: int
    answer: str


def copyTask(rng: random.Random) -> OutputTask:
    x = rng.randint(2, 99)
    return OutputTask("    return x\n", x, str(x))


def addTask(rng: random.Random) -> OutputTask:
    x, k = rng.randint(2, 49), rng.randint(2, 49)
    return OutputTask(f"    return x + {k}\n", x, str(x + k))


def chainTask(rng: random.Random) -> OutputTask:
    x, k, m, n = rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 5), rng.randint(1, 9)
    return OutputTask(f"    a = x + {k}\n    b = a * {m}\n    return b - {n}\n", x, str((x + k) * m - n))


def branchTask(rng: random.Random) -> OutputTask:
    x, limit, k = rng.randint(10, 89), rng.randint(10, 89), rng.randint(2, 9)
    return OutputTask(f"    if x > {limit}:\n        return x - {k}\n    return x + {k}\n", x, str(x - k if x > limit else x + k))


def loopTask(rng: random.Random) -> OutputTask:
    x, times, k = rng.randint(2, 20), rng.randint(2, 5), rng.randint(2, 9)
    return OutputTask(f"    for _ in range({times}):\n        x += {k}\n    return x\n", x, str(x + times * k))


def indexTask(rng: random.Random) -> OutputTask:
    items = rng.sample(range(10, 100), 5)
    x = rng.randrange(len(items))
    return OutputTask(f"    items = {items}\n    return items[x]\n", x, str(items[x]))


# kind -> builder, easiest first
KINDS: dict[str, Callable[[random.Random], OutputTask]] = {
    "copy": copyTask, "add": addTask, "chain": chainTask, "branch": branchTask, "loop": loopTask, "index": indexTask,
}


def outputTasks(kind: str, count: int) -> list[OutputTask]:
    rng = random.Random(zlib.crc32(kind.encode()))
    return [KINDS[kind](rng) for _ in range(count)]


def outputPrefix(body: str, argument: int) -> str:
    return f"def f(x):\n{body}\nassert f({argument}) =="


def summarize(scores: list[tuple[float, bool]]) -> dict[str, float]:
    return {"exact": statistics.fmean(float(exact) for _, exact in scores), "loss": statistics.fmean(loss for loss, _ in scores)}


def scoreOutput(model: Model, encoder: Encoder, task: OutputTask, body: str, masks: dict, seqLen: int) -> tuple[float, bool]:
    split = splitValue(encoder, outputPrefix(body, task.argument), f" {task.answer}\n")
    if not split:
        raise SystemExit(f"the tokenizer merges the answer into the prompt: {task}")
    prompt = [encoder.tag, *encoder.header("main.py"), *split[0]]
    return continuationScore(model, prompt, split[1], masks, seqLen)


def evaluateKind(model: Model, encoder: Encoder, kind: str, masks: dict, args: argparse.Namespace) -> dict:
    tasks = outputTasks(kind, args.tasks)
    read = [scoreOutput(model, encoder, task, task.body, masks, args.seqLen) for task in tasks]
    hidden = [scoreOutput(model, encoder, task, HIDDEN_BODY, masks, args.seqLen) for task in tasks]
    return {"tasks": len(tasks), "code": summarize(read), "hidden": summarize(hidden)}


def evaluateOutput(model: Model, saved: dict, masks: dict, args: argparse.Namespace) -> dict:
    useLanguage(model, saved, "python")
    encoder = Encoder("python", tokenizerFor(args.checkpoint, saved))
    results = {}
    for kind in KINDS:
        results[kind] = evaluateKind(model, encoder, kind, masks, args)
        entry = results[kind]
        print(f"output {kind:<8} exact {entry['code']['exact']:6.1%} (hidden {entry['hidden']['exact']:6.1%})   "
              f"loss {entry['code']['loss']:6.3f} (hidden {entry['hidden']['loss']:6.3f})", flush=True)
    return results


@dataclass(frozen=True)
class BugTask:
    path: str
    before: str  # the file up to the line break in front of the line
    right: str  # that line break, the line and the lines after it
    wrong: str  # the same with one operator of the line swapped


def fileBugTask(path: str, content: str, language: str, rng: random.Random) -> BugTask | None:
    lines = content.split("\n")
    found = [item for item in synth.candidates(lines, synth.LANGUAGES[language]) if item[0] >= LINES_BEFORE]
    if not found:
        return None
    number, old, new = rng.choice(found)
    before = "\n".join(lines[:number]).rstrip("\r\n")
    right = "\n".join(lines[: number + 1 + LINES_AFTER])[len(before) :]
    changed = [*lines[:number], lines[number].replace(old, new, 1), *lines[number + 1 : number + 1 + LINES_AFTER]]
    return BugTask(path, before, right, "\n".join(changed)[len(before) :])


def repoBugTask(row: dict, language: str) -> BugTask | None:
    rng = random.Random(zlib.crc32(row["repo"].encode()))
    files = list(zip(row["paths"], row["contents"]))
    rng.shuffle(files)
    found = (fileBugTask(path, content, language, rng) for path, content in files)
    return next((task for task in found if task), None)


def evalRows(directory: Path) -> Iterator[dict]:
    shards = sorted(directory.glob("pack-*.parquet"))
    if not shards:
        raise SystemExit(f"no packed shards in {directory}")
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=["repo", "split", "paths", "contents"]):
            yield from (row for row in batch.to_pylist() if row["split"] == "eval")


def bugTasks(rows: Iterable[dict], language: str) -> Iterator[BugTask]:
    """One task per repository that has a line to break."""
    return (task for task in (repoBugTask(row, language) for row in rows) if task)


def totalLoss(model: Model, prompt: list[int], continuation: list[int], masks: dict, seqLen: int) -> float:
    """Summed, not mean: the two versions can differ in length."""
    return continuationScore(model, prompt, continuation, masks, seqLen)[0] * len(continuation)


def picksRight(model: Model, encoder: Encoder, task: BugTask, before: str, masks: dict, seqLen: int) -> bool | None:
    """None when a version cannot be split from the text before it, or is too long."""
    splits = [splitValue(encoder, before, text) for text in (task.right, task.wrong)]
    if not all(splits) or any(len(split[1]) > MAX_SCORED_TOKENS for split in splits):
        return None
    start = [encoder.tag, *encoder.header(task.path)]
    losses = [
        totalLoss(model, [*start, *prefix[-(seqLen - len(start) - len(text)) :]], text, masks, seqLen)
        for prefix, text in splits
    ]
    return losses[0] < losses[1]


def bugPair(model: Model, encoder: Encoder, task: BugTask, masks: dict, seqLen: int) -> tuple[bool, bool] | None:
    """(picked right with the file, picked right without it)."""
    withFile = picksRight(model, encoder, task, task.before, masks, seqLen)
    # an empty `before` cannot be split off, so the control keeps one line break
    alone = picksRight(model, encoder, task, "\n", masks, seqLen)
    return None if withFile is None or alone is None else (withFile, alone)


def evaluateBugs(model: Model, saved: dict, language: str, masks: dict, args: argparse.Namespace) -> dict:
    useLanguage(model, saved, language)
    encoder = Encoder(language, tokenizerFor(args.checkpoint, saved))
    scored = (bugPair(model, encoder, task, masks, args.seqLen) for task in bugTasks(evalRows(args.data / language), language))
    done = list(islice((pair for pair in scored if pair), args.tasks))
    if not done:
        raise SystemExit(f"no bug tasks in {args.data / language}")
    entry = {"tasks": len(done), "withFile": statistics.fmean(map(float, (pair[0] for pair in done))), "lineOnly": statistics.fmean(map(float, (pair[1] for pair in done)))}
    print(f"bug    {language:<11}{entry['tasks']:>4} tasks   with file {entry['withFile']:6.1%}   line only {entry['lineOnly']:6.1%}", flush=True)
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "packed")
    parser.add_argument("--languages", nargs="+", choices=sorted(synth.LANGUAGES), default=sorted(synth.LANGUAGES), help="for the bug probe")
    parser.add_argument("--tasks", type=int, default=100, help="tasks per kind and per language")
    parser.add_argument("--seq-len", dest="seqLen", type=int, default=1024)
    parser.add_argument("--device", default="cuda", help="cpu works, slowly")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available (--device cpu runs without it)")
    if args.seqLen % 128:
        raise SystemExit("--seq-len must be a multiple of 128 (FlexAttention block size)")
    device = torch.device(args.device)
    model, saved = loadForInference(args.checkpoint)
    model.to(device).eval()
    masks = buildMasks(args.seqLen, model.cfg.window, device)
    results = {
        "checkpoint": str(args.checkpoint), "seqLen": args.seqLen, "device": args.device,
        "output": evaluateOutput(model, saved, masks, args),
        "bug": {language: evaluateBugs(model, saved, language, masks, args) for language in args.languages},
    }
    output = args.output or ROOT / "results" / f"reasoning-{datetime.now():%Y%m%d-%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
