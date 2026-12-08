#!/usr/bin/env python3
"""Fill-in-the-middle on single lines of eval repositories: exact match of the greedy completion, and the loss of the true line.

  python scripts/eval-fim.py --checkpoint checkpoints/<run>/step-XXXXXXXX.pt

The tasks come from data/packed (split "eval", repositories never seen in training), one line per repository, and are the same on
every run as long as data/packed, --tasks and --seq-len are unchanged. The loss moves earlier than the exact-match rate, which is
expected to be low for models this small.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import importlib.util
import json
import math
import random
import zlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
import torch

from hoardwyrm.generate import continuationLoss, continueIds, loadForInference, useLanguage
from hoardwyrm.model import Model, buildMasks

ROOT = Path(__file__).resolve().parent.parent
MIN_LINES = 5
LINE_CHARS = range(8, 121)
MAX_NEW = 64


def tokenizeModule():
    """scripts/data-tokenize.py, for the document format the model was trained on."""
    spec = importlib.util.spec_from_file_location("dataTokenize", ROOT / "scripts" / "data-tokenize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Task:
    path: str
    prefix: str
    line: str  # with its newline: the middle to produce
    suffix: str


def lineTask(path: str, content: str, rng: random.Random) -> Task | None:
    lines = content.splitlines(keepends=True)
    eligible = [number for number, line in enumerate(lines) if len(line.strip()) in LINE_CHARS and line.endswith("\n")]
    if len(lines) < MIN_LINES or not eligible:
        return None
    chosen = rng.choice(eligible)
    return Task(path, "".join(lines[:chosen]), lines[chosen], "".join(lines[chosen + 1 :]))


def repoTask(row: dict) -> Task | None:
    rng = random.Random(zlib.crc32(row["repo"].encode()))
    files = list(zip(row["paths"], row["contents"]))
    rng.shuffle(files)
    found = (lineTask(path, content, rng) for path, content in files)
    return next((task for task in found if task), None)


def shardTasks(shard: Path, count: int) -> Iterator[Task]:
    rows = pq.read_table(shard, columns=["repo", "split", "paths", "contents"]).to_pylist()
    found = (repoTask(row) for row in rows if row["split"] == "eval")
    return (task for task, _ in zip((task for task in found if task), range(count)))


def buildTasks(directory: Path, count: int) -> list[Task]:
    shards = sorted(directory.glob("pack-*.parquet"))
    if not shards:
        raise SystemExit(f"no packed shards in {directory}")
    perShard = math.ceil(count / len(shards))
    return [task for shard in shards for task in shardTasks(shard, perShard)][:count]


class Encoder:
    def __init__(self, language: str):
        self.module = tokenizeModule()
        self.tokenizer = self.module.loadTokenizer()
        self.module.initSpecials()
        self.tag = self.tokenizer.token_to_id(f"<|lang:{language}|>")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(self.module.sanitize(text, Counter()), add_special_tokens=False).ids

    def prompt(self, task: Task, budget: int) -> list[int]:
        """The training format (tag, header, prefix, suffix, middle marker), keeping the text nearest the line."""
        special = self.module.SPECIAL
        header = self.encode(f"\n### file: {task.path}\n")
        room = budget - len(header) - 4
        suffix = self.encode(task.suffix)[: room // 4]
        before = self.encode(task.prefix)
        prefix = before[max(0, len(before) - (room - len(suffix))) :]
        return [self.tag, *header, special["fimPrefix"], *prefix, special["fimSuffix"], *suffix, special["fimMiddle"]]


def runTask(model: Model, encoder: Encoder, task: Task, masks: dict, seqLen: int) -> tuple[bool, float] | None:
    """(exact match, loss of the true line); None when the line is too long in tokens."""
    middle = encoder.encode(task.line)
    if len(middle) > MAX_NEW:
        return None
    prompt = encoder.prompt(task, seqLen - MAX_NEW)
    eos = encoder.module.SPECIAL["eos"]

    def isDone(new: list[int]) -> bool:
        return new[-1] == eos or "\n" in encoder.tokenizer.decode(new)

    new = continueIds(model, prompt, masks, seqLen, MAX_NEW, isDone)
    produced = encoder.tokenizer.decode([token for token in new if token != eos]).split("\n")[0]
    return produced.rstrip() == task.line.rstrip(), continuationLoss(model, prompt, middle, masks, seqLen)


def evaluate(model: Model, saved: dict, language: str, masks: dict, args: argparse.Namespace) -> dict:
    useLanguage(model, saved, language)
    encoder = Encoder(language)
    results = (runTask(model, encoder, task, masks, args.seqLen) for task in buildTasks(args.data / language, args.tasks))
    done = [result for result in results if result]
    return {"tasks": len(done), "exact": sum(exact for exact, _ in done) / len(done), "loss": sum(loss for _, loss in done) / len(done)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "packed")
    parser.add_argument("--languages", nargs="+", default=["go", "python", "rust", "typescript"])
    parser.add_argument("--tasks", type=int, default=200, help="lines per language")
    parser.add_argument("--seq-len", dest="seqLen", type=int, default=2048)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    if args.seqLen % 128:
        raise SystemExit("--seq-len must be a multiple of 128 (FlexAttention block size)")
    device = torch.device("cuda")
    model, saved = loadForInference(args.checkpoint)
    model.to(device).eval()
    masks = buildMasks(args.seqLen, model.cfg.window, device)
    results = {language: evaluate(model, saved, language, masks, args) for language in args.languages}
    print(f"{'language':<12}{'tasks':>8}{'exact':>9}{'loss':>9}")
    for language, entry in results.items():
        print(f"{language:<12}{entry['tasks']:>8}{entry['exact']:>9.1%}{entry['loss']:>9.3f}")
    output = args.output or ROOT / "results" / f"fim-{datetime.now():%Y%m%d-%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "seqLen": args.seqLen, "languages": results}, indent=2))
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
