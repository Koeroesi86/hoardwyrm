#!/usr/bin/env python3
"""Self-training data: sample solutions with a checkpoint, keep the ones whose tests pass in the sandbox.

  python scripts/self-train-data.py --checkpoint <ckpt> --language rust --tasks my-tasks.jsonl

The tasks file (format: scripts/hoardwyrm/tasks.py) is yours to provide: write the tasks or take them from a source whose license
passes the project rule. Benchmark tasks are refused, and any program that matches a benchmark is dropped.

Output: data/synthetic/<language>/synthetic.parquet in the schema of data/filtered, train split only. To train on it, copy it to
data/filtered/<language>/ and re-run dedup, pack and tokenize.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import importlib.util
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from filters import BenchmarkIndex, contentHash
from hoardwyrm.generate import continueIds, loadForInference, useLanguage
from hoardwyrm.model import Model, buildMasks
from hoardwyrm.sandbox import passes, requireRunner
from hoardwyrm.tasks import EXTENSIONS, cutAtStop, program, promptText, readTasks

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS = ROOT / "data" / "benchmarks"
OUT = ROOT / "data" / "synthetic"
TOKENIZER = ROOT / "tokenizer" / "tokenizer.json"


def filteredSchema() -> pa.Schema:
    """The schema of data/filtered, from the script that writes it."""
    spec = importlib.util.spec_from_file_location("dataFilter", ROOT / "scripts" / "data-filter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SCHEMA


def samples(model: Model, tokenizer: Tokenizer, task: dict, masks: dict, args: argparse.Namespace, generator: torch.Generator) -> Iterator[str]:
    """Programs for one task, generated one at a time."""
    prompt = [tokenizer.token_to_id(f"<|lang:{args.language}|>"), *tokenizer.encode(promptText(args.language, task), add_special_tokens=False).ids]
    eos = tokenizer.token_to_id("<|endoftext|>")

    def isDone(new: list[int]) -> bool:
        text = tokenizer.decode(new)
        return new[-1] == eos or cutAtStop(text, task["stop"]) != text

    for _ in range(args.samples if len(prompt) + args.maxNew <= args.seqLen else 0):
        new = continueIds(model, prompt, masks, args.seqLen, args.maxNew, isDone, args.temperature, generator)
        yield program(task, tokenizer.decode([token for token in new if token != eos]))


def verified(candidates: Iterator[str], index: BenchmarkIndex, args: argparse.Namespace) -> list[str]:
    """Up to --keep different programs that pass their tests and match no benchmark."""
    kept: list[str] = []
    for candidate in candidates:
        if candidate in kept or index.matches(candidate) or not passes(args.language, candidate, args.toolchain):
            continue
        kept.append(candidate)
        if len(kept) == args.keep:
            break
    return kept


def row(task: dict, number: int, content: str, language: str) -> dict:
    digest = contentHash(content)
    return {
        "hexsha": digest, "language": language, "repo": f"synthetic:{task['id']}", "path": f"solution_{number}.{EXTENSIONS[language]}",
        "licenses": ["MIT"], "stars": 0, "size": len(content.encode()), "split": "train", "contentHash": digest, "content": content,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--language", choices=EXTENSIONS, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8, help="attempts per task")
    parser.add_argument("--keep", type=int, default=2, help="passing solutions kept per task")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seq-len", dest="seqLen", type=int, default=2048)
    parser.add_argument("--max-new", dest="maxNew", type=int, default=384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--toolchain", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    if args.tasks.resolve().is_relative_to(BENCHMARKS):
        raise SystemExit("benchmark tasks are for evaluation only")
    if not (BENCHMARKS / "items.jsonl").exists():
        raise SystemExit("run scripts/data-filter.py benchmarks first: the output is checked against the benchmarks")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    requireRunner(args.language, args.toolchain)
    device = torch.device("cuda")
    model, saved = loadForInference(args.checkpoint)
    model.to(device).eval()
    useLanguage(model, saved, args.language)
    masks = buildMasks(args.seqLen, model.cfg.window, device)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    index = BenchmarkIndex.load(BENCHMARKS / "items.jsonl")
    generator = torch.Generator(device).manual_seed(args.seed)
    tasks = readTasks(args.tasks)
    rows = [
        row(task, number, content, args.language)
        for task in tasks
        for number, content in enumerate(verified(samples(model, tokenizer, task, masks, args, generator), index, args))
    ]
    target = OUT / args.language / "synthetic.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=filteredSchema()), target, compression="zstd")
    print(f"{len(rows)} verified solutions for {len({item['repo'] for item in rows})} of {len(tasks)} tasks, wrote {target}")


if __name__ == "__main__":
    main()
