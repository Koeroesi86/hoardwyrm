#!/usr/bin/env python3
"""Greedy pass@1 (and pass@N with --samples) on HumanEval (Python) and its MultiPL-E translations, running the solutions in a sandbox.

  python scripts/eval-pass.py fetch                     # once: writes data/benchmarks/tasks/<language>.jsonl
  python scripts/eval-pass.py check                     # HumanEval's reference solutions must pass: tests the setup
  python scripts/eval-pass.py run --checkpoint checkpoints/<run>/step-XXXXXXXX.pt

These tasks are for evaluation only: never train on them (scripts/self-train-data.py refuses them).
A small pretrained model will score near zero; use the number to compare checkpoints.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from tokenizers import Tokenizer

from hoardwyrm.encoding import tokenizerFor
from hoardwyrm.generate import continueIds, loadForInference, useLanguage
from hoardwyrm.model import Model
from hoardwyrm.sandbox import passes, requireRunner
from hoardwyrm.tasks import PYTHON_STOPS, cutAtStop, program, promptText, readTasks

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "data" / "benchmarks" / "tasks"
TOKENIZER = ROOT / "tokenizer" / "tokenizer.json"


def humanEvalTask(row: dict) -> dict:
    tests = f"{row['test']}\ncheck({row['entry_point']})\n"
    return {"id": row["task_id"], "prompt": row["prompt"], "tests": tests, "stop": PYTHON_STOPS, "solution": row["canonical_solution"]}


def multiplETask(row: dict) -> dict:
    return {"id": row["name"], "prompt": row["prompt"], "tests": row["tests"], "stop": list(row["stop_tokens"])}


# language -> (dataset repo, parquet name pattern, row converter)
SOURCES = {
    "python": ("openai/openai_humaneval", "openai_humaneval/*.parquet", humanEvalTask),
    "typescript": ("nuprl/MultiPL-E", "humaneval-ts/*.parquet", multiplETask),
    "go": ("nuprl/MultiPL-E", "humaneval-go/*.parquet", multiplETask),
    "rust": ("nuprl/MultiPL-E", "humaneval-rs/*.parquet", multiplETask),
}


def fetchLanguage(language: str) -> None:
    from fnmatch import fnmatch

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    repo, pattern, convert = SOURCES[language]
    names = [name for name in HfApi().list_repo_files(repo, repo_type="dataset") if fnmatch(name, pattern)]
    rows = [convert(row) for name in names for row in pq.read_table(hf_hub_download(repo, name, repo_type="dataset")).to_pylist()]
    (TASKS / f"{language}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"{language}: {len(rows)} tasks")


def fetch(args: argparse.Namespace) -> None:
    TASKS.mkdir(parents=True, exist_ok=True)
    for language in args.languages:
        fetchLanguage(language)


def checkLanguage(language: str, args: argparse.Namespace) -> list[str]:
    """Run the reference solutions the way generated ones are run; returns the ids that fail."""
    tasks = [task for task in readTasks(TASKS / f"{language}.jsonl") if "solution" in task][: args.limit]
    if not tasks:
        raise SystemExit(f"no reference solutions for {language}: only HumanEval (python) has them; run `fetch` again if its file is older than `check`")
    requireRunner(language, args.toolchain)
    failed = [task["id"] for task in tasks if not passes(language, program(task, task["solution"]), args.toolchain)]
    print(f"{language}: {len(tasks) - len(failed)} of {len(tasks)} reference solutions pass", flush=True)
    return failed


def check(args: argparse.Namespace) -> None:
    failed = [identifier for language in args.languages for identifier in checkLanguage(language, args)]
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


def solves(model: Model, tokenizer: Tokenizer, language: str, task: dict, args: argparse.Namespace, sample: int = 0) -> bool:
    """Sample 0 is greedy; later ones are drawn at --temperature with the sample number as the seed."""
    prompt = [tokenizer.token_to_id(f"<|lang:{language}|>"), *tokenizer.encode(promptText(language, task), add_special_tokens=False).ids]
    if len(prompt) + args.maxNew > args.seqLen:
        return False  # counted as unsolved
    eos = tokenizer.token_to_id("<|endoftext|>")

    def isDone(new: list[int]) -> bool:
        text = tokenizer.decode(new)
        return new[-1] == eos or cutAtStop(text, task["stop"]) != text

    temperature = args.temperature if sample else 0.0
    generator = torch.Generator(model.embed.weight.device).manual_seed(sample) if sample else None
    new = continueIds(model, prompt, args.seqLen, args.maxNew, isDone, temperature, generator)
    completion = tokenizer.decode([token for token in new if token != eos])
    return passes(language, program(task, completion), args.toolchain)


def evaluate(model: Model, saved: dict, tokenizer: Tokenizer, language: str, args: argparse.Namespace) -> dict:
    useLanguage(model, saved, language)
    tasks = readTasks(TASKS / f"{language}.jsonl")[: args.limit]
    solved = [task["id"] for task in tasks if solves(model, tokenizer, language, task, args)]
    result = {"tasks": len(tasks), "passAt1": len(solved) / len(tasks), "solved": solved}
    if not args.samples:
        return result
    # any() stops at the first sample that passes
    sampled = [task["id"] for task in tasks if any(solves(model, tokenizer, language, task, args, sample) for sample in range(1, args.samples + 1))]
    return {**result, "samples": args.samples, "temperature": args.temperature, "passAtSamples": len(sampled) / len(tasks), "solvedBySampling": sampled}


def run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    for language in args.languages:
        requireRunner(language, args.toolchain)
    device = torch.device("cuda")
    model, saved = loadForInference(args.checkpoint)
    model.to(device).eval()
    tokenizer = Tokenizer.from_file(str(tokenizerFor(args.checkpoint, saved) or TOKENIZER))
    results = {language: evaluate(model, saved, tokenizer, language, args) for language in args.languages}
    for language, entry in results.items():
        sampled = f"   pass@{entry['samples']} {entry['passAtSamples']:.1%}" if "samples" in entry else ""
        print(f"{language:<12}{entry['tasks']:>6} tasks   pass@1 {entry['passAt1']:.1%}{sampled}")
    output = args.output or ROOT / "results" / f"pass-{datetime.now():%Y%m%d-%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "languages": results}, indent=2))
    print(f"\nWrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for name, handler, languages in (("fetch", fetch, list(SOURCES)), ("check", check, ["python"]), ("run", run, list(SOURCES))):
        command = commands.add_parser(name)
        command.add_argument("--languages", nargs="+", choices=SOURCES, default=languages)
        command.set_defaults(handler=handler)
    for command in (commands.choices["check"], commands.choices["run"]):
        command.add_argument("--limit", type=int, default=None, help="only the first N tasks per language")
        command.add_argument("--toolchain", type=Path, nargs="+", default=[], help="toolchain directories outside /usr (their bin/ is added to PATH)")
    runner = commands.choices["run"]
    runner.add_argument("--checkpoint", type=Path, required=True)
    runner.add_argument("--seq-len", dest="seqLen", type=int, default=2048)
    runner.add_argument("--max-new", dest="maxNew", type=int, default=384)
    runner.add_argument("--samples", type=int, default=0, help="also report pass@N: N sampled solutions per task, solved if any passes")
    runner.add_argument("--temperature", type=float, default=0.8, help="for --samples")
    runner.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
