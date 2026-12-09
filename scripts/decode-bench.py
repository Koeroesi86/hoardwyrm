#!/usr/bin/env python3
"""Speed and memory of cached decoding, and whether it writes what the full-recompute decoder writes.

  python scripts/decode-bench.py --checkpoint checkpoints/<run>/step-XXXXXXXX.pt

For each prompt length (eval text from data/shards): seconds for the prompt pass, tokens per second while generating --new tokens, and
the peak GPU memory (the model, the cache and the prompt pass). With --compare the first --compare-tokens greedy tokens of a short
prompt are also made the slow way (the whole buffer re-run for every token) and counted as equal or not; bf16 rounding can flip a
near-tie, so a few differences late in the text are possible, a difference in the first tokens is a bug.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from hoardwyrm.decode import generate
from hoardwyrm.generate import loadForInference, useLanguage
from hoardwyrm.loader import LanguageStream
from hoardwyrm.model import Model, buildMasks

ROOT = Path(__file__).resolve().parent.parent
GIB = 1024**3


@torch.no_grad()
def recomputeIds(model: Model, prompt: list[int], length: int, count: int) -> list[int]:
    """The slow decoder: the whole buffer is run again for every new token."""
    device = model.embed.weight.device
    masks = buildMasks(length, model.cfg.window, device)
    buffer = F.pad(torch.tensor(prompt, device=device), (0, length - len(prompt)))[None]
    new: list[int] = []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for position in range(len(prompt), len(prompt) + count):
            logits = F.linear(model.encode(buffer, masks)[0, position - 1], model.embed.weight).float()
            buffer[0, position] = int(logits.argmax())
            new.append(int(buffer[0, position]))
    return new


def measure(model: Model, prompt: list[int], count: int) -> dict:
    device = model.embed.weight.device
    length = len(prompt) + count
    generate(model, prompt, length, 2, lambda new: False)  # warm-up: compiles the kernels for these shapes
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    generate(model, prompt, length, 1, lambda new: False)
    torch.cuda.synchronize()
    promptSeconds = time.perf_counter() - start
    start = time.perf_counter()
    generate(model, prompt, length, count, lambda new: False)
    torch.cuda.synchronize()
    total = time.perf_counter() - start
    return {
        "promptTokens": len(prompt), "newTokens": count, "promptSeconds": promptSeconds,
        "tokensPerSecond": (count - 1) / (total - promptSeconds), "peakGiB": torch.cuda.max_memory_allocated(device) / GIB,
    }


def compare(model: Model, prompt: list[int], count: int, length: int) -> dict:
    fast = generate(model, prompt, length, count, lambda new: False)
    slow = recomputeIds(model, prompt, length, count)
    firstDifference = next((index for index, (a, b) in enumerate(zip(fast, slow)) if a != b), None)
    return {"tokens": count, "equal": sum(a == b for a, b in zip(fast, slow)), "firstDifference": firstDifference}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "shards")
    parser.add_argument("--language", default="python")
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 32768, 131072])
    parser.add_argument("--new", type=int, default=64)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--compare-tokens", dest="compareTokens", type=int, default=48)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    device = torch.device("cuda")
    model, saved = loadForInference(args.checkpoint)
    useLanguage(model, saved, args.language)
    model.to(device).eval()
    print(f"model on the GPU: {torch.cuda.memory_allocated() / GIB:.2f} GiB")
    results: dict = {"lengths": []}
    for length in args.lengths:
        prompt = LanguageStream(args.data / args.language, "eval", length).window(0)[:length].tolist()
        results["lengths"].append(measure(model, prompt, args.new))
        entry = results["lengths"][-1]
        print(f"prompt {length:>7,}: prompt pass {entry['promptSeconds']:7.2f} s, {entry['tokensPerSecond']:6.1f} tokens/s, peak {entry['peakGiB']:.2f} GiB")
    if args.compare:
        prompt = LanguageStream(args.data / args.language, "eval", 1024).window(0)[:1024].tolist()
        results["compare"] = compare(model, prompt, args.compareTokens, 2048)
        print(f"cached against recompute: {results['compare']}")
    output = args.output or ROOT / "results" / f"decode-{datetime.now():%Y%m%d-%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"checkpoint": str(args.checkpoint), **results}, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
