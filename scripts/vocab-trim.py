#!/usr/bin/env python3
"""Trim a checkpoint's vocabulary to the tokens an area uses (README: specialization, step 3).

  python scripts/vocab-trim.py --checkpoint checkpoints/s-python/step-00012345.pt --languages python --output checkpoints/trimmed/python.pt

--languages is the area: one language, or a group whose languages the specialist serves. A token is kept when it occurs in the
train shards of those languages at least --min-count times; the control tokens, the area's language tags, every byte and the
parts of kept merges are kept as well. Writes the checkpoint (embedding with fewer rows, "vocab" = old id of each row, no optimizer
state) and, next to it, <output>.tokenizer.json for the same ids, and prints what was kept. Do it after the continued pretraining:
the trimmed checkpoint is for evaluation and inference (scripts/eval.py reads it), not for training.
"""

import argparse
import json
from pathlib import Path

import torch

from hoardwyrm.vocab import chooseIds, countTokens, protectedTokens, saveTokenizer, trimCheckpoint, trimTokenizer

ROOT = Path(__file__).resolve().parent.parent


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--languages", nargs="+", required=True, help="the area's languages")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "shards")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "tokenizer.json")
    parser.add_argument("--min-count", dest="minCount", type=int, default=1000, help="occurrences in the train shards needed to keep a token (a guess, see docs/vocab-trim.md)")
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "vocab" in saved:
        raise SystemExit(f"{args.checkpoint} is already trimmed")
    spec = json.loads(args.tokenizer.read_text())
    size = saved["config"]["vocabSize"]
    counts = sum(countTokens(args.data / language, size) for language in args.languages)
    kept = chooseIds(counts, spec, protectedTokens(args.languages), args.minCount)
    used = int((counts >= args.minCount).sum())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trimCheckpoint(saved, kept), args.output)
    saveTokenizer(trimTokenizer(spec, kept), args.output.with_suffix(".tokenizer.json"))
    dModel = saved["config"]["dModel"]
    print(f"{size:,} ids -> {len(kept):,} kept ({len(kept) / size:.1%}): {used:,} used, {len(kept) - used:,} added as control tokens, bytes or merge parts")
    print(f"embedding {size * dModel / 1e6:.1f}M -> {len(kept) * dModel / 1e6:.1f}M parameters")
    print(f"tokens in the train shards that were dropped: {int(counts.sum() - counts[kept].sum()):,} of {int(counts.sum()):,}")
    print(f"wrote {args.output} and {args.output.with_suffix('.tokenizer.json')}")


if __name__ == "__main__":
    main()
