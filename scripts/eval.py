#!/usr/bin/env python3
"""Per-language perplexity on the eval split (repositories never seen in training).

  python scripts/eval.py --checkpoint checkpoints/step-1000.pt
  python scripts/eval.py --untrained --preset small --windows 4     # smoke test: loss should be near ln(vocabSize), about 10.4

A checkpoint trimmed by scripts/vocab-trim.py works too ("vocab" lists the kept ids; the shard ids are mapped to it).
Reads the checkpoints of scripts/train.py: "config" (asdict of ModelConfig), "model" (state dict) and, for a mixture,
"experts" ({index: expert state dict}) with "expertByLanguage" ({language: index}). The windows are the same on every run, so numbers are comparable
as long as the shards, --seq-len and --windows are unchanged.

  python scripts/eval.py --checkpoint checkpoints/l-core/step-00048987.pt --core-dtype nf4

--core-dtype stores the core's linear layers as bf16, int8 or 4-bit (hoardwyrm/quant.py, needs bitsandbytes for int8 and nf4) to measure what
that storage costs in loss; embedding, norms and experts stay as trained. A small model loses more to quantisation than a large one would.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from hoardwyrm.experts import loadExpertState
from hoardwyrm.generate import loadForInference
from hoardwyrm.loader import LanguageStream, evalWindows
from hoardwyrm.model import PRESETS, Model, ModelConfig, buildMasks
from hoardwyrm.quant import CORE_STORAGE, convertLoadedModel
from hoardwyrm.vocab import remapWindows

ROOT = Path(__file__).resolve().parent.parent


def loadModel(args: argparse.Namespace) -> tuple[Model, dict]:
    """The model and the checkpoint it came from (empty for random weights)."""
    if args.untrained:
        torch.manual_seed(0)
        return Model(ModelConfig(**PRESETS[args.preset], checkpointing=False)), {}
    return loadForInference(args.checkpoint)


@torch.no_grad()
def meanLoss(model: Model, windows: list[np.ndarray], masks: dict, device: torch.device) -> float:
    """Mean cross-entropy in nats per token; every window has the same length, so a plain mean is exact."""
    with torch.autocast(device.type, dtype=torch.bfloat16):
        losses = [
            model(tokens[:, :-1], tokens[:, 1:], masks).item()
            for tokens in (torch.from_numpy(window)[None].to(device) for window in windows)
        ]
    return sum(losses) / len(losses)


def evaluate(model: Model, saved: dict, language: str, masks: dict, args: argparse.Namespace, device: torch.device) -> dict:
    stream = LanguageStream(args.data / language, "eval", args.seqLen, pool=args.pool)
    if saved.get("experts"):
        loadExpertState(model, saved["experts"][saved["expertByLanguage"][language]])
    windows = evalWindows(stream, args.windows)
    dropped = 0.0
    if "vocab" in saved:  # a trimmed checkpoint: the shards hold the ids of the full vocabulary
        windows, dropped = remapWindows(windows, saved)
    loss = meanLoss(model, windows, masks, device)
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": args.windows * args.seqLen, "droppedShare": dropped}


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--untrained", action="store_true", help="random weights, to smoke-test the harness")
    parser.add_argument("--preset", choices=PRESETS, default="base", help="model size for --untrained")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "shards")
    parser.add_argument("--languages", nargs="+", default=["go", "python", "rust", "typescript"])
    parser.add_argument("--seq-len", dest="seqLen", type=int, default=4096)
    parser.add_argument("--windows", type=int, default=64, help="eval windows per language")
    parser.add_argument("--core-dtype", dest="coreDtype", choices=CORE_STORAGE, default="fp32", help="storage of the core's linear layers (default: as trained)")
    parser.add_argument("--pool", choices=["quality"], default=None, help="only eval documents of starred repositories with tests")
    parser.add_argument("--output", type=Path, default=None, help="JSON results path (default: results/eval-<timestamp>.json)")
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    if args.seqLen % 128:
        raise SystemExit("--seq-len must be a multiple of 128 (FlexAttention block size)")
    device = torch.device("cuda")
    model, saved = loadModel(args)
    convertLoadedModel(model, args.coreDtype, device)
    model.eval()
    masks = buildMasks(args.seqLen, model.cfg.window, device)
    results = {language: evaluate(model, saved, language, masks, args, device) for language in args.languages}
    print(f"{'language':<12}{'tokens':>12}{'loss':>9}{'perplexity':>13}")
    for language, entry in results.items():
        note = f"   {entry['droppedShare']:.3%} of the tokens are not in the trimmed vocabulary" if entry["droppedShare"] else ""
        print(f"{language:<12}{entry['tokens']:>12,}{entry['loss']:>9.3f}{entry['perplexity']:>13.2f}{note}")
    output = args.output or ROOT / "results" / f"eval-{datetime.now():%Y%m%d-%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "coreDtype": args.coreDtype, "seqLen": args.seqLen, "windows": args.windows, "pool": args.pool, "languages": results}, indent=2))
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
