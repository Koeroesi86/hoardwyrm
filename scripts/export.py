#!/usr/bin/env python3
"""Export one area of a checkpoint as a bundle (hoardwyrm/bundle.py): weights, config, tokenizer and special ids in one file.

  python scripts/export.py --checkpoint checkpoints/l-core/step-00018158.pt --languages python
  python scripts/export.py --checkpoint checkpoints/trimmed/python.pt --languages python --check

A mixture needs the languages of one expert (the bundle holds exactly one); the bundle then serves every language that shares it.
A trimmed checkpoint (scripts/vocab-trim.py) is exported with its own tokenizer. Weights are stored as bf16 by default (`--dtype fp32`
keeps full precision). --check loads the bundle again, verifies its checksum, and compares it with the checkpoint on a short text:
the loss of the same continuation and the first greedy tokens. Writes under exports/ (git-ignored: never commit weights).
"""

import argparse
from pathlib import Path

import torch

from hoardwyrm.bundle import EXPORT_DTYPES, exportBundle, loadBundle
from hoardwyrm.encoding import Encoder, tokenizerFor
from hoardwyrm.generate import continuationLoss, continueIds, loadForInference, useLanguage
from hoardwyrm.model import buildMasks

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = ROOT / "tokenizer" / "tokenizer.json"
SAMPLE = "def total(items):\n    result = 0\n    for item in items:\n        result += item.price * item.count\n    return result\n"
CHECK_LENGTH = 1024
CHECK_NEW = 24


def defaultOutput(checkpoint: Path, languages: list[str]) -> Path:
    return ROOT / "exports" / f"{checkpoint.parent.name}-{checkpoint.stem}-{'-'.join(languages)}.safetensors"


def checkBundle(checkpoint: Path, bundlePath: Path, language: str, device: torch.device) -> None:
    """The bundle against the checkpoint it came from, on the same text."""
    model, saved = loadForInference(checkpoint)
    useLanguage(model, saved, language)
    bundle = loadBundle(bundlePath, verify=True)
    encoder = Encoder(language, tokenizerJson=bundle.tokenizerJson)
    prompt = [encoder.tag, *encoder.header("sample"), *encoder.encode(SAMPLE[:80])]
    rest = encoder.encode(SAMPLE[80:])
    masks = buildMasks(CHECK_LENGTH, model.cfg.window, device)
    results = []
    for candidate in (model, bundle.model):
        candidate.to(device).eval()
        loss = continuationLoss(candidate, prompt, rest, masks, CHECK_LENGTH)
        results.append((loss, continueIds(candidate, prompt, CHECK_LENGTH, CHECK_NEW, lambda new: False)))
    (lossA, idsA), (lossB, idsB) = results
    same = sum(a == b for a, b in zip(idsA, idsB))
    print(f"check: loss checkpoint {lossA:.4f}, bundle {lossB:.4f}; greedy tokens equal {same} of {len(idsA)}; checksum ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--languages", nargs="+", default=[], dest="languages", help="languages of the area (needed for a mixture)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dtype", choices=sorted(EXPORT_DTYPES), default="bf16")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    trimmed = tokenizerFor(args.checkpoint, saved)
    tokenizerJson = (trimmed or TOKENIZER).read_text()
    output = args.output or defaultOutput(args.checkpoint, args.languages)
    digest = exportBundle(saved, args.languages, tokenizerJson, f"{args.checkpoint.parent.name}/{args.checkpoint.name}", output, EXPORT_DTYPES[args.dtype])
    print(f"wrote {output} ({output.stat().st_size / 2**20:.1f} MiB, {args.dtype}), tensor sha256 {digest[:16]}...")
    if args.check:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkBundle(args.checkpoint, output, args.languages[0] if args.languages else "python", device)


if __name__ == "__main__":
    main()
