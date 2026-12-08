#!/usr/bin/env python3
"""Average the weights of several checkpoints of one run.

  python scripts/average-checkpoints.py checkpoints/<run>/step-*.pt --output checkpoints/<run>/averaged.pt

The result works with the evals and with --init-from. It has no optimizer state, so it cannot be resumed, and its name must not
look like step-*.pt, or --resume would pick it up. Raise train.py --keep to have more checkpoints to average.
"""

import argparse
from fnmatch import fnmatch
from pathlib import Path

import torch

SHARED = ("config", "expertByLanguage", "run")


def average(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """The mean of each tensor, computed in fp32 and returned in its own type."""
    return {name: (sum(state[name].float() for state in states) / len(states)).to(first.dtype) for name, first in states[0].items()}


def averageCheckpoints(saved: list[dict]) -> dict:
    different = [key for key in SHARED if any(item[key] != saved[0][key] for item in saved)]
    if different:
        raise SystemExit(f"the checkpoints are not from the same run: {different} differ")
    return {
        **{key: saved[0][key] for key in SHARED},
        "step": max(item["step"] for item in saved),
        "model": average([item["model"] for item in saved]),
        "experts": {index: average([item["experts"][index] for item in saved]) for index in saved[0]["experts"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if fnmatch(args.output.name, "step-*.pt"):
        raise SystemExit("--output must not be named step-*.pt")
    saved = [torch.load(path, map_location="cpu", weights_only=True) for path in args.checkpoints]
    torch.save(averageCheckpoints(saved), args.output)
    print(f"averaged {len(saved)} checkpoints into {args.output}")


if __name__ == "__main__":
    main()
