#!/usr/bin/env python3
"""Train every specialist variant for one language from the same core, then compare them with the core.

  python scripts/compare-specialists.py --core checkpoints/l-core/step-XXXXXXXX.pt --language rust --preset large --mixture
  python scripts/compare-specialists.py --core checkpoints/s-core/step-XXXXXXXX.pt --language rust --preset small

Each variant is a normal train.py run named compare-<language>-<variant> with the specialist schedule, so it can be stopped and
started again: run the same command. Exits 75 when a training run was interrupted. Metrics: perplexity and fill-in-the-middle.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
EXIT_INTERRUPTED = 75
# name -> (extra train.py flags, needs a mixture)
VARIANTS = {
    "full": ([], False),  # everything keeps training: the dense specialist, or the unfrozen mixture
    "frozen": (["--freeze-core"], True),
    "frozen-norm": (["--freeze-core", "--train-final-norm"], True),
    "frozen-adapters": (["--freeze-core", "--adapter-rank", "16"], True),
}


def script(name: str, *arguments: str) -> int:
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *arguments]).returncode


def checked(name: str, *arguments: str) -> None:
    code = script(name, *arguments)
    if code:
        sys.exit(code)


def trainVariant(variant: str, args: argparse.Namespace) -> Path:
    """Train (or finish) one variant and return its last checkpoint."""
    name = f"compare-{args.language}-{variant}"
    flags = [*VARIANTS[variant][0], *(["--mixture"] if args.mixture else [])]
    total = ["--total-tokens", str(args.totalTokens)] if args.totalTokens else []
    checked("train.py", "--name", name, "--preset", args.preset, "--languages", args.language, "--schedule", "specialist",
            "--init-from", str(args.core), "--resume", *flags, *total)
    return sorted((ROOT / "checkpoints" / name).glob("step-*.pt"))[-1]


def measure(label: str, checkpoint: Path, language: str) -> dict:
    perplexity, fim = (RESULTS / f"compare-{language}-{label}-{kind}.json" for kind in ("loss", "fim"))
    checked("eval.py", "--checkpoint", str(checkpoint), "--languages", language, "--output", str(perplexity))
    checked("eval-fim.py", "--checkpoint", str(checkpoint), "--languages", language, "--output", str(fim))
    return {"loss": json.loads(perplexity.read_text())["languages"][language]["loss"], **{
        f"fim{key.title()}": json.loads(fim.read_text())["languages"][language][key] for key in ("loss", "exact")
    }}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--preset", required=True, help="the core's preset")
    parser.add_argument("--mixture", action="store_true", help="the core is a mixture")
    parser.add_argument("--total-tokens", dest="totalTokens", type=int, default=None, help="per variant (default: the specialist schedule's)")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=None)
    args = parser.parse_args()
    variants = args.variants or [name for name, (_, needsMixture) in VARIANTS.items() if args.mixture or not needsMixture]
    checkpoints = {"core": args.core, **{variant: trainVariant(variant, args) for variant in variants}}
    results = {label: measure(label, checkpoint, args.language) for label, checkpoint in checkpoints.items()}
    print(f"\n{'variant':<18}{'loss':>9}{'fim loss':>10}{'fim exact':>11}")
    for label, entry in results.items():
        print(f"{label:<18}{entry['loss']:>9.3f}{entry['fimLoss']:>10.3f}{entry['fimExact']:>11.1%}")
    (RESULTS / f"compare-{args.language}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
