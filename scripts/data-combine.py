#!/usr/bin/env python3
"""A shard folder for training specialists: the base shards plus extra train shards, as links (nothing is copied).

    python scripts/data-combine.py --base data/v2/shards --extra data/frameworks/shards --out data/v2-specialist
    python scripts/train.py --data data/v2-specialist ...

Every base file is linked. Of the extra shards only the train ones are, renamed train-extra-*, so evaluation stays on the base data.
"""

import argparse
from pathlib import Path

TRAIN_PREFIX = "train-"
EXTRA_PREFIX = "train-extra-"


def link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source.resolve())


def combine(base: Path, extra: Path, out: Path) -> int:
    """Returns the number of links made."""
    if out.exists():
        raise SystemExit(f"{out} already exists: delete it first")
    links = [(path, out / path.relative_to(base)) for path in sorted(base.glob("*/*")) if path.is_file()]
    links += [
        (path, out / path.parent.name / path.name.replace(TRAIN_PREFIX, EXTRA_PREFIX, 1))
        for path in sorted(extra.glob(f"*/{TRAIN_PREFIX}*"))
    ]
    for source, target in links:
        link(source, target)
    return len(links)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "extra", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(f"{combine(args.base, args.extra, args.out)} links in {args.out}")


if __name__ == "__main__":
    main()
