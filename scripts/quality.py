"""Model-rated data quality (docs/quality.md): sample windows, rate them with a local model, fit a classifier, score the shards.

    python scripts/quality.py sample --per-language 2500
    python scripts/quality.py rate --model <name>              # needs a local OpenAI-compatible server (Ollama, llama.cpp)
    python scripts/quality.py train
    python scripts/quality.py score --workers 3                # writes <shard>.quality.npy next to every shard
    python scripts/quality.py report
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from hoardwyrm.quality import (
    WINDOW,
    evaluate,
    fitClassifier,
    isLocal,
    loadClassifier,
    rate,
    sampleLanguage,
    saveClassifier,
    scoreShard,
    summarize,
)

ROOT = Path(__file__).resolve().parent.parent
SHARDS = ROOT / "data" / "shards"
OUT = ROOT / "data" / "quality"
TOKENIZER = ROOT / "tokenizer" / "tokenizer.json"
CONTROL = ("<|endoftext|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>")
MAX_FAILURES = 5  # consecutive endpoint failures before the rating stops


def languagesIn(root: Path) -> list[str]:
    return sorted(path.name for path in root.iterdir() if path.is_dir())


def readJsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def runSample(args: argparse.Namespace) -> None:
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    skipIds = np.array([tokenizer.token_to_id(token) for token in CONTROL], dtype=np.int64)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [row for name in args.languages for row in sampleLanguage(SHARDS / name, args.perLanguage, skipIds, args.seed)]
    for row in rows:
        row["text"] = tokenizer.decode(row["tokens"], skip_special_tokens=False)
    (OUT / "sample.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"{len(rows)} windows of {WINDOW} tokens to {OUT / 'sample.jsonl'}")


def runRate(args: argparse.Namespace) -> None:
    if not args.model:
        sys.exit("--model is required: the rater is recorded with every rating, and its license has to be checked first (docs/quality.md)")
    if not isLocal(args.url) and not args.allowRemote:
        sys.exit(f"{args.url} is not a local server: sampled files would leave this machine. Check the provider's terms, then pass --allow-remote.")
    path = OUT / "ratings.jsonl"
    done = {row["id"] for row in readJsonl(path)}
    todo = [row for row in readJsonl(OUT / "sample.jsonl") if row["id"] not in done]
    print(f"{len(done)} rated, {len(todo)} to go with {args.model}")
    failures, skipped = 0, 0
    with path.open("a") as out:
        for number, row in enumerate(todo, 1):
            answered, rating = rate(args.url, args.model, row["text"], args.maxTokens, args.timeout)
            failures = 0 if answered else failures + 1
            skipped += answered and rating is None
            out.write(json.dumps({"id": row["id"], "rating": rating, "model": args.model}) + "\n") if rating else None
            out.flush()
            if failures >= MAX_FAILURES:
                sys.exit(f"{MAX_FAILURES} requests in a row got no answer from {args.url}; run again to resume")
            print(f"{number}/{len(todo)} rated, {skipped} unusable answers", end="\r")
    print()


def ratedWindows() -> tuple[np.ndarray, np.ndarray, list[str]]:
    ratings = {row["id"]: row for row in readJsonl(OUT / "ratings.jsonl")}
    rows = [row for row in readJsonl(OUT / "sample.jsonl") if row["id"] in ratings]
    windows = np.array([row["tokens"] for row in rows], dtype=np.int64)
    return windows, np.array([ratings[row["id"]]["rating"] for row in rows], dtype=np.float64), sorted({r["model"] for r in ratings.values()})


def runTrain(args: argparse.Namespace) -> None:
    windows, ratings, raters = ratedWindows()
    if len(ratings) < 200:
        sys.exit(f"{len(ratings)} rated windows: rate more before fitting (the plan suggests 5k-20k)")
    vocabSize = Tokenizer.from_file(str(TOKENIZER)).get_vocab_size()
    held = np.arange(len(ratings)) % 5 == 0  # one in five windows is never fitted
    model = fitClassifier(windows[~held], ratings[~held], vocabSize, args.epochs)
    print("rating counts:", {int(value): int((ratings == value).sum()) for value in np.unique(ratings)})
    print("held-out:", {name: round(value, 3) for name, value in evaluate(model, windows[held], ratings[held]).items()})
    saveClassifier(model, OUT / "classifier.npz", {"raters": raters, "windows": int(len(ratings)), "heldOut": int(held.sum())})
    print(f"saved {OUT / 'classifier.npz'}")


def scoreOne(path: Path) -> str:
    np.save(path.with_suffix(".quality.npy"), scoreShard(loadClassifier(OUT / "classifier.npz"), path))
    return path.name


def runScore(args: argparse.Namespace) -> None:
    paths = [path for name in args.languages for path in sorted((SHARDS / name).glob("*.bin")) if args.force or not path.with_suffix(".quality.npy").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for number, name in enumerate(pool.map(scoreOne, paths), 1):
            print(f"{number}/{len(paths)} {name}", end="\r")
    print()


def runReport(args: argparse.Namespace) -> None:
    for name in args.languages:
        print(name, {key: round(value, 3) for key, value in summarize(SHARDS / name).items()})


COMMANDS = {"sample": runSample, "rate": runRate, "train": runTrain, "score": runScore, "report": runReport}


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--languages", nargs="+", default=languagesIn(SHARDS) if SHARDS.exists() else [], dest="languages")
    parser.add_argument("--per-language", type=int, default=2500, dest="perLanguage")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--url", default="http://localhost:11434/v1/chat/completions")
    parser.add_argument("--model", default="")
    parser.add_argument("--max-tokens", type=int, default=16, dest="maxTokens")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--allow-remote", action="store_true", dest="allowRemote")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse()
    COMMANDS[arguments.command](arguments)
