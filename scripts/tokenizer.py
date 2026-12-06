#!/usr/bin/env python3
"""Train and evaluate the shared byte-level BPE tokenizer for all target languages.

  python scripts/tokenizer.py train                          # sample data/deduped, train BPE, write tokenizer/
  python scripts/tokenizer.py train --out tokenizer-candidate --max-mb 100
  python scripts/tokenizer.py report                         # fertility and per-language vocab usage on held-out files
  python scripts/tokenizer.py report --tokenizer tokenizer-candidate/tokenizer.json

Data: data/deduped/<language>/*.parquet (scripts/data-dedup.py). Training texts come from the train split, evenly spaced rows of a seeded
random set of shards, so many repositories contribute; the report reads the eval split (a repository-hash split, so no eval repository is
in the training sample). The same eval files are used for every tokenizer, so reports are comparable.
Adding a language means adding one entry to LANGUAGES (and its data under data/deduped).
"""

import argparse
import json
import random
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from filters import ALLOWED_LICENSES

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "deduped"
OUT = ROOT / "tokenizer"

LANGUAGES = ["typescript", "python", "rust", "go"]  # extend this to add a language
RESERVED_LANGUAGE_SLOTS = 32  # spare language/task tags so new experts need no vocab change (grouped expert plan needs about 23)
TRAIN_SHARDS = 24  # shards sampled per language for training texts
EVAL_SHARDS = 8
MAX_TRAIN_FILE_BYTES = 200_000  # skip huge files for tokenizer training only
SEED = 0


def specialTokens(reserved: int) -> list[str]:
    return [
        "<|endoftext|>",
        "<|pad|>",
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>",
        *(f"<|lang:{name}|>" for name in LANGUAGES),
        *(f"<|lang:reserved{i}|>" for i in range(reserved)),
    ]


def sampleShard(path: Path, split: str, docs: int, maxBytes: int) -> list[str]:
    """Evenly spaced rows of one split of one shard, stopping at the byte budget (0 means no budget)."""
    table = pq.read_table(path, columns=["content", "split", "size"])
    table = table.filter(pc.equal(table["split"], split))
    indices = np.linspace(0, table.num_rows - 1, num=min(table.num_rows, docs), dtype=np.int64) if table.num_rows else []
    contents = table["content"].take(indices).to_pylist()
    sizes = table["size"].take(indices).to_pylist()
    picked, total = [], 0
    for content, size in zip(contents, sizes):
        if maxBytes and (total >= maxBytes or size > MAX_TRAIN_FILE_BYTES):
            continue
        picked.append(content)
        total += size
    return picked


def sampleDocs(language: str, split: str, shardCount: int, docsPerShard: int, bytesPerShard: int, salt: str) -> list[str]:
    shards = sorted((DATA / language).glob("*.parquet"))
    random.Random(f"{SEED}-{salt}-{language}").shuffle(shards)
    return [doc for path in shards[:shardCount] for doc in sampleShard(path, split, docsPerShard, bytesPerShard)]


def trainTexts(language: str, maxBytes: int) -> list[str]:
    perShard = maxBytes // TRAIN_SHARDS
    return sampleDocs(language, "train", TRAIN_SHARDS, docsPerShard=max(1, perShard // 300), bytesPerShard=perShard, salt="train")


def evalDocs(language: str, count: int) -> list[str]:
    return sampleDocs(language, "eval", EVAL_SHARDS, docsPerShard=-(-count // EVAL_SHARDS), bytesPerShard=0, salt="eval")[:count]


def buildTokenizer() -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)]
    )
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def interleaved(corpora: dict[str, list[str]]) -> Iterator[str]:
    """Round-robin over languages so the trainer sees them mixed, not one after another."""
    longest = max(len(docs) for docs in corpora.values())
    return (docs[index] for index in range(longest) for docs in corpora.values() if index < len(docs))


def train(args: argparse.Namespace) -> None:
    maxBytes = args.maxMb * 1_000_000
    corpora = {language: trainTexts(language, maxBytes) for language in LANGUAGES}
    corpusBytes = {language: sum(len(doc.encode()) for doc in docs) for language, docs in corpora.items()}
    print("training sample:", {language: f"{len(docs)} files, {corpusBytes[language] / 1e6:.0f} MB" for language, docs in corpora.items()}, flush=True)
    tokens = specialTokens(args.reserved)
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocabSize,
        special_tokens=tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=False,
    )
    tokenizer = buildTokenizer()
    tokenizer.train_from_iterator(interleaved(corpora), trainer)
    args.out.mkdir(exist_ok=True)
    tokenizer.save(str(args.out / "tokenizer.json"))
    manifest = {
        "date": str(date.today()),
        "vocabSize": tokenizer.get_vocab_size(),
        "specialTokens": tokens,
        "reservedLanguageSlots": args.reserved,
        "maxMbPerLanguage": args.maxMb,
        "source": "bigcode/the-stack-dedup, after scripts/data-filter.py and scripts/data-dedup.py (data/deduped)",
        "allowedLicenses": sorted(ALLOWED_LICENSES),
        "sampling": f"train split, {TRAIN_SHARDS} seeded random shards per language, evenly spaced rows, files over {MAX_TRAIN_FILE_BYTES} bytes skipped",
        "evalSplit": "repository hash, 1 in 20 repositories (scripts/filters.py)",
        "corpus": {language: {"files": len(docs), "bytes": corpusBytes[language]} for language, docs in corpora.items()},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {args.out / 'tokenizer.json'} (vocab {tokenizer.get_vocab_size()})")


def coverageSize(counts: Counter, coverage: float) -> int:
    """Smallest number of token ids that covers the given share of all token occurrences."""
    total = sum(counts.values())
    running = 0
    for rank, (_, count) in enumerate(counts.most_common(), start=1):
        running += count
        if running >= coverage * total:
            return rank
    return len(counts)


def encodeDocs(tokenizer: Tokenizer, docs: list[str]) -> tuple[Counter, int, int, int]:
    encodings = tokenizer.encode_batch(docs)
    counts = Counter(id for encoding in encodings for id in encoding.ids)
    byteCount = sum(len(doc.encode()) for doc in docs)
    lineCount = sum(doc.count("\n") + 1 for doc in docs)
    return counts, sum(counts.values()), byteCount, lineCount


def baselineTokenizer() -> Tokenizer | None:
    try:
        from huggingface_hub import hf_hub_download

        return Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json"))
    except Exception:
        return None


def report(args: argparse.Namespace) -> None:
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    baseline = baselineTokenizer()
    rows, usage = {}, {}
    for language in LANGUAGES:
        docs = evalDocs(language, args.docs)
        counts, tokens, byteCount, lines = encodeDocs(tokenizer, docs)
        _, baseTokens, _, _ = encodeDocs(baseline, docs) if baseline else (None, 0, 0, 0)
        usage[language] = counts
        rows[language] = {
            "evalFiles": len(docs),
            "bytesPerToken": byteCount / tokens,
            "tokensPerLine": tokens / lines,
            "gpt2BytesPerToken": byteCount / baseTokens if baseTokens else None,
            "distinctTokens": len(counts),
            "ids99": coverageSize(counts, 0.99),
            "ids9999": coverageSize(counts, 0.9999),
        }
    union = Counter()
    for counts in usage.values():
        union.update(counts)
    print(f"{'language':>11} {'files':>6} {'bytes/tok':>10} {'tok/line':>9} {'gpt2 b/tok':>11} {'distinct':>9} {'99%':>7} {'99.99%':>7}")
    for language, r in rows.items():
        gpt2 = f"{r['gpt2BytesPerToken']:.2f}" if r["gpt2BytesPerToken"] else "n/a"
        print(f"{language:>11} {r['evalFiles']:>6} {r['bytesPerToken']:>10.2f} {r['tokensPerLine']:>9.1f} {gpt2:>11} {r['distinctTokens']:>9} {r['ids99']:>7} {r['ids9999']:>7}")
    print(f"\nVocab size {tokenizer.get_vocab_size()}; ids used by at least one language: {len(union)}")
    print("Vocab trimming (ids needed to cover 99.99% of one language's tokens): " + ", ".join(f"{l} {r['ids9999']}" for l, r in rows.items()))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"tokenizer-report-{args.tokenizer.parent.name}.json").write_text(json.dumps(rows, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    trainParser = commands.add_parser("train")
    trainParser.add_argument("--vocab-size", dest="vocabSize", type=int, default=32768)
    trainParser.add_argument("--max-mb", dest="maxMb", type=int, default=150, help="training bytes per language")
    trainParser.add_argument("--reserved", dest="reserved", type=int, default=RESERVED_LANGUAGE_SLOTS, help="spare language/task tags")
    trainParser.add_argument("--out", dest="out", type=Path, default=OUT, help="output directory")
    reportParser = commands.add_parser("report")
    reportParser.add_argument("--docs", type=int, default=1500, help="eval documents per language")
    reportParser.add_argument("--tokenizer", dest="tokenizer", type=Path, default=OUT / "tokenizer.json")
    args = parser.parse_args()
    {"train": train, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
