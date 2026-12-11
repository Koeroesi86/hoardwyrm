"""Tokenize packed repositories into binary shards: path markers, fill-in-the-middle, language tags.

Input: data/packed (scripts/data-pack.py). Output: data/shards/<language>/<split>-<pack>.bin (uint16 token ids) and
<split>-<pack>.idx.npy (int64 document start offsets, one more entry than documents), <split>-<pack>.docs.npy (one bool per
document: from scripts/data-docs.py), <split>-<pack>.signals.npy (stars, tests and resolved links of each document's repository,
for the loader's quality pool), plus a stats json per shard.

Document format (one repository, or one run of consecutive files of a repository that does not fit the window):

    <|lang:NAME|> \\n### file: path\\n<content> \\n### file: path2\\n<content> ... <|endoftext|>

With probability FIM_RATE a train file is replaced in place by
`### file: path` and then `<|fim_prefix|>prefix<|fim_suffix|>suffix<|fim_middle|>middle` (PSM). Eval files are never FIM, so eval perplexity is plain text.
Documents are at most WINDOW tokens (the longest context stage); a repository over the window is split at file boundaries and each part
gets its own language tag. Shorter training sequences (4k, 32k) are cut from these documents by the loader, which can select by length from the index.

    python scripts/data-tokenize.py run --languages go --workers 3
    python scripts/data-tokenize.py report
    HOARDWYRM_BUILD=v2 python scripts/data-tokenize.py run      # data/v2/packed -> data/v2/shards
"""

import argparse
import json
import os
import random
import re
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from hoardwyrm.loader import SIGNALS, qualityMarks
from packing import TEST
from paths import BUILD

ROOT = Path(__file__).resolve().parent.parent
SRC = BUILD / "packed"
OUT = BUILD / "shards"
TOKENIZER = ROOT / "tokenizer" / "tokenizer.json"
WINDOW = 131_072
FIM_RATE = 0.5
FIM_LINE_SHARE = 0.5  # share of FIM splits made on line boundaries
FIM_MIN_CHARS = 20
SEED = 0
BATCH_REPOS = 256  # repositories encoded at once; the encoder's output for a whole pack does not fit in memory
SPECIAL_OPENING = re.compile(r"<\|(?=[\w:]+\|>)")
TRAIN = "train"
DOCS_REPO_PREFIX = "docs:"  # repository names written by scripts/data-docs.py
NO_FIM_PREFIXES = ("synth:", "commit:")  # question-and-answer and diff documents; a FIM split would scramble them

_tokenizer: Tokenizer | None = None


def loadTokenizer() -> Tokenizer:
    global _tokenizer
    _tokenizer = _tokenizer or Tokenizer.from_file(str(TOKENIZER))
    return _tokenizer


def sanitize(text: str, counter: Counter[str]) -> str:
    """Break special-token look-alikes in file text, so file content can never produce a control token."""
    if "<|" not in text:
        return text
    cleaned, count = SPECIAL_OPENING.subn("<| ", text)
    counter["brokenSpecials"] += count
    return cleaned


def fimSplit(content: str, rng: random.Random) -> tuple[str, str, str]:
    lines = content.splitlines(keepends=True)
    if rng.random() < FIM_LINE_SHARE and len(lines) >= 3:
        first = rng.randrange(len(lines))
        last = rng.randrange(first + 1, len(lines) + 1)
        return "".join(lines[:first]), "".join(lines[first:last]), "".join(lines[last:])
    first, last = sorted(rng.sample(range(len(content) + 1), 2))
    return content[:first], content[first:last], content[last:]


def planFile(path: str, content: str, isTrain: bool, rng: random.Random, segments: list[str], counter: Counter[str]) -> list[int | tuple[int]]:
    """Token plan for one file: ints are special ids, one-element tuples index into segments (encoded in one batch later)."""
    header = f"\n### file: {sanitize(path, counter)}\n"
    text = sanitize(content, counter)
    doFim = isTrain and len(text) >= FIM_MIN_CHARS and rng.random() < FIM_RATE
    if not doFim:
        segments.append(header + text)
        return [(len(segments) - 1,)]
    prefix, middle, suffix = fimSplit(text, rng)
    counter["fimFiles"] += 1
    base = len(segments)
    segments.extend([header, prefix, suffix, middle])
    return [(base,), SPECIAL["fimPrefix"], (base + 1,), SPECIAL["fimSuffix"], (base + 2,), SPECIAL["fimMiddle"], (base + 3,)]


SPECIAL: dict[str, int] = {}


def initSpecials() -> None:
    tokenizer = loadTokenizer()
    names = {"eos": "<|endoftext|>", "fimPrefix": "<|fim_prefix|>", "fimMiddle": "<|fim_middle|>", "fimSuffix": "<|fim_suffix|>"}
    SPECIAL.update({key: tokenizer.token_to_id(token) for key, token in names.items()})


def assemble(plan: list, encoded: list[list[int]]) -> list[int]:
    return [id for item in plan for id in (encoded[item[0]] if isinstance(item, tuple) else [item])]


def fimPlanFix(plan: list) -> list:
    """The FIM plan above puts the header+prefix segment first; keep its ids, then the special, then suffix and middle."""
    return plan


def allowsFim(row: dict) -> bool:
    return row["split"] == TRAIN and not row["repo"].startswith(NO_FIM_PREFIXES)


Outputs = dict[str, tuple[list[np.ndarray], list[int], list[bool], list[tuple]]]  # per split: tokens, lengths, docs flags, signals


def tokenizeRows(rows: list[dict], outputs: Outputs, counter: Counter[str]) -> None:
    """Tokenize some repositories and append their documents to the outputs of their split."""
    segments: list[str] = []
    plans = [
        [
            planFile(path, content, allowsFim(row), random.Random(zlib.crc32(row["repo"].encode()) ^ SEED ^ number), segments, counter)
            for number, (path, content) in enumerate(zip(row["paths"], row["contents"]))
        ]
        for row in rows
    ]
    encoded = [encoding.ids for encoding in loadTokenizer().encode_batch(segments, add_special_tokens=False)]
    for row, repoPlans in zip(rows, plans):
        chunks, offsets, docs, signals = outputs[row["split"]]
        repoSignals = (row["stars"], TEST in row["kinds"], row["linked"])
        for document in splitDocument(row["language"], [assemble(plan, encoded) for plan in repoPlans], counter):
            chunks.append(np.asarray(document, dtype=np.uint16))
            offsets.append(len(document))
            docs.append(row["repo"].startswith(DOCS_REPO_PREFIX))
            signals.append(repoSignals)


def tokenizeShard(pack: Path) -> dict[str, int]:
    initSpecials()
    counter: Counter[str] = Counter()
    outputs: Outputs = {"train": ([], [], [], []), "eval": ([], [], [], [])}
    for batch in pq.ParquetFile(pack).iter_batches(batch_size=BATCH_REPOS):
        tokenizeRows(batch.to_pylist(), outputs, counter)
    stats = {split: writeSplit(pack, split, *outputs[split]) for split in outputs}
    counter["docsTokens"] = sum(length for _, lengths, docs, _ in outputs.values() for length, isDoc in zip(lengths, docs) if isDoc)
    return {**counter, **{f"{split}Tokens": value["tokens"] for split, value in stats.items()}, **{f"{split}Docs": value["docs"] for split, value in stats.items()}}


def splitDocument(language: str, files: list[list[int]], counter: Counter[str]) -> list[list[int]]:
    """Cut a repository's files into documents of at most WINDOW tokens, each with a language tag and an end token."""
    tag = loadTokenizer().token_to_id(f"<|lang:{language}|>")
    room = WINDOW - 2
    documents: list[list[int]] = []
    current: list[int] = []
    for ids in files:
        if len(ids) > room:
            counter["truncatedFiles"] += 1
            ids = ids[:room]
        if len(current) + len(ids) > room and current:
            documents.append([tag, *current, SPECIAL["eos"]])
            current = []
        current = current + ids
    return [*documents, [tag, *current, SPECIAL["eos"]]] if current else documents


def writeSplit(pack: Path, split: str, chunks: list[np.ndarray], lengths: list[int], docs: list[bool], signals: list[tuple]) -> dict[str, int]:
    language = pack.parent.name
    target = OUT / language
    target.mkdir(parents=True, exist_ok=True)
    name = f"{split}-{pack.stem}"
    data = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint16)
    data.tofile(target / f"{name}.bin")
    np.save(target / f"{name}.idx.npy", np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)]))
    np.save(target / f"{name}.docs.npy", np.asarray(docs, dtype=bool))
    np.save(target / f"{name}.signals.npy", np.array(signals, dtype=SIGNALS))
    return {"tokens": int(data.size), "docs": len(lengths)}


def tokenizeOne(pack: Path) -> tuple[str, dict[str, int]]:
    marker = OUT / pack.parent.name / f"{pack.stem}.stats.json"
    if marker.exists():
        return pack.stem, json.loads(marker.read_text())
    stats = tokenizeShard(pack)
    marker.write_text(json.dumps(stats))
    return pack.stem, stats


def run(args: argparse.Namespace) -> None:
    os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, 12 // args.workers)))
    for language in args.languages:
        packs = sorted((SRC / language).glob("pack-*.parquet"))[: args.max_shards]
        (OUT / language).mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.workers) as pool:
            for number, (name, stats) in enumerate(pool.map(tokenizeOne, packs), 1):
                print(f"{language} {number}/{len(packs)} {name}: {stats.get('trainTokens', 0) + stats.get('evalTokens', 0)} tokens", flush=True)
    report(args)


def qualityTokens(directory: Path) -> int:
    """Train tokens in the quality pool, by the loader's current rule (not stored in the stats, so the rule can change)."""
    return sum(int(np.diff(np.load(path.with_suffix(".idx.npy")))[qualityMarks(path)].sum()) for path in directory.glob("train-*.bin"))


def report(args: argparse.Namespace) -> None:
    manifest: dict[str, dict[str, int]] = {}
    for language in sorted(path.name for path in OUT.iterdir() if path.is_dir()):
        total: Counter[str] = Counter()
        for stats in OUT.joinpath(language).glob("*.stats.json"):
            total.update(json.loads(stats.read_text()))
        manifest[language] = {**total, "qualityTokens": qualityTokens(OUT / language)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{'language':<12}{'train tokens':>16}{'eval tokens':>14}{'train docs':>12}{'fim files':>12}{'broken specials':>17}{'docs tokens':>14}{'quality tokens':>16}")
    for language, entry in manifest.items():
        print(f"{language:<12}{entry.get('trainTokens', 0):>16,}{entry.get('evalTokens', 0):>14,}{entry.get('trainDocs', 0):>12,}{entry.get('fimFiles', 0):>12,}{entry.get('brokenSpecials', 0):>17,}{entry.get('docsTokens', 0):>14,}{entry['qualityTokens']:>16,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--languages", nargs="+", default=["go", "rust", "typescript", "python"])
    runner.add_argument("--workers", type=int, default=3)
    runner.add_argument("--max-shards", dest="max_shards", type=int, default=None)
    runner.set_defaults(handler=run)
    commands.add_parser("report").set_defaults(handler=report)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
