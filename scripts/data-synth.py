#!/usr/bin/env python3
"""Synthetic training documents made from our own data: bug-and-fix pairs, compiler errors with fixes, long-context lookups.

    python scripts/data-synth.py run --task bug-fix --languages python rust --limit 1000
    python scripts/data-synth.py run --task find-definition --languages go --limit 200
    python scripts/data-synth.py run --task compile-error --languages python

bug-fix reads data/deduped: one operator in a small file is changed, and the document shows the broken file, then the line and
its fix. The change is textual, so a few mutants may behave like the original.
compile-error reads data/deduped: a bracket or colon is removed, and the document shows the compiler message and the fix. Only
languages in CHECKERS (Python: compile() parses the file without running it).
find-definition reads data/packed: the files of one repository, then a question about where a name used in one file is defined.

Only train rows of source code are used, so the eval repositories stay unseen. Output: data/filtered/<language>/synth-<task>.parquet,
which the next dedup run picks up. The same input gives the same output. A task is added to TASKS, a language to LANGUAGES.
"""

import argparse
import hashlib
import random
import re
import sys
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script folder off the path

from filters import contentHash  # noqa: E402
from paths import BUILD, DATA  # noqa: E402

BUG_CHARS = (200, 4000)  # file size that is small enough to hold one findable bug
LOOKUP_CHARS = (16_000, 300_000)  # roughly 5k to 100k tokens (estimate)
TRAIN = "train"
DERIVED_PREFIXES = ("docs:", "synth:", "commit:")  # not source code from a repository


@dataclass(frozen=True)
class Language:
    comment: str
    definition: re.Pattern  # group 1 is the defined name
    swaps: tuple[tuple[str, str], ...]


COMPARISONS = ((" == ", " != "), (" != ", " == "), (" <= ", " < "), (" >= ", " > "), (" < ", " <= "), (" > ", " >= "), (" + 1", " - 1"), (" - 1", " + 1"))
SYMBOLIC = (*COMPARISONS, (" && ", " || "), (" || ", " && "))
LANGUAGES = {
    "python": Language("#", re.compile(r"^(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", re.MULTILINE), (*COMPARISONS, (" and ", " or "), (" or ", " and "))),
    "typescript": Language("//", re.compile(r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|interface|type|enum)\s+([A-Za-z_]\w*)", re.MULTILINE), SYMBOLIC),
    "rust": Language("//", re.compile(r"^(?:pub(?:\([\w ]+\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait)\s+([A-Za-z_]\w*)", re.MULTILINE), SYMBOLIC),
    "go": Language("//", re.compile(r"^(?:func|type)\s+([A-Za-z_]\w*)", re.MULTILINE), SYMBOLIC),
}
# lines where a textual swap is likely to hit text or a type parameter instead of logic
UNSAFE_LINE = re.compile(r"""^\s*(?:#|//|/\*|\*|import\b|from\b|use\b)|["'`]|//|\s#""")
MIN_NAME = 5  # shorter names are too often ordinary words
# any definition of a name in any language, indented ones and Go methods included
ANY_DEFINITION = r"\b(?:def|class|function|fn|struct|enum|trait|interface|type|func(?:\s*\([^)]*\))?)\s+{}\b"


def seeded(*parts: str) -> random.Random:
    return random.Random(hashlib.sha1("\0".join(parts).encode()).digest())


def candidates(lines: list[str], language: Language) -> list[tuple[int, str, str]]:
    return [(number, old, new) for number, line in enumerate(lines) if not UNSAFE_LINE.search(line) for old, new in language.swaps if old in line]


def synthDoc(language: str, task: str, repo: str, path: str, licenses: list[str], content: str) -> dict:
    digest = contentHash(content)
    return {
        "hexsha": digest, "language": language, "repo": f"synth:{task}:{repo}", "path": path, "licenses": licenses, "stars": 0,
        "size": len(content.encode()), "split": TRAIN, "contentHash": digest, "content": content,
    }


def bugFix(row: dict, name: str) -> dict | None:
    """row: one file of data/deduped."""
    content = row["content"]
    if row["split"] != TRAIN or not BUG_CHARS[0] <= len(content) <= BUG_CHARS[1]:
        return None
    language = LANGUAGES[name]
    lines = content.rstrip("\n").split("\n")
    found = candidates(lines, language)
    if not found:
        return None
    number, old, new = seeded(row["repo"], row["path"]).choice(found)
    broken = lines[number].replace(old, new, 1)
    mark = language.comment
    text = "\n".join(
        [*lines[:number], broken, *lines[number + 1 :], "",
         f"{mark} Find the bug above.", f"{mark} The bug is on line {number + 1}:", f"{mark} - {broken.strip()}", f"{mark} + {lines[number].strip()}", ""]
    )
    return synthDoc(name, "bug-fix", row["repo"], row["path"], row["licenses"], text)


def pythonError(content: str) -> tuple[int, str] | None:
    """(line, message) if the file does not compile. compile() only parses; nothing in the file runs."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(content, "<file>", "exec")
    except SyntaxError as error:
        return error.lineno or 0, f"{type(error).__name__}: {error.msg}"
    except (ValueError, RecursionError, MemoryError):
        return 0, "unreadable"
    return None


CHECKERS = {"python": pythonError}
BREAKS = ((re.compile(r":$"), ""), (re.compile(r"\)(?=[^)]*$)"), ""), (re.compile(r"\](?=[^\]]*$)"), ""), (re.compile(r"\((?=[^(]*$)"), ""))


def compileError(row: dict, name: str) -> dict | None:
    """row: one file of data/deduped that compiles as it is."""
    content = row["content"]
    check = CHECKERS[name]
    if row["split"] != TRAIN or not BUG_CHARS[0] <= len(content) <= BUG_CHARS[1] or check(content):
        return None
    lines = content.rstrip("\n").split("\n")
    found = [(number, pattern, new) for number, line in enumerate(lines) if not UNSAFE_LINE.search(line) for pattern, new in BREAKS if pattern.search(line)]
    if not found:
        return None
    number, pattern, new = seeded(row["repo"], row["path"], "compile").choice(found)
    broken = pattern.sub(new, lines[number], count=1)
    source = "\n".join([*lines[:number], broken, *lines[number + 1 :], ""])
    error = check(source)
    if not error or not error[0]:
        return None
    mark = LANGUAGES[name].comment
    answer = [f"{mark} error on line {error[0]}: {error[1]}", f"{mark} Fix line {number + 1}:", f"{mark} - {broken.strip()}", f"{mark} + {lines[number].strip()}", ""]
    return synthDoc(name, "compile-error", row["repo"], row["path"], row["licenses"], source + "\n" + "\n".join(answer))


def definitions(files: list[tuple[str, str]], language: Language) -> dict[str, list[tuple[str, int, str]]]:
    """Every defined name with the (path, line number, line) of each place that defines it."""
    found: dict[str, list[tuple[str, int, str]]] = {}
    for path, content in files:
        for match in language.definition.finditer(content):
            number = content.count("\n", 0, match.start()) + 1
            line = content[match.start() :].split("\n", 1)[0]
            found.setdefault(match.group(1), []).append((path, number, line))
    return found


def usedElsewhere(name: str, home: str, files: list[tuple[str, str]]) -> str | None:
    word = re.compile(rf"\b{re.escape(name)}\b")
    return next((path for path, content in files if path != home and word.search(content)), None)


def definedOnce(name: str, files: list[tuple[str, str]]) -> bool:
    pattern = re.compile(ANY_DEFINITION.format(re.escape(name)))
    return sum(len(pattern.findall(content)) for _, content in files) == 1


def findDefinition(row: dict, name: str) -> dict | None:
    """row: one repository of data/packed."""
    files = list(zip(row["paths"], row["contents"]))
    if row["split"] != TRAIN or len(files) < 2 or not LOOKUP_CHARS[0] <= sum(map(len, row["contents"])) <= LOOKUP_CHARS[1]:
        return None
    language = LANGUAGES[name]
    unique = [(symbol, places[0]) for symbol, places in definitions(files, language).items() if len(places) == 1 and len(symbol) >= MIN_NAME]
    seeded(row["repo"]).shuffle(unique)
    # definedOnce scans the whole repository, so it runs only until one name qualifies
    asked = ((symbol, place, usedElsewhere(symbol, place[0], files)) for symbol, place in unique if definedOnce(symbol, files))
    chosen = next((item for item in asked if item[2]), None)
    if not chosen:
        return None
    symbol, (path, number, line), user = chosen
    mark = language.comment
    body = "\n".join(f"{mark} file: {filePath}\n{content}" for filePath, content in files)
    text = f"{body}\n\n{mark} Question: `{symbol}` is used in {user}. Where is it defined?\n{mark} Answer: {path}, line {number}: {line.strip()}\n"
    return synthDoc(name, "find-definition", row["repo"], path, [], text)


@dataclass(frozen=True)
class Task:
    stage: str  # folder under data/
    columns: tuple[str, ...]
    build: Callable[[dict, str], dict | None]
    languages: dict = field(default_factory=lambda: LANGUAGES)  # the languages this task supports


TASKS = {
    "bug-fix": Task("deduped", ("repo", "path", "content", "split", "licenses"), bugFix),
    "compile-error": Task("deduped", ("repo", "path", "content", "split", "licenses"), compileError, CHECKERS),
    "find-definition": Task("packed", ("repo", "paths", "contents", "split"), findDefinition),
}


def generate(rows: Iterable[dict], task: Task, language: str, limit: int) -> list[dict]:
    built = (task.build(row, language) for row in rows if not row["repo"].startswith(DERIVED_PREFIXES))
    return list(islice((doc for doc in built if doc), limit))


def readRows(shards: list[Path], columns: tuple[str, ...]) -> Iterator[dict]:
    import pyarrow.parquet as pq

    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=256, columns=list(columns)):
            yield from batch.to_pylist()


def runLanguage(taskName: str, language: str, limit: int, out: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    task = TASKS[taskName]
    shards = sorted((BUILD / task.stage / language).glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no shards in {BUILD / task.stage / language}")
    docs = generate(readRows(shards, task.columns), task, language, limit)
    target = out / language / f"synth-{taskName}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(docs), temporary, compression="zstd")
    temporary.rename(target)
    print(f"{taskName} {language}: {len(docs)} documents, {sum(len(doc['content']) for doc in docs):,} characters -> {target}")


def run(args: argparse.Namespace) -> None:
    supported = TASKS[args.task].languages
    unsupported = [language for language in args.languages or [] if language not in supported]
    if unsupported:
        raise SystemExit(f"{args.task} does not support: {', '.join(unsupported)}")
    for language in args.languages or sorted(supported):
        runLanguage(args.task, language, args.limit, args.out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    command = parser.add_subparsers(required=True).add_parser("run")
    command.add_argument("--task", choices=sorted(TASKS), required=True)
    command.add_argument("--languages", nargs="+", choices=sorted(LANGUAGES), help="default: every language the task supports")
    command.add_argument("--limit", type=int, default=1000, help="documents per language")
    command.add_argument("--out", type=Path, default=DATA / "filtered")
    command.set_defaults(handler=run)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
