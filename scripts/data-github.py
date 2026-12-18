#!/usr/bin/env python3
"""Commit changes collected from permissively licensed GitHub repositories, for training only (the data is never republished).

    python -I scripts/data-github.py discover --min-stars 200 --limit 100     # repository candidates per language (GitHub API)
    python -I scripts/data-github.py scan --max-minutes 60                    # clone, filter and score commits; resumable
    python -I scripts/data-github.py scan --repo owner/name                   # one repository
    python -I scripts/data-github.py status                                   # progress and drop reasons
    python -I scripts/data-github.py import --min-score 0.4                   # data/filtered/<language>/github.parquet (needs pyarrow)
    python -I scripts/data-github.py exclude owner/name                       # removal request (owner/* for every repository of an owner)

Every scanned repository with kept commits is credited in docs/github-repos.md. Repositories in docs/excluded-repos.txt are never
collected, and `scan`, `import` and `exclude` delete what was collected from them before. Shards already built from an earlier
import keep that data until they are rebuilt.

A repository is taken only when every license file at its root is recognised as one of ALLOWED_LICENSES, and a commit only while
the license files had the same wording as they have now. A commit becomes one document in the format of data-commits.py: the main
file before the change, the commit message and the diff. Issue and pull request text is not collected. Author names and e-mail
addresses are not stored. Commits marked as written by an AI tool are dropped; unmarked ones cannot be detected.

`score` (0 to 1) is a heuristic for how useful a commit is for training. Its effect on a model has not been measured.

A repository is scanned again only when its default branch has moved, and then only the new commits. An interrupted scan continues
after the last processed commit. Set GITHUB_TOKEN for a higher API rate limit; cloning needs none.
"""

import argparse
import difflib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script folder off the path

from filters import ALLOWED_LICENSES, BENCHMARK_REPOS, SKIP_PATH, BenchmarkIndex, contentDropReason, contentHash, isEvalRepo, redact  # noqa: E402
from paths import DATA  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS = DATA / "benchmarks" / "items.jsonl"
API = "https://api.github.com"
USER_AGENT = "hoardwyrm-data-collector"
LANGUAGES = {"python": (".py",), "typescript": (".ts", ".tsx"), "rust": (".rs",), "go": (".go",)}
# repositories that SWE-bench style evals are built from; held out so those evals stay usable
EVAL_SOURCE_REPOS = frozenset([
    "astropy/astropy", "django/django", "matplotlib/matplotlib", "mwaskom/seaborn", "pallets/flask", "psf/requests",
    "pydata/xarray", "pylint-dev/pylint", "pytest-dev/pytest", "scikit-learn/scikit-learn", "sphinx-doc/sphinx", "sympy/sympy",
])
REPO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/(?!\.\.?$)[A-Za-z0-9._-]+")

LICENSE_FILE = re.compile(r"^(licen[sc]e|copying|unlicense)([._-].*)?$", re.IGNORECASE)
NOTICE_FILE = re.compile(r"^notice([._-].*)?$", re.IGNORECASE)
MIT_GRANT = "permission is hereby granted, free of charge, to any person obtaining a copy"
ISC_GRANT = re.compile(r"permission to use, copy, modify, and(/or)? distribute this software for any purpose")
# first match wins; every entry is a predicate over the lower-cased text with whitespace collapsed
LICENSE_TEXTS: dict[str, Callable[[str], bool]] = {
    "Apache-2.0": lambda text: "apache license" in text and "version 2.0" in text,
    "BSL-1.0": lambda text: "boost software license" in text,
    "MIT": lambda text: MIT_GRANT in text and "above copyright notice and this permission notice" in text,
    "MIT-0": lambda text: MIT_GRANT in text and "above copyright notice" not in text,
    "BSD-3-Clause": lambda text: "redistribution and use in source and binary forms" in text and "neither the name" in text,
    "BSD-2-Clause": lambda text: "redistribution and use in source and binary forms" in text and "advertising materials" not in text,
    "ISC": lambda text: bool(ISC_GRANT.search(text)) and "above copyright notice" in text,
    "0BSD": lambda text: bool(ISC_GRANT.search(text)) and "above copyright notice" not in text,
    "Unlicense": lambda text: "free and unencumbered software released into the public domain" in text,
    "CC0-1.0": lambda text: "cc0 1.0 universal" in text,
    "Zlib": lambda text: "altered source versions must be plainly marked" in text,
}
RESTRICTIVE = re.compile(
    r"general public license|mozilla public license|eclipse public license|commons clause|business source license|server side public license"
    r"|non-?commercial|sharealike|share-alike|elastic license|european union public"
)
FILE_HEADER_CHARS = 1500
SPDX_HEADER = re.compile(r"SPDX-License-Identifier:\s*\(?([A-Za-z0-9.+-]+(?:\s+(?:OR|AND|WITH)\s+[A-Za-z0-9.+-]+)*)")
COPYRIGHT_LINE = re.compile(r"^\W*copyright\s+(\(c\)|©|\d{4}).*$", re.IGNORECASE | re.MULTILINE)

BOT_AUTHOR = re.compile(r"\[bot\]|dependabot|renovate|greenkeeper|github-actions|pre-commit-ci|snyk|imgbot|allcontributors|mergify", re.IGNORECASE)
AI_MARK = re.compile(
    r"co-authored-by:.*\b(claude|copilot|cursor|devin|codex|aider|gemini|chatgpt|openai|anthropic|windsurf|jules)\b"
    r"|generated (with|by|using) \[?(claude|copilot|cursor|chatgpt|codex|aider|gemini|devin)|^aider:|🤖",
    re.IGNORECASE | re.MULTILINE,
)
TRAILER = re.compile(r"^(signed-off-by|co-authored-by|reviewed-by|acked-by|tested-by|reported-by|suggested-by|change-id|piperorigin-revid|cc):.*$", re.IGNORECASE | re.MULTILINE)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
VAGUE_SUBJECT = re.compile(r"(fix(es|ed)?|update[ds]?|changes?|wip|tmp|test|cleanup|clean up|minor|typo|refactor|misc|stuff)( (bug|code|tests?|files?|readme|it|[\w./-]+\.\w{1,5}))?\.?", re.IGNORECASE)
# reason -> pattern on the subject line
SUBJECT_RULES = {
    "bump": re.compile(r"\b(bump|upgrade)\b|^(chore|build)\(deps|\bupdate (dependencies|deps|lockfile)\b|^(release|version|prepare)\b|^v?\d+\.\d+(\.\d+)?$", re.IGNORECASE),
    "formatting": re.compile(r"\b(rustfmt|gofmt|prettier|black|isort|eslint|ruff format|reformat|formatting|lint(ing)? fix(es)?|fix lint)\b|^style(\(|:)", re.IGNORECASE),
    "revert": re.compile(r"^revert\b", re.IGNORECASE),
    "merge": re.compile(r"^merge (branch|pull request|remote)", re.IGNORECASE),
}
MIN_SUBJECT_CHARS = 12
TEST_PATH = re.compile(r"(^|/)(tests?|__tests__|testdata)/|(_test\.go|_test\.py|\.(test|spec)\.tsx?)$|(^|/)test_[^/]*\.py$")
INLINE_TEST = re.compile(r"^\+\s*#\[(cfg\(test\)|test|tokio::test)", re.MULTILINE)
INTENT = re.compile(r"\b(fix|add|implement|support|handle|prevent|avoid|allow|improve|optimi[sz]e|correct|resolve)", re.IGNORECASE)
WHY = re.compile(r"\b(because|so that|otherwise|instead|when|which|since|caus(e|es|ed|ing))\b|#\d+", re.IGNORECASE)
MAX_FILES = 10
MAX_CHANGED_LINES = 600
MAX_CHARS = 20_000  # as data-commits.py
# A file too long for that is cut to its start and the changed regions, with the widest margin that fits
HEADER_LINES = 20
CONTEXT_MARGINS = (60, 30, 15, 5)
SNAP_LINES = 20  # how much further a region may reach to begin and end at a blank line
ELISION = {"python": "# ...", "typescript": "// ...", "rust": "// ...", "go": "// ..."}
SAVE_EVERY = 50
CLONE_TIMEOUT_SECONDS = 1800
BATCH_ROWS = 2000


@dataclass(frozen=True)
class Store:
    """Where the collector reads and writes. `data` is git-ignored; `credits` and `excluded` are tracked."""

    data: Path = DATA / "github"
    filtered: Path = DATA / "filtered"
    credits: Path = ROOT / "docs" / "github-repos.md"
    excluded: Path = ROOT / "docs" / "excluded-repos.txt"

    def records(self, repo: str) -> Path:
        return self.data / "raw" / f"{slug(repo)}.jsonl"

    def clone(self, repo: str) -> Path:
        return self.data / "clones" / f"{slug(repo)}.git"

    def licenses(self, repo: str) -> Path:
        return self.data / "licenses" / f"{slug(repo)}.txt"


@dataclass(frozen=True)
class Change:
    path: str
    status: str  # git name-status letter
    before: str
    after: str

    def diff(self) -> str:
        before, after = (text.rstrip("\n").split("\n") if text else [] for text in (self.before, self.after))
        return "\n".join(difflib.unified_diff(before, after, self.path, self.path, lineterm=""))


@dataclass(frozen=True)
class Commit:
    sha: str
    author: str
    message: str

    @property
    def subject(self) -> str:
        return self.message.strip().split("\n")[0].strip()


def slug(repo: str) -> str:
    return repo.replace("/", "__")


def readJson(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def writeText(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def writeJson(path: Path, value: dict) -> None:
    writeText(path, json.dumps(value, indent=1, sort_keys=True))


# --- exclusion and repository rules


def excludedPatterns(store: Store) -> set[str]:
    lines = store.excluded.read_text().splitlines() if store.excluded.exists() else []
    return {line.split("#")[0].strip().lower() for line in lines} - {""}


def isExcluded(repo: str, patterns: set[str]) -> bool:
    name = repo.lower()
    return name in patterns or f"{name.split('/')[0]}/*" in patterns


def repoSkipReason(repo: str, patterns: set[str]) -> str | None:
    checks = [
        ("bad-name", not REPO_NAME.fullmatch(repo)),
        ("excluded", isExcluded(repo, patterns)),
        ("benchmark-repo", repo.lower() in BENCHMARK_REPOS),
        ("eval-source-repo", repo.lower() in EVAL_SOURCE_REPOS),
        ("eval-repo", isEvalRepo(repo)),
    ]
    return next((reason for reason, failed in checks if failed), None)


def purgeExcluded(store: Store) -> list[str]:
    """Delete everything collected from excluded repositories, then rewrite the credits."""
    patterns = excludedPatterns(store)
    state = readJson(store.data / "state.json")
    gone = [repo for repo in state if isExcluded(repo, patterns)]
    for repo in gone:
        store.records(repo).unlink(missing_ok=True)
        store.licenses(repo).unlink(missing_ok=True)
        shutil.rmtree(store.clone(repo), ignore_errors=True)
        del state[repo]
    writeJson(store.data / "state.json", state)
    writeCredits(store, state)
    return gone


# --- GitHub API


def rateLimitWait(error: urllib.error.HTTPError) -> float | None:
    """Seconds to wait if the error is a rate limit, else None."""
    if error.code not in (403, 429):
        return None
    if error.headers.get("retry-after"):
        return float(error.headers["retry-after"])
    if error.headers.get("x-ratelimit-remaining") != "0":
        return None
    return max(1.0, float(error.headers.get("x-ratelimit-reset", 0)) - time.time() + 1)


def tryGet(request: urllib.request.Request) -> tuple[dict | None, float]:
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response), 0.0
    except urllib.error.HTTPError as error:
        wait = rateLimitWait(error)
        if wait is None:
            raise
        return None, wait


def apiGet(route: str) -> dict:
    request = urllib.request.Request(f"{API}{route}", headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
    if os.environ.get("GITHUB_TOKEN"):
        request.add_unredirected_header("Authorization", f"Bearer {os.environ['GITHUB_TOKEN']}")
    result, wait = tryGet(request)
    while result is None:
        print(f"rate limited, waiting {wait:.0f} s", flush=True)
        time.sleep(wait)
        result, wait = tryGet(request)
    return result


def candidate(item: dict, language: str) -> dict:
    return {
        "language": language, "stars": item["stargazers_count"], "sizeMb": item["size"] / 1000,
        "spdx": (item.get("license") or {}).get("spdx_id"),
    }


def searchRepos(language: str, minStars: int, maxStars: int | None, limit: int) -> Iterator[dict]:
    stars = f"{minStars}..{maxStars}" if maxStars else f">={minStars}"
    query = urllib.parse.quote(f"language:{language} stars:{stars} archived:false mirror:false")
    for page in range(1, math.ceil(min(limit, 1000) / 100) + 1):
        items = apiGet(f"/search/repositories?q={query}&sort=stars&order=desc&per_page=100&page={page}")["items"]
        yield from items[: limit - (page - 1) * 100]
        if len(items) < 100:
            return


def licenseAllowed(spdx: str | None) -> bool:
    """GitHub's detection is only a first filter; NOASSERTION (for example dual licenses) is decided from the files."""
    return spdx in ALLOWED_LICENSES | {"NOASSERTION"}


def discover(args: argparse.Namespace) -> None:
    store = Store()
    repos = readJson(store.data / "repos.json")
    patterns = excludedPatterns(store)
    for language in args.languages:
        found = {
            item["full_name"]: candidate(item, language)
            for item in searchRepos(language, args.minStars, args.maxStars, args.limit)
        }
        usable = {name: info for name, info in found.items() if licenseAllowed(info["spdx"]) and not repoSkipReason(name, patterns)}
        repos.update(usable)
        writeJson(store.data / "repos.json", repos)
        print(f"{language}: {len(usable)} of {len(found)} repositories usable", flush=True)


# --- git


def git(directory: Path, *args: str) -> bytes:
    command = ["git", "-c", "core.quotePath=false", "--git-dir", str(directory), *args]
    return subprocess.run(command, capture_output=True, check=True).stdout


def gitText(directory: Path, *args: str) -> str:
    return git(directory, *args).decode(errors="replace")


def hasObject(directory: Path, name: str) -> bool:
    return subprocess.run(["git", "--git-dir", str(directory), "cat-file", "-e", name], capture_output=True).returncode == 0


def remoteHead(url: str) -> str:
    out = subprocess.run(["git", "ls-remote", "--", url, "HEAD"], capture_output=True, check=True, text=True, timeout=120).stdout
    return out.split()[0] if out else ""


def cloneAt(url: str, directory: Path, head: str) -> None:
    """Bare single-branch clone; an existing clone that already has `head` is reused. Nothing from the repository is ever run."""
    if directory.exists() and hasObject(directory, f"{head}^{{commit}}"):
        return
    shutil.rmtree(directory, ignore_errors=True)
    directory.parent.mkdir(parents=True, exist_ok=True)
    command = ["git", "-c", "protocol.ext.allow=never", "clone", "-q", "--bare", "--single-branch", "--no-tags", "--", url, str(directory)]
    subprocess.run(command, check=True, capture_output=True, timeout=CLONE_TIMEOUT_SECONDS)


def blob(directory: Path, sha: str, path: str) -> str | None:
    """File content at a commit, or None when it is not there or not UTF-8."""
    name = f"{sha}:{path}"
    if not hasObject(directory, name):
        return None
    raw = git(directory, "cat-file", "blob", name)
    return raw.decode() if isUtf8(raw) else None


def isUtf8(raw: bytes) -> bool:
    try:
        raw.decode()
    except UnicodeDecodeError:
        return False
    return True


def rootFiles(directory: Path, sha: str, pattern: re.Pattern) -> list[str]:
    entries = gitText(directory, "ls-tree", sha).splitlines()
    named = (entry.split("\t", 1) for entry in entries)
    return sorted(path for meta, path in named if meta.split()[1] == "blob" and pattern.match(path))


def nestedLicenseDirs(directory: Path, sha: str) -> set[str]:
    """Sub-folders with their own license file: usually vendored code, which the root license does not cover."""
    paths = gitText(directory, "ls-tree", "-r", "--name-only", sha).splitlines()
    split = (path.rsplit("/", 1) for path in paths if "/" in path)
    return {f"{folder}/" for folder, name in split if LICENSE_FILE.match(name)}


# --- licenses


def collapse(text: str) -> str:
    return " ".join(text.lower().split())


def identifyLicense(text: str) -> str | None:
    collapsed = collapse(text)
    if RESTRICTIVE.search(collapsed):
        return None
    return next((name for name, matches in LICENSE_TEXTS.items() if matches(collapsed)), None)


def licenseWording(directory: Path, sha: str) -> tuple[str, ...]:
    """The license files with copyright lines and digits removed, so a new year is not a new license."""
    texts = (blob(directory, sha, path) or "" for path in rootFiles(directory, sha, LICENSE_FILE))
    return tuple(sorted(collapse(re.sub(r"\d+", "", COPYRIGHT_LINE.sub("", text))) for text in texts))


@dataclass(frozen=True)
class License:
    names: tuple[str, ...]
    notices: tuple[str, ...]
    text: str


def readLicense(directory: Path, head: str) -> License | None:
    """None unless there is at least one license file and every one of them is recognised and allowed."""
    paths = rootFiles(directory, head, LICENSE_FILE)
    texts = {path: blob(directory, head, path) or "" for path in [*paths, *rootFiles(directory, head, NOTICE_FILE)]}
    names = [identifyLicense(texts[path]) for path in paths]
    if not names or not all(name in ALLOWED_LICENSES for name in names):
        return None
    joined = "\n".join(f"===== {path} =====\n{text}" for path, text in texts.items())
    notices = dict.fromkeys(cleanNotice(match.group(0)) for match in COPYRIGHT_LINE.finditer(joined))
    return License(tuple(sorted(set(names))), tuple(notices), joined)


def cleanNotice(line: str) -> str:
    """One table-safe line without the holder's e-mail address."""
    return " ".join(redact(re.sub(r"\s*<[^<>\s]+@[^<>\s]+>", "", line).strip(" \t\r\n#*/"))[0].split())


def fileLicenseAllowed(content: str) -> bool:
    head = content[:FILE_HEADER_CHARS]
    declared = SPDX_HEADER.search(head)
    if declared:
        return any(part in ALLOWED_LICENSES for part in re.split(r"\s+OR\s+", declared.group(1)))
    return not RESTRICTIVE.search(collapse(head))


# --- commits


def readCommit(directory: Path, sha: str) -> Commit:
    author, message = gitText(directory, "show", "-s", "--format=%an <%ae>%x00%B", sha).split("\0", 1)
    return Commit(sha, author, message)


def messageReason(commit: Commit) -> str | None:
    """Reason to drop a commit before reading any file."""
    checks = [
        ("bot", bool(BOT_AUTHOR.search(commit.author))),
        ("ai-marked", bool(AI_MARK.search(commit.message) or AI_MARK.search(f"co-authored-by: {commit.author}"))),
        ("vague-message", len(commit.subject) < MIN_SUBJECT_CHARS or bool(VAGUE_SUBJECT.fullmatch(commit.subject))),
    ]
    reason = next((name for name, failed in checks if failed), None)
    return reason or next((name for name, pattern in SUBJECT_RULES.items() if pattern.search(commit.subject)), None)


def cleanMessage(message: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", TRAILER.sub("", HTML_COMMENT.sub("", message.replace("\r\n", "\n")))).strip()


def changedPaths(directory: Path, sha: str) -> list[tuple[str, str]]:
    out = gitText(directory, "diff-tree", "--no-commit-id", "--name-status", "--no-renames", "-r", "-z", sha).split("\0")
    return list(zip(out[0::2], out[1::2]))


def codePaths(paths: list[tuple[str, str]], language: str, nested: set[str]) -> list[tuple[str, str]]:
    return [
        (status, path) for status, path in paths
        if status in ("A", "M") and path.endswith(LANGUAGES[language]) and not SKIP_PATH.search(path)
        and not any(path.startswith(folder) for folder in nested)
    ]


def readChange(directory: Path, sha: str, status: str, path: str) -> Change | None:
    before = "" if status == "A" else blob(directory, f"{sha}^", path)
    after = blob(directory, sha, path)
    return None if before is None or after is None else Change(path, status, before, after)


def changeReason(change: Change, index: BenchmarkIndex) -> str | None:
    checks = [
        ("file-license", not fileLicenseAllowed(change.after)),
        ("benchmark", bool(index.matches(change.after))),
    ]
    reason = next((name for name, failed in checks if failed), None)
    return reason or contentDropReason(change.after, len(change.after.encode()), change.path)


def changedLines(diff: str) -> int:
    return sum(line.startswith(("+", "-")) and not line.startswith(("+++", "---")) for line in diff.split("\n"))


def mainChange(changes: list[Change]) -> Change | None:
    """The changed source file shown in full: a modified non-test file with the largest diff."""
    modified = [change for change in changes if change.status == "M" and not TEST_PATH.search(change.path)]
    return max(modified, key=lambda change: changedLines(change.diff()), default=None)


def isWhitespaceOnly(changes: list[Change]) -> bool:
    return all("".join(change.before.split()) == "".join(change.after.split()) for change in changes)


@dataclass(frozen=True)
class Traits:
    """What the score is computed from."""

    message: str
    files: int
    lines: int
    hasTests: bool
    stars: int


# name -> (weight, value in 0..1); the weights add up to 1
SIGNALS: dict[str, tuple[float, Callable[[Traits], float]]] = {
    "tests": (0.25, lambda traits: float(traits.hasTests)),
    "explains": (0.25, lambda traits: min(1.0, len(traits.message.partition("\n")[2].strip()) / 200) * 0.6 + 0.4 * bool(WHY.search(traits.message))),
    "intent": (0.1, lambda traits: float(bool(INTENT.search(traits.message.split("\n")[0])))),
    "focus": (0.15, lambda traits: 1.0 / max(1, traits.files - 1)),
    "size": (0.15, lambda traits: 1.0 if 5 <= traits.lines <= 150 else 0.3),
    "stars": (0.1, lambda traits: min(1.0, math.log10(traits.stars + 1) / 4)),
}


def scoreCommit(traits: Traits) -> float:
    return round(sum(weight * value(traits) for weight, value in SIGNALS.values()), 3)


@dataclass(frozen=True)
class RepoScan:
    """What stays the same for every commit of one repository scan."""

    repo: str
    language: str
    stars: int
    directory: Path
    licenses: tuple[str, ...]
    wording: tuple[str, ...]
    nested: set[str]
    index: BenchmarkIndex


def judge(scan: RepoScan, sha: str) -> tuple[str | None, dict | None]:
    """(drop reason, None) or (None, record)."""
    commit = readCommit(scan.directory, sha)
    paths = changedPaths(scan.directory, sha)
    selected = codePaths(paths, scan.language, scan.nested)
    reason = messageReason(commit) or ("no-code" if not selected else None) or ("too-many-files" if len(paths) > MAX_FILES else None)
    if reason:
        return reason, None
    if licenseWording(scan.directory, sha) != scan.wording:
        return "other-license-at-commit", None
    return judgeChanges(scan, commit, [readChange(scan.directory, sha, status, path) for status, path in selected])


def judgeChanges(scan: RepoScan, commit: Commit, read: list[Change | None]) -> tuple[str | None, dict | None]:
    changes = [change for change in read if change and change.before != change.after]
    if len(changes) < len(read) or not changes:
        return "unreadable-or-unchanged", None
    reason = next(filter(None, (changeReason(change, scan.index) for change in changes)), None)
    main = mainChange(changes)
    if reason or not main:
        return reason or "no-modified-source", None
    if isWhitespaceOnly(changes):
        return "whitespace-only", None
    return judgeDocument(scan, commit, main, changes)


def widen(lines: list[str], start: int, end: int, margin: int) -> tuple[int, int]:
    low, high = max(0, start - margin), min(len(lines), end + margin)
    return (
        next((index for index in range(low, max(low - SNAP_LINES, 0), -1) if not lines[index - 1].strip()), low),
        next((index for index in range(high, min(high + SNAP_LINES, len(lines))) if not lines[index].strip()), high),
    )


def mergeRanges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        joins = bool(merged) and start <= merged[-1][1]
        merged[-1 if joins else len(merged):] = [(merged[-1][0], max(end, merged[-1][1])) if joins else (start, end)]
    return merged


def excerpt(change: Change, marker: str, margin: int) -> str:
    """The earlier file cut to its first lines and the surroundings of each change; `marker` stands for what was left out."""
    before, after = (text.rstrip("\n").split("\n") for text in (change.before, change.after))
    changed = [(start, end) for tag, start, end, _, _ in difflib.SequenceMatcher(a=before, b=after).get_opcodes() if tag != "equal"]
    kept = mergeRanges([(0, min(HEADER_LINES, len(before))), *(widen(before, start, end, margin) for start, end in changed)])
    body = f"\n{marker}\n".join("\n".join(before[start:end]).strip("\n") for start, end in kept)
    return body if kept[-1][1] >= len(before) else f"{body}\n{marker}"


def fitContext(change: Change, marker: str, budget: int) -> str | None:
    """The whole earlier file if it fits, else the widest excerpt that does."""
    candidates = itertools.chain([change.before.rstrip()], (excerpt(change, marker, margin) for margin in CONTEXT_MARGINS))
    return next((text for text in candidates if len(text) <= budget), None)


def judgeDocument(scan: RepoScan, commit: Commit, main: Change, changes: list[Change]) -> tuple[str | None, dict | None]:
    message = cleanMessage(commit.message)
    diff = "\n".join(change.diff() for change in sorted(changes, key=lambda change: change.path != main.path))
    tail = f"\n\nCommit message: {message}\n\n{diff}\n"
    lines = changedLines(diff)
    context = fitContext(main, ELISION[scan.language], MAX_CHARS - len(tail)) if lines <= MAX_CHANGED_LINES else None
    if context is None:
        return "too-long", None
    content = context + tail
    if contentDropReason(content, len(content.encode()), main.path):
        return "content", None
    cleaned, _ = redact(content)
    tests = any(TEST_PATH.search(change.path) for change in changes) or bool(INLINE_TEST.search(diff))
    return None, {
        "sha": commit.sha, "repo": scan.repo, "language": scan.language, "path": main.path, "licenses": list(scan.licenses),
        "stars": scan.stars, "score": scoreCommit(Traits(message, len(changes), lines, tests, scan.stars)), "content": cleaned,
    }


# --- scanning


def parseLine(line: str) -> dict | None:
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def readRecords(path: Path) -> list[dict]:
    """Records of one repository; a line cut off by a crash is ignored."""
    lines = path.read_text().splitlines() if path.exists() else []
    return list(filter(None, map(parseLine, lines)))


def commitRange(directory: Path, target: str, done: str, limit: int) -> list[str]:
    """Newest first, without merges. `done` is the head of the last finished scan; history rewritten since then means a full walk."""
    since = [f"^{done}"] if done and hasObject(directory, f"{done}^{{commit}}") else []
    # --min-parents=1 leaves out the root commit, which has no earlier file to show
    return gitText(directory, "rev-list", "--topo-order", "--no-merges", "--min-parents=1", f"--max-count={limit}", target, *since).split()


def walkCommits(scan: RepoScan, store: Store, entry: dict, shas: list[str], save: Callable[[], None], deadline: float) -> bool:
    """Judge the commits after `entry["cursor"]`; True when all are done."""
    start = shas.index(entry["cursor"]) + 1 if entry.get("cursor") in shas else 0
    records = readRecords(store.records(scan.repo))
    known = {record["sha"] for record in records}
    drops = Counter(entry.get("drops", {}))
    target = store.records(scan.repo)
    writeText(target, "".join(json.dumps(record) + "\n" for record in records))  # repairs a cut-off last line
    with target.open("a") as out:
        for number, sha in enumerate(shas[start:], start + 1):
            if time.monotonic() >= deadline:
                return False
            reason, record = (None, None) if sha in known else judge(scan, sha)
            out.write(f"{json.dumps(record)}\n" if record else "")
            out.flush()
            drops.update([reason] if reason else [])
            known.update([sha] if record else [])
            entry.update(cursor=sha, drops=dict(drops), kept=len(known), seen=number)
            if number % SAVE_EVERY == 0:
                save()
    return True


def scanRepo(store: Store, state: dict, repo: str, info: dict, url: str, index: BenchmarkIndex, maxCommits: int, deadline: float) -> str:
    """Scan what is new in one repository and return what happened."""
    entry = state.setdefault(repo, {})
    head = remoteHead(url)
    if not head or head == entry.get("head"):
        return "unchanged" if head else "empty"
    directory = store.clone(repo)
    target = entry.get("target") or head
    cloneAt(url, directory, target if directory.exists() else head)
    if not hasObject(directory, f"{target}^{{commit}}"):
        target = head
        entry.pop("cursor", None)
    # Nothing was read at a head skipped for its license, so it does not bound the next walk.
    done = "" if entry.get("skipped") == "license" else entry.get("head", "")
    found = readLicense(directory, target)
    if not found:
        entry.update(head=target, target=None, cursor=None, skipped="license")
        return "skipped: license"
    writeText(store.licenses(repo), found.text)
    entry.update(
        language=info["language"], stars=info["stars"], target=target, licenses=list(found.names), notices=list(found.notices),
        collected=date.today().isoformat(), skipped=None,
    )
    scan = RepoScan(repo, info["language"], info["stars"], directory, found.names, licenseWording(directory, target), nestedLicenseDirs(directory, target), index)
    shas = commitRange(directory, target, done, maxCommits)

    def save() -> None:
        writeJson(store.data / "state.json", state)
        writeCredits(store, state)

    finished = walkCommits(scan, store, entry, shas, save, deadline)
    if finished:
        entry.update(head=target, target=None, cursor=None)
    return f"{'done' if finished else 'paused'}: {entry.get('kept', 0)} commits kept of {len(shas)} new"


def scanSafely(store: Store, state: dict, repo: str, info: dict, args: argparse.Namespace, index: BenchmarkIndex, deadline: float) -> str:
    """One broken or unreachable repository must not stop the run."""
    try:
        return scanRepo(store, state, repo, info, f"https://github.com/{repo}.git", index, args.maxCommits, deadline)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        return f"error: {type(error).__name__}"


def scanTargets(store: Store, args: argparse.Namespace) -> dict[str, dict]:
    """The repositories to visit, most starred first. Ones given with --repo are looked up and remembered."""
    repos = readJson(store.data / "repos.json")
    unknown = [repo for repo in args.repos if repo not in repos and REPO_NAME.fullmatch(repo)]
    looked = {repo: apiGet(f"/repos/{repo}") for repo in unknown}
    repos.update({
        repo: candidate(item, item["language"].lower())
        for repo, item in looked.items() if (item["language"] or "").lower() in LANGUAGES and licenseAllowed((item.get("license") or {}).get("spdx_id"))
    })
    writeJson(store.data / "repos.json", repos)
    patterns = excludedPatterns(store)
    wanted = {repo: repos[repo] for repo in args.repos if repo in repos} if args.repos else repos
    usable = [
        (repo, info) for repo, info in wanted.items()
        if info["language"] in args.languages and info["sizeMb"] <= args.maxRepoMb and not repoSkipReason(repo, patterns)
    ]
    return dict(sorted(usable, key=lambda item: -item[1]["stars"]))


def scan(args: argparse.Namespace) -> None:
    store = Store()
    if not BENCHMARKS.exists():
        sys.exit("no benchmark index: run `data-filter.py benchmarks` first")
    index = BenchmarkIndex.load(BENCHMARKS)
    purgeExcluded(store)
    targets = scanTargets(store, args)
    state = readJson(store.data / "state.json")
    deadline = time.monotonic() + args.maxMinutes * 60 if args.maxMinutes else math.inf
    for number, (repo, info) in enumerate(targets.items(), 1):
        if time.monotonic() >= deadline:
            print("time limit reached; run again to continue", flush=True)
            return
        outcome = scanSafely(store, state, repo, info, args, index, deadline)
        writeJson(store.data / "state.json", state)
        writeCredits(store, state)
        print(f"[{number}/{len(targets)}] {repo}: {outcome}", flush=True)
        if not args.keepClones and not state.get(repo, {}).get("target"):
            shutil.rmtree(store.clone(repo), ignore_errors=True)
        time.sleep(0 if outcome == "unchanged" else args.pauseSeconds)


# --- credits, import, status


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("<", "&lt;")


def creditRow(repo: str, entry: dict) -> str:
    notices = "<br>".join(map(cell, entry["notices"])) or "no copyright line in the license files"
    commit = entry.get("head") or entry.get("target") or ""
    return f"| [{repo}](https://github.com/{repo}) | {notices} | {', '.join(entry['licenses'])} | `{commit[:12]}` | {entry['collected']} |"


def writeCredits(store: Store, state: dict) -> None:
    rows = [creditRow(repo, entry) for repo, entry in sorted(state.items(), key=lambda item: item[0].lower()) if entry.get("kept")]
    header = [
        "# GitHub repositories in the training data",
        "",
        "Written by `scripts/data-github.py`; do not edit by hand. Commit changes and messages of these repositories are used for",
        "training and are not republished. Ship this list with any published weights. To have a repository left out, open an issue:",
        "it goes on [excluded-repos.txt](excluded-repos.txt).",
        "",
        "| repository | copyright notice | license | read up to | collected |",
        "|---|---|---|---|---|",
    ]
    writeText(store.credits, "\n".join([*header, *rows]) + "\n")


def importedElsewhere(store: Store, language: str) -> set[str]:
    """Commits already in the CommitPackFT import."""
    path = store.filtered / language / "commits.parquet"
    if not path.exists():
        return set()
    import pyarrow.parquet as pq

    return set(pq.read_table(path, columns=["hexsha"])["hexsha"].to_pylist())


def recordRefs(path: Path) -> Iterator[tuple[float, str, str, Path, int]]:
    """(score, content hash, sha, file, line offset) without keeping the content in memory."""
    with path.open("rb") as handle:
        offset = 0
        for line in handle:
            record = parseLine(line.decode(errors="replace"))
            if record:
                yield record["score"], contentHash(record["content"]), record["sha"], path, offset
            offset += len(line)


def selectRefs(store: Store, language: str, repos: list[str], minScore: float, maxPerRepo: int) -> list[tuple[Path, int]]:
    """The best commits of each repository, best first, each commit and content once."""
    perRepo = (sorted(recordRefs(store.records(repo)), reverse=True)[:maxPerRepo] for repo in repos if store.records(repo).exists())
    ranked = sorted((ref for refs in perRepo for ref in refs if ref[0] >= minScore), reverse=True)
    skip = importedElsewhere(store, language)
    byHash = {ref[1]: ref for ref in ranked if ref[2] not in skip}
    return [(ref[3], ref[4]) for ref in sorted(byHash.values(), reverse=True)]


def recordAt(path: Path, offset: int) -> dict:
    with path.open("rb") as handle:
        handle.seek(offset)
        return json.loads(handle.readline())


def row(record: dict) -> dict:
    """The filtered schema of the other sources; the score is not a column because pack concatenates shards of one schema."""
    content = record["content"]
    return {
        "hexsha": record["sha"], "language": record["language"], "repo": f"commit:{record['repo']}@{record['sha'][:12]}",
        "path": record["path"], "licenses": record["licenses"], "stars": record["stars"], "size": len(content.encode()),
        "split": "train", "contentHash": contentHash(content), "content": content,
    }


def importLanguage(store: Store, language: str, repos: list[str], minScore: float, maxPerRepo: int, maxChars: float) -> int:
    """Write the best commits up to the character budget; returns how many."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    target = store.filtered / language / "github.parquet"
    refs = selectRefs(store, language, repos, minScore, maxPerRepo)
    if not refs:
        target.unlink(missing_ok=True)
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    writer, written, chars = None, 0, 0
    for start in range(0, len(refs), BATCH_ROWS):
        rows = [row(recordAt(*ref)) for ref in refs[start : start + BATCH_ROWS]]
        rows = [item for item in rows if (chars := chars + len(item["content"])) <= maxChars]
        if not rows:
            break
        table = pa.Table.from_pylist(rows)
        writer = writer or pq.ParquetWriter(temporary, table.schema, compression="zstd")
        writer.write_table(table)
        written += len(rows)
    if not writer:
        target.unlink(missing_ok=True)
        return 0
    writer.close()
    temporary.replace(target)
    return written


def importCommits(args: argparse.Namespace) -> None:
    store = Store()
    purgeExcluded(store)
    state = readJson(store.data / "state.json")
    maxChars = args.maxMChars * 1e6 if args.maxMChars else math.inf
    counts = {
        language: importLanguage(
            store, language, [repo for repo, entry in state.items() if entry.get("language") == language],
            args.minScore, args.maxPerRepo, maxChars,
        )
        for language in args.languages
    }
    writeJson(store.data / "manifest.json", {"collected": counts, "minScore": args.minScore, "maxPerRepo": args.maxPerRepo, "maxMChars": args.maxMChars})
    print(f"imported: {counts}", flush=True)


def status(args: argparse.Namespace) -> None:
    store = Store()
    repos, state = readJson(store.data / "repos.json"), readJson(store.data / "state.json")
    finished = sum(bool(entry.get("head")) and not entry.get("target") for entry in state.values())
    print(f"{len(repos)} candidates, {finished} scanned, {sum(bool(entry.get('target')) for entry in state.values())} part-way")
    print(f"kept: {sum(entry.get('kept', 0) for entry in state.values())} commits")
    print(f"dropped: {dict(sum((Counter(entry.get('drops', {})) for entry in state.values()), Counter()).most_common())}")


def exclude(args: argparse.Namespace) -> None:
    store = Store()
    added = [name for name in args.names if name.lower() not in excludedPatterns(store)]
    text = store.excluded.read_text() if store.excluded.exists() else ""
    writeText(store.excluded, text + "".join(f"{name}\n" for name in added))
    print(f"excluded {', '.join(args.names)}; deleted data of {len(purgeExcluded(store))} repositories")
    print("run `import` again and rebuild the shards to remove it from already imported data")


def credits(args: argparse.Namespace) -> None:
    store = Store()
    writeCredits(store, readJson(store.data / "state.json"))


def buildParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    handlers = {"discover": discover, "scan": scan, "import": importCommits, "status": status, "exclude": exclude, "credits": credits}
    parsers = {name: commands.add_parser(name) for name in handlers}
    for name, handler in handlers.items():
        parsers[name].set_defaults(handler=handler)
    for name in ("discover", "scan", "import"):
        parsers[name].add_argument("--languages", dest="languages", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    parsers["discover"].add_argument("--min-stars", dest="minStars", type=int, default=100)
    parsers["discover"].add_argument("--max-stars", dest="maxStars", type=int, help="with --min-stars, reaches past the 1000-result search limit")
    parsers["discover"].add_argument("--limit", dest="limit", type=int, default=100, help="repositories per language, at most 1000")
    parsers["scan"].add_argument("--repo", dest="repos", action="append", default=[])
    parsers["scan"].add_argument("--max-minutes", dest="maxMinutes", type=float)
    parsers["scan"].add_argument("--max-commits", dest="maxCommits", type=int, default=3000, help="newest commits per repository and scan; older ones are not revisited")
    parsers["scan"].add_argument("--max-repo-mb", dest="maxRepoMb", type=float, default=500)
    parsers["scan"].add_argument("--pause-seconds", dest="pauseSeconds", type=float, default=5)
    parsers["scan"].add_argument("--keep-clones", dest="keepClones", action="store_true")
    parsers["import"].add_argument("--min-score", dest="minScore", type=float, default=0.0)
    parsers["import"].add_argument("--max-per-repo", dest="maxPerRepo", type=int, default=500, help="so no repository dominates")
    parsers["import"].add_argument("--max-mchars", dest="maxMChars", type=float, help="million characters per language, best first")
    parsers["exclude"].add_argument("names", nargs="+")
    return parser


def main() -> None:
    args = buildParser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
