#!/usr/bin/env python3
"""Documentation and coding-fundamentals sources: clone the repositories and add their files to the filtered shards.

    python3 -I scripts/data-docs.py fetch         # shallow, sparse clones into data/docs-raw/ (needs git and the network)
    python3 -I scripts/data-docs.py check         # apply every filter and print counts, write no data (standard library only)
    python3 -I scripts/data-docs.py attribution   # rewrite docs/attribution.md from the fetched commits
    python  -I scripts/data-docs.py import        # data/filtered (and frameworks) docs.parquet (needs pyarrow)

Run `import` before the dedup stage, which then treats these files like the Stack's. Each file passes the license set
DOC_LICENSES (scripts/filters.py), the content filters, the benchmark leakage check and redaction. The line-length and
alphanumeric rules are not applied, because they are tuned for code. All rows go to the train split, so the eval stays code only.
mdBook include directives and GitHub docs' data tags are replaced by the text they point to. A source is added by adding an entry to SOURCES.
A source with language GENERAL has no programming language: each of its files goes to one language, chosen by a hash of its path.
The cloned repositories are untrusted data: nothing in them is executed, and no file outside a clone is ever read.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))  # -I leaves the script folder off the path

from filters import DOC_LICENSES, BenchmarkIndex, contentDropReason, contentHash, redact  # noqa: E402

ROOT = SCRIPTS.parent
RAW = ROOT / "data" / "docs-raw"
OUT = ROOT / "data" / "filtered"
FRAMEWORKS_OUT = ROOT / "data" / "frameworks" / "deduped"  # packed as its own build: HOARDWYRM_BUILD=frameworks
BENCHMARKS = ROOT / "data" / "benchmarks" / "items.jsonl"
ATTRIBUTION = ROOT / "docs" / "attribution.md"
# packing keeps at most 2 MB per repository, so a large source is split into several pseudo-repositories
PART_CHARS = 1_500_000
OPEN_PUBLICATION = re.compile(r"open\s+publication\s+license", re.IGNORECASE)
PUBLIC_DOMAIN = re.compile(r"public\s+domain|\bCC0\b", re.IGNORECASE)
INCLUDE = re.compile(r"\{\{#(?:rustdoc_include|include|playground)\s+([^\s}]+)[^}]*\}\}")
ANCHOR_LINE = re.compile(r"ANCHOR(?:_END)?:\s*[\w-]+")
LIQUID_DATA = re.compile(r"\{%-?\s*data\s+(reusables|variables)\.([\w.-]+)\s*-?%\}")
LIQUID_DEPTH = 3  # shared snippets refer to variables and to other snippets
RUST_LICENSES = ("MIT", "Apache-2.0")
RUST_LICENSE_FILES = ("LICENSE-APACHE", "LICENSE-MIT")
GENERAL = "general"  # not tied to a programming language


def publicDomainPep(content: str) -> bool:
    return bool(PUBLIC_DOMAIN.search(content)) and not OPEN_PUBLICATION.search(content)


@dataclass(frozen=True)
class Source:
    name: str
    language: str
    repo: str  # GitHub owner/name
    licenses: tuple[str, ...]
    holder: str
    folders: tuple[str, ...]  # sparse checkout; files at the repository root are always present
    patterns: tuple[str, ...]  # files taken, as globs from the repository root
    licenseFiles: tuple[str, ...] = ()  # must exist in the clone
    branch: str = ""  # empty: the default branch
    accepts: Callable[[str], bool] = lambda content: True  # per-file license wording check
    sparse: bool = True  # False: check out the whole repository
    specialistOnly: bool = False  # kept out of the base data; goes to data/frameworks for the language specialists
    includes: str = "mdbook"  # which entry of RESOLVERS inlines the text its pages refer to


SOURCES = [
    Source("rust-book", "rust", "rust-lang/book", RUST_LICENSES, "The Rust Project Developers", ("src", "listings"), ("src/**/*.md",), RUST_LICENSE_FILES),
    Source("rust-by-example", "rust", "rust-lang/rust-by-example", RUST_LICENSES, "The Rust Project Developers", ("src",), ("src/**/*.md",), RUST_LICENSE_FILES),
    Source("rust-reference", "rust", "rust-lang/reference", RUST_LICENSES, "The Rust Project Developers", ("src",), ("src/**/*.md",), RUST_LICENSE_FILES),
    Source("rust-api-guidelines", "rust", "rust-lang/api-guidelines", RUST_LICENSES, "The Rust Project Developers", ("src",), ("src/**/*.md",), RUST_LICENSE_FILES),
    Source("rust-rfcs", "rust", "rust-lang/rfcs", RUST_LICENSES, "The Rust Project Developers and RFC authors", ("text",), ("text/**/*.md",), RUST_LICENSE_FILES),
    Source("rustonomicon", "rust", "rust-lang/nomicon", RUST_LICENSES, "The Rust Project Developers", ("src",), ("src/**/*.md",), RUST_LICENSE_FILES),
    Source(
        "python-docs", "python", "python/cpython", ("PSF-2.0",), "Python Software Foundation", ("Doc",),
        tuple(f"Doc/{folder}/**/*.rst" for folder in ("tutorial", "library", "reference", "howto", "faq", "extending")), ("LICENSE",), "3.15",
    ),
    Source(
        "peps", "python", "python/peps", ("LicenseRef-PublicDomain", "CC0-1.0"), "PEP authors (public domain or CC0)", ("peps",),
        ("peps/pep-*.rst",), accepts=publicDomainPep,
    ),
    Source("google-python-style", "python", "google/styleguide", ("CC-BY-3.0", "Apache-2.0"), "Google", (), ("pyguide.md",), ("LICENSE",)),
    Source(
        "go-website", "go", "golang/website", ("CC-BY-4.0", "BSD-3-Clause"), "The Go Authors", ("_content/doc", "_content/ref", "_content/blog", "_content/tour"),
        (*(f"_content/{folder}/**/*.{suffix}" for folder in ("doc", "ref", "blog") for suffix in ("md", "html")), "_content/tour/**/*.article", "_content/tour/**/*.go"),
        ("LICENSE",),
    ),
    Source("go-by-example", "go", "mmcgrana/gobyexample", ("CC-BY-3.0",), "Mark McGranaghan", ("examples",), ("examples/**/*.go",)),
    Source("google-go-style", "go", "google/styleguide", ("CC-BY-3.0", "Apache-2.0"), "Google", ("go",), ("go/*.md",), ("LICENSE",)),
    Source(
        "typescript-handbook", "typescript", "microsoft/TypeScript-Website", ("CC-BY-4.0", "MIT"), "Microsoft",
        ("packages/documentation/copy/en",), ("packages/documentation/copy/en/**/*.md",), ("LICENSE", "LICENSE-CODE"), "v2",
    ),
    Source("google-typescript-style", "typescript", "google/styleguide", ("CC-BY-3.0", "Apache-2.0"), "Google", (), ("tsguide.md",), ("LICENSE",)),
    # coding fundamentals: algorithms and data structures
    Source("opendsa", GENERAL, "OpenDSA/OpenDSA", ("MIT",), "Ville Karavirta, Cliff Shaffer and OpenDSA contributors", ("RST/en",), ("RST/en/**/*.rst",), ("MIT-license.txt",)),
    Source("open-data-structures", GENERAL, "patmorin/ods", ("CC-BY-2.5-CA",), "Pat Morin, Open Data Structures (opendatastructures.org)", ("latex",), ("latex/*.tex",), ("COPYING",)),
    Source("algorithms-python", "python", "TheAlgorithms/Python", ("MIT",), "TheAlgorithms and contributors", (), ("**/*.py",), ("LICENSE.md",), sparse=False),
    Source("algorithms-rust", "rust", "TheAlgorithms/Rust", ("MIT",), "The Algorithms", (), ("src/**/*.rs",), ("LICENSE",), sparse=False),
    Source("algorithms-go", "go", "TheAlgorithms/Go", ("MIT",), "The Algorithms and contributors", (), ("**/*.go",), ("LICENSE",), sparse=False),
    Source("algorithms-typescript", "typescript", "TheAlgorithms/TypeScript", ("MIT",), "The Algorithms", (), ("**/*.ts",), ("LICENSE",), sparse=False),
    # coding fundamentals: design, architecture and engineering practice
    Source(
        "aosa-books", GENERAL, "aosabook/aosabook", ("CC-BY-3.0",), "chapter authors, The Architecture of Open Source Applications (aosabook.org)",
        ("src/v1/tex/en", "src/v2/tex/en", "src/posa/mobi"), ("src/v1/tex/en/*.tex", "src/v2/tex/en/*.tex", "src/posa/mobi/*.markdown"), ("LICENSE.md",),
    ),
    Source("aosa-500lines", GENERAL, "aosabook/500lines", ("CC-BY-3.0", "MIT"), "chapter authors, 500 Lines or Less (aosabook.org)", (), ("*/*.markdown",), ("LICENSE.md",), sparse=False),
    Source("google-eng-practices", GENERAL, "google/eng-practices", ("CC-BY-3.0",), "Google", ("review",), ("review/**/*.md",), ("LICENSE",)),
    Source("microsoft-engineering-playbook", GENERAL, "microsoft/code-with-engineering-playbook", ("CC-BY-4.0", "MIT"), "Microsoft", ("docs",), ("docs/**/*.md",), ("LICENSE", "LICENSE-CODE")),
    Source("system-design-primer", GENERAL, "donnemartin/system-design-primer", ("CC-BY-4.0",), "Donne Martin", ("solutions",), ("README.md", "solutions/**/README.md", "solutions/**/*.py"), ("LICENSE.txt",)),
    Source("twelve-factor", GENERAL, "heroku/12factor", ("MIT",), "Adam Wiggins", ("content/en",), ("content/en/*.md",), ("LICENSE",)),
    Source("google-aip", GENERAL, "aip-dev/google.aip.dev", ("CC-BY-4.0", "Apache-2.0"), "Google and AIP authors", ("aip",), ("aip/**/*.md",), ("LICENSE.md",)),
    Source("microsoft-api-guidelines", GENERAL, "microsoft/api-guidelines", ("CC-BY-4.0",), "Microsoft", ("azure", "graph"), ("azure/**/*.md", "graph/**/*.md"), ("license.txt",)),
    # coding fundamentals in one language: testing, concurrency, idioms
    Source("learn-go-with-tests", "go", "quii/learn-go-with-tests", ("MIT",), "Christopher James", (), ("*.md", "*/**/*.go"), ("LICENSE.md",), sparse=False),
    Source("go-patterns", "go", "tmrts/go-patterns", ("Apache-2.0",), "Tamer Tas and contributors", (), ("**/*.md",), ("LICENSE",), sparse=False),
    Source("comprehensive-rust", "rust", "google/comprehensive-rust", ("CC-BY-4.0", "Apache-2.0"), "Google", ("src",), ("src/**/*.md",), ("LICENSE", "LICENSE-CC-BY")),
    Source("rust-async-book", "rust", "rust-lang/async-book", ("MIT",), "Aaron Turon and async-book contributors", ("src", "examples"), ("src/**/*.md",), ("LICENSE",)),
    Source("typescript-deep-dive", "typescript", "basarat/typescript-book", ("CC-BY-4.0",), "Basarat Ali Syed", ("docs",), ("docs/**/*.md",), ("LICENSE.md",)),
    Source("clean-code-typescript", "typescript", "labs42io/clean-code-typescript", ("MIT",), "Labs42 and contributors", (), ("README.md",), ("LICENSE",)),
    Source("clean-code-python", "python", "zedr/clean-code-python", ("MIT",), "Ryan McDermott, adapted by Rigel Di Scala (zedr)", (), ("README.md",), ("LICENSE",)),
    # frameworks and runtimes
    Source("react-docs", "typescript", "reactjs/react.dev", ("CC-BY-4.0",), "Meta and React documentation contributors", ("src/content",), ("src/content/learn/**/*.md", "src/content/reference/**/*.md"), ("LICENSE-DOCS.md",), specialistOnly=True),
    Source("vue-docs", "typescript", "vuejs/docs", ("CC-BY-4.0",), "Yuxi (Evan) You and Vue documentation contributors", ("src",), tuple(f"src/{folder}/**/*.md" for folder in ("guide", "api", "tutorial", "style-guide")), ("LICENSE",), specialistOnly=True),
    Source("node-docs", "typescript", "nodejs/node", ("MIT",), "Node.js contributors", ("doc/api",), ("doc/api/*.md",), ("LICENSE",), specialistOnly=True),
    Source("deno-docs", "typescript", "denoland/docs", ("MIT",), "the Deno authors", ("runtime", "examples"), tuple(f"{folder}/**/*.{suffix}" for folder in ("runtime", "examples") for suffix in ("md", "mdx")), ("LICENSE",), specialistOnly=True),
    Source("django-docs", "python", "django/django", ("BSD-3-Clause",), "Django Software Foundation and contributors", ("docs",), tuple(f"docs/{folder}/**/*.txt" for folder in ("intro", "topics", "howto", "ref", "faq")), ("LICENSE",), specialistOnly=True),
    # operations, command line and databases
    Source(
        "kubernetes-docs", GENERAL, "kubernetes/website", ("CC-BY-4.0",), "The Kubernetes Authors",
        tuple(f"content/en/docs/{folder}" for folder in ("concepts", "tasks", "tutorials", "setup")),  # not reference/: generated, license unchecked
        tuple(f"content/en/docs/{folder}/**/*.md" for folder in ("concepts", "tasks", "tutorials", "setup")), ("LICENSE",),
    ),
    Source("docker-docs", GENERAL, "docker/docs", ("Apache-2.0",), "Docker, Inc. and contributors", ("content/manuals", "content/reference"), ("content/manuals/**/*.md", "content/reference/**/*.md"), ("LICENSE",)),
    Source("tldr-pages", GENERAL, "tldr-pages/tldr", ("CC-BY-4.0",), "the tldr-pages team and contributors", ("pages",), ("pages/**/*.md",), ("LICENSE.md",)),
    Source("postgresql-docs", GENERAL, "postgres/postgres", ("PostgreSQL",), "PostgreSQL Global Development Group and the Regents of the University of California", ("doc/src/sgml",), ("doc/src/sgml/**/*.sgml",), ("COPYRIGHT",)),
    Source(
        "github-docs", GENERAL, "github/docs", ("CC-BY-4.0", "MIT"), "GitHub, Inc. and contributors",
        (*(f"content/{folder}" for folder in ("actions", "get-started")), "data/reusables", "data/variables"),
        tuple(f"content/{folder}/**/*.md" for folder in ("actions", "get-started")), ("LICENSE", "LICENSE-CODE"), includes="liquid",
    ),
    # security; both keep images under other licenses, which the patterns never take
    Source(
        "openssf-python-secure-coding", "python", "ossf/python-secure-coding-guide", ("CC-BY-4.0", "MIT"), "OpenSSF and contributors",
        (), ("0*/**/*.md", "0*/**/*.py"), ("readme.md",), sparse=False,  # the license is stated in the readme; there is no license file
    ),
    Source("openssf-secure-development", GENERAL, "ossf/secure-sw-dev-fundamentals", ("CC-BY-4.0",), "David A. Wheeler and the Open Source Security Foundation (OpenSSF)", ("docs",), ("docs/lfd121.md",), ("LICENSE.txt",)),
]
LANGUAGES = sorted({source.language for source in SOURCES} - {GENERAL})


def git(*arguments: str) -> str:
    safe = ["git", "-c", "core.symlinks=false", "-c", "core.hooksPath=/dev/null"]
    return subprocess.run([*safe, *arguments], check=True, capture_output=True, text=True).stdout.strip()


def cloneOf(source: Source) -> Path:
    return RAW / source.name


def fetchSource(source: Source) -> None:
    target = cloneOf(source)
    if target.exists():
        print(f"{source.name}: already fetched (delete {target} to update)", flush=True)
        return
    partial = target.with_name(target.name + ".tmp")
    shutil.rmtree(partial, ignore_errors=True)
    branch = ["--branch", source.branch] if source.branch else []
    sparse = ["--sparse"] if source.sparse else []
    git("clone", "--depth", "1", "--filter=blob:none", *sparse, *branch, f"https://github.com/{source.repo}.git", str(partial))
    if source.folders:
        git("-C", str(partial), "sparse-checkout", "set", *source.folders)
    partial.rename(target)
    print(f"{source.name}: {commitOf(source)}", flush=True)


def commitOf(source: Source) -> str:
    return git("-C", str(cloneOf(source)), "rev-parse", "HEAD")


def isInside(path: Path, root: Path) -> bool:
    return path.is_file() and path.resolve().is_relative_to(root.resolve())


def sourceFiles(source: Source) -> list[Path]:
    root = cloneOf(source)
    return sorted({path for pattern in source.patterns for path in root.glob(pattern) if isInside(path, root)})


def selectLines(text: str, selector: str) -> str:
    """The part of an included file named by an mdBook selector: a line, a line range or an anchor."""
    lines = text.splitlines()
    first, _, last = selector.partition(":")
    if first.isdigit() or last.isdigit():
        start = int(first or 1) - 1
        end = int(last) if last.isdigit() else (len(lines) if ":" in selector else start + 1)
        return "\n".join(lines[start:end])
    start = next((number + 1 for number, line in enumerate(lines) if re.search(rf"ANCHOR:\s*{re.escape(first)}\b", line)), 0) if first else 0
    end = next((number for number, line in enumerate(lines) if first and re.search(rf"ANCHOR_END:\s*{re.escape(first)}\b", line)), len(lines))
    return "\n".join(line for line in lines[start:end] if not ANCHOR_LINE.search(line))


def resolveIncludes(content: str, page: Path, root: Path, stats: Counter) -> str:
    def included(match: re.Match) -> str:
        name, _, selector = match.group(1).partition(":")
        target = page.parent / name
        if not isInside(target, root):
            stats["unresolvedIncludes"] += 1
            return match.group(0)
        stats["includes"] += 1
        return selectLines(target.read_text(errors="replace"), selector)

    return INCLUDE.sub(included, content)


def variableValue(file: Path, key: str) -> str | None:
    """A one-line `key: value` entry of a variables file (no YAML library: `check` needs the standard library only)."""
    found = re.search(rf"^{re.escape(key)}:[ \t]+(.+?)[ \t]*$", file.read_text(errors="replace"), re.MULTILINE)
    if not found or found.group(1)[0] in "|>":
        return None
    value = found.group(1)
    return value[1:-1] if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"" else value


def liquidText(kind: str, name: str, root: Path) -> str | None:
    parts = name.split(".")
    if kind == "reusables":
        target = root.joinpath("data", kind, *parts).with_suffix(".md")
        return target.read_text(errors="replace").strip() if isInside(target, root) else None
    target = root.joinpath("data", kind, *parts[:-1]).with_suffix(".yml")
    return variableValue(target, parts[-1]) if len(parts) > 1 and isInside(target, root) else None


def resolveLiquid(content: str, page: Path, root: Path, stats: Counter, depth: int = LIQUID_DEPTH) -> str:
    """Inline GitHub docs' `{% data reusables.* %}` and `{% data variables.* %}` tags; other Liquid tags stay."""
    def included(match: re.Match) -> str:
        text = liquidText(match.group(1), match.group(2), root) if depth else None
        if text is None:
            stats["unresolvedIncludes"] += 1
            return match.group(0)
        stats["includes"] += 1
        return resolveLiquid(text, page, root, stats, depth - 1)

    return LIQUID_DATA.sub(included, content)


RESOLVERS = {"mdbook": resolveIncludes, "liquid": resolveLiquid}


def judge(content: str, path: str, source: Source, index: BenchmarkIndex) -> str | None:
    if not source.accepts(content):
        return "license-wording"
    reason = contentDropReason(content, len(content.encode()), path)
    return reason or ("benchmark" if index.matches(content) else None)


def languageOf(source: Source, path: str) -> str:
    if source.language != GENERAL:
        return source.language
    return LANGUAGES[int.from_bytes(hashlib.sha1(f"{source.repo}/{path}".encode()).digest()[:4]) % len(LANGUAGES)]


def docRow(source: Source, path: str, content: str, part: int) -> dict:
    return {
        "hexsha": hashlib.sha1(content.encode()).hexdigest(), "language": languageOf(source, path), "repo": f"docs:{source.repo}#{part}",
        "path": path, "licenses": list(source.licenses), "stars": 0, "size": len(content.encode()), "split": "train",
        "contentHash": contentHash(content), "content": content,
    }


def readPages(source: Source, stats: Counter) -> Iterator[tuple[str, str]]:
    root = cloneOf(source)
    for page in sourceFiles(source):
        stats["filesIn"] += 1
        yield page.relative_to(root).as_posix(), RESOLVERS[source.includes](page.read_text(errors="replace"), page, root, stats)


def sourceRows(source: Source, index: BenchmarkIndex, stats: Counter) -> list[dict]:
    if not set(source.licenses) <= DOC_LICENSES:
        sys.exit(f"{source.name}: license not allowed: {source.licenses}")
    missing = [name for name in source.licenseFiles if not (cloneOf(source) / name).is_file()]
    if missing:
        sys.exit(f"{source.name}: license file(s) missing, check the repository's terms again: {', '.join(missing)}")
    rows: list[dict] = []
    part, size = 0, 0
    for path, content in readPages(source, stats):
        reason = judge(content, path, source, index)
        if reason:
            stats[f"dropped:{reason}"] += 1
            continue
        cleaned, redacted = redact(content)
        stats.update({f"redacted:{kind}": count for kind, count in redacted.items()})
        part, size = (part + 1, 0) if size and size + len(cleaned) > PART_CHARS else (part, size)
        size += len(cleaned)
        stats["kept"] += 1
        stats["chars"] += len(cleaned)
        rows.append(docRow(source, path, cleaned, part))
    return rows


def buildRows() -> tuple[list[dict], dict[str, dict]]:
    unfetched = [source.name for source in SOURCES if not cloneOf(source).exists()]
    if unfetched:
        sys.exit(f"not fetched: {', '.join(unfetched)} (run fetch first)")
    if not BENCHMARKS.exists():
        sys.exit("no benchmark index: run `data-filter.py benchmarks` first")
    index = BenchmarkIndex.load(BENCHMARKS)
    rows: list[dict] = []
    manifest: dict[str, dict] = {}
    for source in SOURCES:
        stats: Counter = Counter()
        rows += sourceRows(source, index, stats)
        manifest[source.name] = {"language": source.language, "repo": source.repo, "commit": commitOf(source), "licenses": source.licenses, **stats}
    return rows, manifest


def printManifest(manifest: dict[str, dict]) -> None:
    print(f"{'source':<26}{'files':>7}{'kept':>7}{'chars':>13}  dropped / notes")
    for name, entry in manifest.items():
        notes = {key: value for key, value in entry.items() if key.startswith("dropped:") or key == "unresolvedIncludes"}
        print(f"{name:<26}{entry.get('filesIn', 0):>7}{entry.get('kept', 0):>7}{entry.get('chars', 0):>13,}  {notes or ''}")


def fetch(args: argparse.Namespace) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        fetchSource(source)


def check(args: argparse.Namespace) -> None:
    printManifest(buildRows()[1])


def repoOf(row: dict) -> str:
    return row["repo"].removeprefix("docs:").split("#")[0]


def writeLanguages(folder: Path, rows: list[dict]) -> None:
    """<folder>/<language>/docs.parquet for every language that has rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    for language in sorted({row["language"] for row in rows}):
        target = folder / language / "docs.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        pq.write_table(pa.Table.from_pylist([row for row in rows if row["language"] == language]), temporary, compression="zstd")
        temporary.rename(target)


def importRows(args: argparse.Namespace) -> None:
    rows, manifest = buildRows()
    specialist = {source.repo for source in SOURCES if source.specialistOnly}
    outputs = {
        OUT: [row for row in rows if repoOf(row) not in specialist],
        FRAMEWORKS_OUT: [row for row in rows if repoOf(row) in specialist],
    }
    for folder, selected in outputs.items():
        writeLanguages(folder, selected)
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=1))
    printManifest(manifest)


def attributionLine(source: Source) -> str:
    return f"| {source.name} | {source.language} | https://github.com/{source.repo} | `{commitOf(source)[:12]}` | {', '.join(source.licenses)} | {source.holder} |"


def attribution(args: argparse.Namespace) -> None:
    header = [
        "# Documentation and fundamentals sources and attribution",
        "",
        "Written by `scripts/data-docs.py attribution`; do not edit by hand. Ship this list with any published weights.",
        "Changes made to the texts: mdBook includes and GitHub docs data tags inlined, secrets and e-mail addresses replaced, files joined and tokenized.",
        "",
        "| source | language | repository | commit | licenses | copyright holder |",
        "|---|---|---|---|---|---|",
    ]
    ATTRIBUTION.write_text("\n".join([*header, *map(attributionLine, SOURCES)]) + "\n")
    print(f"wrote {ATTRIBUTION.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for name, handler in {"fetch": fetch, "check": check, "import": importRows, "attribution": attribution}.items():
        commands.add_parser(name).set_defaults(handler=handler)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
