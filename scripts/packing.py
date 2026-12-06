"""Per-language rules for repository packing: test detection, dependency extraction, file ordering.

Used by scripts/data-pack.py. Adding a language means adding one entry to LANGUAGE_RULES (a classifier and a dependency resolver); a
language without an entry keeps its files in path order with no dependency edges.

Ordering of one repository: sources are placed so that a file comes after the files it imports (depth-first, entry points by shallow path
first, cycles broken by path order); each test file follows the source it tests; unpaired tests go last. Resolution is by regular
expressions and path matching inside the repository, not a real parser, so it is a best effort: an import that cannot be resolved just
adds no edge.
"""

import posixpath
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from typing import Callable

SOURCE = "source"
TEST = "test"
AMBIGUOUS_STEMS = frozenset(["index", "main", "mod", "lib", "__init__", "__main__", "utils", "types"])
JS_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
MAX_GO_PACKAGE_FILES = 50  # edges from one import to a huge package are not useful


@dataclass(frozen=True)
class Classification:
    kind: str
    stem: str  # for tests: the name of the source they exercise; for sources: their own name


class RepoIndex:
    """Lookup tables over the file paths of one repository."""

    def __init__(self, paths: list[str]) -> None:
        self.paths = set(paths)

    @cached_property
    def byDir(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for path in sorted(self.paths):
            groups[posixpath.dirname(path)].append(path)
        return groups

    @cached_property
    def pythonModules(self) -> dict[tuple[str, ...], list[str]]:
        """Every trailing run of a module's path components maps to the files that could be it."""
        modules: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for path in sorted(self.paths):
            parts = pythonModuleParts(path)
            for start in range(len(parts)):
                modules[parts[start:]].append(path)
        return modules

    @cached_property
    def rustCrateRoots(self) -> set[str]:
        return {posixpath.dirname(path) for path in self.paths if posixpath.basename(path) in ("lib.rs", "main.rs")}

    @cached_property
    def goDirs(self) -> dict[str, list[str]]:
        return {directory: [p for p in files if p.endswith(".go") and not p.endswith("_test.go")] for directory, files in self.byDir.items() if directory}


def commonPrefixLength(left: str, right: str) -> int:
    return len(_leadingEqual(left.split("/"), right.split("/")))


def _leadingEqual(left: list[str], right: list[str]) -> list[str]:
    shared = []
    for a, b in zip(left, right):
        if a != b:
            break
        shared.append(a)
    return shared


def closest(candidates: list[str], origin: str) -> str:
    """The candidate sharing the longest directory prefix with origin; ties go to the shortest, then alphabetical, path."""
    return min(candidates, key=lambda path: (-commonPrefixLength(path, origin), len(path), path))


# ---------------------------------------------------------------- python

PY_FROM = re.compile(r"^[ \t]*from[ \t]+(\.*)([\w.]*)[ \t]+import[ \t]+(.+)$", re.M)
PY_IMPORT = re.compile(r"^[ \t]*import[ \t]+([\w., \t]+)", re.M)


def pythonModuleParts(path: str) -> tuple[str, ...]:
    stem = path[:-3] if path.endswith(".py") else path
    stem = stem[: -len("/__init__")] if stem.endswith("/__init__") else stem
    return tuple(part for part in stem.split("/") if part)


def pythonCandidates(path: str, index: RepoIndex, parts: tuple[str, ...]) -> list[str]:
    return [found for found in index.pythonModules.get(parts, []) if found != path]


def pythonRelative(path: str, index: RepoIndex, dots: int, module: str, names: list[str]) -> set[str]:
    base = posixpath.dirname(path)
    base = posixpath.normpath(posixpath.join(base, *([".."] * (dots - 1)))) if dots > 1 else base
    targets = [module.replace(".", "/")] if module else []
    targets += [posixpath.join(module.replace(".", "/"), name) if module else name for name in names]
    files = [posixpath.normpath(posixpath.join(base, target)) for target in targets]
    options = [candidate for file in files for candidate in (f"{file}.py", f"{file}/__init__.py")]
    return {option for option in options if option in index.paths and option != path}


def pythonDeps(path: str, content: str, index: RepoIndex) -> set[str]:
    found: set[str] = set()
    for dots, module, rest in PY_FROM.findall(content):
        names = [name for name in re.findall(r"\w+", rest.split("#")[0]) if name != "as"]
        if dots:
            found |= pythonRelative(path, index, len(dots), module, names)
            continue
        parts = [tuple(module.split("."))] + [tuple(module.split(".")) + (name,) for name in names]
        found |= {closest(options, path) for options in (pythonCandidates(path, index, p) for p in parts if p != ("",)) if options}
    for group in PY_IMPORT.findall(content):
        modules = [item.split(" as ")[0].strip() for item in group.split(",")]
        parts = [tuple(module.split(".")) for module in modules if module]
        found |= {closest(options, path) for options in (pythonCandidates(path, index, p) for p in parts) if options}
    return found


def pythonClassify(path: str) -> Classification:
    name = posixpath.basename(path)
    stem = name[:-3] if name.endswith(".py") else name
    directories = path.split("/")[:-1]
    isTest = name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py" or "tests" in directories or "test" in directories
    base = stem.removeprefix("test_").removesuffix("_test")
    return Classification(TEST if isTest else SOURCE, base)


# ---------------------------------------------------------------- typescript / javascript

JS_REF = re.compile(r"""(?:\bfrom\s+|\bimport\s+|\bimport\s*\(\s*|\brequire\s*\(\s*)['"](\.{1,2}(?:/[^'"\n]*)?)['"]""")


def jsTargets(target: str) -> list[str]:
    swapped = {".js": ".ts", ".jsx": ".tsx", ".mjs": ".mts", ".cjs": ".cts"}
    root, extension = posixpath.splitext(target)
    return [
        target,
        *(root + swapped[extension] for _ in [0] if extension in swapped),
        *(target + ext for ext in JS_EXTENSIONS),
        *(posixpath.join(target, "index" + ext) for ext in JS_EXTENSIONS),
    ]


def jsDeps(path: str, content: str, index: RepoIndex) -> set[str]:
    base = posixpath.dirname(path)
    targets = (posixpath.normpath(posixpath.join(base, ref)) for ref in JS_REF.findall(content))
    resolved = (next((option for option in jsTargets(target) if option in index.paths), None) for target in targets)
    return {found for found in resolved if found and found != path}


def jsClassify(path: str) -> Classification:
    name = posixpath.basename(path)
    marked = re.match(r"(.+?)\.(?:test|spec)\.\w+$", name)
    inTestDir = "__tests__" in path.split("/")[:-1]
    stem = marked.group(1) if marked else name.split(".")[0]
    return Classification(TEST if marked or inTestDir else SOURCE, stem)


# ---------------------------------------------------------------- rust

RUST_MOD = re.compile(r"^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?mod[ \t]+(\w+)[ \t]*;", re.M)
RUST_USE_CRATE = re.compile(r"\buse[ \t]+crate::([\w:]+)")


def rustModuleDir(path: str) -> str:
    """Directory where this file's `mod x;` children live."""
    name = posixpath.basename(path)
    directory = posixpath.dirname(path)
    return directory if name in ("lib.rs", "main.rs", "mod.rs") else posixpath.join(directory, name[:-3])


def rustCrateRoot(path: str, index: RepoIndex) -> str | None:
    directory = posixpath.dirname(path)
    chain = [directory]
    while directory:
        directory = posixpath.dirname(directory)
        chain.append(directory)
    return next((candidate for candidate in chain if candidate in index.rustCrateRoots), None)


def rustModuleFiles(directory: str, index: RepoIndex, parts: list[str]) -> list[str]:
    """Longest prefix of a module path that is a file: a/b/c.rs, a/b/c/mod.rs."""
    prefixes = [parts[:count] for count in range(len(parts), 0, -1)]
    options = [option for prefix in prefixes for option in (posixpath.join(directory, *prefix) + ".rs", posixpath.join(directory, *prefix, "mod.rs"))]
    return [next((option for option in options if option in index.paths), "")]


def rustDeps(path: str, content: str, index: RepoIndex) -> set[str]:
    children = rustModuleDir(path)
    mods = {option for name in RUST_MOD.findall(content) for option in (posixpath.join(children, name + ".rs"), posixpath.join(children, name, "mod.rs"))}
    root = rustCrateRoot(path, index)
    uses = [rustModuleFiles(root, index, ref.split("::")) for ref in RUST_USE_CRATE.findall(content)] if root is not None else []
    found = mods | {file for group in uses for file in group}
    return {file for file in found if file in index.paths and file != path}


def rustClassify(path: str) -> Classification:
    name = posixpath.basename(path)
    directories = path.split("/")[:-1]
    isTest = "tests" in directories or name in ("tests.rs", "test.rs") or name.endswith("_test.rs")
    return Classification(TEST if isTest else SOURCE, name[:-3] if name.endswith(".rs") else name)


# ---------------------------------------------------------------- go

GO_BLOCK = re.compile(r"^[ \t]*import[ \t]*\((.*?)\)", re.M | re.S)
GO_SINGLE = re.compile(r'^[ \t]*import[ \t]+(?:[\w.]+[ \t]+)?"([^"]+)"', re.M)
GO_STRING = re.compile(r'"([^"]+)"')


def goPackageFor(imported: str, index: RepoIndex) -> list[str]:
    parts = imported.split("/")
    names = ("/".join(parts[start:]) for start in range(len(parts)))
    return next((index.goDirs[name] for name in names if name in index.goDirs), [])


def goDeps(path: str, content: str, index: RepoIndex) -> set[str]:
    imports = [text for block in GO_BLOCK.findall(content) for text in GO_STRING.findall(block)] + GO_SINGLE.findall(content)
    own = posixpath.dirname(path)
    files = [file for imported in imports for file in goPackageFor(imported, index)[:MAX_GO_PACKAGE_FILES] if posixpath.dirname(file) != own]
    return set(files)


def goClassify(path: str) -> Classification:
    name = posixpath.basename(path)
    isTest = name.endswith("_test.go")
    return Classification(TEST if isTest else SOURCE, name[: -len("_test.go")] if isTest else name.removesuffix(".go"))


@dataclass(frozen=True)
class LanguageRules:
    classify: Callable[[str], Classification]
    dependencies: Callable[[str, str, RepoIndex], set[str]]


LANGUAGE_RULES: dict[str, LanguageRules] = {
    "python": LanguageRules(pythonClassify, pythonDeps),
    "typescript": LanguageRules(jsClassify, jsDeps),
    "rust": LanguageRules(rustClassify, rustDeps),
    "go": LanguageRules(goClassify, goDeps),
}
DEFAULT_RULES = LanguageRules(lambda path: Classification(SOURCE, posixpath.basename(path)), lambda path, content, index: set())


# ---------------------------------------------------------------- ordering


def pathKey(path: str) -> tuple[int, str]:
    return (path.count("/"), path)


def dependencyOrder(sources: list[str], edges: dict[str, set[str]]) -> list[str]:
    """Depth-first post-order: each file after its dependencies; roots by shallow path first; cycles cut where first revisited."""
    done: set[str] = set()
    order: list[str] = []
    for root in sorted(sources, key=pathKey):
        if root in done:
            continue
        done.add(root)
        stack = [(root, iter(sorted(edges.get(root, ()), key=pathKey)))]
        while stack:
            node, pending = stack[-1]
            nextDep = next((dep for dep in pending if dep not in done), None)
            if nextDep is None:
                order.append(node)
                stack.pop()
                continue
            done.add(nextDep)
            stack.append((nextDep, iter(sorted(edges.get(nextDep, ()), key=pathKey))))
    return order


def pairTests(sources: list[str], tests: list[tuple[str, Classification]], rules: LanguageRules) -> dict[str, str | None]:
    """Source path each test is paired with (same stem, preferring the same or the closest directory), or None."""
    bySource: dict[str, list[str]] = defaultdict(list)
    for path in sources:
        bySource[rules.classify(path).stem].append(path)
    pairs: dict[str, str | None] = {}
    for path, info in tests:
        options = bySource.get(info.stem, [])
        sameDir = [option for option in options if posixpath.dirname(option) == posixpath.dirname(path)]
        pool = sameDir or ([] if info.stem in AMBIGUOUS_STEMS else options)
        pairs[path] = closest(pool, path) if pool else None
    return pairs


def orderRepo(language: str, files: list[tuple[str, str]]) -> list[tuple[int, str, bool]]:
    """Order one repository's (path, content) files. Returns (index into files, kind, has resolved link) in output order."""
    rules = LANGUAGE_RULES.get(language, DEFAULT_RULES)
    position = {path: number for number, (path, _) in enumerate(files)}
    index = RepoIndex(list(position))
    infos = {path: rules.classify(path) for path in position}
    sources = [path for path in position if infos[path].kind == SOURCE]
    tests = [(path, infos[path]) for path in sorted(position, key=pathKey) if infos[path].kind == TEST]
    edges = {path: rules.dependencies(path, files[position[path]][1], index) & set(sources) for path in sources}
    paired = pairTests(sources, tests, rules)
    attached: dict[str, list[str]] = defaultdict(list)
    for testPath, sourcePath in paired.items():
        if sourcePath:
            attached[sourcePath].append(testPath)
    ordered = [
        (found, infos[found].kind) for path in dependencyOrder(sources, edges) for found in [path, *sorted(attached[path], key=pathKey)]
    ]
    unpaired = [path for path, _ in tests if not paired[path]]
    linked = {path for path, deps in edges.items() if deps} | {dep for deps in edges.values() for dep in deps} | {t for t, s in paired.items() if s}
    return [(position[path], kind, path in linked) for path, kind in [*ordered, *((path, TEST) for path in unpaired)]]
