"""Far-back retrieval: the wording of the eval's cases and of the training exercises, and planting exercises in a training window.

An exercise is two small files put between the files of a window: one defines a constant under a random name in the first half,
a later one uses it and states its value, so the value can only be predicted by looking back.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import takewhile

import numpy as np

from hoardwyrm.encoding import Encoder

PAIRS = 8  # exercises per planted window; a guess
VALUES = range(10_000, 100_000)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TRAINING_PREFIXES = ("MAX", "MIN", "DEFAULT", "TOTAL", "BASE", "PORT", "SIZE")  # none of the eval's, so no name is shared


@dataclass(frozen=True)
class Template:
    needlePath: str
    needle: str  # {name} {value}
    queryPath: str
    query: str  # {name}; ends where the value starts


# One entry per language: adding a language means adding its templates to both tables.
EVAL_TEMPLATES = {
    "python": Template(
        "constants.py", "{name} = {value}\n",
        "test_constants.py", "from constants import {name}\n\n\ndef test_value():\n    assert {name} ==",
    ),
    "typescript": Template(
        "constants.ts", "export const {name} = {value};\n",
        "constants.test.ts", 'import { {name} } from "./constants";\n\nconsole.assert({name} ===',
    ),
    "go": Template(
        "constants.go", "package main\n\nconst {name} = {value}\n",
        "constants_test.go", 'package main\n\nimport "testing"\n\nfunc TestValue(t *testing.T) {\n\tif {name} !=',
    ),
    "rust": Template(
        "constants.rs", "pub const {name}: u32 = {value};\n",
        "tests.rs", "use crate::constants::{name};\n\n#[test]\nfn value() {\n    assert_eq!({name},",
    ),
}
# The wording training uses; the eval's wording above is held out.
TRAINING_TEMPLATES = {
    "python": (
        Template("settings.py", "{name} = {value}\n", "app.py", "from settings import {name}\n\nif {name} !="),
        Template("config.py", "class Config:\n    {name} = {value}\n", "main.py", "from config import Config\n\n# Config.{name} is"),
        Template("limits.py", "{name}: int = {value}\n", "check.py", "from limits import {name}\n\nexpected ="),
    ),
    "typescript": (
        Template("settings.ts", "const {name} = {value};\nexport { {name} };\n", "app.ts", 'import { {name} } from "./settings";\n\nif ({name} !=='),
        Template("config.ts", "export const config = { {name}: {value} };\n", "main.ts", 'import { config } from "./config";\n\n// config.{name} is'),
        Template("limits.ts", "export let {name}: number = {value};\n", "check.ts", 'import { {name} } from "./limits";\n\nconst expected: number ='),
    ),
    "go": (
        Template("settings.go", "package main\n\nvar {name} = {value}\n", "app.go", "package main\n\nfunc check() bool {\n\treturn {name} =="),
        Template("config.go", "package main\n\nconst (\n\t{name} = {value}\n)\n", "main.go", "package main\n\n// {name} is"),
        Template("limits.go", "package main\n\nvar {name} int = {value}\n", "check.go", "package main\n\n// see {name}\nconst expected ="),
    ),
    "rust": (
        Template("settings.rs", "pub static {name}: u32 = {value};\n", "app.rs", "use crate::settings::{name};\n\nfn check() -> bool {\n    {name} =="),
        Template("config.rs", "pub const {name}: usize = {value};\n", "main.rs", "use crate::config::{name};\n\n// {name} is"),
        Template("limits.rs", "const {name}: i64 = {value};\n", "check.rs", "// see {name}\nconst EXPECTED: i64 ="),
    ),
}


def render(text: str, name: str, value: str = "") -> str:
    """Fill {name} and {value} without touching the other braces of code."""
    return text.replace("{name}", name).replace("{value}", value)


def randomName(rng: random.Random, prefixes: tuple[str, ...]) -> str:
    return f"{rng.choice(prefixes)}_{''.join(rng.choices(LETTERS, k=5))}"


def exercise(encoder: Encoder, template: Template, name: str, value: str) -> tuple[list[int], list[int]]:
    """The tokens of the defining file and of the file that uses it."""
    needle = [*encoder.header(template.needlePath), *encoder.encode(render(template.needle, name, value))]
    query = f"{render(template.query, name)} {value}\n"
    return needle, [*encoder.header(template.queryPath), *encoder.encode(query)]


def fileStarts(tokens: np.ndarray, marker: list[int]) -> np.ndarray:
    """The positions where `marker`, the start of every file header, begins."""
    views = np.lib.stride_tricks.sliding_window_view(tokens, len(marker))
    return np.flatnonzero((views == marker).all(axis=1))


def headerMarker(encoder: Encoder) -> list[int]:
    """The tokens every file header starts with."""
    return [first for first, second in takewhile(lambda pair: pair[0] == pair[1], zip(encoder.header("a"), encoder.header("b")))]


def nearest(boundaries: np.ndarray, position: int) -> int:
    return int(boundaries[np.abs(boundaries - position).argmin()])


def plant(tokens: np.ndarray, encoder: Encoder, templates: tuple[Template, ...], rng: np.random.Generator, pairs: int = PAIRS) -> np.ndarray:
    """A window of the same length with exercises between its files; the end of the original text makes room.
    A window too short to keep half of its own text is returned unchanged."""
    names = random.Random(int(rng.integers(2**63)))
    exercises = [exercise(encoder, names.choice(templates), randomName(names, TRAINING_PREFIXES), str(names.choice(VALUES))) for _ in range(pairs)]
    kept = tokens.size - sum(len(needle) + len(query) for needle, query in exercises)
    if kept < tokens.size // 2:
        return tokens
    body = tokens[:kept]
    # position 1 is right after the language tag; kept is the end of the text
    boundaries = np.unique(np.concatenate([[1, kept], fileStarts(body, headerMarker(encoder))]))
    boundaries = boundaries[boundaries > 0]
    half = kept // 2
    insertions = sorted(
        [(nearest(boundaries, int(rng.integers(1, half))), False, needle) for needle, _ in exercises]
        + [(nearest(boundaries, int(rng.integers(half, kept + 1))), True, query) for _, query in exercises],
        key=lambda insertion: insertion[:2],  # at one boundary every definition comes before every use
    )
    pieces = np.split(body, [position for position, _, _ in insertions])
    planted = [np.asarray(ids, dtype=tokens.dtype) for _, _, ids in insertions]
    return np.concatenate([pieces[0], *(part for pair in zip(planted, pieces[1:]) for part in pair)])


def windowPlanter(encoderFor: Callable[[str], Encoder] = Encoder) -> Callable[[np.ndarray, str, np.random.Generator], np.ndarray]:
    """What TrainSampler calls for a window that gets exercises; one encoder per language."""
    encoders = cache(encoderFor)
    return lambda tokens, language, rng: plant(tokens, encoders(language), TRAINING_TEMPLATES[language], rng)
