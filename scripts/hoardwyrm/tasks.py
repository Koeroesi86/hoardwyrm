"""Programming tasks for pass@1 and self-training: {"id", "prompt", "tests", "stop"} per JSON line.

A task's program is prompt + completion + tests; it solves the task when that program exits 0 (hoardwyrm/sandbox.py).
"""

import json
from pathlib import Path

PYTHON_STOPS = ["\nclass ", "\ndef ", "\n#", "\nif ", "\nprint", "\nassert "]
EXTENSIONS = {"python": "py", "typescript": "ts", "go": "go", "rust": "rs"}


def readTasks(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def promptText(language: str, task: dict) -> str:
    """The prompt as a file of a training document (the language tag is added as a token id)."""
    return f"\n### file: main.{EXTENSIONS[language]}\n{task['prompt']}"


def cutAtStop(text: str, stops: list[str]) -> str:
    found = [position for position in (text.find(stop) for stop in stops) if position >= 0]
    return text[: min(found)] if found else text


def program(task: dict, completion: str) -> str:
    return f"{task['prompt']}{cutAtStop(completion, task['stop'])}\n{task['tests']}"
