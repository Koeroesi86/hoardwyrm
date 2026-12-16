#!/usr/bin/env python3
"""CPU tests and repository checks with one line of output each: scripts/check.sh

Logs go to results/checks/. GPU checks are named, not run. A passing run is remembered, so the Stop hook skips it.
"""

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "results" / "checks"
STAMP = LOGS / "passed"
TAIL_LINES = 15
CLAUDE_MD_MAX = 6000
INDEXES = ("CLAUDE.md", "README.md", "docs/tooling.md")
GPU_CHECKS = {
    "tests/resume-check.py": r"scripts/(train\.py|hoardwyrm/(model|loader|experts|parallel|shard)\.py)",
    "tests/distributed-check.py": r"scripts/(train\.py|hoardwyrm/(parallel|shard)\.py)",
}


def git(*args: str) -> list[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()


def changedFiles() -> list[str]:
    return git("diff", "--name-only", "HEAD") + git("ls-files", "--others", "--exclude-standard")


def fingerprint() -> str:
    paths = sorted(git("ls-files", "--cached", "--others", "--exclude-standard", "scripts", "tests", "docs", *INDEXES[:2]))
    contents = (path.encode() + (ROOT / path).read_bytes() for path in paths if (ROOT / path).is_file())
    return hashlib.sha256(b"\0".join(contents)).hexdigest()


def runSuite(path: Path) -> bool:
    log = LOGS / f"{path.stem}.log"
    with log.open("w") as out:
        code = subprocess.run([ROOT / "scripts" / "py.sh", path], stdout=out, stderr=subprocess.STDOUT,
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=600).returncode
    print(f"{'ok  ' if code == 0 else 'FAIL'} {path.name}")
    if code != 0:
        print("\n".join(log.read_text(errors="replace").splitlines()[-TAIL_LINES:]), f"\n(full log: {log.relative_to(ROOT)})")
    return code == 0


def repoProblems() -> list[str]:
    size = len((ROOT / "CLAUDE.md").read_text())
    missing = [f"{index} refers to missing {ref}" for index in INDEXES
               for ref in re.findall(r"(?<![\w/-])((?:docs|scripts|tests)/[\w./-]+\.(?:md|py|sh))", (ROOT / index).read_text())
               if not (ROOT / ref).exists()]
    weights = [f"weights or data tracked: {path}" for path in git("ls-files", "--cached", "--others", "--exclude-standard")
               if path.endswith((".pt", ".safetensors", ".parquet"))]
    tooLong = [f"CLAUDE.md is {size} characters (limit {CLAUDE_MD_MAX}): move detail to docs/"] if size > CLAUDE_MD_MAX else []
    return tooLong + missing + weights


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    passed = [runSuite(path) for path in sorted((ROOT / "tests").glob("*-test.py"))]
    problems = repoProblems()
    print("\n".join(f"FAIL {problem}" for problem in problems) or "ok   repository checks")
    changed = changedFiles()
    needed = [check for check, pattern in GPU_CHECKS.items() if any(re.fullmatch(pattern, path) for path in changed)]
    print("".join(f"GPU check needed, not run: scripts/py.sh {check}\n" for check in needed), end="")
    if problems or not all(passed):
        return 1
    STAMP.write_text(fingerprint())
    return 0


if __name__ == "__main__":
    sys.exit(main())
