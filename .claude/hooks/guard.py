"""PreToolUse: stop two known token wasters before they run."""

import json
import re
import sys
from pathlib import Path

READ_MAX_BYTES = 40_000
NOT_TEXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".ipynb"}
BARE_PYTHON = re.compile(r"(^|[;&|\n]\s*)(\.venv/bin/python|python3?( +-I)? +tests/)")


def bashProblem(call: dict) -> str | None:
    command = call.get("command", "")
    if not Path("/.flatpak-info").exists() or "flatpak-spawn" in command or not BARE_PYTHON.search(command):
        return None
    return "This shell is a Flatpak without torch/numpy. Use `scripts/py.sh <args>` (or `scripts/check.sh` for all CPU tests)."


def readProblem(call: dict) -> str | None:
    path = Path(call.get("file_path", ""))
    if "limit" in call or "offset" in call or path.suffix.lower() in NOT_TEXT or not path.is_file():
        return None
    if path.stat().st_size <= READ_MAX_BYTES:
        return None
    return f"{path.name} is {path.stat().st_size} bytes. Find the lines with `grep -n`, then Read with offset and limit."


CHECKS = {"Bash": bashProblem, "Read": readProblem}


def main() -> None:
    event = json.load(sys.stdin)
    problem = CHECKS.get(event["tool_name"], lambda call: None)(event["tool_input"])
    if problem:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                                 "permissionDecisionReason": problem}}))


if __name__ == "__main__":
    main()
