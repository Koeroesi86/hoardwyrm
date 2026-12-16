"""Stop: run scripts/check.py without spending tokens, and speak up only when it fails."""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import check


def needed() -> bool:
    if not any(path.startswith(("scripts/", "tests/")) or path == "CLAUDE.md" for path in check.changedFiles()):
        return False
    return not check.STAMP.exists() or check.STAMP.read_text() != check.fingerprint()


def main() -> None:
    if json.load(sys.stdin).get("stop_hook_active") or not needed():
        return
    result = subprocess.run([sys.executable, check.__file__], capture_output=True, text=True)
    if result.returncode != 0:
        print(json.dumps({"decision": "block", "reason": f"scripts/check.sh fails:\n{result.stdout}{result.stderr}"[-4000:]}))


if __name__ == "__main__":
    main()
