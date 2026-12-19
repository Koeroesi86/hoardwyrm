"""Does an interrupted and resumed run end up where an uninterrupted one does? Needs the GPU and data/shards.

    python tests/resume-check.py
    python tests/resume-check.py --extras     # also the optional features, and adding annealing to a run on resume
    python tests/resume-check.py --long       # only the large mixture at 128k (activation offload)

For a dense and a mixture model (tiny preset, 12 steps over two sequence lengths) it trains three times: straight through,
straight through again (how much the GPU differs from itself), and stopped then resumed: after step 3 (inside the first
sequence length) and after step 7 (inside the second). A failure names the first step whose loss or gradient norm differs.

--long trains 4 steps at 128k and stops after step 2, changing expert every step.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
BASE = ["--preset", "tiny", "--schedule", "smoke", "--languages", "go", "rust", "--log-every", "1"]
STOPS = (3, 7)
MIXTURE = ["--mixture", "--ffn-hidden", "256", "--expert-ffn", "256", "--language-block", "2"]
MODELS = {
    "dense": [],
    "mixture": MIXTURE,
}
EXTRAS = {  # the optional training features, checked with --extras
    "anneal": ["--anneal-share", "0.5", "--anneal-from", "0.5"],
    "mtp": ["--mtp-heads", "2"],
    "compiled": ["--compile-blocks"],
    "adapters": [*MIXTURE, "--adapter-rank", "4"],
    "retrieval": ["--retrieval-share", "0.5", "--global-every", "2"],
}
ANNEAL_ADDED_AT = 3  # annealing starts at step 6 of 12 with the "anneal" flags
ANNEAL_TOO_LATE = 7
LONG = {  # later flags override BASE
    "long": ["--preset", "large", "--mixture", "--schedule", "memory", "--total-tokens", "524288", "--language-block", "1"],
}
LONG_STOPS = (2,)


def train(runDir: Path, extra: list[str], expected: int) -> None:
    command = [sys.executable, str(ROOT / "scripts" / "train.py"), "--name", runDir.name, "--run-dir", str(runDir), *BASE, *extra]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != expected:
        raise SystemExit(f"expected exit {expected}, got {done.returncode}\n{done.stdout}\n{done.stderr[-3000:]}")


def weights(runDir: Path) -> dict[str, torch.Tensor]:
    saved = torch.load(sorted(runDir.glob("step-*.pt"))[-1], map_location="cpu", weights_only=True)
    experts = {f"{index}.{name}": value for index, state in saved["experts"].items() for name, value in state.items()}
    return {**saved["model"], **experts}


def largestDifference(first: dict, second: dict) -> float:
    return max((first[name] - second[name]).abs().max().item() for name in first)


def records(runDir: Path) -> dict[int, tuple[float, float]]:
    lines = map(json.loads, (runDir / "log.jsonl").read_text().splitlines())
    return {line["step"]: (line["loss"], line["gradNorm"]) for line in lines}


def firstDivergence(first: Path, second: Path) -> str:
    expected, actual = records(first), records(second)
    step = next((step for step in sorted(expected) if expected[step] != actual.get(step)), None)
    if step is None:
        return "every step's loss and gradient norm match"
    return f"first differs at step {step}: (loss, gradNorm) {expected[step]} vs {actual.get(step)}"


def checkResume(label: str, extra: list[str], straight: Path, noise: float, stop: int) -> bool:
    resumed = straight.with_name(f"{label}-resumed-{stop}")
    train(resumed, [*extra, "--stop-after", str(stop)], 75)
    train(resumed, [*extra, "--stop-after", str(stop), "--resume"], 0)
    difference = largestDifference(weights(straight), weights(resumed))
    passed = difference <= max(10 * noise, 1e-6)
    print(f"{label:<8} stopped at {stop}   straight vs straight {noise:.2e}   straight vs resumed {difference:.2e}   {'ok' if passed else 'FAILED'}")
    print(f"         {firstDivergence(straight, resumed)}")
    return passed


def check(label: str, extra: list[str], root: Path, stops: tuple[int, ...]) -> bool:
    straight, again = (root / f"{label}-{name}" for name in ("straight", "again"))
    train(straight, extra, 0)
    train(again, extra, 0)
    noise = largestDifference(weights(straight), weights(again))
    return all([checkResume(label, extra, straight, noise, stop) for stop in stops])


def checkAnnealAdded(root: Path) -> bool:
    """A run started without annealing and resumed with it equals one that had it from the start; too late, it is refused."""
    anneal = EXTRAS["anneal"]
    straight, added, late = (root / f"anneal-{name}" for name in ("from-start", "added", "late"))
    train(straight, anneal, 0)
    train(added, ["--stop-after", str(ANNEAL_ADDED_AT)], 75)
    train(added, [*anneal, "--resume"], 0)
    difference = largestDifference(weights(straight), weights(added))
    train(late, ["--stop-after", str(ANNEAL_TOO_LATE)], 75)
    train(late, [*anneal, "--resume"], 1)
    passed = difference <= 1e-6
    print(f"anneal added at {ANNEAL_ADDED_AT}   vs from the start {difference:.2e}   refused at {ANNEAL_TOO_LATE}   {'ok' if passed else 'FAILED'}")
    print(f"         {firstDivergence(straight, added)}")
    return passed


def selected() -> tuple[dict[str, list[str]], tuple[int, ...]]:
    if "--long" in sys.argv:
        return LONG, LONG_STOPS
    return {**MODELS, **(EXTRAS if "--extras" in sys.argv else {})}, STOPS


def main() -> None:
    cases, stops = selected()
    # not the system temp directory: it can be RAM-backed, and the large checkpoints take gigabytes
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "checkpoints", prefix="resume-check-") as directory:
        results = [check(label, extra, Path(directory), stops) for label, extra in cases.items()]
        if "--extras" in sys.argv:
            results.append(checkAnnealAdded(Path(directory)))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
