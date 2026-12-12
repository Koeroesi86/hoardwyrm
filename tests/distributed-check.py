"""Does training on two processes compute what one process does, and resume exactly? Needs data/shards.

    python tests/distributed-check.py               # needs one GPU, which the two processes share
    python tests/distributed-check.py sharded-mixture nccl    # only the named cases

The replicated cases share the GPU over gloo and run nccl with one process. The sharded cases (--shard-model) need nccl,
which NCCL_MULTI_RANK_GPU_ENABLE lets run two processes on one GPU; nccl between GPUs needs a machine with two.

For a dense and a mixture model (tiny preset, 6 steps over two sequence lengths):
- two processes with the "smoke" schedule against one process with "smoke-pair" (the same windows in each step), which
  must end with the same weights up to rounding;
- two processes stopped after step 2 and after step 4, then resumed, against straight through;
- two processes stopped with SIGTERM to torchrun, then resumed (the idle-runner's way of stopping);
- a resume with another number of processes must be refused;
- sharded: all of the above, with offload, adapters and multi-token heads in one case. "One process" is unsharded, and
  the comparison with it uses plain AdamW: 8-bit Adam quantises in blocks that fall differently on split tensors;
- one process under torchrun with nccl against a plain run, which must be identical.

The frozen-core case is phase B (expert training), where only the experts have gradients to average.
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
TRAIN = str(ROOT / "scripts" / "train.py")
BASE = ["--preset", "tiny", "--languages", "go", "rust", "--log-every", "1"]
MODELS = {
    "dense": [],
    "mixture": ["--mixture", "--ffn-hidden", "256", "--expert-ffn", "256", "--language-block", "2"],
}
MODELS["frozen"] = [*MODELS["mixture"], "--freeze-core"]
# label: (model flags, flags of the two-process runs, schedule)
REPLICATED = ["--backend", "gloo"]
SHARDED = ["--backend", "nccl", "--shard-model"]
CASES = {label: (flags, REPLICATED, "smoke") for label, flags in MODELS.items()}
CASES |= {f"sharded-{label}": (flags, SHARDED, "smoke") for label, flags in MODELS.items()}
CASES["sharded-extras"] = ([*MODELS["mixture"], "--adapter-rank", "4", "--mtp-heads", "1"], SHARDED, "smoke-offload")
STOPS = (2, 4)
# rounding only: the mean of two gradients is summed in another order than one process's accumulation
PAIR_TOLERANCE = 2e-3
EXIT_STOPPED = 1  # torchrun's code when its processes exit 75


def command(runDir: Path, processes: int, extra: list[str]) -> list[str]:
    launcher = ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node", str(processes), "--shutdown-timeout", "300"] if processes > 1 else []
    return [sys.executable, *launcher, TRAIN, "--name", runDir.name, "--run-dir", str(runDir), *BASE, *extra]


def environment() -> dict[str, str]:
    return {**os.environ, "OMP_NUM_THREADS": "4", "NCCL_MULTI_RANK_GPU_ENABLE": "1"}


def train(runDir: Path, processes: int, extra: list[str], expected: int) -> None:
    done = subprocess.run(command(runDir, processes, extra), capture_output=True, text=True, env=environment(), timeout=1200)
    if done.returncode != expected:
        raise SystemExit(f"expected exit {expected}, got {done.returncode}\n{done.stdout}\n{done.stderr[-4000:]}")


def weights(runDir: Path) -> dict[str, torch.Tensor]:
    saved = torch.load(sorted(runDir.glob("step-*.pt"))[-1], map_location="cpu", weights_only=True)
    experts = {f"{index}.{name}": value for index, state in saved["experts"].items() for name, value in state.items()}
    return {**saved["model"], **experts}


def largestDifference(first: Path, second: Path) -> float:
    left, right = weights(first), weights(second)
    return max((left[name] - right[name]).abs().max().item() for name in left)


def losses(runDir: Path) -> list[float]:
    return [json.loads(line)["loss"] for line in (runDir / "log.jsonl").read_text().splitlines()]


def report(label: str, difference: float, limit: float) -> bool:
    passed = difference <= limit
    print(f"{label:<40} largest weight difference {difference:.2e} (limit {limit:.0e})   {'ok' if passed else 'FAILED'}", flush=True)
    return passed


def checkPair(label: str, root: Path) -> bool:
    model, parallel, schedule = CASES[label]
    if "--shard-model" in parallel:
        model = [*model, "--optimizer", "adamw"]
    straight, single = (root / f"{label}-pair-{name}" for name in ("two", "one"))
    train(straight, 2, [*model, *parallel, "--schedule", schedule], 0)
    train(single, 1, [*model, "--schedule", f"{schedule}-pair"], 0)
    print(f"{label} losses, two processes {[round(x, 4) for x in losses(straight)]}")
    print(f"{label} losses, one process   {[round(x, 4) for x in losses(single)]}")
    return report(f"{label}: two processes vs one", largestDifference(straight, single), PAIR_TOLERANCE)


def checkResume(label: str, extra: list[str], straight: Path, noise: float, stop: int) -> bool:
    resumed = straight.with_name(f"{label}-resumed-{stop}")
    train(resumed, 2, [*extra, "--stop-after", str(stop)], EXIT_STOPPED)
    train(resumed, 2, [*extra, "--stop-after", str(stop), "--resume"], 0)
    return report(f"{label}: resumed after step {stop}", largestDifference(straight, resumed), max(10 * noise, 1e-6))


def interrupt(runDir: Path, extra: list[str]) -> None:
    """Start two processes, send torchrun SIGTERM once the first step is logged, and wait for it to end."""
    process = subprocess.Popen(command(runDir, 2, extra), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=environment())
    log = runDir / "log.jsonl"
    while not log.exists() and process.poll() is None:
        time.sleep(0.05)
    process.send_signal(signal.SIGTERM)
    process.wait(timeout=600)


def checkSigterm(label: str, extra: list[str], straight: Path, noise: float) -> bool:
    stopped = straight.with_name(f"{label}-sigterm")
    interrupt(stopped, extra)
    saved = sorted(stopped.glob("step-*.pt"))
    if not saved:
        print(f"{label}: SIGTERM left no checkpoint   FAILED")
        return False
    step = int(saved[-1].stem.removeprefix("step-"))
    train(stopped, 2, [*extra, "--resume"], 0)
    return report(f"{label}: SIGTERM at step {step}, resumed", largestDifference(straight, stopped), max(10 * noise, 1e-6))


def checkOtherSize(label: str, extra: list[str], straight: Path) -> bool:
    done = subprocess.run(command(straight, 1, [*extra, "--resume"]), capture_output=True, text=True, env=environment(), timeout=600)
    passed = done.returncode != 0 and "worldSize" in done.stderr
    print(f"{label + ': resume with one process refused':<40}   {'ok' if passed else 'FAILED'}")
    return passed


def checkNccl(root: Path) -> bool:
    plain, launched = root / "nccl-plain", root / "nccl-launched"
    extra = [*MODELS["mixture"], "--schedule", "smoke"]
    train(plain, 1, extra, 0)
    launcher = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "1", TRAIN]
    done = subprocess.run([*launcher, "--name", launched.name, "--run-dir", str(launched), *BASE, *extra], capture_output=True, text=True, env=environment(), timeout=1200)
    if done.returncode:
        raise SystemExit(f"nccl run failed with {done.returncode}\n{done.stderr[-4000:]}")
    return report("nccl, one process vs plain run", largestDifference(plain, launched), 1e-6)


def check(label: str, root: Path) -> bool:
    if label == "nccl":
        return checkNccl(root)
    model, parallel, schedule = CASES[label]
    straight, again = (root / f"{label}-{name}" for name in ("straight", "again"))
    smoke = [*model, *parallel, "--schedule", schedule]
    # the first run on a cold compile cache differs by rounding from later ones, which would loosen every limit below
    train(straight.with_name(f"{label}-warmup"), 2, smoke, 0)
    train(straight, 2, smoke, 0)
    train(again, 2, smoke, 0)
    noise = largestDifference(straight, again)
    print(f"{label}: two straight runs differ by {noise:.2e}")
    results = [checkPair(label, root)]
    results += [checkResume(label, smoke, straight, noise, stop) for stop in STOPS]
    results += [checkSigterm(label, smoke, straight, noise), checkOtherSize(label, [*model, "--schedule", schedule], straight)]
    return all(results)


def main() -> None:
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "checkpoints", prefix="distributed-check-") as directory:
        results = [check(label, Path(directory)) for label in sys.argv[1:] or [*CASES, "nccl"]]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
