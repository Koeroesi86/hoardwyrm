#!/usr/bin/env python3
"""Show the status of a training run: progress, speed, loss, time left, checkpoints and whether the trainer is running.

  python scripts/train-status.py                 # run l-core, core schedule
  python scripts/train-status.py --name s-core --schedule core-long

Reads checkpoints/<name>/log.jsonl and the checkpoint files only; it never touches the GPU. The time left is an estimate from
the recent speed of the current stage; later stages (32k, 128k) are slower, so it is a lower bound.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

from hoardwyrm.schedule import SCHEDULES, Stage, stageSteps

ROOT = Path(__file__).resolve().parent.parent
RECENT_RECORDS = 50


def readLog(runDir: Path) -> list[dict]:
    path = runDir / "log.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def trainerPids(name: str) -> list[int]:
    """Process ids whose command line is `train.py ... --name <name>`."""
    commands = {int(path.parent.name): path.read_bytes().split(b"\0") for path in Path("/proc").glob("[0-9]*/cmdline") if readable(path)}
    return [pid for pid, argv in commands.items() if any(a.endswith(b"train.py") for a in argv) and nameOf(argv) == name.encode()]


def readable(path: Path) -> bool:
    try:
        path.read_bytes()
    except OSError:
        return False
    return True


def nameOf(argv: list[bytes]) -> bytes | None:
    return next((argv[i + 1] for i, a in enumerate(argv[:-1]) if a == b"--name"), None)


def duration(seconds: float) -> str:
    hours, rest = divmod(int(seconds), 3600)
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h" if days else f"{hours}h {rest // 60}m"


def age(path: Path) -> str:
    return f"{duration(time.time() - path.stat().st_mtime)} ago"


def stageLine(index: int, stage: Stage, steps: int, start: int, step: int) -> str:
    done = min(max(step - start, 0), steps)
    mark = "done" if done == steps else "current" if done else "pending"
    return f"  {index + 1}. {stage.seqLen:>6} ctx  {done:>7} / {steps:<7} steps  {100 * done / steps:5.1f}%  {mark}"


def report(args: argparse.Namespace) -> None:
    runDir = ROOT / "checkpoints" / args.name
    schedule = SCHEDULES[args.schedule]
    counts = stageSteps(schedule, args.totalTokens or schedule.totalTokens, args.worldSize)
    starts = [0, *itertools.accumulate(counts)][:-1]
    records = readLog(runDir)
    saved = sorted(runDir.glob("step-*.pt"))
    if not records and not saved:
        raise SystemExit(f"no log or checkpoint in {runDir}")
    step = int(saved[-1].stem.removeprefix("step-")) if saved else 0
    last = records[-1] if records else {}
    logged = last.get("step", 0)
    total = sum(counts)
    index = next((i for i, end in enumerate(itertools.accumulate(counts)) if logged < end), len(counts) - 1)
    stage = schedule.stages[index]
    recent = records[-RECENT_RECORDS:]
    speed = sum(r["tokensPerSecond"] for r in recent) / max(len(recent), 1)
    tokensPerStep = [s.seqLen * s.accumulate * args.worldSize for s in schedule.stages]
    tokensDone = sum(min(max(logged - st, 0), n) * t for st, n, t in zip(starts, counts, tokensPerStep))
    tokensTotal = sum(n * t for n, t in zip(counts, tokensPerStep))
    pids = trainerPids(args.name)
    logFile = runDir / "log.jsonl"

    print(f"run {args.name}  schedule {args.schedule}  {total:,} steps, {tokensTotal / 1e9:.2f}B tokens")
    print(f"trainer      {'RUNNING (pid ' + ', '.join(map(str, pids)) + ')' if pids else 'not running'}")
    print(f"last log     step {logged:,} ({age(logFile)})" if records else "last log     none")
    print(f"checkpoint   step {step:,} ({age(saved[-1])}), {len(saved)} kept" if saved else "checkpoint   none")
    print(f"progress     {100 * tokensDone / tokensTotal:.1f}% of tokens ({tokensDone / 1e6:,.0f}M of {tokensTotal / 1e6:,.0f}M), {100 * logged / total:.1f}% of steps")
    print("stages")
    print("\n".join(stageLine(i, s, n, st, logged) for i, (s, n, st) in enumerate(zip(schedule.stages, counts, starts))))
    if not records:
        return
    print(f"now          {stage.seqLen} ctx, language {last['language']}, lr {last['lr']:.2e}, grad norm {last['gradNorm']:.2f}")
    print(f"loss         {last['loss']:.3f} (mean of last {len(recent)} logs {sum(r['loss'] for r in recent) / len(recent):.3f}, first {records[0]['loss']:.2f})")
    print(f"speed        {speed:,.0f} tok/s (mean of last {len(recent)} logs), peak {last['peakReservedGiB']:.2f} GiB reserved")
    print(f"time left    >= {duration((tokensTotal - tokensDone) / speed)} at this speed (estimate, ignores pauses and slower stages)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="l-core", help="run name (checkpoints/<name>)")
    parser.add_argument("--schedule", choices=SCHEDULES, default="core")
    parser.add_argument("--total-tokens", dest="totalTokens", type=int, default=None, help="if the run was started with --total-tokens")
    parser.add_argument("--world-size", dest="worldSize", type=int, default=1, help="processes of a torchrun run")
    report(parser.parse_args())


if __name__ == "__main__":
    main()
