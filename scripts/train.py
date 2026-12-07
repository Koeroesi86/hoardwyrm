#!/usr/bin/env python3
"""Pretrain or specialise a Hoardwyrm model from data/shards, with exact resume.

  # dense model
  python scripts/train.py --name s-core --preset small --resume
  # mixture core (phase A): one expert per language, one of them on the GPU at a time
  python scripts/train.py --name l-core --preset large --mixture --resume
  # expert training (phase B): one language, core frozen, starting from the core's checkpoint
  python scripts/train.py --name l-rust --preset large --mixture --languages rust --freeze-core \\
      --init-from checkpoints/l-core/step-XXXXXXXX.pt --total-tokens 300000000 --resume

Exit codes (the idle-runner contract): 0 when the schedule is finished, 75 after SIGTERM/SIGINT with a checkpoint written,
anything else is a failure. --resume continues from the newest checkpoint in the run directory and starts fresh if there is
none; the settings must be the ones the run started with.

A checkpoint holds the weights, every optimizer state, the step and the RNG states. The data position is the step itself
(scripts/hoardwyrm/loader.py), so nothing else is needed to continue.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import itertools
import json
import math
import signal
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn

from hoardwyrm.experts import coreState, expertState, loadExpertState, loadWeights
from hoardwyrm.loader import TrainSampler
from hoardwyrm.model import PRESETS, Model, ModelConfig, buildMasks

ROOT = Path(__file__).resolve().parent.parent
EXIT_INTERRUPTED = 75
ADDED_SETTINGS = {"docsShare": 0.0}  # settings newer than some checkpoints, with the value those runs used
MIXTURE = {"ffnHidden": 1408, "expertFfn": 1408}  # the decided mixture recipe (CLAUDE.md)


@dataclass(frozen=True)
class Stage:
    seqLen: int
    accumulate: int  # windows per optimizer step
    share: float  # of the run's tokens
    minDocShare: float = 0.0  # only start windows in documents at least this long, as a share of seqLen
    offload: bool = False  # checkpointed activations in CPU RAM


@dataclass(frozen=True)
class Schedule:
    totalTokens: int
    stages: tuple[Stage, ...]


SCHEDULES = {
    # the stage shares are a first estimate, not tuned
    "core": Schedule(3_000_000_000, (Stage(4096, 8, 0.80), Stage(32768, 1, 0.17, 0.25), Stage(131072, 1, 0.03, 0.25, True))),
    "memory": Schedule(262_144, (Stage(131072, 1, 1.0, 0.25, True),)),  # two steps at 128k, to read the peak memory
    "smoke": Schedule(36_864, (Stage(1024, 2, 1 / 3), Stage(4096, 1, 2 / 3, 0.25))),
}


class StopRequest:
    """Set by SIGTERM/SIGINT (or --stop-after); the loop leaves at the next window boundary."""

    def __init__(self):
        self.requested = False
        signal.signal(signal.SIGTERM, self.request)
        signal.signal(signal.SIGINT, self.request)

    def request(self, *_):
        self.requested = True


def stageSteps(schedule: Schedule, totalTokens: int) -> list[int]:
    return [max(1, round(totalTokens * stage.share / (stage.seqLen * stage.accumulate))) for stage in schedule.stages]


def learningRate(step: int, totalSteps: int, peak: float) -> float:
    """Linear warmup, then cosine down to a tenth of the peak."""
    warmup = max(1, min(2000, totalSteps // 10))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, totalSteps - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def initWeights(module: nn.Module, nLayers: int) -> None:
    """Normal(0, 0.02), smaller for the layers that write into the residual stream."""
    for name, child in module.named_modules():
        if not isinstance(child, (nn.Linear, nn.Embedding)):
            continue
        writesResidual = name.endswith(("attn.o", ".down")) or name == "down"
        nn.init.normal_(child.weight, std=0.02 / math.sqrt(2 * nLayers) if writesResidual else 0.02)


def makeOptimizer(params: list, kind: str) -> torch.optim.Optimizer | None:
    """Weight decay on matrices only; None when there is nothing to train."""
    trainable = [param for param in params if param.requires_grad]
    if not trainable:
        return None
    groups = [
        {"params": [p for p in trainable if p.dim() >= 2], "weight_decay": 0.1},
        {"params": [p for p in trainable if p.dim() < 2], "weight_decay": 0.0},
    ]
    groups = [group for group in groups if group["params"]]
    if kind == "adamw":
        return torch.optim.AdamW(groups, lr=0.0, betas=(0.9, 0.95), fused=True)
    import bitsandbytes as bnb

    return bnb.optim.AdamW8bit(groups, lr=0.0, betas=(0.9, 0.95))


def toCpu(value):
    """A CPU copy of a (nested) optimizer state."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: toCpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(toCpu(item) for item in value)
    return value


class ExpertBank:
    """All experts' weights and optimizer states in CPU RAM; one of them is loaded into the model."""

    def __init__(self, model: Model, kind: str, weights: dict[int, dict], optimizerStates: dict[int, dict]):
        self.model = model
        self.kind = kind
        self.weights = weights
        self.optimizerStates = optimizerStates
        self.active: int | None = None
        self.optimizer: torch.optim.Optimizer | None = None

    def parameters(self) -> list:
        return [param for block in self.model.blocks for param in block.experts.parameters()]

    def activate(self, index: int) -> None:
        if index == self.active:
            return
        self.stash()
        loadExpertState(self.model, self.weights[index])
        self.optimizer = makeOptimizer(self.parameters(), self.kind)
        if index in self.optimizerStates:
            self.optimizer.load_state_dict(self.optimizerStates[index])
        self.active = index

    def stash(self) -> None:
        """Copy the resident expert back, so weights and optimizerStates are complete."""
        if self.active is None:
            return
        self.weights[self.active] = expertState(self.model)
        self.optimizerStates[self.active] = toCpu(self.optimizer.state_dict())


def runSettings(args: argparse.Namespace) -> dict:
    """Everything that decides what the run computes; a resume must match it."""
    names = ("schedule", "totalTokens", "seed", "languages", "weights", "lr", "optimizer", "languageBlock", "preset", "mixture", "ffnHidden", "expertFfn", "freezeCore", "initFrom", "docsShare")
    return {name: getattr(args, name) for name in names}


def buildConfig(args: argparse.Namespace, nExperts: int) -> ModelConfig:
    base = ModelConfig(**PRESETS[args.preset])
    if not args.mixture:
        return replace(base, ffnHidden=args.ffnHidden or base.ffnHidden)
    return replace(
        base,
        ffnHidden=args.ffnHidden or MIXTURE["ffnHidden"],
        expertFfn=args.expertFfn or MIXTURE["expertFfn"],
        nExperts=nExperts,
        residentExperts=1,
        freezeCore=args.freezeCore,
    )


def newExperts(model: Model, indices: list[int], seed: int) -> dict[int, dict]:
    def fresh(index: int) -> dict:
        torch.manual_seed(seed + 1 + index)
        for block in model.blocks:
            initWeights(block.experts[0], model.cfg.nLayers)
        return expertState(model)

    return {index: fresh(index) for index in indices}


class Run:
    """Model, optimizers and position of one training run."""

    def __init__(self, args: argparse.Namespace, saved: dict, device: torch.device):
        """saved is a checkpoint to resume, the checkpoint named by --init-from, or empty."""
        self.settings = runSettings(args)
        resuming = saved.get("run") == self.settings
        self.expertByLanguage = saved.get("expertByLanguage") or ({name: i for i, name in enumerate(args.languages)} if args.mixture else {})
        missing = [name for name in args.languages if args.mixture and name not in self.expertByLanguage]
        if missing:
            raise SystemExit(f"the checkpoint has no expert for {missing}")
        indices = sorted(set(self.expertByLanguage.values()))
        torch.manual_seed(args.seed)
        self.model = Model(buildConfig(args, len(indices)))
        initWeights(self.model, self.model.cfg.nLayers)
        experts = (saved.get("experts") or newExperts(self.model, indices, args.seed)) if args.mixture else {}
        if saved:
            loadWeights(self.model, saved)
        self.model.to(device)
        for name, param in self.model.named_parameters():
            param.requires_grad = not args.freezeCore or ".experts." in name
        core = [param for name, param in self.model.named_parameters() if ".experts." not in name]
        self.optimizer = makeOptimizer(core, args.optimizer)
        if resuming and self.optimizer:
            self.optimizer.load_state_dict(saved["coreOptimizer"])
        self.bank = ExpertBank(self.model, args.optimizer, experts, dict(saved["expertOptimizers"]) if resuming else {}) if args.mixture else None
        self.step = saved["step"] if resuming else 0
        if resuming:
            torch.set_rng_state(saved["rng"]["torch"])
            torch.cuda.set_rng_state(saved["rng"]["cuda"])

    def optimizers(self) -> list[torch.optim.Optimizer]:
        return [item for item in (self.optimizer, self.bank.optimizer if self.bank else None) if item]

    def checkpoint(self) -> dict:
        if self.bank:
            self.bank.stash()
        return {
            "config": asdict(replace(self.model.cfg, offloadActivations=False)),
            "model": coreState(self.model),
            "experts": self.bank.weights if self.bank else {},
            "expertByLanguage": self.expertByLanguage,
            "run": self.settings,
            "step": self.step,
            "coreOptimizer": toCpu(self.optimizer.state_dict()) if self.optimizer else {},
            "expertOptimizers": self.bank.optimizerStates if self.bank else {},
            "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()},
        }


def checkpoints(runDir: Path) -> list[Path]:
    return sorted(runDir.glob("step-*.pt"))


def save(run: Run, runDir: Path, keep: int) -> None:
    """Write atomically, then drop all but the newest `keep` checkpoints."""
    target = runDir / f"step-{run.step:08d}.pt"
    torch.save(run.checkpoint(), target.with_suffix(".tmp"))
    os.replace(target.with_suffix(".tmp"), target)
    for old in checkpoints(runDir)[:-keep]:
        old.unlink()
    print(f"saved {target}", flush=True)


def load(path: Path) -> dict:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return {**saved, "run": {**ADDED_SETTINGS, **saved["run"]}}


def startingPoint(args: argparse.Namespace) -> dict:
    existing = checkpoints(args.runDir)
    if existing and not args.resume:
        raise SystemExit(f"{args.runDir} already has checkpoints: pass --resume, or choose another --name")
    if not existing:
        return load(Path(args.initFrom)) if args.initFrom else {}
    saved = load(existing[-1])
    changed = {name: (saved["run"][name], value) for name, value in runSettings(args).items() if saved["run"][name] != value}
    if changed:
        raise SystemExit(f"settings differ from {existing[-1]} (saved, given): {changed}")
    return saved


@dataclass
class StageData:
    index: int
    sampler: TrainSampler
    masks: dict


def prepareStage(run: Run, args: argparse.Namespace, index: int, device: torch.device) -> StageData:
    stage = SCHEDULES[args.schedule].stages[index]
    torch.cuda.empty_cache()
    # Compile each stage from a clean slate: kernels built after another sequence length can round differently from ones
    # built first, and a resumed process only ever builds them first.
    torch._dynamo.reset()
    run.model.cfg = replace(run.model.cfg, offloadActivations=stage.offload)
    weights = dict(zip(args.languages, args.weights))
    sampler = TrainSampler(args.data, weights, stage.seqLen, args.seed, int(stage.seqLen * stage.minDocShare), args.docsShare)
    return StageData(index, sampler, buildMasks(stage.seqLen, run.model.cfg.window, device))


def trainStep(run: Run, args: argparse.Namespace, data: StageData, stage: Stage, totalSteps: int, stop: StopRequest, device: torch.device) -> dict | None:
    """One optimizer step. Returns None, leaving the run unchanged, when a stop was requested before all windows were done."""
    language = data.sampler.languageAt(run.step // args.languageBlock)
    if run.bank:
        run.bank.activate(run.expertByLanguage[language])
    lr = learningRate(run.step, totalSteps, args.lr)
    for group in itertools.chain.from_iterable(optimizer.param_groups for optimizer in run.optimizers()):
        group["lr"] = lr
    total = 0.0
    for micro in range(stage.accumulate):
        if stop.requested:
            run.model.zero_grad(set_to_none=True)
            return None
        tokens = torch.from_numpy(data.sampler.sample(run.step, micro, language)[1])[None].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = run.model(tokens[:, :-1], tokens[:, 1:], data.masks)
        (loss / stage.accumulate).backward()
        total += loss.item() / stage.accumulate
    gradNorm = torch.nn.utils.clip_grad_norm_([p for p in run.model.parameters() if p.requires_grad], 1.0).item()
    if not math.isfinite(total) or not math.isfinite(gradNorm):
        raise SystemExit(f"non-finite loss or gradient at step {run.step} ({total}, {gradNorm}); nothing saved")
    for optimizer in run.optimizers():
        optimizer.step()
    run.model.zero_grad(set_to_none=True)
    run.step += 1
    positions = stage.seqLen
    chunk = run.model.cfg.lossChunk
    sums = run.model.chunkSums
    return {
        "step": run.step,
        "language": language,
        "seqLen": stage.seqLen,
        "lr": lr,
        "loss": total,
        "gradNorm": gradNorm,
        # first and last chunk of positions of the step's last window
        "lossHead": sums[0].item() / min(chunk, positions),
        "lossTail": sums[-1].item() / (positions - chunk * (len(sums) - 1)),
    }


def appendLog(runDir: Path, record: dict) -> None:
    with (runDir / "log.jsonl").open("a") as log:
        log.write(json.dumps(record) + "\n")


def train(args: argparse.Namespace) -> int:
    stop = StopRequest()
    device = torch.device("cuda")
    args.runDir.mkdir(parents=True, exist_ok=True)
    run = Run(args, startingPoint(args), device)
    schedule = SCHEDULES[args.schedule]
    counts = stageSteps(schedule, args.totalTokens)
    ends = list(itertools.accumulate(counts))
    print(f"{sum(p.numel() for p in run.model.parameters()) / 1e6:.1f}M resident params, step {run.step} of {ends[-1]}, stage ends {ends}", flush=True)
    data: StageData | None = None
    lastSave = lastLog = time.monotonic()
    sinceLog = 0
    while run.step < ends[-1] and not stop.requested:
        index = next(i for i, end in enumerate(ends) if run.step < end)
        if not data or data.index != index:
            data = prepareStage(run, args, index, device)
            torch.cuda.reset_peak_memory_stats()
        stage = schedule.stages[index]
        record = trainStep(run, args, data, stage, ends[-1], stop, device)
        if not record:
            break
        sinceLog += stage.seqLen * stage.accumulate
        stop.requested |= run.step == args.stopAfter
        if run.step % args.logEvery == 0 or run.step in ends:
            record["tokensPerSecond"] = sinceLog / (time.monotonic() - lastLog)
            record["peakReservedGiB"] = torch.cuda.max_memory_reserved() / 1024**3
            appendLog(args.runDir, record)
            print(f"step {run.step:>8}  {record['seqLen']:>6}  {record['language']:<10}  loss {record['loss']:.3f}  {record['tokensPerSecond']:,.0f} tok/s  {record['peakReservedGiB']:.2f} GiB", flush=True)
            lastLog, sinceLog = time.monotonic(), 0
        if time.monotonic() - lastSave >= args.checkpointMinutes * 60 and run.step < ends[-1]:
            save(run, args.runDir, args.keep)
            lastSave = time.monotonic()
    save(run, args.runDir, args.keep)
    return 0 if run.step >= ends[-1] else EXIT_INTERRUPTED


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="run name; checkpoints and log go to checkpoints/<name>")
    parser.add_argument("--run-dir", dest="runDir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preset", choices=PRESETS, default="base")
    parser.add_argument("--mixture", action="store_true", help="shared core plus one expert per language")
    parser.add_argument("--ffn-hidden", dest="ffnHidden", type=int, default=None)
    parser.add_argument("--expert-ffn", dest="expertFfn", type=int, default=None)
    parser.add_argument("--freeze-core", dest="freezeCore", action="store_true", help="train only the experts")
    parser.add_argument("--init-from", dest="initFrom", default=None, help="take the starting weights from this checkpoint")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "shards")
    parser.add_argument("--languages", nargs="+", default=["go", "python", "rust", "typescript"])
    parser.add_argument("--weights", type=float, nargs="+", default=None, help="sampling weight per language (default: equal)")
    parser.add_argument("--docs-share", dest="docsShare", type=float, default=0.0, help="share of windows taken from documentation and fundamentals (0: by their size only)")
    parser.add_argument("--schedule", choices=SCHEDULES, default="core")
    parser.add_argument("--total-tokens", dest="totalTokens", type=int, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--optimizer", choices=["adamw8bit", "adamw"], default="adamw8bit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--language-block", dest="languageBlock", type=int, default=None, help="optimizer steps per language (default: 50 for a mixture, else 1)")
    parser.add_argument("--log-every", dest="logEvery", type=int, default=20)
    parser.add_argument("--checkpoint-minutes", dest="checkpointMinutes", type=float, default=20)
    parser.add_argument("--keep", type=int, default=3, help="checkpoints to keep")
    parser.add_argument("--stop-after", dest="stopAfter", type=int, default=None, help="stop as if interrupted after this step (for tests)")
    args = parser.parse_args()
    if args.freezeCore and not args.mixture:
        raise SystemExit("--freeze-core needs --mixture")
    args.runDir = args.runDir or ROOT / "checkpoints" / args.name
    args.weights = args.weights or [1.0] * len(args.languages)
    if len(args.weights) != len(args.languages):
        raise SystemExit("--weights needs one value per language")
    if not 0 <= args.docsShare <= 1:
        raise SystemExit("--docs-share must be between 0 and 1")
    args.totalTokens = args.totalTokens or SCHEDULES[args.schedule].totalTokens
    args.languageBlock = args.languageBlock or (50 if args.mixture else 1)
    return args


def main() -> None:
    args = parseArgs()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    sys.exit(train(args))


if __name__ == "__main__":
    main()
