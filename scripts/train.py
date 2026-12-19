#!/usr/bin/env python3
"""Pretrain or specialise a Hoardwyrm model from data/shards, with exact resume.

  # dense model
  python scripts/train.py --name s-core --preset small --resume
  # mixture core (phase A): one expert per language, one of them on the GPU at a time
  python scripts/train.py --name l-core --preset large --mixture --resume
  # expert training (phase B): one language, core frozen, starting from the core's checkpoint;
  # the specialist schedule has its own token budget, a lower learning rate and a quality share (docs/training.md)
  python scripts/train.py --name l-rust --preset large --mixture --languages rust --freeze-core --schedule specialist \\
      --init-from checkpoints/l-core/step-XXXXXXXX.pt --resume

Exit codes (the idle-runner contract): 0 when the schedule is finished, 75 after SIGTERM/SIGINT with a checkpoint written,
anything else is a failure. --resume continues from the newest checkpoint in the run directory and starts fresh if there is
none; the settings must be the ones the run started with.

Several GPUs (docs/training.md): start the same command with torchrun. Each process reads its own windows, so a step takes
world-size times as many tokens and a run has that many fewer steps; a resume needs the same number of processes.

  torchrun --standalone --nproc-per-node 8 scripts/train.py --name s-core --preset small --resume

--shard-model also splits the model over the processes (FSDP2), for models that do not fit on one GPU. Each process then
writes its own optimizer state next to the checkpoint; a resume needs those files.

A checkpoint holds the weights, every optimizer state, the step and the RNG states. The data position is the step itself
(scripts/hoardwyrm/loader.py), so nothing else is needed to continue.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import contextlib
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
from hoardwyrm.parallel import Group
from hoardwyrm.retrieval import windowPlanter
from hoardwyrm.schedule import SCHEDULES, Stage, stageSteps
from hoardwyrm.shard import OwnParams, shardModel

ROOT = Path(__file__).resolve().parent.parent
EXIT_INTERRUPTED = 75
# settings newer than some checkpoints, with the value those runs used
ADDED_SETTINGS = {"docsShare": 0.0, "qualityShare": 0.0, "annealShare": 0.0, "annealFrom": 0.85, "adapterRank": 0, "trainFinalNorm": False, "mtpHeads": 0, "mtpWeight": 0.2, "compileBlocks": False, "worldSize": 1, "shardModel": False, "retrievalShare": 0.0, "globalEvery": ModelConfig.globalEvery}
ANNEAL_SETTINGS = ("annealShare", "annealFrom")  # may change on resume while annealing has not begun
MIXTURE = {"ffnHidden": 1408, "expertFfn": 1408}  # the decided mixture recipe (CLAUDE.md)
OWN_STATE = ("coreOptimizer", "expertOptimizers")  # differs between processes when the model is sharded


class StopRequest:
    """Set by SIGTERM/SIGINT (or --stop-after); the loop leaves at the next window boundary."""

    def __init__(self):
        self.requested = False
        signal.signal(signal.SIGTERM, self.request)
        signal.signal(signal.SIGINT, self.request)

    def request(self, *_):
        self.requested = True


def learningRate(step: int, totalSteps: int, peak: float) -> float:
    """Linear warmup, then cosine down to a tenth of the peak."""
    warmup = max(1, min(2000, totalSteps // 10))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, totalSteps - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def initWeights(module: nn.Module, nLayers: int) -> None:
    """Normal(0, 0.02), smaller for the layers that write into the residual stream; zero for the adapters' output matrices."""
    for name, child in module.named_modules():
        if not isinstance(child, (nn.Linear, nn.Embedding)):
            continue
        if name.endswith(("qUp", "oUp")):
            nn.init.zeros_(child.weight)  # a new adapter changes nothing until it is trained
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


def ownOptimizer(params: list, kind: str) -> tuple[OwnParams, torch.optim.Optimizer | None]:
    own = OwnParams(params)
    return own, makeOptimizer(own.pieces, kind)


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
        self.own: OwnParams | None = None
        self.optimizer: torch.optim.Optimizer | None = None

    def parameters(self) -> list:
        return [param for block in self.model.blocks for param in block.experts.parameters()]

    def activate(self, index: int) -> None:
        if index == self.active:
            return
        self.stash()
        loadExpertState(self.model, self.weights[index])
        self.own, self.optimizer = ownOptimizer(self.parameters(), self.kind)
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
    names = ("schedule", "totalTokens", "seed", "languages", "weights", "lr", "optimizer", "languageBlock", "preset", "mixture", "ffnHidden", "expertFfn", "freezeCore", "initFrom", "docsShare", "qualityShare", "annealShare", "annealFrom", "adapterRank", "trainFinalNorm", "mtpHeads", "mtpWeight", "compileBlocks", "worldSize", "shardModel", "retrievalShare", "globalEvery")
    return {name: getattr(args, name) for name in names}


def buildConfig(args: argparse.Namespace, nExperts: int) -> ModelConfig:
    options = {name: getattr(args, name) for name in ("adapterRank", "mtpHeads", "mtpWeight", "compileBlocks", "globalEvery")}
    base = replace(ModelConfig(**PRESETS[args.preset]), **options)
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


def startingExperts(model: Model, indices: list[int], seed: int, saved: dict[int, dict]) -> dict[int, dict]:
    """The checkpoint's experts; weights it lacks (new adapters, or all of them) start fresh."""
    if saved and set(expertState(model)) <= set(saved[min(saved)]):
        return saved
    fresh = newExperts(model, indices, seed)
    return {index: {**fresh[index], **saved.get(index, {})} for index in indices}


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
        experts = startingExperts(self.model, indices, args.seed, saved.get("experts") or {}) if args.mixture else {}
        if saved:
            loadWeights(self.model, saved)
        for name, param in self.model.named_parameters():
            param.requires_grad = not args.freezeCore or ".experts." in name or (args.trainFinalNorm and name.startswith("norm."))
        if args.shardModel:
            shardModel(self.model, args.worldSize)  # before the move, so the GPU never holds the whole model
        self.model.to(device)
        core = [param for name, param in self.model.named_parameters() if ".experts." not in name]
        self.own, self.optimizer = ownOptimizer(core, args.optimizer)
        if resuming and self.optimizer:
            self.optimizer.load_state_dict(saved["coreOptimizer"])
        self.bank = ExpertBank(self.model, args.optimizer, experts, dict(saved["expertOptimizers"]) if resuming else {}) if args.mixture else None
        self.step = saved["step"] if resuming else 0
        if resuming:
            torch.set_rng_state(saved["rng"]["torch"])
            torch.cuda.set_rng_state(saved["rng"]["cuda"])

    def optimizers(self) -> list[torch.optim.Optimizer]:
        return [item for item in (self.optimizer, self.bank.optimizer if self.bank else None) if item]

    def ownParams(self) -> list[OwnParams]:
        return [item for item in (self.own, self.bank.own if self.bank else None) if item]

    def checkpoint(self) -> dict:
        """Every process must call this when the model is sharded: the weights are gathered."""
        if self.bank:
            self.bank.stash()
        return {
            "config": asdict(replace(self.model.cfg, offloadActivations=False, checkpointing=True)),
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


def optimizerFile(runDir: Path, step: int, rank: int) -> Path:
    """The optimizer state of one process of a sharded run. Not named step-*.pt, which is what a resume looks for."""
    return runDir / f"optimizer-{step:08d}-rank{rank}.pt"


def writeAtomically(state: dict, target: Path) -> None:
    torch.save(state, target.with_suffix(".tmp"))
    os.replace(target.with_suffix(".tmp"), target)


def save(run: Run, runDir: Path, keep: int, group: Group) -> None:
    """Write atomically, then drop all but the newest `keep` checkpoints. Every process calls this; the first one writes the
    checkpoint, after each process of a sharded run has written its own optimizer state."""
    sharded = run.settings["shardModel"]
    if not sharded and not group.isMain:
        return
    state = run.checkpoint()
    if sharded:
        writeAtomically({name: state[name] for name in OWN_STATE}, optimizerFile(runDir, run.step, group.rank))
        state = {**state, **{name: {} for name in OWN_STATE}}
        group.barrier()  # a checkpoint exists only when all its optimizer files do
    if not group.isMain:
        return
    target = runDir / f"step-{run.step:08d}.pt"
    writeAtomically(state, target)
    for old in checkpoints(runDir)[:-keep]:
        old.unlink()
        for own in runDir.glob(f"optimizer-{old.stem.removeprefix('step-')}-rank*.pt"):
            own.unlink()
    print(f"saved {target}", flush=True)


def load(path: Path) -> dict:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return {**saved, "run": {**ADDED_SETTINGS, **saved["run"]}}


def annealUnused(settings: dict, step: int) -> bool:
    """No step before `step` was drawn from the annealing sampler under these settings."""
    totalSteps = sum(stageSteps(SCHEDULES[settings["schedule"]], settings["totalTokens"], settings["worldSize"]))
    return not settings["annealShare"] or step <= int(totalSteps * settings["annealFrom"])


def withOwnState(saved: dict, runDir: Path, rank: int) -> dict:
    """A sharded run's checkpoint with this process's optimizer state put back."""
    if not saved["run"]["shardModel"]:
        return saved
    return {**saved, **torch.load(optimizerFile(runDir, saved["step"], rank), map_location="cpu", weights_only=True)}


def startingPoint(args: argparse.Namespace, rank: int) -> dict:
    existing = checkpoints(args.runDir)
    if existing and not args.resume:
        raise SystemExit(f"{args.runDir} already has checkpoints: pass --resume, or choose another --name")
    if not existing:
        return load(Path(args.initFrom)) if args.initFrom else {}
    saved = load(existing[-1])
    given = runSettings(args)
    annealFree = all(annealUnused(settings, saved["step"]) for settings in (saved["run"], {**saved["run"], **{name: given[name] for name in ANNEAL_SETTINGS}}))
    allowed = ANNEAL_SETTINGS if annealFree else ()
    changed = {name: (saved["run"][name], value) for name, value in given.items() if saved["run"][name] != value}
    refused = {name: values for name, values in changed.items() if name not in allowed}
    if refused:
        raise SystemExit(f"settings differ from {existing[-1]} (saved, given): {refused}")
    if changed:
        print(f"settings changed before annealing begins (saved, given): {changed}", flush=True)
    return withOwnState({**saved, "run": given}, args.runDir, rank)


@dataclass
class StageData:
    index: int
    sampler: TrainSampler
    masks: dict
    anneal: TrainSampler | None = None  # used from annealStart on, with the annealing quality share
    annealStart: int = 0

    def samplerAt(self, step: int) -> TrainSampler:
        return self.anneal if self.anneal and step >= self.annealStart else self.sampler


def prepareStage(run: Run, args: argparse.Namespace, index: int, totalSteps: int, device: torch.device) -> StageData:
    stage = SCHEDULES[args.schedule].stages[index]
    torch.cuda.empty_cache()
    # Compile each stage from a clean slate: kernels built after another sequence length can round differently from ones
    # built first, and a resumed process only ever builds them first.
    torch._dynamo.reset()
    # sharded without checkpointing, autograd would keep every layer's gathered weights until the backward
    run.model.cfg = replace(run.model.cfg, offloadActivations=stage.offload, checkpointing=stage.checkpointing or args.shardModel)
    weights = dict(zip(args.languages, args.weights))
    minDocTokens = int(stage.seqLen * stage.minDocShare)
    exercises = {"retrievalShare": args.retrievalShare, "plant": windowPlanter() if args.retrievalShare else None}
    sampler = TrainSampler(args.data, weights, stage.seqLen, args.seed, minDocTokens, args.docsShare, args.qualityShare, **exercises)
    anneal = TrainSampler(args.data, weights, stage.seqLen, args.seed, minDocTokens, args.docsShare, args.annealShare, **exercises) if args.annealShare else None
    return StageData(index, sampler, buildMasks(stage.seqLen, run.model.cfg.window, device), anneal, int(totalSteps * args.annealFrom))


def trainStep(run: Run, args: argparse.Namespace, data: StageData, stage: Stage, totalSteps: int, stop: StopRequest, group: Group) -> dict | None:
    """One optimizer step. Returns None, leaving the run unchanged, when a stop was requested before all windows were done."""
    sampler = data.samplerAt(run.step)
    language = sampler.languageAt(run.step // args.languageBlock)
    if run.bank:
        run.bank.activate(run.expertByLanguage[language])
    lr = learningRate(run.step, totalSteps, args.lr)
    for paramGroup in itertools.chain.from_iterable(optimizer.param_groups for optimizer in run.optimizers()):
        paramGroup["lr"] = lr
    total = 0.0
    for micro in range(stage.accumulate):
        if group.anyTrue(stop.requested):
            run.model.zero_grad(set_to_none=True)
            return None
        row = group.rank * stage.accumulate + micro
        tokens = torch.from_numpy(sampler.sample(run.step, row, language)[1])[None].to(group.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = run.model(tokens[:, :-1], tokens[:, 1:], data.masks)
        (loss / stage.accumulate).backward()
        auxiliary = run.model.auxLoss.item() if run.model.cfg.mtpHeads else 0.0  # logged loss stays the next-token loss
        total += (loss.item() - auxiliary) / stage.accumulate
    trainable = [p for p in run.model.parameters() if p.requires_grad]
    if not args.shardModel:
        group.averageGradients(trainable)  # a sharded model's gradients are already the mean over the processes
    total = group.mean(total)
    gradNorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
    if not math.isfinite(total) or not math.isfinite(gradNorm):
        raise SystemExit(f"non-finite loss or gradient at step {run.step} ({total}, {gradNorm}); nothing saved")
    for own in run.ownParams():
        own.takeGradients()
    for optimizer in run.optimizers():
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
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


def makeProfiler(args: argparse.Namespace):
    """Profiles --profile steps after four warm-up steps and writes <run>/profile.txt; does nothing without the flag."""
    if not args.profile:
        return contextlib.nullcontext()

    def write(profiler) -> None:
        averages = profiler.key_averages()
        tables = [averages.table(sort_by=key, row_limit=30) for key in ("self_cuda_time_total", "self_cpu_time_total")]
        (args.runDir / "profile.txt").write_text("\n\n".join(tables))
        print(f"wrote {args.runDir / 'profile.txt'}", flush=True)

    return torch.profiler.profile(schedule=torch.profiler.schedule(wait=3, warmup=1, active=args.profile, repeat=1), on_trace_ready=write)


def train(args: argparse.Namespace, group: Group) -> int:
    stop = StopRequest()
    device = group.device
    args.runDir.mkdir(parents=True, exist_ok=True)
    run = Run(args, startingPoint(args, group.rank), device)
    group.barrier()  # every process has read the checkpoint before the first one can replace it
    schedule = SCHEDULES[args.schedule]
    counts = stageSteps(schedule, args.totalTokens, group.worldSize)
    ends = list(itertools.accumulate(counts))
    if group.isMain:
        print(f"{sum(p.numel() for p in run.model.parameters()) / 1e6:.1f}M resident params, {group.worldSize} process(es), step {run.step} of {ends[-1]}, stage ends {ends}", flush=True)
    data: StageData | None = None
    lastSave = lastLog = time.monotonic()
    sinceLog = 0
    with makeProfiler(args) as profiler:
        while run.step < ends[-1] and not group.anyTrue(stop.requested):  # asked together: a signal may reach one process first
            index = next(i for i, end in enumerate(ends) if run.step < end)
            if not data or data.index != index:
                data = prepareStage(run, args, index, ends[-1], device)
                torch.cuda.reset_peak_memory_stats()
            stage = schedule.stages[index]
            record = trainStep(run, args, data, stage, ends[-1], stop, group)
            if not record:
                break
            if profiler:
                profiler.step()
            sinceLog += stage.seqLen * stage.accumulate * group.worldSize
            stop.requested |= run.step == args.stopAfter
            if group.isMain and (run.step % args.logEvery == 0 or run.step in ends):
                record["tokensPerSecond"] = sinceLog / (time.monotonic() - lastLog)
                record["peakReservedGiB"] = torch.cuda.max_memory_reserved() / 1024**3
                appendLog(args.runDir, record)
                print(f"step {run.step:>8}  {record['seqLen']:>6}  {record['language']:<10}  loss {record['loss']:.3f}  {record['tokensPerSecond']:,.0f} tok/s  {record['peakReservedGiB']:.2f} GiB", flush=True)
                lastLog, sinceLog = time.monotonic(), 0
            if run.step < ends[-1] and group.anyTrue(time.monotonic() - lastSave >= args.checkpointMinutes * 60):
                save(run, args.runDir, args.keep, group)
                lastSave = time.monotonic()
    save(run, args.runDir, args.keep, group)
    group.barrier()  # torchrun kills the others as soon as one exits non-zero, so nobody leaves while the checkpoint is written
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
    parser.add_argument("--quality-share", dest="qualityShare", type=float, default=None, help="share of windows taken from starred repositories with tests (default: the schedule's, 0 for core)")
    parser.add_argument("--anneal-share", dest="annealShare", type=float, default=0.0, help="quality share for the end of the run (0: no change)")
    parser.add_argument("--anneal-from", dest="annealFrom", type=float, default=0.85, help="part of the steps after which --anneal-share applies")
    parser.add_argument("--retrieval-share", dest="retrievalShare", type=float, default=0.0, help="share of windows that get far-back retrieval exercises (hoardwyrm/retrieval.py)")
    parser.add_argument("--global-every", dest="globalEvery", type=int, default=ModelConfig.globalEvery, help="every Nth layer attends globally; the weights are the same for any N")
    parser.add_argument("--adapter-rank", dest="adapterRank", type=int, default=0, help="attention adapters in each expert, needs --mixture")
    parser.add_argument("--train-final-norm", dest="trainFinalNorm", action="store_true", help="with --freeze-core, also train the last norm")
    parser.add_argument("--mtp-heads", dest="mtpHeads", type=int, default=0, help="extra future tokens to predict in training (not yet probed)")
    parser.add_argument("--mtp-weight", dest="mtpWeight", type=float, default=0.2)
    parser.add_argument("--compile-blocks", dest="compileBlocks", action="store_true", help="torch.compile every block (not yet probed)")
    parser.add_argument("--backend", default="nccl", help="torch.distributed backend of a torchrun run; gloo lets two processes share one GPU (tests)")
    parser.add_argument("--shard-model", dest="shardModel", action="store_true", help="split weights, gradients and optimizer state over the torchrun processes (FSDP2)")
    parser.add_argument("--profile", type=int, default=0, help="profile this many steps into <run>/profile.txt")
    parser.add_argument("--schedule", choices=SCHEDULES, default="core")
    parser.add_argument("--total-tokens", dest="totalTokens", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, help="peak learning rate (default: the schedule's)")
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
    schedule = SCHEDULES[args.schedule]
    args.lr = schedule.lr if args.lr is None else args.lr
    args.qualityShare = schedule.qualityShare if args.qualityShare is None else args.qualityShare
    shares = (args.docsShare, args.qualityShare, args.annealShare)
    if min(shares) < 0 or args.docsShare + max(args.qualityShare, args.annealShare) > 1:
        raise SystemExit("shares must be at least 0, and --docs-share plus the quality or anneal share at most 1")
    if not 0 <= args.retrievalShare <= 1:
        raise SystemExit("--retrieval-share must be between 0 and 1")
    if args.globalEvery < 1:
        raise SystemExit("--global-every must be at least 1")
    if not 0 <= args.annealFrom <= 1:
        raise SystemExit("--anneal-from must be between 0 and 1")
    if args.adapterRank and not args.mixture:
        raise SystemExit("--adapter-rank needs --mixture")
    if args.trainFinalNorm and not args.freezeCore:
        raise SystemExit("--train-final-norm needs --freeze-core")
    if args.mtpHeads and args.freezeCore:
        raise SystemExit("--mtp-heads belongs to the shared core, so it cannot be used with --freeze-core")
    args.worldSize = int(os.environ.get("WORLD_SIZE", 1))
    args.totalTokens = args.totalTokens or SCHEDULES[args.schedule].totalTokens
    args.languageBlock = args.languageBlock or (50 if args.mixture else 1)
    return args


def main() -> None:
    args = parseArgs()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    group = Group(args.backend)
    if args.shardModel and not group.active:
        raise SystemExit("--shard-model needs torchrun")
    code = train(args, group)
    group.close()
    sys.exit(code)


if __name__ == "__main__":
    main()
