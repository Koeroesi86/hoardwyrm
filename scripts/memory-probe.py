#!/usr/bin/env python3
"""Memory and throughput probe for long-context training on a small GPU.

Builds the candidate architecture (GQA, QK-norm, SwiGLU, hybrid sliding-window /
global attention, tied embeddings), then runs real training steps (forward,
backward, optimizer) on random tokens at increasing sequence lengths. Reports
peak VRAM, tokens/s, and the projected hours per billion training tokens.

Memory tricks under test: bf16 autocast over fp32 weights, per-layer gradient
checkpointing, chunked MLP, chunked cross-entropy, 8-bit AdamW, FlexAttention.

Random tokens are fine here: memory and speed do not depend on token values.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import itertools
import json
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import torch

from hoardwyrm.model import PRESETS, Model, ModelConfig, buildMasks

GIB = 1024**3


def makeOptimizer(params, kind: str):
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=1e-4, fused=True)
    try:
        import bitsandbytes as bnb
    except ImportError:
        raise SystemExit("bitsandbytes is not installed: pip install bitsandbytes, or pass --optimizer adamw")
    return bnb.optim.AdamW8bit(params, lr=1e-4)


def freezeCore(model: Model) -> None:
    for name, param in model.named_parameters():
        param.requires_grad = ".experts." in name


def trainStep(model, optimizer, tokens, masks, expert: int = 0) -> None:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(tokens[:, :-1], tokens[:, 1:], masks, expert)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def timeSteps(model, optimizer, seqLen: int, steps: int, device: torch.device) -> float:
    masks = buildMasks(seqLen, model.cfg.window, device)
    tokens = torch.randint(0, model.cfg.vocabSize, (1, seqLen + 1), device=device)
    resident = max(1, model.cfg.residentExperts)
    for expert in range(resident):  # warmup: compilation, allocator, optimizer state for every resident expert
        trainStep(model, optimizer, tokens, masks, expert)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(steps):
        trainStep(model, optimizer, tokens, masks, step % resident)
    torch.cuda.synchronize()
    return time.perf_counter() - start


def blockAddresses(segment: dict):
    offsets = itertools.accumulate((block["size"] for block in segment["blocks"]), initial=0)
    return zip(offsets, segment["blocks"])


def applyEvent(live: dict, event: dict) -> int:
    """Apply one allocator event to the live set; returns the change in allocated bytes."""
    if event["action"] == "alloc":
        live[event["addr"]] = (event["size"], event.get("frames"))
        return event["size"]
    if event["action"] == "free_requested":
        return -live.pop(event["addr"], (0, None))[0]
    return 0


def liveAt(base: dict, events: list, stop: int) -> tuple[dict, int]:
    """Replay allocator events up to index stop; returns the live blocks and the index of the peak."""
    live = {addr: (size, None) for addr, size in base.items()}
    total = sum(base.values())
    peak, peakIndex = total, -1
    for index, event in enumerate(events[:stop]):
        total += applyEvent(live, event)
        peak, peakIndex = (total, index) if total > peak else (peak, peakIndex)
    return live, peakIndex


def describeFrames(frames) -> str:
    if not frames:
        return "allocated before the step (weights, optimizer state)"
    ours = next((f for f in frames if any(name in f["filename"] for name in ("memory-probe", "hoardwyrm/model"))), None)
    inner = frames[0]
    where = f"{inner['name']} ({Path(inner['filename']).name}:{inner['line']})"
    return where + (f"  <- {Path(ours['filename']).name}:{ours['line']} {ours['name']}" if ours else "")


def reportPeak(model, optimizer, seqLen: int, device: torch.device, top: int = 15) -> None:
    """Record allocator events for one step and list what is live at the allocation peak."""
    masks = buildMasks(seqLen, model.cfg.window, device)
    tokens = torch.randint(0, model.cfg.vocabSize, (1, seqLen + 1), device=device)
    trainStep(model, optimizer, tokens, masks)  # warmup
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    segments = torch.cuda.memory._snapshot()["segments"]
    base = {seg["address"] + off: block["size"] for seg in segments for off, block in blockAddresses(seg) if block["state"] == "active_allocated"}
    torch.cuda.memory._record_memory_history(enabled="all", context="all", stacks="python", max_entries=4_000_000)
    trainStep(model, optimizer, tokens, masks)
    torch.cuda.synchronize()
    events = torch.cuda.memory._snapshot()["device_traces"][0]
    torch.cuda.memory._record_memory_history(enabled=None)
    _, peakIndex = liveAt(base, events, len(events))
    live, _ = liveAt(base, events, peakIndex + 1)
    groups: dict = {}
    for size, frames in live.values():
        key = describeFrames(frames)
        groups[key] = groups.get(key, (0, 0))[0] + size, groups.get(key, (0, 0))[1] + 1
    total = sum(size for size, _ in live.values())
    print(f"\nLive at the allocation peak: {total / GIB:.2f} GiB in {len(live)} blocks (event {peakIndex} of {len(events)})")
    for key, (size, count) in sorted(groups.items(), key=lambda item: -item[1][0])[:top]:
        print(f"  {size / GIB:6.2f} GiB  x{count:<4} {key}")


def probeLength(model, optimizer, seqLen: int, steps: int, device: torch.device) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    oom = False
    try:
        elapsed = timeSteps(model, optimizer, seqLen, steps, device)
    except torch.cuda.OutOfMemoryError:
        oom = True
    if oom:
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        return {"seqLen": seqLen, "status": "oom"}
    tokensPerSecond = seqLen * steps / elapsed
    return {
        "seqLen": seqLen,
        "status": "ok",
        "peakAllocatedGiB": torch.cuda.max_memory_allocated() / GIB,
        "peakReservedGiB": torch.cuda.max_memory_reserved() / GIB,
        "stepSeconds": elapsed / steps,
        "tokensPerSecond": tokensPerSecond,
        "hoursPerBillionTokens": 1e9 / tokensPerSecond / 3600,
    }


def formatRow(result: dict) -> str:
    if result["status"] != "ok":
        return f"{result['seqLen']:>8}  {result['status'].upper()}"
    return (
        f"{result['seqLen']:>8}  ok     {result['peakAllocatedGiB']:>9.2f}  {result['peakReservedGiB']:>9.2f}  "
        f"{result['stepSeconds']:>8.2f}  {result['tokensPerSecond']:>9.0f}  {result['hoursPerBillionTokens']:>10.1f}"
    )


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=PRESETS, default="base")
    parser.add_argument("--seq-lens", dest="seqLens", type=int, nargs="+", default=[4096, 16384, 32768, 65536, 131072])
    parser.add_argument("--steps", type=int, default=3, help="timed steps per length, after one warmup step")
    parser.add_argument("--optimizer", choices=["adamw8bit", "adamw"], default="adamw8bit")
    parser.add_argument("--window", type=int, default=ModelConfig.window)
    parser.add_argument("--global-every", dest="globalEvery", type=int, default=ModelConfig.globalEvery)
    parser.add_argument("--layers", dest="nLayers", type=int, default=ModelConfig.nLayers)
    parser.add_argument("--vocab-size", dest="vocabSize", type=int, default=ModelConfig.vocabSize)
    parser.add_argument("--mlp-chunk", dest="mlpChunk", type=int, default=ModelConfig.mlpChunk)
    parser.add_argument("--loss-chunk", dest="lossChunk", type=int, default=ModelConfig.lossChunk)
    parser.add_argument("--ffn-hidden", dest="ffnHidden", type=int, default=None, help="shared MLP width (default: from preset)")
    parser.add_argument("--experts", dest="nExperts", type=int, default=0, help="languages in the full mixture (0 = dense model)")
    parser.add_argument("--expert-ffn", dest="expertFfn", type=int, default=ModelConfig.expertFfn, help="MLP width of each language expert")
    parser.add_argument("--resident-experts", dest="residentExperts", type=int, default=1, help="experts kept on the GPU; 1 = load only the language in use")
    parser.add_argument("--freeze-core", dest="freezeCore", action="store_true", help="train only the experts (per-language expert training)")
    parser.add_argument("--freeze-embeddings", dest="freezeEmbeddings", action="store_true", help="freeze the tied embedding (saves its grads and optimizer state)")
    parser.add_argument("--offload-activations", dest="offloadActivations", action="store_true", help="keep checkpointed layer inputs in pinned CPU RAM")
    parser.add_argument("--peak-report", dest="peakReport", action="store_true", help="record one step and list what is live at the allocation peak (first --seq-lens value only; use --layers 4 for a quick run)")
    parser.add_argument("--no-checkpointing", dest="noCheckpointing", action="store_true", help="disable gradient checkpointing (for comparison)")
    parser.add_argument("--adapter-rank", dest="adapterRank", type=int, default=0, help="attention adapters in each expert (needs --experts)")
    parser.add_argument("--mtp-heads", dest="mtpHeads", type=int, default=0, help="extra future-token heads")
    parser.add_argument("--compile-blocks", dest="compileBlocks", action="store_true", help="torch.compile every block")
    parser.add_argument("--output", type=Path, default=None, help="JSON results path (default: results/probe-<timestamp>.json)")
    return parser.parse_args()


def buildConfig(args: argparse.Namespace) -> ModelConfig:
    base = ModelConfig(**PRESETS[args.preset])
    if args.residentExperts > args.nExperts > 0:
        raise SystemExit("--resident-experts cannot exceed --experts")
    if args.freezeCore and not args.nExperts:
        raise SystemExit("--freeze-core needs --experts")
    return replace(
        base,
        ffnHidden=args.ffnHidden or base.ffnHidden,
        nExperts=args.nExperts,
        expertFfn=args.expertFfn,
        residentExperts=args.residentExperts if args.nExperts else 0,
        freezeCore=args.freezeCore,
        offloadActivations=args.offloadActivations,
        freezeEmbeddings=args.freezeEmbeddings,
        window=args.window,
        globalEvery=args.globalEvery,
        nLayers=args.nLayers,
        vocabSize=args.vocabSize,
        mlpChunk=args.mlpChunk,
        lossChunk=args.lossChunk,
        checkpointing=not args.noCheckpointing,
        adapterRank=args.adapterRank,
        mtpHeads=args.mtpHeads,
        compileBlocks=args.compileBlocks,
    )


def printExpertSummary(model: Model, cfg: ModelConfig, resident: int, trainable: int) -> None:
    perExpert = sum(p.numel() for p in model.blocks[0].experts[0].parameters()) * cfg.nLayers
    full = resident + (cfg.nExperts - cfg.residentExperts) * perExpert
    perLanguage = resident - (cfg.residentExperts - 1) * perExpert
    print(f"Experts  {cfg.nExperts} total, {cfg.residentExperts} resident, {perExpert / 1e6:.1f}M params each, expert ffn={cfg.expertFfn}, shared ffn={cfg.ffnHidden}")
    print(f"         full mixture {full / 1e6:.0f}M (disk), active per language {perLanguage / 1e6:.0f}M, resident {resident / 1e6:.0f}M, trainable {trainable / 1e6:.0f}M")


def measureExpertSwap(model: Model, device: torch.device) -> float:
    """Seconds to move every resident expert to CPU RAM and back (the cost of switching language)."""
    experts = [expert for block in model.blocks for expert in block.experts]
    torch.cuda.synchronize()
    start = time.perf_counter()
    for expert in experts:
        expert.to("cpu")
    for expert in experts:
        expert.to(device)
    torch.cuda.synchronize()
    return time.perf_counter() - start


def main() -> None:
    args = parseArgs()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    if any(seqLen % 128 for seqLen in args.seqLens):
        raise SystemExit("--seq-lens must be multiples of 128 (FlexAttention block size)")

    device = torch.device("cuda")
    cfg = buildConfig(args)
    model = Model(cfg).to(device)
    if cfg.freezeCore:
        freezeCore(model)
    model.embed.weight.requires_grad &= not cfg.freezeEmbeddings
    optimizer = makeOptimizer([p for p in model.parameters() if p.requires_grad], args.optimizer)
    props = torch.cuda.get_device_properties(device)
    paramCount = sum(p.numel() for p in model.parameters())
    trainableCount = sum(p.numel() for p in model.parameters() if p.requires_grad)
    globalLayers = sum(block.isGlobal for block in model.blocks)

    print(f"GPU      {props.name}, {props.total_memory / GIB:.1f} GiB, torch {torch.__version__}")
    print(f"Model    {paramCount / 1e6:.0f}M params, {cfg.nLayers} layers ({globalLayers} global), d={cfg.dModel}, window={cfg.window}")
    if cfg.nExperts:
        printExpertSummary(model, cfg, paramCount, trainableCount)
    print(f"Setup    optimizer={args.optimizer}, checkpointing={cfg.checkpointing}, steps={args.steps}\n")
    print(f"{'seqLen':>8}  status  peakAlloc  peakReserv  step (s)    tok/s     h/1B tok")

    if args.peakReport:
        reportPeak(model, optimizer, args.seqLens[0], device)
        return

    results = []
    for seqLen in args.seqLens:
        result = probeLength(model, optimizer, seqLen, args.steps, device)
        results.append(result)
        print(formatRow(result), flush=True)
        if result["status"] != "ok":
            break

    if cfg.residentExperts:
        print(f"\nExpert swap (all resident experts, GPU -> RAM -> GPU, weights only): {measureExpertSwap(model, device):.2f}s")
    output = args.output or Path("results") / f"probe-{datetime.now():%Y%m%d-%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"gpu": props.name, "config": asdict(cfg), "params": paramCount, "trainableParams": trainableCount, "results": results}, indent=2))
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
