#!/usr/bin/env python3
"""Score candidate documents by how much a step towards a target set lowers the model's loss on them (docs/data-score.md).

  python scripts/score-data.py score --checkpoint checkpoints/step-1000.pt --candidates data/new/shards --out results/scores/new.jsonl
  python scripts/score-data.py compare results/scores/a.jsonl results/scores/b.jsonl

For each language: the gradient of the loss on --target-windows target windows gives a probe copy of the weights, one step of
--step times the weight norm downhill. score = loss(original) - loss(probe), mean nats per token of the document. To first
order that is the dot product of the document's gradient with the target's, so positive means "pulls the same way".
It is an estimate, tied to this checkpoint and this target, and it has not been shown to predict what training does.

The default target is the train documents of starred repositories with tests, so the eval split stays unused. The forward
passes are float32: under bf16 autocast a small weight step is lost to rounding.

The run resumes: documents already in --out are skipped. <out>.meta.json keeps the settings, and other settings are refused.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hoardwyrm.generate import loadForInference, useLanguage
from hoardwyrm.loader import POOLS, LanguageStream
from hoardwyrm.model import Model, buildMasks
from hoardwyrm.vocab import remapWindows

ROOT = Path(__file__).resolve().parent.parent
IGNORE = -100
GROUP = 64  # documents scored between two writes to --out
ALL = "all"


def documentIds(directory: Path, limit: int | None, seed: int) -> list[tuple[Path, int]]:
    """(shard, document number) of every train document, or `limit` of them drawn the same way on every run."""
    documents = [
        (path, number)
        for path in sorted(directory.glob("train-*.bin"))
        for number in range(len(np.load(path.with_suffix(".idx.npy"))) - 1)
    ]
    if limit is None or limit >= len(documents):
        return documents
    chosen = np.random.default_rng(seed).choice(len(documents), limit, replace=False)
    return [documents[index] for index in sorted(chosen)]


def documentKey(path: Path, number: int) -> str:
    return f"{path.parent.name}/{path.stem}:{number}"


def readDocument(path: Path, number: int) -> np.ndarray:
    start, end = np.load(path.with_suffix(".idx.npy"), mmap_mode="r")[number : number + 2]
    return np.memmap(path, dtype=np.uint16, mode="r")[start:end].astype(np.int64)


def pieces(tokens: np.ndarray, seqLen: int) -> list[np.ndarray]:
    """A document cut into windows of seqLen predictions; neighbours share one token, so each is predicted once."""
    return [tokens[start : start + seqLen + 1] for start in range(0, len(tokens) - 1, seqLen)]


def paddedBatch(rows: list[np.ndarray], seqLen: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Inputs and targets. Attention is causal, so padding on the right changes nothing before it."""
    ids = np.zeros((len(rows), seqLen), dtype=np.int64)
    targets = np.full((len(rows), seqLen), IGNORE, dtype=np.int64)
    for row, tokens in enumerate(rows):
        ids[row, : len(tokens) - 1] = tokens[:-1]
        targets[row, : len(tokens) - 1] = tokens[1:]
    return torch.from_numpy(ids).to(device), torch.from_numpy(targets).to(device)


@torch.no_grad()
def lossSums(model: Model, ids: torch.Tensor, targets: torch.Tensor, masks: dict) -> torch.Tensor:
    """Summed cross-entropy of each row, the logits taken a chunk of positions at a time."""
    hidden = model.encode(ids, masks).flatten(0, 1)
    size = model.cfg.lossChunk
    losses = torch.cat([
        F.cross_entropy(F.linear(part, model.embed.weight).float(), wanted, reduction="none", ignore_index=IGNORE)
        for part, wanted in zip(hidden.split(size), targets.flatten().split(size))
    ])
    return losses.view_as(targets).double().sum(dim=1)


def targetGradient(model: Model, windows: list[np.ndarray], seqLen: int, masks: dict, device: torch.device) -> tuple[list[torch.Tensor], float]:
    """The gradient of the mean loss over the target windows, and that loss."""
    model.zero_grad(set_to_none=True)
    total = 0.0
    for window in windows:
        ids, targets = paddedBatch([window], seqLen, device)
        loss = model(ids, targets, masks) / len(windows)
        loss.backward()
        total += loss.item()
    gradient = [torch.zeros_like(p) if p.grad is None else p.grad for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    return gradient, total


def probeWeights(model: Model, gradient: list[torch.Tensor], step: float) -> list[torch.Tensor]:
    """The weights moved downhill along the gradient by `step` times their own norm."""
    weightNorm = torch.stack([p.detach().norm() for p in model.parameters()]).norm()
    gradientNorm = torch.stack([g.norm() for g in gradient]).norm()
    scale = float(step * weightNorm / gradientNorm)
    return [p.detach() - scale * g for p, g in zip(model.parameters(), gradient)]


def useWeights(model: Model, weights: list[torch.Tensor]) -> None:
    """Point every parameter at these tensors; nothing is copied."""
    for parameter, tensor in zip(model.parameters(), weights):
        parameter.data = tensor


def scoreDocuments(model: Model, documents: list[np.ndarray], original: list[torch.Tensor], probe: list[torch.Tensor],
                   seqLen: int, batch: int, masks: dict, device: torch.device) -> list[dict]:
    """One {"loss", "score", "tokens"} per document, the model left with its original weights."""
    rows = [(index, piece) for index, tokens in enumerate(documents) for piece in pieces(tokens, seqLen)]
    sums = np.zeros((2, len(documents)))
    for start in range(0, len(rows), batch):
        part = rows[start : start + batch]
        owners = [index for index, _ in part]
        ids, targets = paddedBatch([piece for _, piece in part], seqLen, device)
        for side, weights in enumerate((original, probe)):
            useWeights(model, weights)
            np.add.at(sums[side], owners, lossSums(model, ids, targets, masks).cpu().numpy())
    useWeights(model, original)
    counts = [len(tokens) - 1 for tokens in documents]
    return [
        {"loss": float(base / count), "score": float((base - moved) / count), "tokens": count}
        for base, moved, count in zip(*sums, counts)
    ]


def targetWindows(args: argparse.Namespace, language: str, saved: dict) -> list[np.ndarray]:
    pool = None if args.targetPool == ALL else args.targetPool
    stream = LanguageStream(args.target / language, "train", args.seqLen, pool=pool)
    rng = np.random.default_rng([args.targetSeed, *language.encode()])
    windows = [stream.window(int(rng.integers(0, stream.size)), rng) for _ in range(args.targetWindows)]
    return remapWindows(windows, saved)[0] if "vocab" in saved else windows


def scoredKeys(path: Path) -> set[str]:
    """The documents already in the output. A line cut off by an interrupted write is removed."""
    if not path.exists():
        return set()
    text = path.read_text()
    whole = text[: text.rfind("\n") + 1]
    if whole != text:
        path.write_text(whole)
    return {json.loads(line)["id"] for line in whole.splitlines()}


def scoreLanguage(model: Model, saved: dict, language: str, done: set[str], masks: dict, args: argparse.Namespace, device: torch.device) -> None:
    documents = documentIds(args.candidates / language, args.limit, args.seed)
    todo = [(path, number) for path, number in documents if documentKey(path, number) not in done]
    if not todo:
        return print(f"{language}: all {len(documents):,} documents already scored")
    useLanguage(model, saved, language)
    original = [p.detach().clone() for p in model.parameters()]
    useWeights(model, original)
    windows = targetWindows(args, language, saved)
    gradient, before = targetGradient(model, windows, args.seqLen, masks, device)
    probe = probeWeights(model, gradient, args.step)
    del gradient
    rows = scoreDocuments(model, windows, original, probe, args.seqLen, args.batch, masks, device)
    after = float(np.mean([row["loss"] - row["score"] for row in rows]))
    print(f"{language}: target loss {before:.4f}, after the probe step {after:.4f}; {len(todo):,} of {len(documents):,} documents to score")
    if after >= before:
        raise SystemExit(f"{language}: the probe step did not lower the target loss, so scores would mean nothing: lower --step")
    scoreGroups(model, saved, todo, original, probe, masks, args, device)


def scoreGroups(model: Model, saved: dict, todo: list[tuple[Path, int]], original: list[torch.Tensor], probe: list[torch.Tensor],
                masks: dict, args: argparse.Namespace, device: torch.device) -> None:
    for start in range(0, len(todo), GROUP):
        group = [(documentKey(path, number), readDocument(path, number)) for path, number in todo[start : start + GROUP]]
        group = [(key, tokens) for key, tokens in group if len(tokens) > 1]
        documents = [tokens for _, tokens in group]
        if "vocab" in saved and documents:
            documents = remapWindows(documents, saved)[0]
        results = scoreDocuments(model, documents, original, probe, args.seqLen, args.batch, masks, device)
        with args.out.open("a") as out:
            out.write("".join(json.dumps({"id": key, **result}) + "\n" for (key, _), result in zip(group, results)))
        print(f"  {min(start + GROUP, len(todo)):,}/{len(todo):,}", end="\r", flush=True)
    print()


def checkSettings(args: argparse.Namespace) -> None:
    """Scores of different settings are not comparable, so one output file holds one set of them."""
    names = ("checkpoint", "candidates", "target", "targetPool", "targetWindows", "targetSeed", "seqLen", "step", "limit", "seed")
    settings = {name: str(getattr(args, name)) for name in names}
    meta = args.out.with_name(f"{args.out.name}.meta.json")
    if meta.exists() and json.loads(meta.read_text()) != settings:
        raise SystemExit(f"{args.out} was made with other settings ({meta}): choose another --out")
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(settings, indent=2))


def runScore(args: argparse.Namespace) -> None:
    if args.seqLen % 128:
        raise SystemExit("--seq-len must be a multiple of 128 (FlexAttention block size)")
    device = torch.device(args.device)
    checkSettings(args)
    model, saved = loadForInference(args.checkpoint)
    model.to(device).eval()
    model.residualDtype = torch.float32
    masks = buildMasks(args.seqLen, model.cfg.window, device)
    done = scoredKeys(args.out)
    for language in args.languages or sorted(path.name for path in args.candidates.iterdir() if path.is_dir()):
        scoreLanguage(model, saved, language, done, masks, args, device)
    if device.type == "cuda":
        print(f"peak GPU memory reserved: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")


def ranks(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(values)).astype(np.float64)


def agreement(first: dict[str, float], second: dict[str, float]) -> dict[str, float]:
    """How alike two scorings of the same documents are: rank correlation, shared top fifth and matching signs."""
    keys = sorted(first.keys() & second.keys())
    if len(keys) < 5:
        raise SystemExit(f"{len(keys)} documents in both files: too few to compare")
    left, right = (np.array([scores[key] for key in keys]) for scores in (first, second))
    top = len(keys) // 5
    shared = set(np.argsort(left)[-top:]) & set(np.argsort(right)[-top:])
    return {
        "documents": len(keys),
        "rankCorrelation": float(np.corrcoef(ranks(left), ranks(right))[0, 1]),
        "topFifthShared": len(shared) / top,
        "sameSign": float(np.mean((left > 0) == (right > 0))),
    }


def readScores(path: Path) -> dict[str, float]:
    return {row["id"]: row["score"] for row in map(json.loads, path.read_text().splitlines())}


def runCompare(args: argparse.Namespace) -> None:
    for name, value in agreement(readScores(args.first), readScores(args.second)).items():
        print(f"{name:<18}{value:,.3f}" if isinstance(value, float) else f"{name:<18}{value:,}")


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score")
    score.set_defaults(run=runScore)
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--candidates", type=Path, default=ROOT / "data" / "shards")
    score.add_argument("--target", type=Path, default=ROOT / "data" / "shards")
    score.add_argument("--target-pool", dest="targetPool", choices=[ALL, *POOLS], default="quality")
    score.add_argument("--target-windows", dest="targetWindows", type=int, default=64)
    score.add_argument("--target-seed", dest="targetSeed", type=int, default=0)
    score.add_argument("--languages", nargs="+", default=None, help="default: every folder of --candidates")
    score.add_argument("--seq-len", dest="seqLen", type=int, default=2048)
    score.add_argument("--step", type=float, default=1e-5, help="probe step as a share of the weight norm; the run stops if the target loss does not go down")
    score.add_argument("--batch", type=int, default=4)
    score.add_argument("--limit", type=int, default=None, help="documents per language (default: all)")
    score.add_argument("--seed", type=int, default=0, help="which documents --limit draws")
    score.add_argument("--device", default="cuda")
    score.add_argument("--out", type=Path, required=True)
    compare = commands.add_parser("compare")
    compare.set_defaults(run=runCompare)
    compare.add_argument("first", type=Path)
    compare.add_argument("second", type=Path)
    return parser.parse_args(argv)


def main() -> None:
    args = parseArgs()
    args.run(args)


if __name__ == "__main__":
    main()
