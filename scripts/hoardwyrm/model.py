"""The Hoardwyrm architecture: GQA, QK-norm, SwiGLU, hybrid sliding-window / global attention, tied embeddings.

Shared by scripts/memory-probe.py, scripts/train.py and scripts/eval.py. Memory techniques that must stay: bf16 residual stream, per-layer
gradient checkpointing (optionally offloaded to CPU), chunked MLP, chunked cross-entropy, FlexAttention block masks.
"""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.utils.checkpoint import checkpoint

torch._dynamo.config.cache_size_limit = 64
compiledFlexAttention = torch.compile(flex_attention)


@dataclass(frozen=True)
class ModelConfig:
    vocabSize: int = 32768
    dModel: int = 768
    nLayers: int = 12
    nHeads: int = 12
    nKvHeads: int = 2
    ffnHidden: int = 2048
    window: int = 4096
    globalEvery: int = 4
    ropeBase: float = 1_000_000.0
    mlpChunk: int = 8192
    lossChunk: int = 2048
    checkpointing: bool = True
    nExperts: int = 0  # total language experts in the full mixture (0 = dense model)
    expertFfn: int = 512
    residentExperts: int = 0  # experts instantiated on the GPU (1 = only the language in use)
    freezeCore: bool = False  # train only the experts (per-language expert training)
    freezeEmbeddings: bool = False  # no grads or optimizer state for the tied embedding
    offloadActivations: bool = False  # keep checkpointed layer inputs in pinned CPU RAM
    adapterRank: int = 0  # low-rank attention adapters inside each expert, swapped with it (0 = none)
    mtpHeads: int = 0  # training-only heads that also predict the 2nd, 3rd, ... next token (0 = none)
    mtpWeight: float = 0.2  # weight of their mean loss
    compileBlocks: bool = False  # torch.compile every block

    @property
    def headDim(self) -> int:
        return self.dModel // self.nHeads


PRESETS = {
    "tiny": {"dModel": 128, "nHeads": 4, "nKvHeads": 2, "ffnHidden": 256, "nLayers": 4},  # smoke tests only
    "small": {"dModel": 512, "nHeads": 8, "nKvHeads": 2, "ffnHidden": 1536},
    "base": {},
    "large": {"dModel": 1024, "nHeads": 16, "nKvHeads": 4, "ffnHidden": 2816},
    # a 1B core (1,140M resident with one expert of ffn 704): the middle ground between large and xl; not trained, only probed
    "xl1": {"dModel": 2048, "nHeads": 32, "nKvHeads": 8, "ffnHidden": 4864, "nLayers": 24},
    # the 3B core's placeholder shape (docs/probe-local-half.md): only for rented GPUs with --shard-model, never trained
    "xl": {"dModel": 2560, "nHeads": 40, "nKvHeads": 8, "ffnHidden": 8192, "nLayers": 36},
}


def buildRope(seqLen: int, headDim: int, base: float, device: torch.device):
    invFreq = 1.0 / base ** (torch.arange(0, headDim, 2, device=device).float() / headDim)
    freqs = torch.outer(torch.arange(seqLen, device=device).float(), invFreq)
    return freqs.cos(), freqs.sin()


def applyRope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


def rmsNormMath(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm with fp32 accumulation inside but a bf16 output (autocast would return fp32)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * weight.to(x.dtype)


# Compiled so the fp32 and RoPE intermediates are fused away instead of saved for backward.
rmsNorm = torch.compile(rmsNormMath)


@torch.compile
def normRope(x, weight, eps, cos, sin):
    return applyRope(rmsNormMath(x, weight, eps), cos, sin)


class FusedRmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return rmsNorm(x, self.weight, self.eps)


def chunked(fn, x: torch.Tensor, size: int) -> torch.Tensor:
    """Apply a per-token function in sequence chunks, recomputing each in backward (with gradients off, chunking only bounds the intermediates)."""
    if x.shape[1] <= size:
        return fn(x)
    run = (lambda chunk: checkpoint(fn, chunk, use_reentrant=False)) if torch.is_grad_enabled() else fn  # no recompute without gradients
    return torch.cat([run(chunk) for chunk in x.split(size, dim=1)], dim=1)


def buildMasks(seqLen: int, window: int, device: torch.device) -> dict:
    """Block masks keyed by isGlobal. _compile=True avoids materialising seqLen^2."""

    def causal(b, h, q, kv):
        return q >= kv

    def sliding(b, h, q, kv):
        return (q >= kv) & (q - kv < window)

    return {
        isGlobal: create_block_mask(mask, None, None, seqLen, seqLen, device=device, _compile=True)
        for isGlobal, mask in ((True, causal), (False, sliding))
    }


class OffloadedCheckpoint(torch.autograd.Function):
    """Gradient checkpointing whose saved layer input lives in pinned CPU RAM, not VRAM.

    Everything runs on the current CUDA stream, so the copies are ordered with compute
    and need no extra synchronisation. The backward recomputes the layer from the CPU copy.
    `hold()` is a context manager entered around the layer's forward and around its whole backward (recompute and gradient),
    for weights that are only on the GPU while the layer runs (`Block.coreResident`, hoardwyrm/quant.py).
    """

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, fn, x, hold):
        ctx.fn = fn
        ctx.hold = hold
        ctx.saved = torch.empty(x.shape, dtype=x.dtype, device="cpu", pin_memory=True)
        ctx.saved.copy_(x, non_blocking=True)
        with torch.no_grad(), hold():
            return fn(x)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad):
        x = ctx.saved.to(grad.device, non_blocking=True).requires_grad_(True)
        with ctx.hold():
            with torch.enable_grad():
                out = ctx.fn(x)
            torch.autograd.backward(out, grad)
        return None, x.grad, None


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.q = nn.Linear(cfg.dModel, cfg.nHeads * cfg.headDim, bias=False)
        self.kv = nn.Linear(cfg.dModel, 2 * cfg.nKvHeads * cfg.headDim, bias=False)
        self.o = nn.Linear(cfg.nHeads * cfg.headDim, cfg.dModel, bias=False)
        self.qNorm = FusedRmsNorm(cfg.headDim)
        self.kNorm = FusedRmsNorm(cfg.headDim)

    def project(self, x, cos, sin, adapter=None):
        """Queries (batch, heads, positions, headDim) and keys and values (batch, kvHeads, positions, headDim), keys and queries with RoPE."""
        cfg = self.cfg
        b, t, _ = x.shape
        queries = self.q(x) if adapter is None else self.q(x) + adapter.qUp(adapter.qDown(x))
        q = queries.view(b, t, cfg.nHeads, cfg.headDim).transpose(1, 2)
        k, v = self.kv(x).view(b, t, 2, cfg.nKvHeads, cfg.headDim).unbind(2)
        q = normRope(q, self.qNorm.weight, self.qNorm.eps, cos, sin)
        k = normRope(k.transpose(1, 2), self.kNorm.weight, self.kNorm.eps, cos, sin)
        return q, k, v.transpose(1, 2)

    def finish(self, out, adapter=None):
        """The attention output (batch, heads, positions, headDim) back to the residual stream's width."""
        b, _, t, _ = out.shape
        merged = out.transpose(1, 2).reshape(b, t, -1)
        return self.o(merged) if adapter is None else self.o(merged) + adapter.oUp(adapter.oDown(merged))

    def forward(self, x, cos, sin, blockMask, adapter=None):
        q, k, v = self.project(x, cos, sin, adapter)
        return self.finish(compiledFlexAttention(q, k, v, block_mask=blockMask, enable_gqa=True), adapter)


class SwiGlu(nn.Module):
    def __init__(self, dModel: int, hidden: int):
        super().__init__()
        self.gateUp = nn.Linear(dModel, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dModel, bias=False)

    def forward(self, x):
        gate, up = self.gateUp(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Expert(SwiGlu):
    """A language expert: its MLP and, with adapterRank, low-rank corrections to the shared attention projections."""

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg.dModel, cfg.expertFfn)
        if not cfg.adapterRank:
            return
        width = cfg.nHeads * cfg.headDim
        self.qDown = nn.Linear(cfg.dModel, cfg.adapterRank, bias=False)
        self.qUp = nn.Linear(cfg.adapterRank, width, bias=False)
        self.oDown = nn.Linear(width, cfg.adapterRank, bias=False)
        self.oUp = nn.Linear(cfg.adapterRank, cfg.dModel, bias=False)
        nn.init.zeros_(self.qUp.weight)  # an untrained adapter changes nothing
        nn.init.zeros_(self.oUp.weight)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, isGlobal: bool):
        super().__init__()
        self.cfg = cfg
        self.isGlobal = isGlobal
        self.attnNorm = FusedRmsNorm(cfg.dModel)
        self.mlpNorm = FusedRmsNorm(cfg.dModel)
        self.attn = Attention(cfg)
        self.mlp = SwiGlu(cfg.dModel, cfg.ffnHidden)
        self.experts = nn.ModuleList(Expert(cfg) for _ in range(cfg.residentExperts))
        self.coreResident = nullcontext  # replaced by CoreStreamer.resident when the frozen core is streamed from CPU RAM

    def ffn(self, x, expert: int):
        """Shared MLP plus the statically routed language expert (if any are resident)."""
        h = self.mlpNorm(x)
        if not self.experts:
            return self.mlp(h)
        return self.mlp(h) + self.experts[expert](h)

    def forward(self, x, cos, sin, blockMask, expert):
        return self.run(x, cos, sin, expert, lambda q, k, v: compiledFlexAttention(q, k, v, block_mask=blockMask, enable_gqa=True))

    def run(self, x, cos, sin, expert, attend):
        """The block with the attention step given as attend(q, k, v): training and evals use FlexAttention over the whole text,
        cached decoding (hoardwyrm/decode.py) attends over the keys and values it has stored."""
        adapter = self.experts[expert] if self.cfg.adapterRank and self.experts else None
        q, k, v = self.attn.project(self.attnNorm(x), cos, sin, adapter)
        x = x + self.attn.finish(attend(q, k, v), adapter)
        return x + chunked(lambda h: self.ffn(h, expert), x, self.cfg.mlpChunk)


def lossChunk(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(F.linear(hidden, weight).float(), targets, reduction="sum")


def mtpChunk(head: nn.Module, hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return lossChunk(head(hidden), weight, targets)


class Model(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocabSize, cfg.dModel)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(
            Block(cfg, isGlobal=(i + 1) % cfg.globalEvery == 0) for i in range(cfg.nLayers)
        )
        self.norm = FusedRmsNorm(cfg.dModel)
        self.mtp = nn.ModuleList(nn.Linear(cfg.dModel, cfg.dModel, bias=False) for _ in range(cfg.mtpHeads))
        if cfg.compileBlocks:
            for block in self.blocks:
                block.compile()

    def runBlock(self, block, x, cos, sin, masks, expert):
        mask = masks[block.isGlobal]
        fn = lambda h: block(h, cos, sin, mask, expert)
        if self.cfg.offloadActivations:
            return OffloadedCheckpoint.apply(fn, x, block.coreResident)
        if not self.cfg.checkpointing:
            return fn(x)
        return checkpoint(fn, x, use_reentrant=False)

    residualDtype = torch.bfloat16  # float32 for passes without autocast (scripts/score-data.py)

    def encode(self, ids, masks, expert=0):
        """Normalised hidden states (batch, positions, dModel)."""
        cfg = self.cfg
        cos, sin = buildRope(ids.shape[1], cfg.headDim, cfg.ropeBase, ids.device)
        x = self.embed(ids).to(self.residualDtype)  # bf16 residual stream halves checkpointed activations
        if self.cfg.offloadActivations and not x.requires_grad:
            x.requires_grad_(True)  # custom Function needs a grad-requiring input (frozen embeddings)
        for block in self.blocks:
            x = self.runBlock(block, x, cos, sin, masks, expert)
        return self.norm(x)

    def forward(self, ids, targets, masks, expert=0):
        cfg = self.cfg
        hidden = self.encode(ids, masks, expert).reshape(-1, cfg.dModel)
        flatTargets = targets.reshape(-1)
        parts = [
            checkpoint(lossChunk, h, self.embed.weight, t, use_reentrant=False)
            for h, t in zip(hidden.split(cfg.lossChunk), flatTargets.split(cfg.lossChunk))
        ]
        self.chunkSums = [part.detach() for part in parts]  # summed loss per lossChunk positions, for logging by position
        loss = sum(parts) / flatTargets.numel()
        if not (self.training and cfg.mtpHeads):
            return loss
        auxiliary = cfg.mtpWeight * self.mtpLoss(hidden, targets)
        self.auxLoss = auxiliary.detach()
        return loss + auxiliary

    def mtpLoss(self, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Mean over the extra heads of the loss for the token `offset` places after the usual target."""

        def headLoss(offset: int, head: nn.Module) -> torch.Tensor:
            shifted = F.pad(targets[:, offset:], (0, offset), value=-100).reshape(-1)
            parts = [
                checkpoint(mtpChunk, head, h, self.embed.weight, t, use_reentrant=False)
                for h, t in zip(hidden.split(self.cfg.lossChunk), shifted.split(self.cfg.lossChunk))
            ]
            return sum(parts) / (shifted != -100).sum()

        return sum(headLoss(offset, head) for offset, head in enumerate(self.mtp, 1)) / len(self.mtp)
