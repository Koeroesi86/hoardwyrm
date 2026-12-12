"""Decoding with a key/value cache: the prompt is run once, then every new token costs one position instead of the whole buffer.

The model's own blocks do the work (Block.run with a different attention step), so the weights, norms, RoPE and the language expert
are the ones training uses. Global layers keep the keys and values of every position; sliding-window layers keep a ring of the last
`window` (the order inside the ring does not matter: RoPE is already applied and attention is a sum over keys). Memory is
2 x kvHeads x headDim x 2 bytes per position and global layer, and the same for `window` positions of every sliding layer: for `large`
(4 kv heads, head dim 64, 12 layers, 3 global) about 0.4 GiB at 131072 positions (arithmetic, not measured).

A prompt longer than PREFILL_CHUNK is run through the layers PREFILL_CHUNK positions at a time, each chunk attending to the cache, so the
prompt pass's memory is bounded by the chunk instead of the prompt (the whole-prompt pass needs several seqLen x dModel tensors per layer).
"""

import math
from collections.abc import Callable
from functools import lru_cache

import torch
import torch.nn.functional as F

from torch.nn.attention.flex_attention import create_block_mask

from hoardwyrm.model import Model, ModelConfig, buildMasks, buildRope, compiledFlexAttention

BUCKET = 1024  # prompts are padded to a multiple of this, so few distinct mask sizes are built (padding after the prompt changes nothing)
PREFILL_CHUNK = 8192  # positions per prompt-pass step for long prompts; a multiple of 128 (FlexAttention block size)


class KvCache:
    def __init__(self, cfg: ModelConfig, maxLen: int, device: torch.device, dtype: torch.dtype = torch.bfloat16):
        self.sizes = [maxLen if (layer + 1) % cfg.globalEvery == 0 else min(maxLen, cfg.window) for layer in range(cfg.nLayers)]
        shapes = [(1, cfg.nKvHeads, size, cfg.headDim) for size in self.sizes]
        self.keys = [torch.zeros(shape, dtype=dtype, device=device) for shape in shapes]
        self.values = [torch.zeros(shape, dtype=dtype, device=device) for shape in shapes]

    def store(self, layer: int, first: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Keys and values of the positions first, first + 1, ...; a layer that is smaller than that keeps the newest ones."""
        size = self.sizes[layer]
        skip = max(0, k.shape[2] - size)
        index = (torch.arange(first + skip, first + k.shape[2], device=k.device)) % size
        self.keys[layer][:, :, index] = k[:, :, skip:].to(self.keys[layer].dtype)
        self.values[layer][:, :, index] = v[:, :, skip:].to(self.values[layer].dtype)

    def recent(self, layer: int, start: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values of the `count` positions before `start` of a sliding layer, oldest first. Slots never written hold zeros
        (positions before 0), which the caller masks. `count` must not exceed the layer's size."""
        index = torch.arange(start - count, start, device=self.keys[layer].device) % self.sizes[layer]
        return self.keys[layer][:, :, index], self.values[layer][:, :, index]

    def visible(self, layer: int, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values a query at `position` attends to: everything up to it, at most the layer's size."""
        count = min(position + 1, self.sizes[layer])
        return self.keys[layer][:, :, :count], self.values[layer][:, :, :count]


def prefill(model: Model, cache: KvCache, prompt: list[int], masks: dict, rope: tuple[torch.Tensor, torch.Tensor], expert: int = 0) -> torch.Tensor:
    """Run the prompt once, fill the cache, and return the logits for the token after it."""
    device = model.embed.weight.device
    padded = paddedLength(len(prompt))
    ids = F.pad(torch.tensor(prompt, dtype=torch.long, device=device), (0, padded - len(prompt)))[None]
    cos, sin = rope
    x = model.embed(ids).to(torch.bfloat16)
    for layer, block in enumerate(model.blocks):

        def attend(q, k, v, layer=layer, mask=masks[block.isGlobal]):
            cache.store(layer, 0, k[:, :, : len(prompt)], v[:, :, : len(prompt)])
            return compiledFlexAttention(q, k, v, block_mask=mask, enable_gqa=True)

        x = block.run(x, cos[:padded], sin[:padded], expert, attend)
    return F.linear(model.norm(x[:, len(prompt) - 1]), model.embed.weight).float()[0]


def step(model: Model, cache: KvCache, token: int, position: int, rope: tuple[torch.Tensor, torch.Tensor], expert: int = 0) -> torch.Tensor:
    """Run one token at `position`, extend the cache, and return the logits for the token after it."""
    cos, sin = (table[position : position + 1] for table in rope)
    x = model.embed(torch.tensor([[token]], device=model.embed.weight.device)).to(torch.bfloat16)
    for layer, block in enumerate(model.blocks):

        def attend(q, k, v, layer=layer):
            cache.store(layer, position, k, v)
            keys, values = cache.visible(layer, position)
            return F.scaled_dot_product_attention(q, keys, values, enable_gqa=True)

        x = block.run(x, cos, sin, expert, attend)
    return F.linear(model.norm(x[:, 0]), model.embed.weight).float()[0]


def paddedLength(promptLength: int, chunk: int = 0) -> int:
    """Positions the prompt pass runs: a multiple of BUCKET, or of `chunk` when the prompt is longer than one chunk."""
    unit = chunk if chunk and promptLength > chunk else BUCKET
    return math.ceil(promptLength / unit) * unit


@lru_cache(maxsize=4)
def chunkMaskBuilder(chunk: int, contextLength: int, window: int, device: torch.device) -> Callable[[int], dict]:
    """build(start) -> block masks (keyed by isGlobal) for the chunk of positions start..start+chunk of a chunked prompt pass.

    Global layers attend over the cache as it is (contextLength positions, masked beyond the query). Sliding layers attend over the
    `window` positions before the chunk followed by the chunk itself (key j is position start - window + j). The offset is a tensor that
    the mask functions read, so every chunk reuses the same compiled functions; it must keep its value until the chunk has run, and
    the next build changes it.
    """
    offset = torch.zeros((), dtype=torch.int32, device=device)

    def globalMask(b, h, q, kv):
        return q + offset >= kv

    def slidingMask(b, h, q, kv):
        return (kv > q) & (kv <= q + window) & (kv >= window - offset)

    def build(start: int) -> dict:
        offset.fill_(start)
        return {
            True: create_block_mask(globalMask, None, None, chunk, contextLength, device=device, _compile=True),
            False: create_block_mask(slidingMask, None, None, chunk, window + chunk, device=device, _compile=True),
        }

    return build


def globalContext(cache: KvCache, layer: int, start: int, real: int, window: int, padded: int, k: torch.Tensor, v: torch.Tensor):
    """Store the chunk's keys, then attend over the whole cache (positions beyond the query are masked)."""
    cache.store(layer, start, k[:, :, :real], v[:, :, :real])
    return cache.keys[layer][:, :, :padded], cache.values[layer][:, :, :padded]


def slidingContext(cache: KvCache, layer: int, start: int, real: int, window: int, padded: int, k: torch.Tensor, v: torch.Tensor):
    """The `window` positions before the chunk, then the chunk's own keys; the ring is read before the chunk overwrites it."""
    recentKeys, recentValues = cache.recent(layer, start, window)
    cache.store(layer, start, k[:, :, :real], v[:, :, :real])
    return torch.cat((recentKeys, k.to(recentKeys.dtype)), dim=2), torch.cat((recentValues, v.to(recentValues.dtype)), dim=2)


CONTEXTS = {True: globalContext, False: slidingContext}  # what a chunk's queries attend to, by isGlobal


def chunkAttend(cache: KvCache, layer: int, isGlobal: bool, mask, start: int, real: int, window: int, padded: int):
    def attend(q, k, v):
        keys, values = CONTEXTS[isGlobal](cache, layer, start, real, window, padded, k, v)
        return compiledFlexAttention(q, keys, values, block_mask=mask, enable_gqa=True)

    return attend


def runChunk(model: Model, cache: KvCache, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], masks: dict, start: int, real: int, padded: int, expert: int) -> torch.Tensor:
    cos, sin = (table[start : start + x.shape[1]] for table in rope)
    for layer, block in enumerate(model.blocks):
        attend = chunkAttend(cache, layer, block.isGlobal, masks[block.isGlobal], start, real, model.cfg.window, padded)
        x = block.run(x, cos, sin, expert, attend)
    return x


def prefillChunked(model: Model, cache: KvCache, prompt: list[int], chunk: int, rope: tuple[torch.Tensor, torch.Tensor], expert: int = 0) -> torch.Tensor:
    """Same result as `prefill`, but the prompt goes through the layers `chunk` positions at a time. The cache must hold at least
    paddedLength(len(prompt), chunk) positions in its global layers and `chunk` must not be smaller than the window."""
    device = model.embed.weight.device
    padded = paddedLength(len(prompt), chunk)
    ids = F.pad(torch.tensor(prompt, dtype=torch.long, device=device), (0, padded - len(prompt)))[None]
    build = chunkMaskBuilder(chunk, padded, model.cfg.window, device)
    x = None
    for start in range(0, padded, chunk):
        embedded = model.embed(ids[:, start : start + chunk]).to(torch.bfloat16)
        x = runChunk(model, cache, embedded, rope, build(start), start, min(chunk, len(prompt) - start), padded, expert)
    return F.linear(model.norm(x[:, (len(prompt) - 1) % chunk]), model.embed.weight).float()[0]


@lru_cache(maxsize=4)
def prefillMasks(length: int, window: int, device: torch.device) -> dict:
    return buildMasks(length, window, device)


@torch.no_grad()
def generate(
    model: Model, prompt: list[int], length: int, maxNew: int, isDone: Callable[[list[int]], bool],
    temperature: float = 0.0, generator: torch.Generator | None = None, expert: int = 0, chunk: int = PREFILL_CHUNK,
) -> list[int]:
    """Up to maxNew new ids after the prompt, at most `length` positions in all; greedy at temperature 0.
    isDone(new) is asked after every token and stops the generation. A prompt longer than `chunk` positions is run in chunks
    (0 = never; a chunk is at least the window)."""
    device = model.embed.weight.device
    chunk = max(chunk, model.cfg.window) if chunk else 0
    padded = paddedLength(len(prompt), chunk)
    cache = KvCache(model.cfg, max(length, padded), device)
    rope = buildRope(max(length, padded), model.cfg.headDim, model.cfg.ropeBase, device)
    new: list[int] = []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        logits = (
            prefillChunked(model, cache, prompt, chunk, rope, expert)
            if chunk and len(prompt) > chunk
            else prefill(model, cache, prompt, prefillMasks(padded, model.cfg.window, device), rope, expert)
        )
        for position in range(len(prompt), min(length, len(prompt) + maxNew)):
            token = int(logits.argmax()) if not temperature else int(torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=generator))
            new.append(token)
            if isDone(new) or position + 1 == min(length, len(prompt) + maxNew):
                break
            logits = step(model, cache, token, position, rope, expert)
    return new
