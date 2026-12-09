"""Decoding with a key/value cache: the prompt is run once, then every new token costs one position instead of the whole buffer.

The model's own blocks do the work (Block.run with a different attention step), so the weights, norms, RoPE and the language expert
are the ones training uses. Global layers keep the keys and values of every position; sliding-window layers keep a ring of the last
`window` (the order inside the ring does not matter: RoPE is already applied and attention is a sum over keys). Memory is
2 x kvHeads x headDim x 2 bytes per position and global layer, and the same for `window` positions of every sliding layer: for `large`
(4 kv heads, head dim 64, 12 layers, 3 global) about 0.4 GiB at 131072 positions (arithmetic, not measured).
"""

import math
from collections.abc import Callable
from functools import lru_cache

import torch
import torch.nn.functional as F

from hoardwyrm.model import Model, ModelConfig, buildMasks, buildRope, compiledFlexAttention

BUCKET = 1024  # prompts are padded to a multiple of this, so few distinct mask sizes are built (padding after the prompt changes nothing)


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


def paddedLength(promptLength: int) -> int:
    return math.ceil(promptLength / BUCKET) * BUCKET


@lru_cache(maxsize=4)
def prefillMasks(length: int, window: int, device: torch.device) -> dict:
    return buildMasks(length, window, device)


@torch.no_grad()
def generate(
    model: Model, prompt: list[int], length: int, maxNew: int, isDone: Callable[[list[int]], bool],
    temperature: float = 0.0, generator: torch.Generator | None = None, expert: int = 0,
) -> list[int]:
    """Up to maxNew new ids after the prompt, at most `length` positions in all; greedy at temperature 0.
    isDone(new) is asked after every token and stops the generation."""
    device = model.embed.weight.device
    padded = paddedLength(len(prompt))
    cache = KvCache(model.cfg, max(length, padded), device)
    rope = buildRope(max(length, padded), model.cfg.headDim, model.cfg.ropeBase, device)
    new: list[int] = []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        logits = prefill(model, cache, prompt, prefillMasks(padded, model.cfg.window, device), rope, expert)
        for position in range(len(prompt), min(length, len(prompt) + maxNew)):
            token = int(logits.argmax()) if not temperature else int(torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=generator))
            new.append(token)
            if isDone(new) or position + 1 == min(length, len(prompt) + maxNew):
                break
            logits = step(model, cache, token, position, rope, expert)
    return new
