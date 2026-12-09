"""Load a checkpoint for inference, continue a prompt (with a key/value cache, hoardwyrm/decode.py) and score a continuation."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from hoardwyrm.decode import generate
from hoardwyrm.experts import loadExpertState, loadWeights
from hoardwyrm.model import Model, ModelConfig


def loadForInference(path: Path) -> tuple[Model, dict]:
    """The model (training memory tricks off) and its checkpoint."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = Model(replace(ModelConfig(**saved["config"]), checkpointing=False, offloadActivations=False))
    loadWeights(model, saved)
    return model, saved


def useLanguage(model: Model, saved: dict, language: str) -> None:
    """Make the language's expert resident; nothing to do for a dense model."""
    if saved.get("experts"):
        loadExpertState(model, saved["experts"][saved["expertByLanguage"][language]])


def paddedBuffer(ids: list[int], length: int, device: torch.device) -> torch.Tensor:
    """ids followed by zeros; attention is causal, so the padding does not affect earlier positions."""
    return F.pad(torch.tensor(ids, dtype=torch.long, device=device), (0, length - len(ids)))[None]


def continueIds(
    model: Model, prompt: list[int], length: int, maxNew: int, isDone: Callable[[list[int]], bool],
    temperature: float = 0.0, generator: torch.Generator | None = None,
) -> list[int]:
    """Up to maxNew new ids, at most `length` positions in all; greedy at temperature 0. Uses a key/value cache (hoardwyrm/decode.py)."""
    return generate(model, prompt, length, maxNew, isDone, temperature, generator)


@torch.no_grad()
def continuationScore(model: Model, prompt: list[int], continuation: list[int], masks: dict, length: int) -> tuple[float, bool]:
    """(mean cross-entropy in nats of the continuation's tokens given the prompt, whether greedy decoding would write it exactly).
    One forward pass for both: greedy decoding writes the continuation exactly when every token is the most likely one given the
    true text before it."""
    device = model.embed.weight.device
    target = torch.tensor(continuation, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        hidden = model.encode(paddedBuffer(prompt + continuation, length, device), masks)
        logits = F.linear(hidden[0, len(prompt) - 1 : len(prompt) + len(continuation) - 1], model.embed.weight).float()
    return F.cross_entropy(logits, target).item(), bool((logits.argmax(-1) == target).all())


def continuationLoss(model: Model, prompt: list[int], continuation: list[int], masks: dict, length: int) -> float:
    """Mean cross-entropy in nats of the continuation's tokens, given the prompt."""
    return continuationScore(model, prompt, continuation, masks, length)[0]
