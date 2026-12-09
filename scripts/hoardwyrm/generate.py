"""Load a checkpoint for inference and continue a prompt. There is no KV cache: every new token re-runs the whole buffer, which is
fine for the short prompts of the evals and too slow for anything interactive."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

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


@torch.no_grad()
def continueIds(
    model: Model, prompt: list[int], masks: dict, length: int, maxNew: int, isDone: Callable[[list[int]], bool],
    temperature: float = 0.0, generator: torch.Generator | None = None,
) -> list[int]:
    """Up to maxNew new ids; greedy at temperature 0. length is the one the masks were built for."""
    device = model.embed.weight.device
    buffer = paddedBuffer(prompt, length, device)
    new: list[int] = []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for position in range(len(prompt), min(length, len(prompt) + maxNew)):
            hidden = model.encode(buffer, masks)
            logits = F.linear(hidden[0, position - 1], model.embed.weight).float()
            token = int(logits.argmax()) if not temperature else int(torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=generator))
            buffer[0, position] = token
            new.append(token)
            if isDone(new):
                break
    return new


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
