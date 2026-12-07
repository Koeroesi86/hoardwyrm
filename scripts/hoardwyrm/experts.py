"""The one resident expert of a mixture: reading and replacing its weights in a Model built with residentExperts=1."""

import torch

from hoardwyrm.model import Model

MARK = ".experts."


def expertState(model: Model) -> dict[str, torch.Tensor]:
    """A CPU copy of the resident expert's weights."""
    return {name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items() if MARK in name}


def coreState(model: Model) -> dict[str, torch.Tensor]:
    """A CPU copy of everything except the resident expert."""
    return {name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items() if MARK not in name}


def loadExpertState(model: Model, state: dict[str, torch.Tensor]) -> None:
    expected = {name for name in model.state_dict() if MARK in name}
    if set(state) != expected:
        raise ValueError(f"expert weights do not match the model: {sorted(set(state) ^ expected)[:4]}")
    model.load_state_dict(state, strict=False)


def loadWeights(model: Model, saved: dict) -> None:
    """Load a checkpoint's weights; a mixture starts with its first expert resident."""
    experts = saved.get("experts")
    model.load_state_dict({**saved["model"], **(experts[min(experts)] if experts else {})})
