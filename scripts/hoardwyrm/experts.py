"""The one resident expert of a mixture: reading and replacing its weights in a Model built with residentExperts=1."""

import torch

from hoardwyrm.model import Model
from hoardwyrm.shard import fullTensor, shardLike

MARK = ".experts."
# weights a checkpoint may lack (the model then keeps its fresh ones): adapters and multi-token heads
OPTIONAL = ("mtp.", ".qDown.", ".qUp.", ".oDown.", ".oUp.")


def isOptional(name: str) -> bool:
    return name.startswith(OPTIONAL[0]) or any(part in name for part in OPTIONAL[1:])


def expertState(model: Model) -> dict[str, torch.Tensor]:
    """A CPU copy of the resident expert's weights. Collective when the model is sharded, like coreState."""
    return {name: fullTensor(value.detach()).to("cpu", copy=True) for name, value in model.state_dict().items() if MARK in name}


def coreState(model: Model) -> dict[str, torch.Tensor]:
    """A CPU copy of everything except the resident expert."""
    return {name: fullTensor(value.detach()).to("cpu", copy=True) for name, value in model.state_dict().items() if MARK not in name}


def loadExpertState(model: Model, state: dict[str, torch.Tensor]) -> None:
    current = model.state_dict()
    expected = {name for name in current if MARK in name}
    if set(state) != expected:
        raise ValueError(f"expert weights do not match the model: {sorted(set(state) ^ expected)[:4]}")
    model.load_state_dict({name: shardLike(value, current[name]) for name, value in state.items()}, strict=False)


def loadWeights(model: Model, saved: dict) -> None:
    """Load a checkpoint's weights; a mixture starts with its first expert resident."""
    experts = saved.get("experts")
    known = set(model.state_dict())
    state = {**saved["model"], **(experts[min(experts)] if experts else {})}
    # multi-token heads are only used in training, so a model without them can ignore them
    result = model.load_state_dict({name: value for name, value in state.items() if name in known or not name.startswith("mtp.")}, strict=False)
    wrong = [*result.unexpected_keys, *(name for name in result.missing_keys if not isOptional(name))]
    if wrong:
        raise ValueError(f"checkpoint weights do not match the model: {wrong[:4]}")
