"""Storage formats for a frozen core (bf16, int8, 4-bit) and low-rank adapters on top of it.

Used by `scripts/memory-probe.py` to find out whether a model too big to train on this GPU can still be specialised and run on it
(`docs/probe-local-half.md`). Nothing here is used by the trainer yet, and nothing here has been measured on the GPU.

The model is built on the CPU in the storage's build dtype, then converted and moved to the GPU one block at a time, so the whole
model is never on the GPU in full precision. bitsandbytes quantises a weight when it is moved to CUDA. Only the linear layers of the
blocks outside the language experts are converted; the embedding, norms and experts keep their precision.

Adding a format means adding one entry to `CORE_STORAGE`.
"""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType

import torch
import torch.nn as nn

from hoardwyrm.model import Model, ModelConfig


def requireBitsAndBytes() -> ModuleType:
    try:
        import bitsandbytes
    except ImportError:
        raise SystemExit("bitsandbytes is not installed: pip install bitsandbytes (needed for int8 and nf4 cores)")
    return bitsandbytes


def toInt8(linear: nn.Linear) -> nn.Module:
    bnb = requireBitsAndBytes()
    layer = bnb.nn.Linear8bitLt(linear.in_features, linear.out_features, bias=False, has_fp16_weights=False, threshold=6.0)
    layer.weight = bnb.nn.Int8Params(linear.weight.data, requires_grad=False, has_fp16_weights=False)
    return layer


def toNf4(linear: nn.Linear) -> nn.Module:
    bnb = requireBitsAndBytes()
    layer = bnb.nn.Linear4bit(linear.in_features, linear.out_features, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
    layer.weight = bnb.nn.Params4bit(linear.weight.data, requires_grad=False, quant_type="nf4")
    return layer


@dataclass(frozen=True)
class CoreStorage:
    buildDtype: torch.dtype  # dtype of the model while it is built on the CPU (quantisers need 16 bit weights)
    convert: Callable[[nn.Linear], nn.Module]


CORE_STORAGE = {
    "fp32": CoreStorage(torch.float32, lambda linear: linear),  # what the trainer and the earlier probes use
    "bf16": CoreStorage(torch.bfloat16, lambda linear: linear),
    "int8": CoreStorage(torch.bfloat16, toInt8),
    "nf4": CoreStorage(torch.bfloat16, toNf4),
}


class LoraLinear(nn.Module):
    """A (possibly quantised) frozen linear layer plus a trainable low-rank correction, fp32, zero at the start.

    Parameter names contain `lora`, which `memory-probe.py` uses to decide what trains.
    """

    def __init__(self, base: nn.Module, inFeatures: int, outFeatures: int, rank: int):
        super().__init__()
        self.base = base
        self.loraDown = nn.Linear(inFeatures, rank, bias=False, dtype=torch.float32)
        self.loraUp = nn.Linear(rank, outFeatures, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.loraUp.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.loraUp(self.loraDown(x))


@contextmanager
def defaultDtype(dtype: torch.dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def coreLinearSlots(block: nn.Module) -> list[tuple[nn.Module, str]]:
    """(parent module, attribute name) of every linear layer of a block outside its experts."""
    return [
        (parent, name)
        for parentName, parent in block.named_modules()
        if not parentName.startswith("experts")
        for name, child in parent.named_children()
        if isinstance(child, nn.Linear)
    ]


def convertBlock(block: nn.Module, storage: CoreStorage, loraRank: int) -> None:
    for parent, name in coreLinearSlots(block):
        linear = getattr(parent, name)
        converted = storage.convert(linear)
        setattr(parent, name, LoraLinear(converted, linear.in_features, linear.out_features, loraRank) if loraRank else converted)


def buildCoreModel(cfg: ModelConfig, device: torch.device, coreDtype: str, loraRank: int = 0) -> tuple[Model, int]:
    """The model with its core stored as `coreDtype` on `device`, and its parameter count before any quantisation
    (a 4-bit weight is stored packed, so counting the stored tensors would halve it). Experts are fp32 so they can train."""
    storage = CORE_STORAGE[coreDtype]
    with defaultDtype(storage.buildDtype):
        model = Model(cfg)
    logicalParams = sum(p.numel() for p in model.parameters())
    for block in model.blocks:
        convertBlock(block, storage, loraRank)
        block.to(device)
        block.experts.to(device=device, dtype=torch.float32)
    return model.to(device), logicalParams


def convertLoadedModel(model: Model, coreDtype: str, device: torch.device) -> None:
    """Store the core linear layers of a model that already holds a checkpoint's weights as `coreDtype` on `device`, in place, block by block.

    Only those layers change: the embedding, norms and experts keep the dtype they were loaded in (fp32 from the trainer), so an evaluation
    compares storage formats of the core alone. fp32 changes nothing but the device.
    """
    storage = CORE_STORAGE[coreDtype]
    for block in model.blocks:
        for parent, name in coreLinearSlots(block):
            getattr(parent, name).to(storage.buildDtype)
        convertBlock(block, storage, 0)
        block.to(device)
    model.to(device)


STREAM_MIN_PARAMS = 1 << 20  # only the big frozen layers are streamed; norms and other small tensors stay on the GPU


def isStreamed(name: str, module: nn.Module) -> bool:
    """A module directly holding at least STREAM_MIN_PARAMS frozen parameters, outside the experts and the LoRA adapters."""
    params = [p for p in module._parameters.values() if p is not None]
    return (
        not name.startswith("experts")
        and "lora" not in name
        and all(not p.requires_grad for p in params)
        and sum(p.numel() for p in params) >= STREAM_MIN_PARAMS
    )


class CoreStreamer:
    """Keeps one block's frozen core layers in CPU RAM and brings them to the GPU only while the block runs.

    `resident()` is entered by `OffloadedCheckpoint` around the block's forward and around its recompute and backward (a 4-bit layer's
    backward still needs its weight), so only one block's core is on the GPU at a time. The weights are copied back to the CPU on
    exit (pageable memory, no pinning), which is the cost: two uploads and two downloads of the block's core per step.
    Works for every format in CORE_STORAGE through `Module.to`. Training with `--offload-activations` only; decoding does not use it.
    """

    def __init__(self, block: nn.Module, device: torch.device):
        self.device = device
        self.modules = [module for name, module in block.named_modules() if isStreamed(name, module)]
        for module in self.modules:
            module.to("cpu")

    @contextmanager
    def resident(self):
        for module in self.modules:
            module.to(self.device)
        try:
            yield
        finally:
            for module in self.modules:
                module.to("cpu")


def streamCore(model: Model, device: torch.device) -> int:
    """Move every block's frozen core layers to CPU RAM and stream them in per block. Call after the core is frozen.
    Returns how many layers are streamed."""
    streamers = [CoreStreamer(block, device) for block in model.blocks]
    for block, streamer in zip(model.blocks, streamers):
        block.coreResident = streamer.resident
    return sum(len(streamer.modules) for streamer in streamers)
