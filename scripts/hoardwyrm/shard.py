"""Sharded training (train.py --shard-model): PyTorch FSDP2 splits weights, gradients and optimizer state over the processes.

Every process still needs the whole model in CPU RAM when the run starts and while a checkpoint is gathered. On the GPU it
keeps its own 1/N of each weight and gradient; a layer's full weights are gathered only while that layer runs.
"""

import torch
import torch.nn as nn
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, distribute_tensor, init_device_mesh

from hoardwyrm.model import Model


def shardModel(model: Model, processes: int) -> None:
    """Call with the model on the CPU, its weights equal on every process and requires_grad already set."""
    mesh = init_device_mesh("cuda", (processes,))
    for block in model.blocks:
        fully_shard(block, mesh=mesh)
    fully_shard(model, mesh=mesh)  # the embedding and the last norm


def fullTensor(value: torch.Tensor) -> torch.Tensor:
    """The whole tensor. Every process must call this for a sharded one."""
    return value.full_tensor() if isinstance(value, DTensor) else value


def shardLike(value: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """A full tensor, equal on every process, split the way target is."""
    if not isinstance(target, DTensor):
        return value
    return distribute_tensor(value.to(target.device), target.device_mesh, target.placements, src_data_rank=None)


def ownPiece(param: nn.Parameter) -> nn.Parameter:
    """This process's part of a sharded parameter, on the same memory; an unsharded parameter is returned as it is."""
    if not isinstance(param, DTensor):
        return param
    return nn.Parameter(param.detach().to_local(), requires_grad=param.requires_grad)


class OwnParams:
    """What an optimizer updates: each process's own piece of the parameters. bitsandbytes cannot take sharded tensors."""

    def __init__(self, params: list):
        self.params = params
        self.pieces = [ownPiece(param) for param in params]

    def takeGradients(self) -> None:
        """Hand the model's gradients to the pieces. Unsharded parameters are their own piece and have theirs already."""
        for param, piece in zip(self.params, self.pieces):
            if piece is not param:
                piece.grad = None if param.grad is None else param.grad.to_local()
