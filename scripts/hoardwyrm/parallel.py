"""Data-parallel training: every process reads its own windows and the gradients are averaged.

The processes are started by torchrun (which sets RANK, WORLD_SIZE and LOCAL_RANK); without it there is one process and
every method does nothing. All processes train the same language in a step, so a mixture's resident expert is the same
everywhere. The averaging is done by hand after backward, not with DistributedDataParallel: the expert swap replaces
parameters' contents and optimizers between steps, and checkpoint offload uses a custom autograd function.
Without --shard-model each GPU holds all of the model, with its gradients and optimizer state; with it, FSDP2 splits them
and averages the gradients itself (hoardwyrm/shard.py).
"""

import os

import torch
import torch.distributed as dist

BUCKET = 1 << 24  # elements averaged in one call, so the temporary flat copy stays small


class Group:
    def __init__(self, backend: str):
        self.rank = int(os.environ.get("RANK", 0))
        self.worldSize = int(os.environ.get("WORLD_SIZE", 1))
        self.isMain = self.rank == 0
        # processes beyond the GPU count share one (only for tests, with gloo)
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)) % torch.cuda.device_count())
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.active = "RANK" in os.environ
        if self.active:
            dist.init_process_group(backend)

    def averageGradients(self, params: list) -> None:
        """Replace every gradient by its mean over the processes. All processes must have gradients for the same params."""
        if not self.active:
            return
        for bucket in buckets([param.grad for param in params if param.grad is not None]):
            flat = torch.cat([grad.reshape(-1) for grad in bucket])
            dist.all_reduce(flat)
            flat /= self.worldSize
            for grad, part in zip(bucket, flat.split([grad.numel() for grad in bucket])):
                grad.copy_(part.view_as(grad))

    def mean(self, value: float) -> float:
        return self.reduce(value, dist.ReduceOp.SUM) / self.worldSize if self.active else value

    def anyTrue(self, flag: bool) -> bool:
        """True on every process when it is true on one, so they all leave a loop at the same place."""
        return bool(self.reduce(float(flag), dist.ReduceOp.MAX)) if self.active else flag

    def reduce(self, value: float, operation) -> float:
        tensor = torch.tensor(value, dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=operation)
        return tensor.item()

    def barrier(self) -> None:
        if self.active:
            dist.barrier()

    def close(self) -> None:
        if self.active:
            dist.destroy_process_group()


def buckets(grads: list[torch.Tensor]):
    """Consecutive gradients of one dtype, at most BUCKET elements together (a single larger one is its own bucket)."""
    bucket: list[torch.Tensor] = []
    size = 0
    for grad in grads:
        if bucket and (grad.dtype != bucket[0].dtype or size + grad.numel() > BUCKET):
            yield bucket
            bucket, size = [], 0
        bucket.append(grad)
        size += grad.numel()
    if bucket:
        yield bucket
