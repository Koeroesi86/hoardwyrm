# GPU memory per process with a sharded model

Measured 2026-12-12 on the RTX 4070 Laptop (8 GB), torch 2.15.0+cu132.

169M mixture (`large`, shared and expert ffn 1408, 8 experts, one resident: 168.8M resident parameters), 8-bit Adam, two
optimizer steps per length, rank 0's peak. "Unsharded" is one process; "sharded" is `--shard-model`'s code path (FSDP2).
Two sharded processes share the one GPU. Run as a throwaway script around `scripts/hoardwyrm/shard.py`, not the trainer.

| Length | Offload | Unsharded, 1 process | Sharded, 1 process | Sharded, 2 processes |
|---|---|---|---|---|
| 4k | no | 1.94 / 2.48 | 2.06 / 3.12 | 1.63 / 2.41 |
| 16k | no | 2.29 / 2.72 | not run | 1.99 / 2.41 |
| 16k | yes | 2.14 / 2.46 | not run | 1.66 / 2.40 |
| 32k | no | 2.77 / 3.30 | 2.89 / 4.10 | out of memory |
| 32k | yes | 2.48 / 2.58 | 2.69 / 3.21 | not run |

Cells are peak allocated / reserved, GiB. The 32k run with two processes ran out because both share 8 GB.

- Sharding over two processes saved 0.3 to 0.5 GiB allocated per process. Half of the weights, gradients and optimizer state
  would be 0.8 GiB; the difference is what sharding itself costs (compare the two one-process columns) and the parts that do
  not shrink (the gathered layer, activations, communication buffers).
- These numbers do not tell what a 3B core needs. See the estimate in `docs/training.md`.
