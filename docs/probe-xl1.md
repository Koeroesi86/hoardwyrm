# The local half for a 1B core (`xl1`)

Measured 2026-12-15 on the RTX 4070 Laptop (7.7 GiB), torch 2.15.0+cu132. `l-core` training was not running, GPU memory in use before
the runs was 78 MiB, about 18 GB of RAM was available. Every run was its own process under `systemd-run --user --scope -p
MemoryMax=14G -p MemorySwapMax=0` (12G for decode). Clocks and temperature were not recorded. Raw JSON: `results/probe-xl1-*.json`.

Shape (`PRESETS["xl1"]`): d_model 2048, 24 layers (6 global), 32 heads, 8 kv heads, shared ffn 4864, window 4096, vocab 32768. With the
probe's 4 experts of ffn 704 (103.8M each) the resident model is 1,140M parameters, 104M of them trainable (the expert). Design
background: `docs/probe-local-half.md`; the 3B-shaped nf4 rows are run 13 in `docs/probe-results.md`.

## Expert training: bf16 frozen core, one expert resident

```
.venv/bin/python scripts/memory-probe.py --preset xl1 --core-dtype bf16 --experts 4 --resident-experts 1 --freeze-core \
  --expert-ffn 704 --offload-activations --steps 2 --seq-lens <one length>
```

| seqLen | peak alloc GiB | peak reserved GiB | step s | tok/s | h / 1B tokens | pinned RAM GiB (computed) |
|---|---|---|---|---|---|---|
| 4096 | 3.32 | 3.50 | 1.36 | 3008 | 92.4 | 0.4 |
| 32768 | 4.60 | 4.75 | 21.41 | 1531 | 181.5 | 3.0 |
| 65536 | 5.85 | 6.17 | 54.21 | 1209 | 229.8 | 6.0 |
| 131072 | not run | | | | | 12.0 |

The core takes 2.32 GiB on the GPU after loading. Expert swap (GPU to RAM and back, weights only): 0.26 to 0.29 s.

128k was not run: its offloaded activations are 12.0 GiB of pinned RAM, which with the model built on the CPU first does not leave the
8 GB spare the machine needs (about 18 GB was available). It needs a run with other programs closed and a RAM cap that leaves the machine room; ask before running it.

## Decoding: bf16 core, bf16 KV cache

```
.venv/bin/python scripts/memory-probe.py --preset xl1 --core-dtype bf16 --decode --seq-lens 4096 32768 65536 131072
```

The probe built the core without experts (1,036M parameters, 1.93 GiB), so a real mixture adds one expert, about 0.2 GiB in bf16
(arithmetic).

| seqLen | peak alloc GiB | peak reserved GiB | prompt s | decode tok/s |
|---|---|---|---|---|
| 4096 | 2.34 | 2.35 | 0.31 | 91.8 |
| 32768 | 2.96 | 3.01 | 3.96 | 79.9 |
| 65536 | 3.35 | 3.36 | 10.37 | 71.2 |
| 131072 | 4.11 | 4.13 | 28.72 | 57.6 |

## Conclusions

- Expert training with a bf16 core fits to 64k with 1.5 GiB of headroom. The 3B-shaped nf4 core (run 13) fit 32k at 6.58 GiB and ran out
  of memory at 64k. 128k is untested for 1B (RAM, above).
- Decoding at 128k needs 4.13 GiB reserved, well inside 8 GB, with no quantization. Prompt processing at 128k takes 29 s.
- Steps are slower per token than the 169M core's (26 h per 1B tokens at 4k, run 5/11): 92 h at 4k, 182 h at 32k, 230 h at 64k.
  Specialist budgets (300M tokens in the `specialist` schedule) would be about 28 h at 4k and about 55 h to 70 h at the longer lengths.
- Not measured: quality, 128k expert training, a mixture decode with the expert resident, throttled clocks, and full training of the
  core (the 1B core does not fit locally, `docs/training.md`).
