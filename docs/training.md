# Training script

`scripts/train.py` pretrains or specialises a model from `data/shards`. Its docstring has the commands for the dense model,
the mixture core and expert training.

## What it does

- **Curriculum (`core` schedule, 3B tokens):** 4k (80%), 32k (17%), 128k with activation offload (3%). The shares are a
  first estimate, not tuned. Windows at 32k and 128k start only in documents at least a quarter of that length.
- **Mixture:** one expert is on the GPU at a time. The others, with their optimizer states, stay in CPU RAM. The language
  changes every `--language-block` steps (default 50).
- **Checkpoints:** `checkpoints/<name>/step-*.pt`, every 20 minutes and on stop, newest 3 kept. The large mixture with 4
  experts is 1.6 GB per checkpoint after two steps.
- **Exit codes:** 0 when the schedule is finished, 75 after SIGTERM/SIGINT with a checkpoint written.
- **Log:** `checkpoints/<name>/log.jsonl`: loss, gradient norm, loss at the first and last 2048 positions, tokens/s, peak
  reserved memory.

Not implemented: the RoPE base schedule (the base is fixed at 1,000,000).

## Memory check (2026-12-07, RTX 4070 Laptop)

```
.venv/bin/python scripts/train.py --name mem-check --preset large --mixture --schedule memory --log-every 1
```

Large mixture, 168.8M resident params, 8-bit AdamW, everything trained, two steps at 128k:

| Step | Loss | Tokens/s | Peak reserved |
|---|---|---|---|
| 1 | 10.464 | 4,183 | 4.60 GiB |
| 2 | 10.377 | 4,272 | 4.84 GiB |

The peak matches the probe (`probe-results.md`, run 8). Two steps say nothing about throughput after thermal throttling.

## Resume check (2026-12-07)

```
.venv/bin/python tests/resume-check.py
```

Tiny preset, 12 steps (1k then 4k tokens), dense and mixture. A run stopped after step 3 or step 7 and resumed ends with
weights identical to an uninterrupted run (largest difference 0.0), and every step's loss and gradient norm match.

The first version failed when stopped after step 7 (largest weight difference 3.5e-4 dense, 6.5e-5 mixture). The trainer
now calls `torch._dynamo.reset()` at the start of each stage, and the same case matches exactly. The likely cause is that
kernels compiled after another sequence length round differently from kernels compiled first.

## Short run, small preset (2026-12-07)

```
.venv/bin/python scripts/train.py --name s-smoke --preset small --total-tokens 50000000 --resume
.venv/bin/python scripts/eval.py --checkpoint checkpoints/s-smoke/step-00001491.pt
```

53.0M params, 1,491 steps over all three sequence lengths, finished.

| Context | Logged tokens/s (median) | Peak reserved |
|---|---|---|
| 4k (steps 1-1221) | 10,710 | 1.58 GiB |
| 32k (steps 1222-1480) | 6,296 | 1.82 GiB |
| 128k (steps 1481-1491) | 2,967 (one log entry, includes compile time) | 2.68 GiB |

Held-out eval, 64 windows of 4096 tokens per language (random weights give about 10.4):

| Language | Loss | Perplexity |
|---|---|---|
| go | 3.666 | 39.1 |
| python | 4.434 | 84.2 |
| rust | 3.655 | 38.7 |
| typescript | 4.027 | 56.1 |

The trainer works end to end on real data. These numbers are the baseline for comparing data changes at the same size and
token count. Differences between languages are not a quality ranking: each language has its own eval text.

## Not tested yet

- Resume inside the 128k stage (activation offload) or with the `small`, `base` or `large` presets.
- Expert training (`--freeze-core`, `--init-from`).
- A real SIGTERM from the idle runner (the check uses `--stop-after`, which sets the same stop flag).
