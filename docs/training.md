# Training script

`scripts/train.py` pretrains or specialises a model from `data/shards`. Its docstring has the commands for the dense model,
the mixture core and expert training.

## What it does

- **Curriculum (`core` schedule, 3B tokens):** 4k (80%), 32k (17%), 128k with activation offload (3%). The shares are a
  first estimate, not tuned. Windows at 32k and 128k start only in documents at least a quarter of that length. Gradient
  checkpointing is off at 4k (20% faster in the probe, `probe-results.md` run 11; 4.75 GiB reserved in the trainer) and on at the
  longer lengths.
- **Mixture:** one expert is on the GPU at a time. The others, with their optimizer states, stay in CPU RAM. The language
  changes every `--language-block` steps (default 50).
- **Checkpoints:** `checkpoints/<name>/step-*.pt`, every 20 minutes and on stop, newest 3 kept. The large mixture with 4
  experts is 1.6 GB per checkpoint after two steps.
- **Exit codes:** 0 when the schedule is finished, 75 after SIGTERM/SIGINT with a checkpoint written.
- **Log:** `checkpoints/<name>/log.jsonl`: loss, gradient norm, loss at the first and last 2048 positions, tokens/s, peak
  reserved memory.

Not implemented: the RoPE base schedule (the base is fixed at 1,000,000).

## Several GPUs

Start the trainer with torchrun; one process per GPU:

```
torchrun --standalone --nproc-per-node 8 --shutdown-timeout 600 scripts/train.py --name s-core --preset small --resume
```

- **What is split:** the data. Every GPU reads its own windows and the gradients are averaged before the optimizer step
  (`scripts/hoardwyrm/parallel.py`). All GPUs train the same language in a step.
- **The model:** by default every GPU holds all of it, with its gradients and optimizer state. `--shard-model` splits those
  over the GPUs (below).
- **Steps:** a step reads `accumulate x processes` windows, so the same token budget has that many fewer steps. The learning
  rate is not rescaled for the larger batch. `--language-block` counts steps, so the languages change fewer times.
- **Resume:** needs the same number of processes (checked). One process behaves as before, and old checkpoints resume.
  `scripts/train-status.py` needs `--world-size`.
- **Stopping:** SIGTERM to torchrun is forwarded to every process; they agree on the window to stop at, and the first one
  writes the checkpoint. torchrun then exits 1, not 75. Set `--shutdown-timeout` well above the time a checkpoint takes
  (the default 30 s can kill a large save).

### Sharding the model: `--shard-model`

For a model that does not fit on one GPU. PyTorch's FSDP2 splits weights, gradients and optimizer state over the processes and
gathers one layer's weights while that layer runs (`scripts/hoardwyrm/shard.py`).

- **Optimizer:** 8-bit Adam does not accept sharded tensors, so each process runs it on its own piece. It quantises in blocks,
  so the result differs slightly from an unsharded run (up to 4e-3 in one weight after 6 tiny steps). With `--optimizer adamw`
  the two agree to rounding.
- **Checkpoints:** `step-*.pt` holds the full weights, so evals, export and `--init-from` read it as usual. The optimizer state
  is in `optimizer-<step>-rank<k>.pt`, one per process. A resume needs those files, the same number of processes and
  `--shard-model` again. The run directory must be shared by all processes (not set up for several hosts).
- **Checkpointing** is forced on in every stage: without it autograd would keep every layer's gathered weights.
- **CPU RAM:** every process builds the whole model in fp32 and gathers the whole weights for a checkpoint. For the 3B shape
  that is about 12 GB per process for one copy, and loading or saving needs more than one (computed, not measured).

A 3B core, using the placeholder shape of `docs/probe-local-half.md` (preset `xl`; never trained):

```
torchrun --standalone --nproc-per-node 4 --shutdown-timeout 1800 scripts/train.py --name xl-core --preset xl --mixture \
    --ffn-hidden 8192 --expert-ffn 704 --shard-model --resume
```

**Whether it fits on 24 GB cards is an estimate.** Weights, gradients and 8-bit state of 3.11B parameters are about 31 GB,
so 16 GB per card on two cards and 8 GB on four. On top come one gathered layer (under 1 GB) and, without offload, the
checkpointed layer inputs: about 0.8 GB at 4k, 6 GB at 32k and 24 GB at 128k (which the core schedule offloads). So four
24 GB cards should have room, and two would be tight at 32k. What was measured, on the 169M mixture, is in
`docs/probe-shard-memory.md`; at that size fixed costs hide most of the saving, so it does not confirm the estimate.

### Checked

`tests/distributed-check.py`, tiny preset, 6 steps, two processes sharing one RTX 4070 Laptop over gloo (2026-12-12), for a
dense model, a mixture and a mixture with a frozen core:

- against one process doing the same windows: largest weight difference 0 (dense), 1.2e-7 (mixture); frozen core within 2e-3;
- stopped with `--stop-after` or SIGTERM and resumed: same as straight through;
- one process under torchrun with nccl: identical to a plain run.

On a cold compile cache, the first two-process run differed from later ones by rounding (first gradient norm in the seventh
digit; after 6 steps up to 1e-2 in a few embedding weights). The two copies inside each run stayed identical. A single process
did not show this. The cause was not investigated, so bit-exact resume is only shown with a warm cache.

On 2026-12-19 the `mixture` case differed from one process by 3.28e-3 (limit 2e-3; 1.2e-7 above), with the same number on
commit `9ea8c87` run from a copy. The resume cases passed. Cause not investigated.

The sharded cases (two processes on one GPU over nccl, with `NCCL_MULTI_RANK_GPU_ENABLE=1`), dense, mixture, frozen core,
and a mixture with offload, adapters and multi-token heads:

- against one unsharded process, with plain AdamW: largest weight difference 2e-9 to 4e-9, frozen core 5e-10, the last
  case 7e-5;
- stopped and resumed, with 8-bit Adam: identical to straight through;
- resume with one process: refused.

Not tested: nccl between two or more GPUs, different GPUs or hosts, more than two processes, the `xl` preset, `--shard-model`
at 32k and 128k in the trainer, and any speed-up (two processes on one GPU say nothing about it).

## Sampling documentation more often

`--docs-share 0.02` takes that share of the training windows from the documents of `scripts/data-docs.py` (documentation and
coding fundamentals) in the window's language. The rest is drawn from all documents as before, so the default 0 changes nothing.
It needs shards with `.docs.npy` marks, is saved with the run (a resume must pass the same value) and applies to every stage.
A window that starts in a short documentation document runs on into the next one, which can be code.

Documentation tokens, measured by tokenizing `data/filtered/*/docs.parquet` before dedup, and the number of passes over them in
the core schedule (3B tokens, equal language weights, so 750M per language; computed, not measured):

| Language | Documentation tokens | Passes at 0.01 | at 0.02 | at 0.05 |
|---|---|---|---|---|
| go | 3.7 M | 2.0 | 4.0 | 10.0 |
| python | 8.5 M | 0.9 | 1.8 | 4.4 |
| rust | 5.6 M | 1.3 | 2.7 | 6.7 |
| typescript | 1.7 M | 4.5 | 9.0 | 22.5 |

No value is recommended by measurement. 0.02 is a starting guess. Judging it needs an eval on prose or concepts, which does not
exist yet (the eval split is code only).

## Sampling well-kept repositories more often

`--quality-share 0.3` takes that share of the training windows from documents whose repository has 10 or more stars
(`QUALITY_MIN_STARS` in `scripts/hoardwyrm/loader.py`) and at least one test file. The default 0 changes nothing. It needs
shards with `.signals.npy`, is saved with the run like `--docs-share`, and the two shares together are at most 1.
`data-tokenize.py report` prints how many train tokens qualify; the rule is applied at load time, so changing it needs no
rebuild (but do not change it in the middle of a run that uses the share).

Share of train tokens per rule, measured on 1 in 200 repositories of `data/deduped` (2026-12-08):

| Language | 10+ stars | has tests | resolved link | 10+ stars and tests (used) |
|---|---|---|---|---|
| go | 27% | 81% | 87% | 23% |
| python | 27% | 50% | 82% | 18% |
| rust | 36% | 42% | 74% | 20% |
| typescript | 28% | 48% | 91% | 15% |

Counting "at least two of the three" was rejected: it matched 50-80% of tokens, because a paired test is also a link.
The signals are per repository and a window can run on into the next document. The threshold and the share are guesses.
The eval split is not filtered, so perplexity on it may not show a gain.

## Retrieval exercises and global layers

`--retrieval-share 0.25` puts far-back retrieval exercises into that share of the windows (`scripts/hoardwyrm/retrieval.py`):
eight constants, each defined in a small file in the first half and used with its value in the second, between the window's
own files. The window keeps its length (the end of its text makes room), and the text each step reads is the same as without
the option. Names and wording differ from those of the retrieval eval. `--global-every 2` makes every second layer global
instead of every fourth; the weights have the same shapes, so `--init-from` takes a checkpoint of either. Both are saved with
the run and must match on resume. The experiment that uses them is in `docs/eval.md` ("Retrieval experiment").

## Optional training features (benefit not measured)

Added 2026-12-08. All are off by default; with them off the model has the same weights and operations as before. Each one that
changes the model or its memory needs a probe run and the resume check before it is used. No benefit has been measured for any.

| Option | What it does | Check before use |
|---|---|---|
| `--schedule core-long` | the core curriculum over 6B tokens instead of 3B (about 8 days, estimate) | decide the budget before starting: it sets the learning rate curve |
| `--schedule core-context` | 600M tokens at 4k (60%), 32k (30%), 128k (10%), peak rate 1e-4, for a further round from a finished core (`l-core-v2`) | resume check |
| `--schedule core-retrieval` | 300M tokens at 4k (40%), then 128k (40%), then 32k (20%), peak rate 1e-4, from a finished core with `--retrieval-share` | smoke run below |
| `--anneal-share 0.6 --anneal-from 0.85` | for the last part of the run, takes this share of windows from well-kept repositories | resume check `--extras` |
| `--mtp-heads 2 --mtp-weight 0.2` | in training only, extra heads also predict later tokens | probe `--mtp-heads 2`, resume check `--extras` |
| `--compile-blocks` | `torch.compile` on every block | probe `--compile-blocks`, resume check `--extras`, compare tokens/s |
| `--adapter-rank 16` | mixture only: low-rank corrections to the shared attention projections, stored and swapped with each expert | probed training everything (`probe-results.md`, run 10); not yet with `--freeze-core` |
| `--train-final-norm` | with `--freeze-core`, also trains the last norm (it is shared, so each specialist then has its own copy of the core) | compare below |
| `--profile 5` | writes the time per operation of 5 steps to `<run>/profile.txt` | |

Only a checkpoint written by the same settings resumes. The exception is annealing: `--anneal-share` and `--anneal-from` can be
added or changed on `--resume` as long as the run has not reached the step where annealing begins (under both the old and the new
values), because every step before it is drawn the same way. A core checkpoint without adapters can start an `--adapter-rank` run
through `--init-from`.

**Specialists.** `--schedule specialist`: 300M tokens, 4k (70%), 32k (25%), 128k (5%), peak learning rate 1e-4, quality share
0.3. All of these are guesses. `--lr`, `--total-tokens` and `--quality-share` override them.

`scripts/compare-specialists.py` trains the variants for one language from one core (mixture: `full`, `frozen`, `frozen-norm`,
`frozen-adapters`; dense: `full`) and compares them with the core on perplexity and fill-in-the-middle (`docs/eval.md`). A
smaller `--total-tokens` gives an early, rough answer. To compare dense with mixture, run it once for each core.

**Averaging.** `scripts/average-checkpoints.py` averages checkpoints of one run into a file that the evals and `--init-from` can
read, but `--resume` cannot. Raise `--keep` during the run to have more than 3.

**Self-training.** `scripts/self-train-data.py` samples solutions and keeps those whose tests pass in the sandbox. It needs a
file of tasks with tests, which the project does not have yet; benchmark tasks are refused. Worth doing only once a model solves
some tasks at all.

## Profile of the 4k stage (2026-12-08)

```
.venv/bin/python scripts/train.py --name profile --preset large --mixture --profile 5 --stop-after 10
```

Large mixture, 5 steps (8 windows of 4k each) after 4 warm-up steps. GPU kernels ran for 12.7 s of the 12.95 s profiled, so the
GPU is the limit, not Python or data loading.

| GPU work | Share of kernel time |
|---|---|
| matrix multiplies | 47% |
| attention (forward 8%, backward 14%) | 22% |
| tensor copies and type conversions | 8% |
| loss softmax, forward and backward | 5% |
| everything else, mostly elementwise | 18% |

At the time of this profile, gradient checkpointing computed the forward pass twice; it is now off at 4k (`probe-results.md`,
run 11), which this table does not reflect. `--compile-blocks` mainly reduces overhead outside the matrix multiplies and
attention, so expect little from it (estimate). One short run on a cool GPU, with profiler overhead.

## 4k stage in the trainer, checkpointing off (2026-12-08)

```
.venv/bin/python scripts/train.py --name speed --preset large --mixture --log-every 1 --stop-after 20
```

| Steps | Tokens/s | Peak reserved |
|---|---|---|
| 2-10 | 15,400-15,600 | 4.74-4.75 GiB |
| 11-20 | falling from 15,300 to 13,800 | 4.75 GiB |

The peak is 0.65 GiB above the probe's (run 11) and leaves about 2.9 GiB free. The speed was still falling when the run stopped
(cause not checked, thermal throttling is likely), so the sustained rate is unknown. The resume check with `--extras` passes.

## Sustained speed, 4k stage (2026-12-08)

```
.venv/bin/python scripts/train.py --name soak --preset large --mixture --stop-after 1500
.venv/bin/python scripts/train.py --name soak --preset large --mixture --resume --stop-after 1520
nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw --format=csv -l 30 > results/gpu-soak.csv
```

RTX 4070 Laptop, foreground run (the idle runner, and so its clock cap, was not used), about 70 minutes, 1,500
steps (49M tokens).

| Steps | Tokens/s (logged every 20 steps) |
|---|---|
| 20-340 | 12,500-14,000 |
| 360-1080 | 9,800-12,000, mostly 10,300-10,700 |
| 1100-1500 | 12,600-13,100 |

Mean 11,900, median 12,500. Peak reserved 4.77 GiB. After the first minutes the GPU stayed at about 75 °C (highest 77 °C),
mostly 1605 MHz and 54 W. The slow stretch is not explained by temperature or clock, which were the same just before it, nor
by language. The cause was not checked. A checkpoint is 2.0 GB at this point.

At 11,900 tokens/s the 4k stage of the `core` schedule (2.4B tokens) takes 56 hours. The 32k and 128k stages have no
sustained measurement; the whole schedule is about 3.5 days of continuous running (estimate).

The resume from step 1500 loaded and ran 20 steps. It was not compared with an uninterrupted run.

## Idle runner with the real trainer (2026-12-08)

```
IDLE_MODE=screen-off TRAIN_COMMAND='.venv/bin/python scripts/train.py --name soak --preset large --mixture --resume' \
  IDLE_MIN_SECONDS=30 scripts/idle-runner.sh
```

Started with the screen off, resumed from step 1520, capped the GPU clock at 600 MHz (the `GPU_CLOCK_LIMIT` in use), and on
SIGTERM saved step 1592 within 2 seconds and removed the cap. Under the cap it logged 5,400-5,500 tokens/s (three log
lines, about 6 minutes), less than half the uncapped rate. At that rate the `core` schedule needs about 7.5 days of screen-off
time (estimate). A `SubprocPool unclean exit` warning from torch appeared at the stop; the checkpoint was written after it.

## Resume inside the 128k stage (2026-12-08)

```
.venv/bin/python tests/resume-check.py --long
```

Large mixture, 4 steps at 128k with activation offload, a different expert each step. A run stopped after step 2 and resumed
ends with weights identical to an uninterrupted run (largest difference 0.0), and every step's loss and gradient norm match.

## Core run, step 9,919 (2026-12-09)

```
.venv/bin/python scripts/train.py --name l-core --preset large --mixture --docs-share 0.01 --resume   # through the idle runner, clock cap 1400 MHz
.venv/bin/python scripts/eval.py --checkpoint checkpoints/l-core/step-00009919.pt
```

325M of 3B tokens, all in the 4k stage. Logged speed was steady at about 11,400 tokens/s (minimum 10,900 over 495 log
entries), peak reserved 4.77 GiB. Training loss fell from 6.4 (steps 1-500) to about 1.4 (last 500 steps).

Held-out eval, 64 windows of 4096 tokens per language, against the mean training loss of the last 100 log entries:

| Language | Held-out loss | Perplexity | Training loss |
|---|---|---|---|
| go | 1.352 | 3.86 | 1.263 |
| python | 1.717 | 5.57 | 1.703 |
| rust | 1.307 | 3.70 | 1.319 |
| typescript | 1.516 | 4.55 | 1.489 |

Held-out and training loss agree within 0.09, so there is no sign of memorising the training text. The `s-smoke` baseline
(53M params, 50M tokens) was 3.7 to 4.4 on the same split.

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

Repeated 2026-12-08 after the optional features were added: dense and mixture, and with `--extras` annealing, multi-token
heads, compiled blocks and adapters. All identical. `tests/loader-test.py` and `tests/tools-test.py` pass.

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

## Annealing added to the core run (2026-12-10)

```
.venv/bin/python tests/resume-check.py --extras
```

`l-core` was started without annealing; `--anneal-share 0.6` is to be added on resume (from 85% of the steps, step 76,069 of
89,493, inside the 32k stage). All resume cases pass on the tiny preset, and a run that gets annealing at step 3 ends with
weights identical to one that had it from step 0. Adding it after annealing should have begun is refused.

A second sampler opens every shard again, which would have passed the default limit of 1024 open files with the 394 training
shards, so the loader now shares one memory map per shard. Both samplers at 4k, 32k and 128k then hold 399 open files.

The 0.6 share is a guess and the benefit is not measured. The eval split is not filtered, so perplexity may not show it.

## Not tested yet

- A training run with `--docs-share` or `--quality-share`.
- A real training run with any optional feature above (they pass the resume check on the tiny preset), and every eval tool other than
  perplexity.
- Exactness of a resume with the `small` or `base` presets, or in the 32k stage.
- Expert training (`--freeze-core`, `--init-from`).
- The idle runner as a systemd service.
