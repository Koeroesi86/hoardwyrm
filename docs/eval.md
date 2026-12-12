# Evaluation tools

`scripts/eval.py` without `--pool` has been run. The rest was written on 2026-12-08; see the trial run at the end for what has been
tried since.

## Perplexity: `scripts/eval.py`

Mean loss on held-out repositories. `--pool quality` restricts it to documents of repositories with 10 or more stars and tests
(the rule of `--quality-share`, `docs/training.md`), to see whether weighting quality helps on that kind of code. Compare only
numbers made with the same `--pool`, `--seq-len` and `--windows`.

`--core-dtype fp32|bf16|int8|nf4` stores the core's linear layers in that format before evaluating (needs bitsandbytes for int8 and nf4),
to measure what quantization costs in loss (`docs/probe-local-half.md`). The default, fp32, is the earlier behaviour. Compare only runs
of the same checkpoint and the same `--seq-len` and `--windows`; the JSON records `coreDtype`.

## Fill-in-the-middle: `scripts/eval-fim.py`

One line is removed from a file of an eval repository (from `data/packed`) and the model writes it back, given the text before
and after. Reported per language: exact match of the greedy completion, and the loss of the true line. The tasks are the same on
every run while `data/packed`, `--tasks` and `--seq-len` stay the same, so a data rebuild changes them.

## Long-context retrieval: `scripts/eval-retrieval.py`

Whole files from eval repositories (the training document format) fill the context. One extra file is hidden in them at a given
depth and defines a constant under a random name (`SEED_RABGG = 66173`). The text ends with a test file that imports the constant
and compares it with a number; the model has to write the number. Per language, context length and depth it reports the exact
match of the greedy completion and the loss of the true value in nats. The control is the same text without the hidden file: its
loss is the cost of guessing a random 5-digit number, so the gap to the other columns is what the model took from the context.
Each case is one forward pass (exact match is read from the same pass: greedy decoding writes the value exactly when every token
is the most likely one), so there is no generation and no KV cache involved. The cases depend only on language and index, so
runs are comparable. Defaults: 10 cases, lengths 4096, 32768 and 131072, depths 0, 0.25, 0.5, 0.75, 1.

```
.venv/bin/python scripts/eval-retrieval.py --checkpoint checkpoints/<run>/step-XXXXXXXX.pt
```

Contexts longer than the model has been trained on are expected to fail, so use 4096 only until the 32k and 128k stages have run
(`--lengths 4096`). Runtime and the memory of a 128k forward pass without training state are not measured yet.

## Repository-level completion: `scripts/eval-repo.py`

One line of a file of an eval repository (one task per repository, `data/packed`) is written back from the file's beginning, with
three kinds of context in front of it: `none` (nothing), `repo` (the other files of the repository that fit, the ones nearest in the
directory tree last, next to the file) and `foreign` (the same number of tokens of files of other eval repositories, the control:
any code in front helps a little). The line to write starts with the line break that ends the previous line and ends with its own,
because an indented line's first token usually merges with the line break and cannot be split off (on a CPU trial 8 of 12 Go
tasks were lost that way when the line started after the break). One forward pass gives the loss and the exact match of the
greedy line. "Cross-file" tasks use an identifier that is not in the file before the line and is in one to three other files of the
repository (a rough CrossCodeEval-style criterion); the task builder takes such a line when the file has one. Most tasks qualify
(11 of 12 for Python and 12 of 12 for Go in the CPU trial), so the split between all and cross-file tasks is weak. Repositories in
the eval pool are small: at a context length of 32768 the repo context averaged 5.7k (Go) to 7.1k (Python) tokens, so longer lengths
test the context a repository has, not a full window. The table prints the mean prompt tokens.

```
.venv/bin/python scripts/eval-repo.py --checkpoint checkpoints/<run>/step-XXXXXXXX.pt          # 100 tasks, lengths 4096 and 32768
```

How to read it: `repo` below `none` and below `foreign` in loss means the model uses the repository, not just any code. Tested on the CPU
(`tests/tools-test.py`; an untrained tiny model gives about ln 32768 = 10.4 for every condition), then run on the core, below.

### Repository-level completion on the core run, step 9,919

`.venv/bin/python scripts/eval-repo.py --checkpoint checkpoints/l-core/step-00009919.pt` (100 tasks per language, 98 for Python;
lengths 4096 and 32768; the 4k stage, so 32768 is beyond what the model has seen). Loss of the true line in nats, all tasks
(cross-file tasks are 91-97 of each 100 and give the same picture); exact match in brackets. Run on 2026-12-09, `results/repo-20261209-072936.json`.

| language | context | 4096: prompt tokens | 4096 | 32768: prompt tokens | 32768 |
|---|---|---:|---:|---:|---:|
| go | none | 429 | 1.67 (6%) | 431 | 1.67 (6%) |
| go | repo | 2,755 | 1.40 (9%) | 7,868 | 1.40 (8%) |
| go | foreign | 2,672 | 1.69 (5%) | 6,412 | 1.70 (5%) |
| python | none | 458 | 2.34 (0%) | 512 | 2.34 (0%) |
| python | repo | 2,700 | 2.05 (0%) | 6,906 | 2.07 (0%) |
| python | foreign | 2,609 | 2.38 (0%) | 6,070 | 2.37 (0%) |
| rust | none | 572 | 2.20 (0%) | 632 | 2.20 (0%) |
| rust | repo | 2,845 | 1.90 (0%) | 10,206 | 1.88 (0%) |
| rust | foreign | 2,724 | 2.22 (0%) | 8,939 | 2.24 (0%) |
| typescript | none | 318 | 2.15 (1%) | 539 | 2.16 (1%) |
| typescript | repo | 2,559 | 1.72 (2%) | 6,230 | 1.75 (2%) |
| typescript | foreign | 2,478 | 2.20 (0%) | 5,158 | 2.21 (0%) |

- The repository helps: the loss of the line falls by 0.27 (go), 0.29 (python), 0.30 (rust) and 0.43 (typescript) nats against no context. Foreign files do not help (they are 0.02-0.05 worse than none), so the gain comes from the repository's own files, not from having code in front.
- Exact match is low (go 6% to 9%, typescript 1% to 2%, python and rust 0% in every condition), as with fill-in-the-middle: the loss moves, the exact rate does not yet.
- More repository text at 32768 (6-10k tokens instead of 2.5-3k) gives no further gain: the loss is the same or up to 0.03 worse. Expected for a model that has only seen 4k windows; repeat after the 32k stage.
- The gap between all and cross-file tasks is small because nearly every task qualifies (see above), so this table does not show whether the model uses the specific identifier a line needs. Only the repository-versus-foreign gap is evidence of use.

## pass@1: `scripts/eval-pass.py`

`fetch` downloads HumanEval and the TypeScript, Go and Rust translations of MultiPL-E into `data/benchmarks/tasks/`; `run`
generates one greedy solution per task and runs its tests. `check` runs HumanEval's reference solutions the same way: they should
all pass, so a failure points at the sandbox or the program building, not at a model. It covers Python only (the MultiPL-E files
have no solutions). On 2026-12-08 all 164 passed on the training laptop. The MultiPL-E columns the script reads (`name`, `prompt`, `tests`,
`stop_tokens`) exist in the TypeScript, Go and Rust files (checked 2026-12-08).

Generated code only runs inside bubblewrap (`scripts/hoardwyrm/sandbox.py`): no network, no home directory, a private `/tmp`,
a time limit. There is no memory limit. Toolchains outside `/usr` are passed with `--toolchain`. `run` first checks a trivial
program per language, so a missing toolchain stops it instead of counting as failures.

## Generation speed

Generation uses a KV cache (`scripts/hoardwyrm/decode.py`, used through `generate.py`). Global layers keep K/V for every
position, sliding layers keep a ring of `window` positions. The prompt is prefilled with FlexAttention (padded to a multiple of
1024); each new token is one SDPA step. On CPU with tiny models the cached logits match a full pass (`DecodeTest` in
`tests/tools-test.py`, max difference below 0.05, ring wrap and adapters included). Measure it with
`.venv/bin/python scripts/decode-bench.py --checkpoint checkpoints/<run>/step-XXXXXXXX.pt --compare`.
The cache for `large` at 131072 is about 0.4 GiB (arithmetic, not measured).

### Decoder on the core run, step 9,919 (2026-12-09)

`l-core` was training in the background on the same GPU (clock cap 1400), so speeds are likely lower than an idle card
(not separately measured). 64 new tokens per row; the model alone takes 0.63 GiB. Results: `results/decode-20261209-074601.json`.

| prompt tokens | prompt pass | decode tokens/s | peak GiB |
|---:|---:|---:|---:|
| 1,024 | 0.02 s | 216.8 | 0.97 |
| 32,768 | 0.74 s | 207.3 | 1.72 |
| 131,072 | 5.65 s | 141.2 | 4.17 |

Cached greedy decoding against the slow recompute decoder: 48 of 48 tokens equal. The resume check
(`tests/resume-check.py`) passes after the `Block.run` refactor (dense and mixture, stopped at 3 and 7, difference 0).
The 128k peak is dominated by the prompt pass, not the cache; it was not split further.

## Trial run on CPU (2026-12-08)

To find bugs, not to measure quality: `s-smoke` (53M parameters, 50M training tokens), CPU build of PyTorch 2.15, the scripts'
functions called from a temporary driver because the scripts themselves require CUDA.

| Fill-in-the-middle, 10 tasks | go | python | rust | typescript |
|---|---|---|---|---|
| exact match | 0% | 0% | 0% | 0% |
| loss of the true line | 3.40 | 5.25 | 4.54 | 3.96 |
| `eval.py` loss, GPU run of 2026-12-07, for scale | 3.67 | 4.43 | 3.66 | 4.03 |

The losses are in the range of the plain held-out loss (random weights give about 10.4), and the prompt layout matches
`data-tokenize.py`. The completions are mostly wrong, often one repeated token.

pass@1: `fetch` wrote 164 Python, 159 TypeScript, 154 Go and 156 Rust tasks, and programs were generated for 3 tasks per
language. **They were not executed** (no bubblewrap there). The `check` run above has since covered the sandbox and the Python
test programs.

On the GPU, `eval-pass.py run --checkpoint checkpoints/s-smoke/step-00001491.pt --languages python typescript rust
--limit 5` (node 26 passed with `--toolchain`) then ran end to end: 0 of 5 solved in each language. The TypeScript and Rust
toolchains work in the sandbox; their task test programs have no reference solutions to check them with. Go is not installed.

## Retrieval, CPU trial (2026-12-09)

To find bugs: `s-smoke` (53M parameters), CPU, 3 cases, lengths 2048 and 4096, depths 0, 0.5, 1. Exact match was 0% everywhere.
Loss in nats, control against the hidden file right before the question (depth 1): python 4.13 against 3.59 at 2048 and 4.36
against 3.77 at 4096; go 4.29 against 3.64 and 4.12 against 3.70. At depths 0 and 0.5 the loss equalled the control. So the eval
sees a small model use a fact that is a few tokens back and not one far back, which is what such a model should do; three cases
say nothing more than that. The new tests are in `tests/tools-test.py`.

## Retrieval on the core run, step 9,919 (2026-12-09)

```
.venv/bin/python scripts/eval-retrieval.py --checkpoint checkpoints/l-core/step-00009919.pt --lengths 4096
.venv/bin/python scripts/eval-retrieval.py --checkpoint checkpoints/l-core/step-00009919.pt --lengths 131072 --tasks 1 --languages python
```

`l-core`, 10 cases per language at 4096 (exact match / loss in nats). Uniform guessing of the 5 digits would cost about 1.9 nats
per value token (5 ln 10 / 6, computed); the control is above that because the model guesses with confidence.

| 4096 | control | depth 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|---|
| python | 0% / 3.06 | 0% / 1.42 | 0% / 1.07 | 0% / 1.13 | 0% / 1.06 | 20% / 0.62 |
| typescript | 0% / 3.22 | 0% / 1.68 | 0% / 1.26 | 0% / 1.19 | 0% / 1.06 | 0% / 0.71 |
| go | 0% / 2.66 | 0% / 0.94 | 50% / 0.59 | 40% / 0.58 | 70% / 0.46 | 50% / 0.44 |
| rust | 0% / 2.56 | 0% / 1.42 | 10% / 1.05 | 0% / 1.03 | 0% / 0.94 | 20% / 0.54 |

At 4096 the model uses the hidden file at every depth (loss 1 to 1.7 against 2.6 to 3.2), but it rarely copies the whole number
exactly, except in Go. At 131072 (one Python case, not a result, only that the run works) the loss was 3.5 at every depth up to
0.75, the same as the control, and 0.47 with exact match when the file was right before the question: the model has not learned
to look far back yet, as expected before the 32k and 128k stages. The 128k forward pass ran on the laptop; its memory and time
were not recorded. Results: `results/retrieval-20261209-065318.json` and `-065408.json`.

## Fill-in-the-middle on the core run, step 9,919 (2026-12-09)

```
.venv/bin/python scripts/eval-fim.py --checkpoint checkpoints/l-core/step-00009919.pt
```

`l-core` (large mixture, 325M training tokens), 200 lines per language from eval repositories, laptop GPU.

| Language | Tasks | Exact match | Line loss |
|---|---|---|---|
| go | 200 | 4.0% | 1.616 |
| python | 199 | 1.0% | 2.134 |
| rust | 199 | 2.5% | 1.851 |
| typescript | 200 | 2.5% | 1.831 |

Exact match is 2 to 8 lines per language, too few to rank languages. The loss is the steadier number. The CPU trial on
`s-smoke` (10 tasks per language) had exact 0% and line loss 3.4 to 5.3, so the model fills in lines better than the small one
did; the two runs differ in task count, so this is a rough comparison. Results: `results/fim-20261209-062424.json`.

## Core run at step 32,652 (2026-12-10)

`l-core` (large mixture, 1,070M of 3,000M training tokens, still in the 4k stage), laptop GPU, trainer stopped. Same commands
and defaults as the step 9,919 runs above, on a hard link of `checkpoints/l-core/step-00032652.pt`.

Held-out loss and fill-in-the-middle (step 9,919 → 32,652). Results: `results/eval-20261210-193947.json`, `results/fim-20261210-194311.json`.

| language | held-out loss | FIM line loss | FIM exact match |
|---|---|---|---|
| go | 1.352 → 1.132 | 1.616 → 1.104 | 4.0% → 16.5% |
| python | 1.717 → 1.520 | 2.134 → 1.741 | 1.0% → 6.5% |
| rust | 1.307 → 1.079 | 1.851 → 1.326 | 2.5% → 9.0% |
| typescript | 1.516 → 1.248 | 1.831 → 1.329 | 2.5% → 8.5% |

Retrieval at 4096, 10 cases per language (exact match / loss in nats). Results: `results/retrieval-20261210-194342.json`.

| 4096 | control | depth 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|---|
| python | 0% / 2.64 | 0% / 0.89 | 0% / 0.81 | 20% / 0.62 | 40% / 0.54 | 70% / 0.36 |
| typescript | 0% / 3.27 | 0% / 1.24 | 0% / 1.00 | 20% / 0.70 | 20% / 0.61 | 20% / 0.39 |
| go | 0% / 2.88 | 30% / 0.53 | 60% / 0.33 | 80% / 0.25 | 80% / 0.19 | 90% / 0.12 |
| rust | 0% / 2.60 | 0% / 1.13 | 10% / 0.82 | 10% / 0.71 | 20% / 0.48 | 100% / 0.17 |

Repository-level completion at 4096, loss of the true line in nats (all tasks). The 32768 rows are within 0.04 of these.
Results: `results/repo-20261210-201305.json`.

| language | none | repo | foreign | gain from repo (at step 9,919) |
|---|---|---|---|---|
| go | 1.44 | 1.17 | 1.44 | 0.27 (0.27) |
| python | 2.15 | 1.85 | 2.19 | 0.30 (0.29) |
| rust | 1.99 | 1.68 | 2.02 | 0.31 (0.30) |
| typescript | 1.94 | 1.56 | 2.04 | 0.38 (0.43) |

pass@1, first full run (greedy, `--toolchain` node 26; Go not installed). Results: `results/pass-20261210-202322.json`
(Python, TypeScript) and `results/pass-20261210-203019.json` (Rust).

| language | tasks | pass@1 |
|---|---:|---:|
| python | 164 | 0.0% |
| typescript | 159 | 1.3% (2 tasks: `strlen`, `add`) |
| rust | 156 | 0.0% |

The first Rust run reported 14.1%, which was wrong: the runner compiled with `rustc --test`, which does not run `main()`, where
the MultiPL-E assertions are, so every program that compiled passed (the Rust list in `pass-20261210-202322.json` is invalid).
Fixed in `scripts/hoardwyrm/sandbox.py`; a failing assertion now fails in Rust, Python and TypeScript.

Conclusion: next-token loss, line completion and use of nearby context all improved clearly; the model still cannot solve
benchmark tasks, and the extra gain from repository files is unchanged.

## Reasoning probes: `scripts/eval-reasoning.py`

Two probes, each one forward pass per score. **Output prediction**: a small generated Python function and `assert f(7) ==`;
the model writes the value. The control hides the function body. **Bug spotting**: a line of an eval repository and a copy
with one operator swapped; the model picks the more likely one (guessing: 50%). The control drops the file before the line.
pass@N is separate: `scripts/eval-pass.py run --samples N` (not run yet).

### Core run at step 44,699 (2026-12-11)

```
python scripts/eval-reasoning.py --checkpoint results/reasoning-ckpt/step-00044699.pt --device cpu --tasks 50 --seq-len 512
```

`l-core`, 50 tasks per row, CPU build of PyTorch 2.15 (a hard link of `checkpoints/l-core/step-00044699.pt`). Results:
`results/reasoning-20261211-155718.json`. The default `--seq-len` is 1024, so compare only with runs at 512.

| output prediction | exact | exact, body hidden | loss | loss, body hidden |
|---|---:|---:|---:|---:|
| copy | 50% | 74% | 0.61 | 0.60 |
| add | 0% | 0% | 1.68 | 1.85 |
| chain | 0% | 2% | 1.69 | 1.78 |
| branch | 0% | 0% | 1.51 | 1.72 |
| loop | 0% | 0% | 1.56 | 1.69 |
| index | 0% | 0% | 1.22 | 2.13 |

| bug spotting | with file | line only |
|---|---:|---:|
| go | 92% | 92% |
| python | 74% | 72% |
| rust | 86% | 74% |
| typescript | 90% | 86% |

Conclusion: the model does not compute results. With the body hidden it copies the argument more often (74%) than when it
can read `return x` (50%), so the "copy" row is a habit of asserts, not reading. The lower loss with the body visible in the
other rows, most for `index` (the answer is written in the body), shows it takes something from the code, but not enough to
get an answer right. Bug spotting is well above chance but almost the same without the file, so it mostly knows which
operator is usual. Rust is the one gap (12 points, 6 of 50 tasks), too few tasks to rely on.
