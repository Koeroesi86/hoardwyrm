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

`--wording trained` asks with the wording of the training exercises (first one per language, `scripts/hoardwyrm/retrieval.py`)
and the same unseen names; the default, `held-out`, is the wording above, which training never plants.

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
a time limit, and a 4 GiB data limit per process (added 2026-12-16 after a generated program took 8.7 GiB). The limit is per process, so a program that starts many can still use more. Toolchains outside `/usr` are passed with `--toolchain`. `run` first checks a trivial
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

## Core run finished, step 89,493 (2026-12-16)

`l-core` (large mixture, 3B training tokens: 4k, 32k and 128k stages), laptop GPU at a 1000 MHz clock cap, trainer stopped.
`checkpoints/l-core/step-00089493.pt`, default settings unless stated, on `data/shards` and `data/packed`. Logs:
`results/core-final/`; JSON: `results/*-20261216-*.json`.

Two runs were killed for lack of memory and the missing parts rerun. The first kill (repo completion) was a system-wide
shortage with other programs open. The second (pass@1) was a generated program that took 8.7 GiB; the sandbox now limits data
to 4 GiB per process.

### Held-out loss

4k uses 64 windows per language, 32k 16 and 128k 4. Each length reads different documents, so do not compare lengths, and the
128k rows rest on very few windows.

4k:

```
language          tokens     loss   perplexity
go               262,144    0.964         2.62
python           262,144    1.282         3.60
rust             262,144    0.886         2.42
typescript       262,144    1.105         3.02
```

32k:

```
language          tokens     loss   perplexity
go               524,288    0.805         2.24
python           524,288    0.992         2.70
rust             524,288    0.976         2.65
typescript       524,288    0.872         2.39
```

128k:

```
language          tokens     loss   perplexity
go               524,288    0.612         1.84
python           524,288    1.195         3.30
rust             524,288    0.792         2.21
typescript       524,288    0.662         1.94
```

4k loss from step 32,652: go 1.132 to 0.964, python 1.520 to 1.282, rust 1.079 to 0.886, typescript 1.248 to 1.105.

### Long-context retrieval

4k:

```
python   (exact match / loss in nats; the control has no hidden file)
length          control       depth 0    depth 0.25     depth 0.5    depth 0.75       depth 1
4096           0% / 2.58     70% / 0.41     50% / 0.44     80% / 0.35     80% / 0.33    100% / 0.18

typescript   (exact match / loss in nats; the control has no hidden file)
length          control       depth 0    depth 0.25     depth 0.5    depth 0.75       depth 1
4096           0% / 3.15     70% / 0.22     70% / 0.25    100% / 0.21     80% / 0.25     30% / 0.28

go   (exact match / loss in nats; the control has no hidden file)
length          control       depth 0    depth 0.25     depth 0.5    depth 0.75       depth 1
4096           0% / 2.61    100% / 0.11     90% / 0.16     90% / 0.17     90% / 0.17     90% / 0.14

rust   (exact match / loss in nats; the control has no hidden file)
length          control       depth 0    depth 0.25     depth 0.5    depth 0.75       depth 1
4096           0% / 2.58     20% / 0.82     40% / 0.74     60% / 0.63     60% / 0.53     90% / 0.29
```

32k:

```
python   (exact match / loss in nats; the control has no hidden file)
length          control       depth 0    depth 0.25     depth 0.5    depth 0.75       depth 1
32768          0% / 2.64      0% / 2.39      0% / 1.79      0% / 1.35      0% / 1.03     80% / 0.23

typescript   (exact match / loss in nats; the control has no hidden file)
length          control       depth 0    depth 0.25     depth 0.5    depth 0.75       depth 1
32768          0% / 3.10      0% / 2.46      0% / 1.55     10% / 0.99     10% / 0.81     30% / 0.34

go   (exact match / loss in nats; the control has no hidden file)
length          control       depth 0    depth 0.25     depth 0.5    depth 0.75       depth 1
32768          0% / 2.75      0% / 2.26      0% / 1.24     30% / 0.70     50% / 0.43    100% / 0.11

rust   (exact match / loss in nats; the control has no hidden file)
length          control       depth 0    depth 0.25     depth 0.5    depth 0.75       depth 1
32768          0% / 2.57      0% / 2.49      0% / 2.23      0% / 1.91      0% / 1.54     90% / 0.26
```

128k:

```
python   (exact match / loss in nats; the control has no hidden file)
length          control       depth 0    depth 0.25     depth 0.5    depth 0.75       depth 1
131072         0% / 2.65      0% / 2.65      0% / 2.65      0% / 2.62      0% / 2.37     60% / 0.27

typescript   (exact match / loss in nats; the control has no hidden file)
length          control       depth 0    depth 0.25     depth 0.5    depth 0.75       depth 1
131072         0% / 3.23      0% / 3.23      0% / 3.22      0% / 3.17      0% / 2.69     30% / 0.35

go   (exact match / loss in nats; the control has no hidden file)
length          control       depth 0    depth 0.25     depth 0.5    depth 0.75       depth 1
131072         0% / 2.75      0% / 2.75      0% / 2.74      0% / 2.71      0% / 2.34    100% / 0.12

rust   (exact match / loss in nats; the control has no hidden file)
length          control       depth 0    depth 0.25     depth 0.5    depth 0.75       depth 1
131072         0% / 2.55      0% / 2.56      0% / 2.55      0% / 2.54      0% / 2.41     80% / 0.28
```

At 4k the fact is used at every depth. At 32k it is used weakly far back. At 128k only a fact right before the question is
copied; at depth 0.5 and lower the loss is within 0.1 nats of the control. The 128k stage was 3% of the tokens and 3 of 12
layers are global; this eval cannot tell which of the two limits it.

### Fill-in-the-middle

```
language       tasks    exact     loss
go               200    27.5%    0.896
python           199    13.1%    1.340
rust             199    21.1%    1.020
typescript       200    15.5%    1.078
```

Exact match from step 32,652: go 16.5% to 27.5%, python 6.5% to 13.1%, rust 9.0% to 21.1%, typescript 8.5% to 15.5%.

### Repository-level completion

```
go   (exact match / loss in nats)
length  context     prompt      all                cross-file
4096    none           429    100   8.0% / 1.23      96   8.3% / 1.23
4096    repo         2,755    100  12.0% / 1.00      96  12.5% / 0.98
4096    foreign      2,672    100   8.0% / 1.25      96   8.3% / 1.25
32768   none           431    100   8.0% / 1.23      96   8.3% / 1.23
32768   repo         7,868    100  12.0% / 0.92      96  12.5% / 0.90
32768   foreign      6,412    100   8.0% / 1.25      96   8.3% / 1.25

python   (exact match / loss in nats)
length  context     prompt      all                cross-file
4096    none           458     98   0.0% / 1.88      91   0.0% / 1.93
4096    repo         2,700     98   0.0% / 1.63      91   0.0% / 1.66
4096    foreign      2,609     98   0.0% / 1.91      91   0.0% / 1.96
32768   none           512     98   0.0% / 1.87      91   0.0% / 1.92
32768   repo         6,906     98   0.0% / 1.58      91   0.0% / 1.61
32768   foreign      6,070     98   0.0% / 1.90      91   0.0% / 1.95

rust   (exact match / loss in nats)
length  context     prompt      all                cross-file
4096    none           572    100   1.0% / 1.74      97   1.0% / 1.75
4096    repo         2,845    100   2.0% / 1.50      97   2.1% / 1.50
4096    foreign      2,724    100   1.0% / 1.78      97   1.0% / 1.78
32768   none           632    100   1.0% / 1.74      97   1.0% / 1.74
32768   repo        10,206    100   2.0% / 1.41      97   2.1% / 1.40
32768   foreign      8,939    100   1.0% / 1.78      97   1.0% / 1.78

typescript   (exact match / loss in nats)
length  context     prompt      all                cross-file
4096    none           318    100   2.0% / 1.79      93   1.1% / 1.85
4096    repo         2,559    100   4.0% / 1.43      93   3.2% / 1.47
4096    foreign      2,478    100   2.0% / 1.85      93   1.1% / 1.91
32768   none           539    100   2.0% / 1.80      93   1.1% / 1.85
32768   repo         6,230    100   5.0% / 1.40      93   4.3% / 1.44
32768   foreign      5,158    100   1.0% / 1.84      93   0.0% / 1.90
```

Repository files lower the line loss in every language and foreign files do not. Unlike earlier runs, the 32768 setting is at
least as good as 4096 everywhere.

### pass@1

```
python         164 tasks   pass@1 0.0%
typescript     159 tasks   pass@1 2.5%
rust           156 tasks   pass@1 1.9%
```

Step 32,652: python 0.0%, typescript 1.3%, rust 0.0%. Go is not installed. This run is the first with the sandbox data limit.

### Reasoning probes

```
output copy     exact  90.0% (hidden  98.0%)   loss  0.470 (hidden  0.456)
output add      exact   0.0% (hidden   0.0%)   loss  1.550 (hidden  1.692)
output chain    exact   2.0% (hidden   2.0%)   loss  1.594 (hidden  1.699)
output branch   exact   2.0% (hidden   0.0%)   loss  1.384 (hidden  1.589)
output loop     exact   0.0% (hidden   0.0%)   loss  1.458 (hidden  1.587)
output index    exact   4.0% (hidden   0.0%)   loss  1.123 (hidden  2.104)
bug    go           50 tasks   with file  94.0%   line only  92.0%
bug    python       50 tasks   with file  86.0%   line only  78.0%
bug    rust         50 tasks   with file  76.0%   line only  68.0%
bug    typescript   50 tasks   with file  94.0%   line only  92.0%
```

Run on the GPU with `--tasks 50 --seq-len 512` (step 44,699 ran on the CPU). The model still does not compute results. Copying
rose from 50% to 90% exact. Bug spotting with the file, against step 44,699: go 92% to 94%, python 74% to 86%, typescript 90%
to 94%, rust 86% to 76% (50 tasks per row, so small differences are noise).

### Conclusion

Loss, line completion and use of nearby and repository context improved. Solving tasks did not move in a meaningful way, and the
model cannot yet use facts far back in a 128k window. `l-core-v2` uses the `core-context` schedule (more 32k and 128k tokens)
to test whether more practice helps.

## `l-core-v2` finished, step 16,937 (2026-12-19)

A further 600M tokens on the finished `l-core` with `--schedule core-context` (4k 360M, 32k 180M, 128k 60M tokens; `l-core`
itself had 510M at 32k and 90M at 128k). Same commands and settings as for `l-core` above, 1000 MHz clock cap, trainer stopped,
all ten evals exit 0 in 1 h 44 min. Script and logs: `results/core-v2-final/`; JSON: `results/*-20261219-*.json`.

### Retrieval: worse far back

The control loss (no hidden file) also fell, so compare the gain over the control (control minus loss, nats). Mean of the four
languages, 10 cases each, computed from the tables in the logs:

| length, run | depth 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---:|---:|---:|---:|---:|
| 32k `l-core` | 0.37 | 1.06 | 1.53 | 1.81 | 2.53 |
| 32k `l-core-v2` | 0.11 | 0.43 | 0.93 | 1.49 | 2.31 |
| 128k `l-core` | 0.00 | 0.00 | 0.04 | 0.34 | 2.54 |
| 128k `l-core-v2` | 0.00 | 0.00 | 0.02 | 0.15 | 2.32 |

The raw loss at 32k depth 0.5 and 0.75 rose in every language, although the control fell; at 128k depth 0.75
it rose in all but Python. At 4k, Rust got
worse (exact match 20-90% to 0-60% across depths); the other languages still use the fact at every depth.

### Everything else: about the same

| measure (go / python / rust / typescript) | `l-core` | `l-core-v2` |
|---|---|---|
| held-out loss, 4k | 0.964 / 1.282 / 0.886 / 1.105 | 0.951 / 1.275 / 0.895 / 1.090 |
| held-out loss, 32k | 0.805 / 0.992 / 0.976 / 0.872 | 0.797 / 0.987 / 0.988 / 0.861 |
| held-out loss, 128k (few windows) | 0.612 / 1.195 / 0.792 / 0.662 | 0.608 / 1.192 / 0.800 / 0.649 |
| FIM exact match, % | 27.5 / 13.1 / 21.1 / 15.5 | 28.0 / 13.6 / 20.1 / 18.5 |
| FIM line loss | 0.896 / 1.340 / 1.020 / 1.078 | 0.863 / 1.316 / 1.025 / 1.076 |
| bug spotting with file, % | 94 / 86 / 76 / 94 | 92 / 90 / 86 / 96 |

Repository-level completion is within 0.03 nats of `l-core`. pass@1 is unchanged (Python 0.0%, TypeScript 2.5%, Rust 1.9%).
Output prediction still computes nothing beyond copying (copy 90% to 100%).

### Conclusion

More practice with this schedule did not teach far-back retrieval; it got weaker. Why is not known. Untested suspects: natural
code rarely rewards looking far back, and only 3 of 12 layers are global.

## Retrieval experiment (written and tested 2026-12-19, all three arms trained and evaluated the same day)

Question: can the model learn to look far back in 32k if the training data demands it, and does it need more global layers?
Each arm continues `l-core-v2` with 50M tokens at 32k (`--schedule retrieval`, learning rate 1e-4).

| arm | exercises (`--retrieval-share`) | global layers | training time (estimate) |
|---|---|---|---|
| `retrieval-c` (control) | 0 | 3 of 12 | 2.2 h |
| `retrieval-a` | 0.25 | 3 of 12 | 2.2 h |
| `retrieval-b` | 0.25 | 6 of 12 (`--global-every 2`) | 2.8 h |

```
base="--preset large --mixture --docs-share 0.01 --data data/v2/shards --schedule retrieval --init-from checkpoints/l-core-v2/step-00016937.pt --resume"
scripts/py.sh scripts/train.py --name retrieval-c $base
scripts/py.sh scripts/train.py --name retrieval-a $base --retrieval-share 0.25
scripts/py.sh scripts/train.py --name retrieval-b $base --retrieval-share 0.25 --global-every 2
```

Then, for each arm and for `l-core-v2`: `eval-retrieval.py --lengths 32768 --tasks 50`, once with each `--wording`, and
`eval.py --seq-len 32768 --windows 16`.

Fixed before running (the thresholds are choices, not derived): an arm succeeds if the held-out gain over the control at the
farthest depth (depth 0; 0.11 nats for `l-core-v2` with 10 cases) is at least 1.0, and its ordinary held-back loss is at most
0.02 worse than `l-core-v2`'s.

- A succeeds: the data was the problem.
- Only B succeeds: it needs more global layers.
- C improves too: training at 32k only did it; judge A and B against C.
- Neither: inconclusive. B's three switched layers have little time to adapt, so this is weak evidence against more layers.

Success on planted exercises does not show that retrieval in real repositories got better, and nothing here tests 128k.

### Result (2026-12-19)

Held-out wording, 32k, 50 cases per language. Gain is the loss without the hidden file minus the loss with it at depth 0, in nats
(exact match at depth 0 in brackets). Held-back loss is `eval.py --seq-len 32768 --windows 16`.

| model | python | typescript | go | rust | mean gain | held-back loss, mean (vs `l-core-v2`) |
|---|---|---|---|---|---|---|
| `l-core-v2` | 0.11 (0%) | 0.20 (0%) | 0.13 (0%) | 0.06 (0%) | 0.13 | 0.908 |
| `retrieval-c` | 0.10 (0%) | 0.19 (0%) | 0.13 (0%) | 0.08 (0%) | 0.13 | 0.943 (+0.034) |
| `retrieval-a` | 1.42 (34%) | 2.15 (50%) | 1.96 (48%) | 1.40 (14%) | 1.73 | 0.943 (+0.035) |
| `retrieval-b` | 1.52 (50%) | 2.18 (50%) | 2.03 (46%) | 1.44 (20%) | 1.79 | 0.942 (+0.034) |

- A and B pass the gain condition in every language and the control does not move: the exercises caused it, not the extra training.
- Neither passes the loss condition (at most 0.02 worse than `l-core-v2`), so by the rule as written neither arm succeeds. The
  control is just as much worse, so neither the exercises nor the global layers caused that; the cause is untested.
- B is only 0.06 nats above A: these results give no reason to add global layers.
- The `--wording trained` runs have not been run (left for later). This is about planted exercises only, at 32k.
- The GPU clock cap was 1000 MHz at first, then raised and removed during the held-out runs.

### Full eval set on `retrieval-a` (2026-12-20)

Same ten evals, commands and 1000 MHz clock cap as for `l-core-v2`, all exit 0 in 1 h 44 min. Script and logs:
`results/retrieval-a-final/`; JSON: `results/*-20261220-*.json`.

Retrieval gain over the control (nats, mean of the four languages, 10 cases each):

| length, run | depth 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---:|---:|---:|---:|---:|
| 32k `l-core-v2` | 0.11 | 0.43 | 0.93 | 1.49 | 2.31 |
| 32k `retrieval-a` | 1.57 | 2.05 | 2.11 | 2.11 | 2.23 |
| 128k `l-core` | 0.00 | 0.00 | 0.04 | 0.34 | 2.54 |
| 128k `l-core-v2` | 0.00 | 0.00 | 0.02 | 0.15 | 2.32 |
| 128k `retrieval-a` | 0.01 | 0.00 | 0.03 | 0.76 | 2.22 |

- 128k: exercises at 32k did not teach retrieval from the far half of a 128k window. Depth 0.75 improved over both earlier models.
- 4k: exact match 80-100% in Python, TypeScript and Go at every depth, 40-70% in Rust.

| measure (go / python / rust / typescript) | `l-core-v2` | `retrieval-a` |
|---|---|---|
| held-out loss, 4k | 0.951 / 1.275 / 0.895 / 1.090 | 0.983 / 1.300 / 0.923 / 1.149 |
| held-out loss, 32k | 0.797 / 0.987 / 0.988 / 0.861 | 0.825 / 1.005 / 1.014 / 0.928 |
| held-out loss, 128k (few windows) | 0.608 / 1.192 / 0.800 / 0.649 | 0.637 / 1.223 / 0.826 / 0.720 |
| FIM exact match, % | 28.0 / 13.6 / 20.1 / 18.5 | 29.5 / 14.6 / 19.1 / 16.5 |
| FIM line loss | 0.863 / 1.316 / 1.025 / 1.076 | 0.887 / 1.358 / 1.059 / 1.148 |
| repo completion loss, 32k with repo context | 0.92 / 1.58 / 1.44 / 1.38 | 0.96 / 1.58 / 1.47 / 1.44 |
| bug spotting with file, % | 92 / 90 / 86 / 96 | 94 / 88 / 80 / 98 |

- Ordinary loss is worse at every length (mean 0.035-0.04), TypeScript most (0.06-0.07). The benefit of repository context
  (loss without minus with) is unchanged, so the drop is in general prediction, not in using context.
- pass@1: Python 0.0%, TypeScript 2.5%, Rust 1.3% (`l-core-v2`: 0.0, 2.5, 1.9).
- Output prediction: copy fell from 100% to 78% exact; the other tasks still compute nothing.

### Full eval set on `l-core-v3` (2026-12-22)

`l-core-v3`: `l-core-v2` plus 300M tokens on the `core-retrieval` schedule (4k, then 128k, then 32k windows; 25% retrieval exercises in the last two). Same ten evals and commands as before, all exit 0 in 1 h 9 min. The GPU clock cap was **not applied** (`nvidia-smi` is not visible from the Flatpak shell), so speed is not comparable to earlier eval runs. Script and logs: `results/core-v3-final/`; JSON: `results/*-20261222-*.json`.

Retrieval gain over the control (nats, mean of the four languages, 10 cases each):

| length, run | depth 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---:|---:|---:|---:|---:|
| 32k `retrieval-a` | 1.57 | 2.05 | 2.11 | 2.11 | 2.23 |
| 32k `l-core-v3` | 0.82 | 1.56 | 1.78 | 1.91 | 2.28 |
| 128k `retrieval-a` | 0.01 | 0.00 | 0.03 | 0.76 | 2.22 |
| 128k `l-core-v3` | 0.00 | 0.01 | 0.03 | 0.65 | 2.30 |

Pass conditions, against `l-core-v2`:

- 128k gain at depth 0.5 at least 0.5: **0.03, fails.** Training on 128k windows with exercises did not teach retrieval from the far part of the window (depth 0.75 gain 0.65, depths 0 to 0.5 about 0).
- 32k gain at depth 0 at least 1.0: **0.82, fails** (v2: 0.11).
- Held-out loss at most 0.02 worse (mean of languages): passes, it is better at every length.

| measure (go / python / rust / typescript) | `l-core-v2` | `l-core-v3` |
|---|---|---|
| held-out loss, 4k (mean) | 0.951 / 1.275 / 0.895 / 1.090 (1.053) | 0.939 / 1.258 / 0.892 / 1.070 (1.040) |
| held-out loss, 32k (mean) | 0.797 / 0.987 / 0.988 / 0.861 (0.908) | 0.780 / 0.967 / 0.989 / 0.841 (0.894) |
| held-out loss, 128k (mean, few windows) | 0.608 / 1.192 / 0.800 / 0.649 (0.812) | 0.597 / 1.177 / 0.802 / 0.627 (0.801) |
| FIM exact match, % | 28.0 / 13.6 / 20.1 / 18.5 | 29.0 / 13.6 / 19.6 / 17.5 |
| bug spotting with file, % | 92 / 90 / 86 / 96 | 96 / 88 / 78 / 96 |

- pass@1: Python 0.0%, TypeScript 1.9%, Rust 1.9% (`l-core-v2`: 0.0, 2.5, 1.9). Output prediction: copy 100%, the other tasks about 0-4%.
- Part of the loss gain is probably the 300M extra tokens of training, not the exercises (untested).
