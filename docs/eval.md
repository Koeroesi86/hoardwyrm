# Evaluation tools

`scripts/eval.py` without `--pool` has been run. The rest was written on 2026-12-08; see the trial run at the end for what has been
tried since.

## Perplexity: `scripts/eval.py`

Mean loss on held-out repositories. `--pool quality` restricts it to documents of repositories with 10 or more stars and tests
(the rule of `--quality-share`, `docs/training.md`), to see whether weighting quality helps on that kind of code. Compare only
numbers made with the same `--pool`, `--seq-len` and `--windows`.

## Fill-in-the-middle: `scripts/eval-fim.py`

One line is removed from a file of an eval repository (from `data/packed`) and the model writes it back, given the text before
and after. Reported per language: exact match of the greedy completion, and the loss of the true line. The tasks are the same on
every run while `data/packed`, `--tasks` and `--seq-len` stay the same, so a data rebuild changes them.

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

There is no KV cache (`scripts/hoardwyrm/generate.py`): each new token re-runs the whole `--seq-len` buffer. Expect these evals to
be slow (estimate, not measured). Try `--tasks` or `--limit` with a small number first.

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
