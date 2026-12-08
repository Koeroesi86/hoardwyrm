# Evaluation tools

Only `scripts/eval.py` without `--pool` has been run. The rest was written on 2026-12-08 and has not been run on a model yet.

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
generates one greedy solution per task and runs its tests. The column names of MultiPL-E are assumed, not checked, so `fetch` may
need a fix on first use.

Generated code only runs inside bubblewrap (`scripts/hoardwyrm/sandbox.py`): no network, no home directory, a private `/tmp`,
a time limit. There is no memory limit. Toolchains outside `/usr` are passed with `--toolchain`. `run` first checks a trivial
program per language, so a missing toolchain stops it instead of counting as failures.

## Generation speed

There is no KV cache (`scripts/hoardwyrm/generate.py`): each new token re-runs the whole `--seq-len` buffer. Expect these evals to
be slow (estimate, not measured). Try `--tasks` or `--limit` with a small number first.
