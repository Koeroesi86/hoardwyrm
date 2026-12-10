# Model-rated data quality

Plan: `docs/plan.md`, "Model-rated data quality". A local model rates a sample of windows from the train shards, a linear
classifier over hashed token features learns those ratings, and the classifier scores every document of every shard on CPU.
The scores are written next to the shards as `<shard>.quality.npy` (float16, one per document). Nothing reads them in training
yet: the loader and the trainer are unchanged, so the live `l-core` run is not affected.

## Pipeline: `scripts/quality.py`

| step | command | output |
|---|---|---|
| sample | `quality.py sample --per-language 2500` | `data/quality/sample.jsonl`: 1024-token windows drawn by token position over train code documents (not the docs source), without FIM or control tokens |
| rate | `quality.py rate --model <name>` | `data/quality/ratings.jsonl`: one digit 1-5 per window, with the rater's name; resumable |
| train | `quality.py train` | `data/quality/classifier.npz`; prints rating counts and held-out Pearson and AUC (one window in five is never fitted) |
| score | `quality.py score --workers 3` | `<shard>.quality.npy` for every shard |
| report | `quality.py report` | per language: mean and 10/50/90th percentile score (token-weighted), and the mean for starred repositories with tests against the rest |

A document's score is the mean prediction over up to 8 windows spread over it. Features are every token id plus every adjacent
pair of ids hashed into 2^18 buckets; the model is linear, fitted by least squares on `(rating - 1) / 4`.

## The rater

`rate` posts to an OpenAI-compatible chat endpoint (`--url`, default Ollama's `http://localhost:11434/v1/chat/completions`) with a
fixed rubric (`RUBRIC` in `scripts/hoardwyrm/quality.py`) at temperature 0 and accepts only a single digit 1-5. Other answers are
counted as unusable and not stored. It refuses a non-local URL unless `--allow-remote` is given, because the sampled files would
leave the machine; check the provider's terms first (most forbid training on their outputs, and labels are a gray area).

Before using a rater **check the license of the model**: the rubric output is a filter label, but the weights may be published.
Ollama's config on this machine names `gemma4:e4b`. Gemma 4 is released under Apache 2.0
([Google's announcement](https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html),
checked 2026-12-10 through search results, not the license file), so it is approved as a rater.
`--model` is required and stored with every rating. A thinking model may need a larger `--max-tokens` (default 16), or its answer
arrives empty and counts as unusable. The GPU is busy with training, so the rater runs on CPU or between runs (speed not measured).

## Checks

- `tests/tools-test.py` (`QualityTest`, 6 tests, all 39 tests pass): strict rating parser; the classifier recovers a planted
  signal (held-out Pearson above 0.95, AUC above 0.99 on synthetic windows); scores follow the documents and keep their order;
  sampling skips control tokens and docs-source documents and is repeatable; the rater client against a local fake server
  (answers, unusable answers, a dead endpoint, local-URL check); the report splits starred-with-tests from the rest.
- On the real shards (CPU, one Rust shard, random weights, so timing only): 5,508 documents (24,901 windows, 77M tokens) scored
  in 0.4 s. All train documents are about 2.7M, so scoring everything should take minutes (estimate from that one shard).
- `quality.py sample` ran on the real Rust and Go shards (20 windows each) and the decoded text looked like code.

## Not done yet

- No rating has been made: no rater is installed in this sandbox.
- No real classifier, so the held-out accuracy on real code is unknown.
- Not wired in: use needs a loader pool over the scores (like `qualityMarks`) and a `train.py` flag, then `tests/resume-check.py`
  and a short A/B run on the per-language perplexity and the other evals. Without that A/B there is no way to tell whether the
  filter helped. The cheap place to use it first is the annealing pool for the last 10-20% of training.
- Sample size (2,500 per language, 10k in total, the plan's 5k-20k) and the rubric are guesses.
