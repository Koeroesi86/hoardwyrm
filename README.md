# Hoardwyrm

A dragon sleeps on its hoard, and this model is meant to keep a whole repository in view. Hoardwyrm is a family of
small, long-context coding models trained from scratch on one 8GB GPU, MIT-licensed.

Naming: **Hoardwyrm-S** is the dense per-language model, **Hoardwyrm-L** is the mixture (shared core plus one language
expert resident at a time). Per-language variants append the language, for example `hoardwyrm-l-rust`.
The name was checked against Hugging Face model names, GitHub repository names and PyPI (all free on 2026-12-06),
not against trademarks or domains. Claim the Hugging Face organization and the GitHub repository before publishing.

Train a small, long-context **coding model from scratch on a single 8GB GPU**, then
derive **specialized per-language versions** from it so each one stays small and fast.

Hardware: NVIDIA RTX 4070 Laptop (8GB VRAM, Ada, bf16 supported). Laptop thermals
throttle under multi-day load, so every run must checkpoint and resume.

## Goals

1. **Generalist code core** (~100-170M params) pretrained on multi-language code,
   with a context of 64k-128k tokens (repo-level code is naturally long).
2. **Per-language specialists** (`coder-python`, `coder-typescript`, ...), each
   derived from the core, optimized for one language: better quality per
   parameter, smaller vocab, lower latency.
3. Everything trainable and runnable on 8GB VRAM.

Non-goals: competing with large general models, chat/instruction tuning before the base model is evaluated (possible path: "Agent capabilities path" in `docs/plan.md`).

## Documentation

- [Architecture, model families, training recipe, memory techniques](docs/architecture.md)
- [Commands: probe, data pipeline, evaluation, training](docs/usage.md)
- [Background training (idle-only, capped GPU clock)](docs/background-training.md)
- [Plan and per-step status](docs/plan.md)

## License and data policy

Code and weights: MIT (`LICENSE`; the copyright holder line is a placeholder to fill in).
Training data is restricted to permissively licensed files (MIT, Apache-2.0, BSD, ISC and similar; allowlist in
`docs/tokenizer.md`), with per-file provenance kept. Other datasets and documentation may also be CC BY, with attribution.
Every data source is credited in [CREDITS.md](CREDITS.md). The goal is to publish the datasets with the model, as far as each
source allows redistribution, including data we collect ourselves, except data scraped from GitHub (`docs/plan.md`, "Open datasets"). Data options: `docs/data-sources.md`.

## Roadmap

Per-step tasks, prerequisites and exit checks: `docs/plan.md`.

- [x] **0. Probe**: run `scripts/memory-probe.py`, record results in `docs/probe-results.md`, pick the preset and max context.
- [x] **1. Tokenizer**: 32k byte-level BPE on TypeScript, Python, Rust, Go (`scripts/tokenizer.py`, see `docs/tokenizer.md`). Retrained on the deduplicated data (v2, 32 reserved tags); retrain again before adding languages.
- [ ] **2. Data pipeline** (filter, exact dedup, repo packing, tokenize and shard done, `docs/data-tokenize.md`; official docs and fundamentals imported, `docs/data-sources.md`; the model-rated quality classifier is built and tested (`scripts/quality.py`, `docs/quality.md`) but has no ratings, so the core run started without it): language-tagged shards, license filtering, near-dedup (measured, not needed), repo-level packing in dependency order, FIM transform, a separate long-document set for the 32k/128k stages.
- [ ] **3. Training script** (`scripts/train.py` done: resume, checkpoints, curriculum, loss by position, `docs/training.md`; RoPE base schedule missing).
- [ ] **4. Core pretraining**: ~3B tokens for ~150M params (about 20 tokens per parameter). Ran as `l-core` (`large` mixture) with `--docs-share 0.01`; finished at step 89,493 and evaluated (`docs/eval.md`). Unchecked because retrieval far back in a 128k window does not work yet; `l-core-v2` (`--schedule core-context`, 600M more tokens) finished and retrieval far back got weaker, not better (`docs/eval.md`).
- [ ] **5. Evaluation harness** (per-language perplexity done, `scripts/eval.py`; fill-in-the-middle, pass@1 and long-context retrieval (`scripts/eval-retrieval.py`, 4k only so far) run on the core, Go pass@1 not run, `docs/eval.md`): per-language perplexity, MultiPL-E / HumanEval-style pass@1, repo-level completion (`scripts/eval-repo.py`, CrossCodeEval-like, run on the core: repository files cut the line loss by 0.3-0.4 nats), synthetic long-context retrieval.
- [ ] **6. Specialization**: per-language continued pretraining, vocab trimming, compare against the core (`specialist` schedule and `scripts/compare-specialists.py` written but not yet run; vocab trimming written (`scripts/vocab-trim.py`, `docs/vocab-trim.md`): saves only 2-6M parameters).
- [ ] **7. Inference/export**: `scripts/export.py` writes one area as a single safetensors-layout bundle (324.8 MiB for the `large` core plus one expert in bf16) and `scripts/complete.py` completes or fills in code from it, with repository files as context (`docs/export.md`; checked on CPU on a core checkpoint, not yet on the GPU). A KV-cache decoder exists (`scripts/hoardwyrm/decode.py`; 128k prompt, 4.17 GiB peak, 141 tokens/s decoding at step 9,919, `docs/eval.md`); a loader that runs on 8GB. Custom hybrid attention is not supported by llama.cpp out of the box, so decide whether to keep a standard-architecture variant.

## Open decisions

- **Which languages first.** Suggested: TypeScript and Python (the author's stack, plentiful data), then one systems language (Rust or Go).
- **Shared tokenizer vs per-language tokenizer.** Shared keeps the core reusable; per-language is smaller but breaks reuse. Current plan: shared tokenizer plus vocab trimming.
- **Specialize by full continued pretraining vs LoRA.** Full is better quality, LoRA is cheaper and gives small deltas to ship.
- **Dataset and licensing.** The Stack v2 or similar. Check license and opt-out terms before training or publishing weights.
- **Global-layer count.** 3 of 12 is the starting point. The probe shows what more global layers cost.

## Honest expectations

A ~150M model will complete code and retrieve from long context. It will not
reason well over 128k tokens. The aim is the best quality per parameter and per
GB of VRAM, with specialization as the lever.
