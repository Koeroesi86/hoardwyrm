# Project state and decisions

## Current state

- Done: probe validated on the GPU; base preset (98M) fits 128k at 6.4 GiB reserved with a bf16 residual stream (see `docs/probe-results.md`), README, CLAUDE.md.
- Probe also supports a language-expert mixture (`--experts N --expert-ffn M --resident-experts K --freeze-core --ffn-hidden W`); systems cost measured, quality untested. DECISION: the bigger model is the expert mixture with exactly one expert resident at a time; the small model stays dense per-language. Do not design for several experts resident together. Scale by adding or widening experts, not the resident core.
- 128k fits comfortably for the `large` mixture after fused bf16 RMSNorm+RoPE and `--offload-activations`: 4.84 GiB reserved training everything, 4.09 training one expert (docs/probe-results.md run 8). Global layers cost compute not memory (3: 71 h per 1B tokens at 128k, 4: 81, 6: 110, 12: 189; run 9). Default stays 4-6 global layers pending a long-context eval. Tokenizer done (`tokenizer/`, `docs/tokenizer.md`; languages TypeScript, Python, Rust, Go, 12 spare language tags). Next: roadmap step 2 (data pipeline; full plan in `docs/plan.md`); source recommendation in `docs/data-sources.md` (Stack v1 dedup, needs the user's Hugging Face token and terms acceptance).

- `l-core-v2` (600M more tokens on `l-core`, `core-context`) finished and was evaluated on 2026-12-19: general measures about unchanged, retrieval far back in 32k and 128k windows weaker (`docs/eval.md`). Cause unknown; step 4 stays open.
- A three-arm experiment on that (2026-12-19, `docs/eval.md`, "Retrieval experiment"): exercises in the training data raised the far-back gain at 32k from 0.13 to 1.7-1.8 nats; 6 global layers added little over 3. All arms, control included, lost about 0.034 held-back loss (limit 0.02, cause untested), so none passes the rule as written. The full eval set on `retrieval-a` (2026-12-20): the gain does not carry over to the far half of a 128k window, and ordinary loss is worse at every length. `--wording trained` runs still to do. Run `l-core-v3` (`--schedule core-retrieval` from `l-core-v2` with `--retrieval-share 0.25`, 6,409 steps, 300M tokens) trained 2026-12-20 to 2026-12-22 under `hoardwyrm-train`; the service is now disabled. Pass conditions, against v2: 128k gain at depth 0.5 at least 0.5 nats, 32k gain at depth 0 at least 1.0, held-out loss at each length (mean of languages) at most 0.02 worse. Result (evals 2026-12-22, `docs/eval.md`): **fails both gain conditions** (128k depth 0.5: 0.03; 32k depth 0: 0.82, `retrieval-a` had 1.57), passes the loss condition (0.012-0.014 better than v2 at all three lengths). Smoke run (2026-12-20, 28 steps): resume inside the 128k stage gave identical weights; peak 5.20 GiB reserved.
- Per-document data scoring exists (`scripts/score-data.py`, `docs/data-score.md`): on 200 documents two target samples rank-correlate 0.91 and share 65% of the top fifth with `--target-windows 256` (0.74 and 47.5% with the default 64); not yet validated against training, and nothing filters on it.

## Decision: laptop models are proofs of concept (user, 2026-12-11)

The 98M/169M models trained here are proofs of concept for the pipeline, evals and specialization flow, until quality is
acceptable. A 3B core cannot be pretrained on this laptop (probes: a 399M dense core already fails 128k and a 595M core fits
only 4k; docs/probe-results.md run 12), so the 3B pretrain is planned on rented GPUs, then specialization and use
continue locally from its checkpoint. The "fits on 8GB" rule applies to anything that runs locally (specialization,
inference); it is open how a 3B core fits there (quantized frozen core, adapters), which needs a probe before it is adopted.

## Decision: training recipe for the mixture

- Resident core: `large` preset (169M), 12 layers, 3 global. Experts: 8 max to start (one per language or per group of related languages, tags map to experts; see `docs/plan.md` design rule), expert ffn 1408, shared ffn 1408, `--offload-activations` at long context.
- Phase A, core pretraining: shared core plus experts trained jointly on all languages (full-train memory is 4.84 GiB reserved at 128k). Keep most tokens at 4k-64k, which fits comfortably. The 128k stage fits (4.84 GiB reserved with offload and fused norm/RoPE).
- Phase B, expert training: one language at a time with the core frozen (`--freeze-core`, 6.5 GiB reserved at 128k). Only one expert is resident; others live on disk.
- Open issue: a frozen core means experts cannot improve attention or embeddings, so core quality bounds every specialist.

## Task backlog (in order)

1. Run `python scripts/memory-probe.py`; fix any script issues; record results.
2. If 128k does not fit: try `--preset small`, fewer layers, CPU offload of checkpoints, or fewer global layers; re-measure.
3. (done) Tokenizer: `scripts/tokenizer.py train|report`.
4. Data pipeline: filter, dedup, shard by language, repo packing, FIM.
5. Training script with curriculum and resume; smoke-test on a tiny dataset.
6. Eval harness (per-language perplexity first, then pass@1 and long-context tests).
7. Specialization script: continued pretraining per language plus vocab trimming.
8. GitHub commit data (`scripts/data-github.py`; built into `data/v3`, not trained on yet, see `docs/github-scrape.md`): the next steps in `docs/plan.md`, "Open datasets".
