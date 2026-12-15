# CLAUDE.md

## Project

Hoardwyrm: train a small long-context coding model from scratch on one 8GB GPU (RTX 4070
Laptop), then derive per-language specialized versions. Read `README.md` for the
architecture, roadmap, and open decisions. Keep the roadmap checkboxes current as work lands.

**Primary goal:** a coding model with specialized versions per programming language, each kept small and optimized.
**Context target:** 64k-128k tokens, via hybrid sliding-window/global attention.

## Hard constraints

- Everything must fit and run on 8GB VRAM. Any new component needs a probe run showing peak memory before it is adopted.
- Never materialise `seqLen x seqLen` tensors or full-vocab logits over a long sequence. Use FlexAttention/FlashAttention and chunked loss.
- Training runs take days on a throttling laptop GPU: every training script must checkpoint regularly and resume exactly (optimizer, data position, RNG).
- Don't claim a number (memory, throughput, quality) that wasn't measured. Say "estimate" for anything not measured.

## Current state

- Done: probe validated on the GPU; base preset (98M) fits 128k at 6.4 GiB reserved with a bf16 residual stream (see `docs/probe-results.md`), README, this file.
- Probe also supports a language-expert mixture (`--experts N --expert-ffn M --resident-experts K --freeze-core --ffn-hidden W`); systems cost measured, quality untested. DECISION: the bigger model is the expert mixture with exactly one expert resident at a time; the small model stays dense per-language. Do not design for several experts resident together. Scale by adding or widening experts, not the resident core.
- 128k fits comfortably for the `large` mixture after fused bf16 RMSNorm+RoPE and `--offload-activations`: 4.84 GiB reserved training everything, 4.09 training one expert (docs/probe-results.md run 8). Global layers cost compute not memory (3: 71 h per 1B tokens at 128k, 4: 81, 6: 110, 12: 189; run 9). Default stays 4-6 global layers pending a long-context eval. Tokenizer done (`tokenizer/`, `docs/tokenizer.md`; languages TypeScript, Python, Rust, Go, 12 spare language tags). Next: roadmap step 2 (data pipeline; full plan in `docs/plan.md`); source recommendation in `docs/data-sources.md` (Stack v1 dedup, needs the user's Hugging Face token and terms acceptance).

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

## Code style (from the user's global guidelines, applied to Python)

- No nesting in conditions and loops: early return, extract helper functions. A `try/except` goes in its own function.
- Open-closed: extend through config/registries (e.g. `PRESETS`) instead of editing branches.
- Chain native methods and comprehensions. Avoid single-use variables unless they add meaning (fallbacks, conditional values).
- Naming: files kebab-case (`memory-probe.py`), variables/functions/methods camelCase, classes PascalCase. Library-mandated names (`forward`, `__init__`, torch kwargs, argparse `dest` defaults) are exempt. CLI flags are kebab-case with an explicit camelCase `dest`.
- Prefer the standard library over new dependencies when equivalent.
- After any refactor or dependency swap, verify no behaviour was lost (memory techniques included: checkpointing, chunked MLP, chunked loss must stay in place).
- Type-hint public functions. Avoid `Any` and casts.

## Working conventions

- Scripts live in `scripts/`; shared model/data code goes in a package once there is more than one consumer (don't create it prematurely).
- Measured results go in `docs/` (one markdown file per experiment: command, hardware state, table, conclusion). Raw JSON stays in `results/` (git-ignored).
- Data, checkpoints, and `.venv` are git-ignored. Never commit weights or datasets.
- The project is MIT-licensed: train only on files whose every detected license is in `ALLOWED_LICENSES` (`scripts/filters.py`). Never use unofficial mirrors that bypass a dataset's terms. Pipeline code must apply this filter and log what it dropped. Exception: datasets and documentation sources other than the Stack code may also be CC BY (user decision 2026-12-10), PSF 2.0 or public domain (`DOC_LICENSES`), with attribution. Share-alike and non-commercial stay excluded.
- The datasets are meant to be published with the model: republish only what may be redistributed, and record that per source (`docs/plan.md`, "Open datasets"). Data we collect ourselves is published openly, keeping each file's license and notice, except data scraped from GitHub: record its license and credit it, never republish it.
- Credit every data source in `CREDITS.md`, whatever its license (MIT and public domain too), in the same change that adds the source.
- Dataset licensing matters: record the source, version, license filter, and opt-out handling for every dataset used. Do not publish weights trained on data whose terms are unchecked.
- Per-language work must stay parameterised by language name. Adding a language should mean adding config/data, not new code paths.

## Task backlog (in order)

1. Run `python scripts/memory-probe.py`; fix any script issues; record results.
2. If 128k does not fit: try `--preset small`, fewer layers, CPU offload of checkpoints, or fewer global layers; re-measure.
3. (done) Tokenizer: `scripts/tokenizer.py train|report`.
4. Data pipeline: filter, dedup, shard by language, repo packing, FIM.
5. Training script with curriculum and resume; smoke-test on a tiny dataset.
6. Eval harness (per-language perplexity first, then pass@1 and long-context tests).
7. Specialization script: continued pretraining per language plus vocab trimming.

## Open questions to ask the user before deciding

- Which languages come first, and the order.
- Whether shipping weights is a goal (affects dataset licensing strictness).
- Acceptable training time budget per model (the core is roughly days).

- Training runs in the background through `scripts/idle-runner.sh` (README: Background training). The trainer must checkpoint and exit 75 on SIGTERM, exit 0 only when finished, and resume from the latest checkpoint. The clock cap comes from `scripts/gpu-power.sh` (copied from the tunelle project); `.env` holds `GPU_CLOCK_LIMIT`, never commit it.
- Model names: Hoardwyrm-S (dense per area), Hoardwyrm-L (mixture); variants as `hoardwyrm-<s|l>-<area>`, where area is the group name when a group exists (`web`, `jvm`, ...) and the language name otherwise (see the `docs/plan.md` design rule). The project folder is `~/Development/hoardwyrm`.
- Shared code is the `scripts/hoardwyrm/` package: `model.py` (probe and eval use it) and `loader.py` (stateless windows from `data/shards`). Eval: `scripts/eval.py`; its docstring defines the checkpoint format the trainer must write. `create_block_mask(_compile=True)` is deprecated in torch 2.15 (the warning is hidden now that the call is in a module); replacing it needs a probe run.
- Trainer: `scripts/train.py` (`docs/training.md`); expert swapping is in `scripts/hoardwyrm/experts.py`. Run `tests/resume-check.py` after changing the trainer, model or loader. Keep the `torch._dynamo.reset()` at each stage start: without it resume was not exact.
- Multi-GPU: `torchrun` + `scripts/hoardwyrm/parallel.py` (gradient averaging; `docs/training.md`). `--shard-model` splits the model over the processes with FSDP2 (`scripts/hoardwyrm/shard.py`; optimizers run on each process's own piece, one optimizer file per process; preset `xl` is the never-trained 3B shape, `xl1` the 1B shape whose local half is probed in `docs/probe-xl1.md`: bf16 frozen core trains an expert to 64k at 6.17 GiB reserved and decodes 128k at 4.13 GiB; 128k expert training runs out of memory; that the 3B fits on 24GB cards is an estimate). Run `tests/distributed-check.py` (two processes on one GPU) after changing either or the trainer. nccl between real GPUs is untested.
- Optional training features (adapters, multi-token heads, annealing, compiled blocks, specialist schedule; `docs/training.md`) and the FIM and pass@1 evals (`docs/eval.md`) pass the tiny-preset resume check but have no measured benefit; only adapters are probed (training everything, 5.10 GiB reserved at 128k); pass@1 on `l-core` at step 32,652: Python 0%, TypeScript 1.3%, Rust 0% (`docs/eval.md`); `eval-fim.py`, `eval-retrieval.py` and `eval-repo.py` have run on the core; `eval-pass.py check` passes all 164 Python reference solutions in the sandbox; pass@1 runs end to end on the GPU for Python, TypeScript and Rust (`s-smoke`: 0 of 5 each); Go is not installed. Generated code runs only through `scripts/hoardwyrm/sandbox.py`. `scripts/vocab-trim.py` trims a checkpoint's vocabulary (`docs/vocab-trim.md`; the evals read trimmed checkpoints, `self-train-data.py` does not). Generation uses the KV-cache decoder `scripts/hoardwyrm/decode.py` (`scripts/decode-bench.py` measures it; CPU-verified only). `Block.run` in `model.py` is shared by training and decoding, so run `tests/resume-check.py` after touching it. Run `tests/tools-test.py` after changing them.
- Reasoning probes: `scripts/eval-reasoning.py` (output prediction, bug spotting; `docs/eval.md`). On `l-core` at step 44,699 it computes no outputs (0% exact beyond copying) and spots bugs mostly from operator habit. `eval-pass.py --samples N` (pass@N) has not been run. Tests: `ReasoningEvalTest` in `tests/tools-test.py`.
- Model-rated quality: `scripts/quality.py sample|rate|train|score|report` (`docs/quality.md`, library `scripts/hoardwyrm/quality.py`) writes `<shard>.quality.npy`; nothing in the loader or trainer reads it yet, and no rating has been made (the intended rater, `gemma4:e4b`, is Apache 2.0). `rate` refuses a non-local URL. Tests: `QualityTest` in `tests/tools-test.py`.
- Export: `scripts/export.py` writes a bundle (safetensors layout, `scripts/hoardwyrm/bundle.py`) of one area and `scripts/complete.py` runs it with the KV-cache decoder (`docs/export.md`). Exports go to `exports/` (git-ignored; never commit weights). Tests: `BundleTest` in `tests/tools-test.py`.
- Data download: `scripts/data-download.py` (2 MB/s default limit, resumable, writes `data/raw-stack/` and its manifest). Raw Stack data and the manifest are git-ignored under `data/`.
- Data pipeline so far: `scripts/data-filter.py` (`data/filtered/`) then `scripts/data-dedup.py` (`data/deduped/`, the input for packing and tokenizing). Docs: `docs/data-filter.md`, `docs/data-dedup.md`. `scripts/contamination-check.py` (benchmark texts in `scripts/benchmarks.py`) reports benchmark copies in `data/deduped`; rerun it after the data changes (delete `data/contamination` first). MBPP has copies there (`docs/contamination.md`).
- Synthetic data (bug-fix, compile-error, find-definition): `scripts/data-synth.py`; commit changes: `scripts/data-commits.py`. Both write into `data/filtered/`. Run `tests/synth-test.py` after changing them or `scripts/data-combine.py`.
- Next dataset build (`docs/data-next.md`): `HOARDWYRM_BUILD=v2` makes dedup, pack and tokenize write under `data/v2/`; never rebuild `data/shards` while a run depends on it. Framework docs are for specialists only (`specialistOnly` in `data-docs.py`, `data/frameworks/`).
- Official documentation and coding fundamentals: `scripts/data-docs.py fetch|check|import|attribution` writes `data/filtered/<language>/docs.parquet` (train only). Run `tests/filters-test.py` after changing the filters or the importer.
- Shared data rules (license allowlist, quality, redaction, leakage) live in `scripts/filters.py`; `scripts/data-filter.py` imports it, and `scripts/tokenizer.py` imports the license list for its manifest. The tokenizer trains on `data/deduped` and no longer filters files itself, so changing a filter rule means re-running the filter and dedup stages, then retraining the tokenizer if token statistics matter.
