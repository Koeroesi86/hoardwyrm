# CLAUDE.md

## Project

Hoardwyrm: train a small long-context coding model from scratch on one 8GB GPU (RTX 4070
Laptop), then derive per-language specialized versions. Roadmap and open decisions are in `README.md`; open it and the files below only when the task needs them. Keep the roadmap checkboxes current as work lands.

**Primary goal:** a coding model with specialized versions per programming language, each kept small and optimized.
**Context target:** 64k-128k tokens, via hybrid sliding-window/global attention.

## Where to look

- `docs/project-state.md`: what is done, measured limits, decisions and their numbers, task backlog. Update it (not this file) as work lands.
- `docs/tooling.md`: every script, what it writes and which test to run after changing it. Read the entry before touching a script.
- `docs/architecture.md`, `docs/usage.md`, `docs/background-training.md`, `docs/plan.md`.

## Decisions (details in `docs/project-state.md`)

- The 98M/169M laptop models are proofs of concept; the 3B pretrain is planned on rented GPUs. The "fits on 8GB" rule applies to anything that runs locally.
- The bigger model is an expert mixture with exactly one expert resident; the small model stays dense per language.

## Hard constraints

- Everything must fit and run on 8GB VRAM. Any new component needs a probe run showing peak memory before it is adopted.
- Never materialise `seqLen x seqLen` tensors or full-vocab logits over a long sequence. Use FlexAttention/FlashAttention and chunked loss.
- Training runs take days on a throttling laptop GPU: every training script must checkpoint regularly and resume exactly (optimizer, data position, RNG).
- Don't claim a number (memory, throughput, quality) that wasn't measured. Say "estimate" for anything not measured.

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
- Checks: `scripts/check.sh` runs the CPU tests and repo checks and names the GPU checks your changes need. Run project Python through `scripts/py.sh` (this shell is a Flatpak without torch).
- After `tests/*` failures read only the reported log under `results/checks/`.

## Open questions to ask the user before deciding

- Which languages come first, and the order.
- Whether shipping weights is a goal (affects dataset licensing strictness).
- Acceptable training time budget per model (the core is roughly days).
