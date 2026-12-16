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

## Architecture (candidate, to be validated by the probe)

- Decoder-only, RMSNorm, SwiGLU, QK-norm, tied embeddings, no biases.
- GQA with 2-4 KV heads (small inference KV cache).
- Hybrid attention: sliding window (~4k) on most layers, full attention on every
  4th layer. Only the global layers carry long-range information.
- RoPE with a large base (500k-1M), raised in later curriculum stages.
- Small vocab (16-32k BPE trained on code) so logits and embeddings stay cheap.
- Fill-in-the-middle (FIM) training objective mixed into the data. It is essential for code completion.

## How the per-language versions work

Chosen approach (open to revision, see Open decisions):

1. Train the **core** on all target languages with one shared tokenizer.
2. For each language, **continue pretraining** the core on that language only
   (repo-packed, long-context, FIM). Output: one checkpoint per language.
3. **Trim the vocabulary** per language: drop embedding rows for tokens that never
   occur in that language's data. Tied embeddings are ~25% of a 100M model, so this
   directly shrinks the specialist.
4. Evaluate each specialist against the core on that language to confirm specialization pays off.

## Two model families (decided)

1. **Small dense per-area model** (~100M, a dense expert for one area): core pretrained on all languages, then
   continued pretraining per area (a language, or a group of related languages such as `web`) and vocab trimming.
2. **Bigger language-expert mixture: the way to scale up.** Shared attention and shared MLP,
   plus one expert MLP per language with static routing by language tag. **Exactly one
   expert is resident at a time** (`--resident-experts 1`), so the footprint equals the
   dense model's (measured: +0.1 GiB, -1% speed at 128k) while the full mixture is larger on disk
   (8 experts = 297M params). To get a bigger model, add experts or widen them, not the
   resident core.
   - Experts are trained one at a time with the core frozen (`--freeze-core`, ~0.5 GiB less VRAM at 128k).
   - Switching language means loading a different expert, not running several together.
   - A learned router for polyglot repos is a later, optional step (merge experts, train only the router).

Still untested: whether experts beat the dense per-language model on quality. Probe
results are in `docs/probe-results.md`.

## Training recipe for the mixture (decided)

- **Phase A, core:** pretrain the shared core (attention, embeddings, shared MLP) jointly with
  the experts on all languages. Most tokens at 4k-64k. The 128k stage fits
  (4.84 GiB reserved when training everything, with fused norm/RoPE and activation offload).
- **Phase B, experts:** train one language expert at a time with the core frozen
  (`--freeze-core`, 4.1 GiB reserved at 128k, 52M trainable params). Only that expert is resident.
- The frozen core bounds specialist quality: experts cannot fix attention or embeddings.

## Memory and speed techniques

- fp32 weights + bf16 autocast, 8-bit AdamW (~10 bytes/param total).
- Per-layer gradient checkpointing, chunked MLP, chunked cross-entropy
  (full logits at 128k tokens would be ~16GB).
- FlexAttention for sliding-window and global masks with GQA.
- Batch of one long sequence plus gradient accumulation.

## Quick start: the probe

The probe runs real training steps at increasing context lengths and reports peak
VRAM, tokens/s, and hours per billion tokens. Run it before any data work: it
decides the model size and the maximum context.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # install the CUDA build of torch for your system if pip picks CPU
python scripts/memory-probe.py                                  # base preset, 4k -> 128k
python scripts/memory-probe.py --preset large --seq-lens 4096 32768 65536
python scripts/memory-probe.py --preset small --no-checkpointing --seq-lens 4096 8192   # compare
python scripts/memory-probe.py --help
```

Results are printed and written to `results/probe-<timestamp>.json`.

Presets (parameter counts are printed by the probe):

| preset | d_model | layers | heads / kv heads | approx params |
|---|---|---|---|---|
| small | 512 | 12 | 8 / 2 | ~55M |
| base | 768 | 12 | 12 / 2 | ~100M |
| large | 1024 | 12 | 16 / 4 | ~170M |

## Data download

`scripts/data-download.py` downloads the TypeScript, Python, Rust and Go shards of `bigcode/the-stack-dedup` (293 parquet files, 57.33 GB, Stack v1) into `data/raw-stack/<language>/`. It needs `hf auth login` and the dataset terms accepted.

```
.venv/bin/python scripts/data-download.py --list                       # sizes and time estimate, downloads nothing
.venv/bin/python scripts/data-download.py                              # everything, default limit 2 MB/s (about 8 h)
.venv/bin/python scripts/data-download.py --languages rust --max-files 1
.venv/bin/python scripts/data-download.py --limit-mb-per-s 10          # faster; 0 = unlimited
.venv/bin/python scripts/data-download.py --verify                     # re-hash finished files
```

- **Resumable:** partial files (`*.part`) continue from where they stopped, finished files are skipped, and each file is checked against the SHA-256 the Hub publishes. SIGTERM/SIGINT stop cleanly with exit code 75, so the idle runner can drive it (`TRAIN_COMMAND=.venv/bin/python scripts/data-download.py`), but a plain terminal or `nohup` is fine too.
- **Bandwidth limit:** `--limit-mb-per-s` (default 2). Measured here: 1.99 MB/s against a 2 MB/s limit.
- **Token:** sent to huggingface.co only. Redirects to the download CDN are followed by hand without the token.
- **Provenance:** `data/raw-stack/manifest.json` records the dataset revision, every file with size and SHA-256, and whether it finished.
- Tested here on one Rust shard (163.8 MB, 66,028 rows): stop, resume and checksum all pass. The full download has not been run.

## Data deduplication

`scripts/data-dedup.py run` drops files of benchmark repositories, Git LFS pointers and XML in `.ts` files, removes exact duplicates across all languages (an eval copy always wins over train copies), and writes `data/deduped/`. All four languages with the documentation sources: 26,944,680 files in, 26,912,649 out, about 3.5 minutes at a 40% CPU cap. Details: `docs/data-dedup.md`.

Official documentation and coding-fundamentals material are a second source (`scripts/data-docs.py`, sources and licenses in `docs/data-sources.md`, attribution in `docs/attribution.md`). To rebuild from the filtered shards with it keeping the old outputs:

```bash
python3 -I scripts/data-docs.py fetch
.venv/bin/python -I scripts/data-docs.py import
for stage in deduped packed shards; do mv data/$stage data/$stage-v2; done   # pick a suffix that does not exist yet
.venv/bin/python scripts/data-dedup.py run
.venv/bin/python scripts/data-pack.py run
.venv/bin/python scripts/data-tokenize.py run
```

## Repo packing

`scripts/data-pack.py run` groups the deduplicated files by repository and orders each repository: sources after the files they import, each test right after the source it exercises, unpaired tests last (rules per language in `scripts/packing.py`; regex-based, best effort). Output: `data/packed/<language>/pack-*.parquet`, one row per repository with ordered `paths`, `kinds`, `contents`. Path markers, FIM and tokenizing come in the next stage. Measured on all four languages: 26.5M files in 2.8M repositories. Details: `docs/data-pack.md`.

## Data filtering

`scripts/data-filter.py` filters the downloaded shards (license allowlist, quality, generated code, benchmark leakage, secret and e-mail redaction, train/eval split by repository). Details and measured numbers: `docs/data-filter.md`.

```
.venv/bin/python scripts/data-filter.py benchmarks                 # once: fetch HumanEval, MBPP, MultiPL-E tasks for leakage removal
.venv/bin/python scripts/data-filter.py run                        # all downloaded shards, 8 workers by default
.venv/bin/python scripts/data-filter.py run --languages rust --max-shards 1 --workers 1
.venv/bin/python scripts/data-filter.py report                     # totals per language and drop reason
```

Output goes to `data/filtered/<language>/` (resumable, one stats file per shard, plus a `benchmark-drops.jsonl` audit log for new runs). It can run while the download is still going: it only takes shards that are finished. Rust shard 0 keeps 90.6% of its files. Deduplication is the next stage.

## Loader and evaluation

The model lives in `scripts/hoardwyrm/model.py`, the shard loader in `scripts/hoardwyrm/loader.py`. A training window depends only on (seed, step, row), so a resumed run needs just the step number. Eval windows are fixed, evenly spaced over the held-out repositories.

```bash
.venv/bin/python scripts/eval.py --checkpoint checkpoints/<file>.pt        # loss and perplexity per language
.venv/bin/python scripts/eval.py --untrained --preset small --windows 4    # smoke test
.venv/bin/python tests/loader-test.py
```

Smoke test on random weights (2026-12-07, small preset, 4 windows of 4096 per language): loss 10.47-10.53, against ln(32768) = 10.40.

## Training

`scripts/train.py` trains the dense model or the mixture, with the 4k -> 32k -> 128k curriculum and exact resume. Details, measurements and what is still untested: `docs/training.md`.

```bash
.venv/bin/python scripts/train.py --name s-core --preset small --resume             # dense
.venv/bin/python scripts/train.py --name l-core --preset large --mixture --resume   # mixture core
.venv/bin/python tests/resume-check.py                                             # stopped and resumed runs must match
```

## Background training (idle-only, capped GPU clock)

Training is meant to run for weeks on the laptop without getting in the way. Three pieces, all in this repo:

| File | Does |
|---|---|
| `scripts/gpu-power.sh` | Same script as the tunelle project: `on` caps the GPU clock at `GPU_CLOCK_LIMIT` (`nvidia-smi -lgc 0,<MHz>`), `off` removes the cap, `status` shows it. The power limit is firmware-locked on this laptop (`[N/A]`), so only the clock cap is used. |
| `scripts/idle-runner.sh` | Watcher. Starts `TRAIN_COMMAND` after the machine has been free for `IDLE_MIN_SECONDS`, and sends SIGTERM when it is in use, so the trainer can write a checkpoint (`STOP_TIMEOUT` seconds, then SIGKILL). Applies the clock cap on start and removes it on stop. `idle-runner.sh status` shows what it would decide now. |
| `systemd/hoardwyrm-train.service` | User service that keeps the watcher running. |

"Free" means all of: on AC power (`REQUIRE_AC=1`), idle by `IDLE_MODE`, and no other program using the GPU (the KDE compositor is ignored).

**Low pace with the screen on (optional).** Set `GPU_CLOCK_LIMIT_ACTIVE` (MHz, lower than `GPU_CLOCK_LIMIT`) to also train while you use the laptop. A value of `0` disables training in that mode: `GPU_CLOCK_LIMIT=0` with the screen off, `GPU_CLOCK_LIMIT_ACTIVE=0` (same as empty) with the screen on. The watcher then starts after `IDLE_MIN_SECONDS` without another GPU program, switches between the two caps as the screen turns off and on (without restarting the trainer), and stops training when another program uses the GPU. While the screen is on it checks every 3 s and counts graphics processes (`nvidia-smi pmon`) as well as compute ones. The other program shares the GPU until the trainer has checkpointed and exited, and may fail to get video memory during that time. If the low cap cannot be applied, it does not train with the screen on. Switching between the two caps is checked on the GPU; stopping for another program is tested only with a fake `nvidia-smi`.

**Idle modes.** KDE Wayland here does not support `GetSessionIdleTime`, so the default `IDLE_MODE=screen-off` counts the machine as idle while **every display is powered down** (`dpms` and `enabled` under `/sys/class/drm`). Switching a monitor off with its own button does not change that state, so with `ddcutil` installed the watcher also asks each lit monitor for its power mode over DDC/CI (checked by hand on a Dell SE2717H, which reports `x05` when switched off). Without `ddcutil`, or if the monitor does not answer, it counts as on. `locked` counts it as idle while the screen is locked (the `org.freedesktop.ScreenSaver` D-Bus interface). `logind` uses the logind IdleHint (not verified to change on KDE), `command` runs your own `IDLE_COMMAND` (exit 0 = idle, for example a script reading input-device activity, which needs the `input` group), and `always` ignores activity.

**Trainer contract** (`scripts/train.py` follows it): on SIGTERM finish the current step, write a checkpoint, and exit with a non-zero code (75); exit 0 only when training is finished, which stops the runner. On start, resume from the latest checkpoint.

### Setup

1. `cp .env.example .env`, then set `GPU_CLOCK_LIMIT` (MHz; the GPU maximum is 3105) and `TRAIN_COMMAND` (for example `.venv/bin/python scripts/train.py --name s-core --preset small --resume`). Leave `GPU_POWER_LIMIT` empty. `.env` is git-ignored.
2. Allow the clock commands without a password, because the service has no terminal (`sudo visudo -f /etc/sudoers.d/nvidia-clock`; check the path with `command -v nvidia-smi`; replace `youruser`):

   ```
   youruser ALL=(root) NOPASSWD: /usr/bin/nvidia-smi -lgc *, /usr/bin/nvidia-smi -rgc
   ```

3. Try the cap by hand first: `scripts/gpu-power.sh on`, watch `nvidia-smi` under load, then `scripts/gpu-power.sh off`. Undo manually with `sudo nvidia-smi -rgc`. The cap also resets on reboot.
4. Install and start the service:

   ```
   mkdir -p ~/.config/systemd/user
   ln -sf "$PWD/systemd/hoardwyrm-train.service" ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now hoardwyrm-train
   journalctl --user -u hoardwyrm-train -f      # follow the log
   systemctl --user stop hoardwyrm-train        # stop it (the trainer checkpoints first)
   ```

   The unit assumes the repo is at `~/Development/hoardwyrm`; edit the paths if you move it. To keep it running while you are logged out of the session, `loginctl enable-linger $USER` (not needed for the lock-screen mode, which needs a session).
5. Check without starting anything: `scripts/idle-runner.sh status`.

Tested here with a dummy trainer: it started after the idle period, received SIGTERM on activity, "checkpointed", and left no stray processes. With the real trainer and the screen turned off it started, applied the clock cap, saved a checkpoint on stop and removed the cap (2026-12-08, `docs/training.md`). The systemd service has not been tested.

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
- [ ] **4. Core pretraining**: ~3B tokens for ~150M params (about 20 tokens per parameter). Ran as `l-core` (`large` mixture) with `--docs-share 0.01`; finished at step 89,493 and evaluated (`docs/eval.md`). Unchecked because retrieval far back in a 128k window does not work yet; `l-core-v2` (`--schedule core-context`) is next.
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
