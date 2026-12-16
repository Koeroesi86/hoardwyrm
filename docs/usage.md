# Commands: probe, data, evaluation, training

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

## Data filtering

`scripts/data-filter.py` filters the downloaded shards (license allowlist, quality, generated code, benchmark leakage, secret and e-mail redaction, train/eval split by repository). Details and measured numbers: `docs/data-filter.md`.

```
.venv/bin/python scripts/data-filter.py benchmarks                 # once: fetch HumanEval, MBPP, MultiPL-E tasks for leakage removal
.venv/bin/python scripts/data-filter.py run                        # all downloaded shards, 8 workers by default
.venv/bin/python scripts/data-filter.py run --languages rust --max-shards 1 --workers 1
.venv/bin/python scripts/data-filter.py report                     # totals per language and drop reason
```

Output goes to `data/filtered/<language>/` (resumable, one stats file per shard, plus a `benchmark-drops.jsonl` audit log for new runs). It can run while the download is still going: it only takes shards that are finished. Rust shard 0 keeps 90.6% of its files. Deduplication is the next stage.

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
