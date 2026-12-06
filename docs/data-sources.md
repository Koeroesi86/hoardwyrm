# Data sources for pretraining (roadmap step 2)

Constraint: the project is MIT-licensed, so only permissively licensed code (allowlist in `docs/tokenizer.md`),
with per-file license metadata so the filter can be applied and audited. Prefer official, gated-with-terms sources over unofficial mirrors.

Compressed parquet sizes below are from the Hugging Face file listings; text size is roughly 3x larger (estimate).

| source | access | content | TypeScript / Python / Rust / Go (parquet) | notes |
|---|---|---|---|---|
| `bigcode/the-stack-dedup` (Stack v1) | gated "auto": accept terms on the Hub, use a token | included, per-file `max_stars_repo_licenses` | 14.8 / 28.6 / 3.4 / 10.5 GB | permissive-only by construction, near-deduplicated; data from ~2022. **Recommended.** |
| `bigcode/starcoderdata` | gated "auto" | included | 10.5 / 23.2 / 2.9 / 8.1 GB | derived from Stack v1, plus PII redaction, issues and commits; license fields to verify |
| `bigcode/the-stack-v2-dedup` | gated; bulk download needs an agreement with Software Heritage / INRIA | metadata only; content from Software Heritage S3 | metadata 3.6 / 8.6 / 0.3 / 1.4 GB | newer (2023), `license_type` and `detected_licenses` fields; heavier setup |
| `jordangong/the-stack-v2-smollm3` | ungated third-party mirror with content | included | 38 / 129 / 9 / 39 GB | **do not use**: unofficial redistribution that sidesteps the Software Heritage bulk-download terms and includes non-permissive code |
| `HuggingFaceTB/stack-edu` | ungated, metadata only (blob ids + quality scores) | no, content from Software Heritage | n/a | useful later as a quality filter, same access issue as v2 |

## Recommendation

Use Stack v1 dedup (`bigcode/the-stack-dedup`), restricted by the license allowlist and the quality filters in `scripts/tokenizer.py`.

- Rust is the smallest at about 3.4 GB of parquet, so roughly 3B tokens after filtering and dedup (estimate, assumes ~3x compression and ~3.7 bytes/token; the license allowlist drops about 10-20% of files in the sample). The core needs about 3.4B tokens in total, so each language can contribute about 0.85B tokens; Rust specialist training would repeat data (2-4 epochs is fine).
- Python is the largest and will need down-sampling to keep the languages balanced.
- The data is from about 2022, so newer language features are underrepresented. Accept this for now; revisit with Stack v2 only if a Software Heritage agreement is obtained.

## What you need to do

1. Create a Hugging Face account token, accept the terms on the dataset page of `bigcode/the-stack-dedup`, then run `hf auth login` (not done yet: no token is configured on this machine).
2. Then the data pipeline can stream only the four language folders (about 57 GB of parquet) rather than the whole dataset.
