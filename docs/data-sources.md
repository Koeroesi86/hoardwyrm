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

## Further sources (to settle before core training starts)

Decision: the data is finalised before pretraining begins, so the best sources and quality filters are in place first. Judgement from memory, not checked source by source: verify each license and its terms before adding anything. Every added source gets a recorded source, version, license filter and opt-out handling (project rule), and goes through `scripts/filters.py` and the dedup stage like the Stack.

| source | what it adds | license and access | state |
|---|---|---|---|
| Stack v2 via Software Heritage | newer code (2023 onwards), per-file license fields | needs an agreement with Software Heritage / INRIA | only if newer-feature coverage proves to be a gap |
| GitHub directly | hand-picked repositories only (standard libraries, official examples) | per-repository license; API is rate-limited | not a bulk source |
| Package registries (crates.io, PyPI, npm, Go modules) | released, versioned code with real project layout | declared per package | overlaps the Stack heavily; exact dedup removes copies |
| Official documentation (Rust book, Go docs, Python docs, MDN) | prose that explains code | varies per project, check each | small, cheap, low risk; first to add |
| Commits and issues (StarCoder data) | edit, review and bug-fix text | license fields to verify | later; useful for the review and diff work in `docs/plan.md` |
| Stack Overflow dump | question and answer pairs | CC BY-SA (share-alike), clashes with MIT | off-limits unless the license question is settled |
| Math and general text | reasoning | separate datasets, each its own license | a few percent at most; not evaluated |
| Synthetic data from another model | targeted examples | hosted model terms mostly forbid training on outputs | prefer a local open-weight model |

Order: (1) official documentation for the four languages, (2) model-rated quality filter (`docs/plan.md`, "Model-rated data quality"), (3) Stack v2 only on evidence. Judging any of these needs the eval harness, at least its per-language perplexity part, so that is built before the final data decision.
