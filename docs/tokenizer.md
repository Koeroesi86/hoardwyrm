# Tokenizer (roadmap step 1)

Shared byte-level BPE, vocab 32768, trained by `python scripts/tokenizer.py train` on TypeScript, Python, Rust and Go.
Output: `tokenizer/tokenizer.json` and `tokenizer/manifest.json` (both committed; small).

Version 2 (current, retrained after the data pipeline): trained on `data/deduped` (the filtered, deduplicated Stack v1), train split only,
150 MB per language (132 MB for Rust, which has only 21 shards) from 24 seeded random shards with evenly spaced rows, so many repositories
contribute. Files over 200 KB are skipped for training. Version 1 was trained on 60 MB per language of a 10,000-file sample
(`bigcode/the-stack-smol-xl`); a backup is in `data/tokenizer-v1/` (git-ignored).

Special tokens: `<|endoftext|>`=0, `<|pad|>`=1, FIM prefix/middle/suffix, one `<|lang:NAME|>` tag per language
(used for expert routing) and **32 reserved tags** (`<|lang:reserved0|>` to `reserved31`; version 1 had 12). The grouped expert plan
(`docs/plan.md`) needs about 20 language tags and a few task tags, so 32 leaves margin without a vocab change.
Digits are split individually; whitespace and indentation are learned by BPE.

## Held-out results (`python scripts/tokenizer.py report`, 1500 eval files per language)

Eval files come from the repository-hash eval split of `data/deduped` (no eval repository is in the training sample), sampled evenly from 8
seeded shards per language. Both versions were measured on the same files. Version 1 may have seen some of these repositories (its sample
was random Stack files), so the comparison favours version 1 if anything.

| language | v1 bytes/token | **v2 bytes/token** | v2 tokens/line | GPT-2 bytes/token | v2 distinct ids | v2 ids for 99.99% |
|---|---|---|---|---|---|---|
| typescript | 3.58 | **3.63** | 8.4 | 2.34 | 19445 | 19343 |
| python | 3.47 | **3.50** | 10.3 | 2.20 | 23004 | 22816 |
| rust | 3.36 | **3.37** | 9.6 | 2.02 | 21255 | 20983 |
| go | 3.01 | **3.01** | 9.3 | 2.57 | 21028 | 20832 |

- Version 2 is equal or slightly better in every language (+1.4% TypeScript, +0.9% Python, +0.3% Rust, 0% Go) and has 20 more reserved tags.
- The v1 numbers in the earlier version of this file (3.89 / 3.61 / 3.67 / 3.07) were measured on a small sample that overlapped its
  training data, so they were optimistic; the table above is the honest comparison.
- Every language compresses 1.3-1.6x better than the GPT-2 tokenizer. Go is the weakest (about 3.0 bytes/token) and did not improve with more data.
- About 30.6k of 32.8k ids occur in at least one language; each language alone uses 19-23k ids on 1500 files (sample-limited), so per-language
  vocab trimming would drop roughly a third of the embedding rows. Re-measured on the full corpus: it is 1-6M rows at a sensible threshold, see `docs/vocab-trim.md`.
- Special-token and round-trip checks pass on sample code (checked for Rust, Python, Go and TypeScript).
- Not covered: JavaScript, HTML, CSS, Java and the other planned group languages. A tokenizer trained on four languages will compress them
  worse. Retrain once the second batch of languages is downloaded and before any model is trained on them.

## Data and license policy

The project is MIT-licensed, so training data is restricted to files whose **every** detected license is in the allowlist
(`ALLOWED_LICENSES` in `scripts/filters.py`): MIT, MIT-0, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, 0BSD, Unlicense, CC0-1.0, Zlib, BSL-1.0.
Files with no license, copyleft licenses, or odd detections (for example RSA-MD, Net-SNMP, CC-BY) are dropped.
Even permissive licenses require keeping copyright notices, so keep the provenance manifest and ship a NOTICE with the weights.
This is a policy, not legal advice.

Source: `bigcode/the-stack-dedup` through `scripts/data-filter.py` and `scripts/data-dedup.py` (see `docs/data-filter.md`, `docs/data-dedup.md`).

Quality filters: max line length 1000, mean line length 100, alphanumeric fraction 0.25-0.9, skip vendor, node_modules,
third_party, dist, build, target, minified, generated and `.d.ts` files. Exact-duplicate removal is in the dedup stage.
