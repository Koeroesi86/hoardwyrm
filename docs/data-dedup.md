# Dedup stage (roadmap step 2, part 3)

`scripts/data-dedup.py` turns `data/filtered/` into `data/deduped/` (same schema, one shard per input shard, zstd Parquet).

## Rules

1. `benchmark-repo`: drop files of repositories on `BENCHMARK_REPOS` (`scripts/filters.py`). The filter stage got this rule after the first runs, so it is applied here to the existing output.
2. `duplicate`: files with the same `contentHash` are reduced to one, across all languages and shards. The first file in (language, shard, row) order is kept.
3. `duplicate-of-eval`: an eval copy always wins. A train file whose hash also appears in eval is dropped, so no file is in both splits.

Not done: near-duplicates (MinHash). The Stack is already near-deduplicated, and the measured exact-duplicate rate below is tiny, so MinHash is only worth adding if a sample check finds many near-copies. `contentHash` is 64-bit, so a false match is possible but expected on the order of 1e-5 files over the whole dataset (estimate).

## Measured (all four languages, one run, about 2 minutes with 6 workers)

| | Files in | Files out | Text out | Eval files |
|---|---|---|---|---|
| Python | 12,133,410 | 12,133,302 | 56.10 GB | 607,116 |
| TypeScript | 9,433,173 | 9,433,135 | 23.59 GB | 493,995 |
| Go | 4,116,373 | 4,116,372 | 14.80 GB | 199,393 |
| Rust | 1,258,691 | 1,258,691 | 7.55 GB | 65,342 |
| **Total** | **26,941,647** | **26,941,500** | **102.04 GB** | 1,365,846 |

Dropped: 147 files in total: `benchmark-repo` 89, `duplicate` 37, `duplicate-of-eval` 21. The low duplicate count is expected from a deduplicated source.

## Checks done on the output

- 26,941,500 rows with 26,941,500 distinct hashes.
- No hash appears in both train and eval.
- No file of a `BENCHMARK_REPOS` repository is left.
- Schema identical to the filter output.
- The keep/drop logic was also tested on a synthetic case (train duplicate, eval wins over train, blocked repository is never the keeper).

## Usage

```
.venv/bin/python scripts/data-dedup.py run --workers 6   # needs all four languages in data/filtered
.venv/bin/python scripts/data-dedup.py report
```

Resumable per shard (existing outputs are skipped). After changing the input, delete `data/deduped` to redo it. `data/deduped` is 28 GB and `data/filtered` is 28 GB; `data/filtered` can be deleted once nothing needs it, but it is the only copy with the filter stats beside it, so keep it until the packing stage works.
