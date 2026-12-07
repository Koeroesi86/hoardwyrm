# Dedup stage (roadmap step 2, part 3)

`scripts/data-dedup.py` turns `data/filtered/` into `data/deduped/` (same schema, one shard per input shard, zstd Parquet).

## Rules

1. `benchmark-repo`: drop files of repositories on `BENCHMARK_REPOS` (`scripts/filters.py`). The filter stage got this rule after the first runs, so it is applied here to the existing output.
2. `duplicate`: files with the same `contentHash` are reduced to one, across all languages and shards. The first file in (language, shard, row) order is kept.
3. `duplicate-of-eval`: an eval copy always wins. A train file whose hash also appears in eval is dropped, so no file is in both splits.

Not done: near-duplicate removal. Measured and too small to be worth it (see "Near-duplicates" below). `contentHash` is 64-bit, so a false match is possible but expected on the order of 1e-5 files over the whole dataset (estimate).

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

## Near-duplicates (measured 2026-12-07)

```
.venv/bin/python scripts/data-neardup.py
```

All of `data/deduped`, about 1 file in 20 picked by its smallest 5-word shingle, overlap threshold 0.8 (MinHash estimate),
4 workers, 29.8 min on the laptop CPU.

| Language | Files picked | Redundant files | Redundant text | Eval files with a train near-copy |
|---|---|---|---|---|
| typescript | 426,305 | 0.17% | 0.12% | 0.35% |
| python | 589,582 | 0.37% | 0.28% | 0.63% |
| rust | 64,116 | 0.21% | 0.18% | 0.28% |
| go | 219,978 | 0.17% | 0.14% | 0.20% |

About 90% of the redundant files come from another repository (forks, tutorials, scaffolding). The method misses pairs
that do not share their smallest shingle, so the shares read slightly low.

Conclusion: do not remove near-duplicates. It would take out under 0.4% of the text and need the later stages re-run.

## Non-code in the TypeScript data (checked 2026-12-07)

The largest TypeScript near-duplicate cluster led to a scan of all 9,433,135 deduplicated TypeScript files (23.6e9
characters). `.ts` is also used by other formats.

| Found by | Files | Share of files | Share of characters | What they are |
|---|---|---|---|---|
| content starts with `<?xml`, `<!DOCTYPE` or `<TS` | 8,547 | 0.091% | 0.97% | the examples shown are Qt translation files |
| path `videos/.../<number>.ts` | 22,493 | 0.238% | 0.013% | the examples shown are Git LFS pointers to video segments |
| control bytes | 1,195 | 0.013% | 0.043% | the examples shown are ordinary source files |
| U+FFFD | 526 | 0.006% | 0.055% | the examples shown are ordinary source files |

Both are now filter rules (`NON_CODE_RULES` in `scripts/filters.py`), applied by the dedup stage and by future filter runs.
The first version of the XML rule covered only `.ts`; 3,309 `.tsx` files were XML too (the examples shown are Tiled map tilesets), so it covers both.

Rebuild of 2026-12-07 (with the documentation sources): 26,944,680 files in, 26,912,649 out. Dropped: 23,175 Git LFS pointers,
8,709 XML files, 89 from benchmark repositories, 58 exact duplicates (21 of them train copies of eval files).
