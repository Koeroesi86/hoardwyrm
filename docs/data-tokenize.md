# Tokenizing into shards

Command: `scripts/data-tokenize.py run --workers 1`, then `report`. Input `data/packed`, output `data/shards` (55 GB), tokenizer `tokenizer/tokenizer.json`. Finished 2026-12-07.

## Format

- Document: `<|lang:X|>`, then per file `\n### file: path\n` and its content, then `<|endoftext|>`.
- A repository over 131,072 tokens is split at file boundaries; a single file over that is cut (counted as truncated).
- Train files become fill-in-the-middle (prefix, suffix, middle) with probability 0.5; eval files never do.
- Look-alikes of special tokens in file text are broken up, so content cannot produce a control token.
- Per pack: `<split>-pack-NNNNN.bin` (uint16 ids) and `.idx.npy` (document offsets). `scripts/hoardwyrm/loader.py` cuts the training windows.

## Counts

| language | train tokens | eval tokens | train docs | eval docs | FIM files | truncated files | broken specials |
|---|---|---|---|---|---|---|---|
| go | 4,676,407,831 | 238,559,895 | 392,460 | 20,667 | 1,922,085 | 598 | 28 |
| python | 15,114,181,242 | 784,019,420 | 1,559,219 | 81,698 | 5,691,161 | 1,727 | 4,179 |
| rust | 1,955,150,956 | 101,850,958 | 137,064 | 7,194 | 586,793 | 386 | 33 |
| typescript | 5,951,535,778 | 326,829,652 | 595,931 | 31,390 | 4,403,347 | 664 | 53 |
| **total** | 27,697,275,807 | 1,451,259,925 | 2,684,674 | 140,949 | 12,603,386 | 3,375 | 4,293 |

## Notes

- The core schedule (3B tokens) with equal language weights takes 0.75B tokens per language, about 38% of the Rust train tokens and 5% of the Python ones.
- Extra sources and a quality filter are still open (`docs/data-sources.md`); adding them means re-running filter, dedup, pack and tokenize.
