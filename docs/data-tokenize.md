# Tokenizing into shards

Command: `scripts/data-tokenize.py run --workers 1`, then `report`. Input `data/packed`, output `data/shards` (55 GB), tokenizer `tokenizer/tokenizer.json`. Finished 2026-12-07, rebuilt the same day with the official docs and the non-code rules (`data-dedup.md`).

## Format

- Document: `<|lang:X|>`, then per file `\n### file: path\n` and its content, then `<|endoftext|>`.
- A repository over 131,072 tokens is split at file boundaries; a single file over that is cut (counted as truncated).
- Train files become fill-in-the-middle (prefix, suffix, middle) with probability 0.5; eval files never do.
- Look-alikes of special tokens in file text are broken up, so content cannot produce a control token.
- Per pack: `<split>-pack-NNNNN.bin` (uint16 ids), `.idx.npy` (document offsets) and `.docs.npy` (marks documents from `data-docs.py`, for `train.py --docs-share`), `.signals.npy` (stars, tests and links of the repository, for `--quality-share`). `scripts/hoardwyrm/loader.py` cuts the training windows.

## Counts

| language | train tokens | eval tokens | train docs | eval docs | FIM files | truncated files | broken specials |
|---|---|---|---|---|---|---|---|
| go | 4,678,389,530 | 238,559,683 | 392,480 | 20,666 | 1,922,403 | 598 | 28 |
| python | 15,120,167,819 | 784,008,711 | 1,559,250 | 81,696 | 5,691,519 | 1,727 | 4,179 |
| rust | 1,958,692,761 | 101,850,958 | 137,097 | 7,194 | 587,361 | 386 | 33 |
| typescript | 5,893,346,068 | 324,464,296 | 592,747 | 31,237 | 4,391,328 | 638 | 53 |
| **total** | 27,650,596,178 | 1,448,883,648 | 2,681,574 | 140,793 | 12,592,611 | 3,349 | 4,293 |

## Notes

- The core schedule (3B tokens) with equal language weights takes 0.75B tokens per language, about 38% of the Rust train tokens and 5% of the Python ones.
- Extra sources and a quality filter are still open (`docs/data-sources.md`); adding them means re-running filter, dedup, pack and tokenize.

## Memory (2026-12-11)

The v2 build ran out of memory with the default 3 workers: a worker encoded a whole pack at once and peaked at 15.5 GiB on the
largest v2 Go pack. It now encodes 256 repositories at a time and peaks at 1.6 GiB on the same pack, with byte-identical output
(37 s against 35 s, one worker with all threads).
