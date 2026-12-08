# Repo packing

`scripts/data-pack.py run` reads `data/deduped`, groups files by repository and orders them. Rules per language are in `scripts/packing.py`.

Output: `data/packed/<language>/pack-*.parquet`, one row per repository (`language`, `repo`, `split`, ordered `paths`, `kinds`, `contents`, `linked`, `stars` of the repository), plus `stats.json` per language and `manifest.json`. Path markers, FIM and tokenizing are left to the tokenize stage.

## Method

- Repositories are spread over several shards (73% of Rust repositories, measured on a sample), so pass 1 buckets rows by a hash of the repository name and pass 2 orders each bucket. Temporary buckets are deleted at the end.
- Order: sources depth-first after the files they import (entry points with the shortest path first, cycles cut at the first revisit), each test right after the source with the same stem (same directory preferred; generic names such as `index`, `main`, `mod` only pair within a directory), unpaired tests last.
- Import resolution is regex and path matching inside the repository, not a parser. An import that does not resolve adds no edge. Covered: Python (absolute and relative), TypeScript/JavaScript (relative paths, `.js` to `.ts`, `index`), Rust (`mod x;`, `use crate::`), Go (import path suffix matches a directory).
- A repository is cut at 2 MB of text (files at the end of the order are dropped). A path that appears twice in one repository keeps one copy.

## Results (measured)

| Language | Repos | Files | Test files | Files with a resolved link | Repos cut | Files cut | Size on disk |
|---|---|---|---|---|---|---|---|
| Go | 405,725 | 4,040,657 | 782,094 | 2,413,088 | 196 | 76,314 | 3.2 GB |
| Python | 1,619,741 | 11,974,827 | 1,533,916 | 6,325,586 | 825 | 158,980 | 13 GB |
| Rust | 140,841 | 1,236,470 | 88,488 | 700,464 | 176 | 23,337 | 1.5 GB |
| TypeScript | 615,101 | 9,265,107 | 774,559 | 6,767,558 | 375 | 136,779 | 4.8 GB |

Accounting holds for every language: files kept + files cut + duplicate paths (4, 88, 16, 70) = input files. These counts are from the 2026-12-07 rebuild. In the first run, Go took 80 seconds with 4 workers and the whole run was a few minutes with 6.

"Link" means the file imports a repository file, is imported by one, or is a test paired with a source. It is not a measure of correctness.

## Spot check

One Rust repository (`56quarters/whisper-mk2`): in the `cabi` crate, `common.rs`, `header.rs`, `points.rs` come before the `lib.rs` that declares them; `tests/lib.rs` is last. Only one repository was looked at, and no precision or recall of the import resolution has been measured.

## Open

- Measure test pairing and import resolution on a labelled sample.
- Tokenize stage: path marker format, FIM, short-document and long-document sets (4k to 32k, up to 128k).
