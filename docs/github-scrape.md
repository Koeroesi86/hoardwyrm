# GitHub commit scraper: first small run (2026-12-18)

Command (no token, clones deleted afterwards; network and CPU only):

    scripts/py.sh scripts/data-github.py scan --repo pallets/click --repo sindresorhus/ky --repo spf13/cobra \
        --repo serde-rs/json --repo BurntSushi/ripgrep --max-commits 400

| repository | commits read | kept | too long |
|---|---|---|---|
| sindresorhus/ky (typescript) | 400 | 144 | 79 |
| spf13/cobra (go) | 400 | 74 | 93 |
| serde-rs/json (rust) | 400 | 46 | 171 |
| pallets/click (python) | 400 | 11 | 159 |
| BurntSushi/ripgrep (rust) | 0 | 0 | skipped: license files not recognised |

- Kept 275 of 1600 commits (17%), 2.8M characters. The scan took about a minute.
- Drops: too-long 502, no-code 389, vague-message 118, no-modified-source 107, bump 96, too-many-files 35, bot 34,
  formatting 16, revert 11, ai-marked 6, whitespace-only 5, other-license-at-commit 2, file-license 2, others 2.
- Score, read on the 12 highest and 12 lowest of the first pass: the highest were explained bug fixes and features, mostly
  from `ky`; the lowest were small edits with a bare subject. A look at a sample, not a measure of training value.
- Fixed after the first pass: a copyright notice with a line break split its row in the credit list, and subjects such as
  "Update testing.py" counted as informative.

## Rescan with long files cut to the changed regions (same day, same command, state deleted first)

A file that does not fit in 20,000 characters is now cut to its first 20 lines and the surroundings of each change
(60, 30, 15 or 5 lines, the widest that fits, reaching to a blank line), with `...` comments for what was left out.

| repository | kept before | kept | too long before | too long |
|---|---|---|---|---|
| sindresorhus/ky | 144 | 206 | 79 | 17 |
| spf13/cobra | 74 | 160 | 93 | 7 |
| serde-rs/json | 46 | 215 | 171 | 2 |
| pallets/click | 11 | 151 | 159 | 19 |
| total | 275 | 732 | 502 | 45 |

- Kept 732 of 1600 commits (46%), 7.6M characters; 457 of them have a cut file.

Conclusion: the collector works on real repositories, and cutting long files brought `too-long` from 502 to 45. The
remaining ones exceed the limit on changed lines or on the diff and message alone, or their regions do not fit. A cut
file is not compilable code; whether such samples help training as much as whole files is not measured. `ripgrep` shows
that a dual license stated in an unrecognised file skips the whole repository.

## Scaled-up run (same day)

Commands (no token; candidates are the 100 most-starred repositories per language with at least 500 stars):

    scripts/py.sh scripts/data-github.py discover --min-stars 500 --limit 100
    scripts/py.sh scripts/data-github.py scan --max-minutes 240 --max-commits 1000

324 candidates passed the license pre-filter (including the five of the first run), 248 were within `--max-repo-mb 500`,
and all 248 were visited within the time limit. 26 were skipped for their license files.

| language | repositories with kept commits | commits | million characters | median score |
|---|---|---|---|---|
| go | 65 | 20,062 | 213.6 | 0.65 |
| python | 46 | 10,045 | 114.6 | 0.645 |
| rust | 57 | 15,836 | 191.2 | 0.623 |
| typescript | 45 | 12,103 | 132.9 | 0.633 |
| total | 213 | 58,046 | 652.3 | |

- Drops: no-code 58,492, ai-marked 22,405, too-many-files 15,697, bot 15,041, too-long 7,765, no-modified-source 7,749,
  vague-message 6,974, bump 5,729, other-license-at-commit 2,327, formatting 1,099, too-large 668, revert 531,
  generated 436, private-key 251, whitespace-only 183, too-small 88, file-license 67, others 108.
- The records take 675 MB in `data/github/`. Counts are before `import`, which keeps at most 500 commits per repository
  and drops duplicates, so the imported total will be lower.
- The five repositories of the first run were not rescanned past their 400 commits unless new commits had been pushed.

## Import and v3 build (2026-12-18)

    scripts/py.sh scripts/data-github.py import
    export HOARDWYRM_BUILD=v3 HOST_MEMORY_MAX=16G
    scripts/py.sh scripts/data-dedup.py run --workers 4
    scripts/py.sh scripts/data-pack.py run --workers 4
    scripts/py.sh scripts/data-tokenize.py run --workers 2
    scripts/py.sh scripts/contamination-check.py run
    scripts/py.sh scripts/contamination-check.py report

`import` kept 55,755 commits (at most 500 per repository), and dedup dropped none of them. The build took 2 hours 55
minutes including the contamination check, and takes 122 GB in `data/v3/`. `data/shards` and `data/v2` were not touched.

| language | imported commits | v2 train tokens | v3 train tokens | added |
|---|---|---|---|---|
| go | 19,127 | 5,750,375,923 | 5,819,539,582 | 69.2M (1.2%) |
| python | 9,606 | 16,332,405,242 | 16,363,880,296 | 31.5M (0.19%) |
| rust | 15,360 | 3,153,942,493 | 3,207,084,691 | 53.1M (1.7%) |
| typescript | 11,662 | 7,099,850,162 | 7,135,801,408 | 36.0M (0.51%) |
| total | 55,755 | 32,336,573,820 | 32,526,305,977 | 189.7M (0.59%) |

Eval tokens are the same as in v2 (the commits are train only). The train split has 55,755 more files than v2, the number
of imported commits. Benchmark overlap is in [contamination.md](contamination.md). Nothing has been trained on v3, so the
effect of the data is not measured.
