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

## Documentation and educational text: license check

Checked on 2026-12-07 by web search restricted to the official sites and repositories (a "primary" entry means the official page or license text turned up in the results; it is not a legal opinion). Rule for this project: MIT-licensed code, weights possibly published. Allowed: public domain, CC0, MIT, BSD, Apache-2.0, and CC BY with attribution kept in a list for the model card (how attribution applies to weights is unsettled). Not allowed: share-alike (CC BY-SA), non-commercial (NC), no-derivatives (ND), and sites whose terms forbid scraping.

| source | license found | evidence | use |
|---|---|---|---|
| Rust book, Rust by Example | Apache-2.0 or MIT, at your option | primary: `COPYRIGHT` of rust-lang/book, README of rust-by-example | yes |
| Rust reference | Apache-2.0 and MIT shown by the repository | only the repository sidebar, license files not read | yes, after reading `LICENSE-*` |
| Python docs | "Python Software Foundation License Version 2"; examples dual PSF v2 and Zero-Clause BSD from Python 3.8.6 | primary: docs.python.org/3/license.html | yes; take 3.8.6 or later for the code examples |
| PEPs | PEP 12 and PEP 1: public domain or CC0-1.0-Universal, required for new PEPs | primary: peps.python.org (PEP 12, PEP 1) | yes for new PEPs; older PEPs used "public domain or Open Publication License", check each |
| Go site and docs | content CC BY 4.0, code BSD ("exceptions noted case by case") | primary: go.dev/copyright; `golang/website` LICENSE is BSD-3-Clause | yes with attribution; Effective Go and Code Review Comments not individually checked |
| TypeScript handbook | docs CC BY 4.0 (`LICENSE`), code MIT (`LICENSE-CODE`) | repository notice and the CC BY 4.0 text at `v2` | yes with attribution |
| Google style guides | guides CC BY 3.0, code samples Apache-2.0 | README and `LICENSE` of google/styleguide; an earlier SourceForge "ShareAlike" label was wrong | yes with attribution; Go Code Review Comments and Effective Dart live elsewhere |
| MDN | prose CC BY-SA 2.5 or later; code samples CC0 from 2010-08-20, MIT before | primary: MDN attribution page, which also says that since the 2020 platform change there is no way to tell which license a page needs | skip: prose is share-alike, and the code license cannot be told per page |
| IETF RFCs | code components Revised BSD; no right to derivative works of the text outside the IETF process | Trust Legal Provisions and FAQ; an earlier search summary claiming CC BY 4.0 for the text was not supported | RFC code components only, not the prose |
| W3Schools | owned by W3Schools; its terms list scraping and crawling as prohibited, and mass, verbatim or commercial copying as not allowed | terms page and campus terms | no |
| Open Guide to Data Structures and Algorithms | CC BY 4.0 | Open Textbook Library listing | yes with attribution; check the book's own page |
| Open Data Structures (Morin) | listings disagree (CC BY-NC-ND, CC BY 2.5, CC BY) | Open Textbook Library, BCcampus, LibreTexts | no until the edition is checked at the source |
| Think Data Structures (Downey) | CC BY-NC-SA | Open Textbook Library | no |
| MIT OpenCourseWare, Wikipedia, Stack Overflow | CC BY-NC-SA, CC BY-SA, CC BY-SA | known from memory, not re-checked here | no |

## More sources found

- **Markdown and docs inside the Stack.** The Stack v1 language list includes Markdown (partial list seen, not the full file). The dataset card's rule is that a file is included if at least one repository containing it has a permissive license, which is weaker than the project rule (every detected license must be on `ALLOWED_LICENSES`). The existing filter already applies the stricter rule, so a markdown pass over the same dataset uses the same allowlist. The card notes that the license detector can misclassify, and the v1.0 paper's permissive list still contained MPL-2.0 and EPL-1.0 (v1.1 removed weak copyleft), so the allowlist must be checked against the folder actually downloaded. Not done yet; needs a second download of the markdown folder and a quality check of what it holds.
- **Common Pile v0.1** (arXiv 2506.05209): about 8 TB of public-domain and openly licensed text from 30 sources, including code, papers, books and educational resources, with the collection and processing code released. "Openly licensed" follows the Open Definition 2.1, which permits share-alike licenses, so it can contain content that this project excludes. Use only after filtering by license per source. Not looked at in detail.
- **Textbooks:** the Open Textbook Library is a catalogue with per-book licenses; only CC BY and public-domain books qualify.

## Second pass (2026-12-07)

- Rust: the project is dual Apache-2.0/MIT, and the Rustonomicon and the Rust specification repositories ship `LICENSE-APACHE` and `LICENSE-MIT`. The reference was seen only through a mirror. Rust API guidelines and RFCs not found.
- Go: go.dev/copyright covers the whole site (CC BY 4.0 content, BSD code), so Effective Go is presumably covered, but no result names it. Code Review Comments is a wiki and was not found. Go by Example: CC BY 3.0 only via a derivative project's note. Tour of Go: the repository code is BSD, lesson text not confirmed.
- Older PEPs: before the CC0 rule, PEP 1 allowed "public domain or Open Publication License", so some old PEPs carry the OPL. PEP 8 is public domain. Take only PEPs whose text says public domain or CC0.
- Exercism Go track: MIT (mirror shows it). The Algorithms: not found.

### Third pass: from the repositories (gh api and a clone of python/peps)

- Rust reference, API guidelines, RFCs, book: `LICENSE-APACHE` and `LICENSE-MIT` in each repository (the book also has `COPYRIGHT`). Dual Apache-2.0/MIT.
- `golang/website` and `golang/tour`: BSD-3-Clause `LICENSE` only; the CC BY 4.0 content grant is the go.dev/copyright page, not a file.
- Go by Example (mmcgrana/gobyexample): README says CC BY 3.0, copyright Mark McGranaghan. Attribution needed.
- google/styleguide README: guides CC BY 3.0, code samples Apache-2.0.
- TheAlgorithms/Python: MIT.
- python/peps (748 `pep-*.rst` files): 6 files name the Open Publication License (exclude); 36 carry neither public domain, CC0 nor Open Publication wording (exclude until read). The rest are usable.

### Fourth pass: Go pages (clone of golang/website, golang/tour, golang/go.wiki)

- Effective Go (`_content/doc/effective_go.html` in golang/website) has no license of its own; it is part of the site, so the go.dev copyright page applies (CC BY 4.0, "except as noted"). The page itself says it is not updated since 2009, so it lacks generics and modules; low value, low priority.
- Go Code Review Comments exists as `CodeReviewComments.md` in the Go wiki repository, which has no license file. It is served under go.dev, so the same site-wide notice presumably applies; that is an inference, not a stated license. Use only with that caveat.
- Tour of Go: `golang/tour` has only the BSD-3-Clause `LICENSE` and no Creative Commons text, so lessons are under BSD-3-Clause (attribution of the notice required).

## Added: official documentation (2026-12-07)

`scripts/data-docs.py` (`fetch`, `check`, `import`, `attribution`) clones the official repositories into `data/docs-raw/` and writes
`data/filtered/<language>/docs.parquet`, which the dedup stage then treats like the Stack.

- **Source and version:** the repositories and commits in [attribution.md](attribution.md). An existing clone is not updated; delete it to take a newer commit.
- **License filter:** `DOC_LICENSES` (`scripts/filters.py`) is the Stack allowlist plus CC BY 3.0, CC BY 4.0, PSF 2.0 and public domain. The wider set applies to these sources and, since 2026-12-10, to any further dataset with attribution in `CREDITS.md`; the Stack keeps its own allowlist. A source fails if its license files are missing. PEPs are checked per file: public domain or CC0 wording, and no Open Publication License.
- **Opt-out:** these are projects' own published documentation under open licenses, so there is no opt-out list. To remove a source, delete its entry in `SOURCES` and rebuild.
- **Other filters:** content rules, benchmark leakage and redaction apply. Line-length and alphanumeric rules do not. All rows are train, so the eval stays code only.
- **Left out:** the Go wiki (license only inferred), MDN, textbooks and TheAlgorithms (not official documentation).
- **Correction:** the Tour of Go lessons are no longer in `golang/tour`; they are in `golang/website` (`_content/tour`), so the site's terms apply, not only BSD-3-Clause.

Measured with `check`:

| language | sources | characters | share of the deduplicated code (by size) |
|---|---|---|---|
| Python | docs.python.org sources, PEPs, Google style guide | 23.2 M | 0.04% |
| Rust | book (707 includes inlined), by example, reference, API guidelines, RFCs, Rustonomicon | 12.7 M | 0.17% |
| Go | go.dev docs, reference, blog and tour, Go by Example, Google style guide | 6.4 M | 0.04% |
| TypeScript | handbook, Google style guide | 2.1 M | 0.01% |

Dropped: 34 PEPs for license wording, 81 near-empty pages, 1 generated page, 1 page with a private key block.
This is very little text. With uniform sampling it is unlikely to change the model measurably (judgement, not tested); `train.py --docs-share` samples it more often (`training.md`).

## Added: coding fundamentals (2026-12-07)

21 more entries in `SOURCES`, same importer, same filters, train split only. Licenses were read from the license file or README of each
repository on that day; commits and holders are in [attribution.md](attribution.md). Source, version and opt-out handling are as above.

| topic | sources (license) |
|---|---|
| algorithms and data structures | OpenDSA (MIT), Open Data Structures (CC BY 2.5 CA), TheAlgorithms Python, Rust, Go, TypeScript (MIT) |
| design and architecture | The Architecture of Open Source Applications (CC BY 3.0), 500 Lines or Less (CC BY 3.0, code MIT), System Design Primer (CC BY 4.0), 12-factor (MIT) |
| engineering practice and APIs | Google eng-practices (CC BY 3.0), Microsoft engineering playbook (CC BY 4.0, code MIT), Google AIP (CC BY 4.0, code Apache 2.0), Microsoft API guidelines (CC BY 4.0) |
| testing, concurrency, idioms | Learn Go with Tests (MIT), go-patterns (Apache 2.0), Comprehensive Rust (CC BY 4.0, code Apache 2.0), async book (MIT), TypeScript Deep Dive (CC BY 4.0), clean-code TypeScript and Python (MIT) |

- **License rule:** CC BY 2.5 Canada was added to `DOC_LICENSES` for Open Data Structures. Its `COPYING` names `latex/` and `java/ods/`; only `latex/` is taken.
- **General sources** (no programming language) are spread over the four languages, one language per file, by a hash of the path. Their documents carry that language's tag although the text may not be about it.
- **Raw markup:** LaTeX and RST are taken as they are. Code that a build step would pull into Open Data Structures and OpenDSA is missing.
- **Rejected:** rust-unofficial/patterns (MPL-2.0 is not on the allowlist), faif/python-patterns (no license file), a CC BY-SA engineering handbook, a CC BY-NC-SA data structures book, another CC BY-SA book.
- **Not taken:** Jeff Erickson's Algorithms (reported as CC BY 4.0, but no text source was found; not verified).
- **Gap:** no dedicated security source.

Measured with `import`: 5,331 files and 24.9 M characters added, 7.6 M of them TheAlgorithms code. All entries of `SOURCES` together are 69.3 M
characters. Part of the TheAlgorithms code is probably in the Stack already; dedup removes exact copies only. Token counts are not measured until
the shards are rebuilt. The effect on the model is untested.

## Still not verified

- Whether the Go wiki is covered by the site-wide CC BY notice (inferred only).
- The Stack's full language list, and whether its markdown files are worth the download.
- How attribution under CC BY applies to model weights. Keep a list of CC BY sources from the start.

## GitHub terms (for our own collector)

Decision (2026-12-10): GitHub data we scrape is used for training with license and credit recorded, and is not republished.

Read on 2026-12-10: [Acceptable Use Policies](https://docs.github.com/en/site-policy/acceptable-use-policies/github-acceptable-use-policies),
[Terms of Service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service) (effective 2026-04-27; the last sections only as a summary),
[REST API rate limits](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api). Not legal advice.

These pages neither expressly allow nor forbid collecting public code for model training and republishing it as a dataset.

| topic | what the pages say |
|---|---|
| right to reuse code | a public repository alone only lets others view and fork it through GitHub (ToS D.5); wider rights come from its license |
| permitted data uses | AUP 7 names research (public, non-personal data, open-access publications) and archiving; an open dataset is not named |
| personal data | use only for the purpose the user authorised, answer removal requests promptly, follow GitHub's privacy statement (AUP 8); no spam or selling it |
| load | no excessive automated bulk activity (AUP 4); abusive API use can get access suspended (ToS H); no sharing tokens to get past limits |
| API rate | 5,000 requests per hour with a token, 60 without; at most 100 concurrent; no numeric limit for `git clone` is given |

Rules for a collector, our reading of the above:
- Only repositories with a license on the allowlist, read from the repository itself. Keep the license text and copyright notice, and credit the repository.
- One token, sequential requests, stop and wait when rate limited.
- Drop commit author data and redact e-mail addresses; publish a removal contact and act on it.

The collector is `scripts/data-github.py` (first run: [github-scrape.md](github-scrape.md)). It uses the API only to search and describe
repositories and `git` to read them, sends a generic client name, and reads a token from `GITHUB_TOKEN` if set. The removal
contact is the project's issue tracker.

## Added: framework, operations and database documentation (2026-12-10)

Nine more entries in `SOURCES`, same importer and filters, train split only. Licenses were read from each repository's license file;
commits and holders are in [attribution.md](attribution.md). Redistribution is allowed by all, with the license text, credit and a note of changes.
`PostgreSQL` was added to `DOC_LICENSES`.

| sources | license | language tag |
|---|---|---|
| React, Vue | CC BY 4.0 | TypeScript |
| Node.js (`doc/api`), Deno | MIT | TypeScript |
| Django | BSD-3-Clause | Python |
| Kubernetes (concepts, tasks, tutorials, setup; not the generated reference) | CC BY 4.0 | spread over the four |
| Docker | Apache-2.0 | spread |
| TLDR pages (English) | CC BY 4.0 | spread |
| PostgreSQL | PostgreSQL License | spread |

Measured with `check`: 10,423 files and 44.3 M characters kept. Not imported yet: `import`, dedup, pack and tokenize have not been rerun,
so no training data contains them. The effect on the model is untested.

## Added: security (2026-12-10)

| source | license, where read | taken | measured with `check` |
|---|---|---|---|
| `ossf/python-secure-coding-guide` | CC BY 4.0 text, MIT code (readme; the repository has no license file) | numbered topic folders, Markdown and Python; Python tag | 232 files, 652,420 characters |
| `ossf/secure-sw-dev-fundamentals` | CC BY 4.0 (`LICENSE.txt`) | `docs/lfd121.md`; tagged with one of the four languages | 1 file, 802,340 characters |

Images, some under other licenses (including non-commercial), are not taken. Not imported into the data yet.

## Added: commit changes, CommitPackFT (2026-12-10)

| item | value |
|---|---|
| source | `bigcode/commitpackft` on Hugging Face (not gated; dataset card license MIT) |
| version | revision `fc56fe33c030c6daa414c2b112c932b8eed085e6` |
| license filter | each record's `license` field must be in `ALLOWED_LICENSES`; the data also holds copyleft and unknown licenses, which are dropped |
| other filters | evaluation and benchmark repositories, benchmark text, changes over 20,000 characters, empty changes, content filters; secrets and personal data redacted |
| opt-outs | none applied by us; how the dataset handles removal requests was not checked |
| redistribution | not settled; leave it out of a release until checked |
| kept | 55,895 commits (`data/commits-raw/manifest.json` has the counts) |

It is used for the next build only (`docs/data-next.md`).

## Added: GitHub documentation (2026-12-10)

| item | value |
|---|---|
| source | `github/docs`, commit in [attribution.md](attribution.md) |
| license | content and shared snippets CC BY 4.0 (`LICENSE`), code MIT (`LICENSE-CODE`), as stated in its README |
| taken | `content/actions` and `content/get-started`; spread over the four languages |
| changes | `{% data reusables.* %}` and `{% data variables.* %}` tags inlined; 153 uses of values that depend on the product version stay as tags, as do other Liquid tags |
| opt-out | the project's own documentation, so no opt-out list |
| redistribution | allowed with the license text, credit and a note of changes |
| measured with `import` | 373 files, 371 kept (2 dropped for a private key block), 2,980,125 characters |

It is used for the next build only (`docs/data-next.md`). The effect on the model is untested.
