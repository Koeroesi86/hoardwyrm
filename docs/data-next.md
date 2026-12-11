# Next dataset build (v2)

Prepared 2026-12-10. The shards the `l-core` run reads (`data/shards`) are not touched by anything here.

## What is added

| data | goes to | state on 2026-12-10 |
|---|---|---|
| General docs (Kubernetes, Docker, TLDR, PostgreSQL, GitHub Actions, OpenSSF course) and the OpenSSF Python guide | base | imported into `data/filtered` |
| Commit changes (CommitPackFT) | base | imported: 55,895 commits, 82M characters (Python 44,347; TypeScript 4,920; Go 4,181; Rust 2,447) |
| Bug-and-fix pairs | base | generated: 50,000 per language |
| Compiler errors with fixes | base | generated: 20,000, Python only |
| Long-context lookup tasks | base | generated: 3,000 per language, about 780M characters |
| Markdown, shell, SQL, YAML, Dockerfiles (Stack) | base | code ready; **not downloaded** (gated, needs your Hugging Face login) |
| React, Vue, Node.js, Deno, Django docs | specialists only | built: `data/frameworks/shards`, 3.1M TypeScript and 1.1M Python tokens |

## Commands

1. Download the new Stack file types (resumable, 2 MB/s unless `--limit-mb-per-s` says otherwise). `--list` shows the size
   first; Markdown has 186 shards, YAML 64, SQL 27, shell 10, Dockerfile 2, so consider `--max-files`.

       python scripts/data-download.py --languages shell dockerfile sql --list
       python scripts/data-download.py --languages shell dockerfile sql
       python scripts/data-filter.py run --languages shell dockerfile sql

2. Build into `data/v2`, leaving the current shards alone. The current build takes about 105 GB.

       HOARDWYRM_BUILD=v2 python scripts/data-dedup.py run
       HOARDWYRM_BUILD=v2 python scripts/data-pack.py run
       HOARDWYRM_BUILD=v2 python scripts/data-tokenize.py run

3. Base, second round: a new run that starts from the finished core's weights. The token count and learning rate of a shorter
   round are not chosen yet (the defaults are those of a full core run).

       python scripts/train.py --name l-core-v2 --preset large --mixture --docs-share 0.01 --data data/v2/shards \
           --init-from checkpoints/l-core/<last step>.pt --total-tokens <tokens> --lr <rate> --resume

4. Specialists: add the framework docs without copying anything, then train with `--data data/v2-specialist`.

       python scripts/data-combine.py --base data/v2/shards --extra data/frameworks/shards --out data/v2-specialist

## Checked

- Every new file in `data/filtered` is readable by the dedup stage.
- Python commits and compiler errors went through pack and tokenize in a scratch folder (31.3M tokens).
- The loader reads the combined specialist folder and sees the extra tokens.
- Stack file-type routing was tested with dummy shards only. The filter's line-length rules were made for code and may drop
  much of the Markdown; check `data-filter.py report` after the first shards.
- The full v2 build ran on 2026-12-11: 32.3B train tokens against 27.7B before. The contamination check finds no new
  benchmark tasks (`contamination.md`). Whether the new data improves the model is not measured.

## Share of the new data

By size it is small next to the 27.6B tokens of code, and the loader has no separate share for synthetic or commit documents,
so they will make up roughly 1% of sampled windows (estimate from character counts).
