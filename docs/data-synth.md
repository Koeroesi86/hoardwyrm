# Synthetic data from our own corpus

`scripts/data-synth.py` makes training documents from data we already have. Standard library plus pyarrow, CPU only.

| task | input | document |
|---|---|---|
| `bug-fix` | one small file (`data/deduped`) | the file with one operator changed, then the line number, the broken line and the fix |
| `compile-error` | one small file that compiles | the file with a bracket or colon removed, then the compiler message and the fix. Python only |
| `find-definition` | one repository (`data/packed`) | its files, then "`name` is used in X. Where is it defined?" and the file, line number and line |

    python scripts/data-synth.py run --task bug-fix --limit 1000

Output: `data/filtered/<language>/synth-<task>.parquet`, with the columns of the documentation rows and `repo` prefixed
`synth:<task>:`; the next dedup run picks it up (`docs/data-next.md`). Only train rows of source code are used, so eval
repositories stay unseen. Tokenizing never applies fill-in-the-middle to these documents.

## Trial run (2026-12-10)

300 documents per language and task, written to a temporary folder, from the first rows of the shards:

| task | languages | characters per language |
|---|---|---|
| bug-fix | Go, Python, Rust, TypeScript | 0.62-0.70M |
| find-definition | Go, Python, Rust, TypeScript | 17.5-19.9M |
| compile-error | Python | 0.54M |

A few dozen examples were read by hand, from an earlier version for bug-fix and find-definition; that led to moving the bug-fix
instruction below the file (line numbers were off by one) and to skipping methods and names defined more than once. The
compiler messages in the samples matched their fixes. Whether any of this improves the model is not measured.

## Limits

- A swapped operator is not always a real bug (`len(x) > 0` to `>= 0` is one, some swaps change nothing).
- Compiler errors for Rust, Go and TypeScript need their toolchains and must run through the sandbox
  (`scripts/hoardwyrm/sandbox.py`, which would have to return the compiler output). Python gives syntax errors only.
- Definitions are found by regular expression, only at the start of a line.
- `find-definition` documents have an empty license list, because `data-pack.py` does not keep it. Every input file passed the
  license filter, but fix this before publishing them.
- The documents contain Stack code, so publishing them follows the Stack's terms (`docs/plan.md`, "Open datasets").
- The data is not in the shards the `l-core` run uses.
