# Contamination check (2026-12-08)

Do benchmark tasks appear in the training data? `scripts/contamination-check.py` looks for 13 consecutive words (lower-cased,
split on whitespace, so reindented copies match) from any text field of a task, prompts included, in every train file of
`data/deduped`. This closes the prompt-text check and the 13-gram check that `data-filter.md` left open. It only reports.

```
.venv/bin/python scripts/contamination-check.py fetch
.venv/bin/python scripts/contamination-check.py run      # 8 workers, 8.5 minutes, CPU only
```

Ignored: 13-grams shared by more than 12 tasks (harness boilerplate) and those with fewer than three words of two or more letters
(number and letter lists in test data matched every prime table). 83 tasks have no 13-gram left and are not checked.

## Result

25,552,288 train files from all 297 shards; 41,400 share at least one 13-gram with a task. A file counts at "20%" or "50%" when it
holds that share of one task's 13-grams. Cells are tasks hit / files.

| Benchmark | Tasks | Any | 20% | 50% |
|---|---|---|---|---|
| HumanEval | 164 | 18 / 584 | 2 / 17 | 0 / 0 |
| HumanEval+ | 164 | 52 / 1,081 | 17 / 17 | 2 / 2 |
| MultiPL-E HumanEval, TypeScript | 159 | 2 / 18 | 0 / 0 | 0 / 0 |
| MultiPL-E HumanEval, Rust | 156 | 3 / 28 | 0 / 0 | 0 / 0 |
| MultiPL-E HumanEval, Go | 154 | 6 / 34 | 0 / 0 | 0 / 0 |
| MBPP | 974 | 216 / 1,753 | 145 / 418 | 78 / 200 |
| MBPP+ | 378 | 85 / 1,344 | 24 / 10 | 2 / 2 |
| BigCodeBench | 1,140 | 271 / 37,430 | 2 / 48 | 0 / 0 |
| MultiPL-E MBPP, TypeScript / Rust / Go | 390 / 354 / 374 | 7 / 6 / 8 tasks | 1 / 1 / 0 tasks | 0 |

## By field, for the benchmarks `eval-pass.py` runs

A one-off breakdown of the matched files (not part of the script), because a copied prompt alone could stay under the shares above.
Best share of a field's 13-grams found in any one file:

- **HumanEval prompts:** 2 tasks matched at all, the highest at 42% (task 123, a Collatz exercise).
- **HumanEval solutions:** 9 tasks at 20% or more, 1 at 100% (task 55, the usual recursive Fibonacci). The rest are 44% or less, in
  files that look like ordinary solutions to common exercises.
- **MultiPL-E HumanEval (TypeScript, Rust, Go):** no field at 20% or more.

## MBPP

200 files hold at least half of one of 78 MBPP tasks, mostly exercise-solution repositories, for example
`CodedLadiesInnovateTech/-python-challenge-solutions` (30 files). In a sample of ten they were solution code or the task sentence.
The line-based rule in the filter stage let them through.

## Conclusion

The data is kept as built. The pass@1 benchmarks (HumanEval and its MultiPL-E translations) show no copied prompt, and no MBPP eval
exists. **Before adding MBPP**, exclude the tasks listed in `data/contamination/report.json` (git-ignored; rerun the check to get
it), or remove the files and rebuild from the dedup stage before training starts.

## Limits

- Renamed variables, translations and paraphrases are not found.
- Only the benchmarks in `scripts/benchmarks.py` are checked, and only the train split.

## v2 build (2026-12-11)

```
HOARDWYRM_BUILD=v2 python scripts/contamination-check.py run --workers 6
```

30,540,641 train files from all 370 shards of `data/v2/deduped`; 41,898 share at least one 13-gram with a task (old build:
25,552,288 files, 41,400). Per benchmark, the number of tasks found at 20% and at 50% is the same as in the old build.

New against the old build:
- 2 more files hold half of an MBPP task, both from the synthetic data (made from Stack files).
- 2 Markdown READMEs about the Collatz conjecture hold 20% or more of HumanEval and HumanEval+ task 123 (47 of its 13-grams),
  the task whose prompt already matched in the old build.

The data is kept as built. The MBPP advice above applies to v2 too.

## v3 build (2026-12-18)

v2 plus the GitHub commits ([github-scrape.md](github-scrape.md)).

```
HOARDWYRM_BUILD=v3 scripts/py.sh scripts/contamination-check.py run      # 8 workers, about 10 minutes
```

30,596,396 train files from all 374 shards of `data/v3/deduped`; 41,900 share at least one 13-gram with a task (v2:
30,540,641 files, 41,898). The number of tasks found at 20% and at 50% is the same as in v2 for every benchmark.

The only difference in the report: BigCodeBench has 2 more files and 1 more task with any match (272 tasks, 37,796 files).
The two files are commits of one Python file in `Shubhamsaboo/awesome-llm-apps`, each holding 4 of the 640 13-grams of task
218, a check for missing pandas columns. The other GitHub files match no task.

The data is kept as built. The MBPP advice above applies to v3 too.
