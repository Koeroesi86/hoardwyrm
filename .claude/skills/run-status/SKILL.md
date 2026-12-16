---
name: run-status
description: Progress, speed, loss and time left of a training run. Use instead of reading training logs.
---

Run `python3 scripts/train-status.py --name <run>` (default run `l-core`; `--schedule` as the run was started).
Answer from its output; do not read `checkpoints/*/log.jsonl` unless it cannot answer the question.
