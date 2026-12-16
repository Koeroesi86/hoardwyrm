---
name: check
description: Run the CPU tests and repository checks.
disable-model-invocation: true
---

!`scripts/check.sh 2>&1 || true`

Report the result in a few lines. For a failure, read only the named log. Do not run GPU checks unless asked.
