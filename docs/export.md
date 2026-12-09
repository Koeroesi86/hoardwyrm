# Export bundle and completion

`scripts/export.py` turns one area of a training checkpoint into a single file; `scripts/complete.py` runs it. Code:
`scripts/hoardwyrm/bundle.py` (the file), `scripts/hoardwyrm/completion.py` (prompts).

```
.venv/bin/python scripts/export.py --checkpoint checkpoints/l-core/step-00018158.pt --languages python --check
.venv/bin/python scripts/complete.py --bundle exports/l-core-step-00018158-python.safetensors \
    --file app.py --prefix-file before.txt [--suffix-file after.txt] [--context util.py models.py] --max-new 128
```

## The file

The safetensors layout (8-byte header length, JSON header, raw tensor bytes), so generic tools can list and open its tensors, and
reading it runs no code (no pickle). Our fields are strings in the header's `__metadata__`: `format`/`version`, `config`
(ModelConfig), `languages`, `tokenizer` (tokenizer.json, the trimmed one for a trimmed checkpoint), `specials` (end and
fill-in-the-middle ids, each language's tag), `vocab` and `fullVocabSize` (trimmed only), `source`, `step`, and `dataSha256`
(checked on load). The reader validates every tensor's dtype, shape and byte range against the file and rejects anything else.

Contents: the core and the one expert of the area (a mixture is exported once per area; the bundle serves every language that shares the
expert). Not included: optimizer state, multi-token heads, the other experts. Floating-point weights are stored as bf16 by default,
`--dtype fp32` keeps full precision. The output goes to `exports/` (git-ignored: never commit weights). There is no quantization: the
`large` core with one expert is 324.8 MiB in bf16 and needs no more on 8 GB (file size measured; the memory in use is below).

The bundle carries no license statement. Do not publish one until the data terms are checked (CLAUDE.md: data policy).

## Prompts

`scripts/hoardwyrm/completion.py` writes the training format: language tag, then each file as `\n### file: path\n` and its text.
Context files come first, in the order given (dependencies first); when the prompt does not fit `--context-tokens` the earliest are
cut, and a file cut in half loses its start. The file being written follows, and the prefix and suffix are never cut (too small a
budget is an error). `--suffix-file` gives fill-in-the-middle: `<|fim_prefix|>`, prefix, `<|fim_suffix|>`, suffix, `<|fim_middle|>`.

`--stats` prints the prompt's token count, the time of prefill plus decoding and (on a GPU) the peak allocated memory to stderr.

## Checks

- `tests/tools-test.py` (`BundleTest`, 6 tests; all pass): write and read of bf16, fp32, int64 and empty tensors; truncated, garbage and
  foreign files are refused, and a flipped bit passes the structure check but fails the checksum; a dense bundle gives exactly the
  logits of the model at fp32 and within 0.05 at bf16 (tiny model); a mixture bundle holds one expert, serves its languages, and
  refuses languages of different experts, no language, or an unknown one; a trimmed checkpoint keeps `vocab`; prompts follow the
  format, fit the budget and keep the prefix.
- On the real core run, CPU, `l-core` step 18,158 (a checkpoint of the live run), Python area, bf16, `--check`: the bundle is 324.8 MiB;
  loss of the same continuation 2.8997 for the checkpoint and 2.9008 for the bundle; the first 24 greedy tokens are equal; checksum
  ok. Export plus check took 30 s on CPU.
- `complete.py` ran end to end on the CPU with and without a suffix and with a context file. The text is what an early core produces
  (it repeats the signature and imports), so it only shows the plumbing works, not the quality.

- On the GPU (2026-12-09, user-run, a bundle of the live `l-core` run, `--context-tokens 131072 --max-new 64`): a prefix of all
  `scripts/*.py` concatenated into one file ran to the end with no error. The continuation began a new `### file:` section, which is the
  training format, then repeated `import argparse`/`import json`/`import sys` lines. Greedy decoding on an early checkpoint repeats like
  this; it is not evidence about the bundle (the `--check` result is). The prefix was one blob without file headers, so it is not a good
  quality test, and the prompt's length was not printed.

- GPU numbers (2026-12-09, user-run, `--context-tokens 131072 --max-new 64 --stats`, the same repository-scripts prefix as above, repeated
  to be longer): prompt 89,076 tokens, 64 new tokens, 5.22 s for prefill plus decoding, peak allocated 3.28 GiB (allocator peak, not
  reserved; whether training was running at the same time was not recorded). For scale, `decode-bench.py` measured a 4.17 GiB peak at a
  131,072-token prompt (`docs/eval.md`); the prompts differ in size, so the two numbers are not a like-for-like comparison.

## Not done yet

- More GPU measurements of `complete.py`: one run so far, at 89k tokens. A 128k prompt and a run with training stopped are missing.
- A trimmed checkpoint exported and run (only unit-tested), and a dense per-language (Hoardwyrm-S) checkpoint (none exists yet).
- No llama.cpp or other runtime: the hybrid sliding-window/global attention is not supported out of the box, and the README's open
  question (keep a standard-architecture variant?) is still open. Quantization (int8) is not implemented or measured.
- An editor integration or server around `complete.py`; each call loads the model (about 9 s on CPU for a short prompt including load).
