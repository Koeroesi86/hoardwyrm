# Vocabulary trimming

`scripts/vocab-trim.py` (with `scripts/hoardwyrm/vocab.py`) cuts a checkpoint's tied embedding to the tokens an area uses and writes a
matching tokenizer. Run it after the specialist's continued pretraining; the result is for evaluation and inference, not for training
(the loader and the shards still hold the full ids).

```
python scripts/vocab-trim.py --checkpoint checkpoints/<run>/step-XXXXXXXX.pt --languages python --output checkpoints/trimmed/python.pt
python scripts/eval.py --checkpoint checkpoints/trimmed/python.pt --languages python
```

A token is kept when it occurs at least `--min-count` times in the train shards of the area's languages. Also kept: the control tokens,
the area's language tags, all 256 byte tokens (so any text encodes), and the parts of every kept token's merges (so it stays reachable).
The new tokenizer has the kept tokens in their old order and only the merges whose parts and result are all kept. The checkpoint gets
`vocab` (old id of each new row) and `fullVocabSize`; optimizer state is dropped. `eval.py` maps the shard ids to the trimmed ids and
prints the share of eval tokens that are not in the vocabulary (they count as errors, so this is pessimistic).

## What the trimming saves (measured)

Token counts over the full train shards (not the tokenizer's 150 MB sample), tokens of eval text re-encoded with the trimmed tokenizer
(64 windows of 4096 tokens per language), `large` preset (dModel 1024, so one row is 1024 parameters; the full embedding is 33.6M of the
168.8M resident parameters). CPU only, no model involved.

| language | train tokens | min-count | ids kept | rows saved | tokens on eval text |
|---|---:|---:|---:|---:|---:|
| go | 4.68B | 100 | 31,616 (96.5%) | 1.18M | x1.0000 |
| go | | 1000 | 29,835 (91.0%) | 3.00M | x1.0002 |
| go | | 3000 | 27,054 (82.6%) | 5.85M | x1.0018 |
| python | 15.12B | 100 | 31,801 (97.0%) | 0.99M | x1.0000 |
| python | | 1000 | 30,847 (94.1%) | 1.97M | x1.0000 |
| python | | 3000 | 29,871 (91.2%) | 2.97M | x1.0001 |
| rust | 1.96B | 100 | 30,658 (93.6%) | 2.16M | x1.0000 |
| rust | | 1000 | 26,829 (81.9%) | 6.08M | x1.0016 |
| rust | | 3000 | 20,760 (63.4%) | 12.30M | x1.0116 |
| typescript | 5.89B | 100 | 31,769 (97.0%) | 1.02M | x1.0000 |
| typescript | | 1000 | 30,597 (93.4%) | 2.22M | x1.0001 |
| typescript | | 3000 | 28,881 (88.1%) | 3.98M | x1.0009 |

With `--min-count 1` (only never-seen tokens dropped) python keeps 32,525 of 32,768 ids: the earlier estimate of "a third" in
`docs/tokenizer.md` came from the 1500-file sample and does not hold on the full corpus.

Conclusion: with this tokenizer, trimming saves 2-6M parameters at 1000 occurrences, 1-4% of the `large` core and about 2-5% of a
`base`-sized (98M, dModel 768) model, with at most 0.16% more tokens on eval text. It is a small win, not a way to make the specialist much
smaller. Going further (rust at 3000) costs 1.2% more tokens for 12M parameters; whether quality holds is not measured. The default
`--min-count 1000` is a guess.

## Checks

- `tests/tools-test.py` (CPU): the trimmed tokenizer gives the old ids renumbered, text with dropped tokens still round-trips, the kept set holds the control tokens, the tag, the bytes and every merge's parts, and a trimmed tiny model gives bit-identical logits for the kept tokens.
- Run once on the core checkpoint at step 9,919 (python, min-count 1): 32,525 ids kept, 0 of 15.1B train tokens dropped.

## Not tested yet

- Held-out loss of a trimmed checkpoint on the GPU (`eval.py` on a trimmed file), against the untrimmed one. The logits of kept tokens are identical, so the loss can only differ through the missing softmax mass and the dropped tokens.
- `eval-fim.py`, `eval-retrieval.py`, `eval-repo.py` and `eval-pass.py` read the trimmed tokenizer next to the checkpoint (`<checkpoint>.tokenizer.json`, `tokenizerFor` in `scripts/hoardwyrm/encoding.py`). Only the encoder is tested on the CPU (`VocabTest`); none of them has run on a trimmed checkpoint on the GPU. `self-train-data.py` still uses the full tokenizer.
- A group of languages (`--languages` takes several; the counts are summed) and a mixture checkpoint were not tried.
