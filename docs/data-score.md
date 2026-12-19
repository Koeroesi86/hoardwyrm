# Per-document data scores (`scripts/score-data.py`)

Rates each candidate document before it is added to training data. **Nothing shows yet that the score predicts what training does**: it is a first-order estimate, to be validated before it filters anything.

## Method

Per language, with that language's expert resident:

1. Take the gradient of the mean loss on the target windows (default: 64 windows of the train documents from starred repositories with tests; the eval split is not used).
2. Make a probe copy of the weights, moved downhill by `--step` times the weight norm.
3. For each document: score = loss on the original weights − loss on the probe, in mean nats per token.

To first order this is the dot product of the document's gradient with the target's (the idea behind TracIn). Positive: a step towards the target also lowers the loss on this document. Passes are float32, because bf16 autocast rounds a small weight step away.

Limits:

- A score belongs to one checkpoint and one target set. It is not a property of the document alone.
- Scores are per document; they say nothing about duplicates, or about how documents act together.
- A high score may mean "like the target and already easy" rather than "teaches something". Compare `score` with `loss` before trusting the top of the list.

## Use

    scripts/py.sh scripts/score-data.py score --checkpoint checkpoints/l-core-v2/step-00016937.pt --limit 500 --out results/scores/a.jsonl
    scripts/py.sh scripts/score-data.py score ... --target-seed 1 --out results/scores/b.jsonl
    scripts/py.sh scripts/score-data.py compare results/scores/a.jsonl results/scores/b.jsonl

Before a full run: the target loss printed after the probe step must be lower than before it, and two target seeds (or two `--step` values) must rank the documents alike.

## Trial (2026-12-19)

`l-core-v2` at step 16,937, RTX 4070 Laptop, 50 documents per language (200 documents, 1.85M tokens), seq len 2048, batch 4, 64 target windows, run twice with `--target-seed` 0 and 1.

| | Go | Python | Rust | TypeScript |
|---|---|---|---|---|
| Rank correlation between the two target seeds | 0.80 | 0.89 | 0.83 | 0.75 |
| Rank correlation of score with document loss (seed 0) | 0.40 | 0.06 | 0.20 | 0.07 |

- Pooled over languages: rank correlation 0.74, top fifth shared 47.5% (chance: 20%), same sign 89.5%.
- Peak GPU memory reserved: 3.91 GiB.
- `--step 1e-3` raised the target loss in all four languages. On Go and TypeScript, 1e-5 and 3e-6 lowered it in proportion to the step; 1e-5 is the default.
- One run at the unusable step took 9 min 26 s including startup, about 3,300 document tokens/s. At that rate the 27.7B train tokens of `data/shards` would take about 97 days (extrapolation), so this is for rating additions, not the whole corpus.

Conclusion: at 64 windows the ranking is partly stable; which documents make the top fifth depends much on the target windows drawn.

### 256 target windows

Same checkpoint, documents and seeds, with `--target-windows 256`. Shown as 64 → 256 windows, between the two target seeds:

| | Go | Python | Rust | TypeScript | Pooled |
|---|---|---|---|---|---|
| Rank correlation | 0.80 → 0.95 | 0.89 → 0.95 | 0.83 → 0.96 | 0.75 → 0.85 | 0.74 → 0.91 |
| Top fifth shared | 40% → 80% | 70% → 100% | 90% → 90% | 50% → 60% | 47.5% → 65% |
| Same sign | 96% → 92% | 88% → 90% | 92% → 100% | 82% → 92% | 89.5% → 93.5% |

- A language's top fifth is only 10 documents here, so the per-language figures are coarse.
- The pooled top fifth is lower than in most languages, probably because score scales differ between them. Select per language.
- The target loss went down in all four languages with both seeds (by about 0.001 nats). Peak GPU memory reserved: 3.91 GiB.
- A run took about 21 min. The added time is in the target gradient, which is computed once per language however many documents are scored (not measured on a larger candidate set).

Conclusion: 256 windows make the ranking much more stable, though not fully: a third of the pooled top fifth still changes with the target draw. More windows are untested. This measures repeatability only, not whether the score helps training.

## Validation still to do

Continue training from the same checkpoint on the top-scored, on random and on bottom-scored documents (same token count), and compare the evals. Only a top > random > bottom order would justify filtering on the score.
