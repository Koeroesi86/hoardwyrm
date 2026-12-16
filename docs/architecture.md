# Architecture and model families

## Architecture (candidate, to be validated by the probe)

- Decoder-only, RMSNorm, SwiGLU, QK-norm, tied embeddings, no biases.
- GQA with 2-4 KV heads (small inference KV cache).
- Hybrid attention: sliding window (~4k) on most layers, full attention on every
  4th layer. Only the global layers carry long-range information.
- RoPE with a large base (500k-1M), raised in later curriculum stages.
- Small vocab (16-32k BPE trained on code) so logits and embeddings stay cheap.
- Fill-in-the-middle (FIM) training objective mixed into the data. It is essential for code completion.

## How the per-language versions work

Chosen approach (open to revision, see Open decisions):

1. Train the **core** on all target languages with one shared tokenizer.
2. For each language, **continue pretraining** the core on that language only
   (repo-packed, long-context, FIM). Output: one checkpoint per language.
3. **Trim the vocabulary** per language: drop embedding rows for tokens that never
   occur in that language's data. Tied embeddings are ~25% of a 100M model, so this
   directly shrinks the specialist.
4. Evaluate each specialist against the core on that language to confirm specialization pays off.

## Two model families (decided)

1. **Small dense per-area model** (~100M, a dense expert for one area): core pretrained on all languages, then
   continued pretraining per area (a language, or a group of related languages such as `web`) and vocab trimming.
2. **Bigger language-expert mixture: the way to scale up.** Shared attention and shared MLP,
   plus one expert MLP per language with static routing by language tag. **Exactly one
   expert is resident at a time** (`--resident-experts 1`), so the footprint equals the
   dense model's (measured: +0.1 GiB, -1% speed at 128k) while the full mixture is larger on disk
   (8 experts = 297M params). To get a bigger model, add experts or widen them, not the
   resident core.
   - Experts are trained one at a time with the core frozen (`--freeze-core`, ~0.5 GiB less VRAM at 128k).
   - Switching language means loading a different expert, not running several together.
   - A learned router for polyglot repos is a later, optional step (merge experts, train only the router).

Still untested: whether experts beat the dense per-language model on quality. Probe
results are in `docs/probe-results.md`.

## Training recipe for the mixture (decided)

- **Phase A, core:** pretrain the shared core (attention, embeddings, shared MLP) jointly with
  the experts on all languages. Most tokens at 4k-64k. The 128k stage fits
  (4.84 GiB reserved when training everything, with fused norm/RoPE and activation offload).
- **Phase B, experts:** train one language expert at a time with the core frozen
  (`--freeze-core`, 4.1 GiB reserved at 128k, 52M trainable params). Only that expert is resident.
- The frozen core bounds specialist quality: experts cannot fix attention or embeddings.

## Memory and speed techniques

- fp32 weights + bf16 autocast, 8-bit AdamW (~10 bytes/param total).
- Per-layer gradient checkpointing, chunked MLP, chunked cross-entropy
  (full logits at 128k tokens would be ~16GB).
- FlexAttention for sliding-window and global masks with GQA.
- Batch of one long sequence plus gradient accumulation.
