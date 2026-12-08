# Probe results: base preset, 2026-12-06

Model code moved to `scripts/hoardwyrm/model.py` on 2026-12-07. Base preset, old script against new: peak allocated / reserved identical (4k: 1.48 / 1.82 GiB, 32k: 2.11 / 2.36 GiB). Step time at 32k was 2.95 s before and 3.12 s after in one back-to-back run each, with tokenizing running on the CPU; not investigated.

Command: `python scripts/memory-probe.py` (RTX 4070 Laptop 7.7 GiB, torch 2.15.0+cu132)
Model: 98M params, 12 layers (3 global), d=768, window=4096, adamw8bit, checkpointing on.

| seqLen | peak alloc GiB | peak reserved GiB | tok/s | h / 1B tokens |
|---|---|---|---|---|
| 4096 | 1.57 | 1.88 | 16257 | 17.1 |
| 16384 | 2.10 | 2.38 | 11842 | 23.5 |
| 32768 | 2.81 | 3.12 | 9994 | 27.8 |
| 65536 | 4.49 | 4.67 | 7250 | 38.3 |
| 131072 | OOM | | | |

Conclusion: 64k fits with headroom; 128k does not fit as-is. Activation memory
grows ~50 KB/token. Suspected cause (not yet verified): the residual stream stays
fp32 (fp32 embedding output + bf16 sublayer outputs), so each checkpointed layer
boundary costs 4 bytes/elem. Next: cast the residual stream to bf16 and re-probe.

## Run 2: bf16 residual stream (`.to(torch.bfloat16)` after the embedding)

Same command with `--seq-lens 4096 32768 65536 131072`.

| seqLen | peak alloc GiB | peak reserved GiB | tok/s | h / 1B tokens |
|---|---|---|---|---|
| 4096 | 1.50 | 1.82 | 16333 | 17.0 |
| 32768 | 2.25 | 2.50 | 10132 | 27.4 |
| 65536 | 3.33 | 3.56 | 7359 | 37.7 |
| 131072 | 6.03 | 6.41 | 4848 | 57.3 |

Conclusion: the fp32 residual stream was the cause. 128k now fits (6.4 GiB reserved
of 7.7), with ~1.3 GiB headroom, and throughput is unchanged. Not yet tested: a real
data pipeline, longer runs (thermals), or the `large` preset at 128k.

## Run 3: language-expert mixture (`--experts`)

Design: every block has a shared MLP plus a statically routed language expert MLP.
Config used: shared ffn 1024 + expert ffn 1024, i.e. the same active compute and
active parameters (98M) as the dense `base` model (ffn 2048). 8 experts in the full mixture.

| setup | 4k peak reserved GiB | 32k | 128k | 128k tok/s |
|---|---|---|---|---|
| dense base (run 2) | 1.82 | 2.50 | 6.41 | 4848 |
| mixture, 1 resident expert (inference / joint training) | 1.91 | 2.59 | 6.50 | 4806 |
| mixture, 1 resident, `--freeze-core` (train one expert) | 1.54 | 2.36 | 5.87 | 4887 |
| mixture, 4 resident, 32k only | - | 3.25 | - | 9277 (vs 9954) |

Full 8-expert mixture: 297M params on disk. Active per language: 98M.

Conclusions:
- Keeping only one expert resident costs ~nothing versus the dense model (+0.1 GiB, -1% speed): the mixture and the dense per-language model can share one training/inference footprint.
- Training an expert with the core frozen saves ~0.5 GiB at 128k (no grads or optimizer state for the core) and is not slower.
- Extra resident experts cost 28M params each (~0.3 GiB of training state at 4 experts) and ~7% speed at 32k from the per-step expert switching in the probe.
- The probe measures systems cost only. Whether experts improve quality is untested.

## Run 4: `large` preset (d=1024, 12 layers, 3 global, 169M params)

Command: `--preset large --seq-lens 4096 32768 65536 131072`, plus the mixture variant
`--ffn-hidden 1408 --experts 8 --expert-ffn 1408 --resident-experts 1` (532M on disk, 169M active).

| seqLen | dense peak reserved GiB | dense tok/s | mixture peak reserved GiB | mixture tok/s |
|---|---|---|---|---|
| 4096 | 2.44 | 10906 | 2.50 | 10589 |
| 32768 | 3.30 | 7145 | 3.44 | 6326 |
| 65536 | 5.05 | 5144 | 5.16 | 4773 |
| 131072 | OOM | - | OOM | - |

Conclusion: `large` fits 64k but not 128k. Activation memory grows ~55 KB/token, so 128k
would need roughly 8+ GiB (extrapolation, not measured). The mixture again costs about the
same as dense (+0.1 GiB, 5-12% slower at 32k-64k). `base` stays the only preset that reaches 128k.

## Run 5: `large` mixture with activation offload to CPU RAM (`--offload-activations`)

Config: `--preset large --ffn-hidden 1408 --experts 8 --expert-ffn 1408 --resident-experts 1 --offload-activations`
(169M active, 532M full mixture on disk). Each layer's checkpointed input is kept in pinned
CPU RAM (~0.27 GiB per layer at 128k, ~3.2 GiB total) and copied back during backward.

| seqLen | peak alloc GiB | peak reserved GiB | tok/s | h / 1B tokens |
|---|---|---|---|---|
| 4096 | 1.87 | 2.36 | 10232 | 27.1 |
| 32768 | 2.81 | 3.05 | 6619 | 42.0 |
| 65536 | 3.80 | 4.56 | 4741 | 58.6 |
| 131072 | 6.07 | 7.40 | 3266 | 85.0 |
| 131072, `--freeze-core` (expert training) | 5.19 | 6.53 | 3675 | 75.6 |

Expert swap (GPU -> RAM -> GPU, weights only, 12 layers x 1 expert): 0.13 s.

Conclusions:
- The large mixture now fits 128k: it OOMed without offload. Headroom is thin when training everything (7.40 of 7.7 GiB reserved); training one expert with the core frozen leaves ~1.2 GiB.
- Cost: the 64k step is the same speed as before, and 128k runs at 3.3-3.7k tok/s (85 h per 1B tokens, 76 with a frozen core). The swap cost at 128k is mostly the lost headroom, not PCIe copies.
- Correctness check: offload gradients are bit-identical to normal checkpointing when the forward pass uses grad mode. With the no-grad forward actually used, they differ by ~1% median because flex attention picks different bf16 kernels; this is numeric noise, not a logic error.
- Switching language (swapping the expert) takes ~0.13 s for the weights. Optimizer state is not included (only needed when training).
- Requires pinned CPU RAM (~3.2 GiB at 128k); the machine has 30 GB.

## Run 6: headroom options at 128k (`large` mixture, offload, training everything)

Base command: `--preset large --ffn-hidden 1408 --experts 8 --expert-ffn 1408 --resident-experts 1 --offload-activations --seq-lens 131072`

| extra flags | peak alloc GiB | peak reserved GiB | tok/s |
|---|---|---|---|
| none | 6.07 | 7.32 (7.40 in run 5) | 3676 |
| `--freeze-embeddings` | 6.13 | 7.41 | 3616 |
| `--mlp-chunk 2048 --loss-chunk 512` | 6.07 | 7.40 | 3546 |
| both | 6.13 | 7.21 | 3566 |

Conclusion: neither option helps. Peak allocated memory stays at 6.07-6.13 GiB, so the peak
is not in the embedding state, the MLP intermediates or the loss logits. Reserved varies
7.2-7.4 GiB between runs (allocator fragmentation noise). The peak is likely inside one layer's
recompute or attention backward at 128k (q/k/v, RoPE copies, attention gradients), which neither option touches.
Next: take a CUDA memory snapshot at 128k to find what is live at the peak.

## Run 7: what is live at the 128k peak (`--peak-report`)

Command: `--preset large --ffn-hidden 1408 --experts 8 --expert-ffn 1408 --resident-experts 1 --offload-activations --layers 4 --seq-lens 131072 --peak-report`
(4 layers so the run takes ~30 s; the peak is inside a single layer's recompute/backward, so it should carry over. Not verified at 12 layers.)

Live at the allocation peak: 5.22 GiB in 278 blocks.

| GiB | what |
|---|---|
| 1.00 | `attnNorm` RMSNorm outputs (3 blocks) |
| 0.62 | `applyRope` intermediates |
| 0.60 | weights and optimizer state |
| 0.51 | `qNorm` / `kNorm` outputs |
| ~1.5 | linear-layer outputs (q, kv, o, MLP) |
| ~0.9 | autograd and compiled-attention buffers, gradients |

Finding: the biggest items are RMSNorm and RoPE intermediates, not the embeddings, MLP or
logits. `F.rms_norm` is on autocast's fp32 list, so each norm output is fp32 (537 MB per
128k x 1024 tensor, double bf16) and autograd saves it. RoPE materialises several full-size copies.
Candidate fix (not tried): compute RMSNorm and RoPE in bf16 with fp32 accumulation inside a
`torch.compile`d function, so the intermediates are fused away. Estimated saving ~1-1.5 GiB at 128k.

## Run 8: fused bf16 RMSNorm + RoPE (`rmsNorm`, `normRope`, `torch.compile`)

Change: RMSNorm computes in fp32 internally but outputs bf16 (autocast would return fp32), and the
q/k norm and RoPE are fused in one compiled function, so the intermediates are not saved for backward.
Unit check: outputs and gradients match the old math within bf16 rounding (~0.3% relative).
Peak report (4 layers): live memory at the peak fell from 5.22 to 3.75 GiB.

`large` mixture at 128k (`--ffn-hidden 1408 --experts 8 --expert-ffn 1408 --resident-experts 1`):

| setup | peak alloc GiB | peak reserved GiB | tok/s | h / 1B tokens |
|---|---|---|---|---|
| offload, train everything (before fusion, run 5) | 6.07 | 7.40 | 3266-3676 | 76-85 |
| offload, train everything | 4.59 | 4.84 | 3915 | 71.0 |
| offload, `--freeze-core` (train one expert) | 3.73 | 4.09 | 4033 | 68.9 |
| no offload, train everything | 6.63 | 7.05 | 3935 | 70.6 |

Conclusions:
- The 128k core stage is no longer tight: 4.84 GiB reserved of 7.7 when training everything with offload (was 7.40).
- Offload no longer buys speed (3915 vs 3935 tok/s); it buys headroom (4.84 vs 7.05 GiB reserved). Keep it on for long runs.
- Only the throughput numbers within a run are comparable across rows; run-to-run variation is a few percent.
- Not yet tested: the 12-layer peak breakdown after fusion, and sustained thermals.

## Run 9: number of global-attention layers at 128k

Config: `large` mixture, offload, fused norm/RoPE, 12 layers, `--global-every N`, `--steps 1`
(single timed step, so a few percent noise).

| global layers (of 12) | peak alloc GiB | peak reserved GiB | tok/s | h / 1B tokens |
|---|---|---|---|---|
| 3 (run 8) | 4.59 | 4.84 | 3915 | 71.0 |
| 4 | 4.59 | 4.84 | 3422 | 81.2 |
| 6 | 4.59 | 4.84 | 2514 | 110.5 |
| 12 (full attention) | 4.59 | 4.84 | 1473 | 188.6 |

Conclusions:
- Memory does not depend on the global-layer count (FlexAttention is O(n) memory), so the spare ~2.5 GiB is not the constraint. Compute is.
- Cost per extra global layer at 128k is roughly 10 h per 1B tokens at 3-6 layers (each global layer adds ~13 h per 1B tokens at first, compared with a window layer).
- At 1-3% of core tokens in the 128k stage (200M tokens), 3 global layers = ~14 h, 6 = ~22 h, 12 = ~38 h.
- Quality gain per global layer is untested; it needs a long-context eval (RULER-style) on a trained model.

## Run 10: attention adapters at 128k (2026-12-08)

```
.venv/bin/python scripts/memory-probe.py --preset large --experts 4 --resident-experts 1 \
  --expert-ffn 1408 --ffn-hidden 1408 --offload-activations --seq-lens 131072 --adapter-rank 16
```

| setup (train everything, offload) | params | peak alloc GiB | peak reserved GiB | tok/s | h / 1B tokens |
|---|---|---|---|---|---|
| no adapters (run 8) | | 4.59 | 4.84 | 3915 | 71.0 |
| adapter rank 16 | 169.6M | 4.66 | 5.10 | 3760 | 73.9 |

Adapters fit: 0.26 GiB more reserved. The throughput difference (4%) is within the run-to-run variation of a few percent, and
run 8 was a different session. Not probed: adapters with `--freeze-core`, `--mtp-heads`, `--compile-blocks`.

## Run 11: gradient checkpointing off at 4k (2026-12-08)

```
.venv/bin/python scripts/memory-probe.py --preset large --experts 4 --resident-experts 1 \
  --expert-ffn 1408 --ffn-hidden 1408 --seq-lens 4096 [--no-checkpointing]
```

| checkpointing | peak alloc GiB | peak reserved GiB | step (s) | tok/s | h / 1B tokens |
|---|---|---|---|---|---|
| on | 1.94 | 2.42 | 0.33 | 12540 | 22.2 |
| off | 3.97 | 4.10 | 0.27 | 15010 | 18.5 |

Conclusion: at 4k, turning checkpointing off fits and is 20% faster. The trainer now does this in the 4k stage of the core and
specialist schedules. For the core's 2.4B tokens at 4k that is about 44 h instead of 53 h (computed from these rates, without
thermal throttling).
