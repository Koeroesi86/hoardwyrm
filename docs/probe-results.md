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

## Run 12: larger dense cores, `xlarge` (399M) and `huge` (595M) (2026-12-11)

Both were temporary presets (since removed from `PRESETS`; the results are kept). To reproduce, add them again:
`xlarge` = `{"dModel": 1280, "nHeads": 20, "nKvHeads": 5, "ffnHidden": 3584, "nLayers": 20}`,
`huge` = `{"dModel": 1536, "nHeads": 24, "nKvHeads": 6, "ffnHidden": 4096, "nLayers": 22}`, then run
`scripts/memory-probe.py --preset <name> --seq-lens 4096 32768 65536 131072 --offload-activations`.

Dense models, adamw8bit, checkpointing on, 5 global layers each, window 4096. Raw JSON: `results/probe-20261211-194226.json`
(`xlarge`), `results/probe-20261211-194342.json` (`huge`). Hardware state (clocks, temperature, whether other GPU jobs ran) was not recorded.

| preset | params | layers (global) | d | seqLen | peak alloc GiB | peak reserved GiB | tok/s | h / 1B tokens |
|---|---|---|---|---|---|---|---|---|
| `xlarge` | 399M | 20 (5) | 1280 | 4096 | 3.99 | 4.52 | 5625 | 49.4 |
| | | | | 32768 | 4.92 | 5.20 | 3295 | 84.3 |
| | | | | 65536 | 5.79 | 6.01 | 2352 | 118.1 |
| | | | | 131072 | OOM | | | |
| `huge` | 595M | 22 (5) | 1536 | 4096 | 5.86 | 6.47 | 3978 | 69.8 |
| | | | | 32768 | OOM | | | |

An earlier pair of runs used 12 layers instead (256M and 348M) because `memory-probe.py` ignored the preset's layer count; that is fixed
(`--layers` now defaults to the preset). Those 12-layer runs, for reference: d=1280 (256M, 3 global) reached 128k at 7.16 GiB reserved
(2690 tok/s, 103 h per 1B tokens), d=1536 (348M) fit 64k at 6.10 GiB and ran out of memory at 128k.

Conclusions:
- `xlarge` trains up to 64k (6.01 GiB reserved) but not 128k. `huge` fits only 4k, with 1.2 GiB headroom, and ran out of memory at 32k. Neither
  reaches the 128k target; the `large` mixture does (4.84 GiB, run 8).
- Per-token cost at 4k relative to `large` (about 26 h per 1B tokens, from run 5 and 11 rates): `xlarge` 49.4 h (about 2x), `huge` 69.8 h (about 2.7x).
  At about 20 tokens per parameter (estimate), `xlarge` needs about 8B tokens, so about 395 h at the 4k rate with no throttling and
  no longer-context stages; `huge` about 12B tokens and about 840 h. Real runs will be slower.
- Nothing here measures quality. A bigger core is only worth it if the 169M core is capacity-bound (see the loss trend in `docs/eval.md`).
- Not probed: mixture variants of these presets, `--global-every` values that lower the global count (this is what 128k cost scales with, run 9), and
  `--freeze-embeddings`, which would save the embedding's gradients and optimizer state.

## Run 13: 3B-shaped core stored as 4-bit (nf4), training one expert (2026-12-11)

```
.venv/bin/python scripts/memory-probe.py --preset large --d-model 2560 --n-heads 40 --n-kv-heads 8 \
  --ffn-hidden 8192 --layers 36 --core-dtype nf4 --experts 4 --resident-experts 1 --freeze-core \
  --expert-ffn 704 --seq-lens 4096 --offload-activations
```

Design: `docs/probe-local-half.md`. Raw JSON: `results/probe-20261211-200349.json`. Hardware state (clocks, temperature) was not recorded.
Shape: d=2560, 36 layers (9 global), 40/8 heads, shared ffn 8192, 4 experts of ffn 704 with one resident. 3110M parameters resident
(the core plus the resident expert's 195M), 195M trainable, 3694M for the full 4-expert mixture on disk.

| seqLen | peak alloc GiB | peak reserved GiB | step (s) | tok/s | h / 1B tokens | pinned RAM GiB (computed) |
|---|---|---|---|---|---|---|
| 4096 | 3.91 | 4.31 | 3.29 | 1245 | 223.1 | 0.7 |
| 32768 | 5.85 | 6.58 | 47.18 | 695 | 400.0 | 5.6 |
| 65536 | OOM | | | | | (11.3) |

The 32k and 64k rows are a second invocation (`--seq-lens 32768 65536`, `results/probe-20261211-200844.json`). After loading, 2.24 GiB was allocated on the GPU. Expert swap (GPU to RAM and back, weights only): 0.46 s.

Conclusions:
- The 4-bit path works end to end: bitsandbytes `Linear4bit` runs with FlexAttention, `OffloadedCheckpoint`, the chunked MLP and 8-bit Adam,
  forward and backward, at 4k. Only 4k was measured.
- It fits with 3.4 GiB spare at 4k. The 2.24 GiB after loading is more than the 1.5 GB of the 4-bit core alone (arithmetic) because the
  fp32 expert (195M parameters, about 0.73 GiB), the bf16 embedding and the quantization constants are included.
- It is slow: 223 h per 1B tokens against about 26 h for the `large` core (runs 5 and 11), about 8.5x. Specialising one language on 500M
  tokens would take about 4.6 days at this rate (arithmetic from the measured rate, without throttling).
- 32k fits with 6.58 GiB reserved (1.1 GiB spare on the 7.7 GiB card) but is slower: 400 h per 1B tokens. 64k ran out of memory.
  Training the expert at 32k misses the 6.5 GiB limit set in `docs/probe-local-half.md` by 0.08 GiB, so under that rule the local
  context for expert training is 32k at most, and about 4k-16k in practice given the speed.
- Not measured: lengths between 4k and 32k and between 32k and 64k, int8, bf16, LoRA, decoding, and the quality cost of the 4-bit core.

## Run 14: cached decoding of the 3B-shaped 4-bit core (2026-12-11)

```
.venv/bin/python scripts/memory-probe.py --preset large --d-model 2560 --n-heads 40 --n-kv-heads 8 \
  --ffn-hidden 8192 --layers 36 --core-dtype nf4 --decode --seq-lens 4096 32768 65536 131072
```

Same shape as run 13 without experts (2915M parameters), `hoardwyrm/decode.py`, bf16 KV cache, 32 new tokens per length. Raw JSON:
`results/probe-decode-20261211-201135.json`. Hardware state was not recorded.

| seqLen | peak alloc GiB | peak reserved GiB | prompt pass (s) | decode tok/s |
|---|---|---|---|---|
| 4096 | 2.15 | 2.25 | 0.81 | 46.7 |
| 32768 | 5.02 | 5.24 | 8.75 | 25.0 |
| 65536 | OOM | | | |

The weights alone were 1.52 GiB after loading, as estimated.

The first pass of this run used the old `chunked` (MLP over the whole prompt in one piece when gradients are off). After changing it to split the
prompt in that case too, the same command was rerun (`results/probe-decode-20261211-201759.json`; `tests/tools-test.py` and
`tests/resume-check.py` pass with the change):

| seqLen | before: peak reserved GiB | before: decode tok/s | after: peak alloc GiB | after: peak reserved GiB | after: prompt pass (s) | after: decode tok/s |
|---|---|---|---|---|---|---|
| 4096 | 2.25 | 46.7 | 2.15 | 2.25 | 0.82 | 50.7 |
| 32768 | 5.24 | 25.0 | 3.52 | 3.74 | 8.86 | 31.5 |
| 65536 | OOM | | 4.82 | 5.11 | 24.36 | 28.3 |
| 131072 | not reached | | OOM | | | |

The weights alone were 1.52 GiB after loading, as estimated.

Conclusions:
- The unchunked MLP in the prompt pass was the cause: chunking it saved 1.5 GiB at 32k and made 64k fit. Decode speed (28-51 tok/s) is a little
  higher than before, which is within what run-to-run variation could explain.
- With the 4-bit core, decoding fits up to 64k with 2.6 GiB spare, and 128k does not. At 128k the bf16 KV cache is about 2.25 GiB for the 9 global
  layers plus 0.23 GiB for the windows (arithmetic), so with the 1.52 GiB of weights about 4.0 GiB is resident before the prompt pass adds its
  activations (several 0.67 GiB tensors per layer at 128k).

### Chunked prompt pass (`prefillChunked`, 8192 positions per chunk)

`decode.py` now runs a long prompt through all layers in chunks of 8192 positions that attend to the cache. Same command, rerun after the change
(`results/probe-decode-20261211-203123.json`; the two new `DecodeTest` cases pass on the host). Hardware state was not recorded.

| seqLen | peak alloc GiB | peak reserved GiB | prompt pass (s) | decode tok/s |
|---|---|---|---|---|
| 4096 | 2.15 | 2.25 | 0.81 | 47.9 |
| 32768 | 3.06 | 3.27 | 8.42 | 28.4 |
| 65536 | 3.63 | 3.83 | 23.63 | 24.8 |
| 131072 | 4.77 | 4.97 | 63.70 | not valid (see below; remeasured next) |

- **128k decoding now fits**: 4.97 GiB reserved of 7.7 GiB, about 2.7 GiB spare. The peak at 32k and 64k also dropped (3.74 to 3.27 and 5.11 to
  3.83 GiB reserved), so the prompt pass no longer scales with the prompt except through the cache itself (4.77 - 1.52 = 3.25 GiB at 128k, close to
  the 2.5 GiB cache plus the chunk activations).
- **The 128k decode speed in this run is wrong, not measured.** The probe printed -775.5 tok/s. It timed the prompt pass in one `generate` call and
  subtracted it from a second full call, and at 128k both take about 60 s, so drift between the two runs (throttling) swamped the roughly 1 s of
  decoding. `probeDecode` now takes the prompt and decode times from per-token timestamps inside one call (`stampAndContinue`). The 4k-64k speeds
  came from the same subtraction and are less affected, but they should be rerun. Treat 24.8-47.9 tok/s as indicative.

Rerun with the per-token timestamps (`results/probe-decode-20261211-221251.json`, console `results/probe-decode-rerun.txt`; same command, GPU free,
inside an 18 GiB memory cap, hardware state not recorded). Memory is unchanged; the speeds are now valid:

| seqLen | peak reserved GiB | prompt pass + first token (s) | decode tok/s |
|---|---|---|---|
| 4096 | 2.25 | 0.81 | 56.4 |
| 32768 | 3.27 | 8.70 | 55.4 |
| 65536 | 3.83 | 23.65 | 52.3 |
| 131072 | 4.97 | 61.82 | 46.5 |

The earlier 4k-64k speeds (47.9, 28.4, 24.8) were too low because of the same subtraction; ignore them. Decoding the 3B-shaped 4-bit core runs at
46-56 tok/s at every length up to 128k, falling slowly as the global layers read a larger cache. The prompt pass is the cost at long context:
about 1 minute for a 128k prompt (timings are one run, not averaged).
- The 128k prompt pass takes about 64 s, one-off per prompt.
- The int8 KV cache is no longer needed for fit at 128k, so it stays an option only for headroom with a larger expert resident.

## Run 15: streaming the frozen 4-bit core from CPU RAM (2026-12-11)

```
systemd-run --user --scope -p MemoryMax=18G -p MemorySwapMax=0 .venv/bin/python scripts/memory-probe.py --preset large \
  --d-model 2560 --n-heads 40 --n-kv-heads 8 --ffn-hidden 8192 --layers 36 --core-dtype nf4 --experts 4 --resident-experts 1 \
  --freeze-core --expert-ffn 704 --seq-lens 4096 --offload-activations --stream-core
```

Same model as run 13 (3110M parameters, 195M trainable) with `--stream-core` (`CoreStreamer` in `hoardwyrm/quant.py`; `OffloadedCheckpoint` enters
the block's weights around the forward and around the recompute plus backward). Raw JSON: `results/probe-20261211-220234.json`; console
output: `results/probe-stream-4k.txt`. One run of 3 steps; hardware state not recorded; the GPU was free (`l-core` was not training).

| | run 13 (resident core) | run 15 (`--stream-core`) |
|---|---|---|
| weights on the GPU after loading / moving | 2.24 GiB | 0.88 GiB (180 layers streamed) |
| peak allocated, 4096 | 3.91 GiB | 2.59 GiB |
| peak reserved, 4096 | 4.31 GiB | 3.09 GiB |
| tok/s, 4096 | 1,245 | 974 |
| h per 1B tokens, 4096 | 223 | 285 |
| whole-device used after the steps (`devUsed`) | not recorded | 3.34 GiB |

32k, same command with `--seq-lens 32768` (`results/probe-20261211-220807.json`, console `results/probe-stream-32k.txt`; one run of 3 steps, GPU free,
inside the 18 GiB memory cap, pinned activations 5.6 GiB computed):

| 32768 | run 13 (resident core) | run 15 (`--stream-core`) |
|---|---|---|
| peak allocated | 5.85 GiB | 4.30 GiB |
| peak reserved | 6.58 GiB | 4.59 GiB |
| step | 47.2 s | 49.1 s |
| tok/s | 695 | 667 |
| h per 1B tokens | 400 | 416 |
| whole-device used (`devUsed`) | not recorded | 4.86 GiB |

- At 32k streaming saves 1.99 GiB reserved (1.55 GiB allocated), more than at 4k (1.22 GiB reserved); the allocated saving is close to the 1.36 GiB
  of core weights, and the rest of the reserved difference is allocator slack that I did not investigate. It costs 4% throughput at 32k (28% at
  4k), so the cost is a roughly constant extra of about 2 s per step and the relative cost falls as sequences get longer.
- 32k now fits the 6.5 GiB rule with 1.9 GiB to spare (run 13: 0.08 GiB over). Specialising one language on 500M tokens at 32k would take about
  8.7 days (arithmetic from 416 h per 1B tokens, no throttling), at 4k about 5.9 days.
- 64k with streaming is untested. Run 13 grew by about 2.5 GiB from 32k to 64k (extrapolation), which would put it near 7.1 GiB reserved of
  7.7 GiB, plus about 11 GiB of pinned RAM (computed), so treat it as borderline on both counts.

Conclusions:
- Streaming works with the bitsandbytes 4-bit layers, FlexAttention, offloaded checkpoints and the chunked MLP: no errors, and `Module.to` on
  `Linear4bit` in both directions is fine on this setup. It cut 1.22 GiB from the reserved peak at 4k (estimate was about 1.3 GiB).
- It costs 28% throughput at 4k (two uploads and two downloads of each block's core per step through pageable memory; estimate was 10-30%). The
  relative cost should shrink at longer sequences, where a step takes much longer (47 s at 32k in run 13), but that is not measured.
- Host RAM stayed within the 18 GiB cap (the probe's computed pinned activations are 0.7 GiB at 4k).
- Not measured: 64k with streaming (pinned activations about 11 GiB, computed), the paged optimizer alone and combined, and
  the effect on the quality of training (the weights are identical bytes, so none is expected).
