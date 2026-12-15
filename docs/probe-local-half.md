# Probe design: running a 3B core locally (the "local half")

Status: design only (2026-12-11). Nothing here is measured; every number marked "estimate" is arithmetic.

## Question

The 3B core will be pretrained on rented GPUs. Afterwards everything local has to fit 8 GB (7.7 GiB usable on the RTX 4070 Laptop):

1. **Specialization:** train one language's expert with the core frozen (`--freeze-core`, one expert resident).
2. **Inference:** decode with a long context (KV cache at 64k-128k).

Which frozen-core storage makes both fit, at what speed, and at what quality cost?

## Placeholder 3B shape

The real shape is chosen later (roadmap step 2 of the rental plan). For the probe, use one fixed shape:
d_model 2560, 36 layers, 40 heads / 8 kv heads (head dim 64), shared ffn 8192, vocab 32768, 9 global layers (every 4th).
Parameters by my arithmetic: about 2.9B, of which the tied embedding is 84M. The probe prints the real count.

## Memory arithmetic (estimates)

Weights of the frozen core (2.9B parameters, embedding kept in bf16 in every variant):

| storage | core weights | note |
|---|---|---|
| bf16 | about 5.8 GB | leaves under 2 GB for everything else; expected not to fit |
| int8 | about 2.9 GB | |
| 4-bit (NF4) | about 1.5 GB plus quantization constants | QLoRA-style |

Two costs that the existing probes did not have to worry about:

- **Offloaded activations live in CPU RAM.** `--offload-activations` keeps one layer input per layer: seqLen x d_model x 2 bytes x layers.
  At 128k that is about 131072 x 2560 x 2 x 36 = 24 GB. This machine has 30 GB total and about 17 GB available while other work runs
  (`free`). So 128k training probably does not fit in RAM; 64k is about 12 GB. The probe must record pinned RAM.
- **KV cache at inference.** Per global layer at 128k: 131072 x 2 x 8 x 64 x 2 bytes = 268 MB, so about 2.4 GB for 9 global layers in bf16
  plus a small window-layer part. int4 weights plus bf16 KV is then about 4-5 GB at 128k: plausible, not measured.

## What to build into `scripts/memory-probe.py`

Open-closed: extend through options, not new branches.

1. `--core-dtype bf16|int8|nf4` (a registry of layer converters). Builds the model on the `meta` device or on CPU, converts the core
   `nn.Linear` layers layer by layer, then moves it to the GPU, so the full fp32 model is never on the GPU. `bitsandbytes` is already a
   dependency of the probe (`adamw8bit`); its `Linear8bitLt` and `Linear4bit` are the first candidates. Check that they work with
   FlexAttention, `OffloadedCheckpoint`, chunked MLP and torch 2.15 before measuring anything.
2. `--trainable expert|lora`: `expert` is the current mixture expert (frozen core, one resident); `lora` puts low-rank adapters on the
   attention and MLP projections of the quantized core (the QLoRA arrangement). Compare against the project's own `--adapter-rank`.
3. Expert size: probe expert ffn 1408 and 2048. Trainable parameters are 3 x d_model x expert ffn x layers: 1408 gives about 389M and
   2048 gives about 566M by arithmetic, which is large next to the 52M expert of the `large` core. Also probe 704 (about 195M).
   Expert weights and optimizer state stay fp32 or bf16 with 8-bit Adam; record which.
4. Record per row: peak allocated and reserved GiB, pinned CPU RAM, tok/s, trainable parameter count.
5. A decode mode: weights (per `--core-dtype`) plus a KV cache at 4k, 32k, 64k, 128k; record peak GiB and tokens per second with
   `scripts/hoardwyrm/decode.py` (CPU-verified only so far, so a first GPU run also validates it).

## Implemented options (2026-12-11, not yet run)

Code: `scripts/hoardwyrm/quant.py` (formats, LoRA wrapper, loader), options in `scripts/memory-probe.py`. Written without access to torch or
bitsandbytes in the session, so syntax-checked only; the first GPU run is also the first test of int8 and nf4 with FlexAttention,
`OffloadedCheckpoint` and the chunked MLP. `tests/tools-test.py` (`CoreStorageTest`) checks the LoRA layout on CPU.

New flags: `--core-dtype fp32|bf16|int8|nf4`, `--trainable expert|lora`, `--lora-rank`, `--decode`, `--decode-tokens`, and
`--d-model/--n-heads/--n-kv-heads` to probe a shape without adding a preset. The default (`fp32`, `expert`) is the old behaviour.
The result JSON and output now also record the core dtype, the GPU memory after loading, and the computed pinned RAM per row.

Shape for the placeholder 3B: `--preset large --d-model 2560 --n-heads 40 --n-kv-heads 8 --ffn-hidden 8192 --layers 36`. Example rows
(add `--seq-lens 4096 32768 65536 131072 --offload-activations`):

```
# 2: int8 core, expert 704 (1 and 3 are --core-dtype bf16 / nf4)
--core-dtype int8 --experts 4 --resident-experts 1 --freeze-core --expert-ffn 704
# 5: nf4 core, LoRA
--core-dtype nf4 --trainable lora --lora-rank 16
# 6 and 7: decode only
--core-dtype nf4 --decode --seq-lens 4096 32768 65536 131072
```

First result: row 3 at 4k works and fits (run 13 in `probe-results.md`: 4.31 GiB reserved, 1245 tok/s). Longer lengths and the other rows are not run.

Known risks to watch in the first run: `Block.run` runs the MLP unchunked when gradients are off (`chunked` in `model.py`), so a 128k
prompt pass builds a seqLen x 2 x ffn intermediate (about 4.3 GB bf16 at ffn 8192, arithmetic); and the bitsandbytes backward for int8 and nf4
inputs.

## Memory options for expert training (written 2026-12-11, not yet run)

Both target the 32k wall of row 3 (6.58 GiB reserved at 32k, 64k OOM, run 13). Neither is expected to reach 64k on its own.

- **`--optimizer adamw8bit-paged`** (bitsandbytes `PagedAdamW8bit`): the optimizer state lives in CUDA managed memory and the driver pages it
  out to RAM only under memory pressure. The state of a 195M-parameter expert is about 0.36 GiB (8-bit, two moments). Paged memory is outside
  PyTorch's allocator, so `peakReserv` will not show it; the new `devUsed` column (whole-device used memory after the steps, from
  `torch.cuda.mem_get_info`) will, and includes the CUDA context and any other program using the GPU. Compare `devUsed` between the two
  optimizers, not against `peakReserv`.
- **`--stream-core`** (needs `--offload-activations` and a frozen core): `hoardwyrm/quant.py` `CoreStreamer` keeps each block's frozen core
  linear layers in CPU RAM and moves them to the GPU only while that block runs. `OffloadedCheckpoint` enters `Block.coreResident` around the
  forward and around the recompute plus gradient (a 4-bit layer's backward still needs its quantisation state, so freeing after the forward is
  not enough). Expected saving: the nf4 core minus one block, about 1.3 GiB (arithmetic). The cost is two uploads and two downloads of each
  block's core per step through pageable memory; at 32k the step is 47 s, so this should be small, at 4k it may be 10-30% (estimate).
  Changing `OffloadedCheckpoint` (shared with training) needs `tests/resume-check.py` and `CoreStreamingTest` to pass before any run depends on it.

Runs to make, same shape as row 3 with `--seq-lens 4096 32768 65536 --offload-activations`:

```
# baseline is row 3 (run 13)
--optimizer adamw8bit-paged                       # paged only
--stream-core                                     # streaming only
--optimizer adamw8bit-paged --stream-core         # both
```

Adopt one only if it adds a row that fits (32k within 6.5 GiB reserved, or 64k at all) and its step time is acceptable; otherwise record the
result and drop it.

The same probe for a 1B core with a bf16 core (no quantization) is in `docs/probe-xl1.md`.

## Run matrix

Sequence lengths 4096, 32768, 65536, 131072 (the probe stops a variant at its first OOM). Order, cheapest to most informative:

| # | core | trainable | purpose |
|---|---|---|---|
| 1 | bf16 | expert 704 | baseline; expected not to fit, confirms the arithmetic |
| 2 | int8 | expert 704 | |
| 3 | nf4 | expert 704 | |
| 4 | nf4 | expert 1408 | does a bigger expert fit |
| 5 | nf4 | lora rank 16 | alternative to experts |
| 6 | nf4 | decode only | inference limit at 128k |
| 7 | int8 | decode only | |

Run with the training job stopped, and record GPU clocks and temperature (run 12 did not).

## Quality check that needs no 3B model

Quantization quality can be measured now on the 169M `l-core`: quantize its weights to int8 and NF4 and compare held-out loss with
`scripts/eval.py` (`docs/eval.md`, step 32,652 baseline: go 1.132, python 1.520, rust 1.079, typescript 1.248). A small model loses more
than a large one, so this is an upper bound on the loss, not an estimate of the 3B loss. `eval.py --core-dtype fp32|bf16|int8|nf4` does
this (`convertLoadedModel` in `hoardwyrm/quant.py`: the checkpoint is loaded as trained, then only the core linear layers change storage;
embedding, norms and experts stay fp32). Run each dtype on the same checkpoint with the same `--seq-len` and `--windows`, one at a time.
Result (2026-12-12, one run per dtype).

```
python scripts/eval.py --checkpoint <l-core step 49,696> --core-dtype fp32|bf16|int8|nf4
```

64 windows of 4096 per language, RTX 4070 Laptop (hardware state not recorded). Held-out loss, difference from fp32 in brackets:

| language | fp32 | bf16 | int8 | nf4 |
|---|---|---|---|---|
| go | 1.062 | 1.062 (+0.000) | 1.063 (+0.000) | 1.070 (+0.007) |
| python | 1.393 | 1.393 (+0.000) | 1.393 (+0.000) | 1.401 (+0.008) |
| rust | 0.988 | 0.988 (+0.000) | 0.988 (+0.000) | 0.995 (+0.007) |
| typescript | 1.183 | 1.183 (+0.000) | 1.184 (+0.000) | 1.192 (+0.008) |

The 4-bit core costs little loss on the 169M model. These are perplexity numbers at 4k only: they say nothing about pass@1, FIM or long context,
and nothing about training an expert on top of the quantized core. No acceptance threshold was set before the run.

## Decision rule

Adopt a storage format for the 3B plan only if the probe shows, with a throttled-clock margin:

- training one expert fits at 32k or longer with at most 6.5 GiB reserved (the `large` frozen-core expert training is at 6.5 GiB at 128k, per CLAUDE.md)
  and pinned RAM below what is free on this machine;
- decoding at 64k fits;
- the quantization loss measured above is small enough per language (set the threshold before looking at it).

If nothing fits, the options are a smaller core than 3B (the 1-1.5B range), shorter local context, or a different specialization
method (adapters only). That feeds back into the choice of the rented model's shape.

## Not covered

- Quality of the specialist (needs the 3B core).
- Rental throughput and cost (roadmap: dry run on one rented card).
- KV-cache quantization (listed in `docs/plan.md`; add as a second pass if the KV cache dominates).
