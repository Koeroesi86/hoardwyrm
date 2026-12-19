# Hoardwyrm plan

Goal: a small long-context (64k-128k) coding model trained from scratch on one 8 GB GPU, MIT-licensed, in two families:
a dense per-language model and a larger mixture (shared core + one language expert resident at a time).
Languages: TypeScript, Python, Rust, Go. Numbers below are estimates unless marked measured.

Legend: **[you]** needs your action, **[me]** I can do it, **Done when** is the exit check.

## Status

| step | state |
|---|---|
| 0 Probe | done (measured; `docs/probe-results.md`). README checkbox is still open, tick it. |
| 1 Tokenizer | done (`docs/tokenizer.md`) |
| 2 Data pipeline | filter, exact dedup, repo packing, tokenize and shard done; official docs and fundamentals imported (`docs/data-sources.md`, 0.04-0.17% of the data). The model-rated quality classifier is built and tested but has no ratings yet (`docs/quality.md`); the core run started without it |
| 3 Training script | done (`docs/training.md`) |
| 4 Core pretraining | `l-core` finished (`large` mixture, 3B tokens, 89,493 steps); trained on code plus `--docs-share 0.01`, without `--quality-share`; `--anneal-share 0.6` was added on resume, for the last 15% of the steps (`docs/training.md`). `l-core-v2` (600M more tokens, `core-context`) did not fix far-back retrieval (`docs/eval.md`) |
| 5 Eval harness | perplexity, FIM, retrieval and repo-level evals have run on the core; pass@1 run on the core for Python, TypeScript and Rust (near zero); KV-cache decoder measured (`docs/eval.md`) |
| 6 Specialization | vocabulary trimming and the specialist schedule written, not run on real specialists |
| 7 Export | bundle format, exporter and a completion CLI written and checked on CPU (`docs/export.md`); not measured on the GPU; no llama.cpp path, no quantization |

## Step 2: Data pipeline (source: `bigcode/the-stack-dedup`)

Prerequisite **[you]**: HF token, accept the dataset terms, `hf auth login`. Check free disk: raw parquet is about 57 GB, plus about 30 GB for tokenized shards.

1. **Download** (done, script tested): `scripts/data-download.py` fetches only the four language folders (293 files, 57.33 GB) to `data/raw-stack/`, resumable, SHA-256 checked, default limit 2 MB/s (about 8 h for everything; raise with `--limit-mb-per-s`). Run it in the background [you start it, me the script].
2. **Filter** (done, tested on one Rust shard): `scripts/data-filter.py run`, details and measured drop shares in `docs/data-filter.md`. Run `data-filter.py benchmarks` once first [you run it, or me].
3. **Dedup** (done: `scripts/data-dedup.py`, see `docs/data-dedup.md`; the benchmark-repository drop is applied there. The prompt-text and 13-gram contamination checks are done, see `docs/contamination.md`) [me]: the dataset is already near-deduplicated, so add only exact hash dedup across languages plus MinHash on the final sample if cheap. Hold out eval files by repo (hash of repo name), not by file, so no repo straddles train and eval.
4. **Repo grouping and packing** [me]: group files by repo, order by dependency (imports first) or by path as a fallback, join with file-path markers into long documents. Output two sets: short docs (4k-32k) and long repo-level docs (up to 128k).
5. **FIM transform** [me]: apply with probability 0.5 at document level, PSM format with the tokenizer's FIM tokens, split at random character or line spans.
6. **Tokenize and shard** [me]: tokenize with `tokenizer/tokenizer.json`, prefix each document with its `<|lang:NAME|>` tag, write uint16 binary shards (vocab fits 16 bits) with an index, plus a manifest of token counts per language and set.
7. **Balance** [me]: the core mix is about equal tokens per language, so down-sample Python; keep per-language full sets for specialization.
8. **Extra sources and quality** [me, you decide]: before core training starts, settle further sources (official docs first) and the model-rated quality filter, see `docs/data-sources.md` ("Further sources") and the "Model-rated data quality" section. Needs the per-language perplexity part of the eval harness (step 5) first, so each source or filter is judged by a measurement. The data is then rebuilt through the same filter, dedup, pack and tokenize stages.

Done when: `data/shards/<lang>/{train,eval}-*.bin` exist, token counts per language are in the manifest, a loader streams random 128k windows, and a decode spot-check shows correct tags and FIM structure.
Risk: the corpus is from about 2022. Rust may give only about 3B tokens; plan on repeating epochs for Rust.

## Step 3: Training script

Prerequisite: step 2 loader (can start in parallel using the 10k-file sample).

1. Port the probe model into `scripts/model.py` (config, blocks, experts) and a trainer in `scripts/train.py` [me].
2. Resumable checkpoints (model, optimizer, step, data position, RNG), saved every N minutes, keep last 3 [me].
3. Curriculum: 4k, then 32k, then 128k, with the RoPE base schedule and global-layer count from the config [me].
4. LR schedule (warmup, cosine or WSD), grad clipping, `--freeze-core`, expert selection by language tag [me].
5. Logging: loss, tokens/s, VRAM, loss by position bucket, GPU temperature [me].
6. Thermal safety: log clocks and temperature, sleep between steps above a threshold (for example 80 C), since the laptop GPU may throttle [me].
7. Follow the idle-runner contract (`docs/background-training.md`): checkpoint and exit 75 on SIGTERM, exit 0 only when finished, resume from the latest checkpoint [me].
8. Pick `GPU_CLOCK_LIMIT`: measure speed and temperature at 3 or 4 caps with the probe, then set it in `.env` [you, sudoers rule and the value; me, the measurements].
9. (screen-off detection verified, `docs/training.md`) Install the service [you start it, me the check].

Done when: a 5-minute run on the sample data trains, is killed, resumes with an identical loss curve, and matches the probe's memory numbers; the idle runner starts and stops it on screen off/on.

## Step 4: Core pretraining

1. Choose size: `base` (~98M) or `large` (~169M) [you], decide after a short scaling test on `base` [me].
2. Smoke run: 50M tokens at 4k, check loss falls and no NaNs [me].
3. Main run in stages: mostly 4k, then 32k, then short 128k extension. Measured throughput gives the real hours; the probe estimate is 71-81 h per 1B tokens at 128k, so keep 128k to a small token share [me].
4. Evaluate checkpoints during the run (step 5 harness) [me].

Done when: core checkpoint at 128k context with held-out perplexity per language recorded, and a retrieval check passes at 32k and 128k.
Open: total GPU time budget [you]. Three to four days of continuous running is realistic; please state what you can spend.

## Step 5: Evaluation harness (build early, alongside step 3)

1. Per-language held-out perplexity, by position bucket [me].
2. HumanEval-style and MultiPL-E pass@1 for Python, TypeScript, Rust, Go, with a sandboxed executor [me]. Small models score low; use it for comparison, not as an absolute.
3. Repo-level completion (RepoBench / CrossCodeEval style) and FIM exact-match [me].
4. Synthetic long-context retrieval (needle in a haystack at 8k, 32k, 128k) to choose the global-layer count (4 vs 6) [me]. Written: `scripts/eval-retrieval.py`.
5. Results table in `docs/eval-results.md` [me].

Done when: one command evaluates any checkpoint and writes a table.

## Step 6: Specialization

1. Dense per-area models (S): continue from the core on one area (a language, or a group from the design rule), trim vocabulary to the ids that area needs [me]. An S model is a dense expert for one area.
2. Mixture: train one expert at a time with `--freeze-core`; the other experts stay on disk [me].
3. Compare dense per-area (S) vs expert (L) vs core only, per area, on step 5 metrics. This is the decision point for whether the mixture is worth it [me].
4. Optional: learned router via Branch-Train-Mix, only if static routing by language tag falls short [me].

Done when: a comparison table exists and the recommended variant per area is chosen.

## Step 7: Inference and export

1. Loader that runs a language model or core plus one expert in under 8 GB at 128k [me].
2. Decide on a llama.cpp-compatible variant (full attention, no custom hybrid) versus keeping custom code only [you].
3. Model card, MIT `LICENSE` with holder filled in, `NOTICE` with data provenance and license counts [you fill the holder, me the rest].

Done when: someone can load a checkpoint and complete code at 128k on an 8 GB GPU from the README alone.

## Post-training options (after step 7, not committed)

The plan above produces a pretrained base model: next-token prediction on code plus fill-in-the-middle. It completes and infills code and uses long context for repo-level completion. It does not follow instructions, explain, or reason step by step. At 98M-169M parameters and an estimated 20-40B training tokens, reasoning will be weak even with extra training; this is an expectation, not a measurement.

Options, cheapest first. Decide only after the eval harness (step 5) has measured the base model.
Instruction tuning is laid out in "Agent capabilities path" below.

1. **Instruction tuning**: short supervised stage on instruction/answer pairs. Data must pass the MIT policy (check the license of every source and of any model that generated it).
2. **Reasoning traces**: fine-tune on solutions with a `<think>` span before the code. Traces from another model are only usable if that model's terms allow training on its output. Unchecked, so do not use until verified.
3. **Execution-style data**: code paired with its run-time output, to teach tracing "what does this print". Can reuse the filtered Stack data if the code is sandboxed and run, which needs its own safety review.
4. **RL on unit tests (pass/fail reward)**: needs the eval harness first. Long rollouts are hard on 8GB VRAM, so measure memory with a probe before adopting.

## Optimizations and improvements (not committed)

Ideas only. None is measured, and each needs a probe run (memory, throughput) or an eval before it is adopted, per the project rules.

Training efficiency:
- **Packing with document masking**: pack short files into each sequence and mask attention across files. Avoids padding waste; fits the planned repo packing.
- **Curriculum by length**: most tokens at 4k-64k, 128k last (already the recipe). A progressive RoPE-base or window schedule is a variation to test.
- **Optimizer and schedule**: try Muon or schedule-free variants and a warmup-stable-decay learning-rate schedule (easier to resume and extend than cosine). Tune weight decay.
- **Data ordering by quality**: put higher-quality files (stars, tests present, docstrings) in the last 10-20% of training.
- **Loss masking**: skip or downweight redaction placeholders, boilerplate and license headers.
- **FP8 or low-bit optimizer states**: may free memory on the RTX 4070; adopt only after a probe shows stable training.

Model and architecture:
- **Multi-token prediction**: auxiliary loss on the next 2-4 tokens. May improve code quality and enables speculative drafting.
- **Distillation from L to S**: train the dense per-language models against the L model's outputs. Same project, so no new licensing question.
- **Weight averaging**: average the last N checkpoints (EMA or SWA). Cheap.
- Embedding tying and vocab trimming are already planned for the per-language variants.

Inference and shipping:
- **Quantization**: int8 or 4-bit weights, and a quantized KV cache for 128k context (the main memory cost at long context). Measure quality loss per language.
- **Speculative decoding**: small draft model or multi-token heads.
- **Prefix caching**: reuse the KV cache for repo context that does not change between requests.
- **Export**: GGUF or ONNX for common local tools.

Data quality:
- **Quality scoring**: small classifier or perplexity filter to drop low-value files.
- **Near-deduplication**: the next pipeline stage; catches cross-language and boilerplate copies the Stack's own dedup leaves.
- **Synthetic data**: docstring and bug pairs (see Understanding and review).

Quality without more size (added later; same caveat, none measured):
- **Quality scoring and repeats**: score files (tests present, docstrings, stars, parses or compiles) and put the best in the final 10-20% of training. Consider 2-4 passes over the best data instead of one pass over weaker data.
- **Mixture tuning with proxy runs**: train several tiny models (a few hundred million tokens) with different language and file-type ratios and pick the mix by eval, not by guess. Needs the eval harness first.
- **Dependency-ordered repo packing**: order files in a repo by imports so definitions come before uses, and put each source file next to its tests. Targets repo-level and long-context completion, the project goal.
- **FIM tuning**: test fill-in-the-middle rates and formats (prefix-suffix-middle versus suffix-prefix-middle) on the eval.
- **Self-training with verification**: after the first model exists, generate solutions, keep only those that compile and pass tests, and retrain on them. Labels are verified and the data is the project's own output, so licensing is simple.
- **Depth versus width**: small models often do better deeper and thinner at the same parameter count. Probe a sweep of layers and hidden size under the 8GB limit.
- **Stability tweaks**: QK-norm, z-loss on output logits, tied embeddings. Near-zero cost; help stable training at higher learning rates.
- **Layer reuse (looping)**: run some layers twice for more compute without more parameters. Costs time and activation memory, so treat it as an experiment against the memory limit. Details under "Looping".

Order: eval harness first (it gates everything), then proxy runs for data mixture and FIM rates. Quality scoring and dependency-ordered packing are pipeline work that can start now. Architecture changes come after, since each needs a memory probe.

Known gaps and process (same caveat, none measured):
- **Tokenizer recheck**: the filter rules moved to `scripts/filters.py` and the kept files were verified identical, but the tokenizer was not retrained. Its eval split is by file hash while the pipeline splits by repo, so some tokenizer-training files may sit in the new eval set. Retrain or recheck before token counts are used for planning. Go had the weakest bytes per token.
- **Frozen core (open issue in `CLAUDE.md`)**: phase B cannot improve attention or embeddings. Small options: unfreeze only the final norms, or low-rank adapters on attention per expert (a few million parameters each). Needs a memory probe and an eval.
- **Resume-exactness test**: train N steps, kill and resume, compare the loss with an uninterrupted run. Catches silent resume bugs before days of training are lost.
- **Throughput**: profile the real bottleneck (data loading, `torch.compile`, fused kernels, CUDA graphs, activation-offload cost). Find the clock cap with the best tokens per watt-hour once the trainer exists.
- **Long-context eval and data**: needle-style retrieval at depth and loss by position for code; build long sequences from whole repos in dependency order, not concatenated unrelated files; test RoPE scaling (YaRN-style) for a late jump from 64k to 128k against training there directly. The choice of 4-6 global layers depends on this eval.
- **Data extras**: a small share of permissively licensed technical prose (docs) only if the license check passes; broader decontamination (more benchmarks, near-duplicates of eval items); notebooks, issues and commit text only after a license check.
- **Process**: log each run to JSONL with config, data version and git state; keep the synthetic redaction and leakage checks as a pipeline test file.

Do first: the tokenizer recheck, the resume-exactness test, and the adapter idea for the frozen core. They are small and each prevents an expensive problem later.

Suggested start: packing with document masking, a warmup-stable-decay schedule, weight averaging, and multi-token prediction. They are cheap and mostly independent, and each can be checked with a short run against a baseline. Distillation and quantization come after the first model exists.

## Model-rated data quality (tooling built; no ratings yet, `docs/quality.md`)

Idea: use a language model to rate a sample of the training files, then apply the ratings to everything with a cheap classifier. Judgement, not measured.

- **Method** (as in FineWeb-Edu): a model rates 5k-20k sampled files on a short rubric (correct, readable, has tests or docs, not boilerplate); a small classifier (fastText or a linear model over tokenizer n-grams) is trained on those labels; the classifier scores all files on CPU; keep or weight the top share.
- **Token cost** is the sample only: about 1-2k tokens per file, so roughly 10-20M tokens for 10k files. Rating all 26.5M files would be on the order of 100B tokens, which is not worth it (estimate).
- **Which model**: a local open-weight model (for example Hermes or Qwen) keeps the licensing clean and costs nothing per token, but the GPU is busy training, so it would run on CPU or between training runs (speed not measured). A hosted model gives better labels, but most providers' terms forbid using outputs to train a competing model, and filter labels are a gray area: check the terms before using one, since the weights may be published.
- **Dataset discovery**: a model may suggest candidates and summarise dataset cards. License decisions stay with the rule-based `ALLOWED_LICENSES` allowlist plus a human check, and every dataset keeps its recorded source, version and filter.
- **Gate**: needs the eval harness first (step 5). Order: harness, small labelled sample, classifier, then a short A/B run on filtered against unfiltered data. Without per-language perplexity and pass@1 there is no way to tell whether the filter helped or removed useful data.
- Overlaps with the quality-scoring item under Optimizations and improvements; this is the concrete plan for it.

## Opt-in sample collection and human rating (idea; not built, not committed)

Judgement, not measured. Volume from volunteers would likely be tiny next to the pretrain (estimate), so the value is in
ratings, evals and later fine-tuning rather than pretraining.

Order:
1. **Rate existing data.** Human ratings (keep or reject, or 1-5) on windows from the current shards, fed to the classifier in
   `scripts/quality.py`.
2. **Local-only Hermes plugin** on our own projects, built on its observer hooks, to see whether the samples are any good.
   Each sample can be rated at capture, with whether its tests passed.
3. **Sharing by others**, only if step 2 shows the samples are worth it.

Requirements for any collection:
- **No Claude output**, not even only the resulting code: Anthropic does not allow using outputs to train competing models,
  or helping a third party do it
  (<https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model.md>, seen through search
  results 2026-12-18; our reading, not legal advice). So no Claude Code plugin for samples, and no Claude as rater.
- Check the model of every call (Hermes can run many, Claude included) and keep only those whose terms allow training and
  publishing the output.
- Opt-in per project, stored locally first, reviewed by the contributor before sending.
- An explicit license grant from the contributor. Sessions can hold employer code, third-party files, secrets and personal
  data: the license rules and redaction of "Open datasets" apply.
- Record model, license and collection date per sample, and honour removal requests.

## Data-side quality improvements (before core training; not committed)

Judgement, not measured. Each item is judged by the per-language perplexity eval (step 5), which comes first. Overlaps with the "Model-rated data quality" section and item 8 of step 2.

Cheap, before training:
1. **Near-duplicate removal (MinHash).** Exact-hash dedup is done; near-dedup was skipped because the Stack is already near-deduplicated. Vendored libraries and lightly edited forks may still repeat across repositories. Measured 2026-12-07: under 0.4% of the text in every language, so not worth doing (`docs/data-dedup.md`).
2. **Anneal on the best data.** Put the highest-quality files (starred repositories, files with tests, official docs) in the last 10-20% of training, with a decaying learning rate.
3. **Quality score from existing signals** (done as `train.py --quality-share`, off by default, `docs/training.md`): repository stars, test presence and resolved import links pick a pool that is sampled more often. File length is not used. The effect is not measured.
4. **Contamination checks** (done, `docs/contamination.md`): HumanEval and MultiPL-E HumanEval show no copied prompt. MBPP has copies; exclude those tasks before using it.

Medium effort:
5. **Quality classifier** trained on model-rated samples (see "Model-rated data quality"). Needs the eval harness first.
6. **Mixture tuning.** Language balance, FIM rate (0.5 per file now), and the ratio of long to short documents are guesses. Test them with short proxy runs.
7. **Test-aware samples.** Tests already sit next to their source. Add a share of FIM spans that fill in a test body (see "FIM variant").

Bigger bets, only with evidence:
8. **Newer code** (Stack v2) if the eval shows weakness on recent language features.
9. **Commits and diffs** for edit and review skills.

Order: eval harness (perplexity part), near-duplicate sample check, then items 2-4 and 6, then 5, and 8-9 only on evidence. Anything that changes the data means re-running filter, dedup, pack and tokenize.

## Agent harness for a small model (later stage, after the eval harness; not committed)

Judgement, not measured; written without having looked at the internals of Hermes or any specific harness. Applies to any loop that wraps the model with tools, prompts and memory.

Where a harness helps a small model most:
1. **Verify with real execution.** Write, compile, run tests, read errors, retry. The compiler, tests and linters act as a free judge instead of the model's own judgement. Probably the largest single lever.
2. **Sample several, pick by tests.** Generate N candidates and keep the one that passes. Inference at 100-170M parameters is cheap; the cost is time, not memory.
3. **Constrain the output.** Grammar-constrained decoding (valid JSON tool calls, valid syntax); a small tool set and a simple call format.
4. **Edit through FIM.** Ask for a span to fill in rather than a whole-file rewrite or a diff format the model never saw.
5. **Give it matching context.** A repository map (signatures only) plus dependency-ordered files, the same order used in packing (`docs/data-pack.md`).
6. **Speed**: speculative decoding with a smaller draft model, prefix and KV caching for repeated context.

Where it can keep improving:
- **Verified trajectories**: keep attempts where the tests passed and train on them (rejection-sampling fine-tuning); failed attempts with their fixes become preference pairs. Same idea as the post-training options.
- **A growing regression set**: every failure the harness hits becomes an eval case, so changes are measured and do not silently break.
- **Prompt and tool tuning per checkpoint**, checked against that eval.

Cautions:
- Needs the eval harness (step 5); no gain is claimed without it.
- Trajectories from real sessions may hold private code or secrets: apply the pipeline's redaction and license rules, and decide what is allowed in.
- Do not train on another hosted model's outputs unless its terms allow it.
- Fine-tuning from this loop uses the GPU, so it must fit the idle-runner schedule.

## Agent capabilities path (after the core run and the eval harness; not committed)

Judgement, not measured. Today both families are base models: they complete and infill code, but do not follow
instructions or call tools. This path adds that in stages. It does not change the running core pretraining.

### Data split: generic in the core, stack tools in the experts

| | generic (core) | stack-specific (expert, or the dense S model of that area) |
|---|---|---|
| Teaches | how to be an agent | how to work in one stack |
| Content | turn format, following instructions, the tool-call syntax, file read/search/edit, shell and git, reading results, retrying, knowing when to stop | build, test, lint and package tools (`cargo`, `pytest`, `tsc`/`npm`, `go test`), their error output and the fixes |
| Trained | continued training of the core with the experts, all areas mixed | one area at a time, core frozen (`--freeze-core`) |

Rule: a sample that makes sense in every stack is generic; one that needs a particular toolchain goes to that area.
The split is by a field on each sample, so a new language means new data, not new code.

S models have no separate expert: they start from the agent-tuned core and continue on their area's code and agent data.

### Order

The core must be finished before experts are trained on top of it: changing it afterwards shifts what every expert
was trained against.

1. **Harness with no model changes** (see "Agent harness for a small model"): the harness owns the control flow and the
   model only fills in code. It gives a baseline and the environment for collecting trajectories.
2. **Format.** Fix the turn and tool-call format. Use reserved tags as role and tool markers, so the vocabulary size
   does not change. Check that decoding, export and vocabulary trimming keep them.
3. **Agent eval.** Valid-call rate, right tool and arguments, and task success in the sandbox, split into generic and
   per-area tasks. Held-out tasks and repositories only.
4. **Generic data, core.** Instruction tuning on the generic set, mixed with a share of code so completion does not
   degrade. Re-run perplexity, FIM and pass@1 and compare with the untuned core.
5. **Code specialization, experts** (step 6), starting from the agent-tuned core.
6. **Stack data, experts.** Tune each expert (or S model) on its stack's agent data.
7. **Verified trajectories.** Keep harness runs where the tests passed, label each step generic or stack-specific, and
   train on them in a later round. A new generic round means re-checking, and probably re-tuning, every expert.

### Data sources

- Generated by running real tools in the sandbox on permissively licensed repositories: break a test, record the
  error, apply the fix, run again. Labels are verified by execution.
- Existing instruction and tool-call datasets only if their license, and the terms of any model that generated them,
  pass the data policy. None has been checked.

### Gates and open questions

- Gate for step 4: the core's code evals are good enough that tuning is worth the GPU time.
- Gate for step 6: generic tool calls are mostly valid on the agent eval.
- Memory: probe the tuning run before adopting it, as for any new component.
- Open: which expert is resident while training and running generic samples. Simplest: the area of the repository the
  session is in, with generic samples spread across all experts in step 4.
- Open: whether a frozen core leaves enough room for stack tool use. Adapters are the fallback.
- Expectation: at 98M-169M parameters this gives short, narrow loops with a few tools, not a general agent like Hermes.

## Base-model improvements: more data kinds and methods (later stage; not committed)

Judgement, not measured. Adds to the data-side list and the model-side items already in this plan; each is judged by the eval (step 5).

More kinds of data:
- **Execution-verified synthetic data.** A model writes a function and tests, they are run, and only what passes is kept. Compilers and test runners label the data for free. Use a local open-weight model, per the terms caution in "Model-rated data quality".
- **Code paired with its explanation.** Docstrings, comments, README sections and commit messages next to the code they describe, trained as code-to-description pairs on purpose. The base for the "understanding and review" work.
- **Type and compiler information.** Compiler errors with their fixes and signatures next to usage; Rust and Go diagnostics are informative. Needs a sandboxed build step, which is real work.
- **Long-context synthetic tasks.** Retrieval, cross-file lookup and "find the definition" over the packed repositories (`docs/data-pack.md`). Answers come from the data, so they are cheap to build, and the long-context eval needs them anyway.

Methods:
- **Repeat data on purpose.** Rust has about 2B train tokens (measured, `data/shards/manifest.json`). A few epochs (roughly up to 4, a rule of thumb) usually cost little quality; test with a small proxy run.
- **Initialise from an existing small open model.** Saves compute, but breaks the "from scratch" claim, needs matching license and tokenizer, and our hybrid attention differs. Not planned unless the claim is dropped.
- **Distillation from a larger open model during pretraining**, not only post-training. Strong for small models, but needs GPU time and a license check.
- **Curriculum inside each language** (easy and short files first). Expected effect is small; not known to be measured for code.
- **Tokenizer fit.** Go is the weakest at 3.01 bytes per token (measured, `docs/tokenizer.md`); a retrain with more Go-specific merges could help, and a retrain is needed anyway before adding languages.

Priority: execution-verified synthetic data and the long-context synthetic tasks first (they reuse packed repositories and local test runners), then the repeated-epoch proxy test.

## Reasoning (after the core run and the eval harness; not committed)

Judgement, not measured. The goal is narrow: trace code, find a bug and fix it, in short steps. General multi-step
reasoning is not expected at 98M-169M parameters. It does not change the running core pretraining.

Order:
1. **Reasoning eval first.** Predict a function's output for a given input, point at the buggy line, and pass@1 against
   pass@10 on the same tasks. Build it from held-out repositories and run it in the sandbox, so every answer is exact.
   Measure the untuned core as the baseline.
2. **Sample and verify.** Generate N candidates and keep one that passes the tests (see "Agent harness for a small
   model"). No training needed. The pass@10 number shows how much this can gain.
3. **Execution traces from a real tracer.** Run small functions under a tracer (Python `sys.settrace` first) and write
   line, changed variables and result as text. The reasoning steps are true by construction, need no other model and
   keep the source file's license. Extends "Execution-style data" from inputs and outputs to the steps in between.
4. **Debugging traces.** Take the synthetic bugs (`scripts/data-synth.py`), run the failing test, and train on error,
   trace of the failing part, then fix. Keep only samples where the fix passes.
5. **Scratchpad format.** Put the steps between reserved tags before the answer, so they can be capped or hidden. Fine
   tune on traces from steps 3-4, mixed with plain code. Compare with the same data without the steps; drop the
   scratchpad if it does not help on the eval.
6. **Verified self-training.** Sample many solutions, keep those that pass, retrain, repeat (see "Self-training with
   verification").

Constraints:
- Traces must be short: filter by step count and truncate loops, or they fill the context with noise.
- Running dataset code needs the sandbox (`scripts/hoardwyrm/sandbox.py`) and a safety review before running at scale.
- The tracer is per-language config. Start with Python and add others only if step 5 shows a gain.
- Probe memory before any tuning run.

## Looping (after the eval harness; not committed)

Judgement, not measured. Two separate things; neither is built.

### Retry loop around the model (first, no architecture change)

Generate, run the tests, keep an attempt that passes, otherwise try again. Extends "Agent harness for a small model".

1. **Sample and verify.** Measure pass@N against pass@1 (`scripts/eval-pass.py run --samples N`). This is the gain without any
   training.
2. **Feed the error back.** Put the failing code and the error in the context and ask for a fix. A base model has not
   learned this, so it needs the debugging traces of "Reasoning" step 4.
3. **Stop rules.** Cap the attempts and the time, and drop repeats of an attempt already tried.

Generated code only runs in the sandbox (`scripts/hoardwyrm/sandbox.py`).

### Layer looping inside the model (experiment)

Run some middle layers more than once: more compute per token, no new parameters. For example layers 5-8 twice, so 16
layer passes from 12 layers.

1. **Config, not a new code path**: the layers to repeat and the count, off by default. `Model` and the KV-cache decoder
   (`scripts/hoardwyrm/decode.py`) must agree, with a separate cache for each pass.
2. **Tiny proxy runs**: looped against plain at equal training compute, not equal steps, and against a plain model with
   more layers. Compare held-out loss and `scripts/eval-reasoning.py`.
3. **Probe** memory and throughput at 4k and 128k before adopting. Start by repeating window layers only; global layers
   cost the most time.
4. Run `tests/resume-check.py` after the change.

Adopt only if the looped model wins at equal compute, and only for a new training run: the current core was not trained
with loops.

## Understanding and review (not committed)

Ways to improve code understanding ("what does this function do", "does it fit the goal") beyond more pretraining data. All are design judgements, not measurements, and a 100-170M model will stay limited at judging fit. Nothing here is adopted until the eval harness (step 5) can measure it.

Training additions (cheapest first):
1. **Docstring and function pairs**: the filtered Stack already holds functions with docstrings and comments. Train code to summary and summary to code. Labels are free and carry the same license as the rest of the data.
2. **Synthetic bug pairs**: mutate clean functions automatically (flip a comparison, drop a bounds check, swap arguments) and train the model to pick the correct version or point at the changed line. Labels are exact and license-clean. Real vulnerability-fixing commits from permissive repos are the realistic version.
3. **Execution-style data**: run small functions in a sandbox and train on inputs and outputs. Teaches tracing. Needs a sandbox safety review first.
4. **Judge head**: a small classifier on the core that scores whether code matches a description or test. It ranks candidates and does not write them. Trained on the pairs above.
5. **Review as an instruction task**: diff in, comments out. Needs instruction data, so it belongs to the post-training options.

Inference-time additions (no change to the model):
- **Sample N, keep what passes**: generate several completions, run tests or the compiler, keep the passing ones. Expected to give a larger gain for small models than most training tricks (unmeasured here). Costs time, not VRAM.
- **Compiler, type-checker, linter in the loop**: reject completions that fail, or feed the error back.
- **Retrieval**: add relevant repo files to the long context.
- **Grammar-constrained decoding**: avoids syntax errors.

Order of expected value: tests and compiler feedback at inference, then docstring pairs and bug pairs. A real "think, then judge" step needs more scale or distilled traces, whose licensing is unchecked.

How to measure (step 5): pass@1 with and without sample-and-test, a held-out bug-detection set per language (leakage-filtered), a docstring-to-code and code-to-summary check, and a completion regression check so nothing gets worse.

## Non-language experts (architect, product, security; not committed)

Experts are routed by a tag, and the tokenizer has 12 spare tags, so a non-language expert needs a new tag, data and an expert, not a new code path. Only one expert is resident at a time, so it costs disk space, not VRAM. This is a design judgement, not a measurement.

Why it is harder than a language expert:
- **Data**: architecture and product material (design docs, ADRs, RFCs, PRDs, issue discussions) is small next to code, and much of it is under non-MIT-compatible or private terms. Every source needs a license check.
- **Task**: it means writing and discussing design, which is prose and reasoning. A 169M code-trained core with a frozen core in phase B is weak at that, so output would likely be plausible but shallow.
- **Routing**: a language is known from the file extension; "architecture" or "product" is a task the user or a tool must choose per request.

Plan:
1. Finish the language experts first.
2. After the eval harness exists, trial one `docs` tag trained on Markdown already in the filtered Stack data (READMEs, `docs/`, ADR folders). It reuses the pipeline and the license filter. Measure whether it helps at all (per-tag perplexity, and whether code completion does not get worse).
3. A real architect or product expert is a later step, probably with a larger model, and probably as instruction tuning (see post-training options above).

### Security expert

Scope is defensive: spotting vulnerable code, suggesting fixes, secure-by-default completions, reviewing a diff for common weakness classes. Not exploit generation.

- **Data**: permissive-licensed sources only, same policy as everything else. Candidates to check, none verified yet: advisory text and CWE descriptions (check each source's terms), vulnerability-fixing commits from permissive repos (the before/after pair is the useful signal), and lint or static-analysis rule documentation. Exploit code and malware samples are excluded from the training set.
- **Why it is more tractable than architect or product**: the task is closer to code (find the bug, write the fix), so a code-trained core suffers less from being frozen. It is still limited by the 169M core, and a small model will miss many real vulnerabilities and produce false alarms; expect it to assist a review, not replace one.
- **Routing**: same problem as the others, it is a task and not a file property. A `security` tag the user or tool sets for review requests.
- **Measure first**: build a held-out set of vulnerable and fixed snippets per language (leakage-filtered like the benchmarks) and report detection and false-positive rates, plus whether normal completion gets worse. Adopt only if it beats the base model on that set.
- **Order**: after the `docs` trial. If it works, it can be per-language in effect, because the vulnerable patterns differ by language (Rust memory safety versus TypeScript injection and prototype pollution, for example).

### Testing (no separate expert planned)

Tests are code in the same languages and are already in the filtered data, so each language expert learns its own testing idioms. A separate QA expert would add training time, an eval set and a routing decision for little expected gain. This is a design judgement, not a measurement.

Do this instead:
- **Repo packing (step 2)**: place a source file next to its test file (`foo.rs` with `tests/foo.rs`, `foo.ts` with `foo.test.ts`), so the model learns to write tests for code in its context.
- **FIM variant**: a share of infills where the middle is a test body. Reuses the existing FIM transform.
- **Eval (step 5)**: test-generation task. Give a function, ask for a test, run it, count how many pass and how many fail on a seeded bug.

Revisit only if that eval shows test writing is clearly worse than general completion. Then trial a `testing` tag like the `docs` one and keep it only if completion does not get worse.

## Design rule: group languages, widen experts, do not multiply them

Design judgement, not a measurement. It follows the recorded decision that exactly one expert is resident at a time.

- **One expert per language or per group of related languages.** Tags stay per language (the model still knows what it writes); a routing map sends each tag to its expert (for example `typescript`, `javascript`, `html`, `css` to `web`). This is config, not code.
- **Suggested groups**: web (TypeScript, JavaScript, HTML, CSS, JSX/TSX, templates), JVM (Java, Kotlin), C family (C, C++), shell and DevOps, config and data. Python, Rust and Go stay alone. With these the first set is 8 experts, which matches the starting cap.
- **Check for dilution**: a group that is too broad makes each language worse. Compare per-language perplexity of the group expert against a single-language expert before keeping a group.
- **Balance group training data** so the largest language does not dominate phase B.
- **Variants are named by area, for both families**: `hoardwyrm-<s|l>-<area>`, where the area is the group name when a group exists (`web`, `jvm`, `c-family`, `shell-devops`, `config-data`) and the language name otherwise (`python`, `rust`, `go`). A grouped language has no variant of its own: TypeScript is served by `hoardwyrm-s-web` or `hoardwyrm-l-web`.
- **S follows the same groups as L**, so the S model is a dense expert for one area. It trains on all the group's languages (balanced as for L), its vocabulary is trimmed to the ids the whole group needs (larger than a single language's; counts in `docs/vocab-trim.md`), and the S-versus-L comparison in step 6 is made per area.
- **Same dilution check for S**: if adding a group language hurts the main language, split the group. Compare the S group model against a single-language S model on per-language perplexity.
- **Do not plan several experts per language.** Problems: something must choose between them (a hand rule is brittle; a learned router conflicts with one-resident), each expert sees a thinner slice of data, training time and evals grow per expert, and the frozen core bounds all of them anyway.
- **If one language needs more capacity, widen its expert** (larger expert FFN) instead of adding a second. Test that before anything else.
- **Narrow specializations** (for example React) are later fine-tunes of a variant, not extra resident experts.
- **Revisit only with an eval** that shows a clear gain, and solve routing first.

## Further expert candidates (not committed)

Organised by the design rule above: one expert per language or group, tags per language, a tag-to-expert routing map. A candidate makes sense when its text is a distinct distribution with plenty of permissive data. Tasks that a pipeline change or an eval can cover do not need an expert. This is a design judgement, not a measurement. The tokenizer has 12 spare tags, and the number of experts, not tags, is the limit; adding one means data and config, not new code.

Proposed first set (8 experts, the starting cap):

| Expert | Tags (languages) | Notes |
|---|---|---|
| python | python | alone, large |
| rust | rust | alone |
| go | go | alone |
| web | typescript, javascript, html, css, jsx/tsx, templates | TypeScript is the first language; check dilution |
| jvm | java, kotlin | add scala only if wanted |
| c-family | c, c++ | one expert, not two |
| shell-devops | bash, dockerfile, makefile, CI workflow YAML | repetitive across repos |
| config-data | yaml, json, toml, terraform, kubernetes and helm, sql | sql may move to its own expert if it dilutes; generated and vendored files must be filtered |

Later, language-only candidates (add only as a group member or alone, by what the user writes): C#, Swift, PHP, Ruby. Niche languages (Haskell, OCaml, Elixir) are skipped unless the user uses them, since the data is thin.

Not language experts, handled elsewhere in this plan: docs (trial first, see above), architect, product, security, testing (no expert planned). Diffs and commit messages are a format, which a diff or FIM transform in the pipeline may cover without an expert; commit data needs a license check.

Suggested order after the first four languages (TypeScript inside web, Python, Rust, Go): shell-devops, config-data, jvm, c-family. Before building any expert: check its data size and license (as done for Stack v1), build the tag-to-expert map, and measure peak memory with a probe for the larger expert set.

## Open datasets: publish the training data (goal; not built)

Goal: release the model together with its datasets, so others can rebuild and improve both, and keep growing the project
dataset with publicly available data.

**Rule:** we train only on what the license rules allow, and we republish only what we are allowed to redistribute.
Check both before adding a source. We may redistribute it if:
1. its license allows redistribution and modification, including commercial use (no share-alike, non-commercial or no-derivatives);
2. its access terms allow re-hosting, and we can pass on any conditions they set;
3. for generated data, the terms of the model that generated it allow publishing the output;
4. we can ship what it requires: credit, license text, notice of changes, removal requests.

Record the answer in `docs/data-sources.md`. A source we may train on but not redistribute can still be used: leave its data
out of our release, and publish the source, version and script that fetches it.

**GitHub commit scraper (`scripts/data-github.py`; built 2026-12-18, first small run in
[github-scrape.md](github-scrape.md)):** collects commit changes and messages of permissively licensed repositories, for training only. The collected
data is **not republished** (user decision 2026-12-10).
- License: allowlisted license files read from the repository, with the same wording at each commit. Repositories are
  credited in [github-repos.md](github-repos.md) and can be left out through [excluded-repos.txt](excluded-repos.txt).
- Resumable: a repository whose head has not moved is skipped, and only commits not read before are scanned.
- Quality: bot, AI-marked, bulk and uninformative commits are dropped, benchmark repositories and copies are kept out, and
  each kept commit gets a score (tests, explanation, focus, size, stars). `import` takes the best first.
- The score only chooses what is imported; training does not weight by it. It is a heuristic and has not been measured.

Next:
1. (done) Small run: 732 of 1600 commits kept from four repositories, with long files cut to the changed regions
   ([github-scrape.md](github-scrape.md)).
2. (done) Scraped 58,046 commits from 213 repositories, imported 55,755 and built `data/v3` (v2 plus the commits):
   32.5B train tokens against 32.3B ([github-scrape.md](github-scrape.md)).
3. Compare a fine-tune with and without the data before making it part of the pretraining mix.
4. Linked issue and pull request text is not collected: a repository's license does not clearly cover it (needs a decision).

**Other data we collect ourselves** is published openly, with the collection scripts:
- Same license filter as everything else. Being publicly visible does not make code free to use: a repository without a license is skipped.
- Each file keeps its own license and copyright notice. Collecting it does not let us relicense it.
- Record repository, commit, path, license text and collection date at collection time, so notices need no later reconstruction.
- Follow the site's terms and rate limits.
- Redact secrets and personal data before publishing, and honour removal requests.

Current sources:

| source | redistribution | what publishing needs |
|---|---|---|
| The Stack v1 dedup | allowed with conditions (dataset card, read 2026-12-10) | include its Terms of Use and require users to agree to them (so a gated download); follow each file's original license, including attribution; keep up with the latest version that applies removal requests |
| documentation and fundamentals (`scripts/data-docs.py`) | the listed licenses allow it | ship each license text and copyright notice, credit CC BY authors, state our changes |
| CommitPackFT (`scripts/data-commits.py`) | not settled: we train on it, and leave it out of a release until checked | publish the revision and the script; check removal requests and what notices each record needs |
| GitHub commits (`scripts/data-github.py`) | not republished | publish the script; credit list in github-repos.md |
| synthetic tasks (`scripts/data-synth.py`) | made from Stack files, so the Stack row applies | same as the Stack |
| benchmarks | not part of the dataset | nothing; leave them out |
| candidate datasets (NVIDIA, Cosmopedia and others) | not checked | check all four points before download |

Before the first release:
1. Check that the Stack revision in use (`data/raw-stack/manifest.json`) is still a usable one under its removal-request rule, and how opt-outs since then are applied.
2. Collect license texts and copyright notices. MIT, BSD and Apache require them to travel with the code; the pipeline keeps only repository, path and license name, so this needs a new step. How to get them for Stack repositories is open.
3. Publish a stage that still has per-file provenance: `data/deduped`, or packing changed to keep licenses (`scripts/data-pack.py` keeps repository and paths, not licenses).
4. Review redaction again: publishing raw text exposes any secret or personal data the filter missed.
5. Write a dataset card (sources, versions, filters, drop counts, terms, removal contact) and publish the pipeline scripts with it, so the dataset can be rebuilt.

## Data source candidates (not committed)

Collected 2026-12-10 from web searches, not from reading each license file. Before adding one: read its license, run the
"Open datasets" checklist, check benchmark contamination, credit it in `CREDITS.md`, and measure its effect with the eval.

| source | for | adds | license as found | open point |
|---|---|---|---|---|
| Stack: Markdown, Shell, SQL, YAML, Dockerfile | core | READMEs, scripts, config | same allowlist as now | another download |
| Stack: Java, C, C++ and further languages | specialists | new areas | same allowlist as now | disk space; tokenizer retrain |
| CommitPackFT | core | commit message plus code change | per record, includes copyleft | filter per record |
| Common Pile GitHub archive | core | GitHub discussion text | per repository | filter per record |
| CodeContests | core | problems with solutions | CC BY 4.0, part MIT | benchmark overlap |
| CodeSearchNet | specialists | function and docstring pairs | per source repository | probably overlaps the Stack |
| Nemotron-Pretraining-Specialized, OpenCodeReasoning | core | synthetic code and reasoning | mostly CC BY 4.0 | skip share-alike subsets; generator terms |
| Cosmopedia, UltraData-Code | core | synthetic textbooks, tasks | Apache 2.0 | generator terms; code origin |
| SWE-smith | specialists | bug-fix tasks | MIT on the card, share-alike in the paper | resolve the conflict |
| xLAM function calling | tuning stage | tool use | CC BY 4.0, gated | access terms |

Added to the docs importer and imported on 2026-12-10, for the next build (`docs/data-next.md`): Kubernetes, Docker, TLDR
pages and PostgreSQL docs for the base; React, Vue, Node.js, Deno and Django docs for specialists only (`docs/data-sources.md`). Still open: SQLite docs (public domain, but the source is
not a GitHub repository, which is all the importer reads).

The two OpenSSF security sources are in the importer too. Further security sources, licenses read on 2026-12-10 (some from the README only):

| source | adds | license | note |
|---|---|---|---|
| ANSSI Rust guide (`ANSSI-FR/rust-guide`) | secure Rust practice | Open Licence 2.0 | add it to `DOC_LICENSES` first |
| CodeQL (`github/codeql`) | vulnerability queries and examples | MIT | check subfolder licenses |
| RustSec advisories (`rustsec/advisory-db`) | Rust vulnerabilities | CC0; imported GitHub ones CC BY 4.0 | |
| Go vulnerability database (`golang/vulndb`) | Go vulnerabilities | CC BY 4.0 (README) | |
| PyPA advisories (`pypa/advisory-database`) | Python vulnerabilities | CC BY 4.0 | partly derived from NVD, terms not read |
| GitHub advisories (`github/advisory-database`) | vulnerabilities, all ecosystems | CC BY 4.0 | short repetitive records; sample, do not take all |

Unresolved: Semgrep rules (own license, not read), NIST Juliet test suite (no license text found).

On hold: **MITRE CWE**. Its terms allow free use, including commercial, if copies keep MITRE's copyright and license, but
say nothing about modified copies. Ask MITRE before adding it.

Rejected: OWASP Cheat Sheets (CC BY-SA). Pro Git (CC BY-NC-SA).

Our own data: `scripts/data-synth.py` builds bug-and-fix pairs, compiler errors with fixes (Python) and long-context lookup
tasks (`docs/data-synth.md`). It is made from Stack code, so it is published under the Stack's terms.

Not used: Magicoder-OSS-Instruct (MIT label, but generated with GPT-3.5 as far as remembered, whose terms restrict training other models).

Suggested order: Stack Markdown and Shell, then bug pairs, then CommitPackFT.

## Quality improvements: status (2026-12-10)

| item | status | next step |
|---|---|---|
| Bug-and-fix pairs, long-context lookups | generated (`docs/data-synth.md`) | v2 build (`docs/data-next.md`) |
| Compiler errors with fixes | generated for Python | Rust, Go, TypeScript need toolchains and compiler output from the sandbox |
| Code changes over time (CommitPackFT) | imported | v2 build |
| Shell, config and build files | code ready | download (needs Hugging Face login), filter, v2 build |
| Framework docs | built for specialists only | combine with the v2 shards |
| Model-rated quality filter | tooling built; rater license checked (Apache 2.0) | `quality.py sample`, `rate`, `train`, `score`; then wire into the loader and A/B |
| Testing (source and test pairs) | already in place: packing puts each test after its source | none |
| Tool use (xLAM) | not started, belongs to the tuning stage | accept its access terms |
| Does the new data help? | not measured | compare the core before and after the v2 round on the evals |

## Decisions needed from you

1. HF token and terms (blocks step 2).
2. GPU time budget and model size (step 4).
3. Copyright holder name for `LICENSE`.
4. Whether a standard-architecture export is required (step 7).

## Ordering

2 and 5 can start together. 3 follows 2's loader. 4 needs 2, 3 and a first version of 5. 6 needs 4. 7 can be prototyped once a core checkpoint exists.
