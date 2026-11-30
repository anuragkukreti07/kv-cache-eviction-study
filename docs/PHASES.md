# When Does KV-Cache Eviction Fail? Phase-by-phase overview

**Team 20, CS3.406 Programming AI Accelerators**: Suparshwa Patil (2025201090), Anurag Kukreti (2025202041), Bidisha Shaw (2022900023)

This file explains the project phase by phase: the problem we were trying to solve, what the code does, what was produced and what the results mean.

For the full story (every concept explained from scratch, all numbers, figures, and the kernel in depth), read [`PROJECT_STORY.md`](PROJECT_STORY.md).

**Where things are**

- **Code:** this branch has one commit per phase, tagged `phase1`, `phase2a`, `phase2b`, `phase2c`, `phase3` and `phase4`. To see the code as it ran in a phase, run `git checkout phase2b`, for example. To see what a phase changed, run `git diff phase2a phase2b`. Each phase's `PHASE.md` lists the files it added or changed.
- **Results** are shared separately as one zip, with one folder per phase (`1`, `2A`, `2B`, `2C`, `3`; phase 4 in its own zip, folder `4/`). Each folder holds that phase's SLURM logs, raw measurements, reports and figures. Nothing is mixed between phases.
- No passwords, keys or tokens are in the repository. The cluster launcher logs in with an SSH key.

| Phase | Dates | Code (tag) | Results folder |
|---|---|---|---|
| 1 (Evaluation 1) | Oct to 2 Nov | `phase1` | `1/` |
| 2a | 6 to 8 Nov | `phase2a` | `2A/` |
| 2b | 8 to 9 Nov | `phase2b` | `2B/` |
| 2c | 9 to 10 Nov | `phase2c` | `2C/` |
| 3 | 10 Nov | `phase3` | `3/` |
| 4 (Evaluation 2 feedback) | 29 to 30 Nov | `phase4` | `4/` |

---

## Contents

1. [The problem, in plain words](#1-the-problem-in-plain-words)
2. [Phase 1: when and why eviction fails](#2-phase-1-when-and-why-eviction-fails)
3. [Phase 2a: tiered precision vs uniform quantization, and kernel v1](#3-phase-2a-tiered-precision-vs-uniform-quantization-and-kernel-v1)
4. [Phase 2b: rank with the question; hybrids; kernel v2](#4-phase-2b-rank-with-the-question-hybrids-kernel-v2)
5. [Phase 2c: compress before the question is known](#5-phase-2c-compress-before-the-question-is-known)
6. [Phase 3: the kernel inside the model, and self-recall](#6-phase-3-the-kernel-inside-the-model-and-self-recall)
7. [Phase 4: answering the Evaluation 2 feedback](#7-phase-4-answering-the-evaluation-2-feedback)
8. [What it adds up to](#8-what-it-adds-up-to)
9. [How to read a results folder](#9-how-to-read-a-results-folder)

---

## 1. The problem, in plain words

When a language model generates text, it stores a **key** vector and a **value** vector for every token it has read, in every layer. This store is the **KV cache**. Each new token's attention reads the whole cache. On long prompts or with many users at once:

- the cache becomes larger than the model itself;
- reading it every step becomes the main cost of generating.

So the cache decides two things: how many requests fit on the GPU, and how fast tokens come out.

There are two families of fixes:

- **Eviction:** keep only some tokens (a *budget*, for example 25%) and delete the rest. Examples are H2O, SnapKV and sink + window (StreamingLLM).
- **Quantization:** keep every token, but store it in fewer bits (INT4 or INT2 instead of FP16). Example: KIVI.

Our project asked **when eviction fails, and why**. Then it asked what to do instead, and whether the memory savings survive as real speed on a real GPU.

**Words used throughout**

| Term | Meaning |
|---|---|
| Memory 25% | The cache uses 25% of the bytes of the full FP16 cache. All comparisons are made at **matched memory**. |
| INT*b* | Stored at *b* bits, in the KIVI layout: keys grouped per channel and values per token, in groups of 32. Cost relative to FP16 is (b+1)/16. |
| Needle | A test where a random code is hidden in long filler text, and the model is asked to repeat it. |
| RULER | A standard long-context benchmark with 13 tasks (retrieval, multi-hop tracing, aggregation, question answering). Our main metric from phase 2 on. |
| Paired 95% CI | Both methods are run on the same prompts. The difference is bootstrapped, and an interval that excludes 0 means the difference is real. |
| Question-aware / agnostic | Whether the compression method gets to see the question before deciding what to keep. |

---

## 2. Phase 1: when and why eviction fails

**Code:** tag `phase1` · **Results:** `1/` · Evaluation 1, 2 Nov

### What we were trying to do

The proposal asked four questions:

- **RQ1:** Where does eviction fail? How does quality depend on the budget, the position of the information and the task?
- **RQ2:** Why does it fail? Was the needed token deleted?
- **RQ3:** Do the memory and latency savings survive on a real GPU?
- **RQ4:** Does the analysis carry over to image tokens? (This was later dropped to focus on text and the kernel.)

### What the code does

Phase 1 merges the full-cache baseline (the first commit on `main`), the eviction extension on `sbidisha_dev`, and the L40S and profiling additions.

> **Not yet in the repository:** the code and raw results of run D (RTX 2080 Ti, Ada cluster): soft eviction, simulated quantization and the attention trace behind Evaluation 1 slides 8 to 12.

| File | Role |
|---|---|
| `kvstudy/modelio.py`, `families.py` | Load Llama, Qwen and Mistral with a pinned model commit; handle the architecture differences between families |
| `kvstudy/attention.py`, `budget.py` | Attention helpers; how many tokens a budget keeps |
| `kvstudy/eviction.py` | The eviction caches: random, recent, sink + window, H2O-style (cumulative attention), SnapKV-style (scored by the question), K-norm |
| `kvstudy/h2o.py`, `perhead.py` | Attention-based H2O scoring; per-head selection |
| `kvstudy/eviction_generation.py` | Reads the prompt in 256-token chunks so a policy can evict between chunks, then generates greedily. The full cache goes through the same path, so any difference comes from eviction alone |
| `kvstudy/workloads/needle.py`, `text.py` | The needle prompts (code hidden at 5 depths) and WikiText-2 text for perplexity |
| `scripts/s1_sweep.py` … `s4_ppl.py`, `run_all.py`, `make_report.py` | Baseline: decode-latency sweep over context × batch, memory bandwidth, needle, perplexity; charts and report |
| `scripts/run_eviction.py`, `eviction_report.py`, `collect_summary.py` | The eviction grid (policy × budget × length) and its report, including whether the code's tokens were deleted when a prompt failed |
| `scripts/profile_decode.py` | Nsight Systems profile of a decode step |
| `turing/` | SLURM job scripts and the Windows launcher for the Turing cluster (SSH key, never a password) |
| `tests/` | CPU tests with a tiny generated Llama model |

### What was run

| Run | GPU | Model | Purpose |
|---|---|---|---|
| A | RTX 5060 laptop | Llama-3.2-1B | Development |
| B | L40S (Turing) | Llama-3.2-3B | Speed, memory and out-of-memory limits of the full cache |
| C | GTX 1080 Ti (Ada) | Qwen2.5-3B | Eviction grid (in `1b_eviction_ada_1080ti`) |
| D | RTX 2080 Ti (Ada) | Qwen2.5-3B | Soft eviction, quantization, SnapKV, attention trace (not yet in the repository; see the note above) |
| L40S grid | L40S (Turing) | Llama-3.2-3B, Qwen2.5-3B | 6 policies × 4 budgets × 1K to 30K tokens; Nsight profile |

### Output (results folder `1/`)

| Folder | Contents |
|---|---|
| `1a_baseline/laptop_rtx5060_llama1b`, `server_l40s_llama3b` | Raw JSONL for the sweep, bandwidth, needle and perplexity, plus the report (charts, HTML, CSV). `comparison.md` compares the two machines; `kv-baseline-report/` is the written baseline report |
| `1b_eviction_ada_1080ti` | The Ada eviction runs (Qwen on GTX 1080 Ti), a copy of the baseline results, and the GPU family check |
| `1c_eviction_l40s/eviction_{llama,qwen}_l40s` | The L40S eviction grid: `measurements.jsonl` (one line per prompt) and `report/` (summary, matched comparisons, needle by depth, failure cases) |
| `1c_eviction_l40s/combined` | Both models merged into one overview |
| `1c_eviction_l40s/profile` | Nsight Systems profiles of decode |
| `1c_eviction_l40s/server_qwen_l40s` | Qwen full-cache baseline on L40S |
| `logs/` | SLURM logs of the L40S jobs (55550 to 56040) |

### What the results mean

1. **Past about 16K tokens in flight, the cache sets the speed.** On the L40S, decode is flat at 19 ms/token, then roughly doubles with every doubling of the cache. The cache reaches only 29% of the GPU's bandwidth, because Hugging Face copies the whole cache on every step (58% of decode GPU time in Nsight). Out-of-memory comes from the prefill peak, not from decode.
2. **Perplexity hides the damage.** H2O at 50% has a perplexity ratio of 1.00, which says nothing was lost, yet it finds the hidden code in only 22% of prompts.
3. **Only the fact next to the question survives.** About 20% recall at every budget from 50% down to 5%.
4. **Failures are deletions, not misreadings:** in 95% of failed prompts, the code's tokens had been deleted. Qwen then invents a confident wrong answer.
5. **Why the fact is deleted:** it receives almost no attention until the question arrives (0.1 to 0.3× an average token), so H2O has already thrown away 91 to 97% of it. SnapKV works because it ranks *after* the question.
6. **The proposed fix, soft eviction (run D):** keep the same ranking, but store low-ranked tokens at INT2 instead of deleting them. At matched memory this raised needle recall from 20 to 24% to 94 to 96%.
7. **The systems catch:** unpacking a low-bit cache to FP16 before attention is *slower* than FP16 (one published system measured 2.4× slower). So we proposed a **fused Triton kernel** that unpacks inside attention.

**Limits stated at Evaluation 1:** uniform INT4 for every token also found 100% of needles. All quantization was simulated.

---

## 3. Phase 2a: tiered precision vs uniform quantization, and kernel v1

**Code:** tag `phase2a` · **Results:** `2A/` · 6 to 8 Nov

### What we were trying to do

1. Turn soft eviction into **tiers**: the most important pages in FP16, the next in INT4, the rest in INT2.
2. **Show tiers beat plain uniform quantization at the same memory.** This was the obvious objection from Evaluation 1.
3. Build the **fused kernel**, and compare it with "unpack, then attend" and with FP16.
4. **Replicate published numbers**, to show the harness is trustworthy.
5. Move to a harder benchmark (RULER) and a larger model (8B).

### What the code adds (see `PHASE.md` for the full file list)

| File | Role |
|---|---|
| `kvstudy/quant.py` | KIVI-layout quantize/dequantize; "fake-quantize" (round, then keep in FP16) for the accuracy runs; packing low-bit codes into bytes; the byte cost (b+1)/16 |
| `kvstudy/tiered.py` | Uniform and tiered caches: 4 sink tokens, 32-token pages, an FP16 recent window. Per-head page ranking by a signal (past attention, key norm, recency or random), tier assignment, optional deletion to a byte cap, byte accounting |
| `kvstudy/kernels/tiered_attn.py` | **Kernel v1 (Triton):** split-K decode attention that reads packed INT2/INT4/INT8/FP16 pages, unpacks in registers and merges partial results exactly with log-sum-exp. Also contains the naive path (unpack to FP16, then SDPA) and an FP32 reference |
| `kvstudy/workloads/ruler.py` | RULER prompts (13 tasks, kvpress's `simonjegou/ruler`) and scoring; exported to local Parquet so it works offline on the compute node |
| `kvstudy/followup.py` | A second question after compression |
| `scripts/run_eviction.py` (extended) | Needle, perplexity, follow-up and RULER stages; resumable; every result folder fingerprinted with a hash of code, config, model and data |
| `scripts/kernel_bench.py` | Kernel correctness and timing: fused vs naive vs FP16 SDPA, 3 model shapes × 4K to 131K tokens × batch 1/8; Nsight Compute |
| `scripts/kvpress_bench.py` | Replications through NVIDIA's kvpress: R1 (Expected Attention vs SnapKV, Qwen3-8B) and R2 (more tokens at 4 bits vs fewer at FP16, Llama-3-8B) |
| `scripts/hf_quant_latency.py` | End-to-end decode time of Hugging Face's own quantized cache (R4) |
| `scripts/phase2_report.py` | Matched-memory tables, paired bootstrap CIs, charts |
| `configs/p2_*.yaml`, `turing/job_phase2.sh` | The three model grids and the 5-job SLURM chain |

### How it ran

The first chain failed: RULER couldn't load offline on the compute node. We fixed this by exporting RULER to Parquet while the node is still online (this fix is in the `phase2a` code). The second chain completed both 3B grids, R1, R2, the kernel benchmark and Nsight. The Llama-8B grid and the kvpress baselines on the 3B models failed: the pinned model commit couldn't be resolved offline. Both were fixed and re-run in phase 2b.

### Output (results folder `2A/`)

| Folder | Contents |
|---|---|
| `p2_llama3b/`, `p2_qwen3b/` | `measurements.jsonl` (one line per prompt × method × stage: answer, score, bytes), `manifest.json` (fingerprint), `report/` |
| `phase2_report/` | `phase2_overview.md` (all tables with CIs), `phase2_methods.csv`, RULER and needle vs memory charts |
| `kvpress/r1_qwen3_8b`, `r2_llama3_8b` | Replications R1 and R2 |
| `kernels/` | `correctness.json`, `kernel_bench.csv` (every timing), `kernel_summary.json`, Nsight profiles of v1 |
| `hf_quant_latency/` | R4: Hugging Face quantized-cache decode times |
| `figures/` | Summary figure: RULER score vs memory |
| `logs/` | SLURM logs (jobs 58227 to 58936) |

### What the results mean

| Memory | Uniform | Our tiers (past-attention ranking) | Eviction |
|---|---|---|---|
| 25% | **INT3: 87.1 / 85.8** | 84.0 / 68.7 | SnapKV 82.6 / 65.7; H2O 38.4 / 33.2 |
| 12.5% | INT2 + deletion: 56.5 / 44.9 | 52.3 / 40.0 | **SnapKV 75.2 / 58.5** |

(RULER, Llama-3B / Qwen-3B; FP16 = 86.7 / 87.1.)

- **The hypothesis was wrong:** uniform INT3 matches FP16 at 25% of the memory, and our tiers lost to it by 3 (Llama) and 17 (Qwen) points.
- **The reason** is the ranking signal. Pages ranked by *past* attention were no better than random pages: in the needle ablation, random ranking scored 80% and past attention 69%. That is the phase-1 lesson again: past attention doesn't know what the question will need. Tiers also pushed most pages down to INT2, which is where accuracy breaks.
- **At 12.5%, SnapKV wins**, because it selects tokens using the question.
- **Replications:**
  - R1: Expected Attention 94.9 vs 94.7 published; SnapKV 57.5 vs 55.7 published.
  - R2: the "more tokens at lower precision" gap reproduced, +20.8 vs +14.7 published.
- **Hugging Face's quantized cache** is 1.3 to 2.2× slower than FP16, but fits where FP16 runs out of memory.
- **Kernel v1** was correct, and 2.6 to 40× faster than unpack-then-attend, but **no faster than FP16** even though it reads 3 to 5× fewer bytes. Nsight showed why: the low-bit path was limited by load instructions (each packed byte was loaded several times), not by memory bandwidth.

**Conclusion:** at moderate budgets, quantize every token evenly. Spending precision on "important" pages doesn't pay when importance comes from past attention.

---

## 4. Phase 2b: rank with the question; hybrids; kernel v2

**Code:** tag `phase2b` · **Results:** `2B/` · 8 to 9 Nov

### What we were trying to do

Fix each shortcoming phase 2a exposed:

1. Was the ranking signal the problem? Rank pages **using the question**.
2. At tight budgets, combine SnapKV's selection with quantization: **select, then quantize** ("hybrids").
3. Make the kernel turn fewer bytes into speed.
4. Run the missing Llama-8B grid and the strong kvpress baselines.

### What the code changes

| File | Change |
|---|---|
| `kvstudy/tiered.py` | `signal: snapkv`: at the end of the prompt, the question's last 32 queries score every token (as SnapKV does), and a page's score is the maximum over its tokens. Tiers are assigned once, per KV head. **Per-head page deletion** (`_cap125`) |
| `kvstudy/eviction.py`, `perhead.py` | **Select-then-quantize hybrids** (`sq…`): SnapKV keeps a fraction of tokens per head, and the kept old tokens are rounded to INT2/3/4. Each token is rounded exactly once |
| `kvstudy/kernels/tiered_attn.py` | **Kernel v2:** packed bytes read once as 32-bit words (148 loads → 21 per tile); value scales read once per group; each precision pool gets its own split count so the GPU is full |
| `scripts/kernel_bench.py` | CUDA-graph timing, plus a **graph-safe v2 launcher**. The first run crashed because the launcher read a value back to the CPU while a graph was recording. Only this script was fixed, so the model code and the running grids kept their fingerprint |
| `scripts/run_eviction.py`, `phase2_report.py` | The new methods; needle-precision trace (which tier the needle's tokens ended up in); reports |
| `configs/p2b_*.yaml`, `turing/job_phase2b.sh` | 23 methods per 3B model, the Llama-8B grid, kvpress baselines with the model commit pinned offline |

### Output (results folder `2B/`)

| Folder | Contents |
|---|---|
| `p2b_llama3b/`, `p2b_qwen3b/`, `p2b_llama8b/` | Raw measurements and reports (5,980 RULER results per 3B model; 2,028 for 8B) |
| `phase2b_report/` | Overview tables with CIs, method table, charts |
| `kvpress/` | Strong baselines on our 3B models (Expected Attention, CriticalKV, StreamingLLM, SnapKV, K-norm, HF quantized cache) |
| `kernels_v2/` | v2 correctness, all 330 timings (eager and CUDA graphs), summary, Nsight profiles |
| `figures/` | Accuracy vs memory (three models), needle-precision trace, kernel v1 vs v2 |
| `logs/` | SLURM logs (jobs 60970 to 60974) |

### What the results mean

- **The ranking signal was the problem.** Ranking pages with the question improved the same tier mix by **+3.7 (Llama) and +14.6 (Qwen)**. The needle's tokens landed in the 5% FP16 tier 78 to 89% of the time, instead of 31 to 39% with past-attention ranking. Even so, at 25% memory tiers only *tie* uniform INT3.
- **Hybrids win at tight budgets.** At **12.5% memory (8× compression)**:
  - the hybrids reach FP16 accuracy on both Llama models (Llama-8B `sq50_i3`: 95.2 vs 94.9 FP16);
  - they beat SnapKV by **+10 to +23 points** on all three models.
  - At 6.25% they still beat SnapKV by +12 to +18.
- **Knowing the question is worth a lot:** kvpress SnapKV scores 30 without the question and 75 with it (Llama-3B). Hugging Face's quantized cache produces garbage on Qwen, probably because it quantizes keys per token (not proven).
- **Kernel v2 is faster than FP16:**
  - INT4 1.47×, INT2 1.68× (geometric means, CUDA graphs);
  - up to **2.38×** at long contexts;
  - 1.3 to 2.3× faster than v1.

  Nsight shows the bottleneck moved from load instructions to unpacking arithmetic.
- **Literature check:** the hybrid idea was published in 2026 (RDKV, HqeKV). We present it as the design recent papers converged on, and our contribution as the controlled evidence for *why* it works.

**Remaining gap:** every winning method used the question. That led to phase 2c.

---

## 5. Phase 2c: compress before the question is known

**Code:** tag `phase2c` · **Results:** `2C/` · 9 to 10 Nov

### What we were trying to do

In real use, a long document is often cached once and asked several questions later. Then the cache must be compressed **before** the question exists. Our hypothesis: when the importance signal is weak, *storing* low-ranked tokens at low precision degrades much more gently than *deleting* them.

### What the code changes

| File | Change |
|---|---|
| `kvstudy/workloads/ruler.py` | `prompt_split`: finds where the question starts in the rendered prompt (ignoring whitespace; see the bug below); the optional **probe** sentence |
| `kvstudy/eviction_generation.py` | `compress_at=split`: read the context, compress, then read the question without compressing |
| `scripts/run_eviction.py` | `mode: agnostic` and `mode: probe`; reuse of the question-aware scores on the same prompts |
| `configs/p2c_*.yaml`, `turing/job_phase2c.sh` | Agnostic runs for 3 models, probe runs for the two 3B models; results go to `p2c_v2` |

**The bug, and why the folder is `p2c_v2`:** the first run failed because Llama's chat template trims trailing whitespace, so the question text couldn't be found. We fixed the search and added a test with a trimming template. Failed cases are saved and skipped on reruns, so the fixed run writes to a fresh folder. Only `p2c_v2` is in the results.

### Output (results folder `2C/`)

| Folder | Contents |
|---|---|
| `p2c_{llama3b,qwen3b,llama8b}_agnostic/` | Question hidden at compression time (156 prompts per method) |
| `p2c_{llama3b,qwen3b}_probe/` | With a fixed generic "remember the facts" sentence as a stand-in question |
| `phase2c_report/` | Overview with paired CIs |
| `figures/` | Deletion sensitivity; the four question settings at 12.5% |
| `logs/` | SLURM logs (jobs 62395 to 62863) |

### What the results mean

| 12.5% memory, RULER | Question known | Question hidden | With probe |
|---|---|---|---|
| SnapKV, Llama-3B | 73.6 | **22.7** | 49.9 |
| Best hybrid, Llama-3B | 83.7 | **63.2** | 70.2 |
| SnapKV, Llama-8B | 82.0 | **30.3** | — |
| Best hybrid, Llama-8B | 95.2 | **75.9** | — |

- **SnapKV collapses without the question**, losing 35 to 54 points. Hybrids lose much less and beat SnapKV by **+34 to +46 points** at 12.5%.
- **Key finding: the more tokens a method deletes, the more it depends on the question.** Methods that only lower precision lose 3 to 7 points; methods that delete most tokens lose 35 to 54. The pattern is the same on all three models (see the figure).
- **Uniform quantization still wins when the budget allows it:** INT3 at 25% stays at FP16 level and needs no ranking at all.
- **The probe** helps every deleting method (+10 to +27) and costs 2 to 3 points even at FP16.

**Conclusion:** *delete only what the budget forces you to delete; quantize the rest.*

---

## 6. Phase 3: the kernel inside the model, and self-recall

**Code:** tag `phase3` · **Results:** `3/` (the phase 3 results zip) · 10 Nov

### What we were trying to do

1. **Do the savings survive in real generation?** (RQ3 from the proposal.) Until now, the kernel had been timed one layer at a time, and accuracy runs had only simulated low-bit storage.
2. **Can the model's own fact list stand in for the question?** Recent papers use the model's own short continuation as the stand-in query.

### What the code adds

| File | Role |
|---|---|
| `kvstudy/e2e.py` | A Hugging Face cache class holding the real packed layout per layer: FP16 sinks, packed 32-token pages, and a preallocated FP16 tail for the newest prompt tokens and every generated token. It replaces each attention layer's decode step with three parts: kernel v2 over the pages, exact attention over the tail, and one log-sum-exp merge. The launch plan is computed once, so no step waits on the CPU. Three backends run on the same cache: `fused`, `naive` (unpack, then SDPA) and `sdpa` (preallocated FP16) |
| `scripts/e2e_accuracy.py` | Real RULER prompts: prefill once in FP16, rebuild the cache in each format (FP16; INT8, INT4 and INT2 with the kernel; INT4 and INT2 unpacked), generate greedily, score |
| `scripts/e2e_bench.py` | Whole-model decode speed and memory: 3 models × 4K, 16K and 30K tokens × batch doubling until out of memory × 9 formats. The cache is filled with random values in the real layout (speed doesn't depend on the values) |
| `scripts/run_eviction.py`, `ruler.py` | `mode: recall`: before the question, the model lists the facts it saw (32 tokens), the cache is compressed with that list as the observation window, and the real question then arrives as a second turn |
| `tests/test_e2e.py`, `test_phase3_recall.py` | Inside a real forward pass: the fused path gives exactly the same tokens as the naive path (Llama and Qwen; INT4, INT2, tier mix); all-FP16 pages match a plain FP16 cache; the page layout matches the accuracy runs |
| `configs/p3_*_recall.yaml`, `turing/job_phase3.sh` | The 3-job chain |

### Output (phase 3 results)

| Folder | Contents |
|---|---|
| `e2e_accuracy/{model}.jsonl` | One line per prompt × format: answer, tokens, score, ms/token |
| `e2e_speed/{model}.jsonl` | One line per context × batch × format: ms/step, tokens/s, cache bytes, peak memory, or "oom" |
| `p3_{llama3b,qwen3b,llama8b}_recall/` | Self-recall runs, including whether the recall already contained the answer |
| `phase3_report/` | Overview with paired CIs |
| `figures/` | Best throughput per model and context; throughput vs batch (Llama-8B, 16K) |
| `logs/` | SLURM logs (jobs 63001 to 63003) |

### What the results mean

- **The kernel is correct inside the model.** Its tokens are identical to the unpack path on 97 to 100% of prompts, and the RULER scores are the same.
- **INT4 is lossless with real packed bytes on all three models** (Llama-3B 83.8 vs 84.8; Qwen-3B 86.6 vs 85.9; Llama-8B 94.9 vs 94.9). INT2 is fine on both Llamas but not on Qwen, as in the simulated runs.
- **Decode throughput is 1.9 to 4.1× FP16 on one L40S** at medium and long contexts. Most of the gain comes from capacity: the cache shrinks to 32% (INT4) or 19% (INT2), so **4 to 8× more sequences fit**. Each step is also 1.2 to 1.6× faster at the same batch. Unpacking first is about **24× slower** than the kernel end to end.
- **Honest limits:**
  - at batch 1 the kernel path is slower than FP16 (31 vs 22 ms/token), because of launch overhead;
  - prefill is unchanged;
  - the gains come from reading fewer bytes, not from beating FlashAttention at FP16.
- **Self-recall** helps SnapKV a lot (+26 to +32 over hidden-question mode), and hybrids still beat SnapKV by +15 to +21. But no stand-in comes close to the real question: at 12.5% the best hybrid stays 12 to 18 points below FP16.

---

## 7. Phase 4: answering the Evaluation 2 feedback

**Code:** tag `phase4` · **Results:** `4/` (the phase 4 results zip) · 29 to 30 Nov

### What we were trying to do

The Evaluation 2 feedback asked for three things:

1. Put the fused kernel inside the complete model and measure end-to-end speed, batch capacity and real memory: done in phase 3.
2. Test a model-generated summary as a better signal for what to keep when the question is unknown.
3. Develop the INT3 path, lower register usage and a full-decode CUDA graph.

### What the code adds (see `PHASE.md` for the full file list)

| File | Role |
|---|---|
| `kvstudy/quant.py`, `kvstudy/kernels/tiered_attn.py` | **INT3 pages:** each 3-bit code stored as two bit planes (2-bit + 1-bit) in one row, exactly 3 bits per value; kernel v2 unpacks both planes with the same 32-bit-word trick as INT2 |
| `kvstudy/e2e.py` | **Graph mode:** the decode step with fixed shapes (GPU-side length, masked FP16 tail, `index_copy_` writes), so the whole step (all layers, logits, argmax, cache update) can be captured once in a CUDA graph and replayed; launch options (warps, stages, register cap) for the sweep |
| `scripts/p4_kernel.py` | INT3 correctness and speed; the register / occupancy sweep (864 configurations), with registers, spills and occupancy from the compiled kernel |
| `scripts/p4_graph_bench.py` | Whole-model decode, eager vs CUDA graph, FP16 vs INT4 vs INT3, batch 1 to 32; checks the graph gives the same tokens |
| `configs/p4_*_recall{64,128,128w}.yaml` | Self-recall with 64- and 128-token summaries; `128w` widens the scorer window to the whole summary |
| `turing/job_phase4.sh` | Fresh setup (node13's disk had been wiped), then all steps in priority order, resumable |
| `kvstudy/energy.py`, `scripts/p4_energy.py`, `scripts/p4_energy_report.py`, `turing/job_phase4_energy.sh` | **Energy add-on:** GPU board energy per generated token from NVML's energy counter (no extra package), FP16 vs INT4/INT3 + kernel + CUDA graph, 3 rounds with rotated order; run with `turing_run.ps1 -Phase4Energy` |

### Output (results folder `4/`)

| Folder | Contents |
|---|---|
| `kernel/` | `correctness.json`, `int3_speed.csv`, `sweep.csv`, `sweep_summary.json`, Nsight profiles (default vs best) |
| `graph/` | Per model: ms per step and tokens/s for every format, eager and graphed; `*_graph_check.jsonl` |
| `e2e_speed_int3/`, `e2e_accuracy_int3/` | INT3 end to end |
| `p4_*_recall*` | Longer-summary runs (`measurements.jsonl` stores every summary and whether it contained the answer) |
| `energy/` | Energy add-on: `energy_summary.md`/`.csv`, every measurement per model (`*.jsonl`), GPU state before/after |
| `phase4_report/`, `analysis/`, `figures/` | Tables with CIs, the per-task and leakage analyses, figures |

### What the results mean

- **INT3:** correct (18/18 checks) and **lossless end to end** on all three models (84.9 / 86.2 / 94.6 vs FP16 84.8 / 85.9 / 94.9), at **25% of FP16 memory** and INT4's speed (1.9 to 2.7× FP16 throughput). The kernel's speed doesn't improve with fewer bytes, which confirms it is limited by unpacking work.
- **Registers:** capping registers raises occupancy but **spills and slows the kernel** (INT2 0.61 → 0.76 ms). **2 warps per block is 1.23 to 1.48× faster** on every case, making the kernel 2.4 to 3.4× faster than FP16 attention per layer. Nsight: the faster setting has *lower* occupancy, so the limit is instruction throughput, not occupancy.
- **CUDA graph:** the captured step gives the same tokens as normal decoding (17/18 checks; 96% in the 18th). At batch 1, our path goes from 1.6× *slower* than FP16 to **1.4 to 1.7× faster** on the 3B models (Llama-3B 4K: 13.1 vs 19.3 ms/token), and ties on Llama-8B (its weight reads alone take ~21.5 ms).
- **Model-generated summary:**
  - A 32-token summary is a real signal for facts it can name (single facts, variable chains: SnapKV 28 → 77 and 23 → 82), not for free-form questions or facts among many similar keys.
  - Longer summaries mostly **copy the answer into the conversation** (21 to 57% of prompts at 128 tokens). Where they don't, a scorer that reads the whole summary adds only about +6 points.
  - No summary closes the 12 to 18 point gap to FP16 at 12.5% memory. Quantizing needs no summary at all.
- **Energy (measured, NVML, 270 runs):** 1.03 to 1.5× less energy per token than FP16 at the same batch (Llama-8B at batch 1 is a tie, within 4%), and **1.1 to 2.3× more tokens per joule** at each format's best batch (largest at 16K, where FP16 runs out of memory first). Power barely changes between formats, so energy follows time; INT3 uses the same energy as INT4 and saves memory instead.

---

## 8. What it adds up to

| Situation | Best strategy (our data) |
|---|---|
| Memory ≥ 25% of FP16 | **Uniform INT3/INT4.** Matches FP16 and needs no ranking; INT3 is now lossless with real packed bytes through our kernel |
| 12.5%, question known | **Hybrid** (select with the question, store at INT3/INT4). FP16 level on both Llama models; +10 to +23 over SnapKV |
| 12.5%, question unknown | **Hybrid.** +34 to +46 over SnapKV, but still 20 to 30 below FP16 |
| Speed | A **fused kernel is required:** unpacking first is 2 to 40× slower per layer and about 24× slower end to end. With the kernel inside the model, INT4 and INT3 decode 1.9 to 4.1× faster than FP16 at medium and long contexts; with the whole step in a CUDA graph, even batch 1 is faster than FP16 on the 3B models |
| Question unknown, better stand-in | Self-recall helps eviction (+26 to +32 for SnapKV) but stays 12 to 18 points below FP16 at 12.5%; storing at INT4 needs no stand-in |

**Thesis:** *delete only what the memory budget forces you to delete, quantize the rest, and fuse the unpacking into attention.*

**What we claim:**

- a controlled matched-memory study on three models with paired CIs;
- the ranking-signal ablation;
- the deletion-sensitivity finding;
- two replications;
- a profiled, fixed and tuned Triton kernel with an INT3 path, measured end to end inside the model (identical answers to the unpack path; 1.9 to 4.1× FP16 throughput; faster than FP16 at batch 1 with a CUDA graph).

**What we don't claim:** that the hybrid design is new (RDKV and HqeKV published it).

**Stack:** models and the experiment harness are written in PyTorch and Hugging Face Transformers. The custom kernel is written in **Triton**, which compiles to GPU code. The FP16 baseline uses PyTorch's SDPA (CUDA kernels). We wrote no CUDA C++.

**Who did what** (please fill in to match your commits):

| Phase | Suparshwa | Anurag | Bidisha |
|---|---|---|---|
| 1 | | Full-cache baseline harness, laptop and L40S baseline (first commit on `main`) | Qwen/Mistral extension, matched-retention eviction, H2O-style policy, Ada runs (`sbidisha_dev`) |
| 2a | | | |
| 2b | | | |
| 2c | | | |
| 3 | | | |
| 4 | | | |

---

## 9. How to read a results folder

- **`measurements.jsonl`**: one JSON object per line. It holds one result for one prompt × method × stage (needle, perplexity, follow-up, RULER), with the answer, the score and the bytes used relative to FP16.
- **`manifest.json`**: the fingerprint, a hash of the code, config, model commit and data. A rerun with different code refuses to write into the folder, so results from different code never mix.
- **`completion.json`**: which stages finished.
- **`report/`** and **`phase*_report/phase2_overview.md`**: the tables used above, with paired bootstrap 95% CIs. **`phase2_methods.csv`** has one row per method with its memory and scores.
- **`logs/job_<id>.out`**: the SLURM output of each job: setup, progress and any errors.
- To regenerate a report from the raw files, check out the matching tag and run `python scripts/phase2_report.py` (phases 2a to 4) or `python scripts/eviction_report.py` (phase 1). Each phase's `PHASE.md` gives the exact command.
