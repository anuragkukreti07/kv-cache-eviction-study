# When Does KV-Cache Eviction Fail? The Full Project Story

**Team 20, CS3.406 Programming AI Accelerators.** Suparshwa Patil (2025201090), Anurag Kukreti (2025202041), Bidisha Shaw (2022900023)

**Written:** 10 November 2026; updated 30 November 2026 after phase 4. **Covers:** the proposal, Evaluation 1 (phase 1), phases 2a, 2b and 2c, phase 3 (the kernel inside the model; self-recall), and phase 4 (the answers to the Evaluation 2 feedback: an INT3 kernel, a register study, the whole decode step in one CUDA graph, and longer model-generated summaries), plus measured energy per token (section 9.6). Figures are in the `figures/` folder next to this file.

**If you read only one chapter, read chapter 6:** the kernel from first principles to its final form.

This document tells the project as a story, in the order it happened. Each chapter says what we wanted to find out, what we built, how we ran it, what came out, and why that led to the next step. Chapter 1 explains every concept the later chapters rely on (KV cache, eviction, quantization, needle test, perplexity, RULER), so nothing should need outside reading. Chapter 11 is a glossary, and chapter 12 lists every reference, grouped by phase.

---

## Contents

0. [The whole project in one page](#0-the-whole-project-in-one-page)
1. [Background: the concepts everything rests on](#1-background-the-concepts-everything-rests-on)
2. [The proposal and phase 1 (Evaluation 1, 2 Nov)](#2-the-proposal-and-phase-1-evaluation-1-2-nov)
3. [Planning phase 2 (6 Nov): what we set out to prove](#3-planning-phase-2-6-nov-what-we-set-out-to-prove)
4. [Phase 2a (6 to 8 Nov): building and testing the proposal](#4-phase-2a-6-to-8-nov-building-and-testing-the-proposal)
5. [Phase 2b (8 to 9 Nov): fixing what phase 2a exposed](#5-phase-2b-8-to-9-nov-fixing-what-phase-2a-exposed)
6. [The kernel, explained from scratch (v1 → v2 → inside the model → INT3 → CUDA graph)](#6-the-kernel-explained-from-scratch)
7. [Phase 2c (9 to 10 Nov): compressing before the question is known](#7-phase-2c-9-to-10-nov-compressing-before-the-question-is-known)
8. [Phase 3 (10 Nov): the kernel inside the model, and self-recall](#8-phase-3-10-nov-the-kernel-inside-the-model-and-self-recall)
9. [Phase 4 (30 Nov): answering the Evaluation 2 feedback](#9-phase-4-30-nov-answering-the-evaluation-2-feedback)
10. [What it all adds up to](#10-what-it-all-adds-up-to)
11. [Glossary](#11-glossary)
12. [References by phase](#12-references-by-phase)
13. [Appendix: method names, files and commands](#13-appendix-method-names-files-and-commands)

---

## 0. The whole project in one page

**The problem.** A language model stores a *key* and a *value* vector for every token it has read, in every layer. This is the **KV cache**. On long prompts or many users it becomes bigger than the model itself, and every new token re-reads all of it. So the cache decides how much fits on the GPU and how fast tokens come out.

**The usual fix is eviction.** Keep only some tokens (a *budget*, for example 25%) and delete the rest.

**What each phase found:**

| Phase | Dates | Question | Answer |
|---|---|---|---|
| **1** (Evaluation 1) | Oct to 2 Nov | When does eviction fail, and why? | Eviction quietly deletes facts. A hidden code was found only about 20% of the time, while perplexity (the standard quality metric) said nothing had changed. The fact was deleted because it looked unimportant until the moment it was needed. **Proposal:** don't delete, store low-ranked tokens at 2 bits ("soft eviction"), plus a fused GPU kernel to make that fast. |
| **2a** | 6 to 8 Nov | Does mixed precision (FP16, INT4, INT2 tiers) beat simply quantizing everything to the same bit width, at the same memory? | **No.** Uniform INT3 matches full precision at 25% of the memory. Our tiers lost by 3 to 17 points, because pages were ranked by *past* attention, a signal no better than random. Kernel v1 was correct and up to 40× faster than "unpack, then attend", but no faster than plain FP16. |
| **2b** | 8 to 9 Nov | Was the ranking signal the problem? Can selection plus quantization win at tight budgets? | **Yes to both.** Ranking pages with the question (SnapKV-style) fixed the tiers (+4 to +15 points). Hybrids (keep the important tokens, but store them at low precision) reached full-precision accuracy at **12.5% memory** on both Llama models, beating SnapKV by 10 to 23 points. Kernel v2 became up to **2.4× faster than FP16**. |
| **2c** | 9 to 10 Nov | What if the cache must be compressed **before** the question is known? | SnapKV collapses (it loses 35 to 54 points). Our hybrids lose much less and beat SnapKV by **34 to 46 points** at 12.5% memory. Key finding: **the more tokens a method deletes, the more it depends on knowing the question.** Lowering precision is forgiving; deleting is not. |
| **3** | 10 Nov | Do the savings survive in real generation? Can the model's own fact list replace the question? | With the kernel inside the model, answers match the unpack path on 97 to 100% of prompts, INT4 is lossless on all three models, and decode throughput on one L40S is **1.9 to 4.1× higher than FP16** at long contexts, because 4 to 8× more sequences fit. Self-recall helps eviction (+26 to +32) but no stand-in question replaces the real one. |
| **4** | 29 to 30 Nov | The Evaluation 2 feedback: an INT3 kernel, lower register use, a full-decode CUDA graph, and a model-generated summary as the signal | **INT3 kernel:** lossless on all three models at 25% memory, INT4's speed. **Registers:** capping them causes spills and slows the kernel; 2 warps per block is 1.23 to 1.48× faster (per layer **2.4 to 3.4× FP16**); the kernel is instruction-bound, not occupancy-bound. **CUDA graph:** at batch 1, from 1.6× *slower* to **1.4 to 1.7× faster** than FP16 (3B models). **Summaries:** a short one helps when it can name the fact; longer ones mostly copy the answer; none closes the gap to FP16. **Energy (measured):** 1.03 to 1.5× less energy per token than FP16 at the same batch (Llama-8B at batch 1 is a tie, within 4%), and **1.1 to 2.3× more tokens per joule** at each format's best batch, the largest gains at 16K where FP16 runs out of memory first. |

**The thesis that ties it together:** *delete only what the memory budget forces you to delete, quantize the rest, and fuse the unpacking into attention.*

**What we can and cannot claim.** Our hybrid design (evict some tokens, store the rest at low precision) was published in 2026 by other groups (RDKV, HqeKV), so we don't claim to have invented it. Our contribution is the controlled study that explains *why* it works: the ranking-signal ablation, matched-memory comparisons on three models with confidence intervals, the query-agnostic stress test, two paper replications, and a profiled, fixed GPU kernel.

---

## 1. Background: the concepts everything rests on

### 1.1 How a language model generates text, and what the KV cache is

A transformer language model reads a prompt and then writes one token at a time. A *token* is a piece of a word, roughly ¾ of an English word on average.

Inside each layer, **attention** lets the current token look back at every earlier token. For each token, the layer computes three vectors:
- a **query** (q): "what am I looking for?";
- a **key** (k): "what do I contain?";
- a **value** (v): "what do I pass on if someone looks at me?".

The current token's query is compared (dot product) with every earlier token's key. The scores go through a **softmax**, which turns them into weights that sum to 1. The output is the weighted average of the earlier tokens' values.

Generation has two phases:
- **Prefill:** the whole prompt is read at once (or in chunks). Every prompt token's key and value are computed and stored.
- **Decode:** one new token per step. Its query attends to *all* stored keys and values, and then its own key and value are added to the store.

That store is the **KV cache**. Without it, every decode step would recompute keys and values for the entire prompt.

**How big is it?**

```
cache bytes = 2 (K and V) × layers × KV heads × head dimension × tokens × batch × bytes per value
```

| Model | Layers | KV heads | Head dim | Cache per token (FP16) |
|---|---|---|---|---|
| Llama-3.2-3B | 28 | 8 | 128 | 2 × 28 × 8 × 128 × 2 B = **112 KiB** |
| Qwen2.5-3B | 36 | 2 | 128 | **36 KiB** |
| Llama-3.1-8B | 32 | 8 | 128 | **128 KiB** |

For 8 users at 16K tokens each, Llama-3.2-3B's cache is 8 × 16,384 × 112 KiB = **14 GiB**, more than twice the model's own 6 GiB of weights.

*KV heads vs query heads:* modern models use **grouped-query attention (GQA)**: several query heads share one KV head. Llama-3.2-3B has 24 query heads but only 8 KV heads (3 per KV head); Qwen2.5-3B has 16 query heads and 2 KV heads (8 per KV head). That makes the cache smaller.

### 1.2 Why the cache decides speed: decode is memory-bound

In decode, each step does very little arithmetic per byte it reads. One query vector is dotted with every cached key, and that's it. The GPU spends most of its time waiting for bytes to arrive from memory, not computing. A computation like this is called **memory-bound**.

So, to a good approximation:

```
time per token ≈ (bytes of weights + bytes of KV cache) ÷ memory bandwidth
```

The L40S GPU we use has a peak memory bandwidth of **745 GB/s** (also called DRAM bandwidth; DRAM is the GPU's main memory). Fewer bytes in the cache means faster tokens, *if* the code that reads them is efficient. This one sentence is why a KV-cache project belongs in an accelerators course.

### 1.3 Eviction: keep a budget, delete the rest

**Eviction** bounds the cache by deleting entries judged unimportant. The **budget** is the share of tokens kept (for example 25%, which is also 25% of the memory). Policies differ only in *which* tokens they keep:

| Policy | What it keeps | When it decides | Source |
|---|---|---|---|
| **Recent window** | The newest B tokens | After every chunk | Simplest baseline |
| **Sink + window** | The first 4 tokens ("attention sinks") plus the newest | After every chunk | StreamingLLM (Xiao et al., ICLR 2024) |
| **H2O-style** | Tokens that have received the most attention so far (cumulative score) plus recent ones | After every chunk | H2O (Zhang et al., NeurIPS 2023) |
| **SnapKV-style** | What the last ~32 prompt tokens (usually the question) attend to most, per KV head, smoothed over neighbours | **Once, after the whole prompt**, including the question | SnapKV (Li et al., NeurIPS 2024) |
| **K-norm** | Tokens whose keys have a *small* L2 norm (no attention scores needed) | After every chunk | Devoto et al., EMNLP 2024 |
| **Random** | A random subset (a control any real policy must beat) | After every chunk | Control |
| **Expected Attention** | Tokens future queries are statistically expected to attend to (no question needed) | Once | Devoto et al., 2025 (in kvpress) |

Two ideas matter throughout:
- **Attention sinks.** Models put a lot of attention on the first few tokens even when they carry no meaning; those tokens act as a "sink" for spare attention. Delete them and the output breaks.
- **Question-aware vs question-agnostic.** SnapKV waits until it has read the question, then keeps what the question looks at. That's very effective, but the compressed cache is then tailored to one question. A **question-agnostic** (query-agnostic) method must compress before knowing the question, so one cache can serve any later question. Phase 2c is about this difference.

### 1.4 Quantization: keep every token, but in fewer bits

Instead of deleting tokens, you can store them with fewer bits. **FP16** uses 16 bits per number. **INT8, INT4, INT3 and INT2** use 8, 4, 3 and 2 bits.

**How a group of numbers is rounded to b bits:** take the group's minimum and maximum, divide that range into 2^b − 1 equal steps, and store each number as the index of its nearest level. Keep the step size (the *scale*) and the minimum (the *zero point*) in FP16 so the values can be reconstructed. INT2 has only 4 levels, so it's coarse.

Worked INT2 example (from our Evaluation 1 deck): the values 0.12, −0.53, 0.98, 0.40 have min −0.53 and max 0.98. The step is 1.51 / 3 ≈ 0.50, giving levels −0.53, −0.03, 0.48, 0.98. The values are stored as 01, 00, 11, 10, and read back as −0.03, −0.53, 0.98, 0.48: close, but not exact.

**The layout we use is KIVI's** (Liu et al., ICML 2024):
- **Keys are quantized per channel:** each of the 128 dimensions gets its own scale over a group of 32 tokens. Keys have a few "outlier" channels with much larger values, and per-channel scales keep those from ruining everything else.
- **Values are quantized per token:** each token gets one scale per group of 32 channels.

**Memory cost relative to FP16, including the scale and zero point** (one 16-bit scale and one 16-bit minimum per 32 values = 1 extra bit per value):

```
cost(b) = (b + 1) / 16
INT8 = 0.5625   INT4 = 0.3125   INT3 = 0.25   INT2 = 0.1875
```

So INT2 still costs about 19% of FP16, and **any budget below about 19% forces deletion**, even for a quantization method.

**Simulated vs real quantization.** In our accuracy experiments, values are rounded exactly as the packed format would round them, but kept in FP16 in memory. Accuracy is therefore real, but memory is *counted from bit widths*, not measured. The kernel benchmarks (chapter 6) use real packed bytes.

**Mixed precision / tiers.** A *tiered* cache stores different tokens at different precisions: important pages at FP16, others at INT4, the rest at INT2. A *page* is a block of 32 consecutive tokens. "Uniform" means every page gets the same bit width.

### 1.5 How we measure quality

**Needle-in-a-haystack.** A specific fact (for example "the vault code is 9402") is hidden in long filler text at one of five depths: 0% (start), 25%, 50%, 75% or 100% (just before the question). The model is asked for it. *Did one specific fact survive?* Strict scoring: the answer must contain exactly the code.

**Perplexity (on WikiText-2).** Run the model over ordinary Wikipedia text (the WikiText-2 dataset, Merity et al. 2016) and measure how "surprised" it is by each next token: `perplexity = exp(average negative log-likelihood)`. Lower is better. We report the **ratio** to the full cache (1.00 = no change). Perplexity averages over all tokens, and most tokens are predictable from nearby text, so **perplexity can look perfect even when old facts are gone**. That was the first finding of phase 1.

**RULER.** RULER (Hsieh et al., NVIDIA, COLM 2024) is a standard long-context benchmark made of 13 synthetic tasks. We use the version packaged by NVIDIA's kvpress library (dataset `simonjegou/ruler`, 500 prompts per task, at 4K, 8K and 16K tokens):

| Task | What the model must do |
|---|---|
| `niah_single_1/2/3` | Find one hidden key's value (the haystack is repeated text, essays, or UUIDs; the value is a number or a UUID) |
| `niah_multikey_1/2/3` | Find one key's value among many similar distractor keys |
| `niah_multivalue` | One key has several values; return all of them |
| `niah_multiquery` | Several keys are asked at once; return all their values |
| `vt` (variable tracking) | Follow a chain of assignments (X1 = 12345, X2 = X1, X3 = X2…) and list every variable holding a given value |
| `cwe` (common words extraction) | List the 10 most frequent words in a long list |
| `fwe` (frequent words extraction) | List the 3 most frequent coded words |
| `qa_1`, `qa_2` | Answer a question about one real document hidden among distractor documents (SQuAD-based; HotpotQA-based, multi-hop) |

Scoring follows kvpress: for most tasks, the share of required answers that appear in the output (0 to 100); for QA, 100 if any accepted answer appears. A method's **RULER score** is the average over tasks (and over 4K and 16K contexts in our runs).

**Why we added RULER in phase 2:** the needle test turned out to be *saturated*. Almost every quantization method scored 94 to 99%, so it couldn't tell methods apart. RULER has harder tasks (multi-key, multi-hop, aggregation) and spreads methods out.

**Follow-up question test** (inspired by SCBench, Li et al. 2024): two facts are hidden. After the model answers the first question with the compressed cache, a second question asks about the *other* fact. This checks whether a question-aware method threw away what a later question needs.

### 1.6 Matched memory, pairing and confidence intervals

- **Matched memory.** Methods are only compared at the same KV-cache bytes. More memory almost always means better accuracy, so any other comparison is unfair.
- **Measured bytes.** For quantized and tiered caches we report the *measured* byte ratio: sinks, the full-precision recent window and every page's bit width included. That's why some methods show 0.257 instead of a round 0.25.
- **Paired comparisons.** All methods see exactly the same prompts (same seed, same RULER rows), so we compare them prompt by prompt.
- **95% confidence intervals** come from a **paired bootstrap**: resample the per-prompt differences 2,000 times and take the middle 95% of the averages. If the interval excludes 0, the difference is statistically significant. For example, "+10.4 [+6.9, +14.3]" means the method scored 10.4 points higher on average, and we're 95% confident the true gain is between 6.9 and 14.3.

---

## 2. The proposal and phase 1 (Evaluation 1, 2 Nov)

### 2.1 The original proposal

The project began as **"When Does KV-Cache Eviction Fail? Characterizing Eviction Policies for Long-Context Inference, from Text to Multimodal Models."** Its framing: many eviction policies exist and papers report their accuracy at fixed budgets, but less is known about **when** and **why** eviction fails, and whether its savings survive on a real GPU.

Four research questions:

| | Question |
|---|---|
| **RQ1** | Where does eviction fail? How does quality depend on the budget, the position of key information and the task? |
| **RQ2** | Why does it fail? Was the needed token evicted? |
| **RQ3** | Do the theoretical memory and latency savings survive on a real GPU, given prefill peaks, cache-copy costs and scoring cost? |
| **RQ4** | Do text-designed policies transfer to image tokens? (Multimodal extension, later dropped to focus on text and the kernel.) |

Planned policies: random (control), sink + window, H2O, SnapKV, K-norm. Planned studies included a failure map (fact depth × budget × policy × length), checking whether perplexity hides damage, failure tracing (was the answer token evicted?), prefill peak memory, and the cost of eviction itself. Planned roles: Bidisha on eviction policies and chunked prefill; Suparshwa on the multimodal pipeline; Anurag on the evaluation harness, failure tracing and profiling.

### 2.2 What phase 1 measured

Four runs fed the Evaluation 1 deck:

| Run | GPU | Model | Used for |
|---|---|---|---|
| A | RTX 5060 laptop (8 GB) | Llama-3.2-1B | Development only |
| B | **L40S (48 GB)**, Turing cluster | Llama-3.2-3B | Speed, memory and out-of-memory limits: the systems baseline |
| C | GTX 1080 Ti, Ada cluster | Qwen2.5-3B | First eviction grid (3 policies × 4 budgets × 1K/2K/4K; 3,900 needle runs) |
| D | RTX 2080 Ti, Ada cluster | Qwen2.5-3B | Rerun of C at 4K, plus soft eviction, quantization, SnapKV and an attention trace (300 prompts per method) |

**The reference system:** unmodified Hugging Face Transformers 5.19 with PyTorch 2.11 and SDPA attention, full cache, greedy decoding (always pick the most likely token, so runs are deterministic). Every eviction policy was compared with a full-cache run through the **same** code path, with the prompt read in 256-token chunks so policies could evict between chunks. Any difference therefore comes from eviction itself.

### 2.3 Phase 1 findings

**1. The baseline: past 16K tokens in flight, the cache sets the speed** (Llama-3.2-3B, L40S).
- Decode stays flat at **19 ms/token** up to 16K tokens in flight (context × batch), then grows to **27.5 ms at 32K, 45.4 ms at 64K and 80.3 ms at 128K**. Each doubling of the cache nearly doubles the step time.
- The effective bandwidth in that region was about **215 GB/s, only 29% of the L40S's 745 GB/s**.
- Nsight profiling showed why: copying and concatenating the cache took **58% of decode GPU time** at 16K × 8. Hugging Face re-copies the whole cache on every step.
- Out-of-memory came from the **prefill peak**: temporary buffers during prefill reach about 1.65× the cache size. Eviction after prefill can't move that limit.

**2. Perplexity says nothing is lost; retrieval says otherwise** (Qwen2.5-3B, 4K, 100 prompts per method):

| Method | Perplexity ratio | Needle found |
|---|---|---|
| Full cache | 1.00 | 100% |
| Recent 50% | 1.95 | 4% |
| Sink + window 50% | 1.34 | 40% |
| **H2O 50%** | **1.00** | **22%** |
| H2O 25% | 1.02 | 20% |

H2O at 50% looks free by perplexity but loses the fact in almost 4 of 5 prompts.

**3. Only the fact next to the question survives.** By needle depth, every eviction policy found the code almost only at the 100% depth (right before the question, inside the recent window every policy keeps). With 5 equally weighted depths, that gives about **20%** at every budget from 50% down to 5%. The number is set by the test layout, not the budget.

**4. When the fact is gone, the model usually invents an answer** (Qwen, 300 prompts per method). Sink + window at 25%: 20% correct, **72% confidently wrong numbers**. In run C, **95% of failures (2,773 of 2,913) had the code's tokens deleted**. Failures came from deletion, not from misreading. (Later L40S runs showed Llama mostly says "not found" instead of inventing; Qwen invents.)

**5. Why the fact is deleted: it looks unimportant until the answer is written.** In an attention trace with the full cache (20 prompts, Qwen), the code received **0.1 to 0.3×** an average token's attention while later filler was read, **about 2.4×** when the question arrived, and **43 to 68×** only while the answer digits were being written. By the time the question arrives, 77 to 91% of tokens outrank the code in H2O's cumulative score, so H2O deletes **91 to 97%** of the code's tokens in all 36 layers before they're needed. SnapKV succeeds because it ranks *after* the question.

**6. The fix we proposed: "soft eviction."** Keep the same ranking, but instead of deleting low-ranked tokens, store them at **INT2**. At matched memory (Qwen, 4K, 300 prompts per bar):

| Pair | Hard eviction (delete) | Soft eviction (INT2) | Memory |
|---|---|---|---|
| H2O | 24% found, 54% made up | **96%** found, 3% made up | 50% / 50% |
| H2O | 20% found, 23% made up | **94%** found, 5% made up | 25% / 27% |
| Sink + window | 20% found, 72% made up | **96%** found, 4% made up | 25% / 27% |

Controls: hard H2O with the same 8-token windows reached only 29 to 37%, and random selection did worse than H2O. So the INT2 copy is what helped.

*Where these numbers come from:* this table is run D, a teammate's run on an RTX 2080 Ti (Qwen2.5-3B, 4K only); its code and raw outputs are not in our repository. Our own phase 2a run on the L40S measured the same idea again (method `t16_10_i2`: H2O-style ranking, top 10% of pages FP16, the rest INT2, nothing deleted, 27.5% memory), on two models at 4K, 16K and 30K tokens with 90 prompts each. It found the needle in **97% (Llama-3B) and 96% (Qwen-3B)** of prompts, against **38% and 20%** for H2O at 25%. The Evaluation 2 deck uses these L40S numbers.

**Honest boundaries we already stated at Evaluation 1:** uniform INT4 for the whole cache (31% memory) also found 100%, and uniform INT2 (19%) found 86%. So soft eviction's advantage over plain quantization, if any, would lie below about 30% memory. SnapKV found 100% even at a 5% budget, because it decides after the question. And all quantization was simulated.

**7. The systems problem and the kernel proposal.** A mixed FP16 + INT2 cache is *slower* if you unpack it to FP16 before attention. The unpacked copy is written and read again, about 2.2× the bytes of plain FP16. The QEvict paper measured exactly this: Llama-3.1-8B at batch 32 took **59.7 ms/token with a full FP16 cache, and 146.4 ms (2.4× slower) with its tiered cache unpacked first**. We proposed a **fused Triton decode-attention kernel** that unpacks the low-bit values inside attention, in registers, so only the small packed bytes cross memory. We also presented a 6-step ablation plan to measure it (reference → naive unpack → our FP16 kernel → fused uniform INT2 → two-pool FP16 + INT2 → memory-access optimizations).

**8. Extra L40S grid (1 to 2 Nov, kept as Q&A backup).** Six policies × 4 budgets × contexts from 1K to 30K, on both 3B models (7,500 needle prompts for Llama). It reproduced the phase-1 numbers exactly on a different GPU (for example, Qwen sink + window 50% perplexity ratio 1.34 and recent 50% 1.95), confirmed the collapse from 1K to 30K, and showed that **SnapKV doesn't save peak memory**: it holds the whole prompt until the question, so at 30K × 8 it ran out of memory along with the full cache.

### 2.4 Evaluation 1 in one sentence

*Eviction loses facts because they look unimportant until they're needed; perplexity hides this; keeping the would-be-deleted tokens at 2 bits recovers them at the same memory; and making that fast needs a fused kernel.*

---

## 3. Planning phase 2 (6 Nov): what we set out to prove

### 3.1 The direction

After Evaluation 1 we chose to:
1. Generalize soft eviction into **tiers**: FP16, INT4 and INT2 pages assigned by importance.
2. **Prove it beats uniform quantization at matched memory.** This was the obvious objection from Evaluation 1, since uniform INT4 already found 100% of needles.
3. Build the **fused kernel** and measure it against the "convert back, then attend" path.
4. **Replicate published numbers**, so our harness is trustworthy.
5. Use a harder benchmark (RULER) and a larger model (8B).

### 3.2 What the literature said at the time (6 Nov survey)

| Work | What it does | Why it mattered to us |
|---|---|---|
| **KIVI** (ICML 2024) | 2-bit KV quantization: keys per channel, values per token, recent tokens kept in FP16; fused kernels | Our quantization layout and the "uniform" baseline family |
| **QEvict** (2026) | FP16 / INT2 / evicted tiers | Closest to our plan; measured the 2.4× slowdown of unpacking first, without a fused kernel |
| **MiKV** (2024) | Important tokens at high precision, others at low precision instead of evicted | Mixed precision by importance; supports our direction |
| **ZipCache** (2024) | Saliency-based mixed-precision KV quantization | Another tiered baseline in the literature |
| **More Tokens, Lower Precision** (EMNLP Findings 2025) | Keeping 4× more tokens at 4 bits beats keeping fewer tokens at FP16, at the same memory | Our replication target R2; supports "quantize instead of delete" |
| **Expected Attention** (2025) | Question-agnostic eviction that predicts future attention | Strongest question-agnostic eviction baseline; replication target R1 |
| **SnapKV**, **H2O**, **StreamingLLM** | The eviction baselines | Already in our harness |
| **kvpress** (NVIDIA) | A library of eviction methods ("presses") and a RULER evaluation | Lets us run strong baselines and replicate published numbers |
| **SCBench** (2024) | Shows question-aware compression fails on follow-up questions | Inspired our follow-up test |
| **Hugging Face quantized cache** | INT4/INT2 cache that unpacks on every step | A real-world "naive path" to measure (R4) |
| Flash-Decoding / FlashAttention-2 | Split-K decode attention with an exact merge | The kernel design we build on |

### 3.3 The design we committed to

**Three families compared at matched bytes:**

| Family | Methods | Memory vs FP16 |
|---|---|---|
| Eviction | sink + window, H2O-style, SnapKV-style at 50 / 31 / 25 / 19 / 12.5% kept | = kept fraction |
| Uniform quantization | INT8, INT4, INT3, INT2 for every page (KIVI layout; 4 sink tokens and the newest 32 tokens stay FP16); INT2 plus deletion for 12.5% | 0.56 / 0.31 / 0.25 / 0.19 / 0.125 |
| **Tiered (ours)** | For example `t16_5_4_20_i2`: top 5% of pages FP16, next 20% INT4, rest INT2. Optionally delete the lowest pages to reach 19% or 12.5% (`_cap19`, `_cap125`) | 0.125 to 0.51 |

**How tiers were assigned (phase 2a):** after every new 32-token page, pages were ranked **per KV head** by a signal, and tier slots filled from the top. A page only ever moves *down* in precision (once rounded, the detail is gone). The default signal was **accumulated attention** from the last ≤32 queries of every chunk and every decode step (H2O-like). Three control signals: **key norm**, **recency** and **random**.

**Benchmarks:** needle at 4K, 16K and 30K tokens; RULER at 4K and 16K (13 tasks); perplexity on WikiText-2 at 4K to 32K; the follow-up question test.

**Models:** Llama-3.2-3B-Instruct and Qwen2.5-3B-Instruct (main), Llama-3.1-8B-Instruct (does it hold at 8B?), Qwen3-8B and Llama-3-8B (replications).

**Replications:**
- **R1:** Expected Attention vs SnapKV on Qwen3-8B, RULER 4K, 50% removed (published 94.7 vs 55.7).
- **R2:** More Tokens, Lower Precision on Llama-3-8B, RULER 8K: 2,048 tokens at 4 bits vs 512 tokens at FP16, the same memory (published 82.2 vs 67.5).
- **R4:** Hugging Face's quantized cache vs FP16, end-to-end decode time.

### 3.4 The infrastructure

- **Hardware:** the course reservation `cs3406` on **node13** of IIIT's Turing cluster, which has 4 L40S GPUs shared by all teams (the account is capped at 4 GPUs in total).
- **Jobs:** SLURM, 6 hours maximum per job, so long runs are **chains** of jobs (`sbatch --dependency=afterany`: each starts when the previous one ends, whether or not it succeeded).
- **Storage:** the shared home folder was 99% full (about 700 MB free), so environments, model weights and raw results live on node13's local `/scratch`. After every step a compressed bundle is copied to the home folder for download.
- **Launcher:** `turing_run.ps1` on Windows uploads the code, submits the chain, waits, and downloads after each job. It uses an SSH key, never a password.
- **Resumability:** every result row is saved immediately; a rerun skips finished cases. Each results folder is **fingerprinted** with a hash of the code, configuration, model and data. Changed code refuses to resume into an old folder, so results from different code never mix.
- **Priority order:** steps are ordered most-important-first, so a short chain still leaves usable results.

---

## 4. Phase 2a (6 to 8 Nov): building and testing the proposal

### 4.1 What we built

| Module | What it does |
|---|---|
| `kvstudy/quant.py` | Quantize, dequantize and "fake-quantize" (round, then store in FP16) keys and values in the KIVI layout; pack and unpack low-bit codes into bytes; the byte-cost formula `(b+1)/16` |
| `kvstudy/tiered.py` | The uniform and tiered caches: sinks + 32-token pages + an FP16 recent window; per-head page ranking; tier assignment; optional page deletion to a byte cap; byte accounting |
| `kvstudy/eviction.py`, `perhead.py`, `h2o.py` | The eviction caches (sink + window, H2O-style, SnapKV-style, K-norm, random) |
| `kvstudy/followup.py` | The follow-up question test |
| `kvstudy/workloads/ruler.py` | RULER loading, prompts and kvpress-compatible scoring |
| `kvstudy/kernels/tiered_attn.py` | The fused Triton kernel v1, the naive path ("unpack to FP16, then SDPA") and an FP32 reference (chapter 6) |
| `scripts/run_eviction.py` | The experiment runner: needle, perplexity, follow-up and RULER stages; resumable; fingerprinted |
| `scripts/kernel_bench.py` | Kernel correctness and timing: fused vs naive vs FP16 SDPA |
| `scripts/kvpress_bench.py` | RULER with kvpress presses: replications R1/R2 and strong baselines (in its own environment, because kvpress needs an older transformers version) |
| `scripts/hf_quant_latency.py` | End-to-end decode time of Hugging Face's quantized cache (R4) |
| `scripts/phase2_report.py` | Tables, matched-memory summaries and charts |
| `turing/job_phase2.sh`, `turing_run.ps1` | The cluster job (setup, then steps in priority order) and the Windows launcher |

Before anything ran on the GPU, CPU tests checked that an all-FP16 tiered cache gives exactly the same outputs as the normal cache, that byte counts and tier shares are right, and that the kernel matches the reference in Triton's CPU interpreter.

### 4.2 How it ran, including what went wrong

- **6 Nov, night:** five 6-hour jobs submitted. They waited because other teams held all 4 course GPUs (`AssocGrpGRES`: the account's GPU limit was full).
- **7 Nov, 02:30 to 03:15: first chain wasted.** A GPU freed up. Setup, the kernel benchmark, the Hugging Face latency test and Nsight all succeeded, but **every RULER step crashed** with `Couldn't find cache for simonjegou/ruler`. The job switches to offline mode after setup, and the `datasets` library can't find a dataset loaded with `data_dir` in its cache when offline. Jobs 2 to 5 each died within a minute.
- **Fix:** export RULER to local Parquet files while the node is still online, read from those, and fall back to the cache files directly. The same fix also made the launcher tolerate `tar: file changed as we read it`.
- **7 Nov 08:30 to 8 Nov 13:00: the real run.** All five jobs completed: both 3B grids in full (3,640 RULER results, 3,150 needle results, 320 follow-up and 210 perplexity results per model), R1, R2, the kernel benchmark and Nsight.
- **What still failed:** the kvpress baselines on the 3B models and the Llama-8B grid. The models had been downloaded pinned to a specific commit, and these steps asked for the "latest" version, which can't be resolved offline. Fixed in phase 2b.

### 4.3 Results: accuracy at matched memory

**RULER** (average of 4K and 16K, 260 prompts per method; FP16 = 86.7 on Llama-3B, 87.1 on Qwen-3B):

| Memory | Uniform | Tiered (ours, past-attention ranking) | Eviction |
|---|---|---|---|
| 31% | INT4: **86.4 / 86.7** | `t16_10_4_30_i2`: 84.9 / 72.1 | — |
| 25% | INT3: **87.1 / 85.8** | `t16_5_4_20_i2`: 84.0 / 68.7 | SnapKV 82.6 / 65.7; H2O 38.4 / 33.2; sink + window 30.3 / 32.5 |
| 19% | INT2: **82.3 / 66.6** | `t16_5_i2_cap19`: 66.8 / 51.0 | — |
| 12.5% | INT2 + deletion: 56.5 / 44.9 | `t16_5_i2_cap125`: 52.3 / 40.0 | **SnapKV 75.2 / 58.5**; H2O 27.0 / 23.5 |

(Llama-3B / Qwen-3B.)

![Phase 2a: RULER score vs memory for eviction, uniform quantization and tiers](figures/fig_2a_accuracy_vs_memory.png)

**Paired differences with 95% confidence intervals:**

| Comparison (same memory) | Llama-3B | Qwen-3B |
|---|---|---|
| INT3 − tiered, 25% | +3.0 [+0.6, +5.4] | **+17.1** [+12.2, +21.8] |
| INT4 − tiered, 31% | +1.5 [−1.1, +4.0] (not significant) | **+14.6** [+10.3, +19.5] |
| INT2 − tiered with deletion, 19% | **+15.4** [+10.1, +20.9] | **+15.6** [+10.1, +20.9] |
| SnapKV − INT2 with deletion, 12.5% | **+18.7** [+13.0, +24.2] | **+13.6** [+7.9, +19.8] |
| INT3 − SnapKV, 25% | +4.5 [+1.7, +7.5] | **+20.1** [+15.0, +25.2] |
| FP16 − INT3 | −0.3 [−2.0, +1.2] (not significant) | +1.3 [−0.7, +3.7] (not significant) |
| Tiered (26%) − INT2 (19%) | +1.8 [−1.3, +4.8] (not significant) | +2.1 [−1.9, +5.9] (not significant) |

**What the numbers say:**
1. **Uniform INT3 matches full precision at 25% of the memory** on both models. INT4 matches it too.
2. **Our tiers lost to uniform at the same memory.** To afford a few FP16 pages, the tiered mix pushes 40 to 75% of pages down to INT2, and INT2 is where accuracy breaks (Qwen loses 20 points at uniform INT2, and both models lose most at 16K). The extra memory spent on FP16/INT4 pages bought only about **+2 points over plain INT2** (not significant), while spending the same extra memory to lift *every* token from INT2 to INT3 bought **+4.8 (Llama) and +19 (Qwen)**.
3. **At 12.5% (below INT2's cost), question-aware SnapKV wins.** Deleting pages ranked by past attention (our `cap125` methods) loses to deleting tokens chosen by the question.
4. **H2O and sink + window fail at every budget**, as in phase 1.
5. **Qwen is much more sensitive to INT2 than Llama** (66.6 vs 82.3 at uniform INT2), so its gaps are larger.

**The needle test was saturated:** 94 to 99% for almost every quantization method, so it couldn't separate methods. This is why RULER became the main metric.

**The ranking-signal ablation** (needle found, `t16_5_4_20_i2` mix at 26% memory; then the 19% version with deletion):

| Signal | Llama, no deletion | Qwen, no deletion | Llama, 19% with deletion | Qwen, 19% with deletion |
|---|---|---|---|---|
| Past attention (default) | 96% | 94% | **69%** | 72% |
| Key norm | 100% | 89% | 79% | 74% |
| Recency | 97% | 92% | 80% | 72% |
| **Random** | 100% | 94% | 80% | 77% |

**Past-attention ranking was no better than random**, and with deletion it was *worse* than random on Llama. That's the phase-1 lesson again: past attention doesn't know what the question will need.

**Perplexity** again hid problems. H2O at 25% scored a perplexity ratio of 1.00 to 1.02 while scoring 33 to 38 on RULER. Tiered mixes without deletion stayed at 1.01 to 1.04; deletion hurt Qwen badly (2.1 to 2.3 at 4K).

**Follow-up test:** most methods scored 84 to 100% on the second question. Only sink + window and H2O failed (0 to 25%). The test turned out to be too easy to separate the better methods.

### 4.4 Results: replications

| | Ours | Published | Verdict |
|---|---|---|---|
| R1: Qwen3-8B, RULER 4K, no compression | 95.4 | — | Reference |
| R1: Expected Attention, 50% removed | **94.9** | 94.7 | Matches within 0.2 |
| R1: SnapKV (question-agnostic), 50% removed | **57.5** | 55.7 | Matches within 1.8 |
| R2: Llama-3-8B, RULER 8K, no compression | 91.4 | — | Reference |
| R2: 2,048 tokens at 4 bits (6.25% memory) | **77.1** | 82.2 | Same direction |
| R2: 512 tokens at FP16 (6.25% memory) | **56.3** | 67.5 | Same direction |
| R2: gap (4-bit minus FP16) | **+20.8** | +14.7 | Gap reproduced; our absolute scores are 5 to 11 lower |

R1 reproduces the Expected Attention paper's headline. R2 reproduces "more tokens at lower precision beats fewer tokens at full precision". Likely reasons our R2 numbers are lower: 30 prompts per task instead of the full set, and quanto's quantization settings (groups of 64).

**Other R1 results:** CriticalKV 91.8, K-norm 69.3, StreamingLLM 60.8 at 50% removed; Expected Attention 87.0 and SnapKV 33.0 at 75% removed.

### 4.5 Results: Hugging Face's quantized cache (R4)

End-to-end decode time per token (`quanto` backend, which unpacks the whole cache on every step):

| Model | Context | Batch | FP16 | INT4 | INT2 |
|---|---|---|---|---|---|
| Llama-3.2-3B | 4K | 8 | 27.7 ms | 44.9 ms | 43.6 ms |
| Llama-3.2-3B | 16K | 8 | 80.7 ms | 181.4 ms | 177.7 ms |
| Llama-3.1-8B | 4K | 16 | 63.5 ms | 119.3 ms | 117.5 ms |
| Llama-3.1-8B | 16K | 8 | out of memory | out of memory | **213.9 ms** |

The quantized cache is **1.3 to 2.2× slower** than FP16, which is the unpacking penalty the kernel is meant to remove. But it **fits** where FP16 runs out of memory (8B at 16K × 8). So quantization buys capacity, and only a fused kernel turns it into speed.

### 4.6 Results: kernel v1

(Chapter 6 explains how the kernel works.) One attention layer, one decode step, L40S, 3 model shapes × 4K to 128K tokens × batch 1 and 8 × 9 precision mixes:

| Precision mix | Bytes vs FP16 | Speed-up vs unpack-then-attend | Speed-up vs FP16 SDPA | % of 745 GB/s |
|---|---|---|---|---|
| FP16 | 1.00 | 1.9× | 0.61× | 55% |
| INT8 | 0.56 | 7.8× | 0.62× | 32% |
| INT4 | 0.31 | 14.9× | 0.68× | 20% |
| INT2 | 0.19 | 14.9× | 0.68× | 12% |
| Tier mix 5% FP16 + 20% INT4 + 75% INT2 | 0.26 | 12.9× | 0.57× | 14% |

(Geometric means over all shapes.)

- **Correct on every mix.**
- **2.6 to 40× faster than unpack-then-attend**, and the gap grows with context (39.8× at 131K tokens, batch 8).
- **But about the same speed as FP16 attention (0.9 to 1.24× at long contexts), not faster**, even though it reads 3 to 5× fewer bytes.

**Nsight Compute explained why** (Llama-3B shape, 32K tokens, batch 8):

| | FP16 pages | INT2 pages |
|---|---|---|
| DRAM throughput | **84%** (memory-bound, as it should be) | **9%** |
| L1 / load pipeline busy ("Mem Busy") | 15% | **68%** |
| Registers per thread | 64 | 144 |
| Occupancy (active warps vs maximum) | 33% | 20% |

For low-bit pages the kernel was limited by **load instructions**, not by memory bandwidth: it loaded each packed byte once per channel it contained (so the same byte several times), and loaded value scales per element. In tier mixes, the small FP16 and INT4 pools launched only 0.1 to 0.3 waves of thread blocks, leaving most of the GPU idle. There was also a fixed **~0.26 ms floor** from Python and launch overhead at small sizes.

### 4.7 The shortcomings that led to phase 2b

1. **The ranking signal.** Past attention was no better than random, so the "important" FP16 pages weren't the important ones.
2. **The INT2 floor.** Tiers paid for a few FP16 pages by pushing most pages to INT2, where accuracy breaks. Uniform INT3 avoids INT2 entirely.
3. **Deletion ranked by past attention** lost to SnapKV's question-aware selection at 12.5%.
4. **The kernel** was load-instruction-bound and left small pools underfilled, so fewer bytes didn't mean faster.
5. **Missing pieces:** the kvpress baselines on our 3B models and the Llama-8B grid.

**The phase 2a conclusion:** *at moderate budgets, quantize every token evenly. At tight budgets, select with the question. Spending precision on a few "important" pages doesn't pay when importance comes from past attention.*

---

## 5. Phase 2b (8 to 9 Nov): fixing what phase 2a exposed

### 5.1 The questions

1. **Was the ranking signal the problem?** If pages were ranked *using the question*, would tiers stop losing?
2. **Can "select, then quantize" win at tight budgets?** SnapKV picks the right tokens but stores them at FP16; quantization keeps everything but can't go below INT2's 19%. Combining them should beat both at 12.5% and below.
3. **Can the kernel turn fewer bytes into speed?**
4. **Do the results hold at 8B, and against strong published baselines on our models?**

### 5.2 What changed

**1. A question-aware ranking signal (`signal: snapkv`).** Nothing is quantized while the prompt is being read. When the prompt ends (after the question), the last 32 query vectors (the question) score every cached token the way SnapKV does: softmax attention from those queries, summed over them, averaged over the query heads that share a KV head, then smoothed with a 1-D average over 5 neighbouring tokens. A page's score is the **maximum** over its 32 tokens, so a page containing a short fact (a code spans only a few tokens) still ranks high. The tier plan then runs **once**, per KV head. Pages formed later (during decoding) stay FP16.

**2. Per-head page deletion.** Phase 2a deleted the same pages in every head (ranked by the average over heads). Now **each KV head keeps its own best pages**, as SnapKV keeps its own tokens per head. Every head keeps the same *number* of pages, so the attention mask stays simple.

**3. "Select, then quantize" hybrids (`sq…`).** SnapKV keeps a fraction of tokens per KV head (chosen with the question), and the kept tokens older than the 32-token observation window are rounded to INT2/3/4 in the KIVI layout. Each token is rounded **once**: a flag follows it, so later re-selections (perplexity, follow-up) never round it twice.

**4. The methods tested** (23 on RULER for each 3B model; full name key in chapter 13):

| Family | Methods | Memory |
|---|---|---|
| Anchors (re-run) | FP16, INT4, INT3, INT2, the phase-2a tier mix `t16_5_4_20_i2`, SnapKV at 25%, 12.5% and 6.25% | 1.0 down to 0.0625 |
| **Question-aware tiers** (no deletion) | `q16_5_4_20_i2` (phase-2a mix, re-ranked), `q4_50_i2` (top 50% INT4, rest INT2), `q4_30_3_40_i2`, `q3_50_i2`, `q4_20_i2` | 0.21 to 0.26 |
| **Page-level hybrids** (question-aware tiers + per-head deletion) | `q16_5_i2_cap125`, `q4_25_i2_cap125`, `u2_cap125_qa` | 0.125 |
| **Token-level hybrids** (select, then quantize) | `sq75_i3` (keep 75% at INT3), `sq50_i3`, `sq40_i4`, `sq66_i2`, `sq25_i3`, `sq20_i4`, `sq33_i2` | 0.0625 to 0.19 |

**5. Kernel v2** (chapter 6): each packed byte is read once, as 32-bit words; value scales are read once per group; every precision pool gets enough thread blocks to fill the GPU.

**6. Fixes:** pin the model commit for kvpress and Llama-8B, and record `refs/main` in the model cache so "latest" resolves offline.

**Same prompts as phase 2a:** same seed, same RULER rows. The anchors re-run in 2b scored **exactly the same on all 104 shared prompts we checked** (FP16, INT3, INT2, the 2a tier mix and SnapKV, on both models), so phases 2a and 2b can be compared directly.

**Testing before the GPU run:** 156 CPU tests, including new ones that the question-aware plan waits for the prompt's end, ranks pages by maximum SnapKV score, deletes per head, and that select-then-quantize keeps exactly SnapKV's selection and never rounds a token twice. An end-to-end run of every new method went through the real runner and report.

### 5.3 How it ran

- **8 Nov 14:44:** five jobs submitted; first ran from early morning on 9 Nov.
- **Kernel benchmark crash (job 1).** Correctness passed on all 33 checks, but timing with **CUDA graphs** crashed. A CUDA graph records a sequence of GPU operations once and replays it without Python or launch overhead, which is the fair way to time small kernels. The v2 launcher read a value from the GPU back to the CPU (`pool.counts.max()`) while the graph was being recorded, which isn't allowed. The failed recording also corrupted the random-number generator, so the next test shape crashed.
- **The small Python fix (9 Nov, 13:47).** A graph-safe launcher written into `scripts/kernel_bench.py` only: all CPU-side decisions (split sizes, buffers, int32 views) are made *before* recording, and test inputs use a dedicated random generator. Only the benchmark script changed, not the model code, so the running grids kept their fingerprint and could still resume. It was checked against the original v2 output on all 66 shapes in the Triton interpreter, then copied to Turing with `scp` mid-chain. The next job ran it successfully.
- **9 Nov ~18:50:** everything complete with 0 errors: both 3B grids (5,980 RULER results each), Llama-8B (2,028), the kvpress baselines, kernel v2 and Nsight on v2.

### 5.4 Results: question-aware tiers (25% memory)

RULER (Llama-3B / Qwen-3B / Llama-8B; FP16 = 86.7 / 87.1 / 94.9):

| Method | Memory | Llama-3B | Qwen-3B | Llama-8B |
|---|---|---|---|---|
| Tiered, past-attention ranking (phase 2a) | 0.26 | 84.0 | 68.7 | 92.4 |
| **Same mix, question-aware ranking** | 0.26 | **87.8** | **83.2** | — |
| `q4_50_i2` (50% INT4, 50% INT2) | 0.26 | 86.1 | 85.3 | **94.8** |
| `q4_30_3_40_i2` | 0.26 | 86.4 | **87.8** | — |
| Uniform INT3 | 0.26 | 87.1 | 85.8 | 93.1 |
| SnapKV | 0.25 | 82.6 | 65.7 | 89.8 |

| Paired comparison | Llama-3B | Qwen-3B | Llama-8B |
|---|---|---|---|
| Question-aware − past-attention ranking (same mix) | **+3.7** [+0.9, +6.7] | **+14.6** [+10.1, +19.1] | — |
| Best question-aware tiers − INT3 | +0.7 (not significant) | **+2.0** [+0.2, +4.1] | **+1.7** [+0.2, +3.6] |

**Why it worked: where the needle ended up.** We recorded the precision of the needle's tokens across all layers and heads:

| | FP16 | INT4 | INT2 |
|---|---|---|---|
| Llama, past-attention ranking | 31% | 19% | **50%** |
| Llama, question-aware ranking | **78%** | 12% | 10% |
| Qwen, past-attention ranking | 39% | 22% | **39%** |
| Qwen, question-aware ranking | **89%** | 6% | 4% |

![Where the needle's tokens were stored, past-attention vs question-aware ranking](figures/fig_2b_needle_precision.png)

Only 5% of pages are FP16, yet with question-aware ranking the needle lands there 78 to 89% of the time.

**Verdict:** the phase-2a failure was the ranking signal, not the idea of tiers. But at 25%, uniform INT3 is already as good as FP16, so tiers can at best **tie** it (and edge it out by about 2 points on Qwen and Llama-8B).

### 5.5 Results: hybrids at tight budgets

| Memory | SnapKV alone | Best hybrid | Hybrid − SnapKV [95% CI] | Hybrid vs FP16 |
|---|---|---|---|---|
| **12.5%**, Llama-3B | 75.2 | `q4_25_i2_cap125`: **85.6** | **+10.4** [+6.9, +14.3] | −1.1 (not significant) |
| **12.5%**, Qwen-3B | 58.5 | `q4_25_i2_cap125`: **81.7** | **+23.2** [+18.4, +28.1] | −5.4 |
| **12.5%**, Llama-8B | 82.0 | `sq50_i3`: **95.2** | **+13.2** [+8.5, +18.4] | +0.3 (FP16 level) |
| **12.5%**, Llama-8B | 82.0 | `u2_cap125_qa`: 93.4 | +11.4 [+6.0, +16.9] | −1.5 |
| 6.25%, Llama-3B | 69.2 | `sq25_i3`: **81.7** | **+12.5** [+8.8, +16.2] | −5 |
| 6.25%, Qwen-3B | 46.5 | `sq20_i4`: **64.2** | **+17.7** [+13.8, +21.8] | −23 |
| ~19%, Qwen-3B (vs uniform INT2) | INT2: 66.6 | `sq75_i3`: **78.6** | **+12.0** [+7.0, +16.9] | −8.5 |

![Phase 2b: RULER score vs memory, all five families, three models](figures/fig_2b_accuracy_vs_memory.png)

**The headline:** at **12.5% of FP16 memory (8× compression)**, hybrids reach **full-precision accuracy on both Llama models** and beat SnapKV by 10 to 23 points on all three models.

**Notes:**
- **Memory accounting.** SnapKV and the token-level hybrids keep a fixed number of tokens computed from the nominal context (4,096 or 16,384), but RULER prompts are a little shorter, so both actually use about 13% more than nominal (for example 0.141 instead of 0.125). The comparison between them stays fair. The page-level hybrids (`q4_25_i2_cap125`) are capped on actual tokens and sit exactly at 0.124.
- **Qwen prefers page-level hybrids** (81.7) over token-level ones (73.8 for `sq50_i3`); Llama does equally well with both.
- **INT2 inside a hybrid hurts:** `sq66_i2` (keep 66% at INT2) is clearly worse than `sq50_i3` (keep 50% at INT3), again because INT2 is where errors start.

### 5.6 Results: strong baselines from kvpress on our 3B models

RULER 4K, 30 prompts per task, **25% of tokens kept**:

| Method (kvpress) | Llama-3B | Qwen-3B |
|---|---|---|
| No compression | 92.8 | 91.5 |
| Expected Attention (question-agnostic) | 57.7 | 39.4 |
| CriticalKV (question-agnostic) | 49.7 | failed (library bug) |
| StreamingLLM | 35.9 | 36.0 |
| SnapKV (question-agnostic) | 30.2 | 25.7 |
| K-norm | 28.5 | 19.5 |
| **SnapKV (question-aware)** | **75.4** | **51.3** |
| HF quantized cache INT4 (quanto) | failed (library bug) | **0.0** |
| HF quantized cache INT2 (quanto) | 49.5 | **1.1** |

Two lessons:
- **Knowing the question is worth a lot:** SnapKV goes from 30 to 75 on Llama-3B when it sees the question. Our hybrids so far had used the question, which phase 2c tests directly.
- **Hugging Face's quantized cache produces garbage on Qwen** (repeated digits instead of answers), while our KIVI-style INT4 scores 86.7 on the same model. The likely reason is that the HF cache quantizes keys per token, which can't handle Qwen's outlier key channels, while KIVI quantizes keys per channel. We didn't prove the cause.

### 5.7 Results: kernel v2

Geometric means over 3 model shapes × 4K to 131K tokens × batch 1 and 8 (330 timings). "Graphs" = every path replayed from a CUDA graph, without Python or launch overhead. "Long" = shapes with at least 131,072 tokens in flight.

| Precision mix | Bytes | v2 vs v1 | vs FP16, graphs | vs FP16, long | Best vs FP16 |
|---|---|---|---|---|---|
| FP16 | 1.00 | 1.01× | 0.86× | 0.90× | 0.98× |
| INT8 | 0.56 | 1.23× | 1.16× | 1.25× | 1.44× |
| INT4 | 0.31 | 1.29× | **1.47×** | **1.60×** | 2.01× |
| INT2 | 0.19 | 1.39× | **1.68×** | **1.83×** | **2.38×** |
| 5% FP16 + 20% INT4 + 75% INT2 | 0.26 | 1.28× | 1.38× | 1.47× | 2.04× |
| 50% INT4 + 50% INT2 | 0.25 | 1.29× | 1.43× | 1.58× | 2.13× |

Example shape, Llama-3B, 131K tokens, batch 8 (ms per layer per step):

| | FP16 SDPA | Unpack, then SDPA | Kernel v1 | **Kernel v2** |
|---|---|---|---|---|
| INT2 | 5.81 | 227.4 | 5.70 | **2.44** (2.4× faster than FP16) |
| INT4 | 5.81 | 221.4 | 5.61 | **2.90** |
| Tier mix 5/20/75 | 5.81 | 216.5 | 6.09 | **2.86** |

![One attention layer: FP16, unpack-then-attend, kernel v1 and kernel v2](figures/fig_kernel_v1_v2.png)

- **v2 is 1.3 to 2.3× faster than v1, and now faster than FP16** at medium and long contexts: INT2 up to 2.4×, our 25% mixes about 2×.
- **It's still slower on tiny work** (4K tokens, batch 1: 0.06 ms graphed vs 0.045 ms for SDPA), where there's too little data to amortize the extra arithmetic.

**Nsight Compute on v2** (Llama-3B shape, 32K tokens, batch 8):

| | v1, INT2 | v2, INT2 | v2, INT4 |
|---|---|---|---|
| DRAM throughput | 9% | 23% | 37% |
| L1 / load pipeline busy | 68% | 41% | 40% |
| Compute (SM) throughput | 18% | **62%** | 62% |
| Registers per thread | 144 | 166 | 166 |
| Occupancy | 20% | 20% | 19% |

**The bottleneck moved.** v1 was stuck on load instructions; v2 is now limited by the **unpacking arithmetic** (shifts, masks and conversions; SM 62% busy). 166 registers per thread cap occupancy at about 20%, which is the next thing to fix.

### 5.8 What the literature check found (9 Nov)

A search of recent work showed our hybrid idea is **already published**:
- **RDKV** (May 2026) treats each cache unit as getting 0 (evicted), 2, 4, 8 or 16 bits, and allocates bits with a rate-distortion optimization using SnapKV-like attention scores. It has a fused kernel ("TriZone") and reports RULER-4K 98.6 vs SnapKV 89.5 on Llama-3.1-8B.
- **HqeKV** (ACL Findings 2026) chooses FP16, 4, 2 or 1 bit or eviction per element, with bucket ratios found offline; it scores 49.7 vs KIVI-2's 49.0 on LongBench at 2 bits.

So we present the hybrid as **"the design recent papers converged on, which we reached independently,"** and our contribution as the evidence for *why*: the ranking-signal ablation, the needle-precision trace, matched-memory comparisons with confidence intervals on three models, the replications, and the profiled kernel.

### 5.9 Phase 2b conclusion and the remaining gap

- **Question-aware ranking fixes tiers**, but at 25% they only tie uniform INT3.
- **Hybrids win at 12.5% and below**, reaching full precision on both Llama models.
- **Kernel v2 beats FP16** by up to 2.4×.
- **The gap:** every winning method used the question. In many real uses (a long document cached once and asked several questions, or a chat with later turns), the cache must be compressed *before* the question is known. That's phase 2c.

---

## 6. The kernel, explained from scratch

### 6.1 What it computes

One **decode step** for one attention layer: each of the new token's query heads attends over every cached token of its KV head.

```
for each (batch item b, query head h):
    scores[n] = q · k[n] / sqrt(d)        for every cached token n
    weights   = softmax(scores)
    out       = Σ_n weights[n] · v[n]
```

In a tiered cache, each 32-token page of keys and values is stored at FP16, INT8, INT4 or INT2.

### 6.2 The two ways to do it

- **Naive ("convert back, then attend"):** unpack every low-bit page into a full FP16 copy of the cache, then call standard attention (PyTorch SDPA). It reads the packed bytes, *writes* a full FP16 copy, then reads that copy again: more traffic than plain FP16. QEvict measured this as 2.4× slower; our own measurement was 2.6 to 40× slower than our fused kernel.
- **Fused (ours):** one GPU kernel reads the packed bytes and unpacks them **in registers** (the GPU's fastest storage, private to each thread), right where they're used. Nothing is written back. Only the small packed bytes cross memory.

The kernel is written in **Triton** (a Python-embedded language from OpenAI for writing GPU kernels; it handles shared memory and vectorization, and compiles to the same machine code as CUDA C).

### 6.3 How the cache is laid out

- **Pages:** 32 tokens of one (batch item, KV head). All tokens in a page share one precision.
- **Pools:** one buffer per precision. FP16 pages hold raw values. Low-bit pools hold packed codes plus per-page key scales/minimums (per channel) and per-token value scales/minimums (per 32-channel group).
- **Page table:** for each (batch item, KV head), the list of its pages in each pool.
- **Planar packing:** with k codes per byte (4 for INT2, 2 for INT4), byte j of a row holds channels j, j + D/k, j + 2D/k, … (lowest bits first). So a whole row unpacks with one shift per code, and the unpacked channels come out in order.

### 6.4 How work is split across the GPU (split-K / flash-decoding)

A decode step has very little parallel work per head (one query). So the cached pages of each (batch item, KV head) are split into chunks, and each chunk goes to its own **thread block** (a group of threads that runs on one of the L40S's 142 streaming multiprocessors). The aim is several hundred blocks, so the whole GPU is busy.

**Each block reads pages of one precision only.** Threads run in groups of 32 (warps) that must follow the same instructions. If a block mixed precisions, threads would branch differently and serialize (*warp divergence*). One launch per pool avoids that.

### 6.5 Inside one thread block

1. **Load the queries.** All query heads that share this KV head (3 for Llama-3B, 8 for Qwen-3B), padded to 16 rows so the GPU's tensor cores can do the dot products. Grouped-query attention means each key/value page is loaded once and used by every query head that shares it.
2. **For each page in this block's chunk:**
   - **FP16 page:** load keys and values directly.
   - **Low-bit page:** load the packed codes and unpack them with shifts and masks.
   - **Key-scale folding.** A key is reconstructed as `k = s·c + z` per channel (`c` = integer code; `s`, `z` = scale and minimum for that page and channel). Instead of rebuilding every key:
     ```
     q · k = Σ_d q_d (s_d c_d + z_d) = (q ⊙ s) · c  +  q · z
     ```
     Multiply the query by the scales once per page, dot it with the integer codes, and add one constant. That saves a multiply per key element.
   - **Values:** rebuild `v = c · s + z` (scale and minimum per token and 32-channel group).
   - **Online softmax.** Keep a running maximum `m`, a running sum `l` and a running output `acc`:
     ```
     m_new = max(m, max(scores))
     α     = exp(m − m_new)          # rescales everything accumulated so far
     p     = exp(scores − m_new)
     l     = l·α + Σ p
     acc   = acc·α + p · V
     ```
     This gives the exact softmax without ever storing all the scores.
3. **Write** `(m, l, acc)` for this chunk.

### 6.6 The exact merge

A small final step combines all chunks of a head:

```
M   = max_i m_i
w_i = exp(m_i − M)
out = Σ_i w_i · acc_i  /  Σ_i w_i · l_i
```

This is mathematically identical to one big softmax over all tokens. **Splitting approximates nothing**; only the low-bit values themselves are approximate. It's the same trick FlashAttention and Flash-Decoding use.

### 6.7 How we checked and measured it

- **Correctness:** on every model shape and precision mix, the fused output is compared with an FP32 reference built from the same dequantized cache. It must agree within 2% of the largest value (actual errors were 1e-4 to 3e-3). Everything was first tested in Triton's CPU interpreter, then compiled for the L40S (sm_89).
- **Timing:** `triton.testing.do_bench` (median of many runs) for three paths on identical data: FP16 SDPA on the dense cache, the naive path, and the fused kernel. Shapes: Llama-3B, Qwen-3B and Llama-8B attention dimensions; 4K to 131K tokens; batch 1 and 8; 9 to 11 precision mixes.
- **% of bandwidth:** bytes the kernel must read ÷ time ÷ 745 GB/s.
- **Profiling:** Nsight Compute (per-kernel hardware counters: DRAM throughput, load-pipeline utilization, registers, occupancy) and Nsight Systems (timeline of every kernel).

### 6.8 v1 → v2: what Nsight told us and what we changed

| Problem in v1 (Nsight) | Change in v2 | Effect |
|---|---|---|
| Each channel loaded its own byte, so the same byte was loaded k times (k = codes per byte); the load pipeline was 68% busy while DRAM sat at 9% | Load each row's packed bytes **once**, as **32-bit words**, and expand them into codes with shifts and a reshape: code of channel `k·PS + 4w + t` = `(word[w] >> (8t + bits·k)) & mask` | Load instructions per loop iteration: **148 → 21** (counted in the compiled PTX) |
| Value scales and minimums loaded once per element | Load them once per 32-channel group and broadcast | Fewer loads |
| Value dequantization in FP32 | Done in FP16 | Less register pressure per element |
| One split size for all pools, so small pools (e.g. the 5% FP16 pages) launched 0.1 to 0.3 waves of blocks | **Per-pool split size**, so every pool launches about 568 blocks (4 per SM) | Small pools no longer leave the GPU idle |
| A ~0.26 ms floor at small sizes from Python and launch overhead | Timed with CUDA graphs too (a graph-safe launcher in the benchmark) | Shows the kernel's true time (0.06 ms at 4K) |

**Result:** v2 is 1.3 to 2.3× faster than v1 and up to **2.4× faster than FP16 attention**. The bottleneck has moved to unpacking arithmetic, with 166 registers per thread limiting occupancy to about 20%. (Phase 4 tested whether that occupancy limit matters: it doesn't; see 6.10.)

### 6.9 INT3 pages (phase 4): two bit planes per row

**Why INT3 mattered.** At about 25% of FP16 memory, uniform INT3 was our most accurate format in every phase. It matched FP16 on all three models in the simulated runs, and the best 8B hybrid (`sq50_i3`) stores at INT3. But 3-bit codes don't divide a byte evenly (8 / 3 is not a whole number), so kernels v1 and v2 only had 2-, 4- and 8-bit paths. Our recommended format had no fast path.

**The design.** We split every 3-bit code `c` into two **bit planes** and store both in the same row:

```
c = lo | (hi << 2)        lo = c & 3  (2 bits)     hi = c >> 2  (1 bit)

row of one token, D = 128 channels:
[ low plane: 128 × 2 bits = 32 bytes, INT2 layout ][ high plane: 128 × 1 bit = 16 bytes, INT1 layout ]
= 48 bytes = exactly 3 bits per value
```

- **The low plane** is packed exactly like INT2: 4 codes per byte, planar.
- **The high plane** is packed 8 codes per byte, same planar rule.
- **The cost** is exactly (3 + 1) / 16 = **0.25 of FP16**, including scales. Measured: 0.2500 on every test shape.

**In the kernel**, the INT3 branch loads each plane as 32-bit words, once per row, with the same word trick as v2. It expands both planes with shifts and masks, and ORs them together:

```
lo = (word2[w] >> (8t + 2k)) & 3         # 4 codes per byte  → channel k·D/4 + 4w + t
hi = (word1[w] >> (8t +  k)) & 1         # 8 codes per byte  → channel k·D/8 + 4w + t
code = lo | (hi << 2)
```

Everything else (key-scale folding, value dequantization, online softmax, merge) is unchanged. An INT3 pool is just another pool, so INT3 mixes with FP16, INT4 and INT2 pages in the same cache.

**Checked:**
- **Packing round trip:** exact.
- **Kernel vs the FP32 reference:** 18 of 18 checks (3 models × 6 mixes containing INT3), maximum error 0.0012.
- **Inside the real model:** the INT3 kernel gives the same tokens as unpack-then-attend on 284 of 286 RULER prompts.

**Speed (one attention layer, CUDA-graph timed):**

| Shape (tokens × batch) | FP16 SDPA | INT4 kernel | **INT3 kernel** | INT2 kernel |
|---|---|---|---|---|
| Llama-3B, 32K × 8 | 1.436 ms | 0.735 (1.96×) | **0.735 (1.95×)** | 0.610 (2.36×) |
| Qwen-3B, 32K × 8 | 0.369 ms | 0.165 (2.23×) | **0.175 (2.11×)** | 0.147 (2.51×) |
| Llama-8B, 16K × 8 | 0.724 ms | 0.387 (1.87×) | **0.390 (1.86×)** | 0.322 (2.25×) |

**What it means:** INT3 runs at **INT4's speed** while reading 20% fewer bytes. If the kernel were limited by memory bandwidth, INT3 would sit halfway between INT4 and INT2. It doesn't, because the second plane costs extra shifts, masks and an OR, which confirms that kernel v2 is limited by **unpacking arithmetic, not memory**. So INT3's benefit is capacity (25% vs 31% of FP16 memory, so more sequences fit) at the same speed, and with FP16-level accuracy (section 9.3).

### 6.10 The register study (phase 4): occupancy was not the bottleneck

**The question from the feedback:** v2 uses 166 registers per thread, which caps occupancy at about 20 to 25% of the warps an SM can hold. Would fewer registers, and so more warps to hide memory latency, make it faster?

**The experiment:** 864 configurations, every combination of:
- **warps per block:** 2, 4, 8;
- **software-pipelining stages:** default, 1, 2, 3;
- **register cap (`maxnreg`):** none, 128, 96;
- **target blocks:** 568 or 1,136.

These ran on 3 shapes × 4 formats. For each, we recorded the CUDA-graph time and, from the compiled kernel, the registers per thread, the register **spills** (values that no longer fit in registers and go to slow local memory) and the theoretical occupancy. Nsight Compute then profiled the default against the best configuration.

**Result 1, capping registers makes it slower** (Llama-3B shape, 32K × 8):

| | Registers | Spills | Theoretical occupancy | INT4 | INT3 | INT2 |
|---|---|---|---|---|---|---|
| 4 warps, no cap (default) | 166–168 | 0 | 25% | 0.73 ms | 0.75 | 0.61 |
| 4 warps, cap 128 | 128 | 22–26 | 33% | 0.82 | 0.84 | 0.67 |
| 4 warps, cap 96 | 96 | 50–58 | 42% | 0.80 | 0.96 | 0.76 |
| **2 warps, no cap** | 168 | 0 | 25% | **0.56** | **0.63** | **0.52** |

![Register sweep: capping registers causes spills and slows the kernel; 2 warps per block is fastest](figures/fig_4c_register_sweep.png)

A cap does raise occupancy (25% → 42%), but the spilled values cost more than the extra warps gain.

**Result 2, smaller blocks win everywhere.** The best configuration on every shape and format uses **2 warps per block** with no cap, usually with more splits (1,136 blocks) or 1 to 3 pipeline stages. It is **1.23 to 1.48× faster than the default** (12 of 12 cases). With these settings the kernel per layer is **2.4 to 3.4× faster than FP16 attention** (for example Qwen-3B 32K × 8: 0.110 ms INT2 vs 0.369 ms FP16; Llama-3B INT2: 0.497 vs 1.436 ms).

**Result 3, Nsight explains why** (Llama-3B, 32K × 8):

| | Default (4 warps) | Best (2 warps) |
|---|---|---|
| Duration under the profiler, INT2 / INT3 / INT4 | 1.20 / 1.52 / 1.21 ms | 1.11 / 1.30 / 1.12 ms |
| Achieved occupancy | 19.5% | **15.4%** (lower!) |
| Compute (SM) throughput | 62% | 63–64% |
| DRAM throughput, INT2 / INT3 / INT4 | 23% / 24% / 37% | 25% / 28% / 40% |

The faster configuration has **lower** occupancy. If the kernel were starved for warps to hide memory latency, the opposite would happen. Instead, compute stays at about 63% busy and DRAM at only 23 to 40%. The limit is the instruction work inside each SM: unpacking, scaling and the small matrix products.

Smaller blocks help because each block handles one KV head's query rows (padded to 16) over 32-token pages. With 2 warps, the per-block arithmetic is split across fewer threads, but more blocks run side by side and the scheduler overlaps them better.

**What the feedback's "lower register usage" really needs:** fewer *instructions* per byte, not fewer registers. The next levers are:
- unpacking with lookup tables or byte permutes instead of shifts and masks;
- integer dot products (INT8 tensor-core paths) on the codes;
- fusing the value scale into the probability weights.

### 6.11 The kernel inside the model (phase 3): how one decode step works

For each layer, the cache is held in exactly the layout the kernel reads (`kvstudy/e2e.py`):

```
per layer, per sequence:
[ 4 sink tokens, FP16 ][ packed 32-token pages: INT8 / INT4 / INT3 / INT2 pools ][ FP16 tail ]
                                                                                    └ residual window (newest 32–63
                                                                                      prompt tokens) + every generated
                                                                                      token, preallocated
```

**One decode step, per layer:**

```
q = query of the new token                      (from the model's own projection + rotary embedding)
(m₁, l₁, acc₁) = kernel v2 over the packed pages      ← reads only packed bytes
(m₂, l₂, acc₂) = exact attention over sinks + tail     ← a few hundred FP16 tokens, PyTorch
out = log-sum-exp merge of both partials               ← identical to attention over everything
new token's K, V → appended to the FP16 tail (no copy of the cache)
```

**Design choices:**
- **New tokens stay FP16 in the tail.** KIVI does the same: recent tokens get the most attention and are cheap to keep.
- **Pages are quantized once, right after prefill.** Decoding never re-quantizes.
- **The kernel's launch plan** (splits per pool, output buffers) is computed once per layer, so no decode step waits for the CPU.
- **It plugs into Hugging Face** as a custom attention function and cache class. The rest of the model (MLPs, norms, logits) is untouched.

**Results (phase 3):**
- Kernel answers match unpack-then-attend on 97 to 100% of prompts.
- INT4 is lossless on all three models.
- Decode throughput is **1.9 to 4.1× FP16** at medium and long contexts, mainly because 4 to 8× more sequences fit (chapter 8).
- **The one weak spot:** batch 1, where the kernel path was **slower** than FP16 (31 vs 22 ms per token).

### 6.12 The whole decode step in one CUDA graph (phase 4)

**Why batch 1 was slow.** At batch 1 with 4K tokens there is almost no cache to read. The step time is dominated by **overhead**:
- Python running the Hugging Face model code layer by layer;
- dozens of small GPU launches per layer (our kernel, the tail attention, the merge, the norms and projections), each costing microseconds to launch.

Our path added a few launches per layer to FP16's, so it lost.

**What a CUDA graph does.** It records a whole sequence of GPU work once and replays it with a single launch, without Python. The catch: every replay repeats *exactly* the recorded operations on *exactly* the same memory, so nothing in the step may change shape or need the CPU.

**Making the decode step capturable:**

| Problem | Fix |
|---|---|
| The tail grows by one token every step (its shape changes) | Preallocate the tail at full capacity; attend over all of it with a mask `slot ≤ current length` |
| The write position and length lived on the CPU | Keep the length as a **GPU tensor**; write the new K and V with `index_copy_` at that position; the step increments it on the GPU |
| The next token and its position came from the CPU | Fixed GPU buffers; the step writes the argmax token and advances the position itself |
| Hugging Face builds an attention mask each step (CPU work) | Our custom attention backends get no mask from Hugging Face (they don't need one) |
| Unused tail slots hold garbage, and 0 × NaN = NaN | Zero them once when graph mode starts |

Then the whole step is captured once: all layers, MLPs, logits, argmax, cache write, position and length update. Every later token is one `graph.replay()`.

**Checked:**
- **CPU tests:** the fixed-shape step gives exactly the same tokens as normal decoding (INT4, INT3, a tier mix and FP16; Llama and Qwen).
- **On the GPU:** captured vs eager gave identical tokens in 17 of 18 checks, and 96% of tokens in the 18th (Qwen 16K INT3, a floating-point summation-order difference).

**Results:**

![Batch 1, 4K: the whole-step CUDA graph makes our path faster than FP16](figures/fig_4a_batch1_cuda_graph.png)

| Batch 1, ms per token | FP16 (eager) | Our INT4, eager | **Our INT4 + graph** | Our INT3 + graph |
|---|---|---|---|---|
| Llama-3B, 4K | 19.3 | 31.3 | **13.1 (1.47× faster than FP16)** | 13.1 |
| Llama-3B, 16K | 19.2 | 31.5 | **14.2 (1.36×)** | 14.0 |
| Qwen-3B, 4K | 23.6 | 38.8 | **13.8 (1.71×)** | 13.7 |
| Qwen-3B, 16K | 23.7 | 38.9 | **13.8 (1.72×)** | 13.7 |
| Llama-8B, 4K | 24.9 | 35.2 | 25.2 (tie) | 25.1 |
| Llama-8B, 16K | 27.0 | 35.3 | 26.3 (1.03×) | 26.3 |

**Why Llama-8B only ties:** its weights are 16 GB, and reading them takes at least 16 GB ÷ 745 GB/s ≈ **21.5 ms** per step, whatever the cache. FP16 is already near that floor, so there is little overhead left to remove. The 3B models have 6 GB of weights (an ~8.6 ms floor), so overhead was most of their step time, and removing it pays off.

**At larger batches:**
- The graph's gain over eager shrinks as real GPU work takes over: Llama-3B 2.4× at batch 1, 1.35× at batch 32 (4K).
- The best throughput with the graph is **1.3 to 2.9× FP16's best**, for example Llama-8B 16K: 482 vs 166 tokens/s.

These graph runs stopped at batch 32, so for Qwen-3B at 4K, FP16 was capped by the test, not by memory.

![Tokens per second vs batch with and without the CUDA graph](figures/fig_4b_throughput_vs_batch_graph.png)

**One honest caveat:** we also captured FP16 in a graph (`fp16_graph`), using a masked SDPA over its preallocated buffer. Adding a mask makes PyTorch fall back from FlashAttention to a slower kernel, so that baseline gets slow at long contexts. We therefore compare against FP16 *eager* (FlashAttention, FP16's best) everywhere except batch 1 at 4K. There, with both paths graphed, ours is still faster (13.1 vs 16.6 ms on Llama-3B).

### 6.13 The kernel's whole journey in one table

| Version | What changed | Bottleneck | Best result vs FP16 attention |
|---|---|---|---|
| **Naive** (unpack, then SDPA) | — | Writes and re-reads a full FP16 copy | 1.3 to 2.2× *slower* (HF cache); up to ~90× slower than our v2 per layer |
| **v1** (phase 2a) | Fused unpack in registers, split-K, exact merge | Load instructions (L1 68% busy, DRAM 9%) | 0.9–1.24× (no faster) |
| **v2** (phase 2b) | 32-bit word loads (148 → 21), per-group value scales, per-pool splits | Unpack arithmetic (SM 62%), 166 registers | up to 2.4× per layer |
| **v2 inside the model** (phase 3) | Paged cache + FP16 tail + merge, plugged into Hugging Face | Overhead at batch 1 | 1.9 to 4.1× throughput (more sequences fit); slower at batch 1 |
| **+ INT3 path** (phase 4) | Two bit planes per row | Unpack arithmetic (second plane) | Same speed as INT4 at 25% memory; lossless |
| **+ tuning** (phase 4) | 2 warps per block, more splits | Instruction throughput, not occupancy | **2.4 to 3.4×** per layer |
| **+ whole-step CUDA graph** (phase 4) | Fixed-shape decode step captured once | Weight reads (8B) | **1.4 to 1.7× faster than FP16 at batch 1** (3B models); up to 2.9× best throughput |
| **Energy** (phase 4, measured) | — | Power is near-constant, so energy follows time | 1.03 to 1.5× less energy per token at the same batch; **1.1 to 2.3× more tokens per joule** at the best batch |

### 6.14 What's still missing in the kernel

- **Tuned settings are not yet the default.** The best sweep settings (2 warps, more splits) were measured per layer; the end-to-end runs used the defaults, so the end-to-end numbers are conservative.
- **Fewer instructions per byte:** lookup-table or byte-permute unpacking, integer tensor-core dot products.
- **Prefill is unchanged.** It still builds the full FP16 cache for one sequence before packing.
- **A hybrid that also deletes pages** (`u2_cap125_qa`, `q4_25_i2_cap125`) has not been timed end to end. The kernel already reads its INT4 and INT2 pages (deleted pages are simply absent from the page table), so its speed should follow from its smaller page count, but we haven't measured it.

---

## 7. Phase 2c (9 to 10 Nov): compressing before the question is known

### 7.1 Why this phase

Recent work focuses on **query-agnostic** compression: compress a long context once, and reuse the cache for any later question. Examples are KVzip (scores tokens by how well the model can reconstruct the context from them), Compactor, TaskPress (uses a task description as a stand-in query), RestoreKV, and Lookahead Q-Cache (uses a few draft decoding steps as pseudo-queries). Our phase-2b methods all saw the question, so this was the biggest open question about them.

**Our hypothesis:** when the importance signal is weak (no question), *storing* low-ranked tokens at INT2 should degrade much more gently than *deleting* them. None of the papers above isolates this.

### 7.2 Design

**Two modes**, each on RULER at 4K and 16K with 6 prompts per task (156 prompts per method), using the same rows as phase 2b, so every comparison is paired:

| Mode | The prompt | What scores the cache |
|---|---|---|
| **Agnostic** | Exactly the phase-2b prompt (same tokens) | Compression happens at the **end of the context**, before the question tokens are read. SnapKV's observation window is the last 32 context tokens, not the question. The question is read afterwards and stays FP16. |
| **Probe** | A fixed generic sentence is inserted between context and question: *"Before any question is asked, keep in mind every specific name, number, code, word list and key-value fact stated in the text above."* | That sentence is the observation window: a question-independent stand-in (the task-guide / pseudo-query idea of TaskPress and Lookahead Q-Cache). Every method in a probe run, including FP16, sees it. |

- **Methods:** everything whose behaviour depends on the question: SnapKV at 25%, 12.5% and 6.25%; question-ranked tiers; page-level and token-level hybrids.
- In agnostic mode, FP16 and uniform quantization don't use the question, so their phase-2b scores are reused unchanged. In probe mode the prompt changes, so FP16, INT3 and INT2 are re-run as anchors.
- **Models:** both 3B models in both modes; Llama-8B in agnostic mode.
- **Implementation:** `prompt_split` in `ruler.py` finds the first question token, and `evicting_generate(..., compress_at=split)` reads the context, compresses, then reads the question without compressing.

### 7.3 How it ran, including the bug

- **First attempt (9 Nov, 19:49): failed.** Almost every case errored with `question not found in the rendered prompt`. Llama's chat template **trims whitespace** from the end of the message, and most RULER questions end with whitespace, so the exact-text search for the question failed on every task except `cwe`. The tiny test model's template doesn't trim, which is why the tests passed. We read the error from node13 with a CPU-only `srun` job, cancelled the chain and fixed the search to ignore surrounding whitespace. A new test with a Llama-style trimming template fails on the old code and passes on the fix.
- **Lesson:** failed cases are saved and skipped on reruns, and changed code changes the fingerprint, so the fixed run writes to a fresh folder (`p2c_v2`).
- **Second attempt (9 Nov 19:57 to 10 Nov morning):** complete. All five runs, 156 prompts per method, 0 errors.

### 7.4 Results: what happens when the question is hidden

RULER, three settings for each method (question-aware = phase 2b on the same 156 prompts; agnostic; probe):

**Llama-3B** (FP16: 86.7 aware/agnostic, 83.7 with probe)

| Method | Memory | Aware | Agnostic | Probe |
|---|---|---|---|---|
| SnapKV 25% | 0.25 | 80.4 | **36.9** | 57.9 |
| Question-ranked tiers `q4_50_i2` | 0.26 | 84.9 | **81.1** | 82.9 |
| Hybrid `sq75_i3` | ~0.21 | 84.4 | 76.5 | 75.9 |
| SnapKV 12.5% | 0.125 | 73.6 | **22.7** | 49.9 |
| Hybrid `u2_cap125_qa` (INT2 + per-head page deletion) | 0.125 | 81.4 | **63.2** | 70.2 |
| Hybrid `q4_25_i2_cap125` | 0.125 | 83.7 | 58.1 | 66.9 |
| Hybrid `sq50_i3` | ~0.14 | 84.7 | 57.0 | 68.5 |
| SnapKV 6.25% | 0.0625 | 68.6 | 14.9 | 34.4 |
| Hybrid `sq25_i3` | ~0.07 | 79.7 | 34.3 | 57.7 |

**Qwen-3B** (FP16: 87.1 aware/agnostic, 84.9 with probe)

| Method | Memory | Aware | Agnostic | Probe |
|---|---|---|---|---|
| SnapKV 25% | 0.25 | 64.5 | **27.6** | 47.0 |
| `q4_50_i2` | 0.26 | 82.9 | **76.4** | 78.3 |
| `sq75_i3` | ~0.20 | 77.3 | 53.8 | 71.8 |
| SnapKV 12.5% | 0.125 | 57.2 | **19.4** | 34.6 |
| `u2_cap125_qa` | 0.125 | 68.8 | **53.4** | 60.0 |
| `q4_25_i2_cap125` | 0.125 | 80.3 | 51.4 | 67.1 |
| `sq50_i3` | ~0.14 | 72.7 | 37.7 | 60.0 |
| SnapKV 6.25% | 0.0625 | 46.3 | 11.0 | 21.2 |
| `sq25_i3` | ~0.07 | 61.8 | 24.8 | 45.2 |

**Llama-8B** (FP16 94.9), agnostic only

| Method | Memory | Aware | Agnostic |
|---|---|---|---|
| SnapKV 25% | 0.25 | 89.8 | **54.9** |
| `q4_50_i2` | 0.26 | 94.8 | **92.0** |
| SnapKV 12.5% | 0.125 | 82.0 | **30.3** |
| `u2_cap125_qa` | 0.125 | 93.4 | **74.5** |
| `sq50_i3` | ~0.14 | 95.2 | **75.9** |
| `sq25_i3` | ~0.07 | 88.3 | 50.7 |

**Paired comparisons in agnostic mode** (hybrid − SnapKV at matched memory, 95% CI):

| | Llama-3B | Qwen-3B | Llama-8B |
|---|---|---|---|
| Best hybrid − SnapKV, 12.5% | **+40.4** [+33.8, +47.3] | **+34.0** [+27.4, +41.0] | **+45.6** [+38.8, +52.4] |
| `sq25_i3` − SnapKV, 6.25% | +19.4 [+13.4, +25.3] | +13.8 [+8.8, +18.8] | — |
| `sq75_i3` (21%) − SnapKV (25%) | +39.6 [+32.2, +47.1] | +26.2 [+19.1, +32.7] | — |

### 7.5 The key finding: deletion makes a method depend on the question

How much each method loses when the question is hidden (aware score − agnostic score), against roughly how many tokens it deletes:

| Method | Tokens deleted (approx.) | Llama-3B loses | Qwen-3B loses | Llama-8B loses |
|---|---|---|---|---|
| `q4_50_i2`, `q16_5_4_20_i2` (no deletion) | 0% | 4 to 5 | 6 to 7 | 3 |
| `sq75_i3` | 25% | 8 | 24 | — |
| `u2_cap125_qa` | 33% | 18 | 15 | 19 |
| `q4_25_i2_cap125`, `q16_5_i2_cap125` | 43 to 45% | 26 to 28 | 28 to 29 | — |
| `sq50_i3` | 50% | 28 | 35 | 19 |
| `sq25_i3`, SnapKV 25% | 75% | 44 to 45 | 37 | 35 to 38 |
| SnapKV 12.5% | 87.5% | 51 | 38 | 52 |
| SnapKV 6.25% | 94% | 54 | 35 | — |

(The deleted share for the page-level hybrids follows from the memory cap: for example, INT2 costs 0.1875 of FP16, so fitting 0.125 means keeping two-thirds and deleting about a third.)

![Points lost without the question vs share of tokens deleted, three models](figures/fig_2c_deletion_sensitivity.png)

**The pattern holds on all three models:** methods that only lower precision lose 3 to 7 points without the question; methods that delete most tokens lose 35 to 54. *Lowering a token's precision is forgiving when the ranking is wrong; deleting it is not.*

### 7.6 The honest part: uniform quantization still wins when it can

When the question is unknown and the budget allows, **plain uniform quantization is the best choice**:
- At 25% memory, INT3 keeps 85.8 to 87.1, which is FP16 level, and beats question-ranked tiers by 1 to 7 points.
- Uniform INT2 (about 19%) beats the 12.5% query-agnostic hybrids by 12 to 26 points, and ties or beats the 21% hybrid `sq75_i3` (−2.6 not significant on Llama, −10 on Qwen). INT2 uses somewhat more memory than the 12.5% hybrids, but needs no ranking at all.

So selection only pays below INT2's cost, and there the hybrids are by far the best option.

### 7.7 The probe

- **It helps every method that deletes:** SnapKV gains +10 to +27 points and the hybrids +9 to +23 compared with plain agnostic mode.
- **With the probe, hybrids beat SnapKV at 12.5% by +17 to +33 points.**
- **It costs 2 to 3 points even at FP16** (Llama 86.7 → 83.7), because the extra sentence changes the prompt.
- **Methods that don't delete gain almost nothing** (+1.8, not significant), consistent with 7.5: they barely depend on the ranking.

### 7.8 Phase 2c conclusion

*Delete only what the budget forces you to delete; quantize the rest.* Hybrids are the most robust choice below INT2's cost whether or not the question is known (+34 to +46 over SnapKV at 12.5% without the question), but they still fall 20 to 30 points short of FP16 there. A cheap generic probe narrows the gap. Phase 3 tested a stronger stand-in, the model's own fact list (section 8.5).

---

## 8. Phase 3 (10 Nov): the kernel inside the model, and self-recall

### 8.1 Why this phase

Two questions were still open after phase 2c:

1. **Do the savings survive in real generation?** This was RQ3 of the original proposal. Until now the kernel had been timed one attention layer at a time, and the accuracy runs only simulated low-bit storage.
2. **Can a better stand-in question close the query-agnostic gap?** Newer papers (LORE-KV, October 2026; Lookahead Q-Cache) score the cache with queries from the model's *own* short continuation instead of the real question, and report large gains. Our phase-2c probe was a fixed sentence; letting the model write its own was the natural next test.

Both ran as one 3-job chain on 10 November. It finished in about 6.5 hours with 0 errors.

### 8.2 Experiment A: how the kernel runs inside the model

**The cache, per layer** (`kvstudy/e2e.py`), in exactly the layout the accuracy runs used:
- 4 FP16 sink tokens;
- the middle of the context as packed 32-token pages (the `TieredKV` pools from chapter 6);
- an FP16 **tail**: the residual window (32 to 63 newest prompt tokens) plus every generated token, preallocated so nothing is copied per step.

**Decode attention for one new token:**

```
kernel v2 partials (max, sum, output) over the packed pages
+ an exact partial over the FP16 tail (a few hundred tokens, in PyTorch)
→ one log-sum-exp merge (chapter 6.6)
```

The kernel's launch plan (split sizes, output buffers) is computed once per layer, so no step waits on the CPU.

**Three attention paths on the same cache:**
- **fused:** our kernel reads the packed bytes;
- **naive:** every page is unpacked to FP16 every step, then SDPA ("convert back, then attend");
- **fp16:** a preallocated FP16 cache with SDPA, the strongest baseline. Hugging Face's default cache, which concatenates on every step, is measured too.

**Prefill is unchanged** (FP16, Hugging Face SDPA). Pages are quantized right after it, as KIVI and serving systems do. (The phase-2 accuracy runs quantized pages as they formed during a chunked prefill, which is slightly harsher.)

**Two measurements:**
- **Accuracy** (`e2e_accuracy.py`): real RULER prompts at 4K and 16K (104 per 3B model, 78 for Llama-8B). Each prompt is prefilled once, the cache rebuilt in six formats (FP16; INT8, INT4 and INT2 with the kernel; INT4 and INT2 unpacked first), and the answer generated greedily.
- **Speed and memory** (`e2e_bench.py`): every model × 4K, 16K and 30K tokens × batch 1, 4, 8, 16… doubling until the GPU runs out of memory, for nine formats. Each step runs the whole model (all layers, MLPs, logits). The cache is filled with random contents in the real layout, since speed and memory don't depend on the values; this lets us measure batch sizes whose FP16 prefill would never fit.

**Testing before the GPU:** 11 CPU tests in Triton's interpreter. Inside a real model forward pass, the fused kernel produced **exactly the same tokens** as the unpack path for INT4, INT2 and a tier mix, on both Llama and Qwen architectures. With all pages at FP16 it matched a plain FP16 cache token for token; the FP16 baseline matched Hugging Face's `generate`; one INT4 decode step matched the simulated INT4 cache's logits; and the page layout matched the one the accuracy runs used. The new tests also passed on transformers 5.19, the version on Turing.

### 8.3 Results A: correct, and INT4 is lossless with real packed bytes

**The kernel gives the same answers as unpacking first, on real prompts:**

| | Identical tokens (kernel vs unpack-first) | Same RULER score |
|---|---|---|
| INT4 | 104/104 (Llama-3B), 103/104 (Qwen-3B), 77/78 (Llama-8B) | 100% |
| INT2 | 103/104, 99/104, 75/78 | 99.6% |

The few differing tokens come from the order of floating-point additions; almost none changes the answer.

**Accuracy of real packed caches** (RULER):

| | FP16 | INT8 | INT4 | INT2 |
|---|---|---|---|---|
| Llama-3.2-3B | 84.8 | 84.8 | 83.8 | 82.6 |
| Qwen2.5-3B | 85.9 | 85.9 | **86.6** | 69.2 |
| Llama-3.1-8B | 94.9 | 94.9 | **94.9** | 92.9 |

**INT4 is lossless on all three models**; INT2 is fine for both Llamas but not Qwen, exactly as in the simulated runs.

### 8.4 Results A: throughput and memory, end to end

![Best tokens per second at the largest batch that fits, three models, three context lengths](figures/fig_3a_best_throughput.png)

**Best throughput** (tokens per second at the largest batch each format fits on one L40S):

| Model, context | FP16 cache | INT4 + kernel | INT2 + kernel | 50% INT4 + 50% INT2 |
|---|---|---|---|---|
| Llama-3B, 4K | 1,169 (batch 64) | 2,173 (128) **1.9×** | 2,478 (128) **2.1×** | 1.9× |
| Llama-3B, 16K | 300 (16) | 638 (32) **2.1×** | 832 (64) **2.8×** | 2.5× |
| Llama-3B, 30K | 158 (8) | 406 (32) **2.6×** | 462 (32) **2.9×** | 2.7× |
| Qwen-3B, 4K | 3,055 (128) | 3,010 (128) 1.0× | 3,006 (128) 1.0× | 1.0× |
| Qwen-3B, 16K | 790 (32) | 2,005 (128) **2.5×** | 2,238 (128) **2.8×** | 2.6× |
| Qwen-3B, 30K | 507 (32) | 1,021 (64) **2.0×** | 1,433 (128) **2.8×** | 2.1× |
| Llama-8B, 4K | 642 (32) | 1,581 (128) **2.5×** | 1,755 (128) **2.7×** | 2.5× |
| Llama-8B, 16K | 165 (8) | 462 (32) **2.8×** | 505 (32) **3.1×** | 2.8× |
| Llama-8B, 30K | 86 (4) | 233 (16) **2.7×** | 351 (32) **4.1×** | 2.8× |

(Qwen-3B at 4K: its cache is small, so FP16 already fits our largest tested batch, 128, and there is nothing to gain.)

![Llama-3.1-8B at 16K: tokens per second vs batch size for five cache formats](figures/fig_3a_throughput_vs_batch_llama8b_16k.png)

**Where the speed comes from:**

| Configuration | FP16 cache | INT4 + kernel | INT2 + kernel | Unpack-then-attend (INT4) |
|---|---|---|---|---|
| Llama-3B, 16K × 16: cache / ms per step | 28.0 GiB / 53.3 | 8.9 GiB / **35.5** | 5.4 GiB / **32.8** | — |
| Llama-3B, 30K × 8 | 26.3 GiB / 50.5 | 8.3 GiB / **34.2** | 5.0 GiB / **32.1** | — |
| Llama-8B, 16K × 8 | 16.0 GiB / 48.4 | 5.1 GiB / **40.2** | 3.1 GiB / **38.3** | 5.1 GiB / 974.9 |
| Llama-8B, 30K × 4 | 15.0 GiB / 46.7 | 4.7 GiB / **39.4** | 2.9 GiB / **37.5** | 4.7 GiB / 915.9 |

1. **Memory:** the cache shrinks to 32% (INT4) and 19% (INT2) of FP16, so **4 to 8× more sequences fit** (Llama-8B at 30K: batch 4 → batch 32).
2. **Per step, at the same batch,** the kernel is also faster once the cache dominates: 1.5 to 1.6× on Llama-3B, 1.2 to 1.3× on Llama-8B.
3. **Unpack-then-attend collapses:** about 24× slower than the kernel on Llama-8B (975 vs 40 ms per step). This is the problem from Evaluation 1, now measured end to end.
4. **Hugging Face's default cache** is about 2× slower than a preallocated FP16 cache at long contexts (it concatenates the whole cache every step; phase 1's Nsight result) and runs out of memory first.

**Honest limits:**
- **At batch 1 the kernel path is slower than FP16** (31 vs 22 ms per token on Llama-3B at 4K). Each layer adds a few small GPU launches (kernel, tail attention, merge), and with almost no cache to read, launch overhead dominates. Capturing the whole decode step in a CUDA graph is the known fix. *(Done in phase 4: now 13.1 ms, faster than FP16; section 6.12.)*
- **The FP16 page path of the kernel** is about 7% slower than PyTorch's SDPA (57 vs 53 ms per step), so the gains come from reading fewer bytes, not from beating FlashAttention at FP16.
- **Prefill still needs the full FP16 cache for one sequence at a time.** The benchmark measures the decode phase; a server would prefill requests one by one and pack each cache before batching them.

### 8.5 Experiment B: self-recall as the stand-in question

**Design (`mode: recall`).** Before the real question exists, the model is asked to *"list the specific names, numbers, codes, word lists and key-value facts stated in the text above"* and writes 32 tokens with the full FP16 cache. The cache is compressed at the end of that answer, so the observation window is the model's own fact list. The real question then arrives as a second user turn. Same methods and RULER rows as phase 2c (156 prompts per method); FP16, INT3 and INT2 are re-run because the conversation changed. For every prompt we record whether the recall already contained the answer.

**No leakage:** the recall contained an answer in only 1 to 2% of prompts, so the scores reflect the compressed context, not the model's notes.

![12.5% memory under four question settings: FP16, SnapKV and our hybrid](figures/fig_question_settings.png)

**RULER at 12.5% memory under four settings** (same 156 prompts; hybrid = `q4_25_i2_cap125` for the 3B models, `u2_cap125_qa` for Llama-8B):

| | Setting | FP16 | SnapKV | Hybrid |
|---|---|---|---|---|
| Llama-3B | question known / hidden / probe / **recall** | 86 / 86 / 84 / **82** | 74 / 23 / 50 / **55** | 84 / 58 / 67 / **67** |
| Qwen-3B | question known / hidden / probe / **recall** | 85 / 85 / 85 / **83** | 57 / 19 / 35 / **46** | 80 / 51 / 67 / **66** |
| Llama-8B | question known / hidden / **recall** | 95 / 95 / **94** | 82 / 30 / **56** | 93 / 74 / **77** |

| Paired comparison (recall setting) | Llama-3B | Qwen-3B | Llama-8B |
|---|---|---|---|
| Best hybrid − SnapKV, 12.5% | **+14.7** [+9.2, +20.7] | **+19.9** [+13.8, +26.0] | **+21.0** [+15.0, +27.5] |
| `sq25_i3` − SnapKV, 6.25% | +19.0 [+13.5, +24.8] | +19.6 [+13.8, +25.9] | — |
| SnapKV 12.5%: recall − question hidden | **+31.8** [+24.7, +39.1] | **+26.4** [+19.2, +33.7] | **+25.9** [+19.0, +33.1] |
| Best hybrid − FP16 (same conversation) | −12.4 [−18.6, −6.3] | −17.5 [−23.9, −11.8] | −16.9 [−23.3, −11.0] |
| Question-ranked tiers (no deletion) − INT3 | −1.7 (not significant) | −6.1 [−10.6, −1.8] | +0.2 (not significant) |

**What it shows:**
1. **Self-recall helps deletion-heavy methods a lot:** SnapKV gains 26 to 32 points over plain agnostic mode. It is about as good as the generic probe, a little better for the heaviest deletion.
2. **Hybrids still beat SnapKV by 15 to 21 points** with recall.
3. **No stand-in question comes close to the real one:** at 12.5% the best hybrid stays 12 to 18 points below FP16 on the same conversation, while with the real question it matched FP16.
4. **Methods that don't delete don't need any of it:** question-ranked tiers stay within 0 to 6 points of INT3 in every setting.
5. **The two-turn conversation itself costs FP16 1 to 4 points** (Llama-3B 85.6 → 81.6), so recall is not free even before compression.

### 8.6 Phase 3 conclusion

- **The systems claim now holds end to end:** with the kernel inside the model, INT4 keeps full accuracy on all three models and raises decode throughput on one L40S by **1.9 to 4.1× over FP16** at medium and long contexts, mainly because 4 to 8× more sequences fit, and partly because each step is faster.
- **The accuracy thesis survives a stronger stand-in question:** a better guess at the question helps eviction, but deleting still needs the real question. Storing at INT4 needs no guess at all.

---

## 9. Phase 4 (30 Nov): answering the Evaluation 2 feedback

### 9.1 The feedback, and what we did with it

After Evaluation 2, the course staff posted three suggestions:

1. *"The fused kernel should be placed inside the complete model and evaluated for end-to-end speed, batch capacity and real memory savings."*
2. *"When the question is not known in advance, the proposed model-generated summary can be tested as a better signal for selecting important cache content."*
3. *"The INT3 path, lower register usage and a full-decode CUDA graph can be developed further to improve the kernel performance."*

| Feedback | Status | Where |
|---|---|---|
| 1. Kernel inside the full model | **Done in phase 3**, extended here with INT3 and the CUDA graph | Chapter 8; sections 6.11, 6.12, 9.3 |
| 2. Model-generated summary as the signal | Done in phase 3 (32 tokens); phase 4 adds a per-task analysis, 64- and 128-token summaries, and a scorer that reads the whole summary | 9.5 |
| 3a. INT3 path | **Done**: kernel, correctness, speed, end-to-end accuracy and throughput | 6.9, 9.3 |
| 3b. Lower register usage | **Done**: 864-configuration sweep plus Nsight. Capping registers backfires; the real limit is instruction throughput | 6.10 |
| 3c. Full-decode CUDA graph | **Done**: the whole step captured and replayed; batch 1 is now faster than FP16 on the 3B models | 6.12 |
| (our addition) Energy per token | **Measured** with the GPU's energy counter: less energy per token than FP16 everywhere except Llama-8B at batch 1 (a tie, within 4%) | 9.6 |

### 9.2 How it ran

- **Checked access first:** the reservation was active until 15 December, node13 was idle, and a test job got an L40S in seconds.
- **node13's local disk had been wiped**, so the first job reinstalled everything from scratch: Python environment, PyTorch 2.11, transformers 5.19 and the three models. The pinned versions made it the same environment as before.
- **Code first, GPU second:**
  - 16 new CPU tests (INT3 packing and kernel, INT3 inside the model, the fixed-shape step token for token against normal decoding);
  - the existing 174 + 36 tests;
  - a simulated run of the job script to check step order and resuming.
- **3 chained jobs** (29 to 30 November), then one follow-up job (30 November) for the full-summary window. **0 errors**; the only out-of-memory rows are the deliberate largest-batch probes.
- **One energy job** (30 November, 48 minutes): 274 measurements (270 completed, 4 out-of-memory probes), 0 errors, no other process on the GPU, clocks steady at 2,520 MHz (section 9.6).

### 9.3 INT3 end to end

The INT3 kernel (section 6.9) inside the whole model, same method as phase 3: real RULER prompts, real packed bytes.

**Accuracy:**

| Model | FP16 | INT4 + kernel | **INT3 + kernel** | INT3 kernel = unpack path (same tokens) |
|---|---|---|---|---|
| Llama-3.2-3B | 84.8 | 83.8 | **84.9** | 103 / 104 prompts |
| Qwen2.5-3B | 85.9 | 86.6 | **86.2** | 103 / 104 |
| Llama-3.1-8B | 94.9 | 94.9 | **94.6** | 78 / 78 |

**INT3 is lossless on all three models.** The differences from FP16 (+0.1, +0.3, −0.3) are within noise.

**Best throughput** (tokens/s at the largest batch that fits; batch in brackets):

| Model, context | FP16 | INT4 + kernel | **INT3 + kernel** |
|---|---|---|---|
| Llama-3B, 4K | 1,175 (64) | 2,180 (128) 1.86× | **2,216 (128) 1.89×** |
| Llama-3B, 16K | 302 (16) | 640 (32) 2.12× | **718 (64) 2.38×** |
| Llama-3B, 30K | 159 (8) | 410 (32) 2.58× | 391 (32) 2.46× |
| Qwen-3B, 16K | 791 (32) | 2,013 (128) 2.54× | 1,949 (128) 2.46× |
| Qwen-3B, 30K | 509 (32) | 1,021 (64) 2.01× | 1,024 (64) 2.01× |
| Llama-8B, 4K | 644 (32) | 1,585 (128) 2.46× | 1,615 (128) 2.51× |
| Llama-8B, 16K | 166 (8) | 464 (32) 2.80× | 453 (32) 2.73× |
| Llama-8B, 30K | 86 (4) | 234 (16) 2.72× | 236 (16) 2.74× |

![INT3 end to end: lossless accuracy, INT4-level throughput at 25% memory](figures/fig_4d_int3_end_to_end.png)

- **The cache is 25 to 27% of FP16 for INT3** (the FP16 sinks and tail add a little at 4K), against 32 to 33% for INT4.
- **Throughput is the same as INT4** (1.9 to 2.7× FP16), because the kernel is limited by unpacking work (section 6.10), not bytes.
- **The extra capacity shows when it crosses a batch size.** The test doubles the batch, so a 20% memory saving only counts when it makes the next doubling fit: Llama-3B at 16K went from batch 32 (INT4) to batch 64 (INT3), 2.38× vs 2.12× FP16.

**What it means:** INT3, the most accurate format per byte in all of phases 2a to 2c, now has a fast path. The practical recommendation for the question-agnostic case becomes **uniform INT3 with the kernel**: FP16 accuracy, a quarter of the memory, and 1.9 to 2.7× FP16 throughput, with no ranking and no question needed.

### 9.4 The kernel improvements (summary)

The details are in sections 6.10 and 6.12:

- **Registers:**
  - Capping registers raises occupancy but causes spills and makes the kernel 10 to 30% slower.
  - 2 warps per block (with more splits) is 1.23 to 1.48× faster than the default on every shape. The kernel per layer then runs 2.4 to 3.4× faster than FP16 attention.
  - Nsight: the faster configuration has *lower* achieved occupancy (15% vs 19.5%). The limit is instruction throughput, not latency hiding.
- **Full-decode CUDA graph:**
  - At batch 1, our path goes from 1.6× *slower* than FP16 to **1.4 to 1.7× faster** on both 3B models, and ties on Llama-8B, whose weight reads alone take ~21.5 ms per step.
  - The best throughput with the graph is 1.3 to 2.9× FP16's best.

### 9.5 The model-generated summary as the selection signal

**Recap of phase 3 (32-token summary):** before the question, the model writes a 32-token list of the facts it saw. The cache is compressed using that list as the "question", and then the real question arrives. That summary contained the answer in only 1 to 2% of prompts, so it acted purely as a **selection signal**. It lifted SnapKV by 26 to 32 points over compressing blind, but stayed 12 to 18 points below FP16.

#### 9.5.1 Which tasks the summary rescues

This uses the phase 3 data only (no new GPU time), splitting the 13 RULER tasks into five groups. SnapKV at 12.5%, three models pooled:

![What a self-generated summary rescues, by task type](figures/fig_4f_recall_by_task.png)

| Task group | Question known | Question hidden | **32-token summary** | Why |
|---|---|---|---|---|
| Single-fact retrieval (`niah_single`, multiquery, multivalue) | 82 | 28 | **77** | The summary names the special number or key, so its tokens get high scores |
| Multi-hop tracing (`vt`) | 92 | 23 | **82** | The summary lists the variable assignments; the chain survives |
| A fact among many similar keys (`niah_multikey`) | 58 | 10 | 30 | Dozens of near-identical keys; 32 tokens can't list them all, and the summary can't know which one will be asked |
| Word aggregation (`cwe`, `fwe`) | 59 | 39 | 47 | Answers depend on counting over the whole list; the extra conversation turn also costs FP16 points here |
| Free-form questions (`qa_1`, `qa_2`) | 62 | 22 | **15** | The answer is a sentence-level fact in one of many documents; a list of "names, numbers, codes" doesn't point at it |

The same pattern holds on each model separately. Tables are in `Recall_by_task_analysis.md` in the results zip.

**What it means:** a self-generated summary works when it can **name** the fact the question will need: a code, a number, a variable. It can't when the question is about something the model had no reason to list.

#### 9.5.2 Longer summaries: 64 and 128 tokens

Same prompts, same methods, with the model allowed 64 or 128 tokens. On Llama-3B and Llama-8B, a longer summary changed little: every method stayed within ±5 points, and almost every paired interval includes 0. On Qwen, SnapKV gained +12.8 [+7.4, +18.2] at 64 tokens but nothing at 128 (−0.9).

**The catch we found:** longer summaries start to **contain the answer itself**. The model copies the needle's value into its list: "Special Magic Number: 1229419". The share of prompts whose summary contains an answer string:

| | 32 tokens (phase 3) | 64 tokens | 128 tokens |
|---|---|---|---|
| Llama-3B | 1–2% | 20% | 37% |
| Qwen-3B | 1–2% | 42% | 57% |
| Llama-8B | 1–2% | 14% | 21% |

The check is a plain text match, so some word-list hits are loose, but in the retrieval tasks they are real: the exact number appears in the summary.

#### 9.5.3 Letting the scorer read the whole summary (follow-up run)

SnapKV scores the cache with the **last 32 queries** before the compression point. With a 128-token summary, the scorer saw only the summary's last quarter. The follow-up run widened that window to 128 queries, so the scorer reads the whole summary. Same summaries (identical text), same 156 prompts.

![Question settings at 12.5% memory, including longer summaries and the full-summary window](figures/fig_4e_question_settings_with_summaries.png)

| 12.5% memory | Known | Hidden | 32 tokens | 128 tokens, window 32 | **128 tokens, window 128** |
|---|---|---|---|---|---|
| Llama-3B, SnapKV | 73.6 | 22.7 | 54.5 | 52.2 | 55.2 |
| Llama-3B, hybrid `u2_cap125_qa` | 81.4 | 63.2 | 69.2 | 69.1 | 67.4 |
| Qwen-3B, SnapKV | 57.2 | 19.4 | 45.8 | 44.9 | **59.7** |
| Qwen-3B, hybrid `q4_25_i2_cap125` | 80.3 | 51.4 | 65.8 | 67.0 | 65.4 |
| FP16, same conversation (Llama / Qwen) | 85.6 / 84.8 | | 81.6 / 83.3 | 81.0 / 79.9 | 81.0 / 79.9 |

At first sight, the wider window lifts SnapKV on Qwen by **+14.8 [+9.1, +20.8]**. **Splitting the prompts by whether the summary contained the answer** shows where that comes from:

| Qwen-3B, SnapKV 12.5% | Prompts | Window 32 | Window 128 | Difference |
|---|---|---|---|---|
| Summary contains the answer | 89 | 68.6 | 90.0 | **+21.4** [+12.9, +30.3] |
| Summary does not contain it | 67 | 13.4 | 19.4 | +6.0 [+1.5, +11.9] |

SnapKV always keeps its observation window verbatim. With a 128-query window, it keeps the **whole summary**, including the answer the model wrote into it. Most of the gain comes from the model reading its own note, not from better selection.

Where the summary doesn't hold the answer, the better signal is worth only about +6 points (Qwen; +5.8, not significant, on Llama). On those prompts every compressed method stays well below FP16: SnapKV 13 to 43 and hybrids 29 to 63, against FP16's 64 (Qwen) and 79 (Llama) on the same prompts.

**The page-level hybrids barely move** (−4.5 to +0.8 in either group, no interval clearly away from 0). On prompts whose summary holds the answer they score 85 to 90 with either window, so the summary survives their compression anyway, and they depend little on the ranking, as phase 2c found. The token-level hybrid `sq50_i3` keeps a SnapKV-style observation window too, so on Qwen it shows a smaller version of SnapKV's leak effect (+7.0 [+1.6, +13.3] where the answer leaked; +0.1 where it didn't).

#### 9.5.4 What we conclude about point 2

1. **A short summary is a real selection signal.** 32 tokens, essentially no answer leakage: SnapKV +26 to +32 over compressing blind; hybrids still +15 to +21 better than SnapKV.
2. **It works for facts it can name** (single facts, variable chains), **not for free-form questions or facts among many similar keys.**
3. **Making the summary longer mostly turns it into a note of the answer.** That helps only if the note is kept and happens to contain the asked fact. As a *selection signal* the extra length adds little (+6 at best where no answer leaked).
4. **No summary closes the gap.** At 12.5% memory, every compressed method stays 12 to 18 points below FP16 in the same conversation, whatever the summary.
5. **When the question is unknown, quantize instead of deleting.** Uniform INT3 needs no question, no summary and no ranking; with the INT3 kernel it is lossless at 25% memory and 1.9 to 2.7× faster. Below INT2's cost, the hybrid is still the most robust choice.

### 9.6 Energy per generated token (measured)

**Why:** our speed argument is "fewer bytes per token". Moving bytes from DRAM costs energy, so the same argument predicts **less energy per token**. Until now that was a prediction. Here it is measured.

**How we measured it** (`scripts/p4_energy.py`, `kvstudy/energy.py`):
- **The meter:** NVML's board energy counter (the library `nvidia-smi` reads). It counts millijoules used by the whole GPU card since the driver loaded. We read it before and after a run: **energy per token = (after − before) / tokens generated**.
- **A cross-check:** a background thread also read instantaneous power every 50 ms. Its average agreed with the counter within 5% in every one of the 270 runs.
- **What runs:** the same decode step as section 6.12, with a random cache in the real layout:

| Format | What it is |
|---|---|
| `fp16_eager` | FP16 cache, SDPA (FlashAttention), launched op by op: **the baseline** |
| `fp16_graph` | FP16 cache, whole step in a CUDA graph (masked SDPA, so no FlashAttention) |
| `fused_u4_graph` | Packed INT4 pages + our kernel, whole step in a CUDA graph |
| `fused_u3_graph` | Packed INT3 pages + our kernel, whole step in a CUDA graph |

- **Grid:** 3 models × contexts 4K and 16K × batch 1, 8, 16, 32 (stopping at out-of-memory) × 4 formats × **3 rounds**. That came to 274 measurements (270 completed, 4 out-of-memory probes; a format stops at the batch where it runs out), about 6 seconds of decoding each.
- **Fairness:**
  - The order of the formats is rotated every round, so warm-up or a hotter GPU doesn't favour one.
  - Every row records temperature, SM clock and any other process on the GPU. Result: **no other process in any row**; the clock stayed at 2,520 MHz (2,505 MHz in the 4 rows that touched the 350 W power limit); 48 to 70 °C.
  - The spread across the 3 rounds was **under 6%** (usually under 3%).
  - "vs FP16" divides by the **better** of the two FP16 formats at the same batch (that is `fp16_eager` everywhere except Qwen at 4K, batch 1).
- **Idle power:** measured for 8 seconds before each context. It was 82 to 95 W, much more than the 33 W of a cold, unused card, because the GPU stays at full clock while a program holds it. "Above idle" subtracts that floor.

**Result 1: at the same batch, our path uses less energy per token** (mJ/token = millijoules per generated token; lower is better; INT3 shown, INT4 within 0 to 5%):

| Model, context | Batch 1 | Batch 8 | Batch 16 | Batch 32 |
|---|---|---|---|---|
| Llama-3B, 4K | 3,619 → 3,208 (**1.13×**) | 553 → 514 (1.08×) | 392 → 334 (1.17×) | 360 → 246 (**1.46×**) |
| Llama-3B, 16K | 4,140 → 3,708 (1.12×) | 1,131 → 862 (1.31×) | 982 → 683 (**1.44×**) | FP16 out of memory; ours 554 |
| Qwen-3B, 4K | 3,998 → 3,239 (**1.23×**) | 528 → 441 (1.20×) | 300 → 254 (1.18×) | 181 → 162 (1.12×) |
| Qwen-3B, 16K | 4,246 → 3,338 (**1.27×**) | 667 → 548 (1.22×) | 447 → 365 (1.22×) | 365 → 275 (**1.33×**) |
| Llama-8B, 4K | 6,607 → 6,870 (0.96×) | 1,001 → 971 (1.03×) | 651 → 582 (1.12×) | 528 → 400 (**1.32×**) |
| Llama-8B, 16K | 7,366 → 7,331 (1.00×) | 1,686 → 1,368 (**1.23×**) | FP16 out of memory; ours 971 | FP16 out of memory; ours 750 |

(Each cell: FP16 → INT3 + kernel + graph, then how many times less energy.)

![Energy per token vs batch at 16K: FP16 vs INT4 and INT3 with the kernel](figures/fig_4g_energy_per_token_16k.png)

**Result 2: at each format's best batch, our path gets 1.1 to 2.3× more tokens per joule:**

| Model, context | FP16 best | INT4 + kernel best | INT3 + kernel best | Gain (INT4) |
|---|---|---|---|---|
| Llama-3B, 4K | 2.8 tokens/J (batch 32) | 4.2 (32) | 4.1 (32) | **1.50×** |
| Llama-3B, 16K | 1.0 (16) | 1.9 (32) | 1.8 (32) | **1.86×** |
| Qwen-3B, 4K | 5.5 (32) | 6.2 (32) | 6.2 (32) | 1.13× |
| Qwen-3B, 16K | 2.7 (32) | 3.7 (32) | 3.6 (32) | 1.33× |
| Llama-8B, 4K | 1.9 (32) | 2.6 (32) | 2.5 (32) | 1.35× |
| Llama-8B, 16K | 0.6 (8) | 1.4 (32) | 1.3 (32) | **2.30×** |

![Best tokens per joule each format reaches](figures/fig_4h_tokens_per_joule.png)

**Why it comes out this way:**
1. **Energy follows time, and power barely moves.** The card draws 180 to 350 W whatever the format. At large batches the saving equals the speed-up (Llama-3B 16K batch 16: 1.44× less energy, 1.61× faster).
2. **At batch 1 the saving is smaller than the speed-up.** FP16 op by op leaves the GPU waiting between launches, so it draws less power (Qwen: 184 W vs our 244 W). Our CUDA graph keeps the GPU busy. Above idle, the energy at batch 1 is almost the same for both (Llama-3B 4K: 2,179 vs 2,140 mJ/token). **The batch-1 saving comes from finishing sooner and paying the idle floor for less time**, not from doing less work.
3. **The biggest gains come from fitting more sequences.** Batching is the strongest energy lever of all: from batch 1 to batch 32 (where it fits), energy per token falls 7 to 22×, because the weights are read once per step and shared by every sequence. At 16K, FP16 runs out of memory at batch 32 (3B) or batch 16 (8B); our cache doesn't. That is where the 1.86× and 2.30× come from.
4. **Llama-8B at batch 1 is a tie** (0.96 to 1.00×): reading 16 GB of weights per step dominates, exactly as in the speed results (section 6.12).
5. **INT3 uses about the same energy as INT4** (within 5%, usually slightly more). It saves memory, not energy: it reads fewer bytes but does more unpacking work, and the kernel is limited by instructions (section 6.10).
6. **`fp16_graph` is the worst format by far** (3 to 14× more energy than `fp16_eager` at batch 8 and above). Masked SDPA can't use FlashAttention and is slow at long contexts. It is not a fair baseline, which is why every ratio uses the better FP16.

**Compared with our prediction:** section 10.5 used to predict savings "roughly in line with the throughput gain (1.9 to 4×)". The measured gain is **1.1 to 2.3×**. It is lower because:
- this test stops at batch 32, while phase 3's 4× came from batches of 64 to 128;
- the FP16 baseline here is stronger (FlashAttention at every batch);
- power is not quite constant (point 2).

**What it means:** the memory saving does turn into an energy saving. It is largest where the cache is the bottleneck (long contexts, many users). It disappears where the weights are the bottleneck (a large model at batch 1).

### 9.7 Phase 4 conclusion

| Feedback point | Answer from our data |
|---|---|
| Kernel inside the model | Done (phase 3); now with INT3 (lossless, 25% memory) and a CUDA graph (faster than FP16 even at batch 1 on the 3B models) |
| Model-generated summary | Helps eviction when it can name the fact (+26 to +32 for SnapKV); longer summaries mostly leak the answer; no summary closes the 12 to 18 point gap to FP16; quantizing needs no summary |
| INT3, registers, CUDA graph | INT3: done, lossless, INT4 speed at 25% memory. Registers: capping them hurts; 2 warps is 1.23 to 1.48× faster; the limit is instructions, not occupancy. CUDA graph: batch 1 goes from 1.6× slower to 1.4 to 1.7× faster than FP16 (3B models) |
| Energy (our addition) | Measured: 1.03 to 1.5× less energy per token than FP16 at the same batch (Llama-8B at batch 1: a tie, within 4%); 1.1 to 2.3× more tokens per joule at each format's best batch |

---

## 10. What it all adds up to

### 10.1 The thesis

*Delete only what the memory budget forces you to delete, quantize the rest, and fuse the unpacking into attention.*

| Situation | Best strategy (our data) | Evidence |
|---|---|---|
| Memory ≥ 25% of FP16 | **Uniform INT3 (or INT4).** FP16 accuracy; needs no ranking and no question. With the INT3 kernel: lossless with real packed bytes, 25% memory, 1.9 to 2.7× FP16 throughput | Phases 2a–2c (simulated), phase 4 (real, end to end) |
| 12.5%, question known | **Hybrid** (select with the question, store at INT3/INT4). FP16 level on both Llama models; +10 to +23 over SnapKV | Phase 2b |
| 12.5%, question unknown | **Hybrid.** +34 to +46 over SnapKV; still 20 to 30 below FP16 | Phase 2c |
| Question unknown, with a stand-in | A short self-summary helps eviction (+26 to +32 for SnapKV) when it can name the fact; longer summaries mostly leak the answer; no stand-in closes the 12 to 18 point gap | Phases 2c, 3, 4 |
| Any budget | Deleting most tokens only works if the question is known | Phases 1, 2c |
| Energy | **The same design saves energy.** 1.03 to 1.5× less energy per token at the same batch; 1.1 to 2.3× more tokens per joule at the best batch; largest at long contexts, none for a large model at batch 1 | Phase 4 (measured, NVML) |
| Speed | **A fused kernel is required.** Unpacking first is 2 to 90× slower per layer and ~24× slower end to end. With kernel v2 in the model: 1.9 to 4.1× FP16 throughput (4 to 8× more sequences fit). With the whole-step CUDA graph: faster than FP16 even at batch 1 on the 3B models | Phases 2a, 2b, 3, 4 |

### 10.2 The story arc in eight steps

1. **Phase 1:** eviction loses facts because they look unimportant until they're needed, and perplexity hides it. Proposal: store instead of delete, plus a fused kernel.
2. **Phase 2a:** tiers ranked by past attention lose to plain uniform quantization; the signal is no better than random. Kernel v1 is correct but limited by load instructions.
3. **Phase 2b:** rank with the question and tiers recover; select-then-quantize hybrids reach FP16 accuracy at 8× compression. Kernel v2 beats FP16 by up to 2.4× per layer.
4. **Phase 2c:** without the question, deletion collapses and storing degrades gracefully. The more a method deletes, the more it depends on the question.
5. **Phase 3:** inside the model, the kernel matches the unpack path, INT4 stays lossless, and decoding is 1.9 to 4.1× faster than FP16 because 4 to 8× more sequences fit. A self-generated stand-in question helps eviction but doesn't replace the real one.
6. **Phase 4, kernel:** INT3 gets a fast path (lossless, 25% memory). Capping registers backfires; the kernel is instruction-bound. One CUDA graph per step makes even batch 1 faster than FP16. Measured energy per token falls with it (1.1 to 2.3× more tokens per joule).
7. **Phase 4, signal:** a short summary is a real signal for facts it can name; longer summaries mostly copy the answer; quantizing needs no signal at all.
8. **Thesis:** delete only what the budget forces; quantize the rest; fuse the unpacking into attention.

### 10.3 What we can claim, and what we can't

**Can claim:**
- **The accuracy study:** controlled matched-memory comparisons of eviction, uniform quantization, tiers and hybrids on three models, with paired 95% confidence intervals.
- **The explanations:** the ranking-signal ablation and the needle-precision trace, which explain why tiers failed and then worked; the deletion-sensitivity finding (phase 2c); the per-task analysis of self-generated summaries, including the leakage effect of longer ones.
- **Replications:** Expected Attention (94.9 vs 94.7) and the "more tokens, lower precision" gap (+20.8 vs +14.7).
- **The kernel itself:** a fused Triton decode kernel with FP16, INT8, INT4, **INT3** and INT2 pages. It was profiled, fixed and tuned, and is **2.4 to 3.4× faster than FP16 attention** per layer.
- **End to end on one L40S:**
  - the same answers as the unpack path;
  - lossless INT4 and INT3 on three models;
  - 1.9 to 4.1× FP16 decode throughput with 4 to 8× larger batches;
  - with the whole-step CUDA graph, **1.4 to 1.7× faster than FP16 at batch 1** on the 3B models;
  - **measured energy:** 1.03 to 1.5× less energy per token than FP16 at the same batch, and 1.1 to 2.3× more tokens per joule at each format's best batch.

**Can't claim:**
- That the hybrid design is new (RDKV and HqeKV published it).
- Real memory savings *in the accuracy runs of phase 2* (simulated quantization). The end-to-end runs of phases 3 and 4 do use real packed bytes.
- A faster prefill, or a lower prefill memory peak (prefill is unchanged).
- That a model-generated summary solves the question-agnostic case (it doesn't).
- That our follow-up test shows robustness to new questions (it was too easy).
- The cause of the HF quantized cache failing on Qwen (likely per-token keys; not proven).
- **Energy beyond what we measured:** GPU board energy only (not the CPU, host memory or cooling), one GPU type, batch up to 32, clocks not locked.

### 10.4 Limitations

- **Models and contexts:** two 3B models plus one 8B; RULER at 4K and 16K (8K for one replication); end-to-end runs up to 30K tokens.
- **One GPU type** (L40S, sm_89). The kernel's best settings (2 warps per block) may differ on other GPUs.
- **Tuned kernel settings were measured per layer**, not yet used in the end-to-end runs, so those runs are slightly conservative.
- **Simulation in phase 2:** the phase-2 accuracy runs simulate low-bit storage. The phase-3/4 end-to-end runs confirm INT4 and INT3 are lossless with real bytes, but the hybrids that also delete pages have not been run end to end.
- **Sample sizes:** 156 to 260 RULER prompts per method; differences under about 3 points are often not significant.
- **Approximations:** our SnapKV and H2O are faithful adaptations ("-style"), not the authors' code; kvpress versions were used for the replications.
- **End-to-end speed runs use a random cache** in the real layout. Speed doesn't depend on the values; accuracy was checked separately on real prompts.
- **Energy:** measured as GPU board energy with NVML (not the whole server), with clocks free to change (they stayed at 2,520 MHz), batch capped at 32, and a random cache in the real layout.
- **The `fp16_graph` baseline** uses masked SDPA, which is slower than FlashAttention at long contexts. We compare against FP16 eager (its best) except where stated.

### 10.5 Energy: prediction vs measurement

- **The physics:** in decode, most energy goes into moving data from DRAM (the GPU's main memory), not into arithmetic. Our methods read 3 to 5× fewer cache bytes per token, and the card's power barely changes between formats, so **energy per token follows time per token**.
- **What we predicted** (before measuring): energy per token should fall roughly in line with the throughput gain at long contexts (1.9 to 4×).
- **What we measured** (section 9.6; NVML energy counter, 270 runs, 3 models):
  - 1.03 to 1.5× less energy per token than FP16 at the same batch;
  - **1.1 to 2.3× more tokens per joule** at each format's best batch.
- **Why it is lower than predicted:** the test stops at batch 32, the FP16 baseline uses FlashAttention, and at batch 1 our CUDA graph keeps the GPU busier (higher watts for less time).
- **Where it saves most:** long contexts, many users, smaller models. **Where it saves nothing:** a large model at batch 1, where weight reads dominate.
- **INT3 vs INT4:** the same energy (INT3 up to 5% more). INT3's gain is memory, not energy.
- **Reproduce:** `turing_run.ps1 -Phase4Energy` (one job, ~50 minutes); results in `p4\energy\energy_summary.md`.

### 10.6 What's next

1. **Use the tuned kernel settings** (2 warps per block, more splits) in the end-to-end runs.
2. **Time the deleting hybrids end to end** (`u2_cap125_qa`, `q4_25_i2_cap125`) with the INT3/INT4/INT2 kernel.
3. **Fewer instructions per byte in the kernel:** lookup-table or byte-permute unpacking; integer tensor-core dot products.
4. **Pack the cache during chunked prefill**, to lower the prefill memory peak.
5. **Question-agnostic scoring** that needs no summary (Expected Attention, KVzip-style reconstruction scores), combined with hybrids.
6. **Energy at larger batches** (64 to 128, where our cache fits and FP16 doesn't) and with the tuned kernel settings; whole-server energy with a power meter.
7. **More models and longer contexts** (32K and beyond), and a harder multi-turn test (SCBench-style).

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **Attention** | The operation that lets a token look back at earlier tokens: compare its query with their keys, softmax the scores, average their values |
| **Attention sink** | The first few tokens, which collect a lot of attention without carrying meaning; deleting them breaks the model |
| **AssocGrpGRES** | SLURM's reason when the account's GPU limit is full (other teams using all 4 course GPUs) |
| **Bootstrap (paired)** | Resampling per-prompt differences to get a confidence interval |
| **Budget** | The share of tokens (or bytes) a compressed cache may keep |
| **Chunked prefill** | Reading the prompt in 256-token pieces, so policies can act between pieces |
| **Compress point** | When a question-dependent method decides what to keep: end of the prompt (question-aware) or end of the context (agnostic) |
| **CUDA graph** | A recording of GPU operations replayed without Python or launch overhead; used for fair timing of small kernels, and in phase 4 to capture the whole decode step |
| **Bit plane** | One bit position (or group of bit positions) of every code, stored separately; INT3 = a 2-bit plane + a 1-bit plane |
| **Achieved vs theoretical occupancy** | Theoretical: the most warps an SM could hold given registers and shared memory; achieved: what Nsight measured while running |
| **Decode** | Generating one token per step, each step reading the whole cache |
| **DRAM bandwidth** | How fast the GPU reads its main memory (745 GB/s on the L40S) |
| **Eviction** | Deleting cache entries to stay within a budget |
| **Fake / simulated quantization** | Rounding values exactly as low-bit storage would, but keeping them in FP16; accuracy is real, memory is counted |
| **Fingerprint** | A hash of code, configuration, model and data stored with every result folder; changed code won't resume into an old folder |
| **FP16, INT8/4/3/2** | 16-bit floating point; 8/4/3/2-bit integer codes with a scale and minimum per group |
| **GQA (grouped-query attention)** | Several query heads share one KV head (3 per KV head in Llama-3B, 8 in Qwen-3B) |
| **H2O** | Eviction keeping tokens with the most accumulated attention ("heavy hitters") |
| **Hybrid** | Our phase-2b/2c methods: select which tokens to keep (deleting the rest), and store the kept ones at low precision |
| **KIVI layout** | Keys quantized per channel over groups of tokens, values per token over groups of channels |
| **Key-scale folding** | Multiplying the query by the key scales once, then dotting with integer codes, instead of rebuilding every key |
| **kvpress** | NVIDIA's library of KV-cache compression methods ("presses") with a RULER evaluation |
| **KV cache** | The stored key and value vectors of every past token, in every layer |
| **Log-sum-exp merge** | Combining partial softmax results exactly (running max, sum and output) |
| **Matched memory** | Comparing methods only at the same cache bytes |
| **Memory-bound** | Limited by how fast data arrives from memory, not by arithmetic |
| **mJ/token, tokens per joule** | Energy per generated token in millijoules (lower is better), and its inverse (higher is better) |
| **Needle-in-a-haystack** | A test that hides one fact in long filler text and asks for it |
| **NVML** | NVIDIA's management library (what `nvidia-smi` uses); its board energy counter gives the GPU's energy use in millijoules |
| **Nsight Compute / Systems** | NVIDIA profilers: per-kernel hardware counters / a timeline of all GPU work |
| **Occupancy** | Active warps on an SM as a share of the maximum; limited by registers and shared memory per thread |
| **Page** | 32 consecutive tokens of one KV head, stored at one precision |
| **Perplexity** | exp(average negative log-likelihood) on ordinary text; lower is better; we report the ratio to FP16 |
| **Prefill** | Reading the prompt and filling the cache |
| **Probe** | A fixed generic sentence used as a stand-in question for scoring (phase 2c) |
| **Query-aware / query-agnostic** | Compressing after / before the question is known |
| **Registers** | The fastest per-thread storage on the GPU; using many per thread lowers occupancy |
| **Register cap (`maxnreg`)** | A compiler limit on registers per thread; anything that no longer fits is *spilled* to slow local memory |
| **Register spill** | A value moved out of registers into (slow) local memory because the thread ran out of registers |
| **Self-recall / model-generated summary** | Before the question, the model lists the facts it saw; the cache is compressed using that list as the stand-in question |
| **Observation window** | The last N queries (32 by default) that SnapKV-style scoring uses to rank cached tokens; kept verbatim in the cache |
| **Answer leakage (summary)** | The model's own summary already contains the answer, so it can be read from the summary instead of from the compressed context |
| **RULER** | NVIDIA's long-context benchmark: 13 synthetic tasks (needles, multi-key, variable tracking, word counting, QA) |
| **SDPA** | PyTorch's scaled dot-product attention, which uses FlashAttention-style kernels; our FP16 baseline |
| **SLURM** | The cluster's job scheduler; `sbatch` submits, `squeue` lists, `--dependency=afterany` chains jobs |
| **SM (streaming multiprocessor)** | One of the GPU's 142 (on the L40S) independent processors |
| **SnapKV** | Eviction that keeps what the last prompt tokens (the question) attend to, per KV head |
| **Split-K / Flash-Decoding** | Splitting one head's cache across many thread blocks, then merging exactly |
| **Thread block / warp** | A group of GPU threads on one SM / a sub-group of 32 that executes in lockstep |
| **Tiered cache** | Pages at different precisions (FP16 / INT4 / INT2) by importance |
| **Tokens in flight** | Context length × batch size: the total tokens held in the cache |
| **Triton** | A Python-embedded language for writing GPU kernels |
| **Uniform quantization** | Every page at the same bit width |
| **Warp divergence** | Threads of one warp taking different branches, which serializes them |

---

## 12. References by phase

### Phase 1 (eviction policies, the problem, the proposal)
- StreamingLLM (attention sinks, sink + window): Xiao et al., *Efficient Streaming Language Models with Attention Sinks*, ICLR 2024. https://arxiv.org/abs/2309.17453
- H2O (heavy hitters): Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of LLMs*, NeurIPS 2023. https://arxiv.org/abs/2306.14048
- SnapKV: Li et al., *SnapKV: LLM Knows What You are Looking for Before Generation*, NeurIPS 2024. https://arxiv.org/abs/2404.14469
- K-norm: Devoto et al., *A Simple and Effective L2 Norm-Based Strategy for KV Cache Compression*, EMNLP 2024. https://arxiv.org/abs/2406.11430
- KIVI (2-bit KV quantization layout): Liu et al., ICML 2024. https://arxiv.org/abs/2402.02750
- MiKV (importance-aware mixed precision): Yang et al., *No Token Left Behind*, 2024. https://arxiv.org/abs/2402.18096
- QEvict (FP16/INT2/evicted tiers; the 59.7 → 146.4 ms unpacking slowdown), 2026. Cited from the paper's Table 4.
- WikiText-2 (perplexity text): Merity et al., *Pointer Sentinel Mixture Models*, 2016. https://arxiv.org/abs/1609.07843
- FlashAttention-2: Dao, 2023. https://arxiv.org/abs/2307.08691
- Flash-Decoding (split-K decode attention): Dao et al., 2023. https://crfm.stanford.edu/2023/10/12/flashdecoding.html
- vLLM / PagedAttention: Kwon et al., SOSP 2023. https://arxiv.org/abs/2309.06180
- Hugging Face, *KV cache quantization* (blog). https://huggingface.co/blog/kv-cache-quantization

### Phase 2a (plan, benchmarks, replications)
- RULER: Hsieh et al., *RULER: What's the Real Context Size of Your Long-Context Language Models?*, COLM 2024. https://arxiv.org/abs/2404.06654
- kvpress (NVIDIA; RULER dataset `simonjegou/ruler`). https://github.com/NVIDIA/kvpress
- Expected Attention (replication R1), 2025. https://arxiv.org/abs/2510.00636
- *More Tokens, Lower Precision* (replication R2), EMNLP Findings 2025. https://arxiv.org/abs/2412.12706
- SCBench (follow-up questions break question-aware compression): Li et al., 2024. https://arxiv.org/abs/2412.10319
- ZipCache (saliency-based mixed precision), 2024. https://arxiv.org/abs/2405.14256
- AdaKV (adaptive per-head budgets), 2024. https://arxiv.org/abs/2407.11550
- CriticalKV (output-perturbation-based selection), 2025. https://arxiv.org/abs/2502.03805
- Triton. https://triton-lang.org
- optimum-quanto (backend of Hugging Face's quantized cache). https://github.com/huggingface/optimum-quanto

### Phase 2b (hybrids; what the literature already had)
- RDKV: *Rate-Distortion Bit Allocation for Joint Eviction and Quantization of the KV Cache*, 2026. https://arxiv.org/pdf/2605.08317
- HqeKV: *Towards Hybrid Quantization and Eviction for KV Cache*, ACL Findings 2026. https://aclanthology.org/2026.findings-acl.201.pdf
- Conf-KV: *Confidence-Aware KV Cache Eviction with Mixed-Precision Storage*, 2026. https://arxiv.org/abs/2605.24786

### Phase 2c (query-agnostic compression)
- KVzip: *Query-Agnostic KV Cache Compression with Context Reconstruction*, 2025. https://arxiv.org/abs/2505.23416
- Compactor: *Calibrated Query-Agnostic KV Cache Compression with Approximate Leverage Scores*, 2025. https://arxiv.org/pdf/2507.08143
- TaskPress: *Query-Agnostic KV Cache Compression via Task-Guided Pruning*, 2026. https://arxiv.org/abs/2608.03276
- RestoreKV: *Recovering Full-Cache Behavior Under Aggressive Query-Agnostic KV Cache Eviction*, 2026. https://arxiv.org/abs/2608.01247
- Lookahead Q-Cache: *Consistent KV Cache Eviction via Pseudo Query*, 2025. https://arxiv.org/pdf/2505.20334
- LookaheadKV, 2026. https://arxiv.org/pdf/2603.10899

### Phase 3 (end-to-end decoding; self-generated stand-in questions)
- LORE-KV: *Monte Carlo Estimation for KV Cache Eviction*, October 2026 (scores with the model's own sampled continuations). https://arxiv.org/abs/2610.07643
- QEvict on arXiv: *Recoverable Quantized KV Eviction for Attention-Drift-Robust Long-Context Decoding*, 2026. https://arxiv.org/abs/2608.05326
- KVzap (fast learned approximation of KVzip scores), 2026. https://www.emergentmind.com/topics/kvzap
- *When Does Value-Aware KV Eviction Help?*, 2026. https://arxiv.org/pdf/2605.08234
- KVQuant (key outlier channels; per-channel key quantization). https://arxiv.org/pdf/2401.18079

### Phase 4 (the Evaluation 2 feedback)
- PyTorch, *CUDA Graphs* (capturing and replaying GPU work; the rules a captured step must follow). https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs
- Triton compiler options (`num_warps`, `num_stages`, `maxnreg`). https://triton-lang.org
- NVIDIA, *Nsight Compute: occupancy, launch statistics, speed of light*. https://docs.nvidia.com/nsight-compute/
- KIVI (the INT2 layout our INT3 bit planes extend): Liu et al., ICML 2024. https://arxiv.org/abs/2402.02750

---

## 13. Appendix: method names, files and commands

### 13.1 Method name key

| Name | Meaning |
|---|---|
| `full_fp16` | No compression |
| `u8`, `u4`, `u3`, `u2` | Uniform: every page at that bit width (4 sink tokens and the newest 32 tokens stay FP16) |
| `t16_5_4_20_i2` | Tiered, past-attention ranking: top 5% of pages FP16, next 20% INT4, rest INT2 |
| `…_knorm`, `…_recency`, `…_random` | Same mix, ranked by key norm, recency or random (phase-2a signal ablation) |
| `…_cap19`, `…_cap125` | Lowest pages deleted to stay at 19% / 12.5% of FP16 bytes |
| `q…` (e.g. `q4_50_i2`) | Same idea, ranked by SnapKV score at the end of the prompt (question-aware); `q4_50_i2` = top 50% of pages INT4, rest INT2 |
| `q…_cap125` | Question-aware tiers plus per-KV-head page deletion to 12.5% |
| `u2_cap125_qa` | Uniform INT2 plus question-aware, per-head page deletion to 12.5% |
| `sq50_i3` | Select then quantize: SnapKV keeps 50% of tokens per KV head, stored at INT3 (observation window FP16) |
| `snapkv_style_r0.125` | SnapKV-style eviction keeping 12.5% of tokens |
| `h2o_style_r0.25`, `sink_window_r0.25` | H2O-style / sink + window keeping 25% |
| kvpress `snapkv:0.75` | kvpress SnapKV removing 75% (keeping 25%); `:qa` = question-aware; `:4` = also 4-bit cache |
| `fused_u4`, `fused_u3`, `naive_u3` (phases 3–4) | End-to-end formats: packed pages read by our kernel / unpacked to FP16 each step |
| `*_eager`, `*_graph` (phase 4) | The same decode step run normally / captured once in a CUDA graph and replayed |
| `p4_*_recall64`, `_recall128` | Self-recall with a 64- / 128-token summary (scorer window 32) |
| `p4_*_recall128w` | 128-token summary with the scorer window widened to 128 (reads the whole summary) |
| `fp16_eager`, `fp16_graph`, `fused_u4_graph`, `fused_u3_graph` (energy) | The four formats of the energy test (section 9.6) |

### 13.2 Where the results live (in a download, `turing_results\<date_time>\results\`)

| Folder | Contents |
|---|---|
| `combined\`, `eviction_*_l40s\`, `profile\` | Phase 1 (L40S grid, Nsight) |
| `p2\p2_llama3b`, `p2\p2_qwen3b` | Phase 2a grids |
| `p2\kernels` | Kernel v1 benchmark and Nsight profiles |
| `p2\kvpress\r1_qwen3_8b`, `r2_llama3_8b` | Replications |
| `p2\hf_quant_latency` | Hugging Face quantized cache timings |
| `p2b\p2b_*`, `p2b\kvpress`, `p2b\kernels_v2` | Phase 2b grids, kvpress baselines, kernel v2 (+ Nsight) |
| `p2c_v2\p2c_*` | Phase 2c (agnostic and probe) |
| `p3\e2e_accuracy`, `p3\e2e_speed` | Phase 3A: kernel in the loop (answers per format) and end-to-end speed/memory (one line per model, context, batch, format) |
| `p3\p3_*_recall` | Phase 3B: self-recall runs (each row also stores the model's recall and `recall_has_answer`) |
| `p4\kernel` | Phase 4: INT3 correctness (`correctness.json`), INT3 speed (`int3_speed.csv`), register sweep (`sweep.csv`, `sweep_summary.json`), Nsight profiles |
| `p4\graph` | Phase 4: whole-step CUDA graph vs eager, per model, context, batch, format; `*_graph_check.jsonl` = same-token checks |
| `p4\e2e_speed_int3`, `p4\e2e_accuracy_int3` | Phase 4: INT3 end to end |
| `p4\p4_*_recall64/128/128w` | Phase 4: longer self-recall summaries |
| `p4\energy` | Phase 4 energy: `energy_summary.md`/`.csv` (tables), `<model>.jsonl` (every measurement), `<model>_gpu.json`, `nvidia_smi_before/after.txt` |
| `phase2_report`, `phase2b_report`, `phase2c_report`, `phase4_report` | Generated tables and charts |

Each grid folder has `measurements.jsonl` (one line per case), `manifest.json` (the fingerprint) and `completion.json`.

### 13.3 Commands (PowerShell, inside `kv-cache-eviction-study`)

```powershell
# status, download, cancel
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Status
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Download
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Cancel

# runs
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Phase2      # 5 jobs
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Phase2b     # 5 jobs
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Phase2c     # 3 jobs
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Phase3      # 3 jobs
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Phase4      # 3 jobs (add -Chain 1 to resume)
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Phase4Energy  # 1 job, ~50 min
```

### 13.4 Timeline

| Date | Event |
|---|---|
| Oct | Proposal; baseline and eviction runs on four GPUs |
| 1 to 2 Nov | L40S eviction grid and Nsight; Evaluation 1 presented (2 Nov) |
| 6 Nov | Literature survey; phase 2 design and code; first chain submitted |
| 7 Nov, early | First chain wasted by the offline RULER bug; fixed |
| 7 to 8 Nov | Phase 2a run complete |
| 8 Nov | Phase 2b designed, tested and submitted |
| 9 Nov | Kernel benchmark crash fixed mid-chain (graph-safe launcher); phase 2b complete; literature check (RDKV, HqeKV) |
| 9 Nov, evening | Phase 2c submitted; whitespace-trimming bug found and fixed; resubmitted |
| 10 Nov, morning | Phase 2c complete; literature re-check (LORE-KV, QEvict, KVzap) |
| 10 Nov, 11:10 to 17:40 | Phase 3: kernel inside the model (accuracy, speed, memory) and self-recall, complete |
| 17 to 21 Nov | Evaluation 2 deck and explainer; phases 1 to 2c pushed to GitHub (branch `phase-2`) |
| 29 Nov | Evaluation 2 feedback received; access checked (node13 idle, reservation until 15 Dec, `/scratch` wiped); phase 4 written and CPU-tested; 3 jobs submitted |
| 30 Nov, morning | Phase 4 complete (INT3 kernel, register sweep, CUDA graph, longer summaries), 0 errors |
| 30 Nov, midday | Follow-up: scorer window widened to the whole summary; answer-leakage analysis |
| 30 Nov, afternoon | Energy per token measured (NVML, 270 runs, 48 minutes, 0 errors) |
