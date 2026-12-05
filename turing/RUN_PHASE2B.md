# Phase 2b on Turing

Phase 2 showed that ranking pages by past attention does not make mixed precision pay off, and that the fused
kernel is limited by load instructions. Phase 2b tests the two fixes. It reuses everything phase 2 installed on
node13 and writes only to `/scratch/<user>_kv_evict/p2b/`, so phase-2 results are never touched.

## Start it (PowerShell, inside `kv-cache-eviction-study`)

```powershell
Expand-Archive -Force $HOME\Downloads\Team20_phase2b_patch.zip -DestinationPath .
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Phase2b
```

5 chained 6-hour jobs (about 24 GPU-hours of work). `-Status`, `-Download` and `-Cancel` work as before.

## What runs, in priority order

| # | Step | Output (`p2b/`) | Question |
|---|---|---|---|
| 1 | Kernel v2 vs v1 vs unpack-then-attend vs FP16; eager and CUDA-graphed | `kernels_v2/` | Does fixing the load pattern turn fewer bytes into speed? |
| 2 | Both 3B models, rounds 1-4: 23 methods on RULER, plus needle and follow-up | `p2b_llama3b/`, `p2b_qwen3b/` | Do question-aware tiers or select-then-quantize beat uniform / SnapKV at matched memory? |
| 3 | kvpress baselines on the 3B models (Expected Attention, SnapKV, CriticalKV, K-norm, StreamingLLM; quanto INT4/INT2) | `kvpress/` | Literature baselines on our models |
| 4 | Llama-3.1-8B, 13 methods | `p2b_llama8b/` | Does it hold at 8B? |
| 5 | 3B models, rounds 5-10 | same | Full sample counts (paired with phase 2: same prompts) |
| 6 | Nsight Compute on kernel v2 | `kernels_v2/profiles/` | Is v2 memory-bound now? |

## New method names

| Name | Family | Meaning | Bytes vs FP16 |
|---|---|---|---|
| `q16_5_4_20_i2` | tiered_qa | the phase-2 mix, but pages ranked by SnapKV score at the end of the prompt | 0.26 |
| `q4_50_i2`, `q4_30_3_40_i2` | tiered_qa | top 50% of pages per KV head INT4, rest INT2 / 30% INT4, 40% INT3, rest INT2 | 0.25 |
| `q3_50_i2`, `q4_20_i2` | tiered_qa | top 50% INT3 / top 20% INT4, rest INT2 | 0.22 / 0.21 |
| `q16_5_i2_cap125`, `q4_25_i2_cap125`, `u2_cap125_qa` | hybrid (pages) | question-aware tiers plus deletion of pages, chosen per KV head, to 12.5% | 0.125 |
| `sq75_i3` | hybrid | SnapKV keeps 75% of tokens per KV head, stored at INT3 | 0.19 |
| `sq50_i3`, `sq40_i4`, `sq66_i2` | hybrid | keep 50% at INT3 / 40% at INT4 / 66% at INT2 | 0.125 |
| `sq25_i3`, `sq20_i4`, `sq33_i2` | hybrid | keep 25% / 20% / 33% | 0.0625 |
| `snapkv_style_r0.0625` | eviction | SnapKV keeping 6.25% (new, tighter budget) | 0.0625 |

Anchors re-run for a self-contained comparison: `full_fp16`, `u4`, `u3`, `u2`, `t16_5_4_20_i2`, `snapkv_style_r0.25`, `snapkv_style_r0.125`.

## Notes for the slides

- **Accuracy runs simulate low-bit storage** exactly as before. INT3 hybrids have no kernel (the kernel packs 2, 4 and 8 bits).
- **Question-aware methods see the question.** They are compared with question-aware SnapKV; the follow-up test
  (a second question about a different fact) shows what that costs.
- **Kernel v2:** each packed byte is read once, as 32-bit words (148 to 21 load instructions per iteration in the
  PTX), value scales are read once per group, and every precision pool gets its own split size. `fused_v1_ms`
  keeps the phase-2 kernel for comparison.

## If something goes wrong

| Symptom | Fix |
|---|---|
| `[FAIL] phase 2 setup not found` | node13's /scratch was wiped: run `-Phase2 -Chain 1` once (reinstalls), then `-Phase2b` |
| `kernel v2 bench failed` | The accuracy steps still run; send me the log |
| A job ends after a minute or two | Run the error check and send me the output |
