# Phase 2 on Turing: one command, all the numbers

## Start it (Windows PowerShell, inside the unzipped `kv-cache-eviction-study` folder)

```powershell
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Phase2
```

- This submits **5 chained 6-hour jobs** (estimated total about 20 GPU-hours, plus margin); each starts when the previous one ends. For a different number, add `-Chain N`.
- No password is needed: the SSH key from last time is reused.
- **Leave the window open.** After each job finishes it downloads what is ready to `turing_results\<date_time>\`. Closing the window does not stop the jobs; download later with `-Download`.
- Other commands work as before: `-Status`, `-Download`, `-Cancel`, `-NoWait`.
- **Do not change the code while the chain runs.** Every result folder is fingerprinted with the code, and changed code refuses to resume.

## What runs, in priority order (resumable; a short chain still leaves usable results)

| # | Step | Output (on node13 `/scratch/<user>_kv_evict/p2/`) | Answers |
|---|---|---|---|
| 0 | Setup once: optimum-quanto, a separate kvpress environment (it needs transformers < 5.3), Llama-3.1-8B, Llama-3-8B, Qwen3-8B, RULER 4K/8K/16K | — | — |
| 1 | Kernel correctness + microbenchmark: fused Triton kernel vs unpack-then-SDPA vs FP16 SDPA; 3 model shapes × 4K–128K tokens × batch 1/8 × 9 precision mixes | `kernels/` | H6: how much faster our kernel is than "convert back, then attend"; % of 745 GB/s |
| 2 | Llama-3.2-3B and Qwen2.5-3B, first round of every method: needle (4K/16K/30K), follow-up question, perplexity, RULER (4K/16K, 13 tasks) | `p2_llama3b/`, `p2_qwen3b/` | H1–H5 at matched bytes |
| 3 | R1: Qwen3-8B RULER 4K, Expected Attention vs SnapKV (published 94.7 vs 55.7) · R2: Llama-3-8B RULER 8K, 512 FP16 tokens vs 2,048 4-bit tokens (published 67.5 vs 82.2) | `kvpress/r1_qwen3_8b`, `kvpress/r2_llama3_8b` | Replication |
| 4 | R4: Hugging Face quantized cache (quanto INT4/INT2) vs FP16, end-to-end decode, Llama-3.1-8B and Llama-3.2-3B | `hf_quant_latency/` | The slowdown of unpacking every step |
| 5 | 3B models, rounds 2–3 | same folders | More samples |
| 6 | kvpress strong baselines on the 3B models (Expected Attention, CriticalKV, SnapKV, K-norm, StreamingLLM at 25% kept; quanto INT4/INT2) | `kvpress/k_llama3b`, `kvpress/k_qwen3b` | Literature baselines on our models |
| 7 | Llama-3.1-8B grid (smaller) | `p2_llama8b/` | Does it hold at 8B |
| 8 | 3B models, remaining rounds | same | Full sample counts |
| 9 | Nsight Compute + Nsight Systems on the kernels | `kernels/profiles/` | Why: DRAM throughput, stall reasons, kernel breakdown of the naive path |

After every step the job writes `results/phase2_report/` and `results/p2_bundle.tgz` into your home folder. The launcher downloads both and unpacks the bundle into `turing_results\<date_time>\results\p2\`.

## Where to look first

1. **`results\phase2_report\phase2_overview.md`.** For each model it gives:
   - one row per method with bytes vs FP16, needle accuracy, RULER, perplexity ratio, follow-up Q1/Q2, and the share of the needle stored at INT2 or deleted;
   - a **matched-bytes table** (best eviction / uniform / tiered method near 12.5%, 19%, 25%, 31% and 50% of FP16);
   - the kernel speed-up table, the kvpress replication table next to the published numbers, and the HF latency table.
2. **`*_needle_vs_bytes.png` and `*_ruler_vs_bytes.png`:** accuracy against memory for the three families. These are the slide charts.
3. **`results\p2\kernels\kernel_bench.csv`:** every timing. **`kernel_summary.json`:** geometric-mean speed-ups per precision mix.

## Methods in the grid (all at matched bytes)

| Family | Methods | Bytes vs FP16 |
|---|---|---|
| Full | `full_fp16` | 1.0 |
| Eviction | `sink_window`, `h2o_style`, `snapkv_style` at 50 / 31 / 25 / 19 / 12.5% kept | = kept fraction |
| Uniform | `u8`, `u4`, `u3`, `u2` (KIVI layout, groups of 32, 4 sinks + 32 newest tokens in FP16); `u2_cap125` = INT2 plus deleting the lowest pages | 0.56 / 0.31 / 0.25 / 0.19 / 0.125 |
| Tiered (ours) | `t16_40_i2`, `t16_10_4_30_i2`, `t16_10_i2`, `t16_5_4_20_i2`, `t4_30_i2`, `t16_5_i2`, `t16_5_i2_cap19`, `t16_5_i2_cap125` | 0.51 … 0.125 |
| Ranking-signal check | `t16_5_4_20_i2` and `t16_5_i2_cap19` with `_knorm`, `_recency`, `_random` instead of attention | as above |

Name key: `t16_10_4_30_i2` = top 10% of 32-token pages in FP16, the next 30% in INT4, the rest INT2. `_cap19` = the lowest pages are deleted to stay at 19% of FP16 bytes.

The **measured** `bytes` column (sinks and the recent window included) is what the report uses, not the nominal value.

## Honest notes for the slides

- **Accuracy runs simulate low-bit storage.** Values are rounded exactly as the kernel stores them, but kept in FP16. Memory is counted from bit widths. The kernel benchmark uses the real packed bytes.
- **RULER prompts.** In our harness the question is part of the prompt (question-aware, like the needle). kvpress rows are question-unaware unless the method ends in `_qa`, which is the leaderboard's default. Compare within each group.
- **INT3** exists only in the accuracy runs; the kernel supports 16/8/4/2 bits.
- **Llama-3-8B has an 8K window,** so RULER 8K prompts sit right at its limit. The published R2 numbers come from the same setting.

## If something goes wrong

| Symptom | Fix |
|---|---|
| `kernel bench failed` and `C compiler for Triton: none` in the log | Triton needs gcc on node13. Everything else still runs. Ask the TA for a gcc module, or send me the log |
| `phase 2 setup incomplete` | Usually a download (8B model, RULER). The next job retries. Check the log for the `[FAIL]`/`[warn]` line |
| A kvpress method shows `FAILED` | One `*.error.txt` per method; the others continue |
| `Couldn't find cache for simonjegou/ruler` (fixed on Nov 7) | RULER is now exported to `/scratch/<user>_kv_evict/ruler/*.parquet` before the job goes offline. Apply the patch and run `-Phase2` again |
| Results stopped mid-way | Run the launcher again with `-Phase2`: it resumes. Use `-Chain 2` for two more jobs |
