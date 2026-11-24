# Phase 3 on Turing: the kernel inside the model, and a self-generated stand-in question

```powershell
Expand-Archive -Force $HOME\Downloads\Team20_phase3_patch.zip -DestinationPath .
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Phase3
```

3 chained jobs (about 12 to 15 GPU-hours; if the status ends with complete=False, run `-Phase3 -Chain 1` again: it resumes).
Writes only to `/scratch/<user>_kv_evict/p3/`; earlier results are not touched.

## A. The fused kernel inside the model (`kvstudy/e2e.py`)

Real generation: every layer's cache is FP16 sinks + packed 32-token pages + an FP16 tail (residual window and new
tokens); decode attention = kernel v2 over the pages + an exact partial over the tail, merged with log-sum-exp.

| Step | Script | Output | Question |
|---|---|---|---|
| A1 | `e2e_accuracy.py` (Llama-3B, Qwen-3B: 104 RULER prompts; Llama-8B: 78) | `p3/e2e_accuracy/*.jsonl` | Does the kernel path give the same answers as unpack-then-attend on real prompts? RULER score of real packed caches (FP16, INT8, INT4, INT2) |
| A2 | `e2e_bench.py` (3 models x 4K/16K/30K x batch 1..128 until out of memory) | `p3/e2e_speed/*.jsonl` | Tokens per second, cache memory, peak memory, largest batch: FP16 (preallocated + SDPA), Hugging Face's default cache, our kernel at FP16/INT8/INT4/INT2/tier mixes, and unpack-then-attend |

Note: pages are quantized after an FP16 prefill (as KIVI and serving systems do). The speed runs fill the cache with
random contents in the real layout (speed and memory do not depend on the values), so batches whose FP16 prefill would
not fit can be measured.

## B. Self-recall: the model's own fact list as the stand-in question (`mode: recall`)

The model is first asked to "list the specific names, numbers, codes, word lists and key-value facts stated above"
(32 tokens, full FP16 cache). The cache is compressed at the end of that answer; the real question then arrives as a
second user turn. Methods and RULER rows as in phase 2c (6 per task); FP16, INT3 and INT2 are re-run because the
conversation changed. Each result records `recall_has_answer`: whether the recall already contained an answer.

| Run | Methods |
|---|---|
| `p3_llama3b_recall`, `p3_qwen3b_recall` | FP16, INT3, INT2, SnapKV 25/12.5/6.25%, question-scored tiers, page and token hybrids (14) |
| `p3_llama8b_recall` | 10 of the same |
