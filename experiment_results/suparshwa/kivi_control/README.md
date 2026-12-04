# KIVI-style control: is attention ranking needed?

Question: does soft eviction's FP16 selection by H2O attention score beat simply keeping the most
recent tokens in FP16 (KIVI-style residual) at the same bytes?

## What was run

The setup is identical to the soft-eviction runs:
- Qwen2.5-3B-Instruct, revision `aa8e7253…`, FP16
- the same 300 needle prompts at 4K (5 depths × 60; prompts byte-identical, checked by `prompt_sha`)
- chunked prefill of 256 tokens, greedy decoding, 20 new tokens
- the same answer classes and needle-storage tracking
- the same 4 wikitext perplexity windows

Hardware: Ada, RTX 2080 Ti, job `sp_kivi` 51934, 32 min. Each method ran on its own GPU in parallel, so methods 1–2 were not delayed by 3–4. There were 0 errors.

| Method | FP16 tier | Rest |
|---|---|---|
| `kivi_res_f0.05` | 4 sinks + 200 most recent tokens (204, the same count as `soft_h2o_f0.05`) | INT2, KIVI layout |
| `kivi_res_f0.1` | 4 sinks + 405 most recent tokens (409, the same count as `soft_h2o_f0.1`) | INT2 |
| `kivi_res128` | 4 sinks + 128 most recent tokens (KIVI's default residual) | INT2 |
| `soft_random_f0.1` | `soft_h2o_f0.1`'s structure (recent half protected, 8-token windows), with the other FP16 windows chosen at random. The first 8-token sink window is protected. | INT2 |

KIVI layout: keys per channel, values per token, group 32, FP16 scale and zero point per group.
The KIVI variants work at single-token granularity and use no attention scores. Demoted keys stay FP16 until a full group of 32 exists, as in KIVI's residual.

## Results (95% intervals)

Wilson intervals for proportions. Perplexity intervals are t intervals over the 4 windows.

| Method | Bytes | Needle acc. (lenient) | Strict | Made-up | Abstain | PPL ratio |
|---|---|---|---|---|---|---|
| kivi_res_f0.05 | 23.0% | 96.0% [93.1, 97.7] | 93.3% [89.9, 95.6] | 3.3% [1.8, 6.0] | 0.7% [0.2, 2.4] | 1.035 [1.020, 1.051] |
| soft_h2o_f0.05 | 23.0% | 97.3% [94.8, 98.6] | 91.7% [88.0, 94.3] | 2.3% [1.1, 4.7] | 0.3% [0.1, 1.9] | 1.028 [0.984, 1.072] |
| kivi_res_f0.1 | 26.9% | 95.0% [91.9, 96.9] | 90.7% [86.8, 93.5] | 4.3% [2.5, 7.3] | 0.7% [0.2, 2.4] | 1.027 [1.014, 1.041] |
| soft_h2o_f0.1 | 26.9% | 94.0% [90.7, 96.2] | 91.0% [87.2, 93.7] | 5.0% [3.1, 8.1] | 1.0% [0.3, 2.9] | 1.019 [0.994, 1.044] |
| soft_sink_window_f0.1 | 26.9% | 96.3% [93.6, 97.9] | 93.0% [89.5, 95.4] | 3.7% [2.1, 6.4] | 0.0% [0.0, 1.3] | 1.026 [1.015, 1.037] |
| soft_random_f0.1 | 26.9% | 93.3% [89.9, 95.6] | 84.7% [80.2, 88.3] | 5.3% [3.3, 8.5] | 1.3% [0.5, 3.4] | 1.032 [1.009, 1.054] |
| kivi_res128 | 21.6% | 95.7% [92.7, 97.5] | 90.7% [86.8, 93.5] | 4.3% [2.5, 7.3] | 0.0% [0.0, 1.3] | 1.042 [1.026, 1.059] |
| quant_int2 | 18.8% | 86.3% [82.0, 89.8] | 64.7% [59.1, 69.9] | 11.7% [8.5, 15.8] | 2.0% [0.9, 4.3] | 1.277 [0.740, 1.814] |

The full tables are in `kivi_control.md` and `kivi_control.csv`: accuracy by depth with intervals, and paired differences.

Paired comparisons at matched bytes, on the same prompts and windows:

| A − B | Accuracy diff | Prompts only A / only B got right | PPL-ratio diff |
|---|---|---|---|
| soft_h2o_f0.05 − kivi_res_f0.05 | +1.3 pts [−1.3, +4.0] | 10 / 6 | −0.007 [−0.045, +0.032] |
| soft_h2o_f0.1 − kivi_res_f0.1 | −1.0 pts [−4.3, +2.3] | 12 / 15 | −0.008 [−0.030, +0.014] |
| soft_h2o_f0.1 − soft_random_f0.1 | +0.7 pts [−3.0, +4.3] | 17 / 15 | −0.013 [−0.028, +0.003] |

Per-window perplexity ratios:

| Method | Window 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| soft_h2o_f0.05 | 1.042 | 0.989 | 1.030 | 1.052 |
| kivi_res_f0.05 | 1.036 | 1.032 | 1.024 | 1.048 |
| soft_h2o_f0.1 | 1.028 | 0.999 | 1.014 | 1.035 |
| kivi_res_f0.1 | 1.028 | 1.028 | 1.016 | 1.037 |

H2O's lower mean perplexity comes almost entirely from window 1.

## Conclusion

At matched bytes (23% and 27%), attention ranking does **not** measurably beat recency-only
KIVI-style mixed precision:
- On needle accuracy the paired difference is within ±1.3 points, and both intervals include 0.
- On perplexity, H2O is lower by about 0.007–0.008 on average, but the interval includes 0. The gap comes from one of the four windows; in the other three the two are within about 0.006.

Random FP16 windows are also statistically tied with H2O-ranked windows. What recovers the needle is keeping every token at INT2 rather than deleting it, plus an FP16 sink and recent window. Which old tokens stay FP16 makes no detectable difference here.

Even KIVI's default 128-token residual (21.6% bytes) reaches 95.7%, against 86.3% for uniform INT2 at 18.8%. The extra FP16 recent and sink tokens therefore matter, but their ranking does not.

## Caveats

- **Sinks.** KIVI as published has no sink tokens. These variants keep 4 FP16 sinks so that the only difference from `soft_sink_window` and `soft_h2o` is the ranking.
- **Overlap with an existing method.** `kivi_res_f0.1` is `soft_sink_window_f0.1` at 1-token rather than 8-token granularity, and the two give the same result (95.0% vs 96.3%, within noise).
- **Fake quantization** (quantize then dequantize), as in the main study. Bytes are logical packed bytes at the end of prefill, not measured GPU memory.
- **Perplexity statistics.** Only 4 windows, so the perplexity intervals are wide. A perplexity gap of about 0.01 would need many more windows to resolve.
- **Strict accuracy.** `soft_random_f0.1` has lower strict exact-match (84.7%) but about the same lenient accuracy. Its extra misses are formatting differences, not wrong codes.
- **Task scope.** Single-needle retrieval at 4K only. Ranking could matter more for multi-fact tasks or longer contexts, which are not tested here.

## Reproduce

On Ada, inside `~/suparshwa_analysis/code`:

```bash
sbatch --job-name=sp_kivi jobs/sp_multi.sbatch "--stages needle ppl --samples 60" m:kivi_res_f0.05 m:kivi_res_f0.1 m:kivi_res128 m:soft_random_f0.1
```

```bash
python scripts/kivi_control_report.py experiment_results/suparshwa/kivi_control experiment_results/suparshwa/{base,soft,quant_control} experiment_results/suparshwa/kivi_control/{kivi_res_f0.05,kivi_res_f0.1,kivi_res128,soft_random_f0.1}
```
