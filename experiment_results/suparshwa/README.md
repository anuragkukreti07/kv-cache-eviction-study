# Soft eviction study (branch `suparshwa-softevict`)

Question: when KV-cache eviction loses the needle, is it because of a scoring mistake or because deletion is irreversible?
Test: keep the tokens a policy would delete as an INT2 copy ("soft eviction") and compare at matched memory.

## What was run

| | |
|---|---|
| Model | Qwen2.5-3B-Instruct, FP16, revision `aa8e7253…` (same pin as the existing grid) |
| Hardware | Ada, RTX 2080 Ti (11 GB), one GPU per method group; job `sp_main` 50737 ran 3 h 30 min |
| Prompts | 4K-token needle prompts, 5 depths × 60 samples = **300 prompts**. Samples 0–19 are the existing grid's 4K prompts: all 3,500 overlapping rows are byte-identical (`report/prompt_check.json`) |
| Harness | Same as the existing grid: chunked prefill of 256 tokens, greedy decoding, 20 new tokens. Perplexity: wikitext-2, 4 windows of 4,096 tokens, BOS prefix |
| Reproduction | The rerun baselines (full / recent / sink+window / H2O-style) agree with the 1080 Ti grid on 1,299 of 1,300 prompt-level results |

Methods (35, each on all 300 prompts; `report/summary.csv`):

- **Baselines**: full cache; recent window, sink + window, H2O-style at 50/25/10/5% (the existing classes, unchanged).
- **Stage 2, uniform fake quantization**: INT8/INT4/INT2 for every token. KIVI layout: keys per channel, values per token, group 32, FP16 scale and zero point per group.
- **Stage 3, selection baselines**: Random (H2O's structure, with the recent half protected, but old tokens ranked randomly) and SnapKV (observation window 32, average pooling kernel 7) at 50/25/10/5%.
- **Stage 4, soft eviction**: H2O-style and sink + window. Decisions are made per aligned 8-token window, and tokens the policy would delete are kept in INT2. FP16 shares of 38.5/25/10/5% give total bytes of 50/39/27/23% of FP16.
  - Matched pairs: H2O 25% vs soft 10% FP16 (27%), and H2O 50% vs soft 38.5% FP16 (50%, an exact match).
- **Controls**: the full cache through the new explicit-softmax backend (`full_scored`). Also hard H2O with the same 8-token windows (`h2o_win8`), which separates the effect of windowing from the effect of the INT2 tier.

## Results

Stage 1, the attention trace (`trace/report/fig_a_needle_attention_trace.png`, 20 prompts, full cache, all correct):

- Filler tokens read after the needle give the code tokens only **0.1–0.3×** the attention an average token gets.
- The question tokens give the code about 0.002 of their attention: about 2.4× uniform, and about 8× more than the filler gives it.
- Only the **answer steps** look at it hard: 4–7% of all attention, **43–68× uniform**.
- When the question arrives, **77–91 %** of tokens have a higher cumulative attention score than the code (needle depth 25–75%). An H2O-style policy therefore drops it long before it is needed.

Stages 2–4, at 4K over 300 prompts (`report/summary.md`). Bytes are logical cache bytes relative to the FP16 full cache.

| Method | Bytes | Needle acc. | Made-up number | Abstains | PPL ratio |
|---|---|---|---|---|---|
| Full cache | 100% | 100% | 0% | 0% | 1.000 |
| H2O-style 50% | 50% | 24% | 54% | 22% | 1.001 |
| **Soft H2O, 38.5% FP16** | **50%** | **96%** | 3% | 0% | 1.006 |
| H2O-style 25% | 25% | 20% | 23% | 57% | 1.024 |
| **Soft H2O, 10% FP16** | **27%** | **94%** | 5% | 1% | 1.019 |
| Sink + window 25% | 25% | 20% | 72% | 7% | 1.807 |
| **Soft sink + window, 10% FP16** | **27%** | **96%** | 4% | 0% | 1.026 |
| Soft H2O, 5% FP16 | 23% | 97% | 2% | 0% | 1.028 |
| Uniform INT2 | 19% | 86% | 12% | 2% | 1.277 |
| Uniform INT4 | 31% | 100% | 0% | 0% | 1.006 |
| SnapKV 5% | 5% | 100% | 0% | 0% | n/a |
| Random 25% | 25% | 10% | 16% | 1% (73% degenerate) | 2.266 |
| Hard H2O, 8-token windows, 25% | 25% | 37% | 8% | 56% | 1.035 |

What this shows:

1. **Hard eviction fails silently and confidently.**
   - H2O at 50% keeps perplexity within 0.1% but finds the needle only 24% of the time.
   - For H2O-style, sink + window and windowed H2O, every miss had the code deleted in at least one layer: 0 of 2,000+ misses happened with the code intact (`report/miss_status_by_outcome.csv`).
   - Recent-window and Random also miss with the code still present, because their output breaks down (see point 6).
   - Many misses come with an invented number: 54% of all H2O 50% prompts, and 72% of sink + window 25% prompts.
   - The 20% that does survive is almost entirely depth 100%, where the needle sits inside the recent window next to the question (`fig_c_depth_heatmaps.png`).
2. **Keeping a 2-bit copy brings the fact back.** At matched memory, soft eviction raises needle accuracy from 20–24% to 94–97%, at every depth, for both policies. Made-up answers fall from 23–72% to 2–5%.
3. **The ranking is not the main problem; deletion is.**
   - Hard H2O with the same 8-token windows reaches only 29–37%, so windowing alone recovers little.
   - Random selection does worse than H2O.
   - Keeping the low-ranked tokens at INT2 is what recovers the needle.
4. **Mixed precision vs uniform quantization (the hypothesis).**
   - Below about 30% memory, soft eviction beats uniform quantization. At 23% bytes it gets 97% accuracy with a PPL ratio of 1.03, while uniform INT2 at 19% gets 86% and 1.28.
   - At 31% and above, uniform INT4 is as good or better: 100% accuracy and a PPL ratio of 1.006, against 94–96% for soft eviction.
   - So the crossover sits near 30%, not the 20% we guessed. The soft-eviction design also cannot go below about 19%, the INT2 floor.
5. **SnapKV finds every needle at 5%,** which supports the diagnosis. It chooses tokens after the question has been read, and the question tokens do attend the code about 8× more than filler does. The cost is that the whole prompt stays in FP16 during prefill, and the choice is made once for one question (see caveats).
6. **Why the recent window gets worse with more budget.** Recent-window runs end mostly in degenerate output, for example "assistant assistant …" (88% at 50%). It has no attention-sink tokens, and losing the start of the prompt breaks generation. The longer window does not compensate: even when the needle is kept, recent 50% answers only 13% correctly.

7. **Follow-up: attention ranking is not needed** (`kivi_control/README.md`).
   - A KIVI-style recency-only residual has the same FP16 token count and the same bytes: 4 FP16 sinks plus 200 or 405 recent tokens, the rest INT2.
   - It ties soft H2O on needle accuracy (96.0% vs 97.3% at 23%, 95.0% vs 94.0% at 27%; paired 95% intervals include 0) and on perplexity.
   - Random FP16 windows also tie.
   - The gain over hard eviction comes from keeping every token at INT2, not from which tokens stay FP16.

## Caveats

- **Fake quantization.** Quantized tokens are quantized and then dequantized back into FP16 tensors. All memory numbers are logical byte counts: the packed INT payload plus FP16 scale and zero per 32-element group, measured at the end of prefill. Actual GPU memory was not reduced, so no memory or speed savings were measured.
  - INT2 costs about 18.75% of FP16 and INT4 about 31.25%, including that metadata.
  - Position and score metadata are excluded from the bytes (they are recorded in each row).
- **Timing.** The new policies use an explicit-softmax attention backend, like the existing H2O path. The FP16 full cache uses SDPA. TTFT and TPOT are recorded but are not comparable across backends, and the 2080 Ti is not the L40S, so the tier-overhead and TPOT question is still open.
- **SnapKV** is a layer-wide adaptation: head-averaged scores and one shared selection per layer.
  - It keeps the full prompt during prefill, selects once at the end of the prompt, and appends generated tokens.
  - A single-question needle task is its best case. Multi-turn or follow-up questions are not tested.
  - It is excluded from perplexity, because teacher-forced perplexity has no "end of prompt" at which to compress.
- **Soft eviction never promotes a token back to FP16.** Once a token is quantized, its FP16 values no longer exist; promotion would need an FP16 copy elsewhere, such as CPU offload. The stretch goal was not implemented.
- **Within-chunk visibility.** Hard sink/recent policies mask within-chunk tokens exactly as the existing grid does. Soft variants prune after each 256-token chunk, so in-chunk tokens are visible in FP16 until the chunk ends.
- **Needle storage** is measured across all 36 layers, because H2O selection is per layer. "Partially deleted" means deleted in some layers. A miss counts as "deleted" if the code was gone in at least one layer.
- **Answer classes** come from rules (`kvstudy/softevict.py: classify_answer`):
  - correct means the first number is the code; made-up means it is a different number;
  - abstain means a refusal or negation with no number;
  - a fourth class, degenerate, covers empty output, repeated template tokens or echoed question text, which none of the three requested classes fits.
  - Strict exact-match accuracy is also in `summary.csv`.
- **Matched pairs are slightly generous to soft eviction:** 27% vs 25%. The 50% pair is exact.

## Files

- `trace/`, `base/`, `quant_control/`, `select/`, `soft/`: raw append-only JSONL (`measurements.jsonl`), `manifest.json` (config, code hashes, environment) and `completion.json` per run.
- `report/` holds the combined outputs:
  - `fig_a_needle_attention_trace.png`, `fig_b_outcomes.png`, `fig_c_depth_heatmaps.png`, `fig_e_matched_memory.png`
  - `summary.md` / `summary.csv` (table d)
  - `miss_status_by_outcome.csv`, `prompt_check.json`
- Code:
  - `kvstudy/tiered.py`: the tiered caches, fake quantization and the attention backend.
  - `kvstudy/softevict.py`: the method catalog, answer classes and the trace recorder.
  - `kvstudy/tiered_generation.py`, `scripts/run_softevict.py`, `scripts/softevict_report.py`.
  - `configs/softevict_qwen.yaml`, `tests/test_tiered.py`, `tests/test_softevict.yaml`, `jobs/sp_*.sbatch`.
  - `kvstudy/eviction_generation._forward` gained a 5-line hook so caches can supply their own attention backend; existing behavior is unchanged, and all 90 existing tests pass.

Reproduce (on Ada, inside `~/suparshwa_analysis/code`):

```bash
sbatch --job-name=sp_trace jobs/sp_run.sbatch trace --stages trace
sbatch --job-name=sp_main jobs/sp_multi.sbatch "--stages needle ppl --samples 60" base quant+control select soft
python scripts/softevict_report.py experiment_results/suparshwa/report experiment_results/suparshwa/{trace,base,quant_control,select,soft} --reference experiment_results/ada/eviction_qwen_1080ti_b1_v1
```
