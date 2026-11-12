# Phase 2c on Turing: query-agnostic compression

Phases 2a/2b compressed the cache AFTER reading the question (as SnapKV does). Phase 2c compresses it BEFORE the
question arrives, which is the setting recent work targets (KVzip, Compactor, TaskPress, RestoreKV): one cache, reused
for any later question.

```powershell
Expand-Archive -Force $HOME\Downloads\Team20_phase2c_patch.zip -DestinationPath .
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Phase2c
```

3 chained jobs (about 12 GPU-hours). Writes only to `/scratch/<user>_kv_evict/p2c/`.

| Run | Prompt | What scores the cache | Methods |
|---|---|---|---|
| `p2c_*_agnostic` | identical to phase 2b | the last 32 tokens of the context (no question) | SnapKV 25 / 12.5 / 6.25%, question-scored tiers, page and token hybrids (FP16 and uniform are unchanged from 2b, so not re-run) |
| `p2c_*_probe` | a fixed generic instruction between context and question | that instruction (a task guide / pseudo-query) | same, plus FP16, INT3, INT2 anchors |

RULER 4K and 16K, 6 samples per task (156 prompts per method), the same rows as phase 2b, so comparisons are paired.

The question it answers: when the importance signal is weak (no question), does storing low-scored tokens at INT2
(hybrid) degrade more gracefully than deleting them (SnapKV)?
