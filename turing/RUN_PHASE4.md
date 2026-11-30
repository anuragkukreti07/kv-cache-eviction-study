# Phase 4: run the Evaluation 2 feedback experiments

The feedback asked for three things. Phase 3 already did the first (the kernel inside the whole model). Phase 4 runs the
rest, plus INT3 end to end:

| Step | What it runs | Feedback point |
|---|---|---|
| 0 | Fresh setup on node13 (its `/scratch` was wiped): Python environment, PyTorch 2.11, transformers 5.19, the three models, RULER | — |
| 1 | Kernel: INT3 correctness and speed; register / occupancy sweep (warps × pipeline stages × register cap × split count) | 3 |
| 2 | The whole decode step captured in one CUDA graph: FP16 vs INT4 vs INT3, eager vs graph, batch 1 to 32 | 3 |
| 3 | Self-recall with a 128-token summary (instead of 32), Llama-3B and Qwen-3B | 2 |
| 4 | INT3 end to end: decode speed, largest batch, memory | 3 |
| 5 | INT3 end to end: accuracy on real RULER prompts | 3 |
| 6 | Self-recall with 64 tokens (3B), then 128 and 64 on Llama-8B | 2 |
| 7 | Nsight Compute: default vs best sweep configuration | 3 |

Steps run most-important-first; every step is resumable. The launcher submits **3 chained 6-hour jobs**. The first
spends about an hour on setup.

## Run it (PowerShell, in your project folder)

```powershell
cd C:\Users\Anurag\Downloads\Team20_phase2_package\kv-cache-eviction-study
Expand-Archive -Force "$HOME\Downloads\Team20_phase4_patch.zip" -DestinationPath .
.\turing\turing_run.ps1 -Phase4
```

- It uploads the code, submits the 3 jobs and waits, downloading after each job finishes. You can close the window
  at any time: the jobs keep running.
- To submit and return immediately, add `-NoWait`.
- Check progress later: `.\turing\turing_run.ps1 -Status`
- Download whatever has finished: `.\turing\turing_run.ps1 -Download`

Results land in `turing_results\<date_time>\results\p4\`; zip that folder and send it back. If the reservation
has ended, add `-NoReservation`.

## What each output is

| Folder | Contents |
|---|---|
| `p4/kernel/correctness.json` | INT3 (and mixes with INT3) vs the FP32 reference |
| `p4/kernel/int3_speed.csv` | ms per layer: FP16 SDPA, FP16 / INT4 / INT3 / INT2 pages, CUDA-graph timed |
| `p4/kernel/sweep.csv`, `sweep_summary.json` | Every sweep configuration: ms, registers, spills, shared memory, theoretical occupancy; default vs best |
| `p4/kernel/profiles/` | Nsight Compute details for default vs best (if `ncu` is available) |
| `p4/graph/{model}.jsonl` | ms per step and tokens/s for fp16 / fused_u4 / fused_u3, eager vs graph, per context and batch |
| `p4/graph/{model}_graph_check.jsonl` | Whether the captured step gives the same tokens as eager decoding |
| `p4/e2e_speed_int3/`, `p4/e2e_accuracy_int3/` | INT3 end to end, same format as phase 3's `e2e_speed` / `e2e_accuracy` |
| `p4/p4_*_recall{64,128}/` | Self-recall runs with longer summaries; report in `results/phase4_report/` |
