# Phase 4 add-on: energy per generated token

What it measures: GPU board energy (NVML's built-in energy counter, the one nvidia-smi reads) while decoding,
divided by the tokens generated -> millijoules per token. FP16 (eager and CUDA graph) vs our packed INT4 and INT3
cache with the kernel (CUDA graph). Llama-3.2-3B, Qwen2.5-3B, Llama-3.1-8B; context 4K and 16K; batch 1, 8, 16, 32
(stops at out-of-memory); 3 rounds each with the format order rotated; ~6 s of decoding per measurement.
Idle power is measured per context so the idle floor can be removed ("above idle").

Run (PowerShell, from the repository folder):

    powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Phase4Energy -NoWait

One job, about 1.5-2 hours (longer only if node13's /scratch was wiped and setup reruns). Then:

    powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Status
    powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1 -User cs3.406-c -Download

Results: turing_results\<date>\results\p4\energy\
  energy_summary.md     the tables (mJ/token, above idle, vs FP16, speed, watts, spread across rounds)
  energy_summary.csv    the same, one row per model/context/batch/format
  <model>.jsonl         every measurement (energy, seconds, tokens, watts, temperature, SM clock, other processes)
  <model>_gpu.json      GPU name, power limit, whether the energy counter was available
  nvidia_smi_*.txt      GPU power/clock state before and after

Caveats recorded with the data: clocks are not locked (no root), so SM clock and temperature are logged; if another
process shares the GPU its power is counted too, and those rows are flagged "shared_gpu".
