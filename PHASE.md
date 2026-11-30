# Phase 4 (29 to 30 Nov): answering the Evaluation 2 feedback

Feedback: (1) put the fused kernel inside the complete model and measure end-to-end speed, batch capacity and real
memory: done in phase 3. (2) Test a model-generated summary as the selection signal when the question is unknown:
phase 3's self-recall did this with 32 tokens; phase 4 adds 64- and 128-token summaries and a per-task breakdown.
(3) Develop the INT3 path, lower register usage and a full-decode CUDA graph: all three are implemented here.
Add-on (our own): energy per generated token, measured with the GPU's NVML energy counter.

This folder is the complete code as it ran for this phase. Run instructions: `turing/RUN_PHASE4.md`.

## Changes since phase 3

**Added:**

- `scripts/p4_kernel.py`: INT3 correctness and speed; register / occupancy sweep (num_warps, num_stages, maxnreg,
  split count) with the compiled kernel's registers, spills and a theoretical occupancy
- `scripts/p4_graph_bench.py`: the whole decode step in one CUDA graph, FP16 vs INT4 vs INT3, eager vs graph
- `configs/p4_{llama3b,qwen3b,llama8b}_recall{64,128}.yaml`: self-recall with longer summaries
- `configs/p4_{llama3b,qwen3b}_recall128w.yaml`: follow-up, 128-token summary with the scorer window widened to 128
- `tests/test_phase4.py`: INT3 packing and kernel, INT3 inside the model, fixed-shape step == normal decoding
- `turing/job_phase4.sh`, `turing/RUN_PHASE4.md`
- Energy add-on: `kvstudy/energy.py` (NVML energy counter and power sampling via ctypes, no extra package),
  `scripts/p4_energy.py` (mJ per token: FP16 eager/graph vs INT4/INT3 + kernel + graph, 3 rotated rounds),
  `scripts/p4_energy_report.py` (summary tables), `tests/test_energy.py`, `turing/job_phase4_energy.sh`,
  `turing/RUN_PHASE4_ENERGY.md`

**Changed:**

- `kvstudy/quant.py`: INT3 packing as two bit planes (2-bit + 1-bit) per row: exactly 3 bits per value
- `kvstudy/kernels/tiered_attn.py`: kernel v2 reads INT3 pages (the same word-unpack trick per plane)
- `kvstudy/e2e.py`: graph mode (GPU-side length, fixed-shape tail with a mask, FP16 graph baseline), `decode_graph`,
  launch options for the sweep
- `scripts/e2e_bench.py`, `scripts/e2e_accuracy.py`: INT3 formats (defaults unchanged); exit code 3 when the time
  budget stops a run, so the next job resumes it
- `turing/turing_run.ps1`: `-Phase4`, `-Phase4Energy`

## Setup and tests (CPU)

```bash
pip install -r requirements.txt -r requirements-dev.txt
python tests/make_tiny_model.py
python -m pytest -q tests --ignore=tests/test_oom_and_budget.py
TRITON_INTERPRET=1 python -m pytest -q tests/test_kernel_interp.py tests/test_e2e.py tests/test_phase4.py
python -m pytest -q tests/test_energy.py
```
