# Phase 2b (8 to 9 Nov): question-aware tiers, select-then-quantize hybrids, kernel v2

Adds question-aware (SnapKV-scored) page ranking, per-head page deletion, select-then-quantize hybrids, kernel v2 (32-bit word loads, per-pool splits) and the graph-safe benchmark launcher.

This folder is the complete code exactly as it ran for this phase. The overview of every phase is in `PHASES_OVERVIEW.md`; this phase's results are in `phase2b_results.zip`.

## Changes since phase2a

**Added:**

- `configs/p2b_llama3b.yaml`
- `configs/p2b_llama8b.yaml`
- `configs/p2b_qwen3b.yaml`
- `tests/test_phase2b.py`
- `turing/RUN_PHASE2B.md`
- `turing/job_phase2b.sh`

**Changed:**

- `kvstudy/eviction.py`
- `kvstudy/kernels/tiered_attn.py`
- `kvstudy/perhead.py`
- `kvstudy/tiered.py`
- `scripts/kernel_bench.py`
- `scripts/phase2_report.py`
- `scripts/run_eviction.py`
- `tests/test_kernel_interp.py`
- `tests/test_phase2_runner.py`
- `turing/turing_run.ps1`

## Setup and tests (CPU)

```bash
pip install -r requirements.txt -r requirements-dev.txt
python tests/make_tiny_model.py      # builds tests/tiny_llama, needed by the tests
python -m pytest -q tests
TRITON_INTERPRET=1 python -m pytest -q tests/test_kernel_interp.py
```

## How it was run (Turing, L40S)

```
turing/turing_run.ps1 (see turing/RUN_PHASE2B.md); the job is turing/job_phase2b.sh
python scripts/run_eviction.py --config configs/p2b_llama3b.yaml
python scripts/phase2_report.py results/p2b/p2b_* --kernels results/p2b/kernels_v2 --kvpress results/p2b/kvpress --out results/p2b/phase2b_report
```
