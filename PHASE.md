# Phase 2c (9 to 10 Nov): compression before the question is known

Adds query-agnostic mode (compress at the end of the context, before the question) and probe mode (a fixed generic stand-in question); includes the whitespace fix for Llama's chat template.

This folder is the complete code exactly as it ran for this phase. The overview of every phase is in `PHASES_OVERVIEW.md`; this phase's results are in `phase2c_results.zip`.

## Changes since phase2b

**Added:**

- `configs/p2c_llama3b_agnostic.yaml`
- `configs/p2c_llama3b_probe.yaml`
- `configs/p2c_llama8b_agnostic.yaml`
- `configs/p2c_qwen3b_agnostic.yaml`
- `configs/p2c_qwen3b_probe.yaml`
- `tests/test_phase2c.py`
- `turing/RUN_PHASE2C.md`
- `turing/job_phase2c.sh`

**Changed:**

- `kvstudy/eviction_generation.py`
- `kvstudy/workloads/ruler.py`
- `scripts/run_eviction.py`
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
turing/turing_run.ps1 (see turing/RUN_PHASE2C.md); the job is turing/job_phase2c.sh
python scripts/run_eviction.py --config configs/p2c_llama3b_agnostic.yaml
python scripts/phase2_report.py results/p2c_v2/p2c_* --out results/p2c_v2/phase2c_report
```
