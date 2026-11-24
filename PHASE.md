# Phase 3 (10 Nov): the kernel inside the model, and self-recall

Adds kvstudy/e2e.py (packed cache + kernel v2 inside a Hugging Face model), end-to-end accuracy and throughput benchmarks, and the self-recall mode.

This folder is the complete code exactly as it ran for this phase. The overview of every phase is in `docs/PHASES.md`; this phase's results are shared separately (`Team20_phase3_results.zip`).

## Changes since phase2c

**Added:**

- `configs/p3_llama3b_recall.yaml`
- `configs/p3_llama8b_recall.yaml`
- `configs/p3_qwen3b_recall.yaml`
- `kvstudy/e2e.py`
- `scripts/e2e_accuracy.py`
- `scripts/e2e_bench.py`
- `tests/test_e2e.py`
- `tests/test_phase3_recall.py`
- `turing/RUN_PHASE3.md`
- `turing/job_phase3.sh`

**Changed:**

- `kvstudy/workloads/ruler.py`
- `scripts/run_eviction.py`
- `turing/turing_run.ps1`

## Setup and tests (CPU)

```bash
pip install -r requirements.txt -r requirements-dev.txt
python tests/make_tiny_model.py      # builds tests/tiny_llama, needed by the tests
python -m pytest -q tests
TRITON_INTERPRET=1 python -m pytest -q tests/test_kernel_interp.py tests/test_e2e.py
```

## How it was run (Turing, L40S)

```
turing/turing_run.ps1 (see turing/RUN_PHASE3.md); the job is turing/job_phase3.sh
python scripts/e2e_accuracy.py --config configs/p2b_llama3b.yaml --out results/p3/e2e_accuracy --per-task 4
python scripts/e2e_bench.py --config configs/p2b_llama3b.yaml --out results/p3/e2e_speed
python scripts/run_eviction.py --config configs/p3_llama3b_recall.yaml
```
