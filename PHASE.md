# Phase 2a (6 to 8 Nov): tiered precision vs uniform quantization; kernel v1

Adds KIVI-layout quantization, uniform and tiered caches, RULER, the follow-up test, the fused Triton kernel v1, kvpress replications (R1, R2) and the HF quantized-cache latency test (R4).

This folder is the complete code exactly as it ran for this phase. The overview of every phase is in `PHASES_OVERVIEW.md`; this phase's results are in `phase2a_results.zip`.

## Changes since phase1

**Added:**

- `configs/p2_llama3b.yaml`
- `configs/p2_llama8b.yaml`
- `configs/p2_qwen3b.yaml`
- `kvstudy/followup.py`
- `kvstudy/kernels`
- `kvstudy/quant.py`
- `kvstudy/tiered.py`
- `kvstudy/workloads/ruler.py`
- `scripts/hf_quant_latency.py`
- `scripts/kernel_bench.py`
- `scripts/kvpress_bench.py`
- `scripts/phase2_report.py`
- `tests/test_kernel_interp.py`
- `tests/test_phase2_runner.py`
- `tests/test_tiered.py`
- `turing/RUN_PHASE2.md`
- `turing/job_phase2.sh`

**Changed:**

- `kvstudy/eviction.py`
- `kvstudy/eviction_generation.py`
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
turing/turing_run.ps1 (see turing/RUN_PHASE2.md); the job is turing/job_phase2.sh
python scripts/run_eviction.py --config configs/p2_llama3b.yaml
python scripts/kernel_bench.py --out results/kernels
python scripts/phase2_report.py results/p2_llama3b results/p2_qwen3b --kernels results/kernels --kvpress results/kvpress --hfq results/hf_quant_latency --out results/phase2_report
```
