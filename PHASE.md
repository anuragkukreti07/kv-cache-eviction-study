# Phase 1 (Evaluation 1, Oct to 2 Nov): when and why eviction fails

Full-cache baseline + eviction policies (random, recent, sink+window, H2O-style, SnapKV-style, K-norm) on Llama/Qwen/Mistral; needle, perplexity, latency sweep, Nsight profiling; Turing/L40S launcher.

This folder is the complete code exactly as it ran for this phase. The overview of every phase is in `PHASES_OVERVIEW.md`; this phase's results are in `phase1_results.zip`.

## Builds on

- `main` @ db07c47 (Anurag Kukreti): full-cache baseline
- `sbidisha_dev` @ 8f28d46 (Bidisha Shaw): Qwen/Mistral extension, matched-retention eviction, H2O-style policy
- plus: L40S configs, per-head selection (`kvstudy/perhead.py`), Nsight profiling (`scripts/profile_decode.py`), `turing/` launcher, extra tests

## Setup and tests (CPU)

```bash
pip install -r requirements.txt -r requirements-dev.txt
python tests/make_tiny_model.py      # builds tests/tiny_llama, needed by the tests
python -m pytest -q tests
```

## How it was run (Turing, L40S)

```
bash turing/job_eviction.sh   # via the launcher: turing/turing_run.ps1 (see turing/RUN_STEPS.md)
python scripts/run_eviction.py --config configs/eviction_llama_l40s.yaml
python scripts/eviction_report.py results/eviction_llama_l40s
```
