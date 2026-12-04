#!/bin/bash
#SBATCH --job-name=sp_tests
#SBATCH --partition=u22
#SBATCH --account=cs3406
#SBATCH --qos=cs3406
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home2/cs3406.04/suparshwa_analysis/logs/%x-%j.out
# Tiny-model CPU tests (existing + new) and an end-to-end CPU smoke run of run_softevict.py.
set -uo pipefail
A=$HOME/suparshwa_analysis
export HF_HOME=$A/hf_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
cd $A/code
PY=$A/venv/bin/python
[ -d tests/tiny_llama ] || $PY tests/make_tiny_model.py
$PY -m pytest -q -p no:cacheprovider tests/test_tiered.py tests/test_eviction.py tests/test_h2o.py 2>&1 | tail -15
rm -rf $A/results/cpu_smoke
$PY scripts/run_softevict.py --config tests/test_softevict.yaml --output $A/results/cpu_smoke --minutes 30 2>&1 | tail -8
$PY scripts/softevict_report.py $A/results/cpu_smoke/report $A/results/cpu_smoke 2>&1 | tail -3
ls $A/results/cpu_smoke/report
