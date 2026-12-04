#!/bin/bash
#SBATCH --partition=u22
#SBATCH --account=cs3406
#SBATCH --qos=cs3406
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home2/cs3406.04/suparshwa_analysis/logs/%x-%j.out
# Usage: sbatch --job-name=sp_<name> jobs/sp_run.sbatch <output-name> [run_softevict.py args...]
# Resumable: rerunning the same command skips every case already in measurements.jsonl.
set -uo pipefail
A=$HOME/suparshwa_analysis
export HF_HOME=$A/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
cd $A/code
NAME=$1; shift
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$A/venv/bin/python scripts/run_softevict.py --output $A/results/$NAME --minutes 700 "$@"
status=$?
$A/venv/bin/python scripts/softevict_report.py $A/results/$NAME/report $A/results/$NAME \
  --reference $A/code/experiment_results/ada/eviction_qwen_1080ti_b1_v1
exit $status
