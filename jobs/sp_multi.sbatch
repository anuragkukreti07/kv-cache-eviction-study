#!/bin/bash
#SBATCH --partition=u22
#SBATCH --account=cs3406
#SBATCH --qos=cs3406
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home2/cs3406.04/suparshwa_analysis/logs/%x-%j.out
# The cs3406 QoS allows one job per user but four GPUs per job, so each method group runs as its
# own process on its own GPU, writing to its own results directory.
# Usage: sbatch --job-name=sp_<name> jobs/sp_multi.sbatch "<run_softevict.py args shared by all groups>" group[+group] ...
# A spec m:name[+name] selects methods instead of groups (results go to <name_name>).
set -uo pipefail
A=$HOME/suparshwa_analysis
export HF_HOME=$A/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
cd $A/code
SHARED=$1; shift
hostname; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
gpu=0; pids=()
for spec in "$@"; do
  if [[ $spec == m:* ]]; then spec=${spec#m:}; pick=--methods; else pick=--groups; fi
  name=${spec//+/_}
  CUDA_VISIBLE_DEVICES=$gpu $A/venv/bin/python scripts/run_softevict.py --output $A/results/$name --minutes 700 \
    $SHARED $pick ${spec//+/ } > $A/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}-$name.log 2>&1 &
  pids+=($!); gpu=$((gpu + 1))
done
status=0
for pid in "${pids[@]}"; do wait $pid || status=1; done
for spec in "$@"; do
  spec=${spec#m:}; name=${spec//+/_}
  $A/venv/bin/python scripts/softevict_report.py $A/results/$name/report $A/results/$name \
    --reference $A/code/experiment_results/ada/eviction_qwen_1080ti_b1_v1
done
exit $status
