#!/bin/bash
#SBATCH --job-name=sp_setup
#SBATCH --partition=u22
#SBATCH --account=cs3406
#SBATCH --qos=cs3406
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home2/cs3406.04/suparshwa_analysis/logs/%x-%j.out
# One-time environment: venv, PyTorch (same build as the existing grid) and the pinned Qwen checkpoint.
set -euo pipefail
A=$HOME/suparshwa_analysis
export HF_HOME=$A/hf_cache PIP_CACHE_DIR=/tmp/sp_pip_$SLURM_JOB_ID
hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if [ ! -x $A/venv/bin/python ]; then
  python3.10 -m venv --without-pip $A/venv
  curl -sS https://bootstrap.pypa.io/get-pip.py | $A/venv/bin/python -
fi
PY=$A/venv/bin/python
$PY -m pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
$PY -m pip install -q -r $A/code/requirements-dev.txt
rm -rf $PIP_CACHE_DIR
$PY -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))"
if timeout 15 curl -sI https://huggingface.co >/dev/null; then echo "compute node internet: yes"; else echo "compute node internet: no"; exit 3; fi
$PY - <<'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen2.5-3B-Instruct", revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
print("model at", p)
EOF
du -sh $A/venv $A/hf_cache; df -h ~ | tail -1
