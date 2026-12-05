#!/usr/bin/env bash
#SBATCH --job-name=kv_evict
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.out
# Partition, reservation, node, GPU, CPUs, memory, account and --time are passed by turing/turing_run.ps1 on the
# sbatch command line, so they can change without editing this file.
#
# One job = as much of the study as fits in its time limit. Everything is resumable: submit again to continue.
# Order (most important first, so a short job still gives usable results):
#   0. first job only: setup (venv, PyTorch, packages, both models, GPU correctness check)
#   1. round 1 of both eviction grids (needle sample 0, ppl segment 0, sweep trial 0; 16K and 30K first)
#   2. profiling (Nsight Systems / Compute + torch.profiler), once
#   3. rounds 2-3 of both grids
#   4. Qwen full-cache one-pass baseline (sweep, bandwidth, needle, ppl up to 30K/32K)
#   5. the rest of both grids (all 10 needle samples, 4 ppl segments, 3 sweep trials)
#   6. combined summary (results/combined/)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
HERE="$PWD"
mkdir -p logs results
# The shared home folder is nearly full, so the venv (~6 GB) and the models (~12.5 GB) live on node13's local
# /scratch (14 TB). ~/kv_evict/.venv and ~/kv_evict/.hf_cache are symlinks to it. Results stay in home (small),
# so the launcher can download them from the login node.
STORE=${KV_STORE:-/scratch/${USER}_kv_evict}
mkdir -p "$STORE/venv" "$STORE/hf_cache" "$STORE/tmp" "$STORE/nsys"
for pair in ".venv:venv" ".hf_cache:hf_cache"; do
  link=${pair%%:*}; target="$STORE/${pair#*:}"
  if [ ! -L "$link" ]; then rm -rf "$link"; ln -s "$target" "$link"; fi
done
rm -rf "$HERE/.pip_cache"
export HF_HOME="$HERE/.hf_cache" HF_HUB_DISABLE_XET=1 TMPDIR="$STORE/tmp" KV_NSYS_DIR="$STORE/nsys"
export PIP_NO_CACHE_DIR=1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
PY="$HERE/.venv/bin/python"

START=$(date +%s)
JOB_MINUTES=${JOB_MINUTES:-360}
RESERVE_MIN=${RESERVE_MIN:-12}            # kept free for model loading, the last case and the reports
END=$(( START + (JOB_MINUTES - RESERVE_MIN) * 60 ))
left() { echo $(( (END - $(date +%s)) / 60 )); }
say() { echo -e "\n==== $* ($(( ($(date +%s) - START) / 60 )) min into job, $(left) min left) ===="; }
export DEADLINE=$END

say "job ${SLURM_JOB_ID:-local} on $(hostname), limit ${JOB_MINUTES} min"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
echo "home:  $(df -h "$HERE" | tail -1)"
echo "store: $(df -h "$STORE" | tail -1)  ($STORE)"
HOME_FREE_MB=$(df -BM --output=avail "$HERE" | tail -1 | tr -dc 0-9)
[ -n "$HOME_FREE_MB" ] && [ "$HOME_FREE_MB" -lt 500 ] && echo "[warn] only ${HOME_FREE_MB} MB free in home; results may not fit"

# setup is redone automatically if /scratch was cleaned (marker lives next to the venv)
if ! { [ -f "$STORE/.setup_done" ] && "$PY" -c 'import torch, transformers' 2>/dev/null; }; then
  rm -f "$STORE/.setup_done"
  if [ ! -x "$STORE/venv/bin/python" ]; then
    # create the venv in place so setup_server.sh reuses it (it would otherwise recreate .venv inside home)
    for c in python3.12 python3.11 python3.13 python3.10 python3; do
      if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
        "$c" -m venv --without-pip "$STORE/venv" && break
      fi
    done
  fi
fi
if [ ! -f "$STORE/.setup_done" ]; then
  say "first-time setup"
  if ! bash setup_server.sh; then echo "[FAIL] setup failed: see above "; exit 1; fi
  $PY scripts/prefetch.py --config configs/eviction_llama_l40s.yaml --config configs/eviction_qwen_l40s.yaml \
      --config configs/server_qwen_l40s.yaml || { echo "[FAIL] model download failed"; exit 1; }
  HF_HUB_OFFLINE=1 $PY scripts/check_models_gpu.py --dtype float16 || { echo "[FAIL] GPU correctness check failed"; exit 1; }
  date > "$STORE/.setup_done"
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

evict() {   # evict <llama|qwen> <max_round>
  local m; m=$(left)
  if [ "$m" -lt 6 ]; then echo "[job] no time left for $1 round<$2"; return; fi
  say "eviction $1, rounds < $2"
  $PY scripts/run_eviction.py --config "configs/eviction_$1_l40s.yaml" --minutes "$m" --max-round "$2" \
    || echo "[job] run_eviction $1 exited with an error or was cut short (results so far are kept)"
}

evict llama 1
evict qwen 1

if [ ! -f results/profile/.done ] && [ "$(left)" -ge 20 ]; then
  say "profiling (Nsight + torch.profiler)"
  bash turing/profile_all.sh && date > results/profile/.done
fi

evict llama 3
evict qwen 3

if [ ! -f results/server_qwen_l40s/.done ] && [ "$(left)" -ge 10 ]; then
  say "Qwen full-cache baseline (one-pass)"
  mkdir -p results/server_qwen_l40s
  if $PY scripts/run_all.py --config configs/server_qwen_l40s.yaml --minutes "$(left)" && [ "$(left)" -ge 2 ] \
     && ! grep -q "time" results/server_qwen_l40s/run_summary.txt; then
    date > results/server_qwen_l40s/.done
  else
    echo "[job] baseline stopped early or had a failure (rerun continues it)"
  fi
fi

evict llama 1000000
evict qwen 1000000

say "summaries"
for r in results/eviction_*_l40s; do [ -f "$r/measurements.jsonl" ] && $PY scripts/eviction_report.py "$r" >/dev/null 2>&1; done
$PY scripts/collect_summary.py results || true
$PY - <<'PYSTATUS'
import json, pathlib
for p in sorted(pathlib.Path("results").glob("*/completion.json")):
    d = json.loads(p.read_text())
    exp, rec = d.get("expected", {}), d.get("recorded", {})
    parts = "  ".join(f"{k} {rec.get(k, 0)}/{v}" for k, v in exp.items())
    print(f"{p.parent.name:24s} complete={d.get('complete')}  {parts}  errors={d.get('unexpected_errors')}")
PYSTATUS
[ -f results/profile/.done ] && echo "profiling: done" || echo "profiling: not yet"
[ -f results/server_qwen_l40s/.done ] && echo "qwen baseline: done" || echo "qwen baseline: not yet"
say "job finished"
