#!/usr/bin/env bash
#SBATCH --job-name=kv_evict
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.out
# Phase 4 add-on: energy per generated token (NVML board energy counter), FP16 vs packed INT4 / INT3 with our kernel,
# whole decode step in a CUDA graph. Submitted by turing_run.ps1 -Phase4Energy (1 job, ~1.5-2 h). Resumable.
#   0  setup check (reuses node13's /scratch install from phase 4; reinstalls only if it was wiped)
#   1  energy: Llama-3B, Qwen-3B, Llama-8B x context 4K/16K x batch 1/8/16/32 x 4 formats x 3 rounds -> p4/energy
#   2  summary (after every model)                                                                 -> p4/energy/energy_summary.md
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
HERE="$PWD"
mkdir -p logs results
STORE=${KV_STORE:-/scratch/${USER}_kv_evict}
P4="$STORE/p4"
EN="$P4/energy"
mkdir -p "$STORE/venv" "$STORE/hf_cache" "$STORE/tmp" "$P4" "$EN"
for pair in ".venv:venv" ".hf_cache:hf_cache"; do
  link=${pair%%:*}; target="$STORE/${pair#*:}"
  if [ ! -L "$link" ]; then rm -rf "$link"; ln -s "$target" "$link"; fi
done
export HF_HOME="$HERE/.hf_cache" HF_HUB_DISABLE_XET=1 TMPDIR="$STORE/tmp" PIP_NO_CACHE_DIR=1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR="$STORE/triton_cache"
PY="$HERE/.venv/bin/python"

START=$(date +%s)
JOB_MINUTES=${JOB_MINUTES:-360}
RESERVE_MIN=${RESERVE_MIN:-15}
END=$(( START + (JOB_MINUTES - RESERVE_MIN) * 60 ))
left() { echo $(( (END - $(date +%s)) / 60 )); }
say() { echo -e "\n==== $* ($(( ($(date +%s) - START) / 60 )) min into job, $(left) min left) ===="; }
export DEADLINE=$END

bundle() {   # what the launcher downloads: the energy rows + summary (small)
  "$PY" scripts/p4_energy_report.py "$EN" >/dev/null 2>&1 || true
  tar -czf "$HERE/results/p4_energy_bundle.tgz.tmp" -C "$STORE" p4/energy 2>/dev/null \
      && mv "$HERE/results/p4_energy_bundle.tgz.tmp" "$HERE/results/p4_energy_bundle.tgz"
  echo "[bundle] $(ls -l "$HERE/results/p4_energy_bundle.tgz" 2>/dev/null | awk '{print $5}') bytes -> results/p4_energy_bundle.tgz"
}
trap bundle EXIT

say "phase 4 energy job ${SLURM_JOB_ID:-local} on $(hostname), limit ${JOB_MINUTES} min"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
echo "home:  $(df -h "$HERE" | tail -1)"; echo "store: $(df -h "$STORE" | tail -1)"

# ---- 0. setup ----------------------------------------------------------------------------------------------
if ! { [ -f "$STORE/.setup_done" ] && "$PY" -c 'import torch, transformers, triton' 2>/dev/null; }; then
  say "base setup (venv, PyTorch, transformers): node13's /scratch was wiped, so this runs once (~30-60 min)"
  rm -f "$STORE/.setup_done" "$STORE/.p4_setup_done"
  if [ ! -x "$STORE/venv/bin/python" ]; then
    for c in python3.12 python3.11 python3.10 python3; do
      if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
        "$c" -m venv --without-pip "$STORE/venv" && break
      fi
    done
  fi
  bash setup_server.sh || { echo "[FAIL] base setup failed"; exit 1; }
  date > "$STORE/.setup_done"
fi
if [ ! -f "$STORE/.p4_setup_done" ]; then
  say "phase 4 setup: the three models (pinned commits) and RULER"
  ok=1
  "$PY" scripts/prefetch.py --config configs/p2b_llama3b.yaml --config configs/p2b_qwen3b.yaml \
      --config configs/p2b_llama8b.yaml || ok=0
  "$PY" -c "from datasets import load_dataset; [print('[ok] RULER', n, len(load_dataset('simonjegou/ruler', data_dir=str(n), split='test'))) for n in (4096, 16384)]" || ok=0
  if [ "$ok" = 1 ]; then date > "$STORE/.p4_setup_done"; else echo "[warn] phase 4 setup incomplete; the next job retries"; fi
fi
export KV_RULER_DIR="$STORE/ruler"
if ! [ -f "$KV_RULER_DIR/4096.parquet" ] || ! [ -f "$KV_RULER_DIR/16384.parquet" ]; then
  say "RULER export to $KV_RULER_DIR"
  "$PY" -m kvstudy.workloads.ruler "$KV_RULER_DIR" 4096 16384 \
    || HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$PY" -m kvstudy.workloads.ruler "$KV_RULER_DIR" 4096 16384 \
    || echo "[warn] RULER export failed; RULER steps will try the datasets cache"
fi
# Models were downloaded pinned to a commit: record main -> that commit so "latest" resolves offline.
"$PY" - <<'PYREFS' || echo "[warn] could not write refs/main files"
import os
hub = os.path.join(os.environ["HF_HOME"], "hub")
for d in sorted(os.listdir(hub)) if os.path.isdir(hub) else []:
    if not d.startswith("models--"):
        continue
    snaps = os.path.join(hub, d, "snapshots")
    ref = os.path.join(hub, d, "refs", "main")
    shas = sorted(os.listdir(snaps)) if os.path.isdir(snaps) else []
    if len(shas) == 1 and not os.path.exists(ref):
        os.makedirs(os.path.dirname(ref), exist_ok=True)
        open(ref, "w").write(shas[0])
        print("[refs] main ->", shas[0][:10], d)
PYREFS
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
echo "versions: $("$PY" -c 'import torch, transformers, triton; print("torch", torch.__version__, "transformers", transformers.__version__, "triton", triton.__version__)' 2>&1)"

# ---- helpers ------------------------------------------------------------------------------------------------
step() {     # step <marker> <minimum minutes> <description> <command...>: run once, skip when its marker exists
  local marker=$1 need=$2 desc=$3; shift 3
  [ -f "$marker" ] && { echo "[job] already done: $desc"; return; }
  [ "$(left)" -lt "$need" ] && { echo "[job] not enough time left for: $desc (next job continues)"; return; }
  say "$desc"
  if "$@"; then date > "$marker"; else echo "[job] $desc stopped early or failed (resumable)"; fi
  bundle
}

# ---- GPU state before anything runs (power limit, clocks, other processes) -------------------------------------
nvidia-smi -q -d POWER,CLOCK,PERFORMANCE,TEMPERATURE > "$EN/nvidia_smi_before.txt" 2>&1 || true
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$EN/gpu_processes_before.txt" 2>&1 || true
grep -E "Power Draw|Power Limit|Graphics|SM  |Performance State" "$EN/nvidia_smi_before.txt" | head -12

# ---- 1. energy per token ----------------------------------------------------------------------------------------
for m in llama3b qwen3b llama8b; do
  step "$EN/.done_$m" 12 "energy per token: $m" \
    "$PY" scripts/p4_energy.py --config "configs/p2b_$m.yaml" --out "$EN" --minutes "$(left)"
done

nvidia-smi -q -d POWER,CLOCK,PERFORMANCE,TEMPERATURE > "$EN/nvidia_smi_after.txt" 2>&1 || true
say "status"
for f in "$EN"/*.jsonl; do
  [ -f "$f" ] && echo "$(basename "$f"): $(grep -c '"kind": "run"' "$f") runs, $(grep -c '"oom"' "$f") out-of-memory, $(grep -c '"error"' "$f") errors, $(grep -c '"shared_gpu": true' "$f") on a shared GPU"
done
bundle
sed -n 1,60p "$EN/energy_summary.md" 2>/dev/null
say "job finished"
