#!/usr/bin/env bash
#SBATCH --job-name=kv_evict
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.out
# Phase 2c: query-agnostic compression (the cache is compressed BEFORE the question is read). Submitted by
# turing_run.ps1 -Phase2c. Reuses the phase-2 setup on node13's /scratch; writes only to p2c/. Resumable; order:
#   1  3B models, agnostic mode, RULER rounds 0-2        -> p2c/p2c_llama3b_agnostic, p2c_qwen3b_agnostic
#   2  3B models, probe mode (generic task-guide window), rounds 0-2   -> p2c/p2c_*_probe
#   3  Llama-3.1-8B, agnostic mode
#   4  everything to 6 samples per task
#   5  report (after every step)                          -> results/phase2c_report
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
HERE="$PWD"
mkdir -p logs results
STORE=${KV_STORE:-/scratch/${USER}_kv_evict}
P2="$STORE/p2"
P2C="$STORE/p2c_v2"   # p2c/ holds a first attempt whose question split failed on Llama (trimmed template)
mkdir -p "$STORE/tmp" "$P2C"
for pair in ".venv:venv" ".hf_cache:hf_cache"; do
  link=${pair%%:*}; target="$STORE/${pair#*:}"
  if [ ! -L "$link" ]; then rm -rf "$link"; ln -s "$target" "$link"; fi
done
export HF_HOME="$HERE/.hf_cache" HF_HUB_DISABLE_XET=1 TMPDIR="$STORE/tmp" PIP_NO_CACHE_DIR=1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR="$STORE/triton_cache"
PY="$HERE/.venv/bin/python"
KPY="$STORE/kvp/bin/python"

START=$(date +%s)
JOB_MINUTES=${JOB_MINUTES:-360}
RESERVE_MIN=${RESERVE_MIN:-15}
END=$(( START + (JOB_MINUTES - RESERVE_MIN) * 60 ))
left() { echo $(( (END - $(date +%s)) / 60 )); }
say() { echo -e "\n==== $* ($(( ($(date +%s) - START) / 60 )) min into job, $(left) min left) ===="; }
export DEADLINE=$END

bundle() {   # what the launcher downloads: the phase-2b report + compressed raw results (no profiler binaries)
  "$PY" scripts/phase2_report.py "$P2C"/p2c_* --out "$P2C/phase2c_report" >/dev/null 2>&1 || true
  rm -rf "$HERE/results/phase2c_report"; cp -r "$P2C/phase2c_report" "$HERE/results/" 2>/dev/null || true
  tar -czf "$HERE/results/p2c_bundle.tgz.tmp" -C "$STORE" --exclude='phase2c_report' p2c_v2 2>/dev/null \
      && mv "$HERE/results/p2c_bundle.tgz.tmp" "$HERE/results/p2c_bundle.tgz"
  echo "[bundle] $(ls -l "$HERE/results/p2c_bundle.tgz" 2>/dev/null | awk '{print $5}') bytes -> results/p2c_bundle.tgz"
}
trap bundle EXIT

say "phase 2c job ${SLURM_JOB_ID:-local} on $(hostname), limit ${JOB_MINUTES} min"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
echo "home:  $(df -h "$HERE" | tail -1)"; echo "store: $(df -h "$STORE" | tail -1)"

if [ ! -f "$STORE/.setup_done" ] || [ ! -f "$STORE/.p2_setup_done" ] || ! "$PY" -c 'import torch, transformers' 2>/dev/null; then
  echo "[FAIL] phase 2 setup not found on $(hostname):$STORE. Run the launcher with -Phase2 -Chain 1 once, then -Phase2b."
  exit 1
fi

# Models were downloaded pinned to a commit, so their cache has no refs/main and anything asking for the latest
# revision fails offline (phase 2: kvpress on the 3B models, the Llama-8B grid). Record main -> that commit.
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

export KV_RULER_DIR="$STORE/ruler"
if ! [ -f "$KV_RULER_DIR/4096.parquet" ] || ! [ -f "$KV_RULER_DIR/16384.parquet" ]; then
  say "RULER export to $KV_RULER_DIR"
  "$PY" -m kvstudy.workloads.ruler "$KV_RULER_DIR" 4096 8192 16384 \
    || HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$PY" -m kvstudy.workloads.ruler "$KV_RULER_DIR" 4096 8192 16384 \
    || echo "[warn] RULER export failed; RULER steps will try the datasets cache"
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

grid() {   # grid <config name> <max_round>
  [ "$(left)" -lt 8 ] && { echo "[job] no time for $1 round<$2"; return; }
  say "grid $1, rounds < $2"
  "$PY" scripts/run_eviction.py --config "configs/$1.yaml" --output "$P2C/$1" --minutes "$(left)" --max-round "$2" \
        --stages ruler || echo "[job] $1 stopped early or had errors (resumable)"
  bundle
}

# ---- steps -----------------------------------------------------------------------------------------------------
grid p2c_llama3b_agnostic 3
grid p2c_qwen3b_agnostic 3
grid p2c_llama3b_probe 3
grid p2c_qwen3b_probe 3
grid p2c_llama8b_agnostic 3
for run in p2c_llama3b_agnostic p2c_qwen3b_agnostic p2c_llama3b_probe p2c_qwen3b_probe p2c_llama8b_agnostic; do
  grid "$run" 1000000
done

say "status"
for r in "$P2C"/p2c_*/completion.json; do
  [ -f "$r" ] && "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); e=d['expected']; r=d['recorded']; print('%-22s complete=%s  %s  errors=%s' % (sys.argv[1].split('/')[-2], d['complete'], '  '.join('%s %s/%s' % (k, r.get(k,0), v) for k,v in e.items()), d['unexpected_errors']))" "$r"
done
say "job finished"
