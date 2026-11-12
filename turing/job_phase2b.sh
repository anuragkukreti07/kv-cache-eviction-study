#!/usr/bin/env bash
#SBATCH --job-name=kv_evict
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.out
# Phase 2b: question-aware tiers, select-then-quantize hybrids, kernel v2. Submitted by turing_run.ps1 -Phase2b.
# Reuses the phase-2 setup (venvs, models, RULER export) on node13's /scratch. Writes only to p2b/, so phase-2 results
# are never touched. Every step is resumable; order = most important first:
#   1  kernel v2: correctness + v1/v2/naive/FP16 timings, eager and CUDA-graphed            -> p2b/kernels_v2
#   2  3B models, RULER/needle/follow-up rounds 0-3 (all phase-2b methods + anchors)       -> p2b/p2b_llama3b, p2b_qwen3b
#   3  kvpress strong baselines on the 3B models (failed in phase 2: model revision offline) -> p2b/kvpress
#   4  Llama-3.1-8B reduced grid (failed in phase 2)                                         -> p2b/p2b_llama8b
#   5  3B models, remaining rounds
#   6  Nsight Compute on kernel v2
#   7  report (after every step)                                                             -> results/phase2b_report
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
HERE="$PWD"
mkdir -p logs results
STORE=${KV_STORE:-/scratch/${USER}_kv_evict}
P2="$STORE/p2"
P2B="$STORE/p2b"
mkdir -p "$STORE/tmp" "$P2B" "$P2B/kernels_v2" "$P2B/kvpress"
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
  "$PY" scripts/phase2_report.py "$P2B"/p2b_llama3b "$P2B"/p2b_qwen3b "$P2B"/p2b_llama8b --kernels "$P2B/kernels_v2" \
      --kvpress "$P2B/kvpress" --out "$P2B/phase2b_report" >/dev/null 2>&1 || true
  rm -rf "$HERE/results/phase2b_report"; cp -r "$P2B/phase2b_report" "$HERE/results/" 2>/dev/null || true
  tar -czf "$HERE/results/p2b_bundle.tgz.tmp" -C "$STORE" --exclude='*.ncu-rep' --exclude='*.nsys-rep' \
      --exclude='*.sqlite' p2b 2>/dev/null && mv "$HERE/results/p2b_bundle.tgz.tmp" "$HERE/results/p2b_bundle.tgz"
  echo "[bundle] $(ls -l "$HERE/results/p2b_bundle.tgz" 2>/dev/null | awk '{print $5}') bytes -> results/p2b_bundle.tgz"
}
trap bundle EXIT

say "phase 2b job ${SLURM_JOB_ID:-local} on $(hostname), limit ${JOB_MINUTES} min"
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
  "$PY" scripts/run_eviction.py --config "configs/$1.yaml" --output "$P2B/$1" --minutes "$(left)" --max-round "$2" \
        --stages needle followup ruler || echo "[job] $1 stopped early or had errors (resumable)"
  bundle
}
kvp() {    # kvp <out name> <model> <revision> <length> <per task> <methods...>
  local name=$1 model=$2 rev=$3 length=$4 per=$5; shift 5
  [ "$(left)" -lt 10 ] && { echo "[job] no time for kvpress $name"; return; }
  say "kvpress $name ($model, RULER $length)"
  local args=()
  for m in "$@"; do args+=(--method "$m"); done
  "$KPY" scripts/kvpress_bench.py --model "$model" --revision "$rev" --length "$length" --per-task "$per" \
        --out "$P2B/kvpress/$name" --minutes "$(left)" "${args[@]}" || echo "[job] kvpress $name stopped early or failed (resumable)"
  bundle
}

# ---- 1. kernel v2 -------------------------------------------------------------------------------------------
if [ ! -f "$P2B/kernels_v2/.done" ] && [ "$(left)" -ge 30 ]; then
  say "kernel v2: correctness + benchmark (v1 vs v2, eager and CUDA graphs)"
  "$PY" scripts/kernel_bench.py --v2 --out "$P2B/kernels_v2" && date > "$P2B/kernels_v2/.done" \
    || echo "[job] kernel v2 bench failed (see log)"
  bundle
fi

# ---- 2-5. accuracy -------------------------------------------------------------------------------------------
grid p2b_llama3b 4
grid p2b_qwen3b 4
kvp k_llama3b unsloth/Llama-3.2-3B-Instruct 006f5dcd1393c3add266de40994ba96225e9689d 4096 30 no_press:0 snapkv:0.75 \
    expected_attention:0.75 critical_adakv_snapkv:0.75 knorm:0.75 streaming_llm:0.75 snapkv:0.75:qa no_press:0:4 no_press:0:2
kvp k_qwen3b Qwen/Qwen2.5-3B-Instruct aa8e72537993ba99e69dfaafa59ed015b17504d1 4096 30 no_press:0 snapkv:0.75 \
    expected_attention:0.75 critical_adakv_snapkv:0.75 knorm:0.75 streaming_llm:0.75 snapkv:0.75:qa no_press:0:4 no_press:0:2
grid p2b_llama8b 1000000
grid p2b_llama3b 1000000
grid p2b_qwen3b 1000000

# ---- 6. Nsight Compute on kernel v2 ---------------------------------------------------------------------------
find_tool() {
  command -v "$1" 2>/dev/null && return
  for d in /usr/local/cuda*/bin /opt/nvidia/nsight-compute/* /usr/local/bin; do
    [ -x "$d/$1" ] && { echo "$d/$1"; return; }
  done
}
if [ ! -f "$P2B/kernels_v2/.profiled" ] && [ "$(left)" -ge 20 ]; then
  say "Nsight Compute on kernel v2"
  NCU=$(find_tool ncu); prof="$STORE/p2b_profiles"; mkdir -p "$prof" "$P2B/kernels_v2/profiles"
  if [ -n "$NCU" ]; then
    for case in llama3b:32768:8:u2 llama3b:32768:8:u4 llama3b:32768:8:t16_5_4_20_2_75 qwen3b:32768:8:u2; do
      tag=${case//:/_}
      "$NCU" --kernel-name regex:_partial_kernel_v2 --launch-count 4 --section SpeedOfLight --section MemoryWorkloadAnalysis \
        --section LaunchStats --section Occupancy -f -o "$prof/ncu_v2_$tag" "$PY" scripts/kernel_bench.py --v2 --ncu "$case" \
        > "$P2B/kernels_v2/profiles/ncu_v2_$tag.log" 2>&1 \
        && "$NCU" --import "$prof/ncu_v2_$tag.ncu-rep" --csv --page details > "$P2B/kernels_v2/profiles/ncu_v2_${tag}_details.csv" 2>/dev/null
    done
  else
    echo "[job] ncu not found; skipping profiles"
  fi
  date > "$P2B/kernels_v2/.profiled"
  bundle
fi

say "status"
for r in "$P2B"/p2b_*/completion.json; do
  [ -f "$r" ] && "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); e=d['expected']; r=d['recorded']; print('%-14s complete=%s  %s  errors=%s' % (sys.argv[1].split('/')[-2], d['complete'], '  '.join('%s %s/%s' % (k, r.get(k,0), v) for k,v in e.items()), d['unexpected_errors']))" "$r"
done
ls "$P2B/kvpress"/*/*.json 2>/dev/null | grep -v meta | wc -l | xargs echo "kvpress method results (3B baselines):"
[ -f "$P2B/kernels_v2/.done" ] && echo "kernel v2: done" || echo "kernel v2: not yet"
say "job finished"
