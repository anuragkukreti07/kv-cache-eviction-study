#!/usr/bin/env bash
# Profiling on the GPU node: Nsight Systems (+ Nsight Compute if allowed) and torch.profiler, for both models.
#   bash turing/profile_all.sh            (called by turing/job_eviction.sh; resumable: finished cases are skipped)
# Output: results/profile/<run_name>/  (*.nsys-rep, *_kern_sum.csv, *_nvtx_sum.csv, *_torch_*.{csv,json}, ncu files)
# Cases per model:
#   baseline (one-pass prefill, full cache) at 4K x1, 16K x1, 16K x8
#   seven chunked-prefill methods at 16K x1, 25% budget: full_fp16 + recent, sink_window, h2o, random, knorm, snapkv
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=results/profile
mkdir -p "$OUT"
DEADLINE=${DEADLINE:-0}       # unix seconds; 0 = no limit
SKIPPED=0
left() { [ "$DEADLINE" = 0 ] && echo 9999 || echo $(( (DEADLINE - $(date +%s)) / 60 )); }

find_tool() {
  local name=$1
  command -v "$name" 2>/dev/null && return
  for d in /usr/local/cuda*/bin /opt/nvidia/nsight-systems/*/bin /opt/nvidia/nsight-compute/* /usr/local/cuda*/nsight-systems*/bin \
           /usr/local/cuda*/nsight-compute* /opt/nvidia/nsight*/bin; do
    [ -x "$d/$name" ] && { echo "$d/$name"; return; }
  done
}
# module systems: try loading cuda if nsys is missing
if ! command -v nsys >/dev/null 2>&1 && command -v module >/dev/null 2>&1; then module load cuda >/dev/null 2>&1 || true; fi
NSYS=$(find_tool nsys); NCU=$(find_tool ncu)
{
  echo "nsys: ${NSYS:-not found}"; [ -n "$NSYS" ] && "$NSYS" --version
  echo "ncu: ${NCU:-not found}";   [ -n "$NCU" ] && "$NCU" --version
  nvidia-smi -q | head -60
} > "$OUT/tools.txt" 2>&1
cat "$OUT/tools.txt" | head -6

stats() {   # stats <rep> <prefix>: kernel, NVTX and memcpy summaries as CSV (report names changed across nsys versions)
  local rep=$1 pre=$2
  for pair in "cuda_gpu_kern_sum gpukernsum kern_sum" "nvtx_sum nvtxsum nvtx_sum" "cuda_gpu_mem_time_sum gpumemtimesum mem_sum" \
              "nvtx_kern_sum nvtx_kern_sum nvtx_kern_sum"; do
    set -- $pair
    "$NSYS" stats --report "$1" --format csv --force-export=true -o "${pre}_$3" "$rep" >/dev/null 2>&1 \
      || "$NSYS" stats --report "$2" --format csv -o "${pre}_$3" "$rep" >/dev/null 2>&1 || true
  done
}

run_case() {   # run_case <config> <method> <context> <batch>
  local cfg=$1 method=$2 ctx=$3 batch=$4
  local name; name=$(grep -m1 '^run_name:' "$cfg" | awk '{print $2}')
  local dir="$OUT/$name" tag="${method}_ctx${ctx}_b${batch}"
  mkdir -p "$dir"
  if [ "$(left)" -lt 8 ]; then echo "[profile] out of time, skipping $name $tag"; SKIPPED=1; return; fi
  if [ ! -f "$dir/${tag}_torch_summary.json" ]; then
    echo "[profile] torch.profiler $name $tag"
    $PY scripts/profile_decode.py --config "$cfg" --method "$method" --context "$ctx" --batch "$batch" --torch-profiler \
      > "$dir/${tag}_torch.log" 2>&1 || echo "[profile] torch.profiler failed (see $dir/${tag}_torch.log)"
  fi
  if [ -n "$NSYS" ] && [ ! -f "$dir/${tag}.nsys-rep" ] && [ ! -f "$dir/${tag}.nsys-rep.moved" ]; then
    echo "[profile] nsys $name $tag"
    "$NSYS" profile -t cuda,nvtx,cublas --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true \
      -o "$dir/${tag}" $PY scripts/profile_decode.py --config "$cfg" --method "$method" --context "$ctx" --batch "$batch" \
      > "$dir/${tag}_nsys.log" 2>&1 || echo "[profile] nsys failed (see $dir/${tag}_nsys.log)"
    if [ -f "$dir/${tag}.nsys-rep" ]; then
      stats "$dir/${tag}.nsys-rep" "$dir/${tag}"
      # keep the full report in home only while there is room; otherwise it stays on node13's /scratch
      free_mb=$(df -BM --output=avail "$dir" | tail -1 | tr -dc 0-9)
      if [ -n "${KV_NSYS_DIR:-}" ] && [ "${free_mb:-0}" -lt 1500 ]; then
        mkdir -p "$KV_NSYS_DIR/$name" && mv "$dir/${tag}.nsys-rep" "$KV_NSYS_DIR/$name/" \
          && echo "$KV_NSYS_DIR/$name/${tag}.nsys-rep (home nearly full)" > "$dir/${tag}.nsys-rep.moved"
      fi
    fi
  fi
}

run_ncu() {    # Nsight Compute on decode kernels only; often blocked by GPU counter permissions on shared clusters
  local cfg=$1 method=$2 ctx=$3
  local name; name=$(grep -m1 '^run_name:' "$cfg" | awk '{print $2}')
  local dir="$OUT/$name" tag="ncu_${method}_ctx${ctx}_b1"
  [ -z "$NCU" ] && return
  [ -f "$dir/${tag}.ncu-rep" ] || [ -f "$dir/${tag}.failed" ] && return
  [ "$(left)" -lt 15 ] && { SKIPPED=1; return; }
  echo "[profile] ncu $name $tag"
  if "$NCU" --profile-from-start off --nvtx --nvtx-include "decode/" --launch-count 120 \
       --section SpeedOfLight --section MemoryWorkloadAnalysis --section LaunchStats --section Occupancy \
       -f -o "$dir/${tag}" $PY scripts/profile_decode.py --config "$cfg" --method "$method" --context "$ctx" --batch 1 --decode 4 \
       > "$dir/${tag}.log" 2>&1 && [ -f "$dir/${tag}.ncu-rep" ]; then
    "$NCU" --import "$dir/${tag}.ncu-rep" --csv --page details > "$dir/${tag}_details.csv" 2>/dev/null || true
    "$NCU" --import "$dir/${tag}.ncu-rep" --csv --page raw > "$dir/${tag}_raw.csv" 2>/dev/null || true
  else
    grep -qi "ERR_NVGPUCTRPERM\|permission" "$dir/${tag}.log" && echo "[profile] ncu: no permission for GPU counters (expected on shared nodes)"
    touch "$dir/${tag}.failed"
  fi
}

for model in llama qwen; do
  cfg=configs/eviction_${model}_l40s.yaml
  run_case "$cfg" baseline 4096 1
  run_case "$cfg" baseline 16384 1
  run_case "$cfg" baseline 16384 8
  for m in full_fp16 recent_r0.25 sink_window_r0.25 h2o_style_r0.25 random_r0.25 knorm_r0.25 snapkv_style_r0.25; do
    run_case "$cfg" "$m" 16384 1
  done
done
for model in llama qwen; do
  run_ncu configs/eviction_${model}_l40s.yaml full_fp16 16384
  run_ncu configs/eviction_${model}_l40s.yaml h2o_style_r0.25 16384
done
$PY - <<'PYSUM' || true
# one table: share of profiled GPU time by kernel group, per model/method/shape
import csv, json, pathlib
rows = []
for p in sorted(pathlib.Path("results/profile").glob("*/*_torch_summary.json")):
    d = json.loads(p.read_text())
    rows.append(dict(run=p.parent.name, method=d["method"], context=d["context"], batch=d["batch"],
                     total_cuda_ms=round(d["total_cuda_ms"], 1),
                     **{k: round(100 * v, 1) for k, v in d.get("share_by_group", {}).items()}))
if rows:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open("results/profile/kernel_groups_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"[profile] summary of {len(rows)} cases -> results/profile/kernel_groups_summary.csv")
PYSUM
exit $SKIPPED    # nonzero = some cases still to do; the next job continues them
