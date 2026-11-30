#!/usr/bin/env bash
#SBATCH --job-name=kv_evict
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.out
# Phase 4: answers to the Evaluation 2 feedback. Submitted by turing_run.ps1 -Phase4 (3 chained jobs). Every step is
# resumable and skipped once done; results go to node13's /scratch and a bundle is copied home after every step.
#   0  setup (node13's /scratch was wiped): venv + PyTorch 2.11 + transformers 5.19, the 3 models, RULER parquet
#   1  kernel: INT3 correctness + speed, register / occupancy sweep             -> p4/kernel        (feedback 3)
#   2  whole decode step in one CUDA graph, FP16 vs INT4 vs INT3, 3 models      -> p4/graph         (feedback 3)
#   3  self-recall with a 128-token summary, 3B models                          -> p4/p4_*_recall128 (feedback 2)
#   4  INT3 end to end: decode speed / largest batch, 3 models                  -> p4/e2e_speed_int3 (feedback 3)
#   5  INT3 end to end: accuracy on real RULER prompts, 3 models                -> p4/e2e_accuracy_int3
#   6  self-recall with a 64-token summary (3B), then 128 and 64 on Llama-8B    -> p4/p4_*_recall64/128
#   7  Nsight Compute: default vs best sweep config                             -> p4/kernel/profiles
#   8  report (after every step)                                                 -> results/phase4_report
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
HERE="$PWD"
mkdir -p logs results
STORE=${KV_STORE:-/scratch/${USER}_kv_evict}
P4="$STORE/p4"
mkdir -p "$STORE/venv" "$STORE/hf_cache" "$STORE/tmp" "$P4" "$P4/kernel" "$P4/graph" "$P4/e2e_speed_int3" \
         "$P4/e2e_accuracy_int3"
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

bundle() {   # what the launcher downloads: the recall report + compressed raw results (no profiler binaries)
  "$PY" scripts/phase2_report.py "$P4"/p4_*_recall* --out "$P4/phase4_report" >/dev/null 2>&1 || true
  rm -rf "$HERE/results/phase4_report"; cp -r "$P4/phase4_report" "$HERE/results/" 2>/dev/null || true
  tar -czf "$HERE/results/p4_bundle.tgz.tmp" -C "$STORE" --exclude='phase4_report' --exclude='*.ncu-rep' p4 2>/dev/null \
      && mv "$HERE/results/p4_bundle.tgz.tmp" "$HERE/results/p4_bundle.tgz"
  echo "[bundle] $(ls -l "$HERE/results/p4_bundle.tgz" 2>/dev/null | awk '{print $5}') bytes -> results/p4_bundle.tgz"
}
trap bundle EXIT

say "phase 4 job ${SLURM_JOB_ID:-local} on $(hostname), limit ${JOB_MINUTES} min"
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
e2e() {      # e2e <script> <model config> <extra args...>  (resumable scripts: they skip finished rows)
  local script=$1 conf=$2; shift 2
  [ "$(left)" -lt 10 ] && { echo "[job] no time for $script $conf"; return 1; }
  say "$script $conf"
  "$PY" "scripts/$script.py" --config "configs/$conf.yaml" --minutes "$(left)" "$@"
  local rc=$?; bundle; return $rc
}
grid() {     # grid <config name>
  [ "$(left)" -lt 8 ] && { echo "[job] no time for $1"; return; }
  say "recall run $1"
  "$PY" scripts/run_eviction.py --config "configs/$1.yaml" --output "$P4/$1" --minutes "$(left)" --max-round 1000000 \
        --stages ruler || echo "[job] $1 stopped early or had errors (resumable)"
  bundle
}

# ---- 1. kernel: INT3 + register sweep ------------------------------------------------------------------------
step "$P4/kernel/.done" 25 "kernel: INT3 correctness and speed, register/occupancy sweep" \
  "$PY" scripts/p4_kernel.py --out "$P4/kernel" --minutes "$(left)"

# ---- 2. whole-step CUDA graph ----------------------------------------------------------------------------------
for m in llama3b qwen3b llama8b; do
  step "$P4/graph/.done_$m" 15 "whole decode step in a CUDA graph: $m" e2e p4_graph_bench "p2b_$m" --out "$P4/graph"
done

# ---- 3. longer self-recall (128 tokens), 3B models ---------------------------------------------------------------
grid p4_llama3b_recall128
grid p4_qwen3b_recall128
# follow-up: same 128-token summaries, scorer window widened to 128 queries (reads the whole summary)
grid p4_llama3b_recall128w
grid p4_qwen3b_recall128w

# ---- 4. INT3 end to end: speed / largest batch ------------------------------------------------------------------
for m in llama3b qwen3b llama8b; do
  step "$P4/e2e_speed_int3/.done_$m" 15 "INT3 end-to-end speed: $m" \
    e2e e2e_bench "p2b_$m" --out "$P4/e2e_speed_int3" --formats fp16 fused_u4 fused_u3 fused_t4_50_3_50
done

# ---- 5. INT3 end to end: accuracy on real prompts ----------------------------------------------------------------
step "$P4/e2e_accuracy_int3/.done_llama3b" 15 "INT3 end-to-end accuracy: llama3b" \
  e2e e2e_accuracy p2b_llama3b --out "$P4/e2e_accuracy_int3" --per-task 4 --formats fp16 fused_u4 fused_u3 naive_u3
step "$P4/e2e_accuracy_int3/.done_qwen3b" 15 "INT3 end-to-end accuracy: qwen3b" \
  e2e e2e_accuracy p2b_qwen3b --out "$P4/e2e_accuracy_int3" --per-task 4 --formats fp16 fused_u4 fused_u3 naive_u3
step "$P4/e2e_accuracy_int3/.done_llama8b" 15 "INT3 end-to-end accuracy: llama8b" \
  e2e e2e_accuracy p2b_llama8b --out "$P4/e2e_accuracy_int3" --per-task 3 --formats fp16 fused_u4 fused_u3 naive_u3

# ---- 6. more recall runs -----------------------------------------------------------------------------------------
grid p4_llama3b_recall64
grid p4_qwen3b_recall64
grid p4_llama8b_recall128
grid p4_llama8b_recall64

# ---- 7. Nsight Compute on the default and the best sweep configuration --------------------------------------------
find_tool() {
  command -v "$1" 2>/dev/null && return
  for d in /usr/local/cuda*/bin /opt/nvidia/nsight-compute/* /usr/local/bin; do
    [ -x "$d/$1" ] && { echo "$d/$1"; return; }
  done
}
if [ ! -f "$P4/kernel/.profiled" ] && [ -f "$P4/kernel/sweep_summary.json" ] && [ "$(left)" -ge 20 ]; then
  say "Nsight Compute: default vs best sweep configuration"
  NCU=$(find_tool ncu); prof="$STORE/p4_profiles"; mkdir -p "$prof" "$P4/kernel/profiles"
  if [ -n "$NCU" ]; then
    cases=$("$PY" - "$P4/kernel/sweep_summary.json" <<'PYC'
import json, sys
s = json.load(open(sys.argv[1]))
for key in ("llama3b_32768x8_u2", "llama3b_32768x8_u3", "llama3b_32768x8_u4"):
    e = s.get(key) or {}
    mix = key.split("_")[-1]
    print(f"llama3b:32768:8:{mix}:4:None:None")
    b = e.get("best")
    if b:
        print(f"llama3b:32768:8:{mix}:{b['num_warps']}:{b['num_stages']}:{b['maxnreg']}")
PYC
)
    for case in $cases; do
      tag=${case//:/_}
      "$NCU" --kernel-name regex:_partial_kernel_v2 --launch-count 4 --section SpeedOfLight --section MemoryWorkloadAnalysis \
        --section LaunchStats --section Occupancy -f -o "$prof/ncu_p4_$tag" "$PY" scripts/p4_kernel.py --ncu "$case" \
        > "$P4/kernel/profiles/ncu_p4_$tag.log" 2>&1 \
        && "$NCU" --import "$prof/ncu_p4_$tag.ncu-rep" --csv --page details > "$P4/kernel/profiles/ncu_p4_${tag}_details.csv" 2>/dev/null
    done
  else
    echo "[job] ncu not found; skipping profiles"
  fi
  date > "$P4/kernel/.profiled"
  bundle
fi

say "status"
for r in "$P4"/p4_*/completion.json; do
  [ -f "$r" ] && "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); e=d['expected']; r=d['recorded']; print('%-24s complete=%s  %s  errors=%s' % (sys.argv[1].split('/')[-2], d['complete'], '  '.join('%s %s/%s' % (k, r.get(k,0), v) for k,v in e.items()), d['unexpected_errors']))" "$r"
done
for f in "$P4"/graph/*.jsonl "$P4"/e2e_speed_int3/*.jsonl "$P4"/e2e_accuracy_int3/*.jsonl; do
  [ -f "$f" ] && echo "$(basename "$(dirname "$f")")/$(basename "$f"): $(wc -l < "$f") rows, $(grep -c '"oom"' "$f") out-of-memory, $(grep -c '"error"' "$f") errors"
done
ls "$P4"/kernel/ 2>/dev/null
say "job finished"
