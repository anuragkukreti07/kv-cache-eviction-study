#!/usr/bin/env bash
#SBATCH --job-name=kv_evict
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.out
# Phase 2: tiered KV cache study + fused kernel. Submitted (and chained) by turing/turing_run.ps1 -Phase2.
# Every step is resumable; a chain of jobs continues where the last stopped. Order = most important first:
#   0  setup once: optimum-quanto, kvpress environment, 8B models, RULER data
#   1  kernel correctness + microbenchmark (fused vs unpack-then-attend vs FP16 SDPA)        -> p2/kernels
#   2  3B models, round 0 of needle / follow-up / ppl / RULER (all methods)                    -> p2/p2_llama3b, p2_qwen3b
#   3  replication R1 (Qwen3-8B, RULER 4K) and R2 (Llama-3-8B, RULER 8K) with kvpress         -> p2/kvpress
#   4  HF quantized cache end-to-end latency (R4)                                              -> p2/hf_quant_latency
#   5  3B models, rounds 1-2
#   6  kvpress strong baselines on the 3B models (RULER 4K)
#   7  Llama-3.1-8B grid
#   8  3B models, remaining rounds
#   9  Nsight Compute / Systems on the kernels
#  10  report (after every job)                                                                -> p2/phase2_report
# Raw results live on node13's /scratch (the shared home is nearly full). After every step a compressed bundle and
# the report are copied to ~/kv_evict/results/ so the launcher can download them.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
HERE="$PWD"
mkdir -p logs results
STORE=${KV_STORE:-/scratch/${USER}_kv_evict}
P2="$STORE/p2"
mkdir -p "$STORE/venv" "$STORE/hf_cache" "$STORE/tmp" "$P2" "$P2/kernels" "$P2/hf_quant_latency" "$P2/kvpress"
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

bundle() {   # copy what the launcher downloads: report + compressed raw results (no profiler binaries)
  "$PY" scripts/phase2_report.py "$P2"/p2_llama3b "$P2"/p2_qwen3b "$P2"/p2_llama8b --kernels "$P2/kernels" \
      --kvpress "$P2/kvpress" --hfq "$P2/hf_quant_latency" --out "$P2/phase2_report" >/dev/null 2>&1 || true
  rm -rf "$HERE/results/phase2_report"; cp -r "$P2/phase2_report" "$HERE/results/" 2>/dev/null || true
  tar -czf "$HERE/results/p2_bundle.tgz.tmp" -C "$STORE" --exclude='*.ncu-rep' --exclude='*.nsys-rep' \
      --exclude='*.sqlite' p2 2>/dev/null && mv "$HERE/results/p2_bundle.tgz.tmp" "$HERE/results/p2_bundle.tgz"
  echo "[bundle] $(du -h "$HERE/results/p2_bundle.tgz" 2>/dev/null | cut -f1) -> results/p2_bundle.tgz"
}
trap bundle EXIT

say "phase 2 job ${SLURM_JOB_ID:-local} on $(hostname), limit ${JOB_MINUTES} min"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
echo "home:  $(df -h "$HERE" | tail -1)"; echo "store: $(df -h "$STORE" | tail -1)"
echo "C compiler for Triton: $(command -v gcc || command -v cc || echo none)"

# ---- 0. setup ---------------------------------------------------------------------------------------------
if ! { [ -f "$STORE/.setup_done" ] && "$PY" -c 'import torch, transformers' 2>/dev/null; }; then
  say "base setup (venv, PyTorch, 3B models)"
  rm -f "$STORE/.setup_done"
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
if [ ! -f "$STORE/.p2_setup_done" ]; then
  say "phase 2 setup: optimum-quanto, kvpress environment, 8B models, RULER"
  "$PY" -m pip install -q optimum-quanto || echo "[warn] optimum-quanto failed (HF latency step will be skipped)"
  ok=1
  "$PY" scripts/prefetch.py --config configs/p2_llama3b.yaml --config configs/p2_qwen3b.yaml \
      --config configs/p2_llama8b.yaml || ok=0
  "$PY" - <<'PYDL' || ok=0
from huggingface_hub import snapshot_download
for repo in ("Qwen/Qwen3-8B", "unsloth/llama-3-8b-Instruct"):
    path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt", "*.jinja"])
    print("[ok]", repo, "->", path)
from datasets import load_dataset
for length in (4096, 8192, 16384):
    ds = load_dataset("simonjegou/ruler", data_dir=str(length), split="test")
    print("[ok] RULER", length, len(ds), "rows")
PYDL
  if [ ! -x "$KPY" ]; then
    "$STORE/venv/bin/python" -m venv --without-pip "$STORE/kvp" || ok=0
  fi
  "$PY" -m pip --python "$KPY" install -q "torch==2.11.0" "kvpress==0.5.5" optimum-quanto datasets pandas || ok=0
  "$KPY" -c "import kvpress, transformers, torch; print('[ok] kvpress env: transformers', transformers.__version__, 'torch', torch.__version__)" || ok=0
  "$KPY" - <<'PYDL2' || ok=0
from datasets import load_dataset
for length in (4096, 8192):
    print("[ok] kvpress-env RULER", length, len(load_dataset("simonjegou/ruler", data_dir=str(length), split="test")))
PYDL2
  if [ "$ok" = 1 ]; then date > "$STORE/.p2_setup_done"; else echo "[warn] phase 2 setup incomplete; steps that need it will retry next job"; fi
fi
# RULER as local parquet files (datasets cannot find data_dir configs in its cache once offline)
export KV_RULER_DIR="$STORE/ruler"
if ! [ -f "$KV_RULER_DIR/4096.parquet" ] || ! [ -f "$KV_RULER_DIR/8192.parquet" ] || ! [ -f "$KV_RULER_DIR/16384.parquet" ]; then
  say "RULER export to $KV_RULER_DIR"
  "$PY" -m kvstudy.workloads.ruler "$KV_RULER_DIR" 4096 8192 16384 \
    || HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$PY" -m kvstudy.workloads.ruler "$KV_RULER_DIR" 4096 8192 16384 \
    || echo "[warn] RULER export failed; RULER steps will try the datasets cache"
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# ---- helpers --------------------------------------------------------------------------------------------
grid() {   # grid <config name> <max_round>
  [ "$(left)" -lt 8 ] && { echo "[job] no time for $1 round<$2"; return; }
  say "grid $1, rounds < $2"
  "$PY" scripts/run_eviction.py --config "configs/$1.yaml" --output "$P2/$1" --minutes "$(left)" --max-round "$2" \
        --stages needle followup ppl ruler || echo "[job] $1 stopped early or had errors (resumable)"
  bundle
}
kvp() {    # kvp <out name> <model> <length> <per task> <methods...>
  local name=$1 model=$2 length=$3 per=$4; shift 4
  [ ! -f "$STORE/.p2_setup_done" ] && { echo "[job] kvpress env not ready; skipping $name"; return; }
  [ "$(left)" -lt 10 ] && { echo "[job] no time for kvpress $name"; return; }
  say "kvpress $name ($model, RULER $length)"
  local args=()
  for m in "$@"; do args+=(--method "$m"); done
  "$KPY" scripts/kvpress_bench.py --model "$model" --length "$length" --per-task "$per" --out "$P2/kvpress/$name" \
        --minutes "$(left)" "${args[@]}" || echo "[job] kvpress $name stopped early or failed (resumable)"
  bundle
}

# ---- 1. kernels ----------------------------------------------------------------------------------------------
if [ ! -f "$P2/kernels/.done" ] && [ "$(left)" -ge 20 ]; then
  say "kernel correctness + benchmark"
  "$PY" scripts/kernel_bench.py --out "$P2/kernels" && date > "$P2/kernels/.done" || echo "[job] kernel bench failed (see log)"
  bundle
fi

# ---- 2-8. accuracy grids and replication -----------------------------------------------------------------
grid p2_llama3b 1
grid p2_qwen3b 1
kvp r1_qwen3_8b Qwen/Qwen3-8B 4096 50 no_press:0 snapkv:0.5 expected_attention:0.5 streaming_llm:0.5 knorm:0.5 \
    critical_adakv_snapkv:0.5 snapkv:0.75 expected_attention:0.75
kvp r2_llama3_8b unsloth/llama-3-8b-Instruct 8192 30 no_press:0 snapkv:0.9375:qa snapkv:0.75:4:qa snapkv:0.75:qa \
    snapkv:0.875:qa
if [ ! -f "$P2/hf_quant_latency/.done" ] && [ "$(left)" -ge 20 ]; then
  say "HF quantized cache latency (R4)"
  "$PY" scripts/hf_quant_latency.py --config configs/p2_llama8b.yaml --out "$P2/hf_quant_latency" \
    && "$PY" scripts/hf_quant_latency.py --config configs/p2_llama3b.yaml --out "$P2/hf_quant_latency" --batches 1 8 \
    && date > "$P2/hf_quant_latency/.done" || echo "[job] HF latency incomplete (resumable)"
  bundle
fi
grid p2_llama3b 3
grid p2_qwen3b 3
kvp k_llama3b unsloth/Llama-3.2-3B-Instruct 4096 30 no_press:0 snapkv:0.75 expected_attention:0.75 \
    critical_adakv_snapkv:0.75 knorm:0.75 streaming_llm:0.75 no_press:0:4 no_press:0:2
kvp k_qwen3b Qwen/Qwen2.5-3B-Instruct 4096 30 no_press:0 snapkv:0.75 expected_attention:0.75 \
    critical_adakv_snapkv:0.75 knorm:0.75 streaming_llm:0.75 no_press:0:4 no_press:0:2
grid p2_llama8b 1000000
grid p2_llama3b 1000000
grid p2_qwen3b 1000000

# ---- 9. Nsight on the kernels ---------------------------------------------------------------------------------
find_tool() {
  command -v "$1" 2>/dev/null && return
  for d in /usr/local/cuda*/bin /opt/nvidia/nsight-systems/*/bin /opt/nvidia/nsight-compute/* /usr/local/bin; do
    [ -x "$d/$1" ] && { echo "$d/$1"; return; }
  done
}
if [ ! -f "$P2/kernels/.profiled" ] && [ "$(left)" -ge 20 ]; then
  say "Nsight Compute / Systems on the kernels"
  NCU=$(find_tool ncu); NSYS=$(find_tool nsys); prof="$STORE/p2_profiles"; mkdir -p "$prof" "$P2/kernels/profiles"
  for case in llama3b:32768:8:fp16 llama3b:32768:8:u2 llama3b:32768:8:t16_5_4_20_2_75 qwen3b:32768:8:u2; do
    tag=${case//:/_}
    if [ -n "$NCU" ]; then
      "$NCU" --kernel-name regex:_partial_kernel --launch-count 6 --section SpeedOfLight --section MemoryWorkloadAnalysis \
        --section LaunchStats --section Occupancy -f -o "$prof/ncu_$tag" "$PY" scripts/kernel_bench.py --ncu "$case" \
        > "$P2/kernels/profiles/ncu_$tag.log" 2>&1 \
        && "$NCU" --import "$prof/ncu_$tag.ncu-rep" --csv --page details > "$P2/kernels/profiles/ncu_${tag}_details.csv" 2>/dev/null
    fi
    if [ -n "$NSYS" ]; then
      "$NSYS" profile -t cuda,nvtx --force-overwrite true -o "$prof/nsys_$tag" "$PY" scripts/kernel_bench.py --ncu "$case" \
        > "$P2/kernels/profiles/nsys_$tag.log" 2>&1 \
        && "$NSYS" stats --report cuda_gpu_kern_sum --format csv -o "$P2/kernels/profiles/nsys_$tag" "$prof/nsys_$tag.nsys-rep" >/dev/null 2>&1
    fi
  done
  date > "$P2/kernels/.profiled"
  bundle
fi

say "status"
for r in "$P2"/p2_*/completion.json; do
  [ -f "$r" ] && "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); e=d['expected']; r=d['recorded']; print('%-14s complete=%s  %s  errors=%s' % (sys.argv[1].split('/')[-2], d['complete'], '  '.join('%s %s/%s' % (k, r.get(k,0), v) for k,v in e.items()), d['unexpected_errors']))" "$r"
done
ls "$P2/kvpress"/*/*.json 2>/dev/null | grep -v meta | wc -l | xargs echo "kvpress method results:"
[ -f "$P2/kernels/.done" ] && echo "kernels: done" || echo "kernels: not yet"
say "job finished"
