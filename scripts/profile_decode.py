"""Profile one generation per method: where does GPU time go in prefill and decode?

Two kinds of output, both per method and shape:
  * torch.profiler (always works): CUDA kernel table (CSV) and a summary by kernel group (attention, matmul,
    copies/concat/gather, softmax/elementwise, other), split into prefill and decode.
  * Nsight: when this script runs under `nsys profile --capture-range=cudaProfilerApi`, the measured generation is
    wrapped in cudaProfilerStart/Stop and NVTX ranges "prefill"/"decode" (KV_NVTX=1), so nsys/ncu see only it.

  python scripts/profile_decode.py --config configs/eviction_llama_l40s.yaml --method baseline --context 4096 --batch 1
  python scripts/profile_decode.py --config ... --method h2o_style_r0.25 --context 16384 --batch 1 --torch-profiler

Method "baseline" is the original one-pass full-cache path (modelio.greedy_generate); other names are eviction
methods from run_eviction.py (e.g. full_fp16, sink_window_r0.25, snapkv_style_r0.25).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

GROUPS = [("attention", ("attention", "fmha", "flash", "sdpa", "efficient")),
          ("matmul", ("gemm", "gemv", "cutlass", "xmma", "matmul", "sm80_", "sm90_", "ampere", "cublas")),
          ("copy/concat/gather", ("copy", "cat", "concat", "index", "gather", "scatter", "memcpy", "memset")),
          ("softmax/norm/elementwise", ("softmax", "norm", "elementwise", "vectorized", "reduce", "silu", "mul", "add"))]


def group_of(name):
    low = name.lower()
    for label, keys in GROUPS:
        if any(k in low for k in keys):
            return label
    return "other"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--decode", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "results" / "profile"))
    ap.add_argument("--torch-profiler", action="store_true")
    args = ap.parse_args()

    import torch
    from run_eviction import load_experiment_config, methods, timing_ids
    from kvstudy.eviction import EvictionSpec
    from kvstudy.eviction_generation import evicting_generate
    from kvstudy.modelio import clean, greedy_generate, load_model

    cfg = load_experiment_config(args.config)
    model, tok, name, dev = load_model(cfg)
    ids = timing_ids(cfg, model.config.vocab_size, args.batch, args.context).to(dev)
    if args.method == "baseline":
        run = lambda n: greedy_generate(model, ids, n, dev)  # noqa: E731
    else:
        match = [m for m in methods(cfg, args.context) if m["method"] == args.method]
        if not match:
            raise SystemExit(f"unknown method {args.method}; choose from {[m['method'] for m in methods(cfg, args.context)]}")
        m = match[0]
        ev = cfg["eviction"]
        spec = EvictionSpec(policy=m["policy"], budget_tokens=m["budget_tokens"], sink_tokens=ev["sink_tokens"],
                            seed=cfg["seed"], snapkv_window=ev.get("snapkv_window", 32),
                            snapkv_kernel=ev.get("snapkv_kernel", 5))
        run = lambda n: evicting_generate(model, ids, n, dev, spec, prefill_chunk=ev["prefill_chunk"])  # noqa: E731

    run(2)                                   # warm-up (kernel selection, allocator growth)
    clean(dev)
    out = Path(args.out) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.method}_ctx{args.context}_b{args.batch}"
    info = dict(model=name, method=args.method, context=args.context, batch=args.batch, decode_tokens=args.decode,
                gpu=torch.cuda.get_device_name(dev), torch=torch.__version__)

    if args.torch_profiler:
        from torch.profiler import ProfilerActivity, profile, record_function
        os.environ["KV_NVTX"] = "0"
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with record_function("generation"):
                result = run(args.decode)
            torch.cuda.synchronize()
        rows = []
        for e in prof.key_averages():
            cuda_us = getattr(e, "self_device_time_total", None)
            if cuda_us is None:
                cuda_us = getattr(e, "self_cuda_time_total", 0)
            if cuda_us and cuda_us > 0:
                rows.append(dict(name=e.key, group=group_of(e.key), calls=e.count, self_cuda_ms=cuda_us / 1000))
        rows.sort(key=lambda r: -r["self_cuda_ms"])
        with open(out / f"{tag}_torch_kernels.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["name", "group", "calls", "self_cuda_ms"])
            w.writeheader()
            w.writerows(rows)
        total = sum(r["self_cuda_ms"] for r in rows)
        by_group = {}
        for r in rows:
            by_group[r["group"]] = by_group.get(r["group"], 0) + r["self_cuda_ms"]
        info.update(tool="torch.profiler", total_cuda_ms=total,
                    share_by_group={k: v / total for k, v in sorted(by_group.items(), key=lambda kv: -kv[1])} if total else {},
                    ttft_ms_profiled=result["ttft_ms"], tpot_ms_profiled=result["tpot_ms"],
                    note="Profiled run; timings are inflated by the profiler. Use the unprofiled sweep for speed.")
        (out / f"{tag}_torch_summary.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2))
        return

    # Nsight mode: cudaProfilerStart/Stop bracket exactly one measured generation, with NVTX ranges.
    os.environ["KV_NVTX"] = "1"
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    t = time.perf_counter()
    result = run(args.decode)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    info.update(tool="nsight", wall_ms=(time.perf_counter() - t) * 1000, ttft_ms=result["ttft_ms"], tpot_ms=result["tpot_ms"])
    (out / f"{tag}_nsight_run.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
