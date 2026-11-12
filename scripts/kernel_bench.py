"""Decode-attention microbenchmark: fused tiered Triton kernel vs unpack-then-SDPA vs FP16 SDPA (one layer, one step).

  python scripts/kernel_bench.py --out results/kernels            # correctness + full grid (~30-60 min on an L40S)
  python scripts/kernel_bench.py --out results/kernels --quick    # a few shapes
  python scripts/kernel_bench.py --ncu llama3b:16384:8:u2          # one case, looped, for Nsight Compute

For every model shape x tokens per sequence x batch x precision mix it records:
  sdpa_fp16_ms   dense FP16 cache, PyTorch SDPA (flash / mem-efficient)     <- the uncompressed baseline
  naive_ms       same compressed pages, unpacked to a dense FP16 copy, then SDPA   <- "convert back, then attend"
  fused_ms       our kernel reading the compressed pages directly
  cache_bytes    bytes the fused kernel must read; gbps = cache_bytes / fused time; pct_bw = gbps / 745 GB/s
Speedups: fused vs naive (the systems claim) and fused vs FP16 SDPA (what the compression buys).
Times are medians from triton.testing.do_bench. Results: kernel_bench.csv, kernel_summary.json, correctness.json.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS = {   # KV heads, query heads per KV head, layers
    "llama3b": (8, 3, 28), "qwen3b": (2, 8, 36), "llama8b": (8, 4, 32)}
MIXES = {
    "fp16": [(16, 1.0)], "u8": [(8, 1.0)], "u4": [(4, 1.0)], "u2": [(2, 1.0)],
    "t16_10_4_30_2_60": [(16, 0.10), (4, 0.30), (2, 0.60)],
    "t16_5_4_20_2_75": [(16, 0.05), (4, 0.20), (2, 0.75)],
    "t16_10_2_90": [(16, 0.10), (2, 0.90)],
    "t16_5_2_95": [(16, 0.05), (2, 0.95)],
    "t4_30_2_70": [(4, 0.30), (2, 0.70)],
}
PEAK_GBPS = 745.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "results" / "kernels"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ncu", default=None, help="model:tokens:batch:mix  (loops one case for Nsight Compute)")
    ap.add_argument("--max-gib", type=float, default=14.0, help="skip shapes whose dense FP16 K+V exceed this")
    ap.add_argument("--tokens", type=int, nargs="+", default=None, help="override the tokens-per-sequence list")
    ap.add_argument("--cpu-test", action="store_true", help="plumbing test in the Triton interpreter (no GPU)")
    args = ap.parse_args()
    import torch
    import torch.nn.functional as F
    import triton
    from kvstudy.kernels.tiered_attn import TieredKV, assign_bits, fused_decode, naive_decode, reference_decode
    if args.cpu_test:
        dev = torch.device("cpu")

        def _bench(fn, quantiles=None):
            t = time.perf_counter()
            fn()
            return [(time.perf_counter() - t) * 1000]
        triton.testing.do_bench = _bench
        torch.cuda.get_device_name = lambda *a: "cpu-interpreter"
    elif not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")
    else:
        dev = torch.device("cuda")
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)

    def tensors(kvh, g, n, b):
        d = 128
        chan = torch.ones(d, device=dev)
        chan[::17] = 6.0
        k = (torch.randn(b, kvh, n, d, device=dev) * chan).half()
        v = torch.randn(b, kvh, n, d, device=dev).half()
        q = torch.randn(b, kvh * g, d, device=dev).half()
        return q, k, v

    if args.ncu:
        model, n, b, mix = args.ncu.split(":")
        kvh, g, _ = MODELS[model]
        q, k, v = tensors(kvh, g, int(n), int(b))
        cache = TieredKV(k, v, assign_bits(int(b), kvh, int(n) // 32, MIXES[mix], gen, device=dev))
        for _ in range(5):
            fused_decode(q, cache)
            naive_decode(q, cache)
            F.scaled_dot_product_attention(q[:, :, None], k, v, enable_gqa=True)
        torch.cuda.synchronize()
        print("[ncu] done", args.ncu)
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = dict(gpu=torch.cuda.get_device_name(dev), torch=torch.__version__, triton=triton.__version__,
                started=time.strftime("%Y-%m-%d %H:%M:%S"))

    # ---- correctness on every mix and shape family ------------------------------------------------------
    checks = []
    for model, (kvh, g, _) in MODELS.items():
        for mix, spec in MIXES.items():
            n_chk = 256 if args.cpu_test else 2048
            q, k, v = tensors(kvh, g, n_chk, 2)
            cache = TieredKV(k, v, assign_bits(2, kvh, n_chk // 32, spec, gen, device=dev))
            ref = reference_decode(q, cache)
            fused = fused_decode(q, cache).float()
            naive = naive_decode(q, cache).float()
            err_f = (fused - ref).abs().max().item()
            err_n = (naive - ref).abs().max().item()
            ok = err_f <= 2e-2 + 2e-2 * ref.abs().max().item()
            checks.append(dict(model=model, mix=mix, max_abs_err_fused=err_f, max_abs_err_naive=err_n, ok=ok))
            print(f"[check] {model:8s} {mix:18s} fused err {err_f:.2e}  naive err {err_n:.2e}  {'ok' if ok else 'FAIL'}",
                  flush=True)
    (out / "correctness.json").write_text(json.dumps(dict(info=info, checks=checks), indent=2))
    if not all(c["ok"] for c in checks):
        print("[kernel] correctness FAILED; timings are still recorded but must not be reported", flush=True)

    # ---- timing grid --------------------------------------------------------------------------------------
    tokens = args.tokens or ([4096, 16384, 32768] if args.quick else [4096, 16384, 32768, 65536, 131072])
    batches = [1, 8]
    rows = []
    path = out / "kernel_bench.csv"
    for model, (kvh, g, layers) in MODELS.items():
        for n in tokens:
            for b in batches:
                dense_bytes = b * kvh * n * 128 * 2 * 2
                if dense_bytes / 2 ** 30 > args.max_gib:
                    continue
                q, k, v = tensors(kvh, g, n, b)
                t_sdpa = triton.testing.do_bench(
                    lambda: F.scaled_dot_product_attention(q[:, :, None], k, v, enable_gqa=True), quantiles=[0.5])
                t_sdpa = t_sdpa[0] if isinstance(t_sdpa, (list, tuple)) else t_sdpa
                for mix, spec in MIXES.items():
                    cache = TieredKV(k, v, assign_bits(b, kvh, n // 32, spec, gen, device=dev))
                    tf = triton.testing.do_bench(lambda: fused_decode(q, cache), quantiles=[0.5])
                    tn = triton.testing.do_bench(lambda: naive_decode(q, cache), quantiles=[0.5])
                    tf = tf[0] if isinstance(tf, (list, tuple)) else tf
                    tn = tn[0] if isinstance(tn, (list, tuple)) else tn
                    nb = cache.nbytes()
                    row = dict(model=model, kv_heads=kvh, q_per_kv=g, layers=layers, tokens=n, batch=b,
                               tokens_in_flight=n * b, mix=mix, bytes_ratio=nb / dense_bytes, cache_bytes=nb,
                               dense_fp16_bytes=dense_bytes, sdpa_fp16_ms=t_sdpa, naive_ms=tn, fused_ms=tf,
                               fused_gbps=nb / tf / 1e6, fused_pct_bw=100 * nb / tf / 1e6 / PEAK_GBPS,
                               sdpa_gbps=dense_bytes / t_sdpa / 1e6,
                               speedup_vs_naive=tn / tf, speedup_vs_fp16_sdpa=t_sdpa / tf,
                               attn_ms_per_token_all_layers_fused=tf * layers,
                               attn_ms_per_token_all_layers_naive=tn * layers,
                               attn_ms_per_token_all_layers_fp16=t_sdpa * layers)
                    rows.append(row)
                    print(f"[bench] {model} n={n} b={b} {mix:18s} bytes {row['bytes_ratio']:.3f}  sdpa {t_sdpa:.3f}  "
                          f"naive {tn:.3f}  fused {tf:.3f} ms  ({row['fused_pct_bw']:.0f}% bw)  "
                          f"x{row['speedup_vs_naive']:.2f} vs naive", flush=True)
                cache = q = k = v = None
                torch.cuda.empty_cache()
                with path.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
    summary = dict(info=info, correctness_ok=all(c["ok"] for c in checks), rows=len(rows))
    if rows:
        def gm(xs):
            import math
            return math.exp(sum(math.log(x) for x in xs) / len(xs))
        by_mix = {}
        for r in rows:
            by_mix.setdefault(r["mix"], []).append(r)
        summary["by_mix"] = {m: dict(bytes_ratio=sum(r["bytes_ratio"] for r in rs) / len(rs),
                                     geomean_speedup_vs_naive=gm([r["speedup_vs_naive"] for r in rs]),
                                     geomean_speedup_vs_fp16_sdpa=gm([r["speedup_vs_fp16_sdpa"] for r in rs]),
                                     mean_pct_bw=sum(r["fused_pct_bw"] for r in rs) / len(rs))
                             for m, rs in by_mix.items()}
    (out / "kernel_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary.get("by_mix", {}), indent=2))


if __name__ == "__main__":
    main()
