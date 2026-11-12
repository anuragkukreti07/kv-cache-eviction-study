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

Phase 2b (--v2): also times kernel v2 (num_warps 4 and 8; fused_ms = the faster, fused_v1_ms = the phase-2 kernel),
and every path replayed from a CUDA graph (*_graph_ms), which removes Python/launch overhead (the ~0.26 ms floor
of the eager fused path at small sizes). Speed-ups vs FP16 are reported both eager and graphed.
The graphed fused path uses a graph-safe launcher (split plan and output buffers prepared before capture; the
eager launcher reads pool sizes back to the CPU, which a CUDA graph cannot record). The naive path is not graphed:
its boolean-mask scatter synchronizes with the CPU. Inputs come from a dedicated CUDA generator, so a failed capture
cannot corrupt the random state used for later shapes.
"""
import math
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
MIXES_2B = {"t4_50_2_50": [(4, 0.50), (2, 0.50)], "t4_20_2_80": [(4, 0.20), (2, 0.80)]}
PEAK_GBPS = 745.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "results" / "kernels"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ncu", default=None, help="model:tokens:batch:mix  (loops one case for Nsight Compute)")
    ap.add_argument("--max-gib", type=float, default=14.0, help="skip shapes whose dense FP16 K+V exceed this")
    ap.add_argument("--tokens", type=int, nargs="+", default=None, help="override the tokens-per-sequence list")
    ap.add_argument("--cpu-test", action="store_true", help="plumbing test in the Triton interpreter (no GPU)")
    ap.add_argument("--v2", action="store_true", help="phase 2b: time kernel v1 and v2, eager and CUDA-graphed")
    ap.add_argument("--graph-max-gib", type=float, default=3.0, help="graph the naive path only below this dense size")
    args = ap.parse_args()
    if args.v2:
        MIXES.update(MIXES_2B)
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

    rgen = torch.Generator(device=dev).manual_seed(0)

    def tensors(kvh, g, n, b):
        d = 128
        chan = torch.ones(d, device=dev)
        chan[::17] = 6.0
        k = (torch.randn(b, kvh, n, d, device=dev, generator=rgen) * chan).half()
        v = torch.randn(b, kvh, n, d, device=dev, generator=rgen).half()
        q = torch.randn(b, kvh * g, d, device=dev, generator=rgen).half()
        return q, k, v

    def v2_runner(q, cache, num_warps, target_programs=568):
        """Graph-safe kernel-v2 launch: the same kernel and split rule as fused_decode(version=2), with every
        host-side decision (split sizes, buffers, int32 views) made before capture."""
        from kvstudy.kernels import tiered_attn as T
        from kvstudy.quant import VALUE_GROUP
        b, hq, d = q.shape
        kvh = cache.shape[1]
        g = hq // kvh
        bh = b * kvh
        per_bh = max(1, math.ceil(target_programs / bh))
        launches, total = [], 0
        for bits, pool in cache.pools.items():
            maxc = max(1, int(pool.counts.max()))
            pps = max(1, math.ceil(maxc / per_bh))
            nsp = max(1, math.ceil(maxc / pps))
            kd, vd = (pool.kdata, pool.vdata) if bits == 16 else (pool.kdata.view(torch.int32), pool.vdata.view(torch.int32))
            launches.append((bits, pool, kd, vd, pps, nsp, total))
            total += nsp
        om = torch.empty(bh, total, T.GP, device=q.device, dtype=torch.float32)
        ol = torch.empty_like(om)
        oo = torch.empty(bh, total, T.GP, d, device=q.device, dtype=torch.float32)
        dummy = torch.empty(1, device=q.device, dtype=torch.float16)
        scale = d ** -0.5

        def run():
            for bits, pool, kd, vd, pps, nsp, base in launches:
                kpb = 1 if bits >= 8 else 8 // bits
                T._partial_kernel_v2[(bh, nsp)](
                    q, kd, vd,
                    pool.ks if pool.ks is not None else dummy, pool.kz if pool.kz is not None else dummy,
                    pool.vs if pool.vs is not None else dummy, pool.vz if pool.vz is not None else dummy,
                    pool.table, pool.counts, om, ol, oo,
                    q.stride(0), q.stride(1), pool.table.shape[1], total, base, pps, scale,
                    KVH=kvh, G=g, GPAD=T.GP, D=d, P=cache.page, BITS=bits, NG=max(1, d // VALUE_GROUP),
                    PS=d if bits >= 8 else d // kpb, PB=d * min(bits, 8) // 8, MASK=(1 << min(bits, 8)) - 1, KPB=kpb,
                    num_warps=num_warps)
            return T.merge(om, ol, oo, b, kvh, g).to(q.dtype)
        return run

    if args.ncu:
        model, n, b, mix = args.ncu.split(":")
        kvh, g, _ = MODELS[model]
        q, k, v = tensors(kvh, g, int(n), int(b))
        cache = TieredKV(k, v, assign_bits(int(b), kvh, int(n) // 32, MIXES[mix], gen, device=dev))
        for _ in range(5):
            fused_decode(q, cache)
            if args.v2:
                fused_decode(q, cache, version=2)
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
            tol = 2e-2 + 2e-2 * ref.abs().max().item()
            ok = err_f <= tol
            extra = {}
            if args.v2:
                for nw in (4, 8):
                    e2 = (fused_decode(q, cache, version=2, num_warps=nw).float() - ref).abs().max().item()
                    extra[f"max_abs_err_fused_v2_w{nw}"] = e2
                    ok = ok and e2 <= tol
            checks.append(dict(model=model, mix=mix, max_abs_err_fused=err_f, max_abs_err_naive=err_n, ok=ok, **extra))
            print(f"[check] {model:8s} {mix:18s} fused err {err_f:.2e}  naive err {err_n:.2e}  {'ok' if ok else 'FAIL'}",
                  flush=True)
    (out / "correctness.json").write_text(json.dumps(dict(info=info, checks=checks), indent=2))
    if not all(c["ok"] for c in checks):
        print("[kernel] correctness FAILED; timings are still recorded but must not be reported", flush=True)

    # ---- timing grid --------------------------------------------------------------------------------------
    def med(t):
        return t[0] if isinstance(t, (list, tuple)) else t

    graphs_ok = [True]

    def graphed(fn):
        """Capture fn in a CUDA graph and return its replay (None if capture fails, e.g. out of memory)."""
        if args.cpu_test:
            return fn
        if not graphs_ok[0]:
            return None
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fn()
            torch.cuda.synchronize()
            return graph.replay
        except Exception as exc:   # noqa: BLE001
            print(f"[graph] capture failed: {type(exc).__name__}: {str(exc)[:160]}; no more graph timings this run",
                  flush=True)
            graphs_ok[0] = False
            try:
                torch.cuda.synchronize()
            except Exception:   # noqa: BLE001
                pass
            return None

    def gbench(fn):
        replay = graphed(fn)
        if replay is None:
            return None
        t = med(triton.testing.do_bench(replay, quantiles=[0.5]))
        del replay
        return t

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
                t_sdpa_g = gbench(lambda: F.scaled_dot_product_attention(q[:, :, None], k, v, enable_gqa=True)) \
                    if args.v2 else None
                for mix, spec in MIXES.items():
                    cache = TieredKV(k, v, assign_bits(b, kvh, n // 32, spec, gen, device=dev))
                    tf = triton.testing.do_bench(lambda: fused_decode(q, cache), quantiles=[0.5])
                    tn = triton.testing.do_bench(lambda: naive_decode(q, cache), quantiles=[0.5])
                    tf = tf[0] if isinstance(tf, (list, tuple)) else tf
                    tn = tn[0] if isinstance(tn, (list, tuple)) else tn
                    v2cols = {}
                    if args.v2:
                        t1 = tf
                        tw = {nw: med(triton.testing.do_bench(lambda nw=nw: fused_decode(q, cache, version=2, num_warps=nw),
                                                              quantiles=[0.5])) for nw in (4, 8)}
                        best = min(tw, key=tw.get)
                        tf = tw[best]
                        run = v2_runner(q, cache, best)
                        same = (run().float() - fused_decode(q, cache, version=2, num_warps=best).float()).abs().max().item()
                        tfg = gbench(run) if same < 1e-3 else None
                        if same >= 1e-3:
                            print(f"[graph] graph-safe launcher differs from fused_decode by {same:.2e}; not timed", flush=True)
                        tng = None   # the naive path syncs with the CPU (boolean-mask scatter): not capturable
                        v2cols = dict(fused_v1_ms=t1, fused_v2_w4_ms=tw[4], fused_v2_w8_ms=tw[8], v2_warps=best,
                                      fused_graph_ms=tfg, naive_graph_ms=tng, sdpa_fp16_graph_ms=t_sdpa_g,
                                      speedup_v2_vs_v1=t1 / tf,
                                      speedup_vs_fp16_sdpa_graph=(t_sdpa_g / tfg) if (t_sdpa_g and tfg) else None,
                                      speedup_vs_naive_graph=(tng / tfg) if (tng and tfg) else None)
                    nb = cache.nbytes()
                    row = dict(model=model, kv_heads=kvh, q_per_kv=g, layers=layers, tokens=n, batch=b,
                               tokens_in_flight=n * b, mix=mix, bytes_ratio=nb / dense_bytes, cache_bytes=nb,
                               dense_fp16_bytes=dense_bytes, sdpa_fp16_ms=t_sdpa, naive_ms=tn, fused_ms=tf,
                               fused_gbps=nb / tf / 1e6, fused_pct_bw=100 * nb / tf / 1e6 / PEAK_GBPS,
                               sdpa_gbps=dense_bytes / t_sdpa / 1e6,
                               speedup_vs_naive=tn / tf, speedup_vs_fp16_sdpa=t_sdpa / tf,
                               attn_ms_per_token_all_layers_fused=tf * layers,
                               attn_ms_per_token_all_layers_naive=tn * layers,
                               attn_ms_per_token_all_layers_fp16=t_sdpa * layers, **v2cols)
                    rows.append(row)
                    gtxt = (f"  | graphs: sdpa {t_sdpa_g or float('nan'):.3f} fused {v2cols.get('fused_graph_ms') or float('nan'):.3f}"
                         f"  v1 {v2cols['fused_v1_ms']:.3f}") if args.v2 else ""
                    print(f"[bench] {model} n={n} b={b} {mix:18s} bytes {row['bytes_ratio']:.3f}  sdpa {t_sdpa:.3f}  "
                          f"naive {tn:.3f}  fused {tf:.3f} ms  ({row['fused_pct_bw']:.0f}% bw)  "
                          f"x{row['speedup_vs_naive']:.2f} vs naive{gtxt}", flush=True)
                cache = q = k = v = None
                torch.cuda.empty_cache()
                with path.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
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
        if args.v2:
            for m, rs in by_mix.items():
                gs = [r["speedup_vs_fp16_sdpa_graph"] for r in rs if r.get("speedup_vs_fp16_sdpa_graph")]
                long = [r["speedup_vs_fp16_sdpa"] for r in rs if r["tokens"] * r["batch"] >= 131072]
                summary["by_mix"][m].update(
                    geomean_speedup_v2_vs_v1=gm([r["speedup_v2_vs_v1"] for r in rs]),
                    geomean_speedup_vs_fp16_sdpa_graph=gm(gs) if gs else None,
                    geomean_speedup_vs_fp16_sdpa_long=gm(long) if long else None,
                    best_speedup_vs_fp16_sdpa=max(r["speedup_vs_fp16_sdpa"] for r in rs))
    (out / "kernel_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary.get("by_mix", {}), indent=2))


if __name__ == "__main__":
    main()
