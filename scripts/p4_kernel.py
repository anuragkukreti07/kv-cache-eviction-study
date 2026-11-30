"""Phase 4 kernel work (one attention layer, one decode step), answering the Evaluation 2 feedback:
  (1) INT3 pages in kernel v2 (two bit planes per row): correctness against the FP32 reference, and speed next to
      FP16 SDPA, INT4 and INT2;
  (2) a register / occupancy sweep: num_warps x num_stages x register cap (maxnreg) x split count, recording the
      compiled kernel's registers, spills and shared memory, a theoretical occupancy, and the CUDA-graph time.

  python scripts/p4_kernel.py --out results/p4/kernel                 # everything (~30-60 min on an L40S)
  python scripts/p4_kernel.py --out results/p4/kernel --quick         # a few cases
  python scripts/p4_kernel.py --ncu llama3b:32768:8:u2:4:None:None   # loop one case for Nsight Compute
                                      (model:tokens:batch:mix:num_warps:num_stages:maxnreg)
Outputs: correctness.json, int3_speed.csv, sweep.csv, sweep_summary.json (all rows written as they finish).
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS = {"llama3b": (8, 3), "qwen3b": (2, 8), "llama8b": (8, 4)}   # KV heads, query heads per KV head
MIXES = {"fp16": [(16, 1.0)], "u8": [(8, 1.0)], "u4": [(4, 1.0)], "u3": [(3, 1.0)], "u2": [(2, 1.0)],
         "t4_50_3_50": [(4, 0.5), (3, 0.5)], "t3_50_2_50": [(3, 0.5), (2, 0.5)], "t4_50_2_50": [(4, 0.5), (2, 0.5)],
         "t16_5_3_95": [(16, 0.05), (3, 0.95)]}
# L40S (sm_89): 65,536 registers and at most 48 warps (1,536 threads) and 24 blocks per SM; 100 KB shared per SM
SM_REGS, SM_WARPS, SM_BLOCKS, SM_SMEM = 65536, 48, 24, 100 * 1024


def occupancy(n_regs, num_warps, shared):
    """Theoretical occupancy (active warps / 48) from the compiled kernel's registers and shared memory."""
    if not n_regs:
        return None
    regs_per_warp = math.ceil(n_regs * 32 / 256) * 256
    by_regs = SM_REGS // (regs_per_warp * num_warps)
    by_smem = SM_SMEM // shared if shared else SM_BLOCKS
    blocks = max(0, min(by_regs, by_smem, SM_BLOCKS, SM_WARPS // num_warps))
    return blocks * num_warps / SM_WARPS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "results" / "p4" / "kernel"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ncu", default=None)
    ap.add_argument("--minutes", type=float, default=10 ** 6)
    ap.add_argument("--cpu-test", action="store_true", help="plumbing test in the Triton interpreter")
    args = ap.parse_args()
    import torch
    import torch.nn.functional as F
    import triton
    from kvstudy import e2e
    from kvstudy.kernels import tiered_attn as T

    deadline = time.monotonic() + args.minutes * 60
    if args.cpu_test:
        dev = torch.device("cpu")
    elif not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")
    else:
        dev = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(0)
    rgen = torch.Generator(device=dev).manual_seed(0)

    def tensors(kvh, g, n, b, d=128):
        chan = torch.ones(d, device=dev)
        chan[::17] = 6.0
        k = (torch.randn(b, kvh, n, d, device=dev, generator=rgen) * chan).half()
        v = torch.randn(b, kvh, n, d, device=dev, generator=rgen).half()
        q = torch.randn(b, kvh * g, d, device=dev, generator=rgen).half()
        return q, k, v

    def runner(q, cache, num_warps=4, num_stages=None, maxnreg=None, target_programs=568):
        b, hq, d = q.shape
        plan = e2e.PagedPlan(cache, hq, num_warps=num_warps, target_programs=target_programs,
                             num_stages=num_stages, maxnreg=maxnreg)
        kvh = cache.shape[1]

        def run():
            om, ol, oo = plan.partials(q, d ** -0.5)
            return T.merge(om, ol, oo, b, kvh, hq // kvh)
        return run, plan

    def timeit(fn):
        if args.cpu_test:
            t = time.perf_counter()
            fn()
            return (time.perf_counter() - t) * 1000
        return triton.testing.do_bench_cudagraph(fn, rep=100)

    def compiled_info(plan, bits):
        c = (plan.compiled or {}).get(bits)
        if c is None:
            return {}
        shared = getattr(c, "shared", None)
        if shared is None:
            shared = getattr(getattr(c, "metadata", None), "shared", None)
        return {"n_regs": getattr(c, "n_regs", None), "n_spills": getattr(c, "n_spills", None), "shared": shared}

    if args.ncu:
        model, n, b, mix, nw, ns, mr = args.ncu.split(":")
        kvh, g = MODELS[model]
        q, k, v = tensors(kvh, g, int(n), int(b))
        cache = T.TieredKV(k, v, T.assign_bits(int(b), kvh, int(n) // 32, MIXES[mix], gen, device=dev))
        run, _ = runner(q, cache, int(nw), None if ns == "None" else int(ns), None if mr == "None" else int(mr))
        for _ in range(20):
            run()
        torch.cuda.synchronize()
        return

    # ---- 1. correctness of INT3 (and its mixes) against the FP32 reference ----------------------------------------
    corr = []
    shapes = [("llama3b", 4096, 1), ("qwen3b", 4096, 4), ("llama8b", 2048, 2)] if not args.cpu_test else [("qwen3b", 256, 1)]
    for model, n, b in shapes:
        kvh, g = MODELS[model]
        q, k, v = tensors(kvh, g, n, b)
        for mix in ("u3", "t4_50_3_50", "t3_50_2_50", "t16_5_3_95", "u4", "u2"):
            cache = T.TieredKV(k, v, T.assign_bits(b, kvh, n // 32, MIXES[mix], gen, device=dev))
            ref = T.reference_decode(q.float(), cache)
            run, _ = runner(q, cache)
            err = (run().float() - ref).abs().max().item()
            scale = ref.abs().max().item()
            ok = err <= 2e-2 * max(1.0, scale)
            corr.append(dict(model=model, tokens=n, batch=b, mix=mix, max_abs_err=err, ref_max=scale, ok=ok,
                             bytes_vs_fp16=cache.nbytes() / (k.numel() * 2 * 2)))
            print(f"[correct] {model} n={n} b={b} {mix}: err {err:.2e} {'OK' if ok else 'FAIL'}", flush=True)
    (out / "correctness.json").write_text(json.dumps(corr, indent=1))

    # ---- 2. INT3 speed next to FP16 SDPA, INT4 and INT2 (CUDA-graph timings) ---------------------------------------
    cases = [("llama3b", 4096, 1), ("llama3b", 16384, 1), ("llama3b", 16384, 8), ("llama3b", 32768, 8),
             ("qwen3b", 16384, 8), ("qwen3b", 32768, 8), ("llama8b", 16384, 8), ("llama8b", 32768, 4)]
    if args.quick or args.cpu_test:
        cases = cases[:2] if not args.cpu_test else [("qwen3b", 256, 1)]
    path = out / "int3_speed.csv"
    fields = ["model", "tokens", "batch", "tokens_in_flight", "mix", "bytes_vs_fp16", "sdpa_fp16_ms", "fused_ms",
              "speedup_vs_fp16"]
    with path.open("w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()
    for model, n, b in cases:
        if time.monotonic() > deadline:
            break
        kvh, g = MODELS[model]
        q, k, v = tensors(kvh, g, n, b)
        try:
            sd = timeit(lambda: F.scaled_dot_product_attention(q[:, :, None], k, v, enable_gqa=True))
        except Exception as exc:     # noqa: BLE001
            print("[speed] sdpa failed:", exc)
            sd = None
        for mix in ("fp16", "u4", "u3", "u2", "t4_50_3_50", "t3_50_2_50"):
            cache = T.TieredKV(k, v, T.assign_bits(b, kvh, n // 32, MIXES[mix], gen, device=dev))
            run, _ = runner(q, cache)
            run()
            ms = timeit(run)
            row = dict(model=model, tokens=n, batch=b, tokens_in_flight=n * b, mix=mix,
                       bytes_vs_fp16=round(cache.nbytes() / (k.numel() * 2 * 2), 4), sdpa_fp16_ms=sd, fused_ms=ms,
                       speedup_vs_fp16=(sd / ms) if sd else None)
            with path.open("a", newline="") as f:
                csv.DictWriter(f, fields).writerow(row)
            print(f"[speed] {model} n={n} b={b} {mix}: {ms:.3f} ms (FP16 SDPA {sd if sd is None else round(sd, 3)})",
                  flush=True)
            del cache
        del q, k, v
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # ---- 3. register / occupancy sweep ------------------------------------------------------------------------------
    sweep_cases = [("llama3b", 32768, 8), ("qwen3b", 32768, 8), ("llama8b", 16384, 8)]
    sweep_mixes = ["u4", "u3", "u2", "t4_50_2_50"]
    warps, stages, regcaps, targets = [2, 4, 8], [None, 1, 2, 3], [None, 128, 96], [568, 1136]
    if args.quick:
        sweep_cases, sweep_mixes, stages, regcaps, targets = sweep_cases[:1], ["u4", "u2"], [None, 2], [None, 128], [568]
    if args.cpu_test:
        sweep_cases, sweep_mixes, warps, stages, regcaps, targets = [("qwen3b", 256, 1)], ["u3"], [4], [None], [None], [568]
    path = out / "sweep.csv"
    fields = ["model", "tokens", "batch", "mix", "num_warps", "num_stages", "maxnreg", "target_programs", "ms",
              "n_regs", "n_spills", "shared", "occupancy_theoretical", "status"]
    with path.open("w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()
    summary = {}
    for model, n, b in sweep_cases:
        kvh, g = MODELS[model]
        q, k, v = tensors(kvh, g, n, b)
        for mix in sweep_mixes:
            cache = T.TieredKV(k, v, T.assign_bits(b, kvh, n // 32, MIXES[mix], gen, device=dev))
            low = min(bits for bits in cache.pools)            # the low-bit pool decides registers
            rows = []
            for nw in warps:
                for ns in stages:
                    for mr in regcaps:
                        for tp in targets:
                            if time.monotonic() > deadline:
                                break
                            row = dict(model=model, tokens=n, batch=b, mix=mix, num_warps=nw, num_stages=ns,
                                       maxnreg=mr, target_programs=tp)
                            try:
                                run, plan = runner(q, cache, nw, ns, mr, tp)
                                run()
                                row.update(ms=timeit(run), status="ok", **compiled_info(plan, low))
                                row["occupancy_theoretical"] = occupancy(row.get("n_regs"), nw, row.get("shared"))
                            except Exception as exc:  # noqa: BLE001
                                row.update(status=("error: " + str(exc).splitlines()[0])[:200])
                            rows.append(row)
                            with path.open("a", newline="") as f:
                                csv.DictWriter(f, fields, extrasaction="ignore").writerow(row)
                            print(f"[sweep] {model} {mix} warps={nw} stages={ns} maxnreg={mr} tp={tp}: "
                                  f"{row.get('ms', 'n/a')} ms, regs {row.get('n_regs')}, "
                                  f"occ {row.get('occupancy_theoretical')} {row['status'][:40]}", flush=True)
            ok = [r for r in rows if r.get("status") == "ok"]
            default = next((r for r in ok if r["num_warps"] == 4 and r["num_stages"] is None and r["maxnreg"] is None
                            and r["target_programs"] == 568), None)
            best = min(ok, key=lambda r: r["ms"]) if ok else None
            summary[f"{model}_{n}x{b}_{mix}"] = dict(default=default, best=best,
                                                     speedup_best_vs_default=(default["ms"] / best["ms"])
                                                     if default and best else None)
            (out / "sweep_summary.json").write_text(json.dumps(summary, indent=1, default=str))
            del cache
        del q, k, v
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    if time.monotonic() > deadline:
        print("[p4-kernel] time budget reached; the next job resumes", flush=True)
        sys.exit(3)
    print("[done]", out)


if __name__ == "__main__":
    main()
