"""Phase 4 add-on: energy per generated token, FP16 vs our packed cache (INT4, INT3), measured on the GPU's own
energy counter (NVML). Same decode step as scripts/p4_graph_bench.py; only what is measured is new.

  fp16_eager      preallocated FP16 cache + SDPA (FlashAttention), launched op by op   (the usual baseline)
  fp16_graph      the same FP16 cache, whole step captured in one CUDA graph (masked SDPA)
  fused_u4_graph  packed INT4 pages + our kernel, whole step in one CUDA graph
  fused_u3_graph  packed INT3 pages + our kernel, whole step in one CUDA graph

For every (context, batch) the formats run in turn, 3 rounds, with the order rotated each round so that warm-up or a
hotter GPU does not favour one format. Each measurement decodes for about --seconds of wall time:
  energy_j     board energy counter after - before (millijoule resolution), divided by tokens -> J per token
  idle_w       board power with nothing running, measured per context; above-idle J/token removes that floor
  other_procs  any other process on the GPU during the run (its power would be counted too) -> flagged
Clocks are not locked (no root); SM clock and temperature are recorded with every row.

  python scripts/p4_energy.py --config configs/p2b_llama3b.yaml --out results/p4/energy
One JSON line per (context, batch, format, round) in <model>.jsonl; resumable (finished rows are skipped).
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FORMATS = {"fp16_eager": None, "fp16_graph": None, "fused_u4_graph": [(4, 1.0)], "fused_u3_graph": [(3, 1.0)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--contexts", type=int, nargs="+", default=[4096, 16384])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 16, 32])
    ap.add_argument("--formats", nargs="+", default=list(FORMATS))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=6.0, help="target decode time per measurement")
    ap.add_argument("--loop", type=int, default=64, help="graph steps per pass before the length is reset")
    ap.add_argument("--max-eager-steps", type=int, default=400)
    ap.add_argument("--idle-seconds", type=float, default=8.0)
    ap.add_argument("--minutes", type=float, default=10 ** 6)
    args = ap.parse_args()

    import torch
    from kvstudy import e2e
    from kvstudy.config import load_config
    from kvstudy.energy import Meter, idle, measure
    from kvstudy.modelio import load_model

    deadline = time.monotonic() + args.minutes * 60
    cfg = load_config(args.config)
    model, tok, name, dev = load_model(cfg)
    n_layers, kvh, hq, d = e2e.attention_shape(model)
    vocab = model.config.vocab_size
    kw = e2e._logits_kw(model)
    on_gpu = torch.cuda.is_available() and str(dev).startswith("cuda")
    capture = on_gpu and os.environ.get("P4_NO_CAPTURE") != "1"
    sync = torch.cuda.synchronize if on_gpu else (lambda: None)
    meter = Meter()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = cfg["run_name"].replace("p2b_", "")
    path = out / f"{tag}.jsonl"
    (out / f"{tag}_gpu.json").write_text(json.dumps(dict(model=name, **meter.info()), indent=1))
    print(f"[energy] {name}: NVML ok={meter.ok} energy counter={meter.energy_counter} {meter.error or ''}", flush=True)

    done, oom_at = set(), {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("kind") != "run":
                continue
            done.add((r["context"], r["batch"], r["format"], r["round"]))
            if r["status"] in ("oom", "error"):
                key = (r["context"], r["format"])
                oom_at[key] = min(oom_at.get(key, r["batch"]), r["batch"])

    def write(row):
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def build(fmt, n, b, capacity):
        if fmt.startswith("fp16"):
            return e2e.E2ECache([e2e.static_layer(b, kvh, n, d, capacity, dev) for _ in range(n_layers)])
        return e2e.E2ECache([e2e.synthetic_layer(b, kvh, hq, n, d, FORMATS[fmt], capacity, dev, seed=i)
                             for i in range(n_layers)])

    def first_tokens(b):
        return torch.randint(min(100, vocab // 2), min(1000, vocab), (b, 1), device=dev)

    def eager_run(n, b):
        """FP16 + SDPA, op by op. A short timed run picks the step count, then a fresh cache is measured."""
        cache = build("fp16_eager", n, b, 26)
        with torch.no_grad():
            _, times = e2e.decode(model, cache, first_tokens(b), n, 24, "sdpa", timed=True)
        ms = statistics.median(times[4:])
        del cache
        torch.cuda.empty_cache() if on_gpu else None
        steps = int(max(32, min(args.max_eager_steps, args.seconds * 1000 / ms)))
        cache = build("fp16_eager", n, b, steps + 2)
        paged, dense = cache.bytes()
        first = first_tokens(b)

        def work():
            with torch.no_grad():
                e2e.decode(model, cache, first, n, steps, "sdpa")

        res = measure(meter, work, sync)
        return res, steps, ms, paged + dense

    def graph_run(fmt, n, b):
        """Whole step captured once; replayed in passes of --loop steps, resetting length/position between passes
        (two tiny GPU ops), so any duration fits in a fixed cache."""
        backend = "static" if fmt.startswith("fp16") else "fused"
        cache = build(fmt, n, b, args.loop + 4)
        paged, dense = cache.bytes()
        cache.enable_graph()
        start_len = int(cache.tlen.item())
        ids = first_tokens(b)
        pos = torch.full((b, 1), n, device=dev, dtype=torch.long)

        def step():
            o = model(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True, **kw)
            ids.copy_(o.logits[:, -1].argmax(-1, keepdim=True))
            pos.add_(1)
            cache.tlen.add_(1)

        def reset():
            cache.tlen.fill_(start_len)
            pos.fill_(n)

        with torch.no_grad(), e2e.scoped_backend(model, cache, backend):
            for _ in range(2):                                         # compile Triton kernels, warm the allocator
                step()
            reset()
            if capture:
                sync()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    step()
                replay = graph.replay
            else:
                replay = step
            sync()
            t0 = time.perf_counter()                                    # calibrate: one pass
            for _ in range(args.loop):
                replay()
            reset()
            sync()
            ms = (time.perf_counter() - t0) * 1000 / args.loop
            passes = max(1, round(args.seconds * 1000 / (ms * args.loop)))

            def work():
                for _ in range(passes):
                    for _ in range(args.loop):
                        replay()
                    reset()

            res = measure(meter, work, sync)
        return res, passes * args.loop, ms, paged + dense

    for n in args.contexts:
        if time.monotonic() > deadline:
            print("[energy] time budget reached", flush=True)
            sys.exit(3)
        torch.cuda.empty_cache() if on_gpu else None
        time.sleep(2)
        r = idle(meter, args.idle_seconds, sync)
        write(dict(kind="idle", model=name, context=n, others=meter.other_processes(), **meter.state(), **r))
        idle_w = r["idle_w"]
        print(f"[energy] {name.split('/')[-1]} n={n}: idle {idle_w if idle_w is None else round(idle_w, 1)} W",
              flush=True)

        for b in args.batches:
            for rnd in range(args.rounds):
                k = rnd % len(args.formats)
                order = args.formats[k:] + args.formats[:k]                # rotate the order every round
                for fmt in order:
                    if (n, b, fmt, rnd) in done or b >= oom_at.get((n, fmt), float("inf")):
                        continue
                    if time.monotonic() > deadline:
                        print("[energy] time budget reached", flush=True)
                        sys.exit(3)
                    row = dict(kind="run", model=name, context=n, batch=b, format=fmt, round=rnd, idle_w=idle_w)
                    others = meter.other_processes()
                    before = meter.state()
                    try:
                        torch.cuda.empty_cache() if on_gpu else None
                        if on_gpu:
                            torch.cuda.reset_peak_memory_stats(dev)
                        res, steps, ms, cache_bytes = (eager_run(n, b) if fmt == "fp16_eager"
                                                       else graph_run(fmt, n, b))
                        tokens = steps * b
                        row.update(status="ok", steps=steps, tokens=tokens, calib_ms_per_step=ms,
                                   cache_bytes=cache_bytes, **res,
                                   ms_per_step=res["seconds"] * 1000 / steps,
                                   tokens_per_s=tokens / res["seconds"],
                                   peak_bytes=torch.cuda.max_memory_allocated(dev) if on_gpu else None)
                        if res["energy_j"] is not None:
                            row["avg_w"] = res["energy_j"] / res["seconds"]
                            row["j_per_token"] = res["energy_j"] / tokens
                            row["tokens_per_j"] = tokens / res["energy_j"]
                            if idle_w is not None:
                                above = res["energy_j"] - idle_w * res["seconds"]
                                row["above_idle_j_per_token"] = above / tokens
                    except torch.cuda.OutOfMemoryError:
                        row.update(status="oom")
                    except RuntimeError as exc:
                        row.update(status="oom" if "out of memory" in str(exc).lower() else "error",
                                   error=str(exc).splitlines()[0][:300])
                    finally:
                        torch.cuda.empty_cache() if on_gpu else None
                    after = meter.state()
                    row.update(others_before=others, others_after=meter.other_processes(),
                               temp_c_before=before.get("temp_c"), temp_c_after=after.get("temp_c"),
                               sm_clock_mhz_after=after.get("sm_clock_mhz"), power_limit_w=after.get("power_limit_w"))
                    row["shared_gpu"] = bool(row["others_before"] or row["others_after"])
                    write(row)
                    if row["status"] in ("oom", "error"):
                        oom_at[(n, fmt)] = min(oom_at.get((n, fmt), b), b)
                        msg = row["status"].upper() + " " + row.get("error", "")
                    elif row.get("j_per_token") is not None:
                        msg = (f"{row['ms_per_step']:.2f} ms/step  {row['tokens_per_s']:.0f} tok/s  "
                               f"{row['avg_w']:.0f} W  {row['j_per_token'] * 1000:.1f} mJ/token")
                    else:
                        msg = f"{row['ms_per_step']:.2f} ms/step (no energy reading)"
                    print(f"[energy] {name.split('/')[-1]} n={n} b={b} r{rnd} {fmt}: {msg}"
                          + ("  [GPU SHARED]" if row["shared_gpu"] else ""), flush=True)


if __name__ == "__main__":
    main()
