"""Phase 4: the whole decode step in one CUDA graph (Evaluation 2 feedback, point 3).

Phase 3 found our kernel path slower than FP16 at batch 1 (31 vs 22 ms/token, Llama-3B 4K): every layer adds a few
small launches plus Python work. Here the whole step (all layers, MLPs, logits, argmax, cache write, position and
length updates) is captured once and replayed, for both the FP16 baseline and our packed cache, eager vs graph:

  fp16_eager       preallocated FP16 cache + SDPA (the phase-3 baseline)
  fp16_graph       the same cache, fixed-shape step (SDPA with a length mask), captured in a CUDA graph
  fused_u4_eager   packed INT4 pages + kernel v2 (the phase-3 path)       fused_u4_graph   ... captured
  fused_u3_eager   packed INT3 pages (phase 4)                            fused_u3_graph   ... captured

  python scripts/p4_graph_bench.py --config configs/p2b_llama3b.yaml --out results/p4/graph
One JSON line per (context, batch, format): median ms per step, tokens/s, cache bytes, peak memory, or oom/error.
Before timing, each (model, context) checks at batch 1 that the captured step gives the same tokens as eager decoding.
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

FORMATS = {"fp16_eager": None, "fp16_graph": None,
           "fused_u4_eager": [(4, 1.0)], "fused_u4_graph": [(4, 1.0)],
           "fused_u3_eager": [(3, 1.0)], "fused_u3_graph": [(3, 1.0)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--contexts", type=int, nargs="+", default=[4096, 16384])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--formats", nargs="+", default=list(FORMATS))
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=10 ** 6)
    args = ap.parse_args()

    import torch
    from kvstudy import e2e
    from kvstudy.config import load_config
    from kvstudy.modelio import load_model

    deadline = time.monotonic() + args.minutes * 60
    cfg = load_config(args.config)
    model, tok, name, dev = load_model(cfg)
    n_layers, kvh, hq, d = e2e.attention_shape(model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = cfg["run_name"].replace("p2b_", "")
    path = out / f"{tag}.jsonl"
    check_path = out / f"{tag}_graph_check.jsonl"
    done, stop_at = set(), {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["context"], r["batch"], r["format"]))
            if r["status"] in ("oom", "error"):
                key = (r["context"], r["format"])
                stop_at[key] = min(stop_at.get(key, r["batch"]), r["batch"])
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    capacity = args.steps + 2
    vocab = model.config.vocab_size

    def build(fmt, n, b):
        if fmt.startswith("fp16"):
            return e2e.E2ECache([e2e.static_layer(b, kvh, n, d, capacity, dev) for _ in range(n_layers)])
        return e2e.E2ECache([e2e.synthetic_layer(b, kvh, hq, n, d, FORMATS[fmt], capacity, dev, seed=i)
                             for i in range(n_layers)])

    def run(fmt, cache, first, n, timed=True):
        if fmt == "fp16_eager":
            return e2e.decode(model, cache, first, n, args.steps, "sdpa", timed=timed)
        if fmt.endswith("_eager"):
            return e2e.decode(model, cache, first, n, args.steps, "fused", timed=timed)
        backend = "static" if fmt.startswith("fp16") else "fused"
        return e2e.decode_graph(model, cache, first, n, args.steps, backend,
                                capture=os.environ.get("P4_NO_CAPTURE") != "1", timed=timed)

    for n in args.contexts:
        # ---- does the captured step give the same tokens as eager decoding? (batch 1, same random cache) ----
        if not any(json.loads(l)["context"] == n for l in (check_path.read_text().splitlines()
                                                           if check_path.exists() else [])):
            first = torch.randint(min(100, vocab // 2), min(1000, vocab), (1, 1), device=dev,
                                  generator=torch.Generator(device=dev).manual_seed(n))
            for eager, graph in (("fp16_eager", "fp16_graph"), ("fused_u4_eager", "fused_u4_graph"),
                                 ("fused_u3_eager", "fused_u3_graph")):
                row = dict(model=name, context=n, pair=f"{eager} vs {graph}")
                try:
                    torch.manual_seed(0)
                    t_e, _ = run(eager, build(eager, n, 1), first, n, timed=False)
                    torch.manual_seed(0)
                    t_g, _ = run(graph, build(graph, n, 1), first, n, timed=False)
                    row.update(status="ok", same_tokens=bool(torch.equal(t_e, t_g)),
                               match_fraction=float((t_e == t_g).float().mean()))
                except Exception as exc:  # noqa: BLE001
                    row.update(status="error", error=str(exc).splitlines()[0][:300])
                torch.cuda.empty_cache()
                with check_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[graph-check] {name.split('/')[-1]} n={n} {row['pair']}: {row}", flush=True)

        for fmt in args.formats:
            for b in args.batches:
                if (n, b, fmt) in done or b > stop_at.get((n, fmt), float("inf")):
                    continue
                if time.monotonic() > deadline:
                    print("[p4-graph] time budget reached", flush=True)
                    sys.exit(3)   # unfinished: the next job resumes this step
                row = dict(model=name, context=n, batch=b, format=fmt, tokens_in_flight=n * b, steps=args.steps,
                           weights_bytes=weights)
                cache = None
                try:
                    torch.cuda.empty_cache()
                    cache = build(fmt, n, b)
                    paged, dense = cache.bytes()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(dev)
                    first = torch.randint(min(100, vocab // 2), min(1000, vocab), (b, 1), device=dev)
                    _, times = run(fmt, cache, first, n)
                    ms = statistics.median(times[args.warmup:])
                    row.update(status="ok", ms_per_step=ms, tokens_per_s=b * 1000 / ms, paged_bytes=paged,
                               dense_bytes=dense, cache_bytes=paged + dense,
                               peak_decode_bytes=torch.cuda.max_memory_allocated(dev))
                except torch.cuda.OutOfMemoryError:
                    row.update(status="oom")
                except RuntimeError as exc:
                    row.update(status="oom" if "out of memory" in str(exc).lower() else "error",
                               error=str(exc).splitlines()[0][:300])
                finally:
                    cache = None
                    torch.cuda.empty_cache()
                with path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                msg = (f"{row['ms_per_step']:.2f} ms/step, {row['tokens_per_s']:.0f} tok/s"
                       if row["status"] == "ok" else row["status"].upper() + " " + row.get("error", ""))
                print(f"[p4-graph] {name.split('/')[-1]} n={n} b={b} {fmt}: {msg}", flush=True)
                if row["status"] in ("oom", "error"):
                    break


if __name__ == "__main__":
    main()
