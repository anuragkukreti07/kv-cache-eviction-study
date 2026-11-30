"""Phase 3A: end-to-end decode speed and memory with the fused kernel inside the model.

For each context length and cache format, batch size doubles until the GPU runs out of memory. The cache is filled
with random contents in the exact production layout (decode speed and memory do not depend on the values), so batch
sizes whose FP16 prefill would not fit can still be measured. Every step runs the whole model (all layers, MLPs,
logits); only the cache format and the attention path change.

  python scripts/e2e_bench.py --config configs/p2b_llama3b.yaml --out results/p3/e2e_speed

Formats: fp16 (preallocated cache + SDPA: the strong baseline), hf_dynamic (Hugging Face's default cache, which
concatenates every step), fused_* (packed pages + kernel v2), naive_u4 (packed pages, unpacked every step, then SDPA).
One JSON line per (context, batch, format): median ms per step, tokens/s, cache bytes, peak memory, or "oom".
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FORMATS = {
    "fp16": None, "hf_dynamic": None,
    "fused_fp16": [(16, 1.0)], "fused_u8": [(8, 1.0)], "fused_u4": [(4, 1.0)], "fused_u2": [(2, 1.0)],
    "fused_t16_5_4_20_2_75": [(16, 0.05), (4, 0.20), (2, 0.75)],
    "fused_t4_50_2_50": [(4, 0.50), (2, 0.50)],
    "naive_u4": [(4, 1.0)],
    "fused_u3": [(3, 1.0)],          # phase 4: INT3 pages (two bit planes) in kernel v2
    "fused_t4_50_3_50": [(4, 0.50), (3, 0.50)],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--contexts", type=int, nargs="+", default=[4096, 16384, 30720])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--formats", nargs="+", default=[f for f in FORMATS if f not in ("fused_u3", "fused_t4_50_3_50")])
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--naive-max-tokens", type=int, default=131072, help="skip naive above this context x batch")
    ap.add_argument("--minutes", type=float, default=10 ** 6)
    args = ap.parse_args()

    import torch
    from transformers import DynamicCache
    from kvstudy import e2e
    from kvstudy.config import load_config
    from kvstudy.modelio import load_model

    deadline = time.monotonic() + args.minutes * 60
    cfg = load_config(args.config)
    model, tok, name, dev = load_model(cfg)
    n_layers, kvh, hq, d = e2e.attention_shape(model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{cfg['run_name'].replace('p2b_', '')}.jsonl"
    done, oom_at = set(), {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["context"], r["batch"], r["format"]))
            if r["status"] == "oom":
                key = (r["context"], r["format"])
                oom_at[key] = min(oom_at.get(key, r["batch"]), r["batch"])
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    capacity = args.steps + 2

    def build(fmt, n, b):
        if fmt == "fp16":
            return e2e.E2ECache([e2e.static_layer(b, kvh, n, d, capacity, dev) for _ in range(n_layers)]), "sdpa"
        if fmt == "hf_dynamic":
            cache = DynamicCache()
            for i in range(n_layers):
                cache.update((torch.randn(b, kvh, n, d, device=dev) * 0.5).half(),
                             torch.randn(b, kvh, n, d, device=dev).half(), i)
            return cache, "sdpa"
        layers = [e2e.synthetic_layer(b, kvh, hq, n, d, FORMATS[fmt], capacity, dev, seed=i,
                                      plan=fmt.startswith("fused")) for i in range(n_layers)]
        return e2e.E2ECache(layers), ("fused" if fmt.startswith("fused") else "naive")

    def cache_bytes(cache):
        if isinstance(cache, e2e.E2ECache):
            return cache.bytes()
        dense = sum(l.keys.numel() * l.keys.element_size() * 2 for l in cache.layers)
        return 0, dense

    for n in args.contexts:
        for fmt in args.formats:
            for b in args.batches:
                if (n, b, fmt) in done or b > oom_at.get((n, fmt), float("inf")):
                    continue
                if time.monotonic() > deadline:
                    print("[e2e] time budget reached", flush=True)
                    sys.exit(3)   # unfinished: the next job resumes this step
                if fmt == "naive_u4" and n * b > args.naive_max_tokens:
                    continue
                row = dict(model=name, context=n, batch=b, format=fmt, tokens_in_flight=n * b, steps=args.steps,
                           weights_bytes=weights)
                cache = None
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(dev)
                    cache, backend = build(fmt, n, b)
                    paged, dense = cache_bytes(cache)
                    torch.cuda.synchronize()
                    after_build = torch.cuda.memory_allocated(dev)
                    torch.cuda.reset_peak_memory_stats(dev)
                    vocab = model.config.vocab_size
                    first = torch.randint(min(100, vocab // 2), min(1000, vocab), (b, 1), device=dev)
                    _, times = e2e.decode(model, cache, first, n, args.steps, backend, timed=True)
                    ms = statistics.median(times[args.warmup:])
                    row.update(status="ok", ms_per_step=ms, tokens_per_s=b * 1000 / ms, paged_bytes=paged,
                               dense_bytes=dense, cache_bytes=paged + dense, allocated_after_build=after_build,
                               peak_decode_bytes=torch.cuda.max_memory_allocated(dev),
                               fp16_cache_bytes=n_layers * b * kvh * n * d * 2 * 2)
                except torch.cuda.OutOfMemoryError:
                    row.update(status="oom")
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    row.update(status="oom")
                finally:
                    cache = None
                    torch.cuda.empty_cache()
                with path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                msg = (f"{row['ms_per_step']:.1f} ms/step, {row['tokens_per_s']:.0f} tok/s, cache "
                       f"{row['cache_bytes'] / 2**30:.2f} GiB") if row["status"] == "ok" else "OUT OF MEMORY"
                print(f"[e2e] {name.split('/')[-1]} n={n} b={b} {fmt}: {msg}", flush=True)
                if row["status"] == "oom":
                    break           # larger batches will not fit either


if __name__ == "__main__":
    main()
