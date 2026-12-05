"""End-to-end decode latency: FP16 cache vs Hugging Face's quantized cache (quanto 4-bit / 2-bit).

This is the "unpack, then attend" path used by HF and QEvict: memory goes down, but every decode step dequantizes
the cache before attention. Reproduces the direction of QEvict's Table 4 (2.4x slower) on our GPU and models.

  python scripts/hf_quant_latency.py --config configs/p2_llama8b.yaml --out results/hf_quant_latency
"""
import argparse
import json
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "hf_quant_latency"))
    ap.add_argument("--contexts", type=int, nargs="+", default=[4096, 16384])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 16])
    ap.add_argument("--decode", type=int, default=32)
    ap.add_argument("--kinds", nargs="+", default=["fp16", "quanto4", "quanto2"])
    args = ap.parse_args()
    import torch
    from transformers import DynamicCache, QuantizedCache
    from run_eviction import load_experiment_config, timing_ids
    from kvstudy.modelio import _logits_kw, clean, is_oom, load_model, sync
    cfg = load_experiment_config(args.config)
    model, tok, name, dev = load_model(cfg)
    kw = _logits_kw(model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{cfg['run_name']}.jsonl"
    done = set()
    if path.exists():
        done = {(r["context"], r["batch"], r["kind"]) for r in map(json.loads, path.read_text().splitlines())}

    def make(kind):
        if kind == "fp16":
            return DynamicCache()
        return QuantizedCache(backend="quanto", config=model.config, nbits=int(kind[-1]), q_group_size=64,
                              residual_length=128)

    for context in args.contexts:
        for batch in args.batches:
            ids = timing_ids(cfg, model.config.vocab_size, batch, context).to(dev)
            for kind in args.kinds:
                if (context, batch, kind) in done:
                    continue
                row = dict(model=name, context=context, batch=batch, kind=kind, decode_tokens=args.decode)
                try:
                    for warm in (True, False):
                        clean(dev)
                        if dev.type == "cuda":
                            torch.cuda.reset_peak_memory_stats(dev)
                        cache = make(kind)
                        sync(dev)
                        t = time.perf_counter()
                        with torch.no_grad():
                            o = model(input_ids=ids if not warm else ids[:, :256], past_key_values=cache,
                                      use_cache=True, **kw)
                        nxt = o.logits[:, -1:].argmax(-1)
                        sync(dev)
                        ttft = (time.perf_counter() - t) * 1000
                        steps = []
                        for _ in range(2 if warm else args.decode):
                            sync(dev)
                            t = time.perf_counter()
                            with torch.no_grad():
                                o = model(input_ids=nxt, past_key_values=cache, use_cache=True, **kw)
                            nxt = o.logits[:, -1:].argmax(-1)
                            sync(dev)
                            steps.append((time.perf_counter() - t) * 1000)
                    row.update(status="ok", ttft_ms=ttft, tpot_ms=median(steps),
                               peak_bytes=torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None)
                except Exception as exc:
                    row.update(status="oom" if is_oom(exc) else "error", error=f"{type(exc).__name__}: {str(exc)[:300]}")
                finally:
                    cache = o = None
                    clean(dev)
                with path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[hfq] {name} ctx={context} b={batch} {kind}: {row.get('status')} "
                      f"tpot={row.get('tpot_ms', float('nan')):.1f} ms", flush=True)


if __name__ == "__main__":
    main()
