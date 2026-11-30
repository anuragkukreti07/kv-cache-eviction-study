"""Phase 3A: accuracy with the fused kernel in the loop (real RULER prompts, real prefill, packed cache).

Each prompt is prefilled once in FP16; the cache is then rebuilt in each format and the answer generated greedily.
Shows (1) the kernel path gives the same answers as unpack-then-attend (naive) on real text, and (2) the RULER score
of real packed caches. Note: here pages are quantized AFTER an FP16 prefill (as KIVI and serving systems do); the
phase-2 accuracy runs quantized pages as they formed during a chunked prefill, which is slightly harsher.

  python scripts/e2e_accuracy.py --config configs/p2b_llama3b.yaml --out results/p3/e2e_accuracy --per-task 4
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FORMATS = {"fp16": None, "fused_u8": [(8, 1.0)], "fused_u4": [(4, 1.0)], "naive_u4": [(4, 1.0)],
           "fused_u2": [(2, 1.0)], "naive_u2": [(2, 1.0)],
           "fused_u3": [(3, 1.0)], "naive_u3": [(3, 1.0)]}   # phase 4: INT3 pages (two bit planes)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=[4096, 16384])
    ap.add_argument("--per-task", type=int, default=4)
    ap.add_argument("--formats", nargs="+", default=[f for f in FORMATS if not f.endswith("u3")])
    ap.add_argument("--minutes", type=float, default=10 ** 6)
    args = ap.parse_args()

    import torch
    from kvstudy import e2e
    from kvstudy.config import load_config
    from kvstudy.modelio import load_model
    from kvstudy.workloads import ruler
    from kvstudy.workloads.needle import FIXED_DATE

    deadline = time.monotonic() + args.minutes * 60
    cfg = load_config(args.config)
    model, tok, name, dev = load_model(cfg)
    n_layers, kvh, hq, d = e2e.attention_shape(model)
    eos = set()
    for src in (tok.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(src, int):
            eos.add(src)
        elif src:
            eos.update(src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{cfg['run_name'].replace('p2b_', '')}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["context"], r["task"], r["sample"], r["format"]))

    for length in args.lengths:
        rows = ruler.load_rows(length, args.per_task, cfg["seed"])
        for row in sorted(rows, key=lambda r: (r["sample"], r["task"])):
            todo = [f for f in args.formats if (length, row["task"], row["sample"], f) not in done]
            if not todo:
                continue
            if time.monotonic() > deadline:
                print("[e2e-acc] time budget reached", flush=True)
                sys.exit(3)   # unfinished: the next job resumes this step
            ids = torch.tensor([ruler.prompt_ids(tok, row, FIXED_DATE)], device=dev)
            kv, first = e2e.prefill_kv(model, ids)
            kv = [(k.half(), v.half()) for k, v in kv]
            cap = row["max_new_tokens"] + 2
            for fmt in todo:
                if fmt == "fp16":
                    cache = e2e.E2ECache([e2e.static_layer(1, kvh, ids.shape[1], d, cap, dev, k, v) for k, v in kv])
                    backend = "sdpa"
                else:
                    cache = e2e.E2ECache([e2e.layer_from_dense(k, v, FORMATS[fmt], cap, hq, seed=i)
                                          for i, (k, v) in enumerate(kv)])
                    backend = "fused" if fmt.startswith("fused") else "naive"
                toks, times = e2e.decode(model, cache, first, ids.shape[1], row["max_new_tokens"] - 1, backend,
                                         eos_ids=eos, timed=True)
                answer = tok.decode(toks[0], skip_special_tokens=True)
                r = dict(model=name, context=length, task=row["task"], sample=row["sample"], format=fmt,
                         prompt_tokens=int(ids.shape[1]), answer=answer, tokens=toks[0].tolist(),
                         score=ruler.score(row["task"], answer, row["answer"]),
                         ms_per_token=statistics.median(times) if times else None)
                with path.open("a") as f:
                    f.write(json.dumps(r) + "\n")
                cache = None
            print(f"[e2e-acc] {name.split('/')[-1]} {length} {row['task']} #{row['sample']}: done "
                  f"({len(todo)} formats)", flush=True)
            kv = None
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
