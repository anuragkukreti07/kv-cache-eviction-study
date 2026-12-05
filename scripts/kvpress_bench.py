"""RULER with kvpress presses (+ optional HF quantized cache): replication of published numbers and strong
eviction baselines. Runs in the separate kvpress environment (kvpress pins transformers < 5.3).

  python scripts/kvpress_bench.py --model Qwen/Qwen3-8B --length 4096 --per-task 50 \
      --method no_press:0 --method snapkv:0.5 --method expected_attention:0.5 --out results/kvpress/r1_qwen3_8b

Method syntax:  press:compression_ratio[:kv_bits][:qa]
  press        a key of PRESSES below (kvpress's own evaluation registry names)
  ratio        fraction of context tokens REMOVED (kvpress convention; 0.75 keeps 25%)
  kv_bits      optional 4 or 2: also store the kept cache in transformers' QuantizedCache (quanto, groups of 64)
  qa           optional: query-aware (question appended to the compressed context), as SnapKV assumes
Scoring is kvpress's RULER metric (string_match_all; qa tasks string_match_part). Resumable: one JSON per method.
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

_CTRL = re.compile(r"[\x00-\x1f]")


def presses():
    from kvpress import (AdaKVPress, CriticalAdaKVPress, ExpectedAttentionPress, KnormPress, PyramidKVPress,
                         RandomPress, SnapKVPress, StreamingLLMPress, TOVAPress)
    # constructed the way kvpress's evaluation registry does; the ratio is set afterwards (as evaluate.py does)
    return {
        "no_press": lambda: None,
        "snapkv": lambda: SnapKVPress(),
        "expected_attention": lambda: AdaKVPress(ExpectedAttentionPress(epsilon=1e-2)),
        "expected_attention_plain": lambda: ExpectedAttentionPress(),
        "streaming_llm": lambda: StreamingLLMPress(),
        "knorm": lambda: KnormPress(),
        "tova": lambda: TOVAPress(),
        "pyramidkv": lambda: PyramidKVPress(),
        "random": lambda: RandomPress(),
        "critical_adakv_snapkv": lambda: CriticalAdaKVPress(SnapKVPress()),
        "adakv_snapkv": lambda: AdaKVPress(SnapKVPress()),
    }


def build_press(name, ratio):
    press = presses()[name]()
    if press is not None:
        press.compression_ratio = ratio
    return press


def score(task, pred, answer):
    pred = _CTRL.sub("", pred.strip()).strip().lower()
    hits = [1.0 if a.lower() in pred else 0.0 for a in answer]
    return 100.0 * (max(hits) if task.split("_")[0] == "qa" else sum(hits) / len(hits))


def load_rows(length, per_task, seed, limit_tasks=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kvstudy.workloads.ruler import open_split      # local parquet export first; works offline
    ds = open_split(length)
    by_task = {}
    for i, t in enumerate(ds["task"]):
        by_task.setdefault(t, []).append(i)
    rows = []
    for task in sorted(by_task):
        if limit_tasks and task not in limit_tasks:
            continue
        idx = by_task[task]
        random.Random(f"ruler-{seed}-{length}-{task}").shuffle(idx)
        for i in idx[:per_task]:
            r = ds[i]
            ans = r["answer"]
            rows.append(dict(task=task, context=r["context"], question=r["question"],
                             answer_prefix=r.get("answer_prefix") or "", answer=[ans] if isinstance(ans, str) else list(ans),
                             max_new_tokens=int(r.get("max_new_tokens") or 64)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--length", type=int, required=True)
    ap.add_argument("--per-task", type=int, default=50)
    ap.add_argument("--method", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--minutes", type=float, default=10 ** 6)
    ap.add_argument("--tasks", nargs="*", default=None)
    args = ap.parse_args()
    deadline = time.time() + args.minutes * 60
    import torch
    import transformers
    from transformers import QuantizedCache, pipeline
    import kvpress  # noqa: F401  (registers the pipeline)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.length, args.per_task, args.seed, args.tasks)
    dtype = getattr(torch, args.dtype)
    pipe = pipeline("kv-press-text-generation", model=args.model, revision=args.revision, device=args.device,
                    model_kwargs={"attn_implementation": "sdpa"}, dtype=dtype)
    pipe.model.eval()
    meta = dict(model=args.model, revision=args.revision, length=args.length, per_task=args.per_task,
                torch=torch.__version__, transformers=transformers.__version__, kvpress=kvpress.__version__ if hasattr(kvpress, "__version__") else "?",
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu", n_rows=len(rows))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    for spec in args.method:
        parts = spec.split(":")
        name, ratio = parts[0], float(parts[1])
        bits = next((int(p) for p in parts[2:] if p.isdigit()), None)
        qa = "qa" in parts[2:]
        tag = f"{name}_cr{ratio:g}" + (f"_kv{bits}bit" if bits else "") + ("_qa" if qa else "")
        path = out / f"{tag}.json"
        if path.exists():
            print(f"[kvpress] {tag}: done already", flush=True)
            continue
        if time.time() > deadline:
            print("[kvpress] time budget reached", flush=True)
            break
        preds, t0 = [], time.time()
        try:
            press = build_press(name, ratio)
            for r in rows:
                cache = QuantizedCache(backend="quanto", config=pipe.model.config, nbits=bits) if bits else None
                context, question = (r["context"] + r["question"], "") if qa else (r["context"], r["question"])
                with torch.inference_mode():
                    ans = pipe(context, question=question, answer_prefix=r["answer_prefix"], press=press,
                               max_new_tokens=r["max_new_tokens"], cache=cache)["answer"]
                preds.append(dict(task=r["task"], answer=r["answer"], prediction=ans,
                                  score=score(r["task"], ans, r["answer"])))
        except Exception as exc:   # one broken method must not stop the others
            (out / f"{tag}.error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
            print(f"[kvpress] {tag}: FAILED {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            continue
        tasks = {}
        for p in preds:
            tasks.setdefault(p["task"], []).append(p["score"])
        per_task = {t: sum(v) / len(v) for t, v in sorted(tasks.items())}
        result = dict(method=tag, press=name, compression_ratio=ratio, kept_fraction=1 - ratio, kv_bits=bits,
                      query_aware=qa, average=sum(per_task.values()) / len(per_task), task_scores=per_task,
                      n=len(preds), seconds=time.time() - t0, **meta)
        (out / f"{tag}.predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in preds))
        path.write_text(json.dumps(result, indent=2))
        print(f"[kvpress] {tag}: RULER-{args.length} average {result['average']:.1f} ({len(preds)} prompts, "
              f"{result['seconds'] / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
