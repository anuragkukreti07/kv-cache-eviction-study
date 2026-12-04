"""Soft-eviction study: needle attention trace, uniform fake quantization, Random/SnapKV and soft eviction.

Stages: trace (full cache, attention to the needle per prefill chunk and decode step), needle (every
method on the existing needle prompts) and ppl (chunked teacher-forced perplexity). Prompts reuse
run_eviction.bounded_needle, so they are byte-identical to the existing grid (prompt_sha is stored).
Results are append-only JSONL, fsynced after every case; rerunning the same command resumes.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_eviction import DurableLog, atomic_json, bounded_needle, digest  # noqa: E402


def load_config(path):
    import yaml
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg.get("fallback_models"):
        raise ValueError("Fallback models would invalidate matched comparisons")
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/softevict_qwen.yaml"))
    ap.add_argument("--stages", nargs="+", default=["trace", "needle", "ppl"])
    ap.add_argument("--groups", nargs="+", default=None, help="method groups: base control select quant soft")
    ap.add_argument("--methods", nargs="+", default=None, help="explicit method names (overrides --groups)")
    ap.add_argument("--samples", type=int, default=None, help="needle samples per depth (overrides config)")
    ap.add_argument("--minutes", type=float, default=700, help="time budget, checked between cases")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.samples:
        cfg["needle"]["samples"] = args.samples

    import torch
    import transformers
    from kvstudy.modelio import clean, is_oom, load_model
    from kvstudy.budget import bytes_per_token
    from kvstudy.families import prefix_token_id
    from kvstudy.softevict import GROUPS, NeedleTrace, build_cache, classify_answer, method_catalog
    from kvstudy.tiered import TierSpec, make_tiered_cache, needle_tiers
    from kvstudy.tiered_generation import tiered_generate, tiered_nll
    from kvstudy.workloads.needle import NeedleBuilder
    from kvstudy.workloads.text import filler_text, perplexity_text
    from run_eviction import normalize_answer

    started = time.monotonic()
    deadline = started + args.minutes * 60
    torch.manual_seed(cfg["seed"])
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    model, tok, model_name, dev = load_model(cfg)
    context = cfg["needle"]["context"]
    catalog = method_catalog(cfg, context)
    if args.methods:
        unknown = set(args.methods) - {m["method"] for m in catalog}
        if unknown:
            raise ValueError(f"Unknown methods: {sorted(unknown)}")
        selected = [m for m in catalog if m["method"] in args.methods]
    else:
        groups = args.groups or list(GROUPS)
        selected = [m for m in catalog if m["group"] in groups]
    text, source = filler_text(cfg)
    builder = NeedleBuilder(tok, text, cfg["seed"])
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(list((ROOT / "kvstudy").rglob("*.py")) + [Path(__file__), ROOT / "scripts/run_eviction.py"])}
    identity = dict(config={k: v for k, v in cfg.items() if not k.startswith("_")}, model=model_name,
                    revision=cfg.get("_revision"), source_hashes=sources,
                    needle_sha=hashlib.sha256(text.encode()).hexdigest(), needle_source=source,
                    environment=dict(torch=torch.__version__, transformers=transformers.__version__,
                                     device=str(dev), gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"))
    fingerprint = digest(identity)
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["fingerprint"] != fingerprint:
            raise ValueError("Output holds results from different code/config/model/hardware; choose a new --output")
    else:
        atomic_json(manifest, dict(fingerprint=fingerprint, identity=identity))
    log = DurableLog(out / "measurements.jsonl")
    element = next(model.parameters()).element_size()
    full_per_token = bytes_per_token(model.config, element)
    eos = getattr(model.generation_config, "eos_token_id", None)
    eos = set(eos if isinstance(eos, list) else [eos]) if eos is not None else None
    tail = len(builder.tail)
    chunk = cfg["eviction"]["prefill_chunk"]
    stopped = False

    def perform(stage, coordinates, name, run):
        nonlocal stopped
        key = digest(dict(stage=stage, **coordinates, method=name))
        if key in log.keys:
            return
        if time.monotonic() >= deadline:
            stopped = True
            return
        row = dict(key=key, stage=stage, **coordinates, method=name, fingerprint=fingerprint)
        try:
            clean(dev)
            row.update(run())
            row["status"] = "ok"
        except Exception as exc:
            row.update(status="oom" if is_oom(exc) else "error", error_type=type(exc).__name__, error=str(exc)[:500])
        finally:
            clean(dev)
        log.append(row)
        print(f"[{stage}] {name} {coordinates}: {row['status']} "
              f"{row.get('outcome', '')} {row.get('error', '')}".rstrip(), flush=True)

    def byte_fields(summary):
        full = full_per_token * summary["seen_tokens"]
        return dict(kv_bytes=summary["kv_bytes"], full_kv_bytes=full,
                    bytes_ratio=summary["kv_bytes"] / full if full else None)

    if "trace" in args.stages:
        tr = cfg["trace"]
        for sample in range(tr["samples"]):
            for depth in tr["depths"]:
                case = bounded_needle(builder, context, depth, sample)

                def trace(case=case):
                    ids = torch.tensor([case["ids"]], device=dev)
                    cache = make_tiered_cache(TierSpec(policy="full"))
                    cache.recorder = NeedleTrace(case["answer_positions"], case["needle_start"],
                                                 case["needle_len"], len(case["ids"]) - tail)
                    result = tiered_generate(model, ids, tr["max_new_tokens"], cache, chunk, eos)
                    answer = tok.decode(result["tokens"][0], skip_special_tokens=True)
                    return dict(answer=answer, expected=case["code"], outcome=classify_answer(answer, case["code"]),
                                answer_positions=case["answer_positions"], needle_start=case["needle_start"],
                                needle_len=case["needle_len"], question_start=len(case["ids"]) - tail,
                                prompt_len=len(case["ids"]), prefill_chunk=chunk,
                                prompt_sha=digest(case["ids"]), steps=cache.recorder.steps)
                perform("trace", dict(context=context, depth=depth, sample=sample), "trace_full", trace)

    if "needle" in args.stages:
        ne = cfg["needle"]
        for sample in range(ne["samples"]):
            for depth in ne["depths"]:
                case = bounded_needle(builder, context, depth, sample)
                prompt_sha = digest(case["ids"])
                for method in selected:
                    def needle(case=case, method=method):
                        ids = torch.tensor([case["ids"]], device=dev)
                        cache = build_cache(method)
                        result = tiered_generate(model, ids, ne["max_new_tokens"], cache, chunk, eos,
                                                 after_prefill=lambda c: needle_tiers(c, case["answer_positions"]))
                        answer = tok.decode(result["tokens"][0], skip_special_tokens=True)
                        prefill_tiers = result["prefill_state"]
                        return dict(group=method["group"], kind=method["kind"], ratio=method["ratio"],
                                    spec=method["spec"], answer=answer, expected=case["code"],
                                    correct=normalize_answer(answer) == case["code"],
                                    outcome=classify_answer(answer, case["code"]),
                                    needle_status=prefill_tiers["label"], needle_tiers_prefill=prefill_tiers,
                                    needle_tiers_end=needle_tiers(cache, case["answer_positions"]),
                                    answer_positions=case["answer_positions"], prompt_sha=prompt_sha,
                                    ttft_ms=result["ttft_ms"], tpot_ms=result["tpot_ms"],
                                    peak_allocated_bytes=result["peak_allocated_bytes"],
                                    prefill_cache=result["prefill_cache"], cache=result["cache"],
                                    **byte_fields(result["prefill_cache"]))
                    perform("needle", dict(context=context, depth=depth, sample=sample), method["method"], needle)

    if "ppl" in args.stages:
        pp = cfg["ppl"]
        ppl_text, ppl_source = perplexity_text(cfg)
        prefix = prefix_token_id(tok, model.config) if pp.get("bos", True) else None
        all_ids = tok(ppl_text, add_special_tokens=False, return_tensors="pt").input_ids[0]
        for length in pp["lengths"]:
            body = length - int(prefix is not None)
            for segment in range(min(pp["segments"], len(all_ids) // body)):
                window = all_ids[segment * body:(segment + 1) * body]
                if prefix is not None:
                    window = torch.cat([torch.tensor([prefix]), window])
                for method in selected:
                    if method["spec"]["policy"] == "snapkv":
                        continue  # SnapKV compresses once after a prompt; teacher-forced PPL has no prompt end.

                    def ppl(window=window, method=method):
                        result = tiered_nll(model, window.unsqueeze(0).to(dev), pp["chunk"], build_cache(method))
                        if result["n"] != length - 1 or not math.isfinite(result["nll"]):
                            raise ValueError("Invalid loss or unexpected evaluated-token count")
                        return dict(group=method["group"], ratio=method["ratio"], nll=result["nll"], n=result["n"],
                                    ppl=math.exp(result["nll"] / result["n"]), chunk=pp["chunk"],
                                    window_sha=digest(window.tolist()), ppl_source=ppl_source,
                                    cache=result["cache"], **byte_fields(result["cache"]))
                    perform("ppl", dict(context=length, segment=segment), method["method"], ppl)

    errors = sum(r["status"] != "ok" for r in log.rows)
    atomic_json(out / "completion.json", dict(rows=len(log.rows), errors=errors, time_budget_reached=stopped,
                                              elapsed_seconds=time.monotonic() - started,
                                              methods=[m["method"] for m in selected], stages=args.stages))
    print(f"Results: {out}; rows {len(log.rows)}; errors {errors}; time budget reached: {stopped}", flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
