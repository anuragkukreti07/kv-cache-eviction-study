"""Matched CUDA experiments for physical KV eviction.

This harness uses the same chunked prefill for every method. Its full-cache rows
are a new reference, not a relabeling of the original monolithic-prefill data.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


ALLOWED_POLICIES = {"recent", "sink_window", "h2o", "random", "knorm", "snapkv"}
METHOD_LABELS = {"h2o": "h2o_style", "snapkv": "snapkv_style"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_experiment_config(path, quick=False):
    import yaml
    cfg = yaml.safe_load(Path(path).read_text())
    if quick:
        for key, value in cfg.get("quick", {}).items():
            cfg[key] = copy.deepcopy(value)
    cfg.pop("quick", None)
    cfg["quick_mode"] = quick
    if cfg.get("device") != "cuda" or cfg.get("dtype") not in {"float16", "bfloat16"}:
        raise ValueError("Eviction experiments require device: cuda and dtype: float16 or bfloat16")
    revision = cfg.get("revision", "")
    if revision and (len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision)):
        raise ValueError("revision must be a pinned 40-character model SHA")
    if cfg.get("fallback_models"):
        raise ValueError("Fallback models would invalidate matched comparisons")
    ratios = cfg["eviction"]["ratios"]
    policies = cfg["eviction"].get("policies", ["recent", "sink_window"])
    if (not policies or len(set(policies)) != len(policies)
            or any(p not in ALLOWED_POLICIES for p in policies)):
        raise ValueError(f"eviction.policies must contain unique entries from {sorted(ALLOWED_POLICIES)}")
    if not ratios or any(not 0 < r < 1 for r in ratios) or len(set(ratios)) != len(ratios):
        raise ValueError("eviction.ratios must contain unique fractions strictly between zero and one")
    sink = cfg["eviction"]["sink_tokens"]
    if not isinstance(sink, int) or sink < 0:
        raise ValueError("sink_tokens must be a nonnegative integer")
    for section, key in (("sweep", "contexts"), ("needle", "contexts"), ("ppl", "lengths")):
        lengths = cfg[section][key]
        if not lengths or any(not isinstance(n, int) or n < 2 for n in lengths):
            raise ValueError(f"{section}.{key} must contain integer lengths >= 2")
        if len(set(lengths)) != len(lengths):
            raise ValueError(f"Duplicate {section}.{key}")
        if any(max(1, int(n * r)) <= sink for n in lengths for r in ratios):
            raise ValueError("Each retention budget must exceed sink_tokens")
    if cfg["eviction"]["prefill_chunk"] < 1 or cfg["ppl"]["chunk"] < 1:
        raise ValueError("Chunk sizes must be positive")
    for section, keys in (("sweep", ("trials", "decode_tokens")),
                          ("needle", ("samples", "max_new_tokens")), ("ppl", ("segments",))):
        if any(not isinstance(cfg[section][key], int) or cfg[section][key] < 1 for key in keys):
            raise ValueError(f"{section} counts must be positive integers")
    batches = cfg["sweep"]["batches"]
    if not batches or len(set(batches)) != len(batches) or any(not isinstance(b, int) or b < 1 for b in batches):
        raise ValueError("sweep.batches must contain unique positive integers")
    depths = cfg["needle"]["depths"]
    if not depths or len(set(depths)) != len(depths) or any(not 0 <= d <= 1 for d in depths):
        raise ValueError("needle.depths must contain unique values in [0, 1]")
    return cfg


def methods(cfg, context, stage=None):
    label = "full_fp16" if cfg["dtype"] == "float16" else "full_bfloat16"
    base = [dict(method=label, policy="full", ratio=1.0, budget_tokens=None)]
    for ratio in cfg["eviction"]["ratios"]:
        for policy in cfg["eviction"].get("policies", ["recent", "sink_window"]):
            label = METHOD_LABELS.get(policy, policy)
            base.append(dict(method=f"{label}_r{ratio:g}", policy=policy,
                             ratio=ratio, budget_tokens=max(1, int(context * ratio))))
    for extra in cfg.get("phase2", {}).get("methods", []):
        keep = extra.get("keep")
        base.append(dict(method=extra["name"], policy=extra["policy"], ratio=extra.get("nominal_bytes"),
                         budget_tokens=max(1, int(context * keep)) if keep is not None else None, keep=keep,
                         bits=extra.get("bits"),
                         tiers=[list(t) for t in extra.get("tiers", [])], low_bits=extra.get("low_bits", 2),
                         cap=extra.get("cap"), signal=extra.get("signal", "attn")))
    wanted = cfg.get(stage, {}).get("methods") if stage else None
    if wanted:
        known = {m["method"] for m in base}
        missing = [w for w in wanted if w not in known]
        if missing:
            raise ValueError(f"{stage}.methods lists unknown methods {missing}")
        base = [m for m in base if m["method"] in wanted]
    return base


def timing_ids(cfg, model_vocab_size, batch, context, trial=0):
    """Identical deterministic CPU token tensors across methods, trials and engines."""
    import torch
    rng = torch.Generator(device="cpu").manual_seed(cfg["seed"] + context * 101 + batch)
    return torch.randint(100, model_vocab_size, (batch, context), generator=rng)


def normalize_answer(text):
    """Strict exact code after whitespace normalization; explanation text fails."""
    return " ".join(text.split())


class DurableLog:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = []
        if self.path.exists():
            raw = self.path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                # A killed writer can leave one incomplete final record. Preserve it separately.
                end = raw.rfind(b"\n") + 1
                tail = raw[end:]
                try:
                    json.loads(tail)
                except (ValueError, UnicodeDecodeError):
                    self.path.with_suffix(".interrupted-tail").write_bytes(tail)
                    with self.path.open("r+b") as f:
                        f.truncate(end)
                else:
                    with self.path.open("ab") as f:
                        f.write(b"\n")
            self.rows = [json.loads(line) for line in self.path.read_text().splitlines() if line]
        self.keys = {r["key"] for r in self.rows}
        if len(self.keys) != len(self.rows):
            raise ValueError(f"Duplicate result keys in {path}")
        # An exhausted slot can leave zero measurements; reporting still needs a valid empty log.
        self.path.touch(exist_ok=True)

    def append(self, row):
        if row["key"] in self.keys:
            raise ValueError("Duplicate result key")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.keys.add(row["key"])
        self.rows.append(row)


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True))
    os.replace(temp, path)


def bounded_needle(builder, context, depth, sample):
    """Reuse baseline scaffold with bounded code selection and exact code-token offsets."""
    rng = random.Random(f"needle-{builder.seed}-{context}-{depth}-{sample}")
    for _ in range(256):
        code = rng.randint(1000, 9999)
        text = f" The access code for the blue vault is {code}.\n"
        encoded = builder.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        needle, offsets = encoded.input_ids, encoded.offset_mapping
        count = context - len(builder.head) - len(builder.tail) - len(needle)
        if count <= 0 or count > len(builder.filler):
            raise ValueError("Needle context exceeds available scaffold/filler")
        start = rng.randint(0, len(builder.filler) - count)
        filler = builder.filler[start:start + count]
        if str(code) in builder.tok.decode(filler):
            continue
        at = round(depth * count)
        prefix = len(builder.head) + at
        code_start, code_end = text.index(str(code)), text.index(str(code)) + len(str(code))
        span = [prefix + i for i, (a, b) in enumerate(offsets) if a < code_end and b > code_start]
        if not span:
            raise ValueError("Tokenizer did not expose code offsets")
        return dict(ids=builder.head + filler[:at] + needle + filler[at:] + builder.tail,
                    code=str(code), answer_positions=span, needle_start=prefix, needle_len=len(needle))
    raise ValueError("Could not select a unique needle code in 256 attempts")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/eviction_llama.yaml"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stages", nargs="+", default=["sweep", "needle", "ppl"])
    ap.add_argument("--minutes", type=float, default=110, help="Total time budget; checked between cases")
    ap.add_argument("--profile", action="store_true", help="Separate instrumented runs, excluded from timing tables")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--max-round", type=int, default=10 ** 6,
                    help="Run only cases whose round (needle sample / ppl segment / sweep trial) is below this. "
                         "Not part of the experiment identity, so later calls resume the same results.")
    args = ap.parse_args()
    stages = list(dict.fromkeys(s for group in args.stages for s in group.split(",")))
    if not stages or any(s not in {"sweep", "needle", "ppl", "followup", "ruler"} for s in stages):
        ap.error("--stages accepts sweep, needle, ppl, followup, ruler")
    if args.minutes <= 0:
        ap.error("--minutes must be positive")
    cfg = load_experiment_config(args.config, args.quick)
    import torch
    import transformers
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required. Run this script on the remote GPU host.")
    from kvstudy.eviction import EvictionSpec
    from kvstudy.eviction_generation import evicting_generate, eviction_nll
    from kvstudy.modelio import clean, is_oom, load_model
    from kvstudy.families import prefix_token_id
    from kvstudy import attention
    from kvstudy.workloads.needle import NeedleBuilder, FIXED_DATE
    from kvstudy.modelio import _logits_kw
    from kvstudy.workloads.text import filler_text, perplexity_text

    started = time.monotonic()
    deadline = started + args.minutes * 60
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    out = (args.output or ROOT / "results" / (cfg["run_name"] + ("_quick" if args.quick else ""))).resolve()
    out.mkdir(parents=True, exist_ok=True)
    model, tok, model_name, dev = load_model(cfg)
    revision = cfg.get("_revision")
    if not isinstance(revision, str) or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise RuntimeError("Model must resolve to an exact commit SHA before results are saved")
    if cfg.get("revision") and revision != cfg["revision"]:
        raise RuntimeError("Loaded model revision differs from the configured SHA")
    prefix = prefix_token_id(tok, model.config) if cfg["ppl"].get("bos", True) else None
    prefix_source = ("tokenizer" if tok.bos_token_id is not None else "model_config") if prefix is not None else "none"
    text, source = filler_text(cfg) if ("needle" in stages or "followup" in stages) else (None, None)
    ppl_text, ppl_source = perplexity_text(cfg) if "ppl" in stages else (None, None)
    if "ppl" in stages and ppl_text is None:
        raise RuntimeError("Perplexity text unavailable; provide text_file or cache WikiText-2")
    builder = NeedleBuilder(tok, text, cfg["seed"]) if text else None
    fbuilder = None
    if "followup" in stages:
        from kvstudy.followup import FollowupBuilder, run_followup
        fbuilder = FollowupBuilder(tok, text, cfg["seed"])
    ruler_rows = {}
    if "ruler" in stages:
        from kvstudy.workloads import ruler as ruler_mod
        for length in cfg["ruler"]["lengths"]:
            ruler_rows[length] = ruler_mod.load_rows(length, cfg["ruler"]["per_task"], cfg["seed"])
    all_ids = tok(ppl_text, add_special_tokens=False, return_tensors="pt").input_ids[0] if ppl_text else None
    if all_ids is not None and any(len(all_ids) < n - int(prefix is not None) for n in cfg["ppl"]["lengths"]):
        raise ValueError("Perplexity text is shorter than a requested evaluation window")
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(list((ROOT / "kvstudy").rglob("*.py")) + [Path(__file__)])}
    props = torch.cuda.get_device_properties(dev)
    identity = dict(config=cfg, model=model_name, revision=cfg["_revision"], stages=stages,
                    profile=args.profile, source_hashes=sources,
                    prefix_policy=dict(token_id=prefix, source=prefix_source),
                    model_dtype=str(next(model.parameters()).dtype), model_family=model.config.model_type,
                    environment=dict(torch=torch.__version__, transformers=transformers.__version__,
                                     gpu=props.name, total_memory=props.total_memory,
                                     capability=list(torch.cuda.get_device_capability(dev))),
                    ruler=dict(lengths=cfg.get("ruler", {}).get("lengths"),
                               rows_sha={str(k): digest([(r["task"], r["question"], r["answer"]) for r in v])
                                         for k, v in ruler_rows.items()}) if ruler_rows else None,
                    dataset=dict(needle_source=source, needle_sha=hashlib.sha256(text.encode()).hexdigest() if text else None,
                                 ppl_source=ppl_source, ppl_sha=hashlib.sha256(ppl_text.encode()).hexdigest() if ppl_text else None),
                    timing_mode="chunked_prefill_matched", memory_mode="persistent_cache_plus_metadata_and_allocator_peaks")
    fingerprint = digest(identity)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())["fingerprint"] != fingerprint:
            raise ValueError("Output contains incompatible configuration/code/model/data/hardware. Choose a new --output directory.")
    else:
        if (out / "measurements.jsonl").exists():
            raise ValueError("Refusing to adopt results without their manifest")
        atomic_json(manifest_path, dict(fingerprint=fingerprint, identity=identity))
    log = DurableLog(out / "measurements.jsonl")
    if any(row.get("fingerprint") != fingerprint for row in log.rows):
        raise ValueError("Saved result rows do not match the manifest fingerprint")
    interrupted = False
    stage_limits = {}
    weights = {"sweep": 0.50, "needle": 0.30, "ppl": 0.20, "followup": 0.2, "ruler": 0.3}
    remaining = max(0, deadline - time.monotonic())
    total_weight = sum(weights[s] for s in stages)
    allotments = {s: remaining * (0.95 if args.profile else 1.0) * weights[s] / total_weight for s in stages}
    warm = set()
    expected = {s: 0 for s in stages}
    attempted = {s: 0 for s in stages}
    eos = getattr(model.generation_config, "eos_token_id", None)
    eos = set(eos if isinstance(eos, list) else [eos]) if eos is not None else None

    def spec_for(m):
        ev = cfg["eviction"]
        p2 = cfg.get("phase2", {})
        extra = {}
        if m["policy"] in ("uniform", "tiered"):
            extra = dict(bits=m.get("bits"), tiers=tuple(tuple(t) for t in m.get("tiers", [])),
                         low_bits=m.get("low_bits", 2), cap=m.get("cap"), signal=m.get("signal", "attn"),
                         page=p2.get("page", 32), residual=p2.get("residual", 32))
        if m["policy"] == "snapkv" and m.get("bits") is not None:
            extra = dict(bits=m["bits"])
        return EvictionSpec(policy=m["policy"], budget_tokens=m["budget_tokens"],
                            sink_tokens=ev["sink_tokens"], seed=cfg["seed"],
                            snapkv_window=ev.get("snapkv_window", 32), snapkv_kernel=ev.get("snapkv_kernel", 5),
                            **extra)

    def perform(stage, coordinates, method, run):
        nonlocal interrupted
        expected[stage] += 1
        key = digest(dict(stage=stage, **coordinates, method=method["method"]))
        if key in log.keys:
            attempted[stage] += 1
            return
        if time.monotonic() >= min(deadline, stage_limits.get(stage, deadline)):
            interrupted = True
            return
        row = dict(key=key, stage=stage, **coordinates, **method,
                   fingerprint=fingerprint, timing_mode="chunked_prefill_matched",
                   attention_backend="explicit_h2o_style" if method["policy"] == "h2o" else cfg.get("attn", "sdpa"))
        attention_before = dict(attention.STATS)
        try:
            clean(dev)
            result = run(spec_for(method))
            row.update(result)
            row["status"] = "ok"
        except Exception as exc:
            row.update(status="oom" if is_oom(exc) else "error", error_type=type(exc).__name__, error=str(exc))
            print(f"[{stage}] {method['method']} {coordinates}: {row['status']}: {exc}", flush=True)
        finally:
            clean(dev)
        row["attention_stats"] = {key: value - attention_before.get(key, 0)
                                  for key, value in attention.STATS.items()}
        log.append(row)
        attempted[stage] += 1
        print(f"[{stage}] {method['method']} {coordinates}: {row['status']}", flush=True)

    recall_memo = {}

    def generation(ids, spec, count, stop=None, probe=None, compress_at=None):
        result = evicting_generate(model, ids, count, dev, spec,
                                      prefill_chunk=cfg["eviction"]["prefill_chunk"], eos_ids=stop,
                                      probe_positions=probe, compress_at=compress_at)
        return result

    # ---- priority-ordered schedule -------------------------------------------------------------------
    # Every case gets a round (needle sample / ppl segment / sweep trial). Cases run round by round, and inside a
    # round by the context priority list, so a run cut short by a job limit leaves even, usable coverage and the
    # most important contexts first. Each case is saved as soon as it finishes; reruns skip saved cases.
    order = cfg.get("context_priority") or []
    def ctx_rank(context):
        return order.index(context) if context in order else len(order) + context / 1e6
    stage_rank = {"needle": 0, "ppl": 1, "sweep": 2, "followup": 3, "ruler": 4}
    plan = []
    if "needle" in stages:
        ne = cfg["needle"]
        for sample in range(ne["samples"]):
            for context in ne["contexts"]:
                for depth in ne["depths"]:
                    plan.append(((sample, ctx_rank(context), stage_rank["needle"], depth),
                                 "needle", dict(context=context, depth=depth, sample=sample)))
    if "ppl" in stages:
        pp = cfg["ppl"]
        for context in pp["lengths"]:
            body = context - int(prefix is not None)
            for segment in range(min(pp["segments"], len(all_ids) // body)):
                plan.append(((segment, ctx_rank(context), stage_rank["ppl"], 0), "ppl",
                             dict(context=context, segment=segment)))
    if "sweep" in stages:
        sw = cfg["sweep"]
        for trial in range(sw["trials"]):
            for context in sw["contexts"]:
                for batch in sw["batches"]:
                    plan.append(((trial, ctx_rank(context), stage_rank["sweep"], batch), "sweep",
                                 dict(context=context, batch=batch, trial=trial)))
    if "followup" in stages:
        fu = cfg["followup"]
        for sample in range(fu["samples"]):
            for context in fu["contexts"]:
                for pair, (da, db) in enumerate(fu["pairs"]):
                    plan.append(((sample, ctx_rank(context), stage_rank["followup"], pair), "followup",
                                 dict(context=context, depth_a=da, depth_b=db, sample=sample)))
    if "ruler" in stages:
        for length, rows in ruler_rows.items():
            tasks = sorted({r["task"] for r in rows})
            for row in rows:
                plan.append(((row["sample"], ctx_rank(length), stage_rank["ruler"], tasks.index(row["task"])), "ruler",
                             dict(context=length, task=row["task"], sample=row["sample"], row=row)))
    plan.sort(key=lambda item: item[0])
    skipped_by_round = 0
    needle_cache = {}

    def needle_case(context, depth, sample):
        key = (context, depth, sample)
        if key not in needle_cache:
            needle_cache.clear()      # keep at most one prompt in memory
            case = bounded_needle(builder, context, depth, sample)
            needle_cache[key] = (case, digest(case["ids"]))
        return needle_cache[key]

    for sort_key, stage, info in plan:
        if sort_key[0] >= args.max_round:
            skipped_by_round += 1
            expected[stage] += len(methods(cfg, info["context"], stage))
            continue
        context = info["context"]
        if stage == "needle":
            ne = cfg["needle"]
            depth, sample = info["depth"], info["sample"]
            for method in methods(cfg, context, "needle"):
                def needle(spec, context=context, depth=depth, sample=sample):
                    case, prompt_hash = needle_case(context, depth, sample)
                    ids = torch.tensor([case["ids"]], device=dev)
                    result = generation(ids, spec, ne["max_new_tokens"], eos, probe=case["answer_positions"])
                    answer = tok.decode(result.pop("tokens")[0], skip_special_tokens=True)
                    retained = result.pop("prefill_retained_positions", None)
                    phase = "prefill" if retained is not None else "end_of_generation"
                    if retained is None:
                        retained = result.get("retained_positions", [])
                    result.pop("retained_positions", None)
                    retained = set(retained)
                    result.update(answer=answer, expected=case["code"],
                                  correct=normalize_answer(answer) == case["code"],
                                  contains_code=case["code"] in answer,
                                  answer_positions=case["answer_positions"],
                                  answer_retained_fraction=sum(p in retained for p in case["answer_positions"]) / len(case["answer_positions"]),
                                  retention_phase=phase, retention_layer=0,
                                  prompt_sha=prompt_hash)
                    return result
                perform("needle", dict(context=context, batch=1, depth=depth, sample=sample), method, needle)
        elif stage == "ppl":
            pp = cfg["ppl"]
            segment = info["segment"]
            body = context - int(prefix is not None)
            window = all_ids[segment * body:(segment + 1) * body]
            if prefix is not None:
                window = torch.cat([torch.tensor([prefix]), window])
            window_sha = digest(window.tolist())
            for method in methods(cfg, context, "ppl"):
                def ppl(spec, window=window, context=context, window_sha=window_sha):
                    result = eviction_nll(model, window.unsqueeze(0).to(dev), pp["chunk"], spec)
                    result.pop("retained_positions", None)
                    if result["n"] != context - 1 or not math.isfinite(result["nll"]):
                        raise ValueError("Invalid loss or unexpected evaluated-token count")
                    ratio = result["nll"] / result["n"]
                    result.update(ppl=math.exp(ratio) if ratio < 709 else None, bos=prefix is not None, prefix_source=prefix_source, prefix_token_id=prefix,
                                  chunk=pp["chunk"], window_sha=window_sha)
                    if result["ppl"] is None:
                        raise ValueError("Perplexity overflow")
                    return result
                perform("ppl", dict(context=context, batch=1, segment=segment), method, ppl)
        elif stage == "followup":
            fu = cfg["followup"]
            for method in methods(cfg, context, "followup"):
                def followup(spec, info=info):
                    case = fbuilder.build(info["context"], info["depth_a"], info["depth_b"], info["sample"])
                    return run_followup(model, tok, case, fbuilder.turn2, spec, cfg["eviction"]["prefill_chunk"],
                                        fu["max_new_tokens"], eos, _logits_kw(model))
                perform("followup", dict(context=context, batch=1, depth_a=info["depth_a"], depth_b=info["depth_b"],
                                         sample=info["sample"]), method, followup)
        elif stage == "ruler":
            row = info["row"]
            for method in methods(cfg, context, "ruler"):
                def ruler_case(spec, row=row):
                    mode = cfg["ruler"].get("mode", "aware")
                    split = None
                    if mode == "aware":
                        ids = ruler_mod.prompt_ids(tok, row, FIXED_DATE)
                    elif mode == "recall":   # phase 3: the model's own fact list is the stand-in question
                        rkey = (row["task"], row["sample"], len(row["context"]))
                        if rkey not in recall_memo:
                            first = ruler_mod.recall_prompt_ids(tok, row, FIXED_DATE)
                            res = evicting_generate(model, torch.tensor([first], device=dev),
                                                    cfg["ruler"].get("recall_tokens", 32), dev,
                                                    EvictionSpec(policy="full"),
                                                    prefill_chunk=cfg["eviction"]["prefill_chunk"], eos_ids=eos)
                            recall_memo[rkey] = tok.decode(res["tokens"][0], skip_special_tokens=True)
                        ids, split = ruler_mod.prompt_recall(tok, row, recall_memo[rkey], FIXED_DATE)
                    else:   # phase 2c: compress before the question is read
                        ids, split = ruler_mod.prompt_split(tok, row, FIXED_DATE, mode)
                    result = generation(torch.tensor([ids], device=dev), spec, row["max_new_tokens"], eos,
                                        compress_at=split)
                    result["compress_at"] = split
                    if mode == "recall":
                        rec = recall_memo[(row["task"], row["sample"], len(row["context"]))]
                        result["recall"] = rec
                        # if the model's own recall already contains an answer, the question can be answered from it
                        result["recall_has_answer"] = any(a.lower() in rec.lower() for a in row["answer"])
                    answer = tok.decode(result.pop("tokens")[0], skip_special_tokens=True)
                    for key in ("retained_positions", "prefill_retained_positions", "decode_step_ms"):
                        result.pop(key, None)
                    result.update(answer=answer, expected=row["answer"], prompt_tokens=len(ids),
                                  score=ruler_mod.score(row["task"], answer, row["answer"]))
                    return result
                perform("ruler", dict(context=context, batch=1, task=row["task"], sample=row["sample"]),
                        method, ruler_case)
        else:
            sw = cfg["sweep"]
            batch, trial = info["batch"], info["trial"]
            for method in methods(cfg, context, "sweep"):
                def sweep(spec, context=context, batch=batch, method=method):
                    ids = timing_ids(cfg, model.config.vocab_size, batch, context).to(dev)
                    warm_key = method["method"]
                    if warm_key not in warm:
                        warm_spec = spec if method["policy"] == "full" else EvictionSpec(
                            policy=method["policy"], budget_tokens=min(method["budget_tokens"], max(128, cfg["eviction"]["sink_tokens"] + 1)),
                            sink_tokens=cfg["eviction"]["sink_tokens"], seed=cfg["seed"],
                            snapkv_window=cfg["eviction"].get("snapkv_window", 32),
                            snapkv_kernel=cfg["eviction"].get("snapkv_kernel", 5))
                        generation(ids[:1, :min(context, 256)], warm_spec, 2)
                        warm.add(warm_key)
                        clean(dev)
                    result = generation(ids, spec, sw["decode_tokens"])
                    result.pop("tokens", None)
                    result.pop("retained_positions", None)
                    result.pop("prefill_retained_positions", None)
                    return result
                perform("sweep", dict(context=context, batch=batch, trial=trial), method, sweep)
    if skipped_by_round:
        interrupted = True   # not finished: later rounds were deferred by --max-round
        print(f"[schedule] {skipped_by_round} case groups deferred to a later call (--max-round {args.max_round})", flush=True)
    if args.profile:
        trace_dir = out / "traces"
        trace_dir.mkdir(exist_ok=True)
        context = min(cfg["sweep"]["contexts"])
        for method in methods(cfg, context):
            def profile(spec, method=method):
                ids = timing_ids(cfg, model.config.vocab_size, 1, context).to(dev)
                generation(ids, spec, 2)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA],
                                            record_shapes=True, profile_memory=True) as prof:
                    generation(ids, spec, min(8, cfg["sweep"]["decode_tokens"]))
                path = trace_dir / f"{method['method']}.json"
                prof.export_chrome_trace(str(path))
                return dict(trace=str(path.relative_to(out)), instrumented=True)
            expected.setdefault("profile", 0)
            attempted.setdefault("profile", 0)
            perform("profile", dict(context=context, batch=1), method, profile)
    errors = sum(r["status"] == "error" for r in log.rows)
    atomic_json(out / "completion.json", dict(expected=expected, recorded=attempted,
                complete=not interrupted and all(expected[s] == attempted[s] for s in expected),
                time_budget_reached=interrupted, unexpected_errors=errors,
                stage_budget_seconds=allotments,
                elapsed_seconds=time.monotonic() - started,
                note="Time limit is checked between cases; one case can exceed the remaining budget. OOM rows are attempted measurements, not successes."))
    print(f"Results: {out}; unexpected errors: {errors}; time budget reached: {interrupted}")
    # Preserve measurements even when reporting fails; unexpected failures remain nonzero exits.
    import subprocess
    report_status = subprocess.run([sys.executable, str(ROOT / "scripts/eviction_report.py"), str(out)], check=False).returncode
    if errors or report_status:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
