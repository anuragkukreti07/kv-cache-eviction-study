"""Phase 2 report: accuracy vs bytes for eviction, uniform quantization and tiered precision; kernel speed;
replication of published numbers. Writes markdown + CSV + PNG into --out.

  python scripts/phase2_report.py results/p2_llama3b results/p2_qwen3b results/p2_llama8b \
      --kernels results/kernels --kvpress results/kvpress --hfq results/hf_quant_latency --out results/phase2_report
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

BUCKETS = [0.0625, 0.125, 0.19, 0.25, 0.31, 0.5]
FAMILIES = ("eviction", "uniform", "tiered", "tiered_qa", "hybrid")
PUBLISHED = {   # replication targets (see the plan doc)
    "r1_qwen3_8b": {"source": "Expected Attention (arXiv 2510.00636), Qwen3-8B, RULER 4K, 50% removed",
                    "values": {"expected_attention_cr0.5": 94.7, "snapkv_cr0.5": 55.7}},
    "r2_llama3_8b": {"source": "More Tokens, Lower Precision (EMNLP Findings 2025), Llama-3-8B, RULER 8K",
                     "values": {"snapkv_cr0.9375_qa": 67.5, "snapkv_cr0.75_kv4bit_qa": 82.2}},
}


def family(m):
    """full | eviction | uniform | tiered (past-attention ranking) | tiered_qa (question-aware ranking, phase 2b)
    | hybrid (SnapKV selection, then low-bit storage of the kept tokens, phase 2b)."""
    if m["policy"] == "full":
        return "full"
    if m["policy"] == "tiered":
        return "tiered_qa" if m.get("signal") == "snapkv" else "tiered"
    if m["policy"] == "uniform":
        return "hybrid" if (m.get("cap") is not None and m.get("signal") == "snapkv") else "uniform"
    if m["policy"] == "snapkv" and m.get("bits") is not None:
        return "hybrid"
    return "eviction"


def answer_type(r):
    a = (r.get("answer") or "").strip()
    if r.get("correct"):
        return "correct"
    if re.fullmatch(r"\d+", a):
        return "wrong_number"
    if re.search(r"not (provided|contain|mention|found|available)|does not|no (information|mention)|cannot|can't", a, re.I):
        return "says_not_found"
    return "other"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def load_run(path):
    rows = [json.loads(l) for l in (path / "measurements.jsonl").read_text().splitlines() if l.strip()]
    return [r for r in rows if r.get("status") == "ok"], rows


def summarize(run):
    ok, allrows = load_run(run)
    by = defaultdict(lambda: defaultdict(list))
    meta = {}
    for r in ok:
        m = r["method"]
        meta.setdefault(m, dict(method=m, policy=r["policy"], family=family(r), nominal=r.get("ratio")))
        b = by[m]
        if r["stage"] == "needle":
            b["needle"].append(float(r["correct"]))
            b[f"needle_{r['context']}"].append(float(r["correct"]))
            b[f"depth_{r['depth']}"].append(float(r["correct"]))
            b["type_" + answer_type(r)].append(1.0)
            cache = r.get("prefill_cache") or {}
            if cache.get("bytes_ratio") is not None:
                b["bytes"].append(cache["bytes_ratio"])
            if r.get("probe_bits") is not None:
                for k in ("16", "8", "4", "3", "2", "-1"):
                    b[f"code_bits_{k}"].append(r["probe_bits"].get(k, 0.0))
        elif r["stage"] == "ppl":
            b[f"ppl_{r['context']}"].append(r["ppl"])
            if (r.get("cache") or {}).get("bytes_ratio") is not None:
                b["bytes_ppl"].append(r["cache"]["bytes_ratio"])
        elif r["stage"] == "followup":
            b["fu_q1"].append(float(r["correct_1"]))
            b["fu_q2"].append(float(r["correct_2"]))
        elif r["stage"] == "ruler":
            b[f"ruler_{r['context']}"].append(r["score"])
            cache = r.get("prefill_cache") or {}
            if cache.get("bytes_ratio") is not None:
                b["bytes_ruler"].append(cache["bytes_ratio"])
    out = []
    full = next((m for m in meta if meta[m]["family"] == "full"), None)
    for m, info in meta.items():
        b = by[m]
        row = dict(run=run.name, **info)
        if info["family"] == "full":
            row["bytes"] = 1.0
        elif info["family"] == "eviction":
            row["bytes"] = info["nominal"]
        else:
            row["bytes"] = mean(b["bytes"]) or mean(b["bytes_ruler"]) or mean(b["bytes_ppl"]) or info["nominal"]
        n_needle = len(b["needle"])
        row["needle"] = mean(b["needle"])
        row["needle_n"] = n_needle
        for k in sorted(b):
            if k.startswith(("needle_", "depth_", "ruler_")):
                row[k] = mean(b[k])
            if k.startswith("type_") and n_needle:
                row[k] = len(b[k]) / n_needle
            if k.startswith("code_bits_"):
                row[k] = mean(b[k])
        for k in [k for k in b if k.startswith("ppl_")]:
            ref = by[full].get(k) if full else None
            row[k + "_ratio"] = (mean(b[k]) / mean(ref)) if ref else None
        row["fu_q1"], row["fu_q2"] = mean(b["fu_q1"]), mean(b["fu_q2"])
        rk = [row[k] for k in row if k.startswith("ruler_") and row[k] is not None]
        row["ruler"] = mean(rk)
        out.append(row)
    errors = sum(r.get("status") == "error" for r in allrows)
    return sorted(out, key=lambda r: (-(r["bytes"] or 0), r["method"])), errors


def fmt(x, pct=False, digits=2):
    if x is None:
        return "—"
    return f"{100 * x:.0f}%" if pct else f"{x:.{digits}f}"


def plot(rows, key, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(7, 4.2))
    styles = {"eviction": ("o", "#d1495b"), "uniform": ("s", "#2e86ab"), "tiered": ("D", "#3f8f4f"),
              "tiered_qa": ("^", "#e09f3e"), "hybrid": ("P", "#7b2cbf"), "full": ("*", "black")}
    for fam, (mk, col) in styles.items():
        pts = [(r["bytes"], r[key]) for r in rows if r["family"] == fam and r.get(key) is not None and r["bytes"]]
        if pts:
            xs, ys = zip(*sorted(pts))
            ax.scatter(xs, ys, marker=mk, color=col, label=fam, s=40 if fam != "full" else 120, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("KV cache bytes (fraction of FP16, log scale)")
    ax.set_ylabel(title)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(f"{rows[0]['run']}: {title} vs memory")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--kernels", type=Path)
    ap.add_argument("--kvpress", type=Path)
    ap.add_argument("--hfq", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    md = ["# Phase 2 results", ""]
    allrows = []
    for run in args.runs:
        if not (run / "measurements.jsonl").exists():
            continue
        rows, errors = summarize(run)
        allrows += rows
        md += [f"## {run.name}", "", f"Unexpected errors: {errors}. Bytes = KV cache size as a fraction of FP16.", "",
               "| method | family | bytes | needle | RULER | ppl ratio (shortest / longest) | follow-up Q1 / Q2 | code kept at INT2 / deleted |",
               "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            ppl = sorted((k for k in r if k.startswith("ppl_") and k.endswith("_ratio")), key=lambda k: int(k.split("_")[1]))
            ppl_s = " / ".join(fmt(r[k]) for k in (ppl[:1] + ppl[-1:])) if ppl else "—"
            fu = f"{fmt(r['fu_q1'], True)} / {fmt(r['fu_q2'], True)}" if r["fu_q1"] is not None else "—"
            code = f"{fmt(r.get('code_bits_2'), True)} / {fmt(r.get('code_bits_-1'), True)}" if r["family"] in ("uniform", "tiered", "tiered_qa") else "—"
            md.append(f"| {r['method']} | {r['family']} | {fmt(r['bytes'], digits=3)} | {fmt(r['needle'], True)} | "
                      f"{fmt(r['ruler'], digits=1)} | {ppl_s} | {fu} | {code} |")
        md.append("")
        fams = [f for f in FAMILIES if any(r["family"] == f for r in rows)]
        md += ["**Matched bytes: best method per family near each budget** (within 15% of the budget)", "",
               "| budget | " + " | ".join(f"{f} (needle / RULER)" for f in fams) + " |", "|---" * (len(fams) + 1) + "|"]
        for bud in BUCKETS:
            cells = []
            for fam in fams:
                cand = [r for r in rows if r["family"] == fam and r["bytes"] and abs(r["bytes"] - bud) / bud <= 0.15]
                if not cand:
                    cells.append("—")
                    continue
                best = max(cand, key=lambda r: ((r["needle"] or 0) + (r["ruler"] or 0) / 100))
                cells.append(f"{best['method']} ({fmt(best['bytes'], digits=3)}): {fmt(best['needle'], True)} / {fmt(best['ruler'], digits=1)}")
            md.append(f"| {bud:g} | " + " | ".join(cells) + " |")
        md.append("")
        for key, title in (("needle", "needle accuracy"), ("ruler", "RULER score")):
            if plot(rows, key, title, args.out / f"{run.name}_{key}_vs_bytes.png"):
                md += [f"![{title}]({run.name}_{key}_vs_bytes.png)", ""]
    if allrows:
        keys = list(dict.fromkeys(k for r in allrows for k in r))
        with open(args.out / "phase2_methods.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(allrows)
    if args.kernels and (args.kernels / "kernel_summary.json").exists():
        ks = json.loads((args.kernels / "kernel_summary.json").read_text())
        md += ["## Kernel: fused tiered decode attention (one layer, L40S)", "",
               f"Correctness on every mix: {'passed' if ks.get('correctness_ok') else 'FAILED'}.", "",
               "| precision mix | bytes vs FP16 | speed-up vs unpack-then-attend (geomean) | speed-up vs FP16 SDPA (geomean) | mean % of 745 GB/s |",
               "|---|---|---|---|---|"]
        for mix, s in ks.get("by_mix", {}).items():
            md.append(f"| {mix} | {s['bytes_ratio']:.3f} | {s['geomean_speedup_vs_naive']:.2f}x | "
                      f"{s['geomean_speedup_vs_fp16_sdpa']:.2f}x | {s['mean_pct_bw']:.0f}% |")
        md.append("")
        if any("geomean_speedup_v2_vs_v1" in s for s in ks.get("by_mix", {}).values()):
            x = lambda v: f"{v:.2f}x" if isinstance(v, (int, float)) else "—"  # noqa: E731
            md += ["**Kernel v2** (the table above is v2). Speed-ups are geometric means over shapes; *graphs* = every path "
                   "replayed from a CUDA graph (no Python/launch overhead); *long* = shapes with >= 131,072 tokens in flight.", "",
                   "| precision mix | v2 vs v1 | vs FP16, graphs | vs FP16, long | best vs FP16 |", "|---|---|---|---|---|"]
            for mix, s in ks["by_mix"].items():
                md.append(f"| {mix} | {x(s.get('geomean_speedup_v2_vs_v1'))} | {x(s.get('geomean_speedup_vs_fp16_sdpa_graph'))} | "
                          f"{x(s.get('geomean_speedup_vs_fp16_sdpa_long'))} | {x(s.get('best_speedup_vs_fp16_sdpa'))} |")
            md.append("")
    if args.kvpress and args.kvpress.exists():
        md += ["## kvpress RULER runs (replication and strong eviction baselines)", "",
               "| run | method | kept | KV bits | query-aware | RULER avg | published |", "|---|---|---|---|---|---|---|"]
        for sub in sorted(p for p in args.kvpress.iterdir() if p.is_dir()):
            pub = PUBLISHED.get(sub.name, {})
            for f in sorted(sub.glob("*.json")):
                if f.name == "meta.json":
                    continue
                r = json.loads(f.read_text())
                ref = pub.get("values", {}).get(r["method"])
                md.append(f"| {sub.name} | {r['press']} | {r['kept_fraction']:.3f} | {r['kv_bits'] or 16} | "
                          f"{'yes' if r['query_aware'] else 'no'} | {r['average']:.1f} | {ref if ref is not None else '—'} |")
            if pub:
                md.append(f"| | *{pub['source']}* | | | | | |")
        md.append("")
    if args.hfq and args.hfq.exists():
        md += ["## Hugging Face quantized cache: end-to-end decode (unpack every step)", "",
               "| model | context | batch | FP16 ms/token | quanto INT4 | quanto INT2 |", "|---|---|---|---|---|---|"]
        for f in sorted(args.hfq.glob("*.jsonl")):
            rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            grid = defaultdict(dict)
            for r in rows:
                grid[(r["model"], r["context"], r["batch"])][r["kind"]] = r.get("tpot_ms") if r.get("status") == "ok" else r.get("status")
            for (model, ctx, b), d in sorted(grid.items()):
                cell = lambda v: f"{v:.1f}" if isinstance(v, (int, float)) else str(v)  # noqa: E731
                md.append(f"| {model.split('/')[-1]} | {ctx} | {b} | {cell(d.get('fp16'))} | {cell(d.get('quanto4'))} | {cell(d.get('quanto2'))} |")
        md.append("")
    (args.out / "phase2_overview.md").write_text("\n".join(md) + "\n")
    print(f"[report] {args.out / 'phase2_overview.md'}")


if __name__ == "__main__":
    main()
