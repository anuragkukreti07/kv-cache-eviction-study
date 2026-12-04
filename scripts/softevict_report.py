"""Charts and tables for run_softevict.py results.

Usage: python scripts/softevict_report.py OUT_DIR RESULT_DIR [RESULT_DIR ...] [--reference EXISTING_GRID_DIR]

(a) fig_a_needle_attention_trace.png   attention to the needle code per prefill chunk / decode step
(b) fig_b_outcomes.png                 correct / made-up / abstain / degenerate per policy and budget
(c) fig_c_depth_heatmaps.png           needle accuracy, depth x budget, per policy
(d) summary.csv / summary.md           accuracy, outcomes, needle storage, PPL ratio and bytes per method
(e) fig_e_matched_memory.png           needle accuracy and PPL vs cache bytes: hard vs soft vs uniform quantization
"""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-3 in their validated adjacent order, neutral gray.
OUTCOMES = [("correct", "Correct", "#2a78d6", None), ("made_up", "Made-up number", "#eb6834", "///"),
            ("abstain", "Abstains", "#1baf7a", None), ("degenerate", "No answer (degenerate)", "#a3a29b", None)]
BLUES = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FAMILIES = [("full", "Full cache"), ("recent", "Recent window"), ("sink_window", "Sink + window"),
            ("h2o_style", "H2O-style"), ("random", "Random"), ("snapkv", "SnapKV"),
            ("quant", "Uniform quant"), ("h2o_win8", "H2O, 8-token windows (hard)"),
            ("soft_h2o", "Soft H2O (rest INT2)"), ("soft_sink_window", "Soft sink+window (rest INT2)")]


def style():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.dpi": 200})


def load(dirs):
    rows = []
    for d in dirs:
        path = Path(d) / "measurements.jsonl"
        if path.exists():
            rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("status") == "ok"]


def family(method):
    if method in ("full_fp16", "full_scored"):
        return "full"
    if method.startswith("quant_"):
        return "quant"
    return re.sub(r"_[rf][0-9.]+$", "", method)


def label(method, ratio):
    if method.startswith("quant_"):
        return method.split("_")[1].upper()
    if method == "full_fp16":
        return "FP16"
    if method == "full_scored":
        return "FP16*"
    prefix = "FP16 " if method.startswith("soft_") else ""
    return f"{prefix}{ratio * 100:g}%"


def mean(values):
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(values) / len(values) if values else None


def summarize(needle, ppl):
    by_method = defaultdict(list)
    for r in needle:
        by_method[r["method"]].append(r)
    ppl_by = defaultdict(dict)
    for r in ppl:
        ppl_by[r["method"]][r["segment"]] = r
    reference = ppl_by.get("full_fp16", {})
    table = []
    for method, rs in by_method.items():
        n = len(rs)
        row = dict(method=method, family=family(method), group=rs[0].get("group"), ratio=rs[0].get("ratio"), n=n,
                   accuracy=sum(r["outcome"] == "correct" for r in rs) / n,
                   accuracy_strict=sum(r["correct"] for r in rs) / n,
                   bytes_ratio=mean([r.get("bytes_ratio") for r in rs]),
                   ttft_ms=mean([r.get("ttft_ms") for r in rs]), tpot_ms=mean([r.get("tpot_ms") for r in rs]))
        for key, *_ in OUTCOMES:
            row[key] = sum(r["outcome"] == key for r in rs) / n
        for status in ("kept_fp16", "kept_quantized", "partially_deleted", "deleted"):
            hit = [r for r in rs if r["needle_status"] == status]
            row[f"needle_{status}"] = len(hit) / n
            row[f"acc_if_{status}"] = (sum(r["outcome"] == "correct" for r in hit) / len(hit)) if hit else None
        misses = [r for r in rs if r["outcome"] != "correct"]
        row["miss_made_up_share"] = (sum(r["outcome"] == "made_up" for r in misses) / len(misses)) if misses else None
        segments = ppl_by.get(method, {})
        shared = sorted(set(segments) & set(reference))
        if shared:
            row["ppl"] = mean([segments[s]["ppl"] for s in shared])
            row["ppl_ratio"] = mean([segments[s]["ppl"] / reference[s]["ppl"] for s in shared])
        table.append(row)
    for method, segments in ppl_by.items():   # PPL-only rows (no needle run)
        if method not in by_method:
            shared = sorted(set(segments) & set(reference))
            table.append(dict(method=method, family=family(method), ratio=next(iter(segments.values())).get("ratio"),
                              ppl=mean([segments[s]["ppl"] for s in shared]) if shared else None,
                              ppl_ratio=mean([segments[s]["ppl"] / reference[s]["ppl"] for s in shared]) if shared else None,
                              bytes_ratio=mean([s.get("bytes_ratio") for s in segments.values()])))
    order = {f: i for i, (f, _) in enumerate(FAMILIES)}
    table.sort(key=lambda r: (order.get(r["family"], 99), -(r.get("ratio") or 2) if r["family"] != "quant"
                              else -int(re.sub(r"\D", "", r["method"]))))
    return table


def write_tables(table, out):
    columns = ["method", "family", "ratio", "bytes_ratio", "n", "accuracy", "accuracy_strict", "made_up", "abstain",
               "degenerate", "miss_made_up_share", "needle_kept_fp16", "needle_kept_quantized",
               "needle_partially_deleted", "needle_deleted", "acc_if_kept_fp16", "acc_if_kept_quantized",
               "acc_if_deleted", "ppl", "ppl_ratio", "ttft_ms", "tpot_ms"]

    def fmt(v, digits=3):
        if v is None:
            return ""
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)

    lines = [",".join(columns)] + [",".join(fmt(r.get(c)) for c in columns) for r in table]
    (out / "summary.csv").write_text("\n".join(lines) + "\n")

    def pct(v):
        return "" if v is None else f"{100 * v:.0f}%"
    md = ["| Method | Bytes vs FP16 | Needle acc. | Made-up | Abstain | Degenerate | Needle kept FP16 / INT / deleted | PPL ratio |",
          "|---|---|---|---|---|---|---|---|"]
    for r in table:
        kept = "" if "needle_kept_fp16" not in r else (
            f"{pct(r['needle_kept_fp16'])} / {pct(r['needle_kept_quantized'])} / "
            f"{pct(r['needle_deleted'] + r['needle_partially_deleted'])}")
        md.append(f"| {r['method']} | {pct(r.get('bytes_ratio'))} | {pct(r.get('accuracy'))} | {pct(r.get('made_up'))} | "
                  f"{pct(r.get('abstain'))} | {pct(r.get('degenerate'))} | {kept} | "
                  f"{'' if r.get('ppl_ratio') is None else format(r['ppl_ratio'], '.3f')} |")
    (out / "summary.md").write_text("\n".join(md) + "\n")


def fig_trace(trace, out):
    if not trace:
        return
    depths = sorted({r["depth"] for r in trace})
    layers = len(trace[0]["steps"][0]["mass"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    ax = axes[0]
    for color, depth in zip(BLUES, depths):
        rs = [r for r in trace if r["depth"] == depth]
        steps = len(rs[0]["steps"])
        y = [mean([mean(r["steps"][i]["mass"]) for r in rs]) for i in range(steps)]
        x = np.arange(steps)
        ax.plot(x, [np.nan if v is None else v for v in y], color=color, lw=2, marker="o", ms=3,
                label=f"needle at {depth:.0%}")
    prefill = trace[0]["prompt_len"] // trace[0]["prefill_chunk"] + bool(trace[0]["prompt_len"] % trace[0]["prefill_chunk"])
    ax.axvspan(prefill - 0.5, len(trace[0]["steps"]) - 0.5, color=GRID, alpha=0.6, lw=0)
    ax.axvline(prefill - 1, color=MUTED, lw=1, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel(f"Forward step (prefill chunks of {trace[0]['prefill_chunk']} tokens, then decode steps)")
    ax.set_ylabel("Attention on the code tokens\n(mean over heads, queries, layers)")
    ax.set_title("Full cache: attention reaching the needle per step", loc="left", color=INK)
    ax.annotate("last chunk\n(holds the question)", xy=(prefill - 1, 0.98), xycoords=("data", "axes fraction"),
                ha="right", va="top", fontsize=8, color=MUTED)
    ax.annotate("decode", xy=(prefill + 0.2, 0.98), xycoords=("data", "axes fraction"), va="top", fontsize=8, color=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=3)

    ax = axes[1]
    phases = []
    for r in trace:
        needle_chunk = r["needle_start"] // r["prefill_chunk"]
        later = [s for i, s in enumerate(r["steps"][:prefill - 1]) if i > needle_chunk]
        phases.append(dict(filler=[mean([s["mass"][l] for s in later]) for l in range(layers)] if later else None,
                           question=r["steps"][prefill - 1]["question_mass"],
                           decode=[mean([s["mass"][l] for s in r["steps"][prefill:]]) for l in range(layers)]))
    for key, name, color in (("filler", "filler chunks after the needle", BLUES[0]),
                             ("question", "question tokens", BLUES[2]), ("decode", "decode (answer) steps", BLUES[4])):
        curves = [p[key] for p in phases if p[key] is not None]
        if curves:
            ax.plot(range(layers), [mean([c[l] for c in curves]) for l in range(layers)], color=color, lw=2, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Attention on the code tokens")
    ax.set_title("Who looks at the needle, by layer", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16))

    ax = axes[2]
    for color, depth in zip(BLUES, depths):
        rs = [r for r in trace if r["depth"] == depth]
        steps = prefill
        y = [mean([np.median([v for v in r["steps"][i]["score_rank"] if v is not None])
                   if any(v is not None for v in r["steps"][i]["score_rank"]) else None for r in rs]) for i in range(steps)]
        ax.plot(range(steps), [np.nan if v is None else 100 * v for v in y], color=color, lw=2, marker="o", ms=3,
                label=f"{depth:.0%}")
    ax.set_ylim(100, 0)
    ax.set_xlabel("Prefill chunk")
    ax.set_ylabel("% of tokens with more cumulative\nattention than the code (median layer)")
    ax.set_title("Where H2O-style scoring ranks the needle", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_a_needle_attention_trace.png", bbox_inches="tight")
    plt.close(fig)


def panels(table):
    present = {r["family"] for r in table if "accuracy" in r}
    return [(f, name) for f, name in FAMILIES if f in present]


def fig_outcomes(table, out):
    fams = panels(table)
    if not fams:
        return
    cols = 5
    rows = math.ceil(len(fams) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.2 * rows), sharey=True, squeeze=False)
    for ax in axes.flat[len(fams):]:
        ax.axis("off")
    for ax, (fam, name) in zip(axes.flat, fams):
        rs = [r for r in table if r["family"] == fam and "accuracy" in r]
        x = np.arange(len(rs))
        bottom = np.zeros(len(rs))
        for key, legend, color, hatch in OUTCOMES:
            values = np.array([100 * r[key] for r in rs])
            ax.bar(x, values, bottom=bottom, color=color, width=0.68, edgecolor="#fcfcfb", linewidth=1,
                   hatch=hatch, label=legend)
            bottom += values
        ax.set_xticks(x, [f"{label(r['method'], r['ratio'])}\n{100 * r['bytes_ratio']:.0f}% B" if r.get("bytes_ratio")
                          else label(r["method"], r["ratio"]) for r in rs], fontsize=7)
        ax.set_title(name, loc="left", color=INK, fontsize=9)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 100)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of needle prompts")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, "Tick: retention budget (soft: FP16 share; the rest is INT2) / logical cache bytes vs FP16. "
             "FP16* = full cache through the explicit-softmax backend.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(out / "fig_b_outcomes.png")
    plt.close(fig)


def fig_heatmaps(needle, table, out):
    fams = panels(table)
    if not fams:
        return
    depths = sorted({r["depth"] for r in needle})
    cols = 5
    rows = math.ceil(len(fams) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.0 * rows), squeeze=False, layout="constrained")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
    for ax in axes.flat[len(fams):]:
        ax.axis("off")
    image = None
    for ax, (fam, name) in zip(axes.flat, fams):
        methods = [r for r in table if r["family"] == fam and "accuracy" in r]
        grid = np.full((len(depths), len(methods)), np.nan)
        for j, m in enumerate(methods):
            for i, d in enumerate(depths):
                hit = [r for r in needle if r["method"] == m["method"] and r["depth"] == d]
                if hit:
                    grid[i, j] = 100 * sum(r["outcome"] == "correct" for r in hit) / len(hit)
        image = ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(len(depths)):
            for j in range(len(methods)):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=7,
                            color="#fcfcfb" if grid[i, j] > 55 else INK)
        ax.set_xticks(range(len(methods)), [label(m["method"], m["ratio"]).removeprefix("FP16 ")
                                            if m["method"].startswith("soft_") else label(m["method"], m["ratio"])
                                            for m in methods], fontsize=7)
        ax.set_yticks(range(len(depths)), [f"{d:.0%}" for d in depths], fontsize=7)
        ax.grid(False)
        ax.set_title(name, loc="left", color=INK, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Needle depth")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.6, label="Needle accuracy (%)")
    fig.get_layout_engine().set(w_pad=0.08, wspace=0.06)
    fig.text(0, -0.02, "Columns: retention budget. Soft panels: share of the cache kept in FP16 (the rest INT2). "
             "Cells: % correct over 60 prompts per depth.", fontsize=7, color=MUTED)
    fig.savefig(out / "fig_c_depth_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


def fig_matched(table, out):
    """Needle accuracy and PPL ratio against logical cache bytes: hard vs soft vs uniform quantization."""
    series = [("hard", "Hard eviction", "#2a78d6", "o"), ("soft", "Soft eviction (rest INT2)", "#eb6834", "s"),
              ("quant", "Uniform INT8/4/2", "#1baf7a", "^")]
    pairs = [("h2o_style", "soft_h2o", "H2O-style"), ("sink_window", "soft_sink_window", "Sink + window")]
    if not any(r["family"] == "soft_h2o" for r in table):
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, layout="constrained")
    for col, (hard, soft, name) in enumerate(pairs):
        members = dict(hard=[r for r in table if r["family"] == hard], soft=[r for r in table if r["family"] == soft],
                       quant=[r for r in table if r["family"] == "quant"])
        for row, (metric, ylabel) in enumerate((("accuracy", "Needle accuracy (%)"),
                                                ("ppl_ratio", "Perplexity / full-cache perplexity"))):
            ax = axes[row, col]
            for key, legend, color, marker in series:
                points = sorted((100 * r["bytes_ratio"], r.get(metric)) for r in members[key]
                                if r.get("bytes_ratio") is not None and r.get(metric) is not None)
                if not points:
                    continue
                xs, ys = zip(*points)
                ys = [100 * y for y in ys] if metric == "accuracy" else ys
                ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=7, label=legend,
                        markeredgecolor="#fcfcfb", markeredgewidth=1.5)
            if metric == "accuracy":
                ax.set_ylim(0, 105)
                ax.set_title(f"{name}: needle accuracy vs memory", loc="left", color=INK)
            else:
                ax.set_yscale("log")
                plain = matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}")
                ax.yaxis.set_major_formatter(plain)
                ax.yaxis.set_minor_formatter(plain)
                ax.set_title(f"{name}: perplexity vs memory", loc="left", color=INK)
                ax.set_xlabel("KV cache bytes (% of FP16 full cache)")
            ax.set_ylabel(ylabel)
            ax.set_xlim(0, 60)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, frameon=False, loc="outside upper center")
    fig.savefig(out / "fig_e_matched_memory.png", bbox_inches="tight")
    plt.close(fig)


def miss_crosstab(needle, out):
    """For every miss: where the code tokens were at the end of prefill x what the model answered."""
    counts = defaultdict(lambda: defaultdict(int))
    for r in needle:
        if r["outcome"] != "correct":
            counts[r["method"]][(r["needle_status"], r["outcome"])] += 1
    keys = sorted({k for c in counts.values() for k in c})
    lines = ["method," + ",".join(f"{s}|{o}" for s, o in keys)]
    for method in sorted(counts):
        lines.append(method + "," + ",".join(str(counts[method].get(k, 0)) for k in keys))
    (out / "miss_status_by_outcome.csv").write_text("\n".join(lines) + "\n")


def check_prompts(needle, reference_dir, out):
    path = Path(reference_dir) / "measurements.jsonl"
    reference = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("stage") == "needle" and r.get("prompt_sha"):
            reference[(r["context"], r["depth"], r["sample"])] = r["prompt_sha"]
    checked = mismatched = 0
    for r in needle:
        key = (r["context"], r["depth"], r["sample"])
        if key in reference:
            checked += 1
            mismatched += reference[key] != r["prompt_sha"]
    (out / "prompt_check.json").write_text(json.dumps(dict(checked=checked, mismatched=mismatched), indent=2))
    return checked, mismatched


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("results", nargs="+")
    ap.add_argument("--reference", help="existing grid directory, to confirm prompts are byte-identical")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    rows = load(args.results)
    trace = [r for r in rows if r["stage"] == "trace"]
    needle = [r for r in rows if r["stage"] == "needle"]
    ppl = [r for r in rows if r["stage"] == "ppl"]
    table = summarize(needle, ppl)
    write_tables(table, args.out)
    miss_crosstab(needle, args.out)
    fig_trace(trace, args.out)
    fig_outcomes(table, args.out)
    fig_heatmaps(needle, table, args.out)
    fig_matched(table, args.out)
    if args.reference:
        print("prompt check (checked, mismatched):", check_prompts(needle, args.reference, args.out))
    print(f"{len(trace)} trace, {len(needle)} needle, {len(ppl)} ppl rows -> {args.out}")


if __name__ == "__main__":
    main()
