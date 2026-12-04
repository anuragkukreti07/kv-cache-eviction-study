"""KIVI-style control table: recency-only INT2 residual caches vs attention-ranked soft eviction.

Usage: python scripts/kivi_control_report.py OUT_DIR RESULT_DIR [RESULT_DIR ...]
Reads measurements.jsonl from every RESULT_DIR (the full_fp16 perplexity reference must be among them)
and writes kivi_control.md / kivi_control.csv to OUT_DIR.

Intervals (95%): Wilson for proportions; Student t over the perplexity windows for PPL ratios.
Paired differences use the same prompts (bootstrap over prompts, 10,000 resamples, seed 0) and the
same PPL windows (t over per-window differences of the ratio).
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

METHODS = ["kivi_res_f0.05", "soft_h2o_f0.05", "kivi_res_f0.1", "soft_h2o_f0.1", "soft_sink_window_f0.1",
           "soft_random_f0.1", "kivi_res128", "quant_int2"]
PAIRS = [("soft_h2o_f0.05", "kivi_res_f0.05"), ("soft_h2o_f0.1", "kivi_res_f0.1"),
         ("soft_h2o_f0.1", "soft_random_f0.1"), ("soft_random_f0.1", "kivi_res_f0.1")]
Z = 1.959964
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def wilson(k, n):
    if not n:
        return (math.nan, math.nan, math.nan)
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return p, max(0.0, centre - half), min(1.0, centre + half)


def t_interval(values):
    values = np.asarray(values, dtype=float)
    m = float(values.mean())
    if len(values) < 2:
        return m, math.nan, math.nan
    half = T975.get(len(values) - 1, 1.96) * float(values.std(ddof=1)) / math.sqrt(len(values))
    return m, m - half, m + half


def load(dirs):
    needle, ppl = {}, {}
    for d in dirs:
        for line in (Path(d) / "measurements.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("status") != "ok":
                continue
            if r["stage"] == "needle":
                needle.setdefault(r["method"], {})[(r["depth"], r["sample"])] = r
            elif r["stage"] == "ppl":
                ppl.setdefault(r["method"], {})[r["segment"]] = r["ppl"]
    return needle, ppl


def ppl_ratios(ppl, method):
    reference, rows = ppl.get("full_fp16", {}), ppl.get(method, {})
    return [rows[s] / reference[s] for s in sorted(set(rows) & set(reference))]


def pct(p, lo=None, hi=None):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    return f"{100 * p:.1f}%" if lo is None else f"{100 * p:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def main():
    out, dirs = Path(sys.argv[1]), sys.argv[2:]
    out.mkdir(parents=True, exist_ok=True)
    needle, ppl = load(dirs)
    depths = sorted({k[0] for rows in needle.values() for k in rows})
    keys = sorted(set.intersection(*(set(needle[m]) for m in METHODS if m in needle)))
    prompts = {needle[m][k]["prompt_sha"] for m in METHODS if m in needle for k in keys}
    if len(prompts) != len(keys):
        raise SystemExit("Methods were not run on identical prompts")
    table = []
    for m in METHODS:
        if m not in needle:
            continue
        rs = [needle[m][k] for k in keys]
        n = len(rs)
        row = dict(method=m, n=n, bytes_ratio=float(np.mean([r["bytes_ratio"] for r in rs])),
                   fp16_tokens=float(np.mean([r["prefill_cache"]["fp16_tokens_mean"] for r in rs])))
        for name, hits in (("lenient", [r["outcome"] == "correct" for r in rs]), ("strict", [r["correct"] for r in rs]),
                           ("made_up", [r["outcome"] == "made_up" for r in rs]),
                           ("abstain", [r["outcome"] == "abstain" for r in rs]),
                           ("degenerate", [r["outcome"] == "degenerate" for r in rs])):
            row[name] = wilson(sum(hits), n)
        for d in depths:
            hits = [needle[m][k]["outcome"] == "correct" for k in keys if k[0] == d]
            row[f"depth_{d:g}"] = wilson(sum(hits), len(hits))
        ratios = ppl_ratios(ppl, m)
        row["ppl_ratio"] = t_interval(ratios) if ratios else (math.nan,) * 3
        row["ppl_windows"] = len(ratios)
        table.append(row)

    rng = np.random.default_rng(0)
    pairs = []
    for a, b in PAIRS:
        if a not in needle or b not in needle:
            continue
        x = np.array([needle[a][k]["outcome"] == "correct" for k in keys], float)
        y = np.array([needle[b][k]["outcome"] == "correct" for k in keys], float)
        boot = rng.integers(0, len(keys), (10000, len(keys)))
        diffs = (x[boot] - y[boot]).mean(1)
        only_a, only_b = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        ra, rb = dict(enumerate(ppl_ratios(ppl, a))), dict(enumerate(ppl_ratios(ppl, b)))
        dppl = t_interval([ra[i] - rb[i] for i in sorted(set(ra) & set(rb))]) if ra and rb else (math.nan,) * 3
        pairs.append(dict(a=a, b=b, acc_diff=(float((x - y).mean()), *np.percentile(diffs, [2.5, 97.5])),
                          only_a=only_a, only_b=only_b, ppl_diff=dppl))

    columns = ["method", "n", "bytes_ratio", "fp16_tokens", "lenient", "strict", "made_up", "abstain", "degenerate"] + \
              [f"depth_{d:g}" for d in depths] + ["ppl_ratio", "ppl_windows"]
    with open(out / "kivi_control.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([c + s if isinstance(table[0][c], tuple) else c for c in columns
                    for s in (("", "_lo", "_hi") if isinstance(table[0][c], tuple) else ("",))])
        for r in table:
            w.writerow([v for c in columns for v in (r[c] if isinstance(r[c], tuple) else (r[c],))])

    lines = [f"KIVI-style control, Qwen2.5-3B-Instruct, 4K needle prompts (n = {len(keys)}: "
             f"{len(depths)} depths x {len(keys) // len(depths)} samples), 95% intervals in brackets.", "",
             "| Method | Bytes | FP16 tok/layer | Needle acc. (lenient) | Strict | Made-up | Abstain | PPL ratio |",
             "|---|---|---|---|---|---|---|---|"]
    for r in table:
        p = r["ppl_ratio"]
        lines.append(f"| {r['method']} | {100 * r['bytes_ratio']:.1f}% | {r['fp16_tokens']:.0f} | {pct(*r['lenient'])} | "
                     f"{pct(*r['strict'])} | {pct(*r['made_up'])} | {pct(*r['abstain'])} | "
                     f"{p[0]:.3f} [{p[1]:.3f}, {p[2]:.3f}] |")
    lines += ["", "Lenient needle accuracy by depth (60 prompts each):", "",
              "| Method | " + " | ".join(f"{d:.0%}" for d in depths) + " |", "|---|" + "---|" * len(depths)]
    for r in table:
        lines.append(f"| {r['method']} | " + " | ".join(pct(*r[f'depth_{d:g}']) for d in depths) + " |")
    lines += ["", "Paired differences (A minus B, same prompts / same PPL windows):", "",
              "| A | B | Accuracy diff | Only A correct | Only B correct | PPL-ratio diff |", "|---|---|---|---|---|---|"]
    for p in pairs:
        d, q = p["acc_diff"], p["ppl_diff"]
        lines.append(f"| {p['a']} | {p['b']} | {100 * d[0]:+.1f} pts [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}] | "
                     f"{p['only_a']} | {p['only_b']} | {q[0]:+.4f} [{q[1]:+.4f}, {q[2]:+.4f}] |")
    lines += ["", "PPL intervals are t intervals over only 4 wikitext windows, so they are wide."]
    (out / "kivi_control.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
