"""Combine every finished eviction run under results/ into one place: results/combined/.

Reads only the files each run already wrote (measurements.jsonl and report/*.csv). Never pools rows across
models in a calculation; every table keeps a `run` column.

Outputs:
  summary_all.csv            report/summary.csv of every run, with a run column
  matched_all.csv            per-case ratios vs the run's own full-cache reference
  needle_by_depth_all.csv    needle accuracy and needle retention by depth
  needle_answer_types.csv    what the model answered when it missed (wrong number / says not found / other)
  overview.md                needle accuracy and perplexity ratio by policy x budget, per run and context
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def answer_type(row):
    answer = (row.get("answer") or "").strip()
    if row.get("correct"):
        return "correct"
    if re.fullmatch(r"\d+", answer):
        return "wrong number"
    if row.get("contains_code"):
        return "verbose, contains code"
    if re.search(r"not (provided|contain|mention|found|available)|does not|no (information|mention)|cannot|can't", answer, re.I):
        return "says not found"
    return "other text"


def main():
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    out = results / "combined"
    out.mkdir(parents=True, exist_ok=True)
    runs = sorted(p for p in results.iterdir() if (p / "measurements.jsonl").exists())
    tables = defaultdict(list)
    lines = ["# Eviction results overview", ""]
    for run in runs:
        rep = run / "report"
        for name, key in (("summary.csv", "summary_all"), ("matched_comparisons.csv", "matched_all"),
                          ("needle_by_depth.csv", "needle_by_depth_all")):
            if (rep / name).exists():
                tables[key] += [dict(run=run.name, **r) for r in read_csv(rep / name)]
        counts = defaultdict(lambda: defaultdict(int))
        for line in (run / "measurements.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("stage") == "needle" and r.get("status") == "ok":
                counts[(r["method"], r["context"])][answer_type(r)] += 1
        for (method, context), c in sorted(counts.items()):
            tables["needle_answer_types"].append(dict(run=run.name, method=method, context=context, **c))
        # overview: needle accuracy and ppl ratio, policy x budget, per context
        summary = [r for r in tables["summary_all"] if r["run"] == run.name]
        if not summary:
            continue
        lines += [f"## {run.name}", ""]
        for stage, field, title in (("needle", "accuracy", "Needle accuracy (strict)"), ("ppl", "ppl", "Perplexity")):
            rows = [r for r in summary if r["stage"] == stage and r.get(field) not in ("", None)]
            contexts = sorted({int(r["context"]) for r in rows})
            methods = list(dict.fromkeys(r["method"] for r in rows))
            if not rows:
                continue
            lines += [f"**{title}**" + (" (ratio to full cache)" if stage == "ppl" else ""), "",
                      "| method | " + " | ".join(f"{c // 1024}K" for c in contexts) + " |",
                      "|---|" + "---|" * len(contexts)]
            ref = {int(r["context"]): float(r[field]) for r in rows if r["method"].startswith("full_")}
            for m in methods:
                cells = []
                for c in contexts:
                    v = next((float(r[field]) for r in rows if r["method"] == m and int(r["context"]) == c), None)
                    if v is None:
                        cells.append("—")
                    elif stage == "ppl":
                        cells.append(f"{v / ref[c]:.2f}" if ref.get(c) else f"{v:.2f}")
                    else:
                        cells.append(f"{100 * v:.0f}%")
                lines.append(f"| {m} | " + " | ".join(cells) + " |")
            lines.append("")
    for key, rows in tables.items():
        write_csv(out / f"{key}.csv", rows)
    (out / "overview.md").write_text("\n".join(lines) + "\n")
    print(f"[collect] {len(runs)} runs -> {out}")


if __name__ == "__main__":
    main()
