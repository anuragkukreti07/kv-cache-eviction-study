"""Summarise scripts/p4_energy.py output: median over rounds, ratios against FP16, best tokens per joule.

  python scripts/p4_energy_report.py results/p4/energy
writes energy_summary.csv (one row per model/context/batch/format) and energy_summary.md (the tables to read).
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FMT_ORDER = ["fp16_eager", "fp16_graph", "fused_u4_graph", "fused_u3_graph"]


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def main():
    folder = Path(sys.argv[1])
    runs, idles, gpus = defaultdict(list), {}, {}
    status = {}
    for f in sorted(folder.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            short = r["model"].split("/")[-1]
            if r.get("kind") == "idle":
                idles[(short, r["context"])] = r.get("idle_w")
                continue
            key = (short, r["context"], r["batch"], r["format"])
            if r["status"] == "ok":
                runs[key].append(r)
            else:
                status[key] = r["status"]
    for f in sorted(folder.glob("*_gpu.json")):
        g = json.loads(f.read_text())
        gpus[g["model"].split("/")[-1]] = g

    rows = []
    for key in sorted(set(runs) | set(status), key=lambda k: (k[0], k[1], k[2], FMT_ORDER.index(k[3]) if k[3] in FMT_ORDER else 9)):
        model, n, b, fmt = key
        rs = runs.get(key, [])
        jpt = [r.get("j_per_token") for r in rs]
        jm = med(jpt)
        good = [x for x in jpt if x is not None]
        rows.append(dict(model=model, context=n, batch=b, format=fmt, status="ok" if rs else status.get(key),
                         rounds=len(rs), mj_per_token=None if jm is None else jm * 1000,
                         spread_pct=None if len(good) < 2 else 100 * (max(good) - min(good)) / jm,
                         above_idle_mj_per_token=(lambda v: None if v is None else v * 1000)(
                             med([r.get("above_idle_j_per_token") for r in rs])),
                         avg_w=med([r.get("avg_w") for r in rs]), idle_w=idles.get((model, n)),
                         ms_per_step=med([r["ms_per_step"] for r in rs]),
                         tokens_per_s=med([r["tokens_per_s"] for r in rs]),
                         tokens_per_j=med([r.get("tokens_per_j") for r in rs]),
                         cache_gb=None if not rs else rs[0]["cache_bytes"] / 1e9,
                         temp_c=med([r.get("temp_c_after") for r in rs]),
                         sm_clock_mhz=med([r.get("sm_clock_mhz_after") for r in rs]),
                         shared_gpu=any(r.get("shared_gpu") for r in rs)))

    # ratios against the better FP16 (lower energy) at the same model/context/batch
    by = {(r["model"], r["context"], r["batch"], r["format"]): r for r in rows}
    for r in rows:
        fp = [by.get((r["model"], r["context"], r["batch"], f)) for f in ("fp16_eager", "fp16_graph")]
        fp = [x for x in fp if x and x["mj_per_token"] is not None]
        best = min(fp, key=lambda x: x["mj_per_token"]) if fp else None
        r["best_fp16"] = best["format"] if best else None
        r["energy_saving_x"] = (best["mj_per_token"] / r["mj_per_token"]
                                if best and r["mj_per_token"] else None)
        r["speedup_x"] = (r["tokens_per_s"] / best["tokens_per_s"] if best and r["tokens_per_s"] else None)

    cols = list(rows[0]) if rows else []
    with (folder / "energy_summary.csv").open("w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join("" if r[c] is None else (f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c]))
                             for c in cols) + "\n")

    def fmt(v, p=1):
        return "-" if v is None else f"{v:.{p}f}"

    md = ["# Phase 4 add-on: energy per generated token (NVML board energy counter)", ""]
    for m, g in gpus.items():
        md.append(f"- {m}: GPU {g.get('name')}, energy counter {g.get('energy_counter')}, "
                  f"power limit {g.get('power_limit_w')} W")
    shared = [r for r in rows if r["shared_gpu"]]
    md += ["", f"Rows where another process was on the GPU (energy includes it): {len(shared)}", "",
           "mJ/token = median over rounds of board energy / generated tokens. 'vs FP16' = best FP16 (eager or graph) "
           "at the same batch divided by this format (above 1 = less energy). Above idle removes the idle floor.", ""]
    for model in sorted({r["model"] for r in rows}):
        for n in sorted({r["context"] for r in rows if r["model"] == model}):
            md += [f"## {model}, context {n} (idle {fmt(idles.get((model, n)))} W)", "",
                   "| batch | format | mJ/token | above idle | vs FP16 | speed vs FP16 | avg W | tok/s | ms/step | spread % |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            for r in rows:
                if r["model"] != model or r["context"] != n:
                    continue
                if r["status"] != "ok":
                    md.append(f"| {r['batch']} | {r['format']} | {r['status']} | | | | | | | |")
                    continue
                md.append(f"| {r['batch']} | {r['format']} | {fmt(r['mj_per_token'])} | "
                          f"{fmt(r['above_idle_mj_per_token'])} | {fmt(r['energy_saving_x'], 2)} | "
                          f"{fmt(r['speedup_x'], 2)} | {fmt(r['avg_w'], 0)} | {fmt(r['tokens_per_s'], 0)} | "
                          f"{fmt(r['ms_per_step'], 2)} | {fmt(r['spread_pct'], 1)}{' (shared)' if r['shared_gpu'] else ''} |")
            md.append("")
            # best each format can do at this context (its largest working batch)
            md += ["Best tokens per joule at any batch:", ""]
            for f_ in FMT_ORDER:
                cand = [r for r in rows if r["model"] == model and r["context"] == n and r["format"] == f_
                        and r["tokens_per_j"]]
                if cand:
                    b = max(cand, key=lambda r: r["tokens_per_j"])
                    md.append(f"- {f_}: {b['tokens_per_j']:.1f} tokens/J at batch {b['batch']} "
                              f"({b['mj_per_token']:.1f} mJ/token)")
            md.append("")
    (folder / "energy_summary.md").write_text("\n".join(md) + "\n")
    print(f"[energy-report] {len(rows)} rows -> {folder / 'energy_summary.md'}")


if __name__ == "__main__":
    main()
