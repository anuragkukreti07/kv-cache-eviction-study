"""End-to-end CPU run of the phase 2 stages (needle, ppl, followup, ruler) with uniform and tiered caches."""
import json
import sys
from pathlib import Path

import pytest
import yaml

from test_runner_cpu import ROOT, TINY, cpu_cuda, run  # noqa: F401  (fixture re-export)


def config(tmp_path):
    cfg = dict(run_name="p2_cpu", model=str(TINY), revision=None, fallback_models=[], dtype="float16",
               attn="sdpa", attn_patch=False, vram_fraction=None, device="cuda", seed=0, model_check=False,
               text_file=str(ROOT / "tests" / "tiny_text.json"), context_priority=[512],
               sweep=dict(contexts=[256], batches=[1], decode_tokens=4, trials=1),
               needle=dict(contexts=[512], depths=[0.0, 1.0], samples=2, max_new_tokens=4),
               ppl=dict(lengths=[256], segments=1, chunk=64, bos=True),
               followup=dict(contexts=[512], pairs=[[0.2, 0.7]], samples=2, max_new_tokens=4,
                             methods=["full_fp16", "snapkv_style_r0.25", "u2", "t16_10_i2_cap"]),
               ruler=dict(lengths=[512], per_task=2, methods=["full_fp16", "u4", "t16_10_i2_cap", "h2o_style_r0.25"]),
               eviction=dict(policies=["sink_window", "h2o", "snapkv"], ratios=[0.25], sink_tokens=4,
                             prefill_chunk=64, snapkv_window=8, snapkv_kernel=3),
               phase2=dict(page=32, residual=16, methods=[
                   dict(name="u4", policy="uniform", bits=4, nominal_bytes=0.3125),
                   dict(name="u2", policy="uniform", bits=2, nominal_bytes=0.1875),
                   dict(name="t16_10_4_30_i2", policy="tiered", tiers=[[16, 0.1], [4, 0.3]], low_bits=2),
                   dict(name="t16_10_i2_cap", policy="tiered", tiers=[[16, 0.1]], low_bits=2, cap=0.25),
                   dict(name="t_knorm", policy="tiered", tiers=[[16, 0.1]], low_bits=2, signal="knorm")]))
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.skipif(not TINY.exists(), reason="run tests/make_tiny_model.py first")
def test_phase2_stages(tmp_path, monkeypatch, cpu_cuda):  # noqa: F811
    from kvstudy.workloads import ruler
    filler = " ".join(["The grass is green and the sky is blue."] * 30)

    def fake_rows(length, per_task, seed=0, cache_dir=None):
        return [dict(task=t, sample=i, context=filler + f" The magic number is {i}7. " + filler,
                     question=" What is the magic number?", answer_prefix=" Answer:", answer=[f"{i}7"],
                     max_new_tokens=4) for t in ("niah_single_1", "qa_1") for i in range(per_task)]
    monkeypatch.setattr(ruler, "load_rows", fake_rows)
    cfg, out = config(tmp_path), tmp_path / "out"
    run(monkeypatch, ["--config", str(cfg), "--output", str(out), "--minutes", "30",
                      "--stages", "needle", "ppl", "followup", "ruler"])
    rows = [json.loads(line) for line in (out / "measurements.jsonl").read_text().splitlines()]
    assert all(r["status"] == "ok" for r in rows), [(r["method"], r.get("error")) for r in rows if r["status"] != "ok"][:3]
    stages = {r["stage"] for r in rows}
    assert stages == {"needle", "ppl", "followup", "ruler"}
    needle_methods = {r["method"] for r in rows if r["stage"] == "needle"}
    assert len(needle_methods) == 1 + 3 + 5
    tiered = [r for r in rows if r["stage"] == "needle" and r["method"] == "t16_10_4_30_i2"]
    assert tiered and all(r["prefill_cache"]["bytes_ratio"] < 1 for r in tiered)
    assert all(abs(sum(r["probe_bits"].values()) - 1) < 1e-9 for r in tiered)
    capped = [r for r in rows if r["method"] == "t16_10_i2_cap" and r["stage"] == "needle"]
    assert all(r["prefill_cache"]["bytes_ratio"] <= 0.25 + 1e-6 for r in capped)
    fu = [r for r in rows if r["stage"] == "followup"]
    assert {r["method"] for r in fu} == {"full_fp16", "snapkv_style_r0.25", "u2", "t16_10_i2_cap"}
    assert all("answer_2" in r and "correct_2" in r for r in fu)
    ru = [r for r in rows if r["stage"] == "ruler"]
    assert len(ru) == 4 * 2 * 2 and all(0 <= r["score"] <= 100 for r in ru)
    assert json.loads((out / "completion.json").read_text())["complete"]
    sys.path.insert(0, str(ROOT / "scripts"))
    import phase2_report
    phase2_report.main([str(out), "--out", str(tmp_path / "rep")])
    assert (tmp_path / "rep" / "phase2_overview.md").exists()


@pytest.mark.skipif(not TINY.exists(), reason="run tests/make_tiny_model.py first")
def test_phase2b_methods_end_to_end(tmp_path, monkeypatch, cpu_cuda):  # noqa: F811
    """Question-aware tiers, per-head deletion and select-then-quantize through the real runner and report."""
    from kvstudy.workloads import ruler
    filler = " ".join(["The grass is green and the sky is blue."] * 30)

    def fake_rows(length, per_task, seed=0, cache_dir=None):
        return [dict(task=t, sample=i, context=filler + f" The magic number is {i}7. " + filler,
                     question=" What is the magic number?", answer_prefix=" Answer:", answer=[f"{i}7"],
                     max_new_tokens=4) for t in ("niah_single_1", "qa_1") for i in range(per_task)]
    monkeypatch.setattr(ruler, "load_rows", fake_rows)
    cfg = yaml.safe_load(config(tmp_path).read_text())
    new = ["q4_50_i2", "q16_5_i2_cap", "u2_cap_qa", "sq50_i3", "sq66_i2"]
    cfg["eviction"]["ratios"] = [0.25, 0.125]
    cfg["phase2"]["methods"] = [
        dict(name="u3", policy="uniform", bits=3, nominal_bytes=0.25),
        dict(name="q4_50_i2", policy="tiered", tiers=[[4, 0.5]], low_bits=2, signal="snapkv"),
        dict(name="q16_5_i2_cap", policy="tiered", tiers=[[16, 0.05]], low_bits=2, cap=0.2, signal="snapkv"),
        dict(name="u2_cap_qa", policy="uniform", bits=2, cap=0.2, signal="snapkv"),
        dict(name="sq50_i3", policy="snapkv", keep=0.5, bits=3, nominal_bytes=0.125),
        dict(name="sq66_i2", policy="snapkv", keep=0.66, bits=2, nominal_bytes=0.124)]
    cfg["followup"]["methods"] = ["full_fp16", "sq50_i3", "q16_5_i2_cap"]
    cfg["ruler"]["methods"] = ["full_fp16", "u3", "snapkv_style_r0.125"] + new
    cfg["needle"]["methods"] = ["full_fp16"] + new
    path = tmp_path / "cfg2b.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out2b"
    run(monkeypatch, ["--config", str(path), "--output", str(out), "--minutes", "30",
                      "--stages", "needle", "followup", "ruler"])
    rows = [json.loads(line) for line in (out / "measurements.jsonl").read_text().splitlines()]
    assert all(r["status"] == "ok" for r in rows), [(r["method"], r.get("error")) for r in rows if r["status"] != "ok"][:3]
    by = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    for m in ("sq50_i3", "sq66_i2"):
        for r in by[m]:
            if r["stage"] in ("needle", "ruler"):
                assert r["prefill_cache"]["algorithm_label"] == "snapkv_quant"
                assert 0.05 < r["prefill_cache"]["bytes_ratio"] < 0.3
    for r in by["q16_5_i2_cap"]:
        if r["stage"] == "needle":
            assert r["prefill_cache"]["deleted_pages"] > 0
            assert abs(sum(r["probe_bits"].values()) - 1) < 1e-9
    sys.path.insert(0, str(ROOT / "scripts"))
    import phase2_report
    rep = tmp_path / "rep"
    phase2_report.main([str(out), "--out", str(rep)])
    md = (rep / "phase2_overview.md").read_text()
    assert "hybrid" in md and "tiered_qa" in md
    fams = {r["method"]: r["family"] for r in phase2_report.summarize(out)[0]}
    assert fams["sq50_i3"] == "hybrid" and fams["u2_cap_qa"] == "hybrid" and fams["q4_50_i2"] == "tiered_qa"
