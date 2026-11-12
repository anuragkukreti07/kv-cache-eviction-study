"""End-to-end CPU run of scripts/run_eviction.py with a tiny random model and CUDA calls stubbed out.

Checks plumbing only (all 7 methods run, priority order, --max-round deferral, resume, report), not numbers.
Needs tests/tiny_llama from tests/make_tiny_model.py.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "tests" / "tiny_llama"


@pytest.fixture
def cpu_cuda(monkeypatch):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import kvstudy.modelio as modelio
    import kvstudy.eviction_generation as eg

    def fake_load(cfg):
        tok = AutoTokenizer.from_pretrained(TINY)
        model = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32, attn_implementation="sdpa").eval()
        cfg["_revision"] = "0" * 40
        return model, tok, "tiny-llama", torch.device("cpu")

    monkeypatch.setattr(modelio, "load_model", fake_load)
    monkeypatch.setattr(eg, "_validate", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: SimpleNamespace(name="cpu-test", total_memory=0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (0, 0))


def config(tmp_path):
    cfg = dict(run_name="cpu_runner", model=str(TINY), revision=None, fallback_models=[], dtype="float16",
               attn="sdpa", attn_patch=False, vram_fraction=None, device="cuda", seed=0, model_check=False,
               text_file=str(ROOT / "tests" / "tiny_text.json"), context_priority=[512, 256],
               sweep=dict(contexts=[256], batches=[1, 2], decode_tokens=4, trials=1),
               needle=dict(contexts=[256, 512], depths=[0.0, 1.0], samples=2, max_new_tokens=4),
               ppl=dict(lengths=[256], segments=2, chunk=64, bos=True),
               eviction=dict(policies=["recent", "sink_window", "h2o", "random", "knorm", "snapkv"],
                             ratios=[0.5, 0.1], sink_tokens=4, prefill_chunk=64, snapkv_window=8, snapkv_kernel=3))
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def run(monkeypatch, args):
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_eviction
    monkeypatch.setattr(sys, "argv", ["run_eviction.py"] + args)
    try:
        run_eviction.main()
    except SystemExit as e:
        assert not e.code, f"runner exited with {e.code}"


@pytest.mark.skipif(not TINY.exists(), reason="run tests/make_tiny_model.py first")
def test_runner_end_to_end(tmp_path, monkeypatch, cpu_cuda):
    cfg, out = config(tmp_path), tmp_path / "out"
    run(monkeypatch, ["--config", str(cfg), "--output", str(out), "--minutes", "30", "--max-round", "1"])
    rows = [json.loads(line) for line in (out / "measurements.jsonl").read_text().splitlines()]
    methods = {r["method"] for r in rows}
    assert len(methods) == 13                        # full + 6 policies x 2 budgets
    assert all(r["status"] == "ok" for r in rows), [r.get("error") for r in rows if r["status"] != "ok"][:3]
    assert {r.get("sample") for r in rows if r["stage"] == "needle"} == {0}      # round 0 only
    assert rows[0]["stage"] == "needle" and rows[0]["context"] == 512           # priority context first
    assert not json.loads((out / "completion.json").read_text())["complete"]
    first = len(rows)
    run(monkeypatch, ["--config", str(cfg), "--output", str(out), "--minutes", "30"])
    rows = [json.loads(line) for line in (out / "measurements.jsonl").read_text().splitlines()]
    assert len(rows) > first and len({r["key"] for r in rows}) == len(rows)    # resumed, no duplicates
    done = json.loads((out / "completion.json").read_text())
    assert done["complete"] and done["unexpected_errors"] == 0
    snap = [r for r in rows if r["stage"] == "needle" and r["method"].startswith("snapkv_style")]
    assert snap and all(r["cache"]["algorithm_label"] == "snapkv_style" for r in snap)
    assert (out / "report" / "report.md").exists()


@pytest.mark.skipif(not TINY.exists(), reason="run tests/make_tiny_model.py first")
@pytest.mark.parametrize("method", ["baseline", "full_fp16", "snapkv_style_r0.5", "h2o_style_r0.1"])
@pytest.mark.parametrize("mode", ["torch", "nsight"])
def test_profile_decode_cpu(tmp_path, monkeypatch, cpu_cuda, method, mode):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "cpu-test")
    import kvstudy.modelio as modelio
    real = getattr(modelio.greedy_generate, "__globals__", {}).get("real")   # undo test_oom_and_budget's global fake
    if real is not None:
        monkeypatch.setattr(modelio, "greedy_generate", real)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda.profiler, "start", lambda: None)
    monkeypatch.setattr(torch.cuda.profiler, "stop", lambda: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda *a: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda *a: None)
    sys.path.insert(0, str(ROOT / "scripts"))
    import profile_decode
    args = ["--config", str(config(tmp_path)), "--method", method, "--context", "256", "--batch", "2",
            "--decode", "3", "--out", str(tmp_path / "prof")] + (["--torch-profiler"] if mode == "torch" else [])
    monkeypatch.setattr(sys, "argv", ["profile_decode.py"] + args)
    profile_decode.main()
    tag = f"{method}_ctx256_b2"
    name = "_torch_summary.json" if mode == "torch" else "_nsight_run.json"
    info = json.loads((tmp_path / "prof" / "cpu_runner" / (tag + name)).read_text())
    assert info["method"] == method and info["tpot_ms" if mode == "nsight" else "tpot_ms_profiled"] is not None
