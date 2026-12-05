"""Phase 2c: query-agnostic compression point and probe prompts."""
import json
import sys

import pytest
import torch
import yaml

from kvstudy.eviction import EvictionSpec
from kvstudy.eviction_generation import evicting_generate
from kvstudy.workloads import ruler
from test_runner_cpu import ROOT, TINY, cpu_cuda, run  # noqa: F401

ROW_BASE = dict(task="niah_single_1", sample=0, context="The sky is blue. The magic number is 47. " * 6,
           question=" What is the magic number?", answer_prefix=" Answer:", answer=["47"], max_new_tokens=4)


TRIM = ("{% for m in messages %}<|user|>{{ m['content'] | trim }}<|end|>{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}")


@pytest.mark.skipif(not TINY.exists(), reason="run tests/make_tiny_model.py first")
@pytest.mark.parametrize("mode", ["agnostic", "probe"])
@pytest.mark.parametrize("trim", [False, True])
@pytest.mark.parametrize("question", [" What is the magic number?", "\n\nQuestion: What is the magic number?\n"])
def test_prompt_split_marks_the_first_question_token(mode, trim, question):
    """Also with a template that trims the message, as Llama 3's does (the phase-2c first-attempt failure)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TINY)
    if trim:
        tok.chat_template = TRIM
    ROW = dict(ROW_BASE, question=question)
    ids, split = ruler.prompt_split(tok, ROW, None, mode)
    head, tail = tok.decode(ids[:split]), tok.decode(ids[split:])
    assert "What is the magic number?" in tail and "magic number?" not in head
    assert ("keep in mind" in head) == (mode == "probe")
    if mode == "agnostic":                         # same tokens as the question-aware prompt
        assert ids == ruler.prompt_ids(tok, ROW, None)


def test_compress_at_moves_the_compression_point(cpu_cuda):  # noqa: F811
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32, attn_implementation="sdpa").eval()
    ids = torch.randint(5, 500, (1, 300))
    spec = EvictionSpec(policy="snapkv", budget_tokens=64, snapkv_window=8, snapkv_kernel=3)
    aware = evicting_generate(model, ids, 2, "cpu", spec, prefill_chunk=64)
    agn = evicting_generate(model, ids, 2, "cpu", spec, prefill_chunk=64, compress_at=250)
    # aware: pruned at the end of the prompt -> 64 kept; agnostic: pruned at 250 -> 64 kept + 50 question tokens
    assert aware["prefill_cache"]["retained_tokens"] == 64
    assert agn["prefill_cache"]["retained_tokens"] == 64 + 50
    with pytest.raises(ValueError):
        evicting_generate(model, ids, 2, "cpu", spec, prefill_chunk=64, compress_at=300)


@pytest.mark.skipif(not TINY.exists(), reason="run tests/make_tiny_model.py first")
@pytest.mark.parametrize("mode", ["agnostic", "probe"])
def test_phase2c_runner_modes(tmp_path, monkeypatch, cpu_cuda, mode):  # noqa: F811
    filler = " ".join(["The grass is green and the sky is blue."] * 30)

    def fake_rows(length, per_task, seed=0, cache_dir=None):
        return [dict(task=t, sample=i, context=filler + f" The magic number is {i}7. " + filler,
                     question=" What is the magic number?", answer_prefix=" Answer:", answer=[f"{i}7"],
                     max_new_tokens=4) for t in ("niah_single_1", "qa_1") for i in range(per_task)]
    monkeypatch.setattr(ruler, "load_rows", fake_rows)
    sys.path.insert(0, str(ROOT / "tests"))
    from test_phase2_runner import config
    cfg = yaml.safe_load(config(tmp_path).read_text())
    cfg["eviction"]["ratios"] = [0.25]
    cfg["phase2"]["methods"] = [
        dict(name="u3", policy="uniform", bits=3, nominal_bytes=0.25),
        dict(name="q4_50_i2", policy="tiered", tiers=[[4, 0.5]], low_bits=2, signal="snapkv"),
        dict(name="q16_5_i2_cap", policy="tiered", tiers=[[16, 0.05]], low_bits=2, cap=0.2, signal="snapkv"),
        dict(name="sq50_i3", policy="snapkv", keep=0.5, bits=3, nominal_bytes=0.125)]
    cfg["ruler"].update(mode=mode, methods=["full_fp16", "u3", "snapkv_style_r0.25", "q4_50_i2", "q16_5_i2_cap", "sq50_i3"])
    path = tmp_path / f"cfg_{mode}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / f"out_{mode}"
    run(monkeypatch, ["--config", str(path), "--output", str(out), "--minutes", "30", "--stages", "ruler"])
    rows = [json.loads(line) for line in (out / "measurements.jsonl").read_text().splitlines()]
    assert rows and all(r["status"] == "ok" for r in rows), [(r["method"], r.get("error")) for r in rows if r["status"] != "ok"][:3]
    assert all(r["compress_at"] and r["compress_at"] < r["prompt_tokens"] for r in rows)
    snap = [r for r in rows if r["method"] == "snapkv_style_r0.25"]
    # pruned at the context end: what is kept = budget + every question token read afterwards
    assert all(r["prefill_cache"]["retained_tokens"] > r["budget_tokens"] for r in snap)
