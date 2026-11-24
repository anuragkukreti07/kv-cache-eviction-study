"""Phase 3B: the self-recall stand-in question."""
import json
import sys

import pytest
import yaml

from kvstudy.workloads import ruler
from test_runner_cpu import ROOT, TINY, cpu_cuda, run  # noqa: F401

TRIM = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] | trim }}<|end|>{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}")
ROW = dict(task="niah_single_1", sample=0, context="The sky is blue. The magic number is 47. " * 6,
           question="\n\nQuestion: What is the magic number?\n", answer_prefix=" Answer:", answer=["47"], max_new_tokens=4)


@pytest.mark.skipif(not TINY.exists(), reason="run tests/make_tiny_model.py first")
@pytest.mark.parametrize("trim", [False, True])
@pytest.mark.parametrize("recall", ["The magic number is 47 and the sky is blue.", "", "  facts: sky blue \n"])
def test_prompt_recall_splits_after_the_recall(trim, recall):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TINY)
    if trim:
        tok.chat_template = TRIM
    ids, split = ruler.prompt_recall(tok, ROW, recall, None)
    head, tail = tok.decode(ids[:split]), tok.decode(ids[split:])
    assert "What is the magic number?" in tail and "What is the magic number?" not in head
    assert "list the specific names" in head
    if recall.strip():
        assert recall.strip() in head and recall.strip() not in tail
    first = ruler.recall_prompt_ids(tok, ROW, None)
    assert ids[:len(first) - 1] == first[:len(first) - 1]       # the recall continues the first turn


@pytest.mark.skipif(not TINY.exists(), reason="run tests/make_tiny_model.py first")
def test_recall_mode_runner(tmp_path, monkeypatch, cpu_cuda):  # noqa: F811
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
    cfg["phase2"]["methods"] = [dict(name="u3", policy="uniform", bits=3, nominal_bytes=0.25),
                                dict(name="sq50_i3", policy="snapkv", keep=0.5, bits=3, nominal_bytes=0.125)]
    cfg["ruler"].update(mode="recall", recall_tokens=6, methods=["full_fp16", "u3", "snapkv_style_r0.25", "sq50_i3"])
    path = tmp_path / "cfg_recall.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out_recall"
    run(monkeypatch, ["--config", str(path), "--output", str(out), "--minutes", "30", "--stages", "ruler"])
    rows = [json.loads(line) for line in (out / "measurements.jsonl").read_text().splitlines()]
    assert rows and all(r["status"] == "ok" for r in rows), [(r["method"], r.get("error")) for r in rows if r["status"] != "ok"][:3]
    assert all(isinstance(r["recall"], str) and "recall_has_answer" in r and r["compress_at"] for r in rows)
    by_case = {}
    for r in rows:   # one recall per prompt, shared by every method
        by_case.setdefault((r["task"], r["sample"]), set()).add(r["recall"])
    assert all(len(v) == 1 for v in by_case.values())
