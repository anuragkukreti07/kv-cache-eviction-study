"""CPU checks for phase 2b: question-aware (SnapKV-scored) tiers with per-head deletion, and select-then-quantize."""
import sys
from pathlib import Path

import pytest
import torch
from transformers import DynamicCache

from kvstudy.eviction import EvictionSpec, make_cache
from kvstudy.eviction_generation import _forward
from kvstudy.perhead import snapkv_select
from kvstudy.quant import token_cost
from kvstudy.tiered import snapkv_scores
from test_eviction import tiny_model

IDS = (torch.arange(1, 161).view(1, -1) * 7) % 40 + 1


def prompt(model, ids, spec, chunk=24):
    """Read a prompt in chunks; compress only after the last chunk (as generation does)."""
    cache = make_cache(spec)
    logits = []
    starts = list(range(0, ids.shape[1], chunk))
    with torch.no_grad():
        for s in starts:
            logits.append(_forward(model, ids[:, s:s + chunk], cache, compress=s == starts[-1]).logits)
    return torch.cat(logits, dim=1), cache


def tiered(**kw):
    base = dict(policy="tiered", sink_tokens=4, page=16, residual=8, signal="snapkv")
    base.update(kw)
    return EvictionSpec(**base)


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_snapkv_signal_all_fp16_matches_native(family):
    model = tiny_model(family, "sdpa")
    with torch.no_grad():
        expected = model(IDS, past_key_values=DynamicCache(), use_cache=True).logits
    actual, cache = prompt(model, IDS, tiered(tiers=((16, 1.0),)))
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)
    assert abs(cache.summary()["bytes_ratio"] - 1.0) < 1e-9


def test_snapkv_signal_defers_until_prompt_end():
    model = tiny_model("llama", "sdpa")
    spec = tiered(tiers=((16, 0.25), (4, 0.25)), low_bits=2)
    cache = make_cache(spec)
    with torch.no_grad():
        for s in range(0, 144, 24):
            _forward(model, IDS[:, s:s + 24], cache, compress=False)
        assert all(layer.requantized_pages == 0 for layer in cache.layers)
        assert all(int((layer.page_bits == 16).sum()) == layer.page_bits.numel() for layer in cache.layers)
        _forward(model, IDS[:, 144:], cache, compress=True)
    for layer in cache.layers:
        n = layer.n_pages
        counts = {b: int((layer.page_bits[0, h] == b).sum()) for h in range(layer.page_bits.shape[1]) for b in (16,)}
        assert n == (160 - 4 - 8) // 16
        for h in range(layer.page_bits.shape[1]):
            row = layer.page_bits[0, h]
            assert int((row == 16).sum()) == round(0.25 * n) and int((row == 4).sum()) == round(0.25 * n)
        assert counts  # plan ran
    # decode after the plan: new pages stay FP16, no re-planning
    before = [layer.page_bits.clone() for layer in cache.layers]
    with torch.no_grad():
        for t in range(40):
            _forward(model, torch.tensor([[3 + t % 5]]), cache, compress=False)
    for layer, old in zip(cache.layers, before):
        assert torch.equal(layer.page_bits[..., :old.shape[-1]], old)
        assert bool((layer.page_bits[..., old.shape[-1]:] == 16).all())


def test_snapkv_signal_ranks_by_max_score():
    """The FP16 tier holds, per head, the pages with the highest max SnapKV score at prompt end."""
    model = tiny_model("qwen2", "sdpa")
    spec = tiered(tiers=((16, 0.2),), low_bits=4)
    seen = {}

    import kvstudy.tiered as T
    orig = T.TieredLayer._plan

    def spy(self):
        seen.setdefault(id(self), self._page_scores().clone())
        orig(self)
    T.TieredLayer._plan = spy
    try:
        _, cache = prompt(model, IDS, spec)
    finally:
        T.TieredLayer._plan = orig
    layer = cache.layers[0]
    scores = seen[id(layer)]
    k = round(0.2 * layer.n_pages)
    top = scores.topk(k, dim=-1).indices.sort(-1).values
    got = torch.nonzero(layer.page_bits[0] == 16)[:, 1].view(scores.shape[1], k)
    assert torch.equal(got, top[0])


def test_per_head_deletion_keeps_equal_counts_and_differs_by_head():
    model = tiny_model("llama", "sdpa")
    _, cache = prompt(model, IDS, tiered(tiers=((16, 0.1),), low_bits=2, cap=0.3))
    s = cache.summary()
    # tier shares are rounded to whole pages: at most one page above the cap on this 9-page toy cache
    assert s["deleted_pages"] > 0 and s["bytes_ratio"] <= 0.3 + 16 / 160 + 1e-6
    assert len({layer.stored_count() for layer in cache.layers}) == 1
    differs = False
    for layer in cache.layers:
        assert layer.hpos.shape[:2] == layer.keys.shape[:2] and layer.hpos.shape[-1] == layer.stored_count()
        rows = layer.hpos[0]
        differs |= any(not torch.equal(rows[0], rows[h]) for h in range(1, rows.shape[0]))
        assert bool((rows[:, 1:] > rows[:, :-1]).all())            # chronological per head
    assert differs
    bits = cache.position_bits([0, 40, 80, 159])
    assert abs(sum(bits.values()) - 1) < 1e-9 and "-1" in bits
    with torch.no_grad():                                           # decode still runs on the per-head layout
        out = _forward(model, torch.tensor([[5]]), cache, compress=False)
    assert torch.isfinite(out.logits).all()


def test_snapkv_scores_agree_with_snapkv_select():
    torch.manual_seed(0)
    q = torch.randn(1, 4, 40, 16)
    k = torch.randn(1, 2, 200, 16)
    budget, window = 64, 16
    idx = snapkv_select(q, k, budget, window, 5, 0.25)
    sc = snapkv_scores(q, k, window, 5, 0.25)
    old = sc[..., : 200 - window]
    top = old.topk(budget - window, dim=-1).indices.sort(-1).values
    assert torch.equal(idx[..., : budget - window], top)


def sq(**kw):
    base = dict(policy="snapkv", sink_tokens=4, snapkv_window=8, snapkv_kernel=3)
    base.update(kw)
    return EvictionSpec(**base)


def test_select_then_quantize_keeps_snapkv_selection_and_rounds_old_tokens():
    model = tiny_model("llama", "sdpa")
    _, plain = prompt(model, IDS, sq(budget_tokens=64))
    _, quant = prompt(model, IDS, sq(budget_tokens=64, bits=3))
    for a, b in zip(plain.layers, quant.layers):
        if a is plain.layers[0]:
            assert torch.equal(a.head_positions, b.head_positions)   # same selection (later layers see rounded inputs)
        n = b.stored_count()
        assert bool(b.qflag[..., : n - 8].all()) and not bool(b.qflag[..., n - 8:].any())
        assert not torch.equal(a.keys[..., : n - 8, :], b.keys[..., : n - 8, :])
        torch.testing.assert_close(a.keys[..., n - 8:, :], b.keys[..., n - 8:, :])
    s = quant.summary()
    expected = ((64 - 8) * token_cost(3) + 8) / 160
    assert abs(s["bytes_ratio"] - expected) < 1e-6 and s["algorithm_label"] == "snapkv_quant"


def test_select_then_quantize_never_rounds_twice():
    model = tiny_model("qwen2", "sdpa")
    _, cache = prompt(model, IDS, sq(budget_tokens=96, bits=2))
    before = []
    for layer in cache.layers:
        b = {}
        for h in range(layer.keys.shape[1]):
            for i, p in enumerate(layer.head_positions[0, h].tolist()):
                if layer.qflag[0, h, i]:
                    b[(h, p)] = layer.keys[0, h, i].clone()
        before.append(b)
    with torch.no_grad():                                            # a second question compresses again
        _forward(model, IDS[:, :20], cache, compress=True)
    checked = 0
    for b, layer in zip(before, cache.layers):
        for h in range(layer.keys.shape[1]):
            for i, p in enumerate(layer.head_positions[0, h].tolist()):
                if (h, p) in b:
                    assert layer.qflag[0, h, i]
                    torch.testing.assert_close(layer.keys[0, h, i], b[(h, p)], atol=0, rtol=0)
                    checked += 1
    assert checked > 0


def test_specs_and_runner_and_report():
    with pytest.raises(ValueError):
        EvictionSpec(policy="h2o", budget_tokens=10, bits=4)
    with pytest.raises(ValueError):
        EvictionSpec(policy="snapkv", budget_tokens=10, bits=5)
    EvictionSpec(policy="snapkv", budget_tokens=10, bits=3)
    EvictionSpec(policy="tiered", tiers=((4, 0.5),), signal="snapkv")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    import run_eviction
    import phase2_report
    cfg = dict(dtype="float16", eviction=dict(ratios=[0.25], policies=["snapkv"]),
               phase2=dict(methods=[dict(name="sq50_i3", policy="snapkv", keep=0.5, bits=3, nominal_bytes=0.125),
                                    dict(name="q4_50_i2", policy="tiered", tiers=[[4, 0.5]], low_bits=2, signal="snapkv")]))
    ms = {m["method"]: m for m in run_eviction.methods(cfg, 4096)}
    assert ms["sq50_i3"]["budget_tokens"] == 2048 and ms["sq50_i3"]["bits"] == 3
    assert ms["snapkv_style_r0.25"]["budget_tokens"] == 1024
    fam = phase2_report.family
    assert fam(ms["sq50_i3"]) == "hybrid" and fam(ms["q4_50_i2"]) == "tiered_qa"
    assert fam(ms["snapkv_style_r0.25"]) == "eviction"
    assert fam(dict(policy="uniform", bits=2, cap=0.125, signal="snapkv")) == "hybrid"
    assert fam(dict(policy="uniform", bits=2, cap=0.125, signal="attn")) == "uniform"
    assert fam(dict(policy="tiered", signal="attn")) == "tiered"
