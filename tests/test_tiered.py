"""CPU checks for tiered caches: fake quantization, byte accounting, Random/SnapKV and soft eviction."""
import pytest
import torch
from transformers import DynamicCache

from kvstudy.eviction import EvictionSpec, make_cache
from kvstudy.eviction_generation import _forward
from kvstudy.softevict import NeedleTrace, classify_answer, soft_total_fraction
from kvstudy.tiered import TierSpec, fake_quant, make_tiered_cache, needle_tiers
from kvstudy.tiered_generation import tiered_generate, tiered_nll
from test_eviction import tiny_model


def run_chunks(model, ids, cache, chunk):
    with torch.no_grad():
        return torch.cat([_forward(model, ids[:, s:s + chunk], cache).logits
                          for s in range(0, ids.shape[1], chunk)], dim=1)


def token_ids(n, seed=3):
    return torch.randint(1, 41, (1, n), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("family", ["llama", "qwen2", "mistral"])
def test_unbounded_tiered_matches_native(family):
    model = tiny_model(family, "sdpa")
    ids = token_ids(11)
    with torch.no_grad():
        expected = model(ids, past_key_values=DynamicCache(), use_cache=True).logits
    cache = make_tiered_cache(TierSpec(policy="full"))
    torch.testing.assert_close(run_chunks(model, ids, cache, 4), expected, atol=2e-6, rtol=2e-5)
    assert model.config._attn_implementation == "sdpa"
    assert cache.retained_positions.tolist() == list(range(11))


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_hard_tiered_h2o_reproduces_existing_h2o(family):
    model = tiny_model(family)
    ids = token_ids(23)
    reference = make_cache(EvictionSpec(policy="h2o", budget_tokens=7))
    tiered = make_tiered_cache(TierSpec(policy="h2o", budget_tokens=7))
    expected = run_chunks(model, ids, reference, 5)
    actual = run_chunks(model, ids, tiered, 5)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    for a, b in zip(reference.layers, tiered.layers):
        assert a.positions.tolist() == b.positions.tolist()
    assert tiered.summary()["kv_bytes"] == reference.summary()["kv_bytes"]


def test_fake_quant_groups_and_levels():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 32, 64)
    for bits, tolerance in ((8, 0.03), (4, 0.5), (2, 2.5)):
        y = fake_quant(x, bits, -1, 32)
        assert y.shape == x.shape and y.dtype == x.dtype
        assert (y - x).abs().max() < tolerance
        # Each 32-channel group of one token uses at most 2**bits distinct levels.
        assert y[0, 0, 0, :32].unique().numel() <= 2 ** bits
    keys = fake_quant(x, 2, -2, 32)   # per channel: one group spans the 32 tokens
    assert all(keys[0, h, :, c].unique().numel() <= 4 for h in range(2) for c in range(64))
    assert torch.equal(fake_quant(torch.ones(1, 1, 4, 32), 2, -1, 32), torch.ones(1, 1, 4, 32))


@pytest.mark.parametrize("bits,ratio", [(8, 9 / 16), (4, 5 / 16), (2, 3 / 16)])
def test_uniform_quant_bytes(bits, ratio):
    cache = make_tiered_cache(TierSpec(policy="quant", bits=bits))
    x = torch.randn(1, 2, 64, 32, dtype=torch.float16)
    cache.update(x, x.clone(), 0)
    cache.layers[0].observe(torch.zeros(64, 64))
    fp16 = 2 * 64 * 2 * 32 * 2
    assert cache.summary()["kv_bytes"] == round(fp16 * ratio)
    assert cache.layers[0].quantized.all() and cache.layers[0].key_pending.numel() == 0
    # 10 more tokens: values are quantized at once, keys wait for a full group of 32 in FP16.
    y = torch.randn(1, 2, 10, 32, dtype=torch.float16)
    cache.update(y, y.clone(), 0)
    cache.layers[0].observe(torch.zeros(10, 74))
    assert cache.layers[0].key_pending.numel() == 10
    assert torch.equal(cache.layers[0].keys[..., 64:, :], y)
    assert not torch.equal(cache.layers[0].values[..., 64:, :], y)


def test_soft_total_fraction_matches_cache_bytes():
    assert soft_total_fraction(0.1) == pytest.approx(0.26875)
    assert soft_total_fraction(0.385) == pytest.approx(0.5, abs=2e-3)
    cache = make_tiered_cache(TierSpec(policy="recent", budget_tokens=64, bits=2, soft=True, window=8))
    x = torch.randn(1, 2, 640, 128, dtype=torch.float16)
    cache.update(x, x.clone(), 0)
    cache.layers[0].observe(torch.zeros(640, 640))
    full = 2 * 640 * 2 * 128 * 2
    assert cache.summary()["kv_bytes"] / full == pytest.approx(soft_total_fraction(0.1))


def test_soft_eviction_keeps_every_token_and_demotes_whole_windows():
    model = tiny_model()
    ids = token_ids(40)
    spec = TierSpec(policy="h2o", budget_tokens=16, bits=2, soft=True, window=8)
    cache = make_tiered_cache(spec)
    seen_quantized = [set() for _ in range(2)]
    with torch.no_grad():
        for start in range(0, 40, 5):
            _forward(model, ids[:, start:start + 5], cache)
            for index, layer in enumerate(cache.layers):
                assert layer.positions.tolist() == list(range(layer.seen_tokens))
                fp16 = (~layer.quantized).sum().item()
                assert fp16 <= 16
                quantized = set(layer.positions[layer.quantized].tolist())
                assert seen_quantized[index] <= quantized   # never promoted back
                seen_quantized[index] = quantized
                for w in {p // 8 for p in quantized}:
                    assert set(range(8 * w, 8 * w + 8)) <= quantized   # whole windows only
    assert cache.get_seq_length() == 40


def test_soft_sink_window_protects_first_window():
    cache = make_tiered_cache(TierSpec(policy="sink_window", budget_tokens=24, sink_tokens=4,
                                       bits=2, soft=True, window=8))
    x = torch.randn(1, 1, 64, 32)
    cache.update(x, x.clone(), 0)
    cache.layers[0].observe(torch.zeros(64, 64))
    fp16 = cache.layers[0].positions[~cache.layers[0].quantized].tolist()
    assert fp16 == list(range(8)) + list(range(48, 64))


def test_random_is_deterministic_shared_and_within_budget():
    model = tiny_model()
    ids = token_ids(30)
    caches = [make_tiered_cache(TierSpec(policy="random", budget_tokens=8, seed=5)) for _ in range(2)]
    for cache in caches:
        run_chunks(model, ids, cache, 6)
        assert cache.layers[0].positions.tolist() == cache.layers[1].positions.tolist()
        assert cache.get_seq_length() == 8
        assert cache.layers[0].positions[-4:].tolist() == [26, 27, 28, 29]
    assert caches[0].layers[0].positions.tolist() == caches[1].layers[0].positions.tolist()


def test_snapkv_full_during_prefill_then_selects_once():
    model = tiny_model()
    ids = token_ids(60)
    cache = make_tiered_cache(TierSpec(policy="snapkv", budget_tokens=20, snap_window=8, snap_kernel=3))
    run_chunks(model, ids, cache, 16)
    assert cache.get_seq_length() == 60
    cache.end_prefill()
    for layer in cache.layers:
        assert layer.positions.numel() == 20
        assert layer.positions[-8:].tolist() == list(range(52, 60))
    with torch.no_grad():
        _forward(model, ids[:, :1], cache)
    assert cache.get_seq_length() == 21


def test_snapkv_rejects_budget_below_window():
    with pytest.raises(ValueError, match="observation window"):
        TierSpec(policy="snapkv", budget_tokens=32, snap_window=32)


def test_needle_tiers_labels():
    cache = make_tiered_cache(TierSpec(policy="h2o", budget_tokens=16, bits=2, soft=True, window=8))
    x = torch.randn(1, 1, 40, 32)
    cache.update(x, x.clone(), 0)
    scores = torch.zeros(40, 40)
    scores[:, 8:16] = 1.0
    cache.layers[0].observe(scores)
    assert needle_tiers(cache, [9, 10])["label"] == "kept_fp16"
    assert needle_tiers(cache, [1, 2])["label"] == "kept_quantized"
    hard = make_cache(EvictionSpec(policy="recent", budget_tokens=4))
    hard.update(x, x, 0)
    assert needle_tiers(hard, [1, 2])["label"] == "deleted"
    assert needle_tiers(hard, [35, 37])["label"] == "partially_deleted"


@pytest.mark.parametrize("answer,outcome", [("4821", "correct"), ("The code is 4821.", "correct"),
                                            ("12345", "made_up"), ("1234 4821", "made_up"),
                                            ("The provided text does not contain any information", "abstain"),
                                            ("The access code for the blue vault isn't given", "abstain"),
                                            ("assistant\nassistant\n", "degenerate"), ("", "degenerate"),
                                            ("Answer with the number only.", "degenerate")])
def test_classify_answer(answer, outcome):
    assert classify_answer(answer, "4821") == outcome


def test_generate_nll_and_trace_on_cpu():
    model = tiny_model("qwen2")
    ids = token_ids(40)
    full = tiered_generate(model, ids, 4, make_tiered_cache(TierSpec(policy="full")), prefill_chunk=8)
    reference = tiered_generate(model, ids, 4, make_cache(EvictionSpec()), prefill_chunk=8)
    assert torch.equal(full["tokens"], reference["tokens"])
    assert full["prefill_cache"]["seen_tokens"] == 40
    cache = make_tiered_cache(TierSpec(policy="full"))
    cache.recorder = NeedleTrace([20, 21], needle_start=18, needle_len=6, question_start=34)
    tiered_generate(model, ids, 3, cache, prefill_chunk=8)
    steps = cache.recorder.steps
    assert len(steps) == 5 + 2 and all(len(s["mass"]) == 2 for s in steps)
    assert steps[0]["mass"] == [None, None] and steps[0]["score_rank"] == [None, None]
    assert all(0 <= m <= 1 for s in steps[3:] for m in s["mass"])
    assert steps[4]["question_mass"][0] is not None and steps[0]["question_mass"][0] is None
    soft = tiered_nll(model, ids, 8, make_tiered_cache(TierSpec(policy="h2o", budget_tokens=10, bits=2,
                                                                soft=True, window=8)))
    assert soft["n"] == 39 and soft["cache"]["quant_tokens_mean"] > 0


def test_kivi_residual_keeps_sinks_and_recent_tokens_only():
    cache = make_tiered_cache(TierSpec(policy="sink_window", budget_tokens=24, sink_tokens=4, bits=2,
                                       soft=True, window=1))
    x = torch.randn(1, 1, 70, 32)
    cache.update(x, x.clone(), 0)
    scores = torch.zeros(70, 70)
    scores[:, 30:40] = 1.0   # heavy hitters are ignored: no attention ranking
    cache.layers[0].observe(scores)
    layer = cache.layers[0]
    assert layer.positions[~layer.quantized].tolist() == list(range(4)) + list(range(50, 70))
    assert layer.positions.numel() == 70
    # 46 demoted keys: one full 32-token key group quantized, 14 keys still waiting in FP16.
    assert layer.key_pending.numel() == 14


def test_kivi_catalog_matches_soft_h2o_fp16_counts():
    import yaml
    from pathlib import Path
    from kvstudy.softevict import method_catalog
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/softevict_qwen.yaml").read_text())
    methods = {m["method"]: m for m in method_catalog(cfg, 4096)}
    for kivi, soft, tokens in (("kivi_res_f0.05", "soft_h2o_f0.05", 204), ("kivi_res_f0.1", "soft_h2o_f0.1", 409)):
        assert methods[kivi]["spec"]["budget_tokens"] == methods[soft]["spec"]["budget_tokens"] == tokens
        assert methods[kivi]["spec"]["window"] == 1 and methods[kivi]["spec"]["policy"] == "sink_window"
    assert methods["kivi_res128"]["spec"]["budget_tokens"] == 132
    rand, h2o = methods["soft_random_f0.1"]["spec"], methods["soft_h2o_f0.1"]["spec"]
    assert rand["policy"] == "random" and rand["protect_sinks"]
    assert {k: v for k, v in rand.items() if k not in ("policy", "protect_sinks", "seed")} == \
        {k: v for k, v in h2o.items() if k != "policy"}


def test_soft_random_protects_sinks_recent_and_budget():
    model = tiny_model()
    ids = token_ids(80)
    spec = TierSpec(policy="random", budget_tokens=32, sink_tokens=4, bits=2, soft=True, window=8,
                    protect_sinks=True, seed=1)
    cache = make_tiered_cache(spec)
    run_chunks(model, ids, cache, 16)
    for layer in cache.layers:
        fp16 = layer.positions[~layer.quantized].tolist()
        assert len(fp16) <= 32 and set(range(8)) <= set(fp16) and set(range(64, 80)) <= set(fp16)
        assert len(fp16) > 24   # some randomly chosen middle windows stay FP16
    a, b = (cache.layers[i].positions[~cache.layers[i].quantized].tolist() for i in range(2))
    assert a == b   # random scores do not depend on attention, so layers agree
