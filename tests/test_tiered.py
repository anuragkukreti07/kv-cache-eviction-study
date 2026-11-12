"""CPU checks for the simulated uniform / tiered KV caches and the shared quantization code."""
import pytest
import torch
from transformers import DynamicCache

from kvstudy.eviction import EvictionSpec, make_cache
from kvstudy.eviction_generation import _forward
from kvstudy.quant import (dequant_keys, dequant_values, fake_quant_keys, pack, quantize_keys, quantize_values,
                           token_cost, unpack)
from test_eviction import tiny_model


def run(model, ids, spec, chunk):
    cache = make_cache(spec)
    logits = []
    with torch.no_grad():
        for start in range(0, ids.shape[1], chunk):
            logits.append(_forward(model, ids[:, start:start + chunk], cache).logits)
    return torch.cat(logits, dim=1), cache


def spec(**kw):
    base = dict(sink_tokens=4, page=16, residual=8)
    base.update(kw)
    return EvictionSpec(**base)


IDS = (torch.arange(1, 121).view(1, -1) * 7) % 40 + 1


@pytest.mark.parametrize("family", ["llama", "qwen2"])
@pytest.mark.parametrize("signal", ["attn", "knorm", "recency", "random"])
def test_all_fp16_tiers_match_native(family, signal):
    model = tiny_model(family, "sdpa")
    with torch.no_grad():
        expected = model(IDS, past_key_values=DynamicCache(), use_cache=True).logits
    actual, cache = run(model, IDS, spec(policy="tiered", tiers=((16, 1.0),), signal=signal), 24)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)
    assert abs(cache.summary()["bytes_ratio"] - 1.0) < 1e-9


def test_uniform_bits_cost_and_error_order():
    model = tiny_model("llama", "sdpa")
    with torch.no_grad():
        ref = model(IDS, past_key_values=DynamicCache(), use_cache=True).logits
    errs = {}
    for bits in (8, 4, 2):
        out, cache = run(model, IDS, spec(policy="uniform", bits=bits), 24)
        errs[bits] = (out - ref).abs().max().item()
        s = cache.summary()
        assert s["page_bits_share"] == {str(bits): 1.0}
        assert token_cost(bits) < s["bytes_ratio"] < 1.0
    assert errs[8] < errs[4] < errs[2]


def test_tiers_shares_and_monotone_bits():
    model = tiny_model("qwen2", "sdpa")
    _, cache = run(model, IDS, spec(policy="tiered", tiers=((16, 0.25), (4, 0.25)), low_bits=2), 24)
    for layer in cache.layers:
        n = layer.n_pages
        assert n == (120 - 4 - 8) // 16
        counts = {b: int((layer.page_bits == b).sum()) for b in (16, 4, 2)}
        assert sum(counts.values()) == n * layer.page_bits.shape[1]
        assert counts[2] > 0


def test_cap_deletes_same_count_in_every_layer():
    model = tiny_model("llama", "sdpa")
    _, cache = run(model, IDS, spec(policy="tiered", tiers=((16, 0.1),), cap=0.3), 24)
    lengths = {layer.stored_count() for layer in cache.layers}
    assert len(lengths) == 1
    s = cache.summary()
    assert s["deleted_pages"] > 0 and s["bytes_ratio"] <= 0.3 + 1e-6
    bits = cache.position_bits([0, 30, 60, 119])
    assert abs(sum(bits.values()) - 1) < 1e-9 and "-1" in bits


def test_decode_forms_pages_and_keeps_shapes():
    model = tiny_model("llama", "sdpa")
    _, cache = run(model, IDS, spec(policy="tiered", tiers=((16, 0.2),), signal="attn"), 24)
    before = cache.layers[0].n_pages
    with torch.no_grad():
        for t in range(40):
            _forward(model, torch.tensor([[5 + t % 7]]), cache, compress=False)
    assert cache.layers[0].n_pages > before
    assert cache.seen_tokens == 160


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_pack_roundtrip_and_dequant_agree(bits):
    torch.manual_seed(0)
    k = torch.randn(3, 2, 32, 128, dtype=torch.float16)
    codes, s, z = quantize_keys(k, bits)
    assert torch.equal(unpack(pack(codes, bits), bits, 128), codes)
    assert pack(codes, bits).shape[-1] == 128 * bits // 8
    torch.testing.assert_close(fake_quant_keys(k, bits).float(), dequant_keys(codes, s, z), atol=1e-2, rtol=1e-3)
    vc, vs, vz = quantize_values(k, bits)
    err = (dequant_values(vc, vs, vz) - k.float()).abs().max()
    assert err <= ((k.float().amax() - k.float().amin()) / ((1 << bits) - 1)).item()


def test_spec_validation():
    with pytest.raises(ValueError):
        EvictionSpec(policy="uniform", bits=5)
    with pytest.raises(ValueError):
        EvictionSpec(policy="tiered", tiers=((4, 0.5), (16, 0.1)))
    with pytest.raises(ValueError):
        EvictionSpec(policy="tiered", tiers=((16, 0.1),), signal="nope")
