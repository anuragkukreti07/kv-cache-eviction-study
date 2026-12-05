"""CPU checks for the Random, K-norm and SnapKV-style policies."""
import pytest
import torch
from transformers import DynamicCache

from kvstudy.eviction import EvictionSpec, make_cache
from kvstudy.eviction_generation import _forward
from kvstudy.perhead import PerHeadLayer, count_mask, snapkv_select
from test_eviction import tiny_model

NEW = ["random", "knorm", "snapkv"]


def run_chunks(model, ids, spec, chunk, compress_last_only=False):
    cache = make_cache(spec)
    logits = []
    with torch.no_grad():
        starts = list(range(0, ids.shape[1], chunk))
        for start in starts:
            compress = (start == starts[-1]) if compress_last_only else True
            logits.append(_forward(model, ids[:, start:start + chunk], cache, compress=compress).logits)
    return torch.cat(logits, dim=1), cache


@pytest.mark.parametrize("family", ["llama", "qwen2", "mistral"])
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.parametrize("policy", NEW)
def test_unrestricted_new_policies_match_native(policy, family, attention):
    model = tiny_model(family, attention)
    ids = torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15]])
    with torch.no_grad():
        expected = model(ids, past_key_values=DynamicCache(), use_cache=True).logits
    actual, cache = run_chunks(model, ids, EvictionSpec(policy=policy), 3)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
    assert cache.retained_positions.tolist() == list(range(ids.shape[1]))


@pytest.mark.parametrize("family", ["llama", "qwen2"])
@pytest.mark.parametrize("policy", ["random", "knorm"])
def test_streaming_policies_respect_budget_every_layer(policy, family):
    model = tiny_model(family, "sdpa")
    ids = torch.arange(1, 21).view(1, -1) % 40 + 1
    _, cache = run_chunks(model, ids, EvictionSpec(policy=policy, budget_tokens=6), 4)
    for layer in cache.layers:
        assert layer.keys.shape[-2] == 6 and layer.head_positions.shape[-1] == 6
        assert torch.all(layer.head_positions[..., 1:] > layer.head_positions[..., :-1])   # chronological
    assert cache.seen_tokens == 20 and cache.get_seq_length() == 6


def test_random_subset_identical_across_layers_and_heads():
    model = tiny_model("llama", "sdpa")
    ids = torch.arange(1, 17).view(1, -1)
    _, cache = run_chunks(model, ids, EvictionSpec(policy="random", budget_tokens=5, seed=3), 4)
    first = cache.layers[0].head_positions
    assert torch.equal(first[:, 0], first[:, 1])
    for layer in cache.layers[1:]:
        assert torch.equal(layer.head_positions, first)


def test_knorm_keeps_lowest_norm_keys():
    layer = PerHeadLayer(EvictionSpec(policy="knorm", budget_tokens=2))
    norms = torch.tensor([5.0, 1.0, 4.0, 0.5, 3.0])
    keys = (norms.view(1, 1, 5, 1) * torch.ones(1, 1, 5, 4)) / 2.0
    layer.update(keys, keys.clone())
    assert layer.head_positions[0, 0].tolist() == [1, 3]


def test_snapkv_select_keeps_window_and_top_scored():
    torch.manual_seed(0)
    b, h, kvh, n, d = 1, 2, 1, 12, 4
    key = torch.zeros(b, kvh, n, d)
    key[0, 0, 2] = torch.tensor([5.0, 0, 0, 0])            # token 2 strongly matches the queries
    query = torch.zeros(b, h, 4, d)
    query[..., 0] = 3.0
    idx = snapkv_select(query, key, budget=5, window=2, kernel=1, scale=1.0)
    kept = idx[0, 0].tolist()
    assert kept[-2:] == [10, 11]                            # observation window always kept
    assert 2 in kept and len(kept) == 5


@pytest.mark.parametrize("family", ["llama", "qwen2", "mistral"])
def test_snapkv_compresses_only_when_asked(family):
    model = tiny_model(family, "sdpa")
    ids = (torch.arange(1, 25).view(1, -1) * 7) % 40 + 1
    spec = EvictionSpec(policy="snapkv", budget_tokens=8, snapkv_window=4, snapkv_kernel=3)
    _, cache = run_chunks(model, ids, spec, 8, compress_last_only=True)
    for layer in cache.layers:
        assert layer.keys.shape[-2] == 8
        assert layer.head_positions[0, :, -4:].tolist() == [[20, 21, 22, 23]] * layer.keys.shape[1]
    assert cache.layers[0].prunes == 1
    # decode does not prune
    with torch.no_grad():
        _forward(model, torch.tensor([[5]]), cache, compress=False)
    assert cache.get_seq_length() == 9


def test_count_mask_shape_and_causality():
    m = count_mask(3, 2, "cpu", torch.float32)
    assert m.shape == (1, 1, 2, 5)
    assert (m[0, 0, :, :3] == 0).all() and m[0, 0, 0, 4] < -1e30 and m[0, 0, 1, 4] == 0


def test_spec_rejects_unknown_policy():
    with pytest.raises(ValueError):
        EvictionSpec(policy="nope")
