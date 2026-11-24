"""Phase 3A: the fused kernel inside the model. Run with TRITON_INTERPRET=1 on CPU (or on a GPU)."""
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1" and not torch.cuda.is_available(),
                                reason="needs TRITON_INTERPRET=1 or a GPU")

from kvstudy import e2e  # noqa: E402
from kvstudy.eviction import EvictionSpec, make_cache  # noqa: E402
from kvstudy.eviction_generation import _forward  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def model(family="llama"):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    kw = dict(vocab_size=97, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, head_dim=64, max_position_embeddings=4096, attn_implementation="sdpa")
    m = (LlamaForCausalLM(LlamaConfig(**kw)) if family == "llama" else Qwen2ForCausalLM(Qwen2Config(**kw)))
    return m.to(DEV).float().eval()


def build(m, kv, mix, capacity=16, backend_static=False):
    layers_n, kvh, hq, d = e2e.attention_shape(m)
    if backend_static:
        return e2e.E2ECache([e2e.static_layer(k.shape[0], kvh, k.shape[2], d, capacity, k.device, k, v) for k, v in kv])
    return e2e.E2ECache([e2e.layer_from_dense(k, v, mix, capacity, hq, seed=i) for i, (k, v) in enumerate(kv)])


IDS = (torch.arange(1, 181).view(1, -1) * 7) % 90 + 3


@pytest.mark.parametrize("family", ["llama", "qwen2"])
@pytest.mark.parametrize("mix", [[(4, 1.0)], [(2, 1.0)], [(16, 0.2), (4, 0.3), (2, 0.5)]])
def test_fused_equals_naive_inside_the_model(family, mix):
    m = model(family)
    kv, nxt = e2e.prefill_kv(m, IDS.to(DEV), chunk=64)
    toks_f, _ = e2e.decode(m, build(m, [(k.half(), v.half()) for k, v in kv], mix), nxt, IDS.shape[1], 6, "fused")
    toks_n, _ = e2e.decode(m, build(m, [(k.half(), v.half()) for k, v in kv], mix), nxt, IDS.shape[1], 6, "naive")
    assert torch.equal(toks_f, toks_n)


def test_all_fp16_pages_match_the_static_fp16_cache():
    m = model("llama")
    kv, nxt = e2e.prefill_kv(m, IDS.to(DEV), chunk=64)
    half = [(k.half(), v.half()) for k, v in kv]
    as_stored = [(k.float(), v.float()) for k, v in half]      # the FP16-stored values, in the model's dtype
    t_static, _ = e2e.decode(m, build(m, as_stored, None, backend_static=True), nxt, IDS.shape[1], 8, "sdpa")
    t_fused, _ = e2e.decode(m, build(m, half, [(16, 1.0)]), nxt, IDS.shape[1], 8, "fused")
    assert torch.equal(t_static, t_fused)


def test_static_fp16_matches_plain_generation():
    m = model("qwen2")
    kv, nxt = e2e.prefill_kv(m, IDS.to(DEV), chunk=64)
    t_static, _ = e2e.decode(m, build(m, kv, None, backend_static=True), nxt, IDS.shape[1], 8, "sdpa")
    ref = m.generate(IDS.to(DEV), max_new_tokens=9, do_sample=False)[:, IDS.shape[1]:]
    assert torch.equal(t_static, ref)


def test_quantized_pages_reproduce_the_simulated_uniform_cache_step():
    """One decode step from the same prefill: fused INT4 pages == simulated INT4 pages (same rounding), up to fp error."""
    m = model("llama")
    ids = IDS.to(DEV)
    kv, nxt = e2e.prefill_kv(m, ids, chunk=64)
    cache = build(m, [(k.half(), v.half()) for k, v in kv], [(4, 1.0)])
    with e2e.scoped_backend(m, cache, "fused"), torch.no_grad():
        logits_f = m(input_ids=nxt, position_ids=torch.tensor([[ids.shape[1]]], device=DEV), past_key_values=cache,
                     use_cache=True).logits[:, -1]
    # simulated: the same FP16 prefill, then pages rounded in place (quantize after prefill), plain attention
    from kvstudy.quant import fake_quant_keys, fake_quant_values
    s, pages, r = e2e.split_layout(ids.shape[1])
    sim = []
    for k, v in kv:
        k, v = k.half().clone(), v.half().clone()
        mid = slice(s, s + pages * 32)
        b, h, _, d = k.shape
        k[:, :, mid] = fake_quant_keys(k[:, :, mid].reshape(b, h, pages, 32, d), 4).reshape(b, h, pages * 32, d)
        v[:, :, mid] = fake_quant_values(v[:, :, mid].reshape(b, h, pages, 32, d), 4).reshape(b, h, pages * 32, d)
        sim.append((k.float(), v.float()))      # FP16-rounded values, in the model's dtype
    cache_s = build(m, sim, None, backend_static=True)
    with torch.no_grad():
        logits_s = m(input_ids=nxt, position_ids=torch.tensor([[ids.shape[1]]], device=DEV), past_key_values=cache_s,
                     use_cache=True).logits[:, -1]
    torch.testing.assert_close(logits_f.float(), logits_s.float(), atol=3e-2, rtol=3e-2)


def test_synthetic_cache_bytes_and_decode_runs():
    m = model("llama")
    layers_n, kvh, hq, d = e2e.attention_shape(m)
    b, n = 2, 2000   # enough pages that the always-FP16 first/last page don't dominate
    mix = [(16, 0.05), (4, 0.2), (2, 0.75)]
    cache = e2e.E2ECache([e2e.synthetic_layer(b, kvh, hq, n, d, mix, 8, DEV, seed=i) for i in range(layers_n)])
    paged, dense = cache.bytes()
    s, pages, r = e2e.split_layout(n)
    fp16_pages = layers_n * b * kvh * pages * 32 * d * 2 * 2
    assert 0.2 < paged / fp16_pages < 0.32
    toks, _ = e2e.decode(m, cache, torch.tensor([[5], [7]], device=DEV), n, 4, "fused")
    assert toks.shape == (2, 5)
    assert cache.layers[0].get_seq_length() == n + 4


def test_split_layout_matches_the_simulated_caches():
    """Pages formed by kvstudy.tiered at the end of a chunked prompt = e2e.split_layout."""
    m = model("llama")
    for n in (40, 100, 181):
        cache = make_cache(EvictionSpec(policy="uniform", bits=4, sink_tokens=4, page=32, residual=32))
        ids = ((torch.arange(n) * 5) % 90 + 3).view(1, -1).to(DEV)
        with torch.no_grad():
            for start in range(0, n, 64):
                _forward(m, ids[:, start:start + 64], cache)
        s, pages, r = e2e.split_layout(n)
        assert cache.layers[0].n_pages == pages and cache.layers[0].n_sink == s
