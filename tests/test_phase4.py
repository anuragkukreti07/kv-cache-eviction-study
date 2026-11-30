"""Phase 4: INT3 pages in the kernel, the fixed-shape (CUDA-graph-ready) decode step, and launch options.
Run with TRITON_INTERPRET=1 on CPU (or on a GPU). The graph capture itself needs a GPU; on CPU the very same step
function runs eagerly (capture=False), which checks the fixed-shape path token for token."""
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1" and not torch.cuda.is_available(),
                                reason="needs TRITON_INTERPRET=1 or a GPU")

from kvstudy import e2e  # noqa: E402
from kvstudy.kernels.tiered_attn import TieredKV, assign_bits, fused_decode, reference_decode  # noqa: E402
from kvstudy.quant import pack, quantize_keys, token_cost, unpack  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
IDS = (torch.arange(1, 181).view(1, -1) * 7) % 90 + 3


def model(family="llama"):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    kw = dict(vocab_size=97, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, head_dim=64, max_position_embeddings=4096, attn_implementation="sdpa")
    m = (LlamaForCausalLM(LlamaConfig(**kw)) if family == "llama" else Qwen2ForCausalLM(Qwen2Config(**kw)))
    return m.to(DEV).float().eval()


def build(m, kv, mix, capacity=16, static=False):
    layers_n, kvh, hq, d = e2e.attention_shape(m)
    if static:
        return e2e.E2ECache([e2e.static_layer(k.shape[0], kvh, k.shape[2], d, capacity, k.device, k, v) for k, v in kv])
    return e2e.E2ECache([e2e.layer_from_dense(k, v, mix, capacity, hq, seed=i) for i, (k, v) in enumerate(kv)])


def test_int3_pack_roundtrip_and_cost():
    c = torch.randint(0, 8, (3, 32, 128), dtype=torch.uint8)
    p = pack(c, 3)
    assert p.shape[-1] == 128 * 3 // 8
    assert torch.equal(unpack(p, 3, 128), c)
    assert token_cost(3) == 0.25


@pytest.mark.parametrize("mix", [[(3, 1.0)], [(16, 0.2), (3, 0.5), (2, 0.3)], [(4, 0.5), (3, 0.5)]])
def test_int3_kernel_matches_reference(mix):
    torch.manual_seed(1)
    g = torch.Generator().manual_seed(1)
    b, kvh, G, n, d = 2, 2, 4, 32 * 5, 128
    k = torch.randn(b, kvh, n, d, device=DEV).half()
    v = torch.randn(b, kvh, n, d, device=DEV).half()
    q = torch.randn(b, kvh * G, d, device=DEV).half()
    cache = TieredKV(k, v, assign_bits(b, kvh, n // 32, mix, g, device=DEV))
    ref = reference_decode(q.float(), cache)
    out = fused_decode(q, cache, version=2).float()
    torch.testing.assert_close(out, ref, atol=6e-3, rtol=6e-3)


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_int3_fused_equals_naive_inside_the_model(family):
    m = model(family)
    kv, nxt = e2e.prefill_kv(m, IDS.to(DEV), chunk=64)
    half = [(k.half(), v.half()) for k, v in kv]
    toks_f, _ = e2e.decode(m, build(m, half, [(3, 1.0)]), nxt, IDS.shape[1], 6, "fused")
    toks_n, _ = e2e.decode(m, build(m, half, [(3, 1.0)]), nxt, IDS.shape[1], 6, "naive")
    assert torch.equal(toks_f, toks_n)


@pytest.mark.parametrize("family", ["llama", "qwen2"])
@pytest.mark.parametrize("mix", [[(4, 1.0)], [(3, 1.0)], [(16, 0.2), (4, 0.3), (2, 0.5)]])
def test_fixed_shape_fused_step_equals_normal_decode(family, mix):
    m = model(family)
    kv, nxt = e2e.prefill_kv(m, IDS.to(DEV), chunk=64)
    half = [(k.half(), v.half()) for k, v in kv]
    ref, _ = e2e.decode(m, build(m, half, mix), nxt, IDS.shape[1], 8, "fused")
    got, _ = e2e.decode_graph(m, build(m, half, mix), nxt, IDS.shape[1], 8, "fused", capture=torch.cuda.is_available())
    assert torch.equal(ref, got)


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_fixed_shape_static_step_equals_sdpa(family):
    m = model(family)
    kv, nxt = e2e.prefill_kv(m, IDS.to(DEV), chunk=64)
    ref, _ = e2e.decode(m, build(m, kv, None, static=True), nxt, IDS.shape[1], 8, "sdpa")
    got, _ = e2e.decode_graph(m, build(m, kv, None, static=True), nxt, IDS.shape[1], 8, "static",
                              capture=torch.cuda.is_available())
    assert torch.equal(ref, got)


def test_fixed_shape_cache_state_after_decode():
    m = model("llama")
    kv, nxt = e2e.prefill_kv(m, IDS.to(DEV), chunk=64)
    cache = build(m, [(k.half(), v.half()) for k, v in kv], [(4, 1.0)])
    start = cache.layers[0].tail_len
    e2e.decode_graph(m, cache, nxt, IDS.shape[1], 5, "fused", capture=False)
    assert int(cache.tlen) == start + 5


def test_launch_options_reach_the_kernel():
    m = model("llama")
    kv, nxt = e2e.prefill_kv(m, IDS.to(DEV), chunk=64)
    layers_n, kvh, hq, d = e2e.attention_shape(m)
    k, v = kv[0]
    layer = e2e.layer_from_dense(k.half(), v.half(), [(4, 1.0)], 8, hq)
    plan = e2e.PagedPlan(layer.paged, hq, num_warps=2, num_stages=1)
    assert plan.extra == {"num_stages": 1}
    q = torch.randn(1, hq, d, device=DEV).half()
    om, ol, oo = plan.partials(q, d ** -0.5)
    plan4 = e2e.PagedPlan(layer.paged, hq)
    om4, ol4, oo4 = plan4.partials(q, d ** -0.5)
    out = e2e.T.merge(om, ol, oo, 1, kvh, hq // kvh)
    out4 = e2e.T.merge(om4, ol4, oo4, 1, kvh, hq // kvh)
    torch.testing.assert_close(out, out4, atol=1e-3, rtol=1e-3)
