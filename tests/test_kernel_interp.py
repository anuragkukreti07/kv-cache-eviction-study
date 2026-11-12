"""Correctness of the fused tiered decode kernel in Triton's CPU interpreter (TRITON_INTERPRET=1).

Run separately:  TRITON_INTERPRET=1 python -m pytest tests/test_kernel_interp.py
"""
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1" and not torch.cuda.is_available(),
                                reason="needs TRITON_INTERPRET=1 or a GPU")

from kvstudy.kernels.tiered_attn import TieredKV, assign_bits, fused_decode, naive_decode, reference_decode  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def make(b, kvh, g, n, seed=0):
    torch.manual_seed(seed)
    d = 128
    chan = torch.ones(d)
    chan[::17] = 6.0                                    # a few outlier key channels, as real keys have
    k = (torch.randn(b, kvh, n, d) * chan).half().to(DEV)
    v = torch.randn(b, kvh, n, d).half().to(DEV)
    q = torch.randn(b, kvh * g, d).half().to(DEV)
    return q, k, v


MIXES = {"fp16": [(16, 1.0)], "u8": [(8, 1.0)], "u4": [(4, 1.0)], "u2": [(2, 1.0)],
         "tier": [(16, 0.1), (4, 0.3), (2, 0.6)], "tier2": [(16, 0.05), (2, 0.95)]}


@pytest.mark.parametrize("mix", list(MIXES))
@pytest.mark.parametrize("b,kvh,g", [(1, 2, 8), (2, 2, 3)])
def test_fused_matches_reference(mix, b, kvh, g):
    q, k, v = make(b, kvh, g, 256)
    bits = assign_bits(b, kvh, 256 // 32, MIXES[mix], torch.Generator().manual_seed(1), device=DEV)
    cache = TieredKV(k, v, bits)
    ref = reference_decode(q, cache)
    out = fused_decode(q, cache, pages_per_split=3)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
    naive = naive_decode(q, cache)
    torch.testing.assert_close(naive.float(), ref, atol=2e-2, rtol=2e-2)


def test_bytes_shrink_with_bits():
    q, k, v = make(1, 2, 8, 512)
    sizes = {}
    for name in ("fp16", "u8", "u4", "u2"):
        sizes[name] = TieredKV(k, v, assign_bits(1, 2, 16, MIXES[name], device=DEV)).nbytes()
    assert sizes["fp16"] > sizes["u8"] > sizes["u4"] > sizes["u2"]
    assert abs(sizes["u2"] / sizes["fp16"] - 0.1875) < 1e-6
    assert abs(sizes["u4"] / sizes["fp16"] - 0.3125) < 1e-6


@pytest.mark.parametrize("mix", list(MIXES))
@pytest.mark.parametrize("b,kvh,g", [(1, 2, 8), (2, 2, 3)])
def test_fused_v2_matches_reference_and_v1(mix, b, kvh, g):
    q, k, v = make(b, kvh, g, 256, seed=3)
    bits = assign_bits(b, kvh, 256 // 32, MIXES[mix], torch.Generator().manual_seed(2), device=DEV)
    cache = TieredKV(k, v, bits)
    ref = reference_decode(q, cache)
    v2 = fused_decode(q, cache, version=2, target_programs=6)
    torch.testing.assert_close(v2.float(), ref, atol=2e-2, rtol=2e-2)
    v1 = fused_decode(q, cache, pages_per_split=3)
    torch.testing.assert_close(v2.float(), v1.float(), atol=1e-2, rtol=1e-2)
