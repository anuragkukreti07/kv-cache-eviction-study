"""Low-bit KV quantization shared by the simulated caches and the Triton kernels.

Layout (KIVI style, groups of 32):
  * keys:   asymmetric, per channel, over the P tokens of one page   -> one (scale, min) per page and channel
  * values: asymmetric, per token, over groups of 32 channels         -> one (scale, min) per token and group
Scales and minimums are stored as FP16, exactly as the kernels read them, so the simulated cache and the packed
cache reconstruct the same numbers.

Cost of one token relative to FP16 (codes + metadata, group 32): c(b) = (b + 1) / 16 for b < 16, c(16) = 1.
  INT8 0.5625 . INT4 0.3125 . INT3 0.25 . INT2 0.1875

Packed codes use a planar byte layout so a kernel can unpack a whole row with one shift per element:
  byte j of a row holds channels j, j + D/k, j + 2D/k, ... (k = 8 / bits codes per byte), lowest bits first.
"""
import torch

VALUE_GROUP = 32


def token_cost(bits):
    return 1.0 if bits >= 16 else (bits + 32 / VALUE_GROUP) / 16


def _levels(bits):
    if bits not in (2, 3, 4, 8):
        raise ValueError("bits must be 2, 3, 4 or 8")
    return (1 << bits) - 1


def _quant(x, mn, mx, bits):
    """Codes, fp16-rounded scale and min for x already broadcast against mn/mx (all float32)."""
    levels = _levels(bits)
    scale = ((mx - mn) / levels).half().float()
    mn = mn.half().float()
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    codes = torch.clamp(torch.round((x - mn) / safe), 0, levels)
    codes = torch.where(scale > 0, codes, torch.zeros_like(codes))
    return codes, scale, mn


def quantize_keys(k, bits):
    """k [..., P, D] -> codes [..., P, D] uint8, scale [..., D], min [..., D] (per channel over the page)."""
    x = k.float()
    mn, mx = x.amin(-2, keepdim=True), x.amax(-2, keepdim=True)
    codes, scale, mn = _quant(x, mn, mx, bits)
    return codes.to(torch.uint8), scale.squeeze(-2).half(), mn.squeeze(-2).half()


def quantize_values(v, bits, group=VALUE_GROUP):
    """v [..., P, D] -> codes [..., P, D] uint8, scale [..., P, D/group], min [..., P, D/group]."""
    *lead, p, d = v.shape
    if d % group:
        raise ValueError("head dim must be a multiple of the value group")
    x = v.float().reshape(*lead, p, d // group, group)
    mn, mx = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    codes, scale, mn = _quant(x, mn, mx, bits)
    return (codes.reshape(*lead, p, d).to(torch.uint8), scale.squeeze(-1).half(), mn.squeeze(-1).half())


def dequant_keys(codes, scale, mn):
    return (codes.float() * scale.float().unsqueeze(-2) + mn.float().unsqueeze(-2))


def dequant_values(codes, scale, mn, group=VALUE_GROUP):
    *lead, p, d = codes.shape
    x = codes.float().reshape(*lead, p, d // group, group)
    return (x * scale.float().unsqueeze(-1) + mn.float().unsqueeze(-1)).reshape(*lead, p, d)


def fake_quant_keys(k, bits):
    return dequant_keys(*quantize_keys(k, bits)).to(k.dtype)


def fake_quant_values(v, bits, group=VALUE_GROUP):
    return dequant_values(*quantize_values(v, bits, group), group=group).to(v.dtype)


def pack(codes, bits):
    """codes [..., D] uint8 (values < 2**bits) -> packed [..., D * bits / 8] uint8, planar layout.

    INT3 (phase 4) is two bit planes in one row: the low 2 bits packed as INT2 (D/4 bytes), then the high bit packed
    as INT1 (D/8 bytes): exactly 3 bits per value, and each plane unpacks with the same shift-and-mask as INT2."""
    if bits == 8:
        return codes.contiguous()
    if bits == 3:
        return torch.cat((pack(codes & 3, 2), pack(codes >> 2, 1)), -1)
    if bits not in (1, 2, 4):
        raise ValueError("packing supports 1, 2, 3, 4 and 8 bits")
    per = 8 // bits
    d = codes.shape[-1]
    if d % per:
        raise ValueError("head dim must be divisible by codes per byte")
    plane = d // per
    out = torch.zeros(*codes.shape[:-1], plane, dtype=torch.int32, device=codes.device)
    for i in range(per):
        out |= codes[..., i * plane:(i + 1) * plane].to(torch.int32) << (i * bits)
    return out.to(torch.uint8)


def unpack(packed, bits, d):
    if bits == 8:
        return packed
    if bits == 3:
        lo = unpack(packed[..., :d // 4], 2, d)
        hi = unpack(packed[..., d // 4:], 1, d)
        return lo | (hi << 2)
    per = 8 // bits
    mask = (1 << bits) - 1
    parts = [((packed.to(torch.int32) >> (i * bits)) & mask) for i in range(per)]
    return torch.cat(parts, dim=-1).to(torch.uint8)
