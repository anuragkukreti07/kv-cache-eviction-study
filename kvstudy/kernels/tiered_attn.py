"""Fused decode attention over a paged, tiered KV cache (FP16 / INT8 / INT4 / INT2 pages), in Triton.

One decode step, one layer: q [B, Hq, D] attends to every cached token of its KV head. Pages of P tokens live in one
pool per precision. A thread block reads pages of ONE pool only (no per-token branching), unpacks low-bit codes in
registers (the packed bytes are the only DRAM traffic), and returns a running max, sum and partial output; a merge
combines all blocks exactly with the log-sum-exp rule (flash-decoding / split-K).

Key dequantization is folded into the query:  q . (s * c + z) = (q * s) . c + q . z   (s, z per page and channel).
Value scales are per token and 32-channel group (KIVI layout; kvstudy.quant).

Version 2 (phase 2b, after Nsight showed v1 low-bit pages were limited by load instructions, not DRAM: L1 busy
68%, DRAM 9%): each packed byte is loaded ONCE as a [P, D/k] tile and expanded to k codes with shifts and a
reshape (v1 loaded the byte of every channel, k times over), and the bytes are read as 32-bit words; value scales are loaded once per 32-channel group;
value dequantization runs in FP16; and every precision pool gets its own split size, so a small pool (e.g. the 5%
FP16 pages of a tier mix) still launches enough blocks to fill the GPU (v1 launched 0.1-0.3 waves for them).

Also here: the naive path (unpack every low-bit page into a dense FP16 copy, then SDPA) and an FP32 reference.
"""
import math

import torch
import torch.nn.functional as F

from kvstudy.quant import VALUE_GROUP, dequant_keys, dequant_values, pack, quantize_keys, quantize_values, unpack

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False

GP = 16   # query rows per block: the G query heads that share a KV head, padded for tensor-core dots


if HAVE_TRITON:
    @triton.jit
    def _partial_kernel(Q, Kd, Vd, Ks, Kz, Vs, Vz, Tab, Cnt, Om, Ol, Oo,
                        stride_qb, stride_qh, maxp, nsplit_tot, split_base, pages_per_split, sm_scale,
                        KVH: tl.constexpr, G: tl.constexpr, GPAD: tl.constexpr, D: tl.constexpr, P: tl.constexpr,
                        BITS: tl.constexpr, NG: tl.constexpr, PS: tl.constexpr, PB: tl.constexpr,
                        MASK: tl.constexpr):
        bh = tl.program_id(0)
        sp = tl.program_id(1)
        b = bh // KVH
        h = bh % KVH
        cnt = tl.load(Cnt + bh)
        first = sp * pages_per_split
        last = tl.minimum(first + pages_per_split, cnt)
        rg = tl.arange(0, GPAD)
        rd = tl.arange(0, D)
        rp = tl.arange(0, P)
        q = tl.load(Q + b * stride_qb + (h * G + rg)[:, None] * stride_qh + rd[None, :],
                    mask=(rg < G)[:, None], other=0.0).to(tl.float32)
        m_i = tl.full([GPAD], float("-inf"), tl.float32)
        l_i = tl.zeros([GPAD], tl.float32)
        acc = tl.zeros([GPAD, D], tl.float32)
        for i in range(first, last):
            pg = tl.load(Tab + bh * maxp + i).to(tl.int64)
            if BITS == 16:
                k = tl.load(Kd + pg * P * D + rp[:, None] * D + rd[None, :])
                v = tl.load(Vd + pg * P * D + rp[:, None] * D + rd[None, :])
                s = tl.dot(q.to(tl.float16), tl.trans(k))
            else:
                col = rd % PS
                shift = (rd // PS) * BITS
                kb = tl.load(Kd + pg * P * PB + rp[:, None] * PB + col[None, :]).to(tl.int32)
                kc = ((kb >> shift[None, :]) & MASK).to(tl.float16)
                ks = tl.load(Ks + pg * D + rd).to(tl.float32)
                kz = tl.load(Kz + pg * D + rd).to(tl.float32)
                s = tl.dot((q * ks[None, :]).to(tl.float16), tl.trans(kc)) + tl.sum(q * kz[None, :], 1)[:, None]
                vb = tl.load(Vd + pg * P * PB + rp[:, None] * PB + col[None, :]).to(tl.int32)
                vc = ((vb >> shift[None, :]) & MASK).to(tl.float32)
                goff = pg * P * NG + rp[:, None] * NG + (rd // 32)[None, :]
                vs = tl.load(Vs + goff).to(tl.float32)
                vz = tl.load(Vz + goff).to(tl.float32)
                v = (vc * vs + vz).to(tl.float16)
            s = s * sm_scale
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            m_i = m_new
        slot = bh * nsplit_tot + split_base + sp
        tl.store(Om + slot * GPAD + rg, m_i)
        tl.store(Ol + slot * GPAD + rg, l_i)
        tl.store(Oo + slot * GPAD * D + rg[:, None] * D + rd[None, :], acc)


if HAVE_TRITON:
    @triton.jit
    def _partial_kernel_v2(Q, Kd, Vd, Ks, Kz, Vs, Vz, Tab, Cnt, Om, Ol, Oo,
                           stride_qb, stride_qh, maxp, nsplit_tot, split_base, pages_per_split, sm_scale,
                           KVH: tl.constexpr, G: tl.constexpr, GPAD: tl.constexpr, D: tl.constexpr, P: tl.constexpr,
                           BITS: tl.constexpr, NG: tl.constexpr, PS: tl.constexpr, PB: tl.constexpr,
                           MASK: tl.constexpr, KPB: tl.constexpr):
        bh = tl.program_id(0)
        sp = tl.program_id(1)
        b = bh // KVH
        h = bh % KVH
        cnt = tl.load(Cnt + bh)
        first = sp * pages_per_split
        last = tl.minimum(first + pages_per_split, cnt)
        rg = tl.arange(0, GPAD)
        rd = tl.arange(0, D)
        rp = tl.arange(0, P)
        q = tl.load(Q + b * stride_qb + (h * G + rg)[:, None] * stride_qh + rd[None, :],
                    mask=(rg < G)[:, None], other=0.0).to(tl.float32)
        m_i = tl.full([GPAD], float("-inf"), tl.float32)
        l_i = tl.zeros([GPAD], tl.float32)
        acc = tl.zeros([GPAD, D], tl.float32)
        if BITS != 16 and BITS != 3:
            PW: tl.constexpr = PS // 4                  # packed 32-bit words per row
            rw = tl.arange(0, PW)
            rk = tl.arange(0, KPB)                      # codes per byte
            rt = tl.arange(0, 4)                        # bytes per word
            # code of channel k*PS + 4*w + t = (word[w] >> (8*t + BITS*k)) & MASK
            shifts = (rk[:, None, None] * BITS + rt[None, None, :] * 8)[None, :, :, :]
            rng = tl.arange(0, NG)
        if BITS == 3:
            # phase 4: two bit planes per row: low 2 bits (D/16 words, INT2 layout), then the high bit (D/32 words)
            PW2: tl.constexpr = D // 16
            PW1: tl.constexpr = D // 32
            PWT: tl.constexpr = PW2 + PW1
            rw2 = tl.arange(0, PW2)
            rw1 = tl.arange(0, PW1)
            rt3 = tl.arange(0, 4)
            sh2 = (tl.arange(0, 4)[:, None, None] * 2 + rt3[None, None, :] * 8)[None, :, :, :]
            sh1 = (tl.arange(0, 8)[:, None, None] + rt3[None, None, :] * 8)[None, :, :, :]
            rng = tl.arange(0, NG)
        for i in range(first, last):
            pg = tl.load(Tab + bh * maxp + i).to(tl.int64)
            if BITS == 16:
                k = tl.load(Kd + pg * P * D + rp[:, None] * D + rd[None, :])
                v = tl.load(Vd + pg * P * D + rp[:, None] * D + rd[None, :])
                s = tl.dot(q.to(tl.float16), tl.trans(k))
            elif BITS == 3:
                krow = Kd + pg * P * PWT + rp[:, None] * PWT
                k2 = tl.load(krow + rw2[None, :])
                k1 = tl.load(krow + PW2 + rw1[None, :])
                kc = (tl.reshape((k2[:, None, :, None] >> sh2) & 3, [P, D])
                      | (tl.reshape((k1[:, None, :, None] >> sh1) & 1, [P, D]) << 2)).to(tl.float16)
                ks = tl.load(Ks + pg * D + rd).to(tl.float32)
                kz = tl.load(Kz + pg * D + rd).to(tl.float32)
                s = tl.dot((q * ks[None, :]).to(tl.float16), tl.trans(kc)) + tl.sum(q * kz[None, :], 1)[:, None]
                vrow = Vd + pg * P * PWT + rp[:, None] * PWT
                v2 = tl.load(vrow + rw2[None, :])
                v1 = tl.load(vrow + PW2 + rw1[None, :])
                vc = (tl.reshape((v2[:, None, :, None] >> sh2) & 3, [P, D])
                      | (tl.reshape((v1[:, None, :, None] >> sh1) & 1, [P, D]) << 2)).to(tl.float16)
                goff = pg * P * NG + rp[:, None] * NG + rng[None, :]
                vs = tl.reshape(tl.broadcast_to(tl.load(Vs + goff)[:, :, None], [P, NG, 32]), [P, D])
                vz = tl.reshape(tl.broadcast_to(tl.load(Vz + goff)[:, :, None], [P, NG, 32]), [P, D])
                v = vc * vs + vz
            else:
                kw = tl.load(Kd + pg * P * PW + rp[:, None] * PW + rw[None, :])                    # [P, PW] int32
                kc = tl.reshape((kw[:, None, :, None] >> shifts) & MASK, [P, D]).to(tl.float16)
                ks = tl.load(Ks + pg * D + rd).to(tl.float32)
                kz = tl.load(Kz + pg * D + rd).to(tl.float32)
                s = tl.dot((q * ks[None, :]).to(tl.float16), tl.trans(kc)) + tl.sum(q * kz[None, :], 1)[:, None]
                vw = tl.load(Vd + pg * P * PW + rp[:, None] * PW + rw[None, :])
                vc = tl.reshape((vw[:, None, :, None] >> shifts) & MASK, [P, D]).to(tl.float16)
                goff = pg * P * NG + rp[:, None] * NG + rng[None, :]
                vs = tl.load(Vs + goff)                                                           # [P, NG] fp16
                vz = tl.load(Vz + goff)
                vs = tl.reshape(tl.broadcast_to(vs[:, :, None], [P, NG, 32]), [P, D])
                vz = tl.reshape(tl.broadcast_to(vz[:, :, None], [P, NG, 32]), [P, D])
                v = vc * vs + vz
            s = s * sm_scale
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            m_i = m_new
        slot = bh * nsplit_tot + split_base + sp
        tl.store(Om + slot * GPAD + rg, m_i)
        tl.store(Ol + slot * GPAD + rg, l_i)
        tl.store(Oo + slot * GPAD * D + rg[:, None] * D + rd[None, :], acc)


class Pool:
    """Pages of one precision: data, metadata and a per-(batch, KV head) page table."""

    def __init__(self, bits, kdata, vdata, ks=None, kz=None, vs=None, vz=None, table=None, counts=None):
        self.bits, self.kdata, self.vdata = bits, kdata, vdata
        self.ks, self.kz, self.vs, self.vz = ks, kz, vs, vz
        self.table, self.counts = table, counts

    def nbytes(self):
        tensors = [self.kdata, self.vdata, self.ks, self.kz, self.vs, self.vz]
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)


class TieredKV:
    """A paged tiered cache for one layer, built from dense K/V and a per-page bit assignment."""

    def __init__(self, k, v, page_bits, page=32):
        b, kvh, n, d = k.shape
        if n % page:
            raise ValueError("token count must be a multiple of the page size")
        self.shape, self.page, self.d = (b, kvh, n, d), page, d
        self.page_bits = page_bits
        npg = n // page
        kp = k.view(b, kvh, npg, page, d)
        vp = v.view(b, kvh, npg, page, d)
        flat_bits = page_bits.reshape(b * kvh, npg)
        self.pools = {}
        for bits in sorted({int(x) for x in torch.unique(page_bits).tolist()}, reverse=True):
            sel = page_bits == bits
            ksel, vsel = kp[sel], vp[sel]                         # [M, P, D], ordered by (b, h, page)
            fsel = flat_bits == bits
            counts = fsel.sum(-1).to(torch.int32)
            maxc = max(1, int(counts.max()))
            pos = torch.cumsum(fsel.to(torch.int64), -1) - 1
            table = torch.zeros(b * kvh, maxc, dtype=torch.int32, device=k.device)
            rows, cols = torch.nonzero(fsel, as_tuple=True)
            table[rows, pos[rows, cols]] = torch.arange(rows.numel(), dtype=torch.int32, device=k.device)
            if bits == 16:
                pool = Pool(16, ksel.contiguous(), vsel.contiguous(), table=table, counts=counts)
            else:
                kc, ks, kz = quantize_keys(ksel, bits)
                vc, vs, vz = quantize_values(vsel, bits)
                pool = Pool(bits, pack(kc, bits).contiguous(), pack(vc, bits).contiguous(), ks.contiguous(),
                            kz.contiguous(), vs.contiguous(), vz.contiguous(), table=table, counts=counts)
            pool.select = sel
            self.pools[bits] = pool

    def nbytes(self):
        return sum(p.nbytes() for p in self.pools.values())

    def dense(self, dtype=torch.float16):
        """Unpack every page back into dense K/V (what the naive path does each decode step)."""
        b, kvh, n, d = self.shape
        npg = n // self.page
        kd = torch.empty(b, kvh, npg, self.page, d, dtype=dtype, device=self.page_bits.device)
        vd = torch.empty_like(kd)
        for bits, pool in self.pools.items():
            if bits == 16:
                kd[pool.select], vd[pool.select] = pool.kdata.to(dtype), pool.vdata.to(dtype)
            else:
                kc = unpack(pool.kdata, bits, d)
                vc = unpack(pool.vdata, bits, d)
                kd[pool.select] = dequant_keys(kc, pool.ks, pool.kz).to(dtype)
                vd[pool.select] = dequant_values(vc, pool.vs, pool.vz).to(dtype)
        return kd.view(b, kvh, n, d), vd.view(b, kvh, n, d)


def plan_splits(cache, target_programs=568):
    b, kvh, n, _ = cache.shape
    pages = n // cache.page
    per_bh = max(1, math.ceil(target_programs / (b * kvh)))
    return max(1, math.ceil(pages / per_bh))


def fused_decode(q, cache, sm_scale=None, pages_per_split=None, version=1, num_warps=4, target_programs=568):
    """q [B, Hq, D] fp16 -> out [B, Hq, D] fp16, reading the tiered cache in one pass.
    version 1: the phase-2 kernel, one split size for every pool. version 2: see the module docstring."""
    if version == 2:
        return _fused_v2(q, cache, sm_scale, pages_per_split, num_warps, target_programs)
    if not HAVE_TRITON:
        raise RuntimeError("Triton is required for the fused kernel")
    b, hq, d = q.shape
    _, kvh, _, _ = cache.shape
    g = hq // kvh
    if g > GP:
        raise ValueError(f"at most {GP} query heads per KV head are supported")
    sm_scale = d ** -0.5 if sm_scale is None else sm_scale
    pps = pages_per_split or plan_splits(cache)
    splits = {bits: max(1, math.ceil(int(p.counts.max()) / pps)) for bits, p in cache.pools.items()}
    total = sum(splits.values())
    bh = b * kvh
    om = torch.empty(bh, total, GP, device=q.device, dtype=torch.float32)
    ol = torch.empty_like(om)
    oo = torch.empty(bh, total, GP, d, device=q.device, dtype=torch.float32)
    base = 0
    dummy = torch.empty(1, device=q.device, dtype=torch.float16)
    for bits, pool in cache.pools.items():
        _partial_kernel[(bh, splits[bits])](
            q, pool.kdata, pool.vdata,
            pool.ks if pool.ks is not None else dummy, pool.kz if pool.kz is not None else dummy,
            pool.vs if pool.vs is not None else dummy, pool.vz if pool.vz is not None else dummy,
            pool.table, pool.counts, om, ol, oo,
            q.stride(0), q.stride(1), pool.table.shape[1], total, base, pps, sm_scale,
            KVH=kvh, G=g, GPAD=GP, D=d, P=cache.page, BITS=bits, NG=max(1, d // VALUE_GROUP),
            PS=d if bits >= 8 else d // (8 // bits), PB=d * min(bits, 8) // 8, MASK=(1 << min(bits, 8)) - 1)
        base += splits[bits]
    return merge(om, ol, oo, b, kvh, g).to(q.dtype)


def _fused_v2(q, cache, sm_scale, pages_per_split, num_warps, target_programs):
    if not HAVE_TRITON:
        raise RuntimeError("Triton is required for the fused kernel")
    b, hq, d = q.shape
    _, kvh, _, _ = cache.shape
    g = hq // kvh
    if g > GP:
        raise ValueError(f"at most {GP} query heads per KV head are supported")
    if d % 32:
        raise ValueError("head dim must be a multiple of 32")
    sm_scale = d ** -0.5 if sm_scale is None else sm_scale
    bh = b * kvh
    per_bh = max(1, math.ceil(target_programs / bh))
    plan = {}
    for bits, pool in cache.pools.items():
        maxc = max(1, int(pool.counts.max()))
        pps = pages_per_split or max(1, math.ceil(maxc / per_bh))      # each pool fills the GPU on its own
        plan[bits] = (pps, max(1, math.ceil(maxc / pps)))
    total = sum(n for _, n in plan.values())
    om = torch.empty(bh, total, GP, device=q.device, dtype=torch.float32)
    ol = torch.empty_like(om)
    oo = torch.empty(bh, total, GP, d, device=q.device, dtype=torch.float32)
    base = 0
    dummy = torch.empty(1, device=q.device, dtype=torch.float16)
    for bits, pool in cache.pools.items():
        pps, nsp = plan[bits]
        kpb = 1 if bits >= 8 else 8 // bits
        kd, vd = (pool.kdata, pool.vdata) if bits == 16 else (pool.kdata.view(torch.int32), pool.vdata.view(torch.int32))
        _partial_kernel_v2[(bh, nsp)](
            q, kd, vd,
            pool.ks if pool.ks is not None else dummy, pool.kz if pool.kz is not None else dummy,
            pool.vs if pool.vs is not None else dummy, pool.vz if pool.vz is not None else dummy,
            pool.table, pool.counts, om, ol, oo,
            q.stride(0), q.stride(1), pool.table.shape[1], total, base, pps, sm_scale,
            KVH=kvh, G=g, GPAD=GP, D=d, P=cache.page, BITS=bits, NG=max(1, d // VALUE_GROUP),
            PS=d if bits >= 8 else d // kpb, PB=d * min(bits, 8) // 8, MASK=(1 << min(bits, 8)) - 1, KPB=kpb,
            num_warps=num_warps)
        base += nsp
    return merge(om, ol, oo, b, kvh, g).to(q.dtype)


def merge(om, ol, oo, b, kvh, g):
    mx = om.max(dim=1, keepdim=True).values
    w = torch.exp(om - mx)
    w = torch.where(torch.isfinite(om), w, torch.zeros_like(w))
    out = (oo * w[..., None]).sum(1) / (ol * w).sum(1)[..., None]
    return out[:, :g].reshape(b, kvh * g, -1)


def naive_decode(q, cache):
    """Unpack the whole cache to FP16, then standard SDPA (the QEvict / HF quantized-cache path)."""
    k, v = cache.dense(q.dtype)
    return F.scaled_dot_product_attention(q[:, :, None, :], k, v, enable_gqa=True)[:, :, 0, :]


def reference_decode(q, cache):
    k, v = cache.dense(torch.float32)
    g = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
    s = torch.einsum("bhd,bhnd->bhn", q.float(), k) * q.shape[-1] ** -0.5
    return torch.einsum("bhn,bhnd->bhd", torch.softmax(s, -1), v)


def assign_bits(b, kvh, n_pages, mix, generator=None, device="cpu"):
    """Random per-(batch, head) placement with exact tier counts; first and last page stay FP16 for tier mixes
    (sinks and the recent window), as in the accuracy runs. mix = [(bits, share), ...] summing to 1."""
    bits = torch.empty(b, kvh, n_pages, dtype=torch.int16)
    for i in range(b):
        for j in range(kvh):
            row = []
            for t, share in mix:
                row += [t] * int(round(share * n_pages))
            row = (row + [mix[-1][0]] * n_pages)[:n_pages]
            perm = torch.randperm(n_pages, generator=generator)
            row = torch.tensor(row, dtype=torch.int16)[perm]
            if len(mix) > 1 and any(t == 16 for t, _ in mix):
                row[0] = row[-1] = 16
            bits[i, j] = row
    return bits.to(device)
