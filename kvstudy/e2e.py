"""Phase 3, experiment A: end-to-end decoding with the fused tiered kernel inside the model.

The cache of every layer is split the way the simulated caches split it (kvstudy.tiered): FP16 sink tokens, a middle
of 32-token pages held as packed pools (kvstudy.kernels.tiered_attn.TieredKV), and an FP16 tail (the residual window
plus every decoded token, preallocated). Decode attention for one new token is
    kernel v2 partials over the packed pages  +  an exact partial over the FP16 tail  ->  one log-sum-exp merge.
Prefill is not changed (FP16, Hugging Face SDPA); pages are quantized right after it (as KIVI does).

Attention paths ("backends") for the same cache:
  fused   kernel v2 reads the packed bytes (ours)
  naive   unpack every page to FP16 each step, then SDPA ("convert back, then attend")
  fp16    a preallocated FP16 cache + SDPA (the strong baseline; no per-step concatenation)

`synthetic_paged` builds packed pools directly from random bytes, so speed and memory can be measured at batch sizes
whose FP16 prefill would not fit; the accuracy path builds them from a real prefill.
"""
import math
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F
from transformers import AttentionInterface
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer

from kvstudy.kernels import tiered_attn as T
from kvstudy.quant import VALUE_GROUP

FUSED = "kvstudy_e2e_fused"
NAIVE = "kvstudy_e2e_naive"
_ACTIVE = ContextVar("kvstudy_e2e_cache", default=None)
SINKS, PAGE, RESIDUAL = 4, 32, 32


# ---- packed pages ------------------------------------------------------------------------------------------------
def _tables(page_bits, bits):
    b, kvh, npg = page_bits.shape
    flat = page_bits.reshape(b * kvh, npg) == bits
    counts = flat.sum(-1).to(torch.int32)
    maxc = max(1, int(counts.max()))
    pos = torch.cumsum(flat.to(torch.int64), -1) - 1
    table = torch.zeros(b * kvh, maxc, dtype=torch.int32, device=page_bits.device)
    rows, cols = torch.nonzero(flat, as_tuple=True)
    table[rows, pos[rows, cols]] = torch.arange(rows.numel(), dtype=torch.int32, device=page_bits.device)
    return table, counts, int(flat.sum())


def synthetic_paged(b, kvh, n_pages, d, mix, device, seed=0):
    """A TieredKV with random packed contents (same layout and byte count as a real one). mix = [(bits, share)]."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    page_bits = T.assign_bits(b, kvh, n_pages, mix, g, device=device)
    obj = T.TieredKV.__new__(T.TieredKV)
    obj.shape, obj.page, obj.d, obj.page_bits, obj.pools = (b, kvh, n_pages * PAGE, d), PAGE, d, page_bits, {}
    ng = max(1, d // VALUE_GROUP)
    for bits in sorted({int(x) for x in torch.unique(page_bits).tolist()}, reverse=True):
        table, counts, m = _tables(page_bits, bits)
        if bits == 16:
            pool = T.Pool(16, (torch.randn(m, PAGE, d, device=device) * 0.5).half(),
                          torch.randn(m, PAGE, d, device=device).half(), table=table, counts=counts)
        else:
            pb = d * bits // 8
            pool = T.Pool(bits, torch.randint(0, 256, (m, PAGE, pb), dtype=torch.uint8, device=device),
                          torch.randint(0, 256, (m, PAGE, pb), dtype=torch.uint8, device=device),
                          (torch.rand(m, d, device=device) * 0.1).half(), (torch.randn(m, d, device=device) * 0.1).half(),
                          (torch.rand(m, PAGE, ng, device=device) * 0.1).half(),
                          (torch.randn(m, PAGE, ng, device=device) * 0.1).half(), table=table, counts=counts)
        pool.select = page_bits == bits
        obj.pools[bits] = pool
    return obj


class PagedPlan:
    """Kernel-v2 launches for one layer's packed pages, planned once (no host sync per step)."""

    def __init__(self, paged, hq, num_warps=4, target_programs=568, num_stages=None, maxnreg=None):
        b, kvh, _, d = paged.shape
        # phase 4: optional compiler options for the register / occupancy sweep (None = Triton's default)
        self.extra = {k: v for k, v in (("num_stages", num_stages), ("maxnreg", maxnreg)) if v is not None}
        self.compiled = None
        self.b, self.kvh, self.g, self.d = b, kvh, hq // kvh, d
        if self.g > T.GP:
            raise ValueError(f"at most {T.GP} query heads per KV head")
        bh = b * kvh
        per_bh = max(1, math.ceil(target_programs / bh))
        self.launches, total = [], 0
        for bits, pool in paged.pools.items():
            maxc = max(1, int(pool.counts.max()))
            pps = max(1, math.ceil(maxc / per_bh))
            nsp = max(1, math.ceil(maxc / pps))
            kd, vd = (pool.kdata, pool.vdata) if bits == 16 else (pool.kdata.view(torch.int32), pool.vdata.view(torch.int32))
            self.launches.append((bits, pool, kd, vd, pps, nsp, total))
            total += nsp
        self.total, self.num_warps = total, num_warps
        dev = paged.page_bits.device
        self.om = torch.empty(bh, total, T.GP, device=dev, dtype=torch.float32)
        self.ol = torch.empty_like(self.om)
        self.oo = torch.empty(bh, total, T.GP, d, device=dev, dtype=torch.float32)
        self.dummy = torch.empty(1, device=dev, dtype=torch.float16)
        self.paged = paged

    def partials(self, q, scale):
        q = q.contiguous()
        bh = self.b * self.kvh
        d = self.d
        compiled = {}
        for bits, pool, kd, vd, pps, nsp, base in self.launches:
            kpb = 1 if bits >= 8 else 8 // bits
            compiled[bits] = T._partial_kernel_v2[(bh, nsp)](
                q, kd, vd,
                pool.ks if pool.ks is not None else self.dummy, pool.kz if pool.kz is not None else self.dummy,
                pool.vs if pool.vs is not None else self.dummy, pool.vz if pool.vz is not None else self.dummy,
                pool.table, pool.counts, self.om, self.ol, self.oo,
                q.stride(0), q.stride(1), pool.table.shape[1], self.total, base, pps, scale,
                KVH=self.kvh, G=self.g, GPAD=T.GP, D=d, P=PAGE, BITS=bits, NG=max(1, d // VALUE_GROUP),
                PS=d if bits >= 8 else d // kpb, PB=d * min(bits, 8) // 8, MASK=(1 << min(bits, 8)) - 1, KPB=kpb,
                num_warps=self.num_warps, **self.extra)
        if self.compiled is None:
            self.compiled = compiled
        return self.om, self.ol, self.oo


def dense_partial(q, k, v, scale):
    """Exact (max, sum, output) of q [B,Hq,D] over FP16 k, v [B,KVH,L,D], padded to the kernel's GP query rows."""
    b, hq, d = q.shape
    kvh = k.shape[1]
    g = hq // kvh
    qg = q.view(b, kvh, g, d).float()
    s = torch.matmul(qg, k.float().transpose(-1, -2)) * scale          # [B,KVH,G,L]
    m = s.amax(-1)
    p = torch.exp(s - m[..., None])
    l = p.sum(-1)
    acc = torch.matmul(p, v.float())                                    # [B,KVH,G,D]
    bh = b * kvh
    mp = torch.full((bh, 1, T.GP), float("-inf"), device=q.device)
    lp = torch.zeros((bh, 1, T.GP), device=q.device)
    ap = torch.zeros((bh, 1, T.GP, d), device=q.device)
    mp[:, 0, :g], lp[:, 0, :g], ap[:, 0, :g] = m.reshape(bh, g), l.reshape(bh, g), acc.reshape(bh, g, d)
    return mp, lp, ap


def dense_partial_masked(q, k, v, valid, scale):
    """dense_partial over a fixed-size FP16 buffer [B,KVH,C,D]; `valid` [C] bool marks the filled slots.
    Shapes never change from step to step, so this can be recorded once in a CUDA graph (phase 4)."""
    b, hq, d = q.shape
    kvh = k.shape[1]
    g = hq // kvh
    qg = q.view(b, kvh, g, d).float()
    s = torch.matmul(qg, k.float().transpose(-1, -2)) * scale
    s = s.masked_fill(~valid, float("-inf"))
    m = s.amax(-1)
    p = torch.exp(s - m[..., None])
    l = p.sum(-1)
    acc = torch.matmul(p, v.float())
    bh = b * kvh
    mp = torch.full((bh, 1, T.GP), float("-inf"), device=q.device)
    lp = torch.zeros((bh, 1, T.GP), device=q.device)
    ap = torch.zeros((bh, 1, T.GP, d), device=q.device)
    mp[:, 0, :g], lp[:, 0, :g], ap[:, 0, :g] = m.reshape(bh, g), l.reshape(bh, g), acc.reshape(bh, g, d)
    return mp, lp, ap


# ---- cache layers -------------------------------------------------------------------------------------------------
def _query_len(arg):
    return int(arg) if isinstance(arg, int) else int(arg.shape[-1] if arg.ndim else arg)


class E2ELayer(DynamicLayer):
    """Packed pages (or none) + a preallocated FP16 tail (sinks, residual window, decoded tokens)."""
    is_croppable = False

    def __init__(self, paged, tail_k, tail_v, tail_len, plan=None):
        super().__init__()
        self.paged, self.plan = paged, plan
        self.n_paged = 0 if paged is None else paged.shape[2]
        self.tail_k, self.tail_v, self.tail_len = tail_k, tail_v, tail_len
        self.dtype, self.device, self.is_initialized = tail_k.dtype, tail_k.device, True
        self.keys = tail_k[:, :, :tail_len]      # for anything in transformers that inspects .keys
        self.values = tail_v[:, :, :tail_len]
        self.graph = None                        # phase 4: (shared length tensor, arange) once graph mode is on

    def update(self, key_states, value_states, *args, **kwargs):
        if self.graph is not None:               # graph mode: write at the GPU-side length, shapes stay fixed
            tlen, _ = self.graph
            self.tail_k.index_copy_(2, tlen, key_states.to(self.tail_k.dtype))
            self.tail_v.index_copy_(2, tlen, value_states.to(self.tail_v.dtype))
            return self.tail_k, self.tail_v
        n = key_states.shape[-2]
        end = self.tail_len + n
        if end > self.tail_k.shape[2]:
            raise RuntimeError("E2E tail buffer is full (increase the decode capacity)")
        self.tail_k[:, :, self.tail_len:end] = key_states
        self.tail_v[:, :, self.tail_len:end] = value_states
        self.tail_len = end
        self.keys, self.values = self.tail_k[:, :, :end], self.tail_v[:, :, :end]
        return self.keys, self.values

    def get_seq_length(self):
        return self.n_paged + self.tail_len

    def get_mask_sizes(self, query_length, *args):
        return self.get_seq_length() + _query_len(query_length), 0

    def get_max_length(self):
        return -1

    def nbytes(self):
        paged = 0 if self.paged is None else self.paged.nbytes()
        return paged, self.tail_k.numel() * self.tail_k.element_size() * 2


class StaticLayer(DynamicLayer):
    """FP16 baseline: one preallocated buffer, written in place, read as a view by SDPA."""
    is_croppable = False

    def __init__(self, k_buf, v_buf, length):
        super().__init__()
        self.k_buf, self.v_buf, self.length = k_buf, v_buf, length
        self.dtype, self.device, self.is_initialized = k_buf.dtype, k_buf.device, True
        self.keys, self.values = k_buf[:, :, :length], v_buf[:, :, :length]
        self.graph = None

    def update(self, key_states, value_states, *args, **kwargs):
        if self.graph is not None:
            tlen, _ = self.graph
            self.k_buf.index_copy_(2, tlen, key_states.to(self.k_buf.dtype))
            self.v_buf.index_copy_(2, tlen, value_states.to(self.v_buf.dtype))
            return self.k_buf, self.v_buf
        n = key_states.shape[-2]
        end = self.length + n
        if end > self.k_buf.shape[2]:
            raise RuntimeError("static buffer is full")
        self.k_buf[:, :, self.length:end] = key_states
        self.v_buf[:, :, self.length:end] = value_states
        self.length = end
        self.keys, self.values = self.k_buf[:, :, :end], self.v_buf[:, :, :end]
        return self.keys, self.values

    def get_seq_length(self):
        return self.length

    def get_mask_sizes(self, query_length, *args):
        return self.get_seq_length() + _query_len(query_length), 0

    def get_max_length(self):
        return -1

    def nbytes(self):
        return 0, self.k_buf.numel() * self.k_buf.element_size() * 2


class E2ECache(DynamicCache):
    def __init__(self, layers):
        try:
            Cache.__init__(self, layers=layers)
        except TypeError:          # transformers versions without the `layers=` constructor
            Cache.__init__(self, layer_class_to_replicate=DynamicLayer)
            self.layers = list(layers)

    def bytes(self):
        paged = dense = 0
        for layer in self.layers:
            p, dn = layer.nbytes()
            paged, dense = paged + p, dense + dn
        return paged, dense

    def enable_graph(self):
        """Phase 4: switch every layer to fixed-shape updates driven by one GPU-side length (all layers share it,
        since every layer holds the same number of tail tokens). Returns that length tensor; the decode step
        advances it on the GPU, so a captured step can be replayed without the CPU touching the cache."""
        first = self.layers[0]
        length = first.tail_len if isinstance(first, E2ELayer) else first.length
        buf = first.tail_k if isinstance(first, E2ELayer) else first.k_buf
        tlen = torch.tensor([length], dtype=torch.long, device=buf.device)
        ar = torch.arange(buf.shape[2], device=buf.device)
        for layer in self.layers:
            layer.graph = (tlen, ar)
            kb, vb = (layer.tail_k, layer.tail_v) if isinstance(layer, E2ELayer) else (layer.k_buf, layer.v_buf)
            kb[:, :, length:].zero_()            # unused slots are masked, but 0 * garbage (NaN) would still be NaN
            vb[:, :, length:].zero_()
        self.tlen = tlen
        return tlen


# ---- attention backends -------------------------------------------------------------------------------------------
def _decode_query(module, query, scaling):
    if query.shape[2] != 1:
        raise ValueError("the e2e backends handle decode steps (one new token) only")
    return query[:, :, 0], (query.shape[-1] ** -0.5 if scaling is None else scaling)


def fused_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    layer = _ACTIVE.get().layers[module.layer_idx]
    q, scale = _decode_query(module, query, scaling)
    b, hq, d = q.shape
    if layer.graph is not None:                 # fixed-shape tail: attend to every slot up to the new token
        tlen, ar = layer.graph
        tk, tv = layer.tail_k, layer.tail_v
        dm, dl, da = dense_partial_masked(q, tk, tv, ar <= tlen, scale)
    else:
        tk, tv = layer.tail_k[:, :, :layer.tail_len], layer.tail_v[:, :, :layer.tail_len]
        dm, dl, da = dense_partial(q, tk, tv, scale)
    if layer.plan is not None:
        om, ol, oo = layer.plan.partials(q, scale)
        dm, dl, da = torch.cat((om, dm), 1), torch.cat((ol, dl), 1), torch.cat((oo, da), 1)
    out = T.merge(dm, dl, da, b, tk.shape[1], hq // tk.shape[1])        # [B, Hq, D]
    return out.to(query.dtype)[:, None], None                           # [B, 1, Hq, D]


def naive_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    layer = _ACTIVE.get().layers[module.layer_idx]
    q, scale = _decode_query(module, query, scaling)
    tk, tv = layer.tail_k[:, :, :layer.tail_len], layer.tail_v[:, :, :layer.tail_len]
    if layer.paged is not None:
        pk, pv = layer.paged.dense(query.dtype)                         # unpack every page, every step
        sink = min(SINKS, tk.shape[2])
        tk = torch.cat((tk[:, :, :sink], pk, tk[:, :, sink:]), 2)
        tv = torch.cat((tv[:, :, :sink], pv, tv[:, :, sink:]), 2)
    out = F.scaled_dot_product_attention(q[:, :, None], tk, tv, scale=scale, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


STATIC = "kvstudy_e2e_static"


def static_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """FP16 baseline in graph mode: SDPA over the whole preallocated buffer, masked by the GPU-side length."""
    layer = _ACTIVE.get().layers[module.layer_idx]
    q, scale = _decode_query(module, query, scaling)
    tlen, ar = layer.graph
    mask = (ar <= tlen)[None, None, None, :]
    out = F.scaled_dot_product_attention(q[:, :, None], layer.k_buf, layer.v_buf, attn_mask=mask, scale=scale,
                                         enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


@contextmanager
def scoped_backend(model, cache, backend):
    """Run model forwards with `backend` (fused / naive / sdpa / static) reading `cache`."""
    if backend == "sdpa":
        yield
        return
    name, fn = {"fused": (FUSED, fused_attention), "naive": (NAIVE, naive_attention),
                "static": (STATIC, static_attention)}[backend]
    AttentionInterface.register(name, fn)
    settings = {}
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None and id(config) not in settings:
            settings[id(config)] = (config, getattr(config, "_attn_implementation", None))
    original = model.config._attn_implementation
    token = _ACTIVE.set(cache)
    try:
        model.set_attn_implementation(name)
        yield
    finally:
        try:
            model.set_attn_implementation(original)
        finally:
            for config, implementation in settings.values():
                config._attn_implementation_internal = implementation
            _ACTIVE.reset(token)


# ---- building caches ----------------------------------------------------------------------------------------------
def split_layout(n):
    """(sinks, pages, residual) token counts, the same layout the simulated caches end a prompt with."""
    s = min(SINKS, n)
    pages = max(0, (n - s - RESIDUAL) // PAGE)
    return s, pages, n - s - pages * PAGE


def layer_from_dense(k, v, mix, capacity, hq, num_warps=4, seed=0, page_bits=None):
    """Real prefill K/V [B,KVH,n,D] -> E2ELayer (mix=None: everything FP16 in the tail, for kernel-free checks)."""
    b, kvh, n, d = k.shape
    s, pages, r = split_layout(n)
    tail_k = torch.empty(b, kvh, s + r + capacity, d, dtype=k.dtype, device=k.device)
    tail_v = torch.empty_like(tail_k)
    if mix is None or pages == 0:
        tail_k = torch.empty(b, kvh, n + capacity, d, dtype=k.dtype, device=k.device)
        tail_v = torch.empty_like(tail_k)
        tail_k[:, :, :n], tail_v[:, :, :n] = k, v
        return E2ELayer(None, tail_k, tail_v, n)
    mid = slice(s, s + pages * PAGE)
    if page_bits is None:
        g = torch.Generator(device="cpu").manual_seed(seed)
        page_bits = T.assign_bits(b, kvh, pages, mix, g, device=k.device)
    paged = T.TieredKV(k[:, :, mid].contiguous(), v[:, :, mid].contiguous(), page_bits, page=PAGE)
    tail_k[:, :, :s], tail_v[:, :, :s] = k[:, :, :s], v[:, :, :s]
    tail_k[:, :, s:s + r], tail_v[:, :, s:s + r] = k[:, :, s + pages * PAGE:], v[:, :, s + pages * PAGE:]
    return E2ELayer(paged, tail_k, tail_v, s + r, PagedPlan(paged, hq, num_warps))


def synthetic_layer(b, kvh, hq, n, d, mix, capacity, device, num_warps=4, seed=0, plan=True):
    """Random cache of n tokens per sequence in the e2e layout (pages packed per `mix`)."""
    s, pages, r = split_layout(n)
    tail_k = (torch.randn(b, kvh, s + r + capacity, d, device=device) * 0.5).half()
    tail_v = torch.randn(b, kvh, s + r + capacity, d, device=device).half()
    if pages == 0:
        return E2ELayer(None, tail_k, tail_v, s + r)
    paged = synthetic_paged(b, kvh, pages, d, mix, device, seed)
    return E2ELayer(paged, tail_k, tail_v, s + r, PagedPlan(paged, hq, num_warps) if plan else None)


def static_layer(b, kvh, n, d, capacity, device, k=None, v=None):
    k_buf = torch.empty(b, kvh, n + capacity, d, dtype=torch.float16 if k is None else k.dtype, device=device)
    v_buf = torch.empty_like(k_buf)
    if k is None:
        k_buf[:, :, :n].normal_(0, 0.5)
        v_buf[:, :, :n].normal_(0, 1.0)
    else:
        k_buf[:, :, :n], v_buf[:, :, :n] = k, v
    return StaticLayer(k_buf, v_buf, n)


def attention_shape(model):
    c = model.config
    kvh = c.num_key_value_heads
    hq = c.num_attention_heads
    d = getattr(c, "head_dim", None) or c.hidden_size // hq
    return c.num_hidden_layers, kvh, hq, d


# ---- driving the model ----------------------------------------------------------------------------------------------
def _logits_kw(model):
    from kvstudy.modelio import _logits_kw as kw
    return kw(model)


@torch.no_grad()
def prefill_kv(model, ids, chunk=2048):
    """FP16 prefill with Hugging Face's own cache; returns ([(K, V) per layer], next token [B,1])."""
    cache = DynamicCache()
    kw = _logits_kw(model)
    out = None
    for start in range(0, ids.shape[1], chunk):
        piece = ids[:, start:start + chunk]
        pos = torch.arange(start, start + piece.shape[1], device=ids.device)[None].expand(ids.shape[0], -1)
        out = model(input_ids=piece, position_ids=pos, past_key_values=cache, use_cache=True, **kw)
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    return kv, nxt


@torch.no_grad()
def decode(model, cache, first, start_pos, steps, backend, eos_ids=None, timed=False):
    """Greedy decode `steps` tokens after `first` [B,1]. Returns (tokens [B, <=steps+1], per-step ms list)."""
    kw = _logits_kw(model)
    tokens, times = [first], []
    nxt = first
    b = first.shape[0]
    with scoped_backend(model, cache, backend):
        for i in range(steps):
            if eos_ids is not None and b == 1 and int(nxt.item()) in eos_ids:
                break
            pos = torch.full((b, 1), start_pos + i, device=first.device, dtype=torch.long)
            if timed:
                torch.cuda.synchronize()
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record()
            out = model(input_ids=nxt, position_ids=pos, past_key_values=cache, use_cache=True, **kw)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            if timed:
                t1.record()
                torch.cuda.synchronize()
                times.append(t0.elapsed_time(t1))
            tokens.append(nxt)
            del out
    return torch.cat(tokens, 1), times


@torch.no_grad()
def decode_graph(model, cache, first, start_pos, steps, backend, capture=True, warmup=2, timed=False):
    """Phase 4: greedy decode with the WHOLE decode step (all layers, MLPs, logits, argmax, cache write, position and
    length updates) recorded once in a CUDA graph and replayed, so the CPU does no per-step work at all.

    backend: "fused" (packed pages + kernel v2 + masked FP16 tail) or "static" (FP16 baseline: one preallocated
    buffer, SDPA with a length mask). capture=False runs the very same step eagerly (used by the CPU tests to check
    the fixed-shape path gives the same tokens as decode()). The first `warmup` steps always run eagerly (they compile
    the Triton kernels and are real decode steps). Returns (tokens [B, steps+1], per-step ms)."""
    if backend not in ("fused", "static"):
        raise ValueError("graph decoding supports the fused and static backends")
    kw = _logits_kw(model)
    b = first.shape[0]
    cache.enable_graph()
    ids = first.clone()
    pos = torch.full((b, 1), start_pos, device=first.device, dtype=torch.long)
    tokens, times = [first], []

    def step():
        out = model(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True, **kw)
        ids.copy_(out.logits[:, -1].argmax(-1, keepdim=True))
        pos.add_(1)
        cache.tlen.add_(1)

    def run(fn):
        if timed:
            torch.cuda.synchronize()
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
        fn()
        if timed:
            t1.record()
            torch.cuda.synchronize()
            times.append(t0.elapsed_time(t1))
        tokens.append(ids.clone())

    with scoped_backend(model, cache, backend):
        n_eager = steps if not capture else min(warmup, steps)
        for _ in range(n_eager):
            run(step)
        if capture and steps > n_eager:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):        # uses its own side stream
                step()                           # recorded, not executed
            torch.cuda.synchronize()
            for _ in range(steps - n_eager):
                run(graph.replay)
    return torch.cat(tokens, 1), times
