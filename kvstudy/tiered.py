"""Uniform-quantized and tiered (FP16 / INT8 / INT4 / INT3 / INT2 / deleted) KV caches, simulated in FP16.

Values are rounded exactly as the packed kernels store them (kvstudy.quant), then kept in FP16, so accuracy is real
and memory is counted from bit widths (`bytes_ratio` in every summary).

Token layout per layer:   [ sinks (first S tokens, FP16) | pages of P tokens | residual (newest, FP16) ]
  * A page forms when the residual exceeds R + P tokens; it starts in FP16.
  * After every new page the layer re-plans: pages are ranked per KV head by a signal and assigned tiers by share
    (e.g. top 5% FP16, next 20% INT4, rest INT2). A page only ever moves DOWN in precision (a lower tier is
    re-quantized from its current values); like QEvict, a page whose rank rises keeps its lower-precision values.
  * With `cap` (fraction of FP16 bytes), the lowest pages are deleted, the same number in every layer, chosen per
    layer by the mean score over heads, so the count-only attention mask stays valid.

Signals: attn (accumulated attention from the last <=32 queries of every chunk and every decode step, H2O-like),
         knorm (low key norm = important, Devoto et al.), recency (newer = important), random (control).
Uniform = every page at `bits` (sinks and the residual stay FP16, as KIVI keeps a full-precision recent window).
"""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F
from transformers import AttentionInterface
from transformers.cache_utils import DynamicLayer

from kvstudy.quant import fake_quant_keys, fake_quant_values, token_cost

BACKEND = "kvstudy_tiered"
_ACTIVE = ContextVar("kvstudy_tiered_cache", default=None)
SIGNALS = {"attn", "knorm", "recency", "random"}


def tier_plan(spec):
    """[(bits, share), ...] highest precision first; the remainder goes to spec.low_bits."""
    if spec.policy == "uniform":
        return [], spec.bits
    return list(spec.tiers), spec.low_bits


def mix_cost(spec):
    tiers, low = tier_plan(spec)
    rest = 1 - sum(s for _, s in tiers)
    return sum(s * token_cost(b) for b, s in tiers) + rest * token_cost(low)


class TieredLayer(DynamicLayer):
    is_croppable = False

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.positions = None
        self.seen_tokens = 0
        self.n_sink = None
        self.n_pages = 0
        self.page_bits = None      # [B, H, pages] int16
        self.page_static = None    # [B, H, pages] float32 (knorm / recency / random)
        self.tok_score = None      # [B, H, N] float32 (attn signal)
        self.deleted_pages = 0
        self.requantized_pages = 0

    @property
    def wants_scores(self):
        return self.spec.signal == "attn" and (self.spec.policy == "tiered" or self.spec.cap is not None)

    def stored_count(self):
        return 0 if self.keys is None else self.keys.shape[-2]

    def update(self, key_states, value_states, *args, **kwargs):
        if key_states.shape != value_states.shape or key_states.ndim != 4:
            raise ValueError("K/V must have equal [batch, heads, tokens, dim] shapes")
        b, h, count, _ = key_states.shape
        if count == 0:
            raise ValueError("empty KV updates are unsupported")
        if not self.is_initialized:
            self.dtype, self.device = key_states.dtype, key_states.device
            self.is_initialized = True
        new_pos = torch.arange(self.seen_tokens, self.seen_tokens + count, device=key_states.device)
        if self.keys is None:
            self.keys, self.values, self.positions = key_states, value_states, new_pos
            if self.wants_scores:
                self.tok_score = torch.zeros(b, h, count, device=key_states.device, dtype=torch.float32)
        else:
            self.keys = torch.cat((self.keys, key_states), dim=-2)
            self.values = torch.cat((self.values, value_states), dim=-2)
            self.positions = torch.cat((self.positions, new_pos))
            if self.wants_scores:
                zeros = torch.zeros(b, h, count, device=key_states.device, dtype=torch.float32)
                self.tok_score = torch.cat((self.tok_score, zeros), dim=-1)
        self.seen_tokens += count
        return self.keys, self.values

    # ---- called by the attention backend after this layer's attention -----------------------------------
    def after_attention(self, scores=None):
        if scores is not None and self.tok_score is not None:
            self.tok_score += scores
        if self.n_sink is None:
            self.n_sink = min(self.spec.sink_tokens, self.stored_count())
        p, r = self.spec.page, self.spec.residual
        formed = False
        while self.stored_count() - self.n_sink - self.n_pages * p >= r + p:
            self._form_page()
            formed = True
        if formed:
            self._plan()

    def _region(self, tensor):
        b, h, _, d = tensor.shape
        start = self.n_sink
        return tensor[:, :, start:start + self.n_pages * self.spec.page].view(b, h, self.n_pages, self.spec.page, d)

    def _form_page(self):
        p = self.spec.page
        start = self.n_sink + self.n_pages * p
        b, h = self.keys.shape[:2]
        dev = self.keys.device
        sig = self.spec.signal
        if sig == "knorm":
            static = -self.keys[:, :, start:start + p].float().norm(dim=-1).mean(-1)
        elif sig == "recency":
            static = torch.full((b, h), float(self.positions[start]), device=dev)
        elif sig == "random":
            g = torch.Generator(device="cpu").manual_seed(1_000_003 * (self.spec.seed + 1) + int(self.positions[start]))
            static = torch.rand((b, h), generator=g).to(dev)
        else:
            static = torch.zeros((b, h), device=dev)
        bits = torch.full((b, h, 1), 16, dtype=torch.int16, device=dev)
        if self.page_bits is None:
            self.page_bits, self.page_static = bits, static[..., None]
        else:
            self.page_bits = torch.cat((self.page_bits, bits), dim=-1)
            self.page_static = torch.cat((self.page_static, static[..., None]), dim=-1)
        self.n_pages += 1

    def _page_scores(self):
        if self.tok_score is not None:
            return self._region(self.tok_score.unsqueeze(-1)).squeeze(-1).mean(-1)
        return self.page_static

    def _plan(self):
        spec, p = self.spec, self.spec.page
        scores = self._page_scores()
        if spec.cap is not None:
            fixed = self.stored_count() - self.n_pages * p          # sinks + residual, FP16
            budget = spec.cap * self.seen_tokens - fixed
            keep = int(max(0, min(self.n_pages, budget // (p * mix_cost(spec)))))
            if keep < self.n_pages:
                self._delete_pages(scores, keep)
                scores = self._page_scores()
        if self.n_pages == 0:
            return
        tiers, low = tier_plan(spec)
        desired = torch.full_like(self.page_bits, low)
        assigned = torch.zeros_like(self.page_bits, dtype=torch.bool)
        for bits, share in tiers:
            # a tier's slots go to the best-ranked pages that can still hold that precision (a page is never
            # promoted: once rounded, the detail is gone), so the tier shares are met as new pages arrive
            n = min(self.n_pages, int(round(share * self.n_pages)))
            if n == 0:
                continue
            eligible = (self.page_bits >= bits) & ~assigned
            masked = scores.float().masked_fill(~eligible, float("-inf"))
            pick = torch.zeros_like(eligible)
            pick.scatter_(-1, masked.topk(n, dim=-1).indices, True)
            pick &= eligible
            desired[pick] = bits
            assigned |= pick
        final = torch.minimum(desired, self.page_bits)
        change = final < self.page_bits
        if bool(change.any()):
            kreg, vreg = self._region(self.keys), self._region(self.values)
            for bits in torch.unique(final[change]).tolist():
                m = change & (final == bits)
                kreg[m] = fake_quant_keys(kreg[m], int(bits))
                vreg[m] = fake_quant_values(vreg[m], int(bits), group=min(32, vreg.shape[-1]))
                self.requantized_pages += int(m.sum())
            self.page_bits = final

    def _delete_pages(self, scores, keep):
        p = self.spec.page
        agg = scores.float().mean(dim=(0, 1))
        kept = torch.topk(agg, keep).indices.sort().values if keep > 0 else agg.new_zeros(0, dtype=torch.long)
        dev = self.keys.device
        tokens = (self.n_sink + kept[:, None] * p + torch.arange(p, device=dev)[None, :]).reshape(-1)
        tail = torch.arange(self.n_sink + self.n_pages * p, self.stored_count(), device=dev)
        idx = torch.cat((torch.arange(self.n_sink, device=dev), tokens, tail))
        self.keys = self.keys.index_select(-2, idx)
        self.values = self.values.index_select(-2, idx)
        self.positions = self.positions.index_select(0, idx)
        if self.tok_score is not None:
            self.tok_score = self.tok_score.index_select(-1, idx)
        self.page_bits = self.page_bits.index_select(-1, kept)
        self.page_static = self.page_static.index_select(-1, kept)
        self.deleted_pages += self.n_pages - keep
        self.n_pages = keep

    # ---- accounting -------------------------------------------------------------------------------------
    def token_units(self):
        """FP16-token equivalents stored, averaged over batch and heads."""
        if self.keys is None:
            return 0.0
        fp16 = self.stored_count() - self.n_pages * self.spec.page
        if self.n_pages == 0:
            return float(fp16)
        costs = self.page_bits.float().clone()
        for bits in torch.unique(self.page_bits).tolist():
            costs[self.page_bits == bits] = token_cost(int(bits))
        return fp16 + float(costs.sum(-1).mean()) * self.spec.page

    def bits_of(self, positions):
        """{bits: count} over heads for each requested absolute position (-1 = deleted)."""
        out = {}
        if self.keys is None:
            return out
        h = self.keys.shape[1]
        where = {int(pos): i for i, pos in enumerate(self.positions.tolist())}
        for pos in positions:
            i = where.get(int(pos))
            if i is None:
                out[-1] = out.get(-1, 0) + h
                continue
            page = (i - self.n_sink) // self.spec.page
            if i < self.n_sink or page >= self.n_pages:
                out[16] = out.get(16, 0) + h
                continue
            for bits in self.page_bits[0, :, page].tolist():
                out[int(bits)] = out.get(int(bits), 0) + 1
        return out

    def reset(self):
        self.keys = self.values = self.positions = self.page_bits = self.page_static = self.tok_score = None
        self.seen_tokens = self.n_pages = self.deleted_pages = self.requantized_pages = 0
        self.n_sink = None
        self.is_initialized = False


def tiered_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    cache = _ACTIVE.get()
    if cache is None:
        raise RuntimeError("tiered attention requires the scoped cache")
    if dropout or module.training:
        raise ValueError("evaluation requires model.eval() and zero attention dropout")
    layer = cache.layers[module.layer_idx]
    q, n = query.shape[2], key.shape[-2]
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    allowed = torch.ones(q, n, dtype=torch.bool, device=query.device)
    allowed[:, n - q:] = torch.ones(q, q, dtype=torch.bool, device=query.device).tril()
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed[None, None], scale=scale,
                                         enable_gqa=True)
    scores = None
    if layer.wants_scores:
        b, heads, _, _ = query.shape
        kvh = key.shape[1]
        w = min(32, q)
        logits = torch.matmul(query[:, :, -w:].float(), key.float().repeat_interleave(heads // kvh, dim=1).transpose(-1, -2))
        logits = logits * scale
        logits.masked_fill_(~allowed[-w:][None, None], float("-inf"))
        scores = torch.softmax(logits, dim=-1).sum(dim=2).view(b, kvh, heads // kvh, n).mean(dim=2)
    layer.after_attention(scores)
    return out.transpose(1, 2).contiguous(), None


@contextmanager
def scoped_tiered_attention(model, cache):
    AttentionInterface.register(BACKEND, tiered_attention)
    settings = {}
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None and id(config) not in settings:
            settings[id(config)] = (config, getattr(config, "_attn_implementation", None))
    original = model.config._attn_implementation
    token = _ACTIVE.set(cache)
    try:
        model.set_attn_implementation(BACKEND)
        yield
    finally:
        try:
            model.set_attn_implementation(original)
        finally:
            for config, implementation in settings.values():
                config._attn_implementation_internal = implementation
            _ACTIVE.reset(token)
