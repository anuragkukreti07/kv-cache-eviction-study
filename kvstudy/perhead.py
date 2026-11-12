"""Per-head eviction policies: Random (control), K-norm and SnapKV-style.

All three keep the same NUMBER of tokens in every layer and head, so one attention mask that depends only on
counts (every retained token is older than the current chunk; causal inside the chunk) is valid for every layer.

- random:  keep a uniformly random subset of the candidates; the same subset in every layer and head
           (seeded by the number of tokens seen), resampled at every prune. A control any policy must beat.
- knorm:   per KV head, keep the tokens whose keys have the smallest L2 norm (Devoto et al., EMNLP 2024:
           low key norm goes with high attention). Needs no attention scores, so it works with fast kernels.
           Pruned after every prefill chunk and decode token, like the recent/sink policies.
- snapkv:  SnapKV-style (Li et al., NeurIPS 2024). The cache is NOT pruned while the prompt is read; at the end
           of the prompt, the last `window` queries (usually the question) score every earlier token, scores are
           averaged over the query heads of each KV head and smoothed with a 1-D average pool, and each KV head
           keeps the top tokens plus the observation window. Decode then appends without pruning, as in SnapKV.
           For perplexity (no question), the same selection runs after every chunk, using that chunk's last
           `window` tokens. This is an adaptation, labelled "snapkv_style" in results.
- snapkv + bits (phase 2b, "select then quantize"): after each SnapKV selection the kept tokens OLDER than the
           observation window are rounded to `bits` in the KIVI layout of kvstudy.quant (keys per channel over
           groups of 32 kept tokens of one head, values per token in groups of 32 channels); the window and later
           decode tokens stay FP16. A token is rounded once (a flag follows it through later selections), so
           perplexity and follow-up questions do not round twice. Bytes are counted from bit widths.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F
from transformers import AttentionInterface
from transformers.cache_utils import DynamicLayer

SNAPKV_BACKEND = "kvstudy_snapkv_style"
_ACTIVE_CACHE = ContextVar("kvstudy_snapkv_cache", default=None)


class PerHeadLayer(DynamicLayer):
    """Keys/values [B, H, N, D] with absolute positions [B, H, N]; heads may keep different positions."""
    is_croppable = False

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.head_positions = None
        self.seen_tokens = 0
        self.prunes = 0
        self.qflag = None          # [B, H, N] bool: token already rounded (snapkv + bits)

    # ---- bookkeeping -------------------------------------------------------------------------------
    @property
    def positions(self):
        """Union of positions kept by any head of batch item 0 (used for needle-retention checks)."""
        if self.head_positions is None:
            return None
        return torch.unique(self.head_positions[0].reshape(-1), sorted=True)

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
        new_pos = new_pos.view(1, 1, count).expand(b, h, count)
        new_q = torch.zeros(b, h, count, dtype=torch.bool, device=key_states.device)
        if self.keys is None:
            keys, values, pos = key_states, value_states, new_pos
            self.qflag = new_q
        else:
            keys = torch.cat((self.keys, key_states), dim=-2)
            values = torch.cat((self.values, value_states), dim=-2)
            pos = torch.cat((self.head_positions, new_pos), dim=-1)
            self.qflag = torch.cat((self.qflag, new_q), dim=-1)
        self.seen_tokens += count
        self.keys, self.values, self.head_positions = keys, values, pos
        budget = self.spec.budget_tokens
        if self.spec.policy in ("random", "knorm") and budget is not None and keys.shape[-2] > budget:
            if self.spec.policy == "random":
                idx = self._random_indices(keys.shape[-2], budget, b, h, keys.device)
            else:
                idx = self._knorm_indices(keys, budget)
            self.prune(idx)
        # Current queries attend to every candidate; only the stored state is bounded.
        return keys, values

    def _random_indices(self, size, budget, b, h, device):
        g = torch.Generator(device="cpu").manual_seed(1_000_003 * (self.spec.seed + 1) + self.seen_tokens)
        chosen = torch.randperm(size, generator=g)[:budget].sort().values.to(device)
        return chosen.view(1, 1, budget).expand(b, h, budget)

    @staticmethod
    def _knorm_indices(keys, budget):
        norms = keys.float().norm(dim=-1)                      # [B, H, N]
        idx = torch.topk(norms, budget, dim=-1, largest=False, sorted=False).indices
        return idx.sort(dim=-1).values

    def prune(self, idx):
        """Keep idx [B, H, K] (chronological per head) in fresh allocations, so evicted memory is freed."""
        d = self.keys.shape[-1]
        gather = idx.unsqueeze(-1).expand(-1, -1, -1, d)
        self.keys = torch.gather(self.keys, 2, gather).contiguous()
        self.values = torch.gather(self.values, 2, gather).contiguous()
        self.head_positions = torch.gather(self.head_positions, 2, idx).contiguous()
        self.qflag = torch.gather(self.qflag, 2, idx).contiguous()
        self.prunes += 1

    def quantize_old(self, window):
        """Round every kept token older than the last `window` tokens that is not rounded yet (snapkv + bits)."""
        from kvstudy.quant import fake_quant_keys, fake_quant_values
        bits = self.spec.bits
        n = self.stored_count()
        end = n - window
        if bits is None or end <= 0:
            return
        b, h, _, d = self.keys.shape
        group = 32
        for i in range(b):
            for j in range(h):
                idx = torch.nonzero(~self.qflag[i, j, :end], as_tuple=False).squeeze(-1)
                t = idx.numel()
                if t == 0:
                    continue
                k = self.keys[i, j, idx]
                v = self.values[i, j, idx]
                full = t // group * group
                kq, vq = torch.empty_like(k), torch.empty_like(v)
                if full:
                    kq[:full] = fake_quant_keys(k[:full].view(-1, group, d), bits).reshape(full, d).to(k.dtype)
                    vq[:full] = fake_quant_values(v[:full].view(-1, group, d), bits, group=min(32, d)).reshape(full, d).to(v.dtype)
                if full < t:
                    kq[full:] = fake_quant_keys(k[full:][None], bits)[0].to(k.dtype)
                    vq[full:] = fake_quant_values(v[full:][None], bits, group=min(32, d))[0].to(v.dtype)
                self.keys[i, j, idx] = kq
                self.values[i, j, idx] = vq
                self.qflag[i, j, idx] = True

    def token_units(self):
        """FP16-token equivalents stored per head (rounded tokens cost token_cost(bits))."""
        from kvstudy.quant import token_cost
        if self.keys is None:
            return 0.0
        n = self.stored_count()
        if self.spec.bits is None or self.qflag is None:
            return float(n)
        rounded = float(self.qflag.float().sum(-1).mean())
        return (n - rounded) + rounded * token_cost(self.spec.bits)

    def reset(self):
        self.keys = self.values = self.head_positions = self.qflag = None
        self.seen_tokens = self.prunes = 0
        self.is_initialized = False


def count_mask(n_old, count, device, dtype):
    """Additive mask [1, 1, count, n_old + count]: all retained tokens visible, causal inside the chunk."""
    allowed = torch.ones(count, n_old + count, dtype=torch.bool, device=device)
    allowed[:, n_old:] = torch.ones(count, count, dtype=torch.bool, device=device).tril()
    mask = torch.zeros(allowed.shape, device=device, dtype=dtype)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)
    return mask[None, None]


# ---- SnapKV-style attention backend --------------------------------------------------------------------
def snapkv_select(query, key, budget, window, kernel, scale):
    """Indices [B, KVH, K] to keep. query [B, H, Q, D] (current chunk), key [B, KVH, N, D] (all candidates)."""
    b, heads, q, d = query.shape
    kvh, n = key.shape[1], key.shape[-2]
    group = heads // kvh
    w = max(1, min(window, q, budget // 2))
    keep_old = budget - w
    qw = query[:, :, -w:].float()
    kk = key.float().repeat_interleave(group, dim=1)
    logits = torch.matmul(qw, kk.transpose(-1, -2)) * scale          # [B, H, w, N]
    qpos = torch.arange(n - w, n, device=key.device)
    allowed = torch.arange(n, device=key.device)[None, :] <= qpos[:, None]
    logits.masked_fill_(~allowed[None, None], float("-inf"))
    probs = torch.softmax(logits, dim=-1).sum(dim=2)                   # [B, H, N]
    probs = probs.view(b, kvh, group, n).mean(dim=2)                   # [B, KVH, N]
    if kernel > 1:
        probs = F.avg_pool1d(probs.reshape(b * kvh, 1, n), kernel_size=kernel, stride=1,
                             padding=kernel // 2, count_include_pad=False).reshape(b, kvh, n)
    old = probs[..., : n - w]
    top = torch.topk(old, keep_old, dim=-1).indices if keep_old > 0 else old.new_zeros((b, kvh, 0), dtype=torch.long)
    recent = torch.arange(n - w, n, device=key.device).view(1, 1, w).expand(b, kvh, w)
    return torch.cat((top, recent), dim=-1).sort(dim=-1).values


def snapkv_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    cache = _ACTIVE_CACHE.get()
    if cache is None:
        raise RuntimeError("SnapKV-style attention requires the scoped cache")
    if dropout or module.training:
        raise ValueError("SnapKV-style evaluation requires model.eval() and zero attention dropout")
    layer = cache.layers[module.layer_idx]
    q, n = query.shape[2], key.shape[-2]
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    # Every candidate older than the chunk is visible; causal inside the chunk (bottom-right aligned).
    allowed = torch.ones(q, n, dtype=torch.bool, device=query.device)
    allowed[:, n - q:] = torch.ones(q, q, dtype=torch.bool, device=query.device).tril()
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed[None, None], scale=scale,
                                         enable_gqa=True)
    budget = cache.spec.budget_tokens
    if cache.compress_now and budget is not None and n > budget:
        idx = snapkv_select(query, key, budget, cache.spec.snapkv_window, cache.spec.snapkv_kernel, scale)
        layer.prune(idx)
    if cache.compress_now and cache.spec.bits is not None:
        # the observation window (as snapkv_select keeps it) stays FP16, like KIVI's full-precision recent window
        w = max(1, min(cache.spec.snapkv_window, q, (budget or n) // 2))
        layer.quantize_old(w)
    return out.transpose(1, 2).contiguous(), None


@contextmanager
def scoped_snapkv_attention(model, cache):
    """Switch only this forward to the SnapKV-style backend; restore settings even on errors."""
    AttentionInterface.register(SNAPKV_BACKEND, snapkv_attention)
    settings = {}
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None and id(config) not in settings:
            settings[id(config)] = (config, getattr(config, "_attn_implementation", None))
    original = model.config._attn_implementation
    token = _ACTIVE_CACHE.set(cache)
    try:
        model.set_attn_implementation(SNAPKV_BACKEND)
        if model.config._attn_implementation != SNAPKV_BACKEND:
            raise RuntimeError("This model cannot switch to the SnapKV-style attention backend")
        yield
    finally:
        try:
            model.set_attn_implementation(original)
        finally:
            for config, implementation in settings.values():
                config._attn_implementation_internal = implementation
            _ACTIVE_CACHE.reset(token)
