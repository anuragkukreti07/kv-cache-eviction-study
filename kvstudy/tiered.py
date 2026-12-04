"""Two-tier KV caches: uniform fake quantization, Random/SnapKV selection and soft eviction.

Every layer stores keys/values in the model dtype plus a per-token tier. Tier-1 ("quantized") tokens
were quantized then dequantized in place (fake quantization), so the persistent tensors keep their
FP16 size; memory figures come from the logical packed-INT byte counts in `summary()`, not the allocator.

Quantization follows KIVI's layout: values per token (groups along head_dim), keys per channel (groups of
`group` demoted tokens). Demoted keys wait in FP16 until a full group exists. Scales and zero points are
FP16, which adds 32 bits per group.

Selection mirrors the H2O-style structure in h2o.py (protected recent half plus ranked old tokens, pruned
after each prefill chunk and decode token), at a granularity of `window` aligned positions. With
`soft_bits=None` unselected tokens are deleted (hard eviction); otherwise they move to the INT tier and
stay attendable. A quantized token never returns to FP16: its original values no longer exist.
SnapKV keeps the full prompt during prefill and selects once from the last `snap_window` prompt queries.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from transformers import AttentionInterface, DynamicCache
from transformers.cache_utils import Cache, DynamicLayer

BACKEND = "kvstudy_tiered"
_ACTIVE_CACHE = ContextVar("kvstudy_tiered_cache", default=None)
POLICIES = {"full", "quant", "recent", "sink_window", "h2o", "random", "snapkv"}


@dataclass(frozen=True)
class TierSpec:
    policy: str = "full"
    budget_tokens: int | None = None   # FP16-tier size; None keeps every token in FP16
    sink_tokens: int = 4
    bits: int | None = None            # INT width of the second tier ("quant" demotes every token)
    soft: bool = False                 # keep unselected tokens at `bits` instead of deleting them
    window: int = 1                    # selection granularity in aligned positions
    group: int = 32
    snap_window: int = 32
    snap_kernel: int = 7
    seed: int = 0
    protect_sinks: bool = False        # h2o/random: also keep the first sink window(s) in FP16

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {sorted(POLICIES)}")
        if self.budget_tokens is not None and self.budget_tokens < 1:
            raise ValueError("budget_tokens must be positive or None")
        if (self.policy == "quant" or self.soft) and self.bits not in (2, 4, 8):
            raise ValueError("quant and soft eviction need bits in {2, 4, 8}")
        if self.policy == "quant" and self.budget_tokens is not None:
            raise ValueError("uniform quantization keeps every token; budget_tokens must be None")
        if self.window < 1 or self.group < 1:
            raise ValueError("window and group must be positive")
        if self.policy == "snapkv" and self.budget_tokens is not None and self.budget_tokens <= self.snap_window:
            raise ValueError("SnapKV budget must exceed its observation window")


def group_size(n, group):
    """Quantization group along an axis of length n; short axes form one group."""
    return group if n % group == 0 else n


def fake_quant(x, bits, dim, group):
    """Asymmetric min/max quantize-then-dequantize in groups of `group` along `dim`."""
    moved = x.movedim(dim, -1).float()
    n = moved.shape[-1]
    g = group_size(n, group)
    shaped = moved.reshape(*moved.shape[:-1], n // g, g)
    levels = 2 ** bits - 1
    lo = shaped.amin(-1, keepdim=True).half().float()
    scale = ((shaped.amax(-1, keepdim=True) - lo) / levels).half().float()
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = ((shaped - lo) / scale).round().clamp(0, levels)
    return (q * scale + lo).reshape(moved.shape).movedim(-1, dim).to(x.dtype)


def quant_bytes_per_element(bits, group):
    """Packed payload plus one FP16 scale and one FP16 zero point per group."""
    return bits / 8 + 4 / group


def _random_scores(positions, seed):
    """Fixed per-position pseudo-random scores, identical across layers and steps."""
    h = (positions * 2654435761 + seed * 40503 + 12345) % 4294967296
    return h.double().div(4294967296).float()


class TieredLayer(DynamicLayer):
    is_croppable = False

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self._clear()

    def _clear(self):
        self.keys = self.values = self.positions = self.scores = self.quantized = None
        self.key_pending = None
        self.obs = None
        self.seen_tokens = self.pending_queries = self.score_updates = 0
        self.prefill_done = False

    def update(self, key_states, value_states, *args, **kwargs):
        if key_states.shape != value_states.shape or key_states.ndim != 4:
            raise ValueError("K/V must have equal [batch, heads, tokens, dim] shapes")
        count = key_states.shape[-2]
        if count < 1:
            raise ValueError("empty KV updates are unsupported")
        if self.pending_queries:
            raise RuntimeError("Tiered candidates must be scored before the next cache update; use _forward")
        if not self.is_initialized:
            self.dtype, self.device = key_states.dtype, key_states.device
            self.is_initialized = True
            self.key_pending = torch.zeros(0, dtype=torch.long, device=key_states.device)
        device = key_states.device
        new_positions = torch.arange(self.seen_tokens, self.seen_tokens + count, device=device)
        new_scores = torch.zeros(count, dtype=torch.float32, device=device)
        new_flags = torch.zeros(count, dtype=torch.bool, device=device)
        if self.keys is None:
            self.keys, self.values = key_states, value_states
            self.positions, self.scores, self.quantized = new_positions, new_scores, new_flags
        else:
            self.keys = torch.cat((self.keys, key_states), dim=-2)
            self.values = torch.cat((self.values, value_states), dim=-2)
            self.positions = torch.cat((self.positions, new_positions))
            self.scores = torch.cat((self.scores, new_scores))
            self.quantized = torch.cat((self.quantized, new_flags))
        self.seen_tokens += count
        self.pending_queries = count
        return self.keys, self.values

    def observe(self, probs):
        """Accumulate a [queries, candidates] head/batch-mean probability matrix, then apply the policy."""
        if not self.pending_queries:
            raise RuntimeError("Tiered layer has no pending attention candidates")
        if probs.ndim != 2 or probs.shape != (self.pending_queries, self.positions.numel()):
            raise ValueError("attention probabilities must be [pending queries, candidates]")
        probs = probs.detach().to(device=self.scores.device, dtype=torch.float32)
        self.scores = self.scores + probs.sum(0)
        if self.spec.policy == "snapkv" and not self.prefill_done:
            rows = probs[-self.spec.snap_window:]
            if self.obs is not None and rows.shape[0] < self.spec.snap_window:
                old = F.pad(self.obs, (0, probs.shape[1] - self.obs.shape[1]))
                rows = torch.cat((old, rows))[-self.spec.snap_window:]
            self.obs = rows
        self.score_updates += 1
        self.pending_queries = 0
        self._apply_policy()

    def end_prefill(self):
        """SnapKV selects once, after the whole prompt (question included) has been seen."""
        self.prefill_done = True
        if self.spec.policy == "snapkv" and self.positions is not None:
            self._settle(self._snapkv_keep())
            self.obs = None

    def _apply_policy(self):
        policy = self.spec.policy
        if policy == "quant":
            self._settle(torch.zeros_like(self.quantized))
        elif policy in {"recent", "sink_window", "h2o", "random"}:
            self._settle(self._fp16_keep())

    def _aligned_from(self, start):
        """First window-aligned position at or after `start` (protected regions never exceed their size)."""
        w = self.spec.window
        return -(-start // w) * w

    def _fp16_keep(self):
        spec, positions = self.spec, self.positions
        fp16 = ~self.quantized
        budget = spec.budget_tokens
        if budget is None or int(fp16.sum()) <= budget:
            return fp16
        if spec.policy == "recent":
            return fp16 & (positions >= self._aligned_from(self.seen_tokens - budget))
        if spec.policy == "sink_window":
            sinks = positions < self._aligned_from(spec.sink_tokens)
            recent_count = budget - int((fp16 & sinks).sum())
            return fp16 & (sinks | (positions >= self._aligned_from(self.seen_tokens - recent_count)))
        recent = positions >= self._aligned_from(self.seen_tokens - max(1, budget // 2))
        keep = fp16 & recent
        if spec.protect_sinks:
            keep |= fp16 & (positions < self._aligned_from(spec.sink_tokens))
        heavy_budget = budget - int(keep.sum())
        candidates = fp16 & ~keep
        if heavy_budget <= 0 or not bool(candidates.any()):
            return keep
        scores = self.scores if spec.policy == "h2o" else _random_scores(positions, spec.seed)
        return keep | self._top_windows(candidates, scores, heavy_budget)

    def _top_windows(self, candidates, scores, budget):
        """Highest summed-score windows among candidates, whole windows only; ties favor earlier windows."""
        index = torch.where(candidates)[0]
        windows = self.positions[index] // self.spec.window
        unique, inverse = torch.unique(windows, sorted=True, return_inverse=True)
        total = torch.zeros(unique.numel(), dtype=torch.float32, device=scores.device)
        total.index_add_(0, inverse, scores[index].float())
        sizes = torch.bincount(inverse, minlength=unique.numel())
        order = torch.argsort(total, descending=True, stable=True)
        chosen = order[torch.cumsum(sizes[order], 0) <= budget]
        selected = torch.zeros_like(candidates)
        selected[index[torch.isin(inverse, chosen)]] = True
        return selected

    def _snapkv_keep(self):
        spec = self.spec
        fp16 = ~self.quantized
        if spec.budget_tokens is None or int(fp16.sum()) <= spec.budget_tokens:
            return fp16
        protected = fp16 & (self.positions >= self.seen_tokens - spec.snap_window)
        votes = self.obs.sum(0)
        pooled = F.avg_pool1d(votes[None, None], spec.snap_kernel, stride=1,
                              padding=spec.snap_kernel // 2, count_include_pad=False)[0, 0]
        candidates = fp16 & ~protected
        return protected | self._top_windows(candidates, pooled, spec.budget_tokens - int(protected.sum()))

    def _settle(self, keep_fp16):
        """Unselected FP16 tokens are deleted (hard) or quantized in place (soft / uniform)."""
        demote = ~self.quantized & ~keep_fp16
        if not bool(demote.any()):
            return
        if self.spec.policy != "quant" and not self.spec.soft:
            keep = torch.where(~demote)[0]
            self.keys = self.keys.index_select(-2, keep)
            self.values = self.values.index_select(-2, keep)
            self.positions = self.positions.index_select(0, keep)
            self.scores = self.scores.index_select(0, keep)
            self.quantized = self.quantized.index_select(0, keep)
            return
        index = torch.where(demote)[0]
        bits, group = self.spec.bits, self.spec.group
        self.values[..., index, :] = fake_quant(self.values[..., index, :], bits, -1, group)
        self.quantized[index] = True
        self.key_pending = torch.cat((self.key_pending, index))
        while self.key_pending.numel() >= group:
            block, self.key_pending = self.key_pending[:group], self.key_pending[group:]
            self.keys[..., block, :] = fake_quant(self.keys[..., block, :], bits, -2, group)

    def logical_bytes(self):
        """Packed bytes: FP16-tier tokens at the model dtype, demoted tokens at `bits` plus group metadata."""
        if self.keys is None:
            return dict(kv_bytes=0, fp16_tokens=0, quant_tokens=0, key_pending_tokens=0)
        b, h, _, d = self.keys.shape
        per_token = b * h * d
        element = self.keys.element_size()
        n_quant = int(self.quantized.sum())
        n_fp16 = self.positions.numel() - n_quant
        n_pending = self.key_pending.numel()
        kv = 2 * n_fp16 * per_token * element + n_pending * per_token * element
        if n_quant:
            bits, group = self.spec.bits, self.spec.group
            kv += (n_quant - n_pending) * per_token * quant_bytes_per_element(bits, group)
            kv += n_quant * per_token * quant_bytes_per_element(bits, group_size(d, group))
        return dict(kv_bytes=kv, fp16_tokens=n_fp16, quant_tokens=n_quant, key_pending_tokens=n_pending)

    def reset(self):
        self._clear()
        self.is_initialized = False


class TieredCache(DynamicCache):
    def __init__(self, spec):
        # Skip DynamicCache's config-derived layer selection deliberately, as EvictionDynamicCache does.
        Cache.__init__(self, layer_class_to_replicate=partial(TieredLayer, spec))
        self.spec = spec
        self.recorder = None

    @property
    def retained_positions(self):
        return self.layers[0].positions if self.layers else None

    @property
    def seen_tokens(self):
        return self.layers[0].seen_tokens if self.layers else 0

    def attention_mask(self, count, device, dtype):
        # The tiered backend builds causal masks from each layer's own positions.
        return None

    def attention_scope(self, model):
        return scoped_tiered_attention(model, self)

    def end_prefill(self):
        for layer in self.layers:
            layer.end_prefill()

    def summary(self):
        kv = position_bytes = score_bytes = flag_bytes = fp16 = quant = 0
        for layer in self.layers:
            counts = layer.logical_bytes()
            kv += counts["kv_bytes"]
            fp16 += counts["fp16_tokens"]
            quant += counts["quant_tokens"]
            for tensor, name in ((layer.positions, "p"), (layer.scores, "s"), (layer.quantized, "q")):
                if tensor is None:
                    continue
                size = tensor.untyped_storage().nbytes()
                if name == "p":
                    position_bytes += size
                elif name == "s":
                    score_bytes += size
                else:
                    flag_bytes += size
        layers = max(1, len(self.layers))
        spec = self.spec
        return dict(kv_bytes=round(kv), storage_bytes=round(kv), storage_mode="logical_packed_bytes",
                    metadata_bytes=position_bytes + score_bytes + flag_bytes, score_bytes=score_bytes,
                    total_storage_bytes=round(kv) + position_bytes + score_bytes + flag_bytes,
                    retained_tokens=int(self.get_seq_length()), seen_tokens=self.seen_tokens,
                    fp16_tokens_mean=fp16 / layers, quant_tokens_mean=quant / layers,
                    policy=spec.policy, budget_tokens=spec.budget_tokens, sink_tokens=spec.sink_tokens,
                    bits=spec.bits, soft=spec.soft, window=spec.window, group=spec.group)


def make_tiered_cache(spec):
    return TieredCache(spec)


def needle_tiers(cache, answer_positions):
    """Fractions of (layer, answer token) pairs kept in FP16, kept quantized, or deleted, plus one label.

    Works for EvictionDynamicCache/H2O layers too (no `quantized` flags means every retained token is FP16).
    """
    counts = dict(fp16=0, quantized=0, deleted=0)
    per_layer = []
    targets = torch.as_tensor(answer_positions)
    for layer in cache.layers:
        positions = layer.positions.detach().cpu()
        flags = getattr(layer, "quantized", None)
        flags = torch.zeros_like(positions, dtype=torch.bool) if flags is None else flags.detach().cpu()
        present = torch.isin(targets, positions)
        quantized = torch.isin(targets, positions[flags])
        layer_counts = dict(fp16=int((present & ~quantized).sum()), quantized=int(quantized.sum()),
                            deleted=int((~present).sum()))
        per_layer.append(layer_counts)
        for key, value in layer_counts.items():
            counts[key] += value
    total = max(1, sum(counts.values()))
    fractions = {key: value / total for key, value in counts.items()}
    if fractions["fp16"] == 1:
        label = "kept_fp16"
    elif fractions["deleted"] == 1:
        label = "deleted"
    elif fractions["deleted"] == 0:
        label = "kept_quantized"
    else:
        label = "partially_deleted"
    return dict(label=label, **{f"{key}_fraction": value for key, value in fractions.items()},
                layers_with_deletion=sum(c["deleted"] > 0 for c in per_layer))


def tiered_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Causal attention over each layer's own absolute positions, reporting probabilities to the layer.

    Same computation as h2o.h2o_attention, but the layer receives the full [queries, candidates]
    head/batch-mean probability matrix (SnapKV needs per-query rows; the trace needs per-chunk mass).
    """
    cache = _ACTIVE_CACHE.get()
    if cache is None:
        raise RuntimeError("Tiered attention requires the scoped _forward cache")
    if dropout or module.training:
        raise ValueError("Tiered evaluation requires model.eval() and zero attention dropout")
    layer = cache.layers[module.layer_idx]
    b, heads, queries, dim = query.shape
    if queries != layer.pending_queries or key.shape[-2] != layer.positions.numel():
        raise ValueError("Tiered query/candidate shapes do not match the layer cache")
    if heads % key.shape[1]:
        raise ValueError("Query heads must be divisible by KV heads")
    group = heads // key.shape[1]
    query_positions = layer.positions[-queries:]
    allowed = layer.positions[None, :] <= query_positions[:, None]
    scale = dim ** -0.5 if scaling is None else scaling
    probs = torch.zeros(queries, key.shape[-2], device=query.device, dtype=torch.float32)
    blocks = []
    for start in range(0, heads, 4):
        end = min(heads, start + 4)
        indices = torch.arange(start, end, device=query.device) // group
        kb = key.index_select(1, indices)
        vb = value.index_select(1, indices)
        logits = torch.matmul(query[:, start:end].float(), kb.float().transpose(-1, -2)) * scale
        logits.masked_fill_(~allowed[None, None, :, :], float("-inf"))
        probabilities = torch.softmax(logits, dim=-1)
        probs += probabilities.detach().sum(dim=(0, 1))
        blocks.append(torch.matmul(probabilities.to(query.dtype), vb))
    probs /= b * heads
    output = torch.cat(blocks, dim=1).transpose(1, 2).contiguous()
    if cache.recorder is not None:
        cache.recorder(module.layer_idx, layer, probs)
    layer.observe(probs)
    return output, None


@contextmanager
def scoped_tiered_attention(model, cache):
    """Switch only this forward to the tiered backend; restore settings on errors (as h2o.py does)."""
    AttentionInterface.register(BACKEND, tiered_attention)
    settings = {}
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None and id(config) not in settings:
            settings[id(config)] = (config, getattr(config, "_attn_implementation", None))
    original = model.config._attn_implementation
    token = _ACTIVE_CACHE.set(cache)
    try:
        model.set_attn_implementation(BACKEND)
        if model.config._attn_implementation != BACKEND:
            raise RuntimeError("This model cannot switch to the tiered attention backend")
        yield
    finally:
        try:
            model.set_attn_implementation(original)
        finally:
            for config, implementation in settings.values():
                config._attn_implementation_internal = implementation
            _ACTIVE_CACHE.reset(token)
