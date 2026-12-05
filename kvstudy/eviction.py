"""Full-precision KV caches with physical eviction policies."""
from dataclasses import dataclass
from functools import partial

import torch
from transformers import DynamicCache
from transformers.cache_utils import Cache, DynamicLayer


POLICIES = {"full", "recent", "sink_window", "h2o", "random", "knorm", "snapkv", "uniform", "tiered"}
QUANT_POLICIES = {"uniform", "tiered"}
PER_HEAD_POLICIES = {"random", "knorm", "snapkv"}


@dataclass(frozen=True)
class EvictionSpec:
    policy: str = "full"
    budget_tokens: int | None = None
    sink_tokens: int = 4
    seed: int = 0               # random policy
    snapkv_window: int = 32     # snapkv: observation window (last prompt tokens)
    snapkv_kernel: int = 5      # snapkv: 1-D average-pool kernel over token scores
    # uniform / tiered (simulated low-bit caches, kvstudy.tiered)
    bits: int | None = None     # uniform: bits of every page
    tiers: tuple = ()           # tiered: ((bits, share), ...) highest first; the rest is low_bits
    low_bits: int = 2
    cap: float | None = None    # optional byte cap as a fraction of FP16; lowest pages are deleted
    signal: str = "attn"        # attn | knorm | recency | random
    page: int = 32
    residual: int = 32

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {sorted(POLICIES)}")
        if self.snapkv_window < 1 or self.snapkv_kernel < 1 or self.snapkv_kernel % 2 == 0:
            raise ValueError("snapkv_window must be positive and snapkv_kernel a positive odd number")
        if self.budget_tokens is not None and self.budget_tokens < 1:
            raise ValueError("budget_tokens must be positive or None")
        if self.sink_tokens < 0:
            raise ValueError("sink_tokens must be nonnegative")
        if (self.policy == "sink_window" and self.budget_tokens is not None
                and self.sink_tokens >= self.budget_tokens):
            raise ValueError("sink_tokens must leave at least one recent-token slot")
        if self.policy == "full" and self.budget_tokens is not None:
            raise ValueError("full policy requires budget_tokens=None")
        if self.policy not in QUANT_POLICIES and self.bits is not None:
            if self.policy != "snapkv" or self.bits not in (2, 3, 4, 8):
                raise ValueError("bits apply to uniform/tiered caches, or to snapkv (select then quantize) as 2/3/4/8")
        if self.policy in QUANT_POLICIES:
            from kvstudy.tiered import SIGNALS
            if self.budget_tokens is not None:
                raise ValueError("uniform/tiered caches are sized by bits, not budget_tokens")
            if self.policy == "uniform" and self.bits not in (2, 3, 4, 8):
                raise ValueError("uniform requires bits in 2, 3, 4, 8")
            if self.policy == "tiered":
                bits = [b for b, _ in self.tiers]
                if not self.tiers or any(b not in (16, 8, 4, 3) for b in bits) or bits != sorted(bits, reverse=True):
                    raise ValueError("tiers must list (bits, share) from high to low precision, bits in 16/8/4/3")
                if any(not 0 <= s <= 1 for _, s in self.tiers) or sum(s for _, s in self.tiers) > 1 + 1e-9:
                    raise ValueError("tier shares must lie in [0, 1] and sum to at most 1")
                if self.low_bits not in (2, 3, 4, 8) or self.low_bits >= min(bits):
                    raise ValueError("low_bits must be below every listed tier")
            if self.signal not in SIGNALS:
                raise ValueError(f"signal must be one of {sorted(SIGNALS)}")
            if self.cap is not None and not 0 < self.cap <= 1:
                raise ValueError("cap must be a fraction in (0, 1]")
            if self.page < 16 or self.residual < 1:
                raise ValueError("page must be >= 16 tokens and residual positive")


def _keep_indices(positions, spec):
    budget = spec.budget_tokens
    if spec.policy == "full" or budget is None or positions.numel() <= budget:
        return torch.arange(positions.numel(), device=positions.device)
    if spec.policy == "recent":
        return torch.arange(positions.numel() - budget, positions.numel(), device=positions.device)
    sink = positions < spec.sink_tokens
    recent_count = budget - int(sink.sum())
    recent = torch.arange(positions.numel(), device=positions.device) >= positions.numel() - recent_count
    return torch.where(sink | recent)[0]


class EvictionLayer(DynamicLayer):
    is_croppable = False

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.positions = None
        self.seen_tokens = 0

    def update(self, key_states, value_states, *args, **kwargs):
        if key_states.shape != value_states.shape or key_states.ndim != 4:
            raise ValueError("K/V must have equal [batch, heads, tokens, dim] shapes")
        count = key_states.shape[-2]
        if count == 0:
            raise ValueError("empty KV updates are unsupported")
        if not self.is_initialized:
            self.dtype, self.device = key_states.dtype, key_states.device
            self.is_initialized = True
        start = self.seen_tokens
        new_positions = torch.arange(start, start + count, device=key_states.device)
        if self.keys is None:
            keys, values, positions = key_states, value_states, new_positions
        else:
            old_k, old_v = self.keys, self.values
            keys = torch.cat((old_k, key_states), dim=-2)
            values = torch.cat((old_v, value_states), dim=-2)
            positions = torch.cat((self.positions, new_positions))
        keep = _keep_indices(positions, self.spec)
        self.positions = positions.index_select(0, keep)
        # index_select owns its allocation; a view could retain evicted backing storage.
        self.keys, self.values = keys.index_select(-2, keep), values.index_select(-2, keep)
        self.seen_tokens += count
        # Current queries see the complete candidate list, constrained by the
        # caller's absolute-position causal/retention mask. Stored state is bounded.
        return keys, values

    def reset(self):
        self.keys = self.values = self.positions = None
        self.seen_tokens = 0
        self.is_initialized = False


class EvictionDynamicCache(DynamicCache):
    def __init__(self, spec):
        # Skip DynamicCache's config-derived layer selection deliberately.
        if spec.policy == "h2o":
            from kvstudy.h2o import H2OLayer
            layer_class = H2OLayer
        elif spec.policy in QUANT_POLICIES:
            from kvstudy.tiered import TieredLayer
            layer_class = TieredLayer
        elif spec.policy in PER_HEAD_POLICIES:
            from kvstudy.perhead import PerHeadLayer
            layer_class = PerHeadLayer
        else:
            layer_class = EvictionLayer
        Cache.__init__(self, layer_class_to_replicate=partial(layer_class, spec))
        self.spec = spec
        self.compress_now = True   # snapkv: callers set False while a prompt is still being read

    @property
    def retained_positions(self):
        return self.layers[0].positions if self.layers else None

    @property
    def seen_tokens(self):
        return self.layers[0].seen_tokens if self.layers else 0

    def attention_mask(self, count, device, dtype):
        """Explicit 4D additive mask; columns match update()'s returned K/V."""
        if self.spec.policy == "h2o":
            # The custom backend creates causal masks from each layer's own positions.
            return None
        if self.spec.policy in QUANT_POLICIES:
            return None   # the tiered backend builds its own count-only mask
        if self.spec.policy in PER_HEAD_POLICIES:
            # Every layer keeps the same number of tokens, all older than this chunk: a count-only mask.
            from kvstudy.perhead import count_mask
            n_old = self.layers[0].stored_count() if self.layers else 0
            return count_mask(n_old, count, device, dtype)
        query = torch.arange(self.seen_tokens, self.seen_tokens + count, device=device)
        old = self.retained_positions
        candidates = query if old is None else torch.cat((old, query))
        allowed = candidates[None, :] <= query[:, None]
        if self.spec.policy != "full" and self.spec.budget_tokens is not None:
            sinks = self.spec.sink_tokens if self.spec.policy == "sink_window" else 0
            # Before all sink positions exist, their unused slots remain available.
            sink_count = torch.minimum(query + 1, torch.full_like(query, sinks))
            window = self.spec.budget_tokens - sink_count
            recent = candidates[None, :] > query[:, None] - window[:, None]
            allowed &= (candidates[None, :] < sinks) | recent
        mask = torch.zeros(allowed.shape, device=device, dtype=dtype)
        mask.masked_fill_(~allowed, torch.finfo(dtype).min)
        return mask[None, None, :, :]

    def summary(self):
        kv_bytes = position_bytes = score_bytes = 0
        for layer in self.layers:
            for tensor in (layer.keys, layer.values):
                if tensor is not None:
                    kv_bytes += tensor.untyped_storage().nbytes()
            positions = getattr(layer, "head_positions", None)
            if positions is None:
                positions = layer.positions
            if positions is not None:
                position_bytes += positions.untyped_storage().nbytes()
            scores = getattr(layer, "scores", None)
            if scores is not None:
                score_bytes += scores.untyped_storage().nbytes()
        result = dict(storage_bytes=kv_bytes, kv_bytes=kv_bytes, metadata_bytes=position_bytes + score_bytes,
                    total_storage_bytes=kv_bytes + position_bytes + score_bytes,
                    retained_tokens=int(self.get_seq_length()), seen_tokens=self.seen_tokens,
                    policy=self.spec.policy, budget_tokens=self.spec.budget_tokens,
                    sink_tokens=self.spec.sink_tokens)
        if self.spec.policy == "h2o":
            result.update(algorithm_label="h2o_style", score_bytes=score_bytes,
                          recent_tokens=None if self.spec.budget_tokens is None else max(1, self.spec.budget_tokens // 2),
                          score_updates=sum(layer.score_updates for layer in self.layers),
                          scored_queries=sum(layer.scored_queries for layer in self.layers),
                          selection_granularity="after_each_prefill_chunk_and_decode_token",
                          aggregation="per_layer_mean_batch_and_query_heads",
                          position_diagnostics="layer_zero_only")
        if self.spec.policy in PER_HEAD_POLICIES:
            result.update(algorithm_label={"random": "random", "knorm": "knorm",
                                           "snapkv": "snapkv_style"}[self.spec.policy],
                          selection="per_kv_head" if self.spec.policy != "random" else "shared_random_subset",
                          prunes=sum(getattr(layer, "prunes", 0) for layer in self.layers),
                          position_diagnostics="layer_zero_union_over_heads")
            if self.spec.policy == "snapkv":
                result.update(snapkv_window=self.spec.snapkv_window, snapkv_kernel=self.spec.snapkv_kernel)
                if self.spec.bits is not None:
                    units = [layer.token_units() for layer in self.layers]
                    rounded = [float(layer.qflag.float().mean()) for layer in self.layers if layer.qflag is not None]
                    result.update(algorithm_label="snapkv_quant", bits=self.spec.bits,
                                  bytes_ratio=(sum(units) / len(units) / max(1, self.seen_tokens)) if units else None,
                                  rounded_share=(sum(rounded) / len(rounded)) if rounded else None,
                                  storage_note="simulated: kept tokens rounded as packed, stored in FP16; bytes_ratio counts bits")
        if self.spec.policy in QUANT_POLICIES:
            units = [layer.token_units() for layer in self.layers]
            seen = max(1, self.seen_tokens)
            hist = {}
            for layer in self.layers:
                if layer.page_bits is not None:
                    for bits in torch.unique(layer.page_bits).tolist():
                        hist[str(int(bits))] = hist.get(str(int(bits)), 0) + int((layer.page_bits == bits).sum())
            total = sum(hist.values()) or 1
            result.update(algorithm_label=self.spec.policy, bits=self.spec.bits, tiers=[list(t) for t in self.spec.tiers],
                          low_bits=self.spec.low_bits, cap=self.spec.cap, signal=self.spec.signal,
                          page=self.spec.page, residual=self.spec.residual,
                          bytes_ratio=(sum(units) / len(units) / seen) if units else None,
                          page_bits_share={k: v / total for k, v in sorted(hist.items())},
                          deleted_pages=sum(layer.deleted_pages for layer in self.layers),
                          requantized_pages=sum(layer.requantized_pages for layer in self.layers),
                          storage_note="simulated: values rounded as packed, stored in FP16; bytes_ratio counts bits")
        return result

    def position_bits(self, positions):
        """Share of (layer, head) copies of the given positions stored at each precision; -1 = deleted."""
        if self.spec.policy not in QUANT_POLICIES:
            return None
        counts = {}
        for layer in self.layers:
            for bits, c in layer.bits_of(positions).items():
                counts[bits] = counts.get(bits, 0) + c
        total = sum(counts.values()) or 1
        return {str(k): v / total for k, v in sorted(counts.items())}


def make_cache(spec):
    return EvictionDynamicCache(spec)
