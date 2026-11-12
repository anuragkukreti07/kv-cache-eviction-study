"""Full-precision KV caches with physical eviction policies."""
from dataclasses import dataclass
from functools import partial

import torch
from transformers import DynamicCache
from transformers.cache_utils import Cache, DynamicLayer


POLICIES = {"full", "recent", "sink_window", "h2o", "random", "knorm", "snapkv"}
PER_HEAD_POLICIES = {"random", "knorm", "snapkv"}


@dataclass(frozen=True)
class EvictionSpec:
    policy: str = "full"
    budget_tokens: int | None = None
    sink_tokens: int = 4
    seed: int = 0               # random policy
    snapkv_window: int = 32     # snapkv: observation window (last prompt tokens)
    snapkv_kernel: int = 5      # snapkv: 1-D average-pool kernel over token scores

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
        return result



def make_cache(spec):
    return EvictionDynamicCache(spec)
