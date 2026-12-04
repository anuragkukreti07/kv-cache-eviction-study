"""Chunked greedy generation and teacher-forced NLL for any study cache, on CPU or CUDA.

Same loop as eviction_generation.evicting_generate / eviction_nll (chunked prefill, greedy decode,
each next-token target scored once) without the CUDA-only guard, so tiny-model CPU tests can run the
full pipeline. Caches with `end_prefill` (SnapKV) are told when the prompt is complete.
"""
import time
from statistics import median

import torch
import torch.nn.functional as F

from kvstudy.eviction_generation import _forward, _positions
from kvstudy.families import validate_sequence_length
from kvstudy.modelio import _logits_kw


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


@torch.no_grad()
def tiered_generate(model, input_ids, max_new, cache, prefill_chunk=256, eos_ids=None, after_prefill=None):
    if max_new < 1 or prefill_chunk < 1:
        raise ValueError("max_new and prefill_chunk must be positive")
    validate_sequence_length(model.config, input_ids.shape[1], max_new)
    dev = input_ids.device
    kw = _logits_kw(model)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    start = time.perf_counter()
    for offset in range(0, input_ids.shape[1], prefill_chunk):
        out = _forward(model, input_ids[:, offset:offset + prefill_chunk], cache, **kw)
        nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
        del out
    if hasattr(cache, "end_prefill"):
        cache.end_prefill()
    _sync(dev)
    ttft_ms = (time.perf_counter() - start) * 1000
    prefill_cache = cache.summary()
    prefill_positions = _positions(cache)
    prefill_state = after_prefill(cache) if after_prefill else None
    tokens, steps = [nxt], []
    for _ in range(max_new - 1):
        if eos_ids is not None and input_ids.shape[0] == 1 and int(nxt.item()) in eos_ids:
            break
        _sync(dev)
        step_start = time.perf_counter()
        out = _forward(model, nxt, cache, **kw)
        nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
        del out
        _sync(dev)
        steps.append((time.perf_counter() - step_start) * 1000)
        tokens.append(nxt)
    return dict(tokens=torch.cat(tokens, dim=1), ttft_ms=ttft_ms,
                tpot_ms=median(steps) if steps else None, generated_tokens=len(tokens) * input_ids.shape[0],
                cache=cache.summary(), prefill_cache=prefill_cache,
                retained_positions=_positions(cache), prefill_retained_positions=prefill_positions,
                prefill_state=prefill_state,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None)


@torch.no_grad()
def tiered_nll(model, ids, chunk, cache):
    """Teacher-forced NLL over all but the final input token (eviction_nll's target layout)."""
    if ids.shape[1] < 2:
        raise ValueError("NLL requires at least two input tokens")
    validate_sequence_length(model.config, ids.shape[1])
    nll = torch.zeros((), device=ids.device, dtype=torch.float64)
    n = 0
    for offset in range(0, ids.shape[1] - 1, chunk):
        end = min(offset + chunk, ids.shape[1] - 1)
        out = _forward(model, ids[:, offset:end], cache)
        targets = ids[:, offset + 1:end + 1]
        nll += F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]),
                               targets.reshape(-1), reduction="sum").double()
        n += targets.numel()
        del out
    return dict(nll=float(nll.item()), n=n, cache=cache.summary())
