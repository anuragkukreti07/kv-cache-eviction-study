"""Soft-eviction study: method catalog, answer outcome classes and the needle attention trace."""
import math
import re

import torch

from kvstudy.eviction import EvictionSpec, make_cache
from kvstudy.tiered import TierSpec, make_tiered_cache, quant_bytes_per_element

GROUPS = ("base", "control", "select", "quant", "soft", "kivi")
ABSTAIN = re.compile(r"n't\b|\b(not|no|cannot|unable|unknown|unclear|none)\b", re.IGNORECASE)


def classify_answer(answer, code):
    """correct: the first number is the code. made_up: a different number. abstain: declines without a
    number. degenerate: neither (empty output, repeated template tokens, echoed question text)."""
    numbers = re.findall(r"\d+", answer)
    if numbers:
        return "correct" if numbers[0] == str(code) else "made_up"
    return "abstain" if ABSTAIN.search(answer) else "degenerate"


def soft_total_fraction(fp16_fraction, bits=2, group=32, head_dim=128):
    """Logical bytes relative to FP16 when `fp16_fraction` stays FP16 and the rest is INT-`bits`."""
    per_element = (quant_bytes_per_element(bits, group)
                   + quant_bytes_per_element(bits, group if head_dim % group == 0 else head_dim)) / 2
    return fp16_fraction + (1 - fp16_fraction) * per_element / 2


def method_catalog(cfg, context):
    """Every configuration at one context length: name, group, cache kind and spec arguments."""
    ev, soft = cfg["eviction"], cfg["soft"]
    sink = ev["sink_tokens"]
    out = [dict(method="full_fp16", group="base", kind="eviction", ratio=1.0,
                spec=dict(policy="full", budget_tokens=None, sink_tokens=sink))]

    def budget(fraction):
        return max(1, int(context * fraction))

    for ratio in ev["ratios"]:
        for policy, label in (("recent", "recent"), ("sink_window", "sink_window"), ("h2o", "h2o_style")):
            out.append(dict(method=f"{label}_r{ratio:g}", group="base", kind="eviction", ratio=ratio,
                            spec=dict(policy=policy, budget_tokens=budget(ratio), sink_tokens=sink)))
        for policy in ("random", "snapkv"):
            out.append(dict(method=f"{policy}_r{ratio:g}", group="select", kind="tiered", ratio=ratio,
                            spec=dict(policy=policy, budget_tokens=budget(ratio), sink_tokens=sink,
                                      seed=cfg["seed"])))
    out.append(dict(method="full_scored", group="control", kind="tiered", ratio=1.0,
                    spec=dict(policy="full")))
    for fraction in soft["fp16_fractions"]:
        if fraction in cfg.get("controls", {}).get("hard_window_fractions", []):
            out.append(dict(method=f"h2o_win{soft['window']}_r{fraction:g}", group="control", kind="tiered",
                            ratio=fraction, spec=dict(policy="h2o", budget_tokens=budget(fraction),
                                                      sink_tokens=sink, window=soft["window"])))
    for bits in cfg["quant"]["bits"]:
        out.append(dict(method=f"quant_int{bits}", group="quant", kind="tiered", ratio=None,
                        spec=dict(policy="quant", bits=bits, group=cfg["quant"]["group"])))
    for policy in soft["policies"]:
        label = "h2o" if policy == "h2o" else policy
        for fraction in soft["fp16_fractions"]:
            out.append(dict(method=f"soft_{label}_f{fraction:g}", group="soft", kind="tiered", ratio=fraction,
                            spec=dict(policy=policy, budget_tokens=budget(fraction), sink_tokens=sink,
                                      bits=soft["bits"], soft=True, window=soft["window"],
                                      group=cfg["quant"]["group"])))
    kivi = cfg.get("kivi")
    if kivi:
        # KIVI-style residual: FP16 sinks + FP16 recent tokens at token granularity, no attention ranking.
        # fp16_fractions give the same FP16 token count as soft_h2o_f{fraction}.
        residuals = [(f"kivi_res_f{f:g}", f, budget(f)) for f in kivi["fp16_fractions"]]
        residuals += [(f"kivi_res{r}", None, sink + r) for r in kivi["residuals"]]
        for name, ratio, tokens in residuals:
            out.append(dict(method=name, group="kivi", kind="tiered", ratio=ratio,
                            spec=dict(policy="sink_window", budget_tokens=tokens, sink_tokens=sink,
                                      bits=kivi["bits"], soft=True, window=1, group=cfg["quant"]["group"])))
        # soft_h2o's structure with randomly chosen FP16 windows: separates ranking from having old FP16 windows.
        for f in kivi["soft_random_fractions"]:
            out.append(dict(method=f"soft_random_f{f:g}", group="kivi", kind="tiered", ratio=f,
                            spec=dict(policy="random", budget_tokens=budget(f), sink_tokens=sink,
                                      bits=soft["bits"], soft=True, window=soft["window"],
                                      group=cfg["quant"]["group"], seed=cfg["seed"], protect_sinks=True)))
    return out


def build_cache(method):
    if method["kind"] == "eviction":
        return make_cache(EvictionSpec(**method["spec"]))
    return make_tiered_cache(TierSpec(**method["spec"]))


class NeedleTrace:
    """Per forward step and layer: attention mass on the code tokens (head-mean, query-mean) for a
    full-cache run. Queries inside the needle sentence are excluded so self-attention does not count.

    `enrichment` divides mass by what uniform attention would give (code tokens / visible keys);
    `score_rank` is the fraction of visible tokens whose cumulative H2O-style score exceeds the code
    tokens' mean score (0 = most attended token, 1 = least)."""

    def __init__(self, code_positions, needle_start, needle_len, question_start):
        self.code = torch.as_tensor(code_positions)
        self.needle = (needle_start, needle_start + needle_len)
        self.question_start = question_start
        self.steps = []

    def __call__(self, layer_idx, layer, probs):
        if layer_idx == 0:
            first = int(layer.positions[-probs.shape[0]])
            self.steps.append(dict(first_query=first, queries=probs.shape[0], mass=[], enrichment=[],
                                   score_rank=[], question_mass=[]))
        step = self.steps[-1]
        positions = layer.positions.to(probs.device)
        query_positions = positions[-probs.shape[0]:]
        code = self.code.to(probs.device)
        seen = int(query_positions[-1]) + 1
        if int(code.max()) >= seen:   # the needle has not been written yet
            for key in ("mass", "enrichment", "score_rank", "question_mass"):
                step[key].append(None)
            return
        index = torch.searchsorted(positions, code)
        visible_code = query_positions[:, None] >= code[None, :]
        mass = probs[:, index].sum(1)
        visible = (positions[None, :] <= query_positions[:, None]).sum(1).float()
        outside = (query_positions < self.needle[0]) | (query_positions >= self.needle[1])
        valid = outside & visible_code.all(1)
        if bool(valid.any()):
            step["mass"].append(float(mass[valid].mean()))
            step["enrichment"].append(float((mass[valid] * visible[valid] / code.numel()).mean()))
        else:
            step["mass"].append(None)
            step["enrichment"].append(None)
        question = query_positions >= self.question_start
        step["question_mass"].append(float(mass[question].mean()) if bool(question.any()) else None)
        scores = layer.scores + probs.sum(0)
        step["score_rank"].append(float((scores > scores[index].mean()).float().mean()))


def finite(value):
    return value is not None and math.isfinite(value)
