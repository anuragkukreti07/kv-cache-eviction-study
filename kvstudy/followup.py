"""Follow-up questions: does a compressed cache still hold a fact the FIRST question did not ask about?

One prompt hides two codes (blue vault, red locker) at two depths and asks about the blue vault. After the model's
answer, a second user turn asks about the red locker. The second turn is appended to the same cache (no re-reading
of the document), the way a chat or agent reuses context. Query-aware eviction (SnapKV) chooses what to keep from
the first question, so this is where it is expected to fail (SCBench).
"""
import random

import torch

from kvstudy.eviction import make_cache
from kvstudy.eviction_generation import _forward
from kvstudy.workloads.needle import FIXED_DATE

Q1 = "Based only on the text above, what is the access code for the blue vault? Answer with the number only."
Q2 = "Based only on the text above, what is the access code for the red locker? Answer with the number only."
_MARK, _ANS = "<<CTX>>", "<<ANSWER>>"


def _template(tok, messages, gen):
    return tok.apply_chat_template(messages, add_generation_prompt=gen, tokenize=False, date_string=FIXED_DATE)


class FollowupBuilder:
    def __init__(self, tok, filler_text, seed=0):
        self.tok, self.seed = tok, seed
        self.filler = tok(filler_text, add_special_tokens=False).input_ids
        first = _template(tok, [{"role": "user", "content": f"{_MARK}\n\n{Q1}"}], True)
        head, tail = first.split(_MARK)
        self.head = tok(head, add_special_tokens=False).input_ids
        self.tail = tok(tail, add_special_tokens=False).input_ids
        convo = [{"role": "user", "content": f"{_MARK}\n\n{Q1}"}, {"role": "assistant", "content": _ANS},
                 {"role": "user", "content": Q2}]
        second = _template(tok, convo, True)
        if second.count(_ANS) != 1:
            raise ValueError("chat template must keep the assistant answer marker exactly once")
        self.turn2 = tok(second.split(_ANS)[1], add_special_tokens=False).input_ids

    def build(self, context, depth_a, depth_b, sample):
        rng = random.Random(f"followup-{self.seed}-{context}-{depth_a}-{depth_b}-{sample}")
        for _ in range(256):
            a, b = rng.randint(1000, 9999), rng.randint(1000, 9999)
            if a == b:
                continue
            na = self.tok(f" The access code for the blue vault is {a}.\n", add_special_tokens=False).input_ids
            nb = self.tok(f" The access code for the red locker is {b}.\n", add_special_tokens=False).input_ids
            count = context - len(self.head) - len(self.tail) - len(na) - len(nb)
            if count <= 0 or count > len(self.filler):
                raise ValueError("context too short or filler too small for the follow-up prompt")
            start = rng.randint(0, len(self.filler) - count)
            seg = self.filler[start:start + count]
            text = self.tok.decode(seg)
            if str(a) in text or str(b) in text:
                continue
            ia, ib = round(depth_a * count), round(depth_b * count)
            parts = sorted([(ia, 0, na), (ib, 1, nb)])
            ids, cursor, spans = list(self.head), 0, {}
            for at, which, needle in parts:
                ids += seg[cursor:at]
                spans[which] = list(range(len(ids), len(ids) + len(needle)))
                ids += needle
                cursor = at
            ids += seg[cursor:] + self.tail
            return dict(ids=ids, code_a=str(a), code_b=str(b), span_a=spans[0], span_b=spans[1])
        raise ValueError("could not draw two codes absent from the filler")


@torch.no_grad()
def _decode(model, cache, first, max_new, eos, kw):
    tokens, nxt = [first], first
    for _ in range(max_new - 1):
        if eos is not None and int(nxt.item()) in eos:
            break
        out = _forward(model, nxt, cache, compress=False, **kw)
        nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
        tokens.append(nxt)
    return torch.cat(tokens, dim=1)[0].tolist()


@torch.no_grad()
def run_followup(model, tok, case, turn2, spec, chunk, max_new, eos, kw):
    dev = next(model.parameters()).device
    cache = make_cache(spec)
    ids = torch.tensor([case["ids"]], device=dev)
    for off in range(0, ids.shape[1], chunk):
        out = _forward(model, ids[:, off:off + chunk], cache, compress=off + chunk >= ids.shape[1], **kw)
    first = out.logits[:, -1, :].argmax(-1, keepdim=True)
    del out
    probe = cache.position_bits(case["span_a"] + case["span_b"]) if hasattr(cache, "position_bits") else None
    kept = set(cache.retained_positions.tolist()) if cache.retained_positions is not None else set()
    kept_a = sum(p in kept for p in case["span_a"]) / len(case["span_a"])
    kept_b = sum(p in kept for p in case["span_b"]) / len(case["span_b"])
    ans1 = _decode(model, cache, first, max_new, eos, kw)
    # feed the answer tokens that were generated but not yet in the cache (the last one), then the second turn
    fed = ans1[-1:] if (eos is None or ans1[-1] not in eos) else []
    t2 = torch.tensor([fed + turn2], device=dev)
    for off in range(0, t2.shape[1], chunk):
        out = _forward(model, t2[:, off:off + chunk], cache, compress=off + chunk >= t2.shape[1], **kw)
    first2 = out.logits[:, -1, :].argmax(-1, keepdim=True)
    del out
    ans2 = _decode(model, cache, first2, max_new, eos, kw)
    text1 = tok.decode(ans1, skip_special_tokens=True)
    text2 = tok.decode(ans2, skip_special_tokens=True)
    norm = lambda s: " ".join(s.split())  # noqa: E731
    return dict(answer_1=text1, answer_2=text2, expected_1=case["code_a"], expected_2=case["code_b"],
                correct_1=norm(text1) == case["code_a"], correct_2=norm(text2) == case["code_b"],
                contains_1=case["code_a"] in text1, contains_2=case["code_b"] in text2,
                kept_a_layer0=kept_a, kept_b_layer0=kept_b, probe_bits=probe, cache=cache.summary())
