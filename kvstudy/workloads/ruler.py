"""RULER (13 synthetic long-context tasks) from the kvpress dataset `simonjegou/ruler`, scored like kvpress.

Each row has context, question, answer_prefix, answer (list) and max_new_tokens. The prompt is the chat template
with the context and the question in the user turn (question-aware, like our needle), then the answer prefix.
Scoring: qa_* tasks use string_match_part, every other task string_match_all (kvpress calculate_metrics.py).
"""
import glob
import math
import os
import random
import re
from pathlib import Path

DATASET = "simonjegou/ruler"
_CTRL = re.compile(r"[\x00-\x1f]")
LENGTHS = (4096, 8192, 16384)


class _Parquet:
    """Rows of a local parquet export; same access pattern as a datasets.Dataset (ds["task"], ds[i])."""

    def __init__(self, path):
        import pyarrow.parquet as pq
        self.table = pq.read_table(path, memory_map=True)

    def __len__(self):
        return self.table.num_rows

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.table.column(key).to_pylist()
        return self.table.slice(key, 1).to_pylist()[0]


def _from_arrow_cache(length, cache_dir=None):
    """Offline fallback: the arrow files `load_dataset` left in the datasets cache. Their config folders are named by
    hash, so each one is identified by its context length (configs are ranked when every length is present)."""
    from datasets import Dataset, concatenate_datasets
    if cache_dir is None:
        from datasets import config
        cache_dir = config.HF_DATASETS_CACHE
    groups = {}
    for f in sorted(glob.glob(os.path.join(str(cache_dir), "simonjegou___ruler", "*", "*", "*", "*test*.arrow"))):
        groups.setdefault(os.path.dirname(f), []).append(f)
    found = []
    for files in groups.values():
        try:
            ds = concatenate_datasets([Dataset.from_file(f) for f in files])
        except Exception:
            continue
        step = max(1, len(ds) // 200)
        sample = ds.select(range(0, len(ds), step))["context"]
        found.append((sum(map(len, sample)) / max(1, len(sample)), ds))
    if not found:
        return None
    levels = []                       # merge duplicate copies of one length (e.g. two datasets versions)
    for mean, ds in sorted(found, key=lambda x: x[0]):
        if levels and mean / levels[-1][0] < 1.3:
            continue
        levels.append((mean, ds))
    if len(levels) == len(LENGTHS) and length in LENGTHS:
        return levels[LENGTHS.index(length)][1]
    best = min(levels, key=lambda x: abs(math.log2(x[0] / 3.6 / length)))   # ~3.6 characters per token
    return best[1] if abs(math.log2(best[0] / 3.6 / length)) < 0.5 else None


def open_split(length, cache_dir=None):
    """RULER test split for one context length. Order: $KV_RULER_DIR/<length>.parquet (written by `export` while the
    node is online), the Hub via `load_dataset`, then the arrow files in the datasets cache (works offline)."""
    local = os.environ.get("KV_RULER_DIR")
    if local and (Path(local) / f"{length}.parquet").exists():
        return _Parquet(Path(local) / f"{length}.parquet")
    try:
        from datasets import load_dataset
        return load_dataset(DATASET, data_dir=str(length), split="test", cache_dir=cache_dir)
    except Exception as exc:
        ds = _from_arrow_cache(length, cache_dir)
        if ds is None:
            raise RuntimeError(f"RULER {length} is not available offline (no export in KV_RULER_DIR, no cache)") from exc
        print(f"[ruler] {length}: loaded from the datasets cache ({len(ds)} rows)")
        return ds


def export(out_dir, lengths=LENGTHS):
    """Write <out_dir>/<length>.parquet for each length (run while online, before HF_DATASETS_OFFLINE is set)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for length in lengths:
        path = out / f"{length}.parquet"
        if path.exists():
            print(f"[ok] RULER {length}: {path} (already exported)")
            continue
        ds = open_split(length)
        tmp = path.with_suffix(".tmp")
        ds.to_parquet(str(tmp))
        tmp.replace(path)
        print(f"[ok] RULER {length}: exported {len(ds)} rows -> {path}")


def load_rows(length, per_task, seed=0, cache_dir=None):
    ds = open_split(length, cache_dir)
    by_task = {}
    for i, task in enumerate(ds["task"]):
        by_task.setdefault(task, []).append(i)
    rows = []
    for task in sorted(by_task):
        idx = by_task[task]
        random.Random(f"ruler-{seed}-{length}-{task}").shuffle(idx)
        for sample, i in enumerate(idx[:per_task]):
            r = ds[i]
            answer = r["answer"]
            rows.append(dict(task=task, sample=sample, context=r["context"], question=r["question"],
                             answer_prefix=r.get("answer_prefix") or "", answer=list(answer) if not isinstance(answer, str) else [answer],
                             max_new_tokens=int(r.get("max_new_tokens") or 64)))
    return rows


# Phase 2c, "probe" mode: a fixed, question-independent instruction placed between the context and the question, so
# the observation window that scores the cache is a generic task guide (the meta-query idea of TaskPress and the
# pseudo-query idea of Lookahead Q-Cache), not the real question. Every method in a probe-mode run sees it.
PROBE = ("\n\nBefore any question is asked, keep in mind every specific name, number, code, word list and "
         "key-value fact stated in the text above.")
MODES = ("aware", "agnostic", "probe", "recall")

# Phase 3, "recall" mode: a self-generated stand-in question. Before the real question exists, the model is asked to
# list the key facts of the context and writes a short answer (greedy, FP16 cache). That answer's queries look at the
# facts the model itself considers salient (the pseudo-query idea of Lookahead Q-Cache and LORE-KV, used here with a
# fact-recall instruction). The cache is compressed at the end of that answer; the real question then arrives as a
# second user turn. Every method in a recall run sees the same conversation.
RECALL = ("\n\nBefore I ask my question, list the specific names, numbers, codes, word lists and key-value facts "
          "stated in the text above.")


def recall_prompt_ids(tok, row, date_string=None):
    """First turn only (context + RECALL), ready for the assistant to write its recall."""
    kw = {"date_string": date_string} if date_string else {}
    text = tok.apply_chat_template([{"role": "user", "content": row["context"] + RECALL}],
                                   add_generation_prompt=True, tokenize=False, **kw)
    return tok(text, add_special_tokens=False).input_ids


def prompt_recall(tok, row, recall, date_string=None):
    """(ids, split): [user: context + RECALL] [assistant: recall] [user: question] + answer prefix; the split is the
    first token after the recall text, so the observation window is the end of the model's own recall."""
    kw = {"date_string": date_string} if date_string else {}
    recall = recall.strip()
    msgs = [{"role": "user", "content": row["context"] + RECALL}, {"role": "assistant", "content": recall},
            {"role": "user", "content": row["question"].strip()}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw) + row["answer_prefix"]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc.input_ids, enc.offset_mapping
    q_at = text.rfind(row["question"].strip())
    end = text.rfind(recall, 0, q_at) + len(recall) if recall else -1
    if not recall or end < len(recall) or q_at <= 0:
        at = q_at                     # no usable recall: compress before the question, as in agnostic mode
    else:
        at = end
    if at <= 0:
        raise ValueError("question not found in the rendered prompt")
    split = next(i for i, (_, stop) in enumerate(offsets) if stop > at)   # first token after the recall
    return ids, split


def prompt_split(tok, row, date_string=None, mode="agnostic"):
    """(ids, split): the prompt and the index of its first question token. In "agnostic" mode the prompt is exactly
    the question-aware one (same tokens); only the compression point moves to `split`. In "probe" mode PROBE is
    inserted before the question and the split falls after it."""
    if mode not in ("agnostic", "probe"):
        raise ValueError("prompt_split modes: agnostic, probe")
    kw = {"date_string": date_string} if date_string else {}
    content = row["context"] + (PROBE if mode == "probe" else "") + row["question"]
    text = tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                   tokenize=False, **kw) + row["answer_prefix"]
    # chat templates may trim the message (Llama 3 does), so search for the question without its outer whitespace
    question = row["question"].strip()
    at = text.rfind(question) if question else -1
    if at <= 0:
        raise ValueError("question not found in the rendered prompt")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc.input_ids, enc.offset_mapping
    split = next(i for i, (_, end) in enumerate(offsets) if end > at)   # first token that reaches into the question
    return ids, split


def prompt_ids(tok, row, date_string=None):
    kw = {"date_string": date_string} if date_string else {}
    text = tok.apply_chat_template([{"role": "user", "content": row["context"] + row["question"]}],
                                   add_generation_prompt=True, tokenize=False, **kw)
    return tok(text + row["answer_prefix"], add_special_tokens=False).input_ids


def score(task, prediction, answer):
    pred = _CTRL.sub("", prediction.strip()).strip().lower()
    hits = [1.0 if a.lower() in pred else 0.0 for a in answer]
    if task.split("_")[0] == "qa":
        return 100.0 * max(hits)
    return 100.0 * sum(hits) / len(hits)


if __name__ == "__main__":
    import sys
    export(sys.argv[1], tuple(int(x) for x in sys.argv[2:]) or LENGTHS)
