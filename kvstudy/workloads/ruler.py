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
