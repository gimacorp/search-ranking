"""NDCG@10 по хронологическим разбиениям и парное сравнение по выдачам."""

import numpy as np
import polars as pl

from search_rank.baseline import fold, rank
from search_rank.metrics import ndcg_by_search


def evaluate(labels, scores):
    per_query = {k: ndcg_by_search(labels, p)["ndcg"].to_numpy() for k, p in scores.items()}
    delta = per_query["V4"] - per_query["pctr"]
    result = {"queries": len(delta), **{k: a.mean() for k, a in per_query.items()}}
    result["lift"] = delta.mean()
    result["lift_se"] = delta.std(ddof=1) / np.sqrt(len(delta))
    return result, per_query


def validate(data, threads, days=(2, 3, 4)):
    records, scores = [], []
    for day in days:
        train, candidates, labels = fold(data, day)
        print(f"Обучение до дня {day - 2} включительно, проверка на дне {day}", flush=True)
        result, per_query = evaluate(labels, rank(train, candidates, threads))
        records.append({"day": str(day), **result})
        scores.append(per_query)
        print(f"V4 — {result['V4']:.7f}, выдач {result['queries']}", flush=True)
        del train, candidates, labels
    if len(records) == 1:
        return pl.DataFrame(records)
    # Выдачи имеют равные веса, число выдач в проверочных днях различается.
    all_scores = {k: np.concatenate([s[k] for s in scores]) for k in scores[0]}
    diff = all_scores["V4"] - all_scores["pctr"]
    records.append({
        "day": "all", "queries": len(diff), **{k: x.mean() for k, x in all_scores.items()},
        "lift": diff.mean(), "lift_se": diff.std(ddof=1) / np.sqrt(len(diff)),
    })
    return pl.DataFrame(records)
