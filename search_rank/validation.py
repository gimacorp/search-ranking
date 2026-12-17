"""NDCG@10 по хронологическим разбиениям и парное сравнение по выдачам."""

import numpy as np
import polars as pl

from search_rank.baseline import fold, rank
from search_rank.ensemble import combine, fit_independent, price_signal
from search_rank.metrics import ndcg_by_search


def metrics(values, day):
    delta = values["V5"] - values["V4"]
    return {
        "day": str(day), "queries": len(delta),
        **{k: float(np.mean(x)) for k, x in values.items()},
        "gain": float(np.mean(delta)),
        "gain_se": float(np.std(delta, ddof=1) / np.sqrt(len(delta))),
    }


def validate(data, vectors, threads, days):
    records, parts = [], []
    for day in days:
        print(f"Обучение до дня {day - 2} включительно, проверка на дне {day}", flush=True)
        train, candidates, labels = fold(data, day)
        baseline = rank(train, candidates, threads)
        expert = fit_independent(train, candidates, threads)
        # Порядок строк в prepare — сначала день, затем search_id и item_id.
        pos = int((data.keys["day"] < day).sum())
        change = price_signal(train, candidates, vectors[:len(train.keys)],
                              vectors[pos:pos + len(labels)], threads)
        scores = combine(baseline, change, expert, candidates.features)
        values = {k: ndcg_by_search(labels, v)["ndcg"].to_numpy() for k, v in scores.items()}
        records.append(metrics(values, day))
        parts.append(values)
        print(records[-1], flush=True)
        del train, candidates
    if len(parts) > 1:
        pooled = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
        records.append(metrics(pooled, "all"))
    return pl.DataFrame(records)
