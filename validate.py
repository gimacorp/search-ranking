"""Временная проверка. Обучение на днях 0–2, оценка на днях 3 и 4 отдельно."""

import argparse
from pathlib import Path

import polars as pl

from features import read_searches
from metrics import ndcg_by_search
from model import fit_predict, make_features


def check(path: Path, threads: int):
    df = read_searches(path, train=True)
    train = df.filter(pl.col("day") <= 2)
    valid = df.filter(pl.col("day").is_in([3, 4]))
    results = valid.select("search_id", "item_id", "target", "day", "pctr")
    for name, numeric_only in [("numeric", True), ("model", False)]:
        print(f"Расчёт признаков для {name}", flush=True)
        scores = fit_predict(
            train, make_features(train, numeric_only=numeric_only),
            make_features(valid, numeric_only=numeric_only), threads,
        )
        results = results.with_columns(pl.Series(name, scores))

    for day in [3, 4]:
        part = results.filter(pl.col("day") == day)
        per_search = {}
        for name in ["pctr", "numeric", "model"]:
            per_search[name] = ndcg_by_search(part, part[name])["ndcg"].to_numpy()
        print(f"День {day}, активных выдач {len(per_search['model'])}")
        for name, values in per_search.items():
            print(f"  {name:8} {values.mean():.6f}")
        diff = per_search["model"] - per_search["pctr"]
        print(f"  Разница {diff.mean():+.6f} ({diff.mean() / per_search['pctr'].mean():+.2%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, help="train.csv или train.csv.gz")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    check(args.train, args.threads)
