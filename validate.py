"""Обучение на днях 0–2. Проверка на днях 3 и 4, включая разреженный контекст."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from features import context, read_csv, read_searches
from metrics import ndcg_by_search
from model import make_features, rank


def sparse_context(path, seed):
    """Разбиваем каждую дату на три части по выдачам. Проверяем все три части."""
    c = pl.col
    rows = read_csv(path).filter(c("day").is_in([3, 4]))
    rows = rows.with_columns(fold=c("search_id").hash(seed=seed) % 3)
    parts = []
    for piece in rows.partition_by("fold"):
        cols = piece.select("day", "search_id", "item_id", "target")
        parts.append(cols.hstack(context(piece, batch=True)))
    sparse = pl.concat(parts)
    print(f"Доля показов с повтором в разреженном режиме {(sparse['day_count'] > 1).mean():.2%}")
    return sparse.filter(c("target").max().over("search_id") > 0).sort("day", "search_id", "item_id")


def evaluate(rows, scores):
    totals = {name: [] for name in scores}
    for day in [3, 4]:
        mask = rows["day"] == day
        subset = rows.filter(mask)
        values = {}
        for name, pred in scores.items():
            values[name] = ndcg_by_search(subset, pred[mask.to_numpy()])["ndcg"].to_numpy()
        print(f"День {day}, выдач {len(values['batch'])}")
        for name, ndcg in values.items():
            totals[name].append(ndcg)
            print(f"  {name:10s} {ndcg.mean():.6f}")
        diff = values["batch"] - values["cat_past"]
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        print(f"  Прирост к первой версии {diff.mean():+.6f}, стандартная ошибка {se:.6f}")

    print("Среднее по всем выдачам с действиями")
    for name, parts in totals.items():
        print(f"  {name:10s} {np.concatenate(parts).mean():.6f}")


def check(path: Path, threads: int, seed: int = 42):
    print("Расчёт признаков на исходных данных", flush=True)
    df = read_searches(path, train=True, batch=True)
    train = df.filter(pl.col("day") <= 2)
    valid = df.filter(pl.col("day").is_in([3, 4]))
    del df
    features = make_features(train)
    labels = train.select("search_id", "target")
    del train
    candidates = make_features(valid)
    targets = valid.select("day", "search_id", "item_id", "target", "pctr")
    del valid

    # Между двумя прогонами меняется только видимость других выдач дня.
    sparse = sparse_context(path, seed)
    keys = ["day", "item_id", "target"]
    same_groups = targets["search_id"].rle_id().equals(sparse["search_id"].rle_id())
    if not same_groups or not targets.select(keys).equals(sparse.select(keys)):
        raise ValueError("Нарушен порядок строк в разреженной проверке")
    changed = sparse.select("^prev_.*$", "^day_.*$", "^context_.*$")
    both = pl.concat([candidates, candidates.with_columns(changed)])
    # Различаем копии выдач при центрировании и построении батчей сети.
    group = targets["search_id"]
    groups = pl.concat([group, group + group.max() + 1])
    scores = rank(labels, features, both, groups, threads)
    scores["pctr"] = np.tile(targets["pctr"].to_numpy(), 2)
    for i, name in enumerate(["Полный день", "Три части дня"]):
        print(name)
        evaluate(targets, {k: np.split(v, 2)[i] for k, v in scores.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, help="train.csv или train.csv.gz")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--sparse-seed", type=int, default=42, help="Разбиение выдач внутри дня")
    args = parser.parse_args()
    check(args.train, args.threads, args.sparse_seed)
