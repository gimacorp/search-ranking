"""Сравнение двух пакетных моделей на дне 4 при трёх разбиениях контекста."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch

from daily import daily_features
from features import read_csv
from history import previous_impressions
from metrics import ndcg_by_search
from model import make_features, rank
from refine import combine, component_table, extra_models
from repeats import pair_context
from semantics import semantic_features

SEEDS = (42, 2026, 179)


def active(df):
    return df.filter(pl.col("target").max().over("search_id") > 0).sort(
        "day", "search_id", "item_id"
    )


def contexts(rows):
    raw = rows.drop("target")
    return pl.concat([
        rows.select("day", "search_id", "item_id", "target"),
        previous_impressions(raw), daily_features(raw), pair_context(raw),
    ], how="horizontal")


def report(labels, components):
    original = ndcg_by_search(labels, components["batch"])["ndcg"].to_numpy()
    refined = ndcg_by_search(labels, combine(components))["ndcg"].to_numpy()
    print(f"batch {original.mean():.6f}, refined {refined.mean():.6f}")
    return refined - original


def validate(path, cache, device, threads):
    torch.set_num_threads(min(threads, 4))
    raw = read_csv(path)
    # Базовые признаки, общие для всех разбиений, считаем один раз.
    past = previous_impressions(raw.drop("target"))
    rows = active(raw.hstack(past)).with_columns(pl.col("search_id").rle_id())
    base = make_features(rows)
    sem = []
    start = 0
    for n in rows["day"].rle().struct.field("len"):
        sem.append(semantic_features(rows.slice(start, n), base.slice(start, n), cache, device))
        start += n
    semantic = pl.concat(sem)
    labels = rows.select("search_id", "item_id", "target", "day")
    del sem, rows

    train = active(contexts(raw.filter(pl.col("day") < 4)))
    valid = raw.filter(pl.col("day") == 4)
    del raw
    cutoff = len(train)
    targets = labels.slice(cutoff)
    labels = labels.head(cutoff)
    group = targets["search_id"]
    copies = []
    for seed in SEEDS:
        split = valid.with_columns(fold=pl.col("search_id").hash(seed=seed) % 3)
        context = active(pl.concat([contexts(p) for p in split.partition_by("fold")]))
        if (not context["item_id"].equals(targets["item_id"])
                or not context["search_id"].rle_id().equals(group.rle_id())):
            raise ValueError("Нарушено соответствие кандидатов разным разбиениям")
        copies.append(context)
    del valid, split
    test = pl.concat(copies)
    groups = pl.concat([group + i * (group.max() + 1) for i in range(len(SEEDS))])
    a = base.head(cutoff)
    b = pl.concat([base.slice(cutoff)] * len(SEEDS)).with_columns(test.select("^prev_.*$"))
    del copies, base

    day_cols = ("^day_.*$", "^context_.*$")
    original = rank(
        labels, a.hstack(train.select(*day_cols)), b.hstack(test.select(*day_cols)),
        groups, threads,
    )
    pair_cols = ("day_count", "^next_.*$", "^prior_.*$", "^pair_.*$")
    ext = a.hstack(semantic.head(cutoff))
    candidates = b.hstack(pl.concat([semantic.slice(cutoff)] * len(SEEDS)))
    train_pairs, test_pairs = train.select(*pair_cols), test.select(*pair_cols)
    del a, b, train, test, semantic
    expert, net = extra_models(labels, ext, train_pairs, groups, candidates, test_pairs, threads)
    table = component_table(
        pl.concat([targets] * len(SEEDS)), candidates, test_pairs,
        original["past"], original["batch"], expert, net,
    )
    differences = []
    for i, seed in enumerate(SEEDS):
        print(f"seed {seed}", end="  ")
        differences.append(report(targets, table.slice(i * len(targets), len(targets))))
    # Сначала усредняем изменения одной и той же выдачи по трём разбиениям.
    delta = np.mean(differences, axis=0)
    print(f"Выдач {len(delta)}, средний прирост {delta.mean():+.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    validate(args.train, args.cache, args.device, args.threads)
