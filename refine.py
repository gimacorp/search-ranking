"""Дополнительные модели для ранжирования дневной выгрузки."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch

from features import read_csv
from history import previous_impressions
from listwise import fit_listwise, normalize
from model import make_features
from predict import KEYS, align, csv_path
from repeats import pair_context, repeat_logits
from semantics import semantic_features


def context_rows(raw):
    clean = raw.drop("target", strict=False)
    counts = pl.len().over("day", "item_id")
    return pl.concat([
        previous_impressions(clean), pair_context(clean),
        clean.select(day_count=counts.cast(pl.Float32)),
    ], how="horizontal")


def prepare(path, train, cache, device):
    raw = read_csv(path)
    raw = raw.hstack(context_rows(raw))
    if train:
        raw = raw.filter(pl.col("target").max().over("search_id") > 0)
    rows = raw.sort("day", *KEYS)
    del raw
    if train:
        rows = rows.with_columns(pl.col("search_id").rle_id())
    # Сеть использует только признаки режима past и текстовые модели.
    base = make_features(rows.drop("day_count"))
    print("Расчёт семантических признаков", flush=True)
    parts = []
    lengths = rows["day"].rle().struct.field("len") if train else [len(rows)]
    start = 0
    for n in lengths:
        parts.append(semantic_features(
            rows.slice(start, n), base.slice(start, n), cache, device
        ))
        start += n
    extended = base.hstack(pl.concat(parts))
    pairs = rows.select("day_count", "^next_.*$", "^prior_.*$", "^pair_.*$")
    keys = rows.select("day", *KEYS, *(["target"] if train else []))
    return keys, extended, pairs


def extra_models(labels, features, pairs, groups, candidates, candidate_pairs, threads):
    # Начиная с дня 3 меняется разброс pctr. На повторах обучаемся
    # в этом периоде, для текстовой модели оставляем все дни.
    recent = labels["day"] >= 3
    print("CatBoost для повторных показов", flush=True)
    expert = repeat_logits(
        labels.filter(recent), features.hstack(pairs).filter(recent),
        candidates.hstack(candidate_pairs), groups, threads,
    )
    print("Обучение сети с семантическими признаками", flush=True)
    semantic = fit_listwise(normalize(features, candidates), labels, groups, threads)
    return expert, semantic


def component_table(keys, features, pairs, past, batch, expert, semantic):
    return keys.select(KEYS).with_columns(
        pairs["day_count"], features["cost_concentrated"], features["title_focus"],
        features["price_rank"], features["rr"], pl.Series("past", past),
        pl.Series("batch", batch), pl.Series("expert", expert), pl.Series("net", semantic),
    )


def combine(table):
    """Уточняем past по тексту и, при наличии повторов, по динамике pctr."""
    repeated = table["day_count"].to_numpy() > 1
    past = table["past"].to_numpy()
    net = table["net"].to_numpy() + 0.35 * table["cost_concentrated"].to_numpy()
    score = 0.5 * past + 0.5 * net
    score += 0.04 * table["rr"].to_numpy() + 0.04 * table["title_focus"].to_numpy()
    # Слабое предпочтение более доступных аналогов внутри текущей выдачи.
    score -= 0.15 * (table["price_rank"].to_numpy() - 0.5)
    if repeated.any():
        # Шкала логитов модели повторов отличается от шкалы ансамбля.
        # Совмещаем средние на совпадающих кандидатах.
        delta = table["expert"].to_numpy()[repeated] - past[repeated]
        correction = table["batch"].to_numpy()[repeated] - past[repeated]
        score[repeated] += 0.5 * correction + 0.5 * (delta - delta.mean())
    return score


def read_prediction(path, keys):
    pred = pl.read_csv(path, schema_overrides={k: pl.String for k in KEYS})
    return align(keys, pred, pred["score"].to_numpy())["score"].to_numpy()


def run(args):
    torch.set_num_threads(min(args.threads, 4))
    print("Подготовка train", flush=True)
    labels, features, pairs = prepare(csv_path(args.data_dir, "train"), True, args.cache, args.device)
    print("Подготовка test", flush=True)
    keys, candidates, candidate_pairs = prepare(
        csv_path(args.data_dir, "test"), False, args.cache, args.device
    )
    past = read_prediction(args.past, keys)
    batch = read_prediction(args.batch, keys)
    expert, semantic = extra_models(
        labels, features, pairs, keys["search_id"], candidates, candidate_pairs, args.threads
    )
    table = component_table(keys, candidates, candidate_pairs, past, batch, expert, semantic)
    args.cache.mkdir(parents=True, exist_ok=True)
    table.write_parquet(args.cache / "components.parquet")
    template = read_csv(csv_path(args.data_dir, "sample_submission"))
    result = align(template, keys, combine(table))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.write_csv(args.output)
    print(f"Сохранено {len(result)} строк в {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--past", type=Path, default=Path("output/past.csv"))
    parser.add_argument("--batch", type=Path, default=Path("output/submission.csv"))
    parser.add_argument("--output", type=Path, default=Path("output/refined.csv"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--threads", type=int, default=6)
    run(parser.parse_args())
