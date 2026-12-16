"""Обучение и получение скора для каждой пары (выдача, объявление)."""

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

from features import numeric_features
from metrics import ideal_dcg
from peers import peer_features
from prices import price_context
from listwise import fit_listwise, normalize
from text_features import text_features


def make_features(df: pl.DataFrame, *, numeric_only: bool = False) -> pl.DataFrame:
    base = numeric_features(df)
    if numeric_only:
        return base
    text = text_features(df)
    prices = price_context(df.hstack(text.select("soft_idf_z", "soft_f1_z")))
    return pl.concat([
        base,
        peer_features(df),
        text.select("^txt_.*$"),
        df.select("^prev_.*$"),
        text.select("^soft_.*$"),
        prices,
        df.select("^day_.*$", "^context_.*$"),
    ], how="horizontal")


def training_weights(rows: pl.DataFrame) -> np.ndarray:
    """Контакт весит втрое больше открытия в пределах одной выдачи."""
    y = pl.col("target")
    counts = rows.select(
        actions=(y > 0).sum().over("search_id"),
        contacts=(y == 3).sum().over("search_id"),
    )
    idcg = ideal_dcg(counts["actions"].to_numpy(), counts["contacts"].to_numpy())
    if np.any(idcg <= 0):
        raise ValueError("В обучении должны остаться только выдачи с действиями")
    return np.maximum(rows["target"].to_numpy(), 1) / idcg


def fit_predict(rows: pl.DataFrame, train: pl.DataFrame, candidates: pl.DataFrame, threads: int):
    """Усредняем логиты двух моделей до сортировки в пределах выдачи."""
    if train.columns != candidates.columns:
        raise ValueError("Наборы признаков train и кандидатов различаются")
    pool = Pool(
        train.to_numpy(),
        label=(rows["target"].to_numpy() > 0).astype(np.int32),
        weight=training_weights(rows),
        feature_names=train.columns,
        thread_count=threads,
    )
    test = candidates.to_numpy()
    predictions = []
    for depth, rate, trees, seed in [(5, 0.12, 240, 56), (6, 0.10, 260, 42)]:
        print(f"CatBoost, глубина {depth}, деревьев {trees}", flush=True)
        model = CatBoostClassifier(
            loss_function="Logloss",
            iterations=trees,
            learning_rate=rate,
            depth=depth,
            l2_leaf_reg=4,
            border_count=96,
            random_seed=seed,
            thread_count=threads,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(pool)
        raw = model.predict(test, prediction_type="RawFormulaVal", thread_count=threads)
        predictions.append(raw)
    return np.mean(predictions, axis=0)


def combine(past, daily, repeated, groups):
    """Усиливаем отличие от базового прогноза для повторяющихся товаров.

    Центрирование убирает общий для выдачи сдвиг логитов двух моделей.
    """
    delta = pl.Series("change", daily - past)
    centered = delta.to_frame().select(
        pl.col("change") - pl.col("change").mean().over(groups)
    ).to_series().to_numpy()
    return daily + np.where(repeated, centered, 0.0)


def rank(rows, train, candidates, groups, threads):
    """Обе модели обучаются с нуля. В test для группировки нужны только search_id."""
    if len(train) != len(rows) or len(candidates) != len(groups):
        raise ValueError("Проверьте соответствие признаков и выдач")
    daily = [name for name in train.columns if name.startswith(("day_", "context_"))]
    prices = [name for name in train.columns if name.startswith("cost_")]
    results = {}
    for mode, excluded in [("past", daily), ("batch", [])]:
        if mode == "batch" and not daily:
            break
        print(f"Режим {mode}", flush=True)
        a, b = train.drop(excluded), candidates.drop(excluded)
        tree = fit_predict(rows, a.drop(prices), b.drop(prices), threads)
        net = fit_listwise(normalize(a, b), rows, groups, threads)
        results["cat_" + mode] = tree
        results[mode] = (tree + net) / 2

    # Небольшая добавка за близость цены к релевантным предложениям.
    bonus = 0.35 * candidates["cost_concentrated"].to_numpy()
    if daily:
        repeated = candidates["day_count"].to_numpy() > 1
        results["ensemble"] = results["batch"]
        results["batch"] = combine(results["past"], results["batch"], repeated, groups) + bonus
    results["past"] += bonus
    return results
