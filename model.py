"""Обучение и получение скора для каждой пары (выдача, объявление)."""

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

from features import numeric_features
from metrics import ideal_dcg
from peers import peer_features
from text_features import text_features


def make_features(df: pl.DataFrame, *, numeric_only: bool = False) -> pl.DataFrame:
    base = numeric_features(df)
    if numeric_only:
        return base
    text = text_features(df)
    return pl.concat([
        base,
        peer_features(df),
        text.select("^txt_.*$"),
        df.select("^prev_.*$"),
        text.select("^soft_.*$"),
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
