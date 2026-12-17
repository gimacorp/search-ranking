"""Подготовка данных. Единственная связь между выдачами — прошлые показы товара."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from search_rank.features import numeric_features, read_csv
from search_rank.history import previous_impressions
from search_rank.language import codes
from search_rank.peers import peer_features
from search_rank.prices import price_context
from search_rank.semantics import semantic_features
from search_rank.submission import KEYS
from search_rank.text_features import text_features

# Явный список исключает target, ранее вычисленные признаки и служебные поля.
INPUTS = [
    *KEYS, "day", "category", "query", "title", "pctr", "price", "item_age_days",
    "user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_logcat_view_share_7d", "user_item_hours_since_view",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


@dataclass
class Searches:
    keys: pl.DataFrame
    features: pl.DataFrame
    # В строке i храним сходства с заголовками только своей выдачи.
    similarity: np.ndarray

    def days(self, condition: pl.Expr) -> "Searches":
        mask = self.keys.select(condition).to_series()
        return Searches(self.keys.filter(mask), self.features.filter(mask),
                        self.similarity[mask.to_numpy()])


def check_keys(raw: pl.DataFrame):
    if raw.is_empty() or any(raw.select(*KEYS, "day").null_count().row(0)):
        raise ValueError("Нужны непустые данные и заполненные ключи")
    if raw.select(KEYS).is_duplicated().any():
        raise ValueError("Пара search_id, item_id повторяется")
    if raw["search_id"].n_unique() != raw.select("day", "search_id").n_unique():
        raise ValueError("Одна выдача встретилась в разные дни")


def impressions(raw: pl.DataFrame, sparse_day: int | None = None) -> pl.DataFrame:
    """Сначала история по всем показам, затем отбор целых выдач для метрики."""
    clean = raw.select(INPUTS)
    if sparse_day is None:
        return clean.hstack(previous_impressions(clean))
    # Контрольный эксперимент. Для дня проверки видим только треть трафика.
    shard = pl.when(pl.col("day") == sparse_day).then(pl.col("search_id").hash(seed=42) % 3)
    indexed = clean.with_row_index("row").with_columns(shard=shard)
    parts = []
    for part in indexed.partition_by("shard"):
        parts.append(part.select("row").hstack(previous_impressions(part)))
    return clean.hstack(pl.concat(parts).sort("row").drop("row"))


def base_features(rows: pl.DataFrame) -> pl.DataFrame:
    """Три источника — карточки в выдаче, готовая история покупателя и прошлые показы."""
    text = text_features(rows)
    prices = price_context(rows.hstack(text.select("soft_idf_z", "soft_f1_z")))
    return pl.concat([
        numeric_features(rows), peer_features(rows), text.select("^txt_.*$"),
        rows.select("^prev_.*$"), text.select("^soft_.*$"), prices,
    ], how="horizontal")


def title_kernel(rows, cache: Path, device: str):
    """K[i,j] = exp(4 * (cos(title_i, title_j) - 1)) внутри каждого search_id."""
    _, _, vectors, indices, _ = codes(rows, cache, device)
    sizes = rows["search_id"].rle().struct.field("len")
    result = np.zeros((len(rows), sizes.max()), dtype=np.float32)
    start = 0
    for n in sizes:
        sl = slice(start, start + n)
        v = vectors[indices[sl]].astype(np.float32)
        result[sl, :n] = np.exp(4 * (v @ v.T - 1))
        start += n
    return result


def prepare(path: Path, *, labeled: bool, cache: Path, device: str,
            sparse_day: int | None = None) -> Searches:
    print(f"Подготовка {path.name}", flush=True)
    raw = read_csv(path)
    check_keys(raw)
    rows = impressions(raw, sparse_day)
    if sparse_day is not None:
        previous = rows.filter(pl.col("day") == sparse_day)["prev_seconds"]
        print(f"Строк с предыдущим показом на дне {sparse_day} — {(previous > 0).mean():.2%}")
    if labeled:
        y = raw["target"]
        if y.null_count() or not y.is_in([0, 1, 3]).all():
            raise ValueError("Допустимы только метки 0, 1 и 3")
        # Все строки выдачи участвуют в расчёте признаков. Пустые по отклику
        # выдачи уже учтены в истории и исключаются из обучения и расчёта метрики.
        rows = rows.with_columns(y).filter(pl.col("target").max().over("search_id") > 0)
    del raw
    rows = rows.sort("day", *KEYS)
    keys = rows.select("day", *KEYS, *(["target"] if labeled else []))
    rows = rows.drop("target", strict=False).with_columns(pl.col("search_id").rle_id())
    base = base_features(rows)
    # Разбиение для повторного использования векторов фиксированных текстовых моделей.
    lengths = rows["day"].rle().struct.field("len") if labeled else [len(rows)]
    sims = np.zeros((len(rows), rows["search_id"].rle().struct.field("len").max()), np.float32)
    parts = []
    start = 0
    for n in lengths:
        part = rows.slice(start, n)
        parts.append(semantic_features(part, base.slice(start, n), cache, device))
        kernel = title_kernel(part, cache, device)
        sims[start:start + n, :kernel.shape[1]] = kernel
        start += n
    features = base.hstack(pl.concat(parts))
    if not all(features.select(pl.all().is_finite().fill_null(False).all()).row(0)):
        raise ValueError("Пропуск или бесконечное значение в признаках")
    print(f"{len(keys)} строк, {features.width} признаков", flush=True)
    return Searches(keys, features, sims)
