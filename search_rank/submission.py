"""Поиск исходных таблиц и выравнивание прогноза по sample_submission.csv."""

from pathlib import Path

import numpy as np
import polars as pl


KEYS = ["search_id", "item_id"]


def csv_path(directory: Path, name: str) -> Path:
    for suffix in (".csv", ".csv.gz"):
        path = directory / (name + suffix)
        if path.is_file():
            return path
    raise FileNotFoundError(f"В {directory} нужен {name}.csv или {name}.csv.gz")


def align(template: pl.DataFrame, keys: pl.DataFrame, scores: np.ndarray) -> pl.DataFrame:
    if template.height != keys.height or len(scores) != keys.height:
        raise ValueError("Число прогнозов, показов и строк в шаблоне должно совпадать")
    predicted = keys.select(KEYS).with_columns(pl.Series("score", scores))
    answer = template.select(KEYS).join(
        predicted, on=KEYS, how="left", validate="1:1", maintain_order="left"
    )
    if answer["score"].null_count() or not answer["score"].is_finite().all():
        raise ValueError("Пропущенная пара или некорректный score")
    return answer
