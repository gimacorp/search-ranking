"""Независимая сверка предыдущих показов на исходных CSV без доступа к target."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from search_rank.history import previous_impressions
from search_rank.submission import csv_path

COLUMNS = ["day", "search_id", "item_id", "item_age_days", "pctr", "query"]


def audit_day(rows):
    """Проверяем сортировку со сдвигом независимым двоичным поиском по возрасту."""
    c = pl.col
    age = "item_age_days"
    lag = previous_impressions(rows)
    ticks = (
        rows.group_by("item_id", age)
        .agg(c("pctr").mean().alias("prior_ctr"))
        .sort("item_id", age)
    )
    # Внутри одного дня ищем последнее событие со строго меньшим возрастом.
    # Левый край блока совпадений исключает сразу все одновременные показы.
    ticks = ticks.with_columns(c(age).alias("prior_age"))
    match = (
        rows.with_row_index("row").sort("item_id", age)
        .join_asof(ticks, by="item_id", on=age, strategy="backward",
                   allow_exact_matches=False, check_sortedness=False)
        .sort("row")
    )
    expected = match.select(
        prev_seconds=(c(age) - c("prior_age")) * 86400,
        prev_pctr_shift=c("pctr") - c("prior_ctr"),
    ).cast(pl.Float32).fill_null(-999)
    np.testing.assert_allclose(lag.select(expected.columns).to_numpy(), expected.to_numpy(),
                               atol=1e-7, rtol=1e-6)
    return int((lag["prev_seconds"] > 0).sum())


def audit(path: Path):
    raw = pl.read_csv(path, columns=COLUMNS, schema_overrides={
        col: pl.String for col in ["search_id", "item_id", "query"]
    })
    # При неизменной дате публикации (возраст − день) различается только на
    # внутрисуточную долю дня. Используем эту величину только в аудите.
    offset = pl.col("item_age_days") - pl.col("day")
    span = raw.group_by("item_id").agg(span=offset.max() - offset.min())["span"]
    if span.max() > 1.001:
        raise ValueError("Проверьте возможные сбросы возраста объявления")
    found = sum(audit_day(day) for day in raw.partition_by("day"))
    print(f"{path.name} — проверено {len(raw)} строк, с историей {found} ({found / len(raw):.2%}), "
          f"максимальный разброс возраста с поправкой на день {span.max():.6f} суток")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    for name in ("train", "test"):
        audit(csv_path(args.data_dir, name))
