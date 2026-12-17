"""Повторные показы. Число дней с момента публикации задаёт порядок внутри item_id."""

import polars as pl


def previous_impressions(df: pl.DataFrame) -> pl.DataFrame:
    """Для каждого показа находим предшествующий показ товара в тот же день."""
    c = pl.col
    keys = ["day", "item_id"]
    age = "item_age_days"
    # При одинаковом возрасте порядок неизвестен. Объединяем такие показы.
    events = (
        df.select(*keys, age, "query", "pctr")
        .filter(pl.struct(keys).is_duplicated())
        .group_by(*keys, age)
        .agg(
            query=pl.when(c("query").n_unique() == 1).then(c("query").first()),
            pctr=c("pctr").mean(),
        )
        .sort(*keys, age)
        .select(
            *keys, age,
            prev_seconds=c(age).diff().over(keys) * 86400,
            prev_query=c("query").shift().over(keys),
            prev_pctr=c("pctr").shift().over(keys),
        )
        .filter(c("prev_seconds") > 0)
    )
    paired = df.select(*keys, age, "search_id", "query", "pctr").join(
        events, on=[*keys, age], how="left", maintain_order="left"
    )
    same = (c("query") == c("prev_query")).fill_null(False)
    recent = (c("prev_seconds") < 3600).fill_null(False)
    return paired.select(
        "prev_seconds",
        prev_same_query=same,
        prev_same_recent=same & recent,
        prev_pctr_shift=c("pctr") - c("prev_pctr"),
        prev_pctr_ratio=(c("pctr") + 1e-5) / (c("prev_pctr") + 1e-5),
        prev_share=recent.mean().over("search_id"),
        prev_same_share=(same & recent).mean().over("search_id"),
    ).cast(pl.Float32).fill_null(-999.0)
