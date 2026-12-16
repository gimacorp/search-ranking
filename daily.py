"""Статистики по всему дню для пакетного ранжирования готовой выгрузки.

В пакетном режиме видны в том числе показы после текущего. Для скоринга
на момент запроса этот модуль следует исключить (флаг --mode past).
"""

import polars as pl

ITEM = ["day", "item_id"]
CONTEXT = ["user_views_7d", "user_logcat_views_7d", "user_logcat_median_view_price_7d"]


def daily_features(df: pl.DataFrame) -> pl.DataFrame:
    """Два уровня сравнения pctr. Порядок строк сохраняется, метки не используются."""
    c = pl.col
    rows = df.select(*ITEM, "search_id", "pctr", "item_age_days", "query", *CONTEXT)
    rows = rows.with_row_index("row")
    repeated = rows.filter(pl.struct(ITEM).is_duplicated()).sort(*ITEM, "search_id")
    result = rows.select("row", "search_id")
    ctr = c("pctr")
    age = c("item_age_days")

    # Совпадение счётчиков и бюджета описывает похожий контекст.
    # Оно не гарантирует, что покупатель один и тот же.
    for prefix, keys in [("day_", ITEM), ("context_", ITEM + CONTEXT)]:
        n = pl.len().over(keys)
        high, low = ctr.max().over(keys), ctr.min().over(keys)
        # Среднее прочих показов. Для одиночного контекста оно равно нулю,
        # а отличить такой случай позволяет count.
        other = (ctr.sum().over(keys) - ctr) / pl.max_horizontal(1, n - 1)
        stats = repeated.select(
            "row",
            count=n,
            queries=c("query").n_unique().over(keys),
            high=high,
            low=low,
            other=other,
            gap=high - ctr,
            lift=ctr - low,
            diff=other - ctr,
            gap_ratio=(high - ctr) / (ctr + 0.001),
            diff_ratio=(other - ctr) / (ctr + 0.001),
            std=ctr.std(ddof=0).over(keys),
            span_seconds=(age.max().over(keys) - age.min().over(keys)) * 86400,
            rank=ctr.rank("min", descending=True).over(keys),
            distinct=ctr.n_unique().over(keys),
        ).select("row", pl.exclude("row").name.prefix(prefix))
        result = result.join(stats, on="row", how="left", maintain_order="left")
    return result.select(
        pl.exclude("row", "search_id"),
        day_repeat_share=c("day_gap").is_not_null().mean().over("search_id"),
        day_max_gap=c("day_gap").max().over("search_id"),
    ).cast(pl.Float32).fill_null(-999.0)
