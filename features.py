"""Признаки объявления, покупателя и конкуренции внутри выдачи."""

import polars as pl

from daily import daily_features
from history import previous_impressions


def read_csv(path) -> pl.DataFrame:
    return pl.read_csv(
        path, infer_schema_length=50_000,
        schema_overrides={k: pl.String for k in ("search_id", "item_id", "query", "title")},
    )


def context(df: pl.DataFrame, batch: bool) -> pl.DataFrame:
    # Признаки видят все показы, включая выдачи без действий.
    clean = df.drop("target", strict=False)
    past = previous_impressions(clean)
    return past.hstack(daily_features(clean)) if batch else past


def read_searches(path, *, train: bool, batch: bool = False) -> pl.DataFrame:
    df = read_csv(path)
    df = df.hstack(context(df, batch))
    if train:
        df = df.filter(pl.col("target").max().over("search_id") > 0)
    df = df.sort(["day", "search_id", "item_id"])
    if train:
        df = df.with_columns(pl.col("search_id").rle_id())
    return df


def numeric_features(df: pl.DataFrame) -> pl.DataFrame:
    c = pl.col
    g = "search_id"
    n = pl.len().over(g)
    ctr, age, price = c("pctr"), c("item_age_days"), c("price")
    log_price = price.log1p()
    log_age = age.log1p()
    user_delta = c("price_vs_user_logcat_median_7d")
    item_hours = c("user_item_hours_since_view")
    cat_hours = c("user_logcat_hours_since_view")
    cat_views = c("user_logcat_views_7d")
    user_views = c("user_views_7d")

    def percentile(x, descending=False):
        return (x.rank("average", descending=descending).over(g) - 0.5) / n

    def nearest_gap(x):
        before = x.shift(1).over(g, order_by=x)
        after = x.shift(-1).over(g, order_by=x)
        return pl.min_horizontal(x - before, after - x)

    delta = log_price - log_price.median().over(g)
    centered = ctr - ctr.mean().over(g)
    return df.select(
        "category", "pctr", "price", "item_age_days", "user_known", "user_history_present",
        "user_views_7d", "user_item_views_7d", "user_logcat_views_7d", "user_logcat_view_share_7d",
        "user_item_hours_since_view", "user_logcat_hours_since_view",
        "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
        size=n,
        ctr_rank=percentile(ctr, descending=True),
        ctr_max_gap=ctr.max().over(g) - ctr,
        ctr_nearest=nearest_gap(ctr),
        ctr_mean=ctr.mean().over(g),
        ctr_sd=ctr.std(ddof=0).over(g),
        ctr_delta=centered,
        ctr_z=centered / (ctr.std(ddof=0).over(g) + 1e-6),
        ctr_ratio=ctr / (ctr.mean().over(g) + 1e-6),
        price_rank=percentile(price),
        price_delta=delta,
        price_distance=delta.abs(),
        price_spread=log_price.std(ddof=0).over(g),
        price_median=log_price.median().over(g),
        price_count=pl.len().over(g, "price"),
        price_digits=price.cast(pl.String).str.strip_chars_end("0").str.len_chars(),
        price_nearest=nearest_gap(log_price),
        age_rank=percentile(age),
        age_delta=log_age - log_age.median().over(g),
        age_min_gap=age - age.min().over(g),
        age_median=log_age.median().over(g),
        # Близкие моменты публикации бывают у серий объявлений одного продавца.
        age_nearest=nearest_gap(age),
        user_price_distance=user_delta.abs(),
        user_price_rank=percentile(user_delta.abs()),
        user_price_nearest=user_delta.abs() - user_delta.abs().min().over(g),
        cat_view_ratio=cat_views / (cat_views.max().over(g) + 1),
        cat_recency_gap=cat_hours - cat_hours.min().over(g),
        item_recency_gap=item_hours - cat_hours,
        item_view_share=c("user_item_views_7d") / (cat_views + 1),
        user_activity_share=cat_views / (user_views + 1),
        seen_in_search=(c("user_item_views_7d") > 0).sum().over(g),
    ).cast(pl.Float32).fill_null(-999.0)
