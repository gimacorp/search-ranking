"""Информация о похожих объявлениях из той же выдачи."""

import polars as pl


def _group_features(df: pl.DataFrame) -> pl.DataFrame:
    c = pl.col
    group = "search_id"
    ctr = c("pctr")
    z = (ctr - ctr.mean().over(group)) / (ctr.std(ddof=0).over(group) + 1e-6)
    title = (
        c("title").fill_null("").str.to_lowercase()
        .str.replace_all(r"[^\p{L}\d]+", " ").str.strip_chars()
    )
    x = df.select(group, z=z, price=c("price").log1p(), title=title).with_row_index("row")

    def other_ctr(key):
        # Исключаем само объявление. Два условных соседа со средним pctr
        # сглаживают значение для редких слов и коротких групп.
        keys = [group, key]
        return (c("z").sum().over(keys) - c("z")) / (pl.len().over(keys) + 1)

    tokens = (
        x.with_columns(word=c("title").str.split(" ").list.unique(maintain_order=True))
        .explode("word")
        .with_columns(
            strength=other_ctr("word"),
            count=pl.len().over(group, "word"),
            total=c("price").sum().over(group, "word"),
        )
        .with_columns(delta=(c("total") - c("count") * c("price")) / (c("count") + 1))
    )
    by_word = tokens.group_by("row", maintain_order=True).agg(
        peer_mean=c("strength").mean(),
        peer_min=c("strength").min(),
        peer_max=c("strength").max(),
        peer_price=c("delta").mean(),
        peer_count=c("count").mean(),
    ).drop("row")
    by_title = x.select(
        peer_prefix=other_ctr(c("title").str.slice(0, 10)),
        peer_suffix=other_ctr(c("title").str.slice(-10)),
        peer_title=other_ctr("title"),
    )
    # Убираем погрешность суммирования у нуля до разбиения признаков на бины.
    return by_word.hstack(by_title).select(pl.all().round(10)).cast(pl.Float32)


def peer_features(df: pl.DataFrame) -> pl.DataFrame:
    """Порции из целых выдач ограничивают объём памяти при explode."""
    compact = df.select("search_id", "price", "pctr", "title")
    batches = compact.with_columns(batch=pl.col("search_id").rle_id() // 2500)
    return pl.concat(
        _group_features(part) for part in batches.partition_by("batch", maintain_order=True)
    )
