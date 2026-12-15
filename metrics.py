"""Оценка порядка объявлений внутри выдач."""

import numpy as np
import polars as pl


DISCOUNT = 1 / np.log2(np.arange(2, 12))
CUM_DISCOUNT = np.r_[0.0, DISCOUNT.cumsum()]


def ideal_dcg(positive, contacts):
    """Каждое действие даёт 1, каждый контакт дополнительно даёт 2."""
    return CUM_DISCOUNT[np.minimum(positive, 10)] + 2 * CUM_DISCOUNT[np.minimum(contacts, 10)]


def ndcg_by_search(frame: pl.DataFrame, scores) -> pl.DataFrame:
    """Возвращает одну строку на каждую выдачу с хотя бы одним действием."""
    score = pl.Series("score", scores, dtype=pl.Float64)
    if len(score) != frame.height or score.null_count() or not score.is_finite().all():
        raise ValueError("Для каждой строки нужен один конечный score")
    ranked = (
        frame.select("search_id", "item_id", "target")
        .with_columns(score)
        .sort(["search_id", "score", "item_id"], descending=[False, True, False])
    )
    y = ranked["target"].to_numpy()
    sizes = ranked["search_id"].rle().struct.field("len").to_numpy()
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    rank = np.arange(len(y)) - np.repeat(starts, sizes)
    top = rank < len(DISCOUNT)
    weighted = np.zeros(len(y))
    weighted[top] = y[top] * DISCOUNT[rank[top]]
    dcg = np.add.reduceat(weighted, starts)
    idcg = ideal_dcg(np.add.reduceat(y > 0, starts), np.add.reduceat(y == 3, starts))
    active = idcg > 0
    return pl.DataFrame({
        "search_id": ranked["search_id"].gather(starts[active]),
        "ndcg": dcg[active] / idcg[active],
    })
