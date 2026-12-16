"""Близость цены к ценам наиболее релевантных предложений."""

import numpy as np
import polars as pl


def price_context(df: pl.DataFrame) -> pl.DataFrame:
    """Вход — целые выдачи с признаками soft_idf_z, soft_f1_z."""
    g = "search_id"

    def z(a):
        return (a - a.mean()) / (a.std() + 1e-5)

    data = df.select(
        price=pl.col("price").log1p(),
        ctr=pl.col("pctr"),
        relevance=(pl.col("soft_idf_z") + pl.col("soft_f1_z")) / 2,
        user=pl.col("user_logcat_median_view_price_7d").fill_null(0).log1p(),
    ).to_numpy()
    names = [
        "cost_density", "cost_shift", "cost_concentrated",
        "cost_near", "cost_delta", "cost_distance_shift",
    ]
    result = np.zeros((len(df), len(names)), dtype=np.float32)
    start = 0
    for n in df[g].rle().struct.field("len"):
        sl = slice(start, start + n)
        start += n
        if n < 2:
            continue
        p, ctr, text, user = data[sl].T
        ctr = z(ctr)
        budget = -z(abs(p - user)) * (user > 0)

        # Чем ближе цены, тем больше влияние конкурентов. Вычитаем вклад
        # самого объявления при оценке концентрации цен конкурентов.
        similarity = np.exp(-abs(p[:, None] - p[None, :]))
        w = np.exp(ctr + text)
        density = (similarity @ w - w) / (w.sum() - w)
        common = (similarity.sum(axis=1) - 1) / (n - 1)

        # Вторая оценка учитывает бюджет и отдаёт больше веса высокому pctr.
        top = np.exp(np.clip(2 * ctr + text + 0.5 * budget, -12, 12))
        mean = top @ p / top.sum()
        delta = p - mean
        result[sl] = np.column_stack([
            density, density - common, similarity @ top / top.sum(),
            np.exp(-abs(delta)), delta, abs(delta) - abs(p - p.mean()),
        ])
    return pl.DataFrame(result, schema=names, orient="row")
