"""Семантика запроса и сравнение с близкими по смыслу предложениями."""

import numpy as np
import polars as pl

from search_rank.language import codes

SIMILARITY = [
    "semantic", "sem_z", "sem_gap", "sem_rank", "sem_near", "sem_central", "sem_central_z",
    "sem_mass", "sem_p", "sem_price", "sem_pp", "sem_age", "sem_rel",
    "sem_mv", "sem_mv2", "sem_relcent",
]
NEIGHBORS = [
    "price_near", "price_extra", "title_near", "title_extra", "joint_near",
    "price_focus", "title_focus", "sim_extra", "popular_near", "peer_ctr", "peer_text",
]


def zscore(a, smoothing=1e-5):
    return (a - a.mean()) / (a.std() + smoothing)


def softmax(a):
    weights = np.exp(a - a.max())
    return weights / weights.sum()


def related(sim, price, ctr, age, relevance, viewed):
    # На диагонали нет соседей. Слабые совпадения сглаживаем к нулю.
    sim = sim.copy()
    np.fill_diagonal(sim, 0)
    z = zscore(ctr, 1e-6)
    mass = np.maximum(sim - 0.4, 0) ** 3
    total = mass.sum(1) + 0.04
    weights = mass / total[:, None]
    close = mass * np.exp(-np.abs(price[:, None] - price))
    close /= close.sum(1)[:, None] + 0.04
    central = (sim.sum(1) + 1) / np.int64(len(ctr))
    rel = relevance
    return np.column_stack([
        rel, zscore(rel, 0.012), rel - rel.max(), (rel[:, None] < rel).mean(1),
        sim.max(1), central, zscore(central, 0.01), total,
        weights @ z, weights @ price - price * weights.sum(1), close @ z,
        weights @ age - age * weights.sum(1), weights @ (rel - rel.mean()),
        (sim * viewed).max(1), weights @ viewed, rel - central,
    ])


def neighborhood(sim, price, ctr, age, viewed, budget, text, semantic, cross):
    # Гипотеза о наиболее подходящих позициях на основе нескольких сигналов.
    p = zscore(ctr)
    affordable = -(budget > 0).astype(float) * zscore(abs(price - budget))
    relevance = (p + 0.67 * text + 0.28 * semantic + 0.2 * cross
                 + 0.4 * affordable - 0.18 * zscore(age) + 0.8 * viewed)
    w = softmax(1.6 * relevance)
    price_sim = np.exp(-np.abs(price[:, None] - price))
    text_sim = np.exp((sim - 1) * 4)

    def proximity(matrix, weight):
        return (matrix @ weight - weight) / (1 - weight + 0.001)

    cost = proximity(price_sim, w)
    title = proximity(text_sim, w)
    peers = price_sim ** 0.5 * text_sim
    np.fill_diagonal(peers, 0)
    peers /= peers.sum(axis=1, keepdims=True) + 0.3
    return np.column_stack([
        cost, cost - price_sim.mean(1), title, title - text_sim.mean(1),
        (price_sim * text_sim) @ w, zscore(price_sim @ w), zscore(sim @ w),
        sim @ w - sim.mean(1), proximity(text_sim, softmax(1.6 * p)), peers @ p, peers @ text,
    ])


def semantic_features(df, features, cache, device):
    q, qidx, titles, tidx, logits = codes(df, cache, device)
    g = df["search_id"]
    r = pl.col("rr")
    cross = pl.DataFrame({"rr": logits}).select(
        "rr", rr_z=(r - r.mean().over(g)) / (r.std(ddof=0).over(g) + 0.1),
        rr_rank=r.rank(descending=True).over(g) / pl.len().over(g),
        rr_delta=r - r.max().over(g), rr_mean=r.mean().over(g), rr_sd=r.std(ddof=0).over(g),
    ).cast(pl.Float32)
    price = df["price"].log1p().to_numpy()
    budget = df["user_logcat_median_view_price_7d"].fill_null(0).log1p().to_numpy()
    age = df["item_age_days"].log1p().to_numpy()
    ctr = df["pctr"].to_numpy()
    seen = df["user_item_views_7d"].fill_null(0).to_numpy() > 0
    text = (features["soft_idf_z"] * 0.5 + features["soft_f1_z"] * 0.5).to_numpy()
    rr_z = cross["rr_z"].to_numpy()
    first = np.empty((len(df), len(SIMILARITY)), np.float32)
    second = np.empty((len(df), len(NEIGHBORS)), np.float32)
    start = 0
    for size in g.rle().struct.field("len"):
        sl = slice(start, start + size)
        vectors = titles[tidx[sl]].astype(np.float32)
        dot = (vectors * q[qidx[sl]].astype(np.float32)).sum(1)
        sim = vectors @ vectors.T
        first[sl] = related(sim, price[sl], ctr[sl], age[sl], dot, seen[sl])
        second[sl] = neighborhood(
            sim, price[sl], ctr[sl], age[sl], seen[sl], budget[sl], text[sl],
            first[sl, 1], rr_z[sl],
        )
        start += size
    return pl.concat([
        pl.DataFrame(first, schema=SIMILARITY, orient="row"), cross,
        pl.DataFrame(second, schema=NEIGHBORS, orient="row"),
    ], how="horizontal")
