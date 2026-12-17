"""Итоговый ансамбль с оценкой цены по заголовку и ветвью без pctr."""

import numpy as np

from search_rank.baseline import guard_split, rank
from search_rank.intent_net import fit_intent
from search_rank.listwise import normalize
from search_rank.market import price_adjustment, price_distribution, title_vectors

# Отбрасываем также группы, где pctr влияет на веса соседей или агрегаты цен.
EXCLUDE = (
    "pctr", "ctr", "cost_", "prev_pctr", "peer_", "sem_p", "popular", "price_focus",
    "title_focus", "price_near", "price_extra", "title_near", "title_extra",
    "joint_near", "sim_extra",
)


def independent_features(frame):
    return frame.select([k for k in frame.columns if not k.startswith(EXCLUDE)])


def fit_independent(train, candidates, threads):
    """Та же архитектура IntentNet, отдельные параметры и вход без pctr."""
    guard_split(train.keys, candidates.keys)
    x = normalize(independent_features(train.features), independent_features(candidates.features))
    return fit_intent(x, train, candidates, threads, independent=True)


def combine(baseline, correction, independent, features):
    # Порог применяется по выдаче. Статистики других запросов для выбора веса не нужны.
    high = features["ctr_mean"].to_numpy() > 0.18
    shift = np.where(high, 0.40 * (independent - baseline["blend"]), 0.0)
    return {
        "pctr": baseline["pctr"],
        "V4": baseline["V4"],
        "V4_price": baseline["V4"] + correction,
        "V5": baseline["V4"] + correction + shift,
    }


def price_signal(train, candidates, vectors, other_vectors, threads):
    guard_split(train.keys, candidates.keys)
    prob = price_distribution(train, vectors, other_vectors, threads)
    return price_adjustment(prob, candidates.features["price"], candidates.keys["search_id"])


def predict(train, test, train_path, test_path, options, threads):
    baseline = rank(train, test, threads)
    expert = fit_independent(train, test, threads)
    first = title_vectors(train_path, train.keys, by_day=True, **options)
    second = title_vectors(test_path, test.keys, by_day=False, **options)
    change = price_signal(train, test, first, second, threads)
    return combine(baseline, change, expert, test.features)["V5"]
