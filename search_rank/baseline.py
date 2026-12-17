"""Базовый ансамбль и проверка временной границы."""

import polars as pl

from search_rank.data import Searches
from search_rank.intent_net import fit_intent
from search_rank.listwise import fit_listwise, normalize
from search_rank.trees import fit_predict


def guard_split(train: pl.DataFrame, candidates: pl.DataFrame):
    if "target" not in train.columns or "target" in candidates.columns:
        raise ValueError("Метки допустимы только на стороне обучения")
    if train.is_empty() or candidates.is_empty():
        raise ValueError("Для проверки нужны обе части выборки")
    # Даже для последнего показа суток метку можно считать зрелой через полные сутки.
    if train["day"].max() + 2 > candidates["day"].min():
        raise ValueError("Между обучением и прогнозом нужны полные сутки для сбора меток")
    if train["search_id"].is_in(candidates["search_id"].implode()).any():
        raise ValueError("Одна выдача встретилась в обеих частях")


def adjustment(x):
    """Фиксированные поправки. Каждая величина относится к текущей выдаче."""
    return (
        0.35 * x["cost_concentrated"].to_numpy()
        + 0.04 * x["rr"].to_numpy()
        + 0.04 * x["title_focus"].to_numpy()
        - 0.15 * (x["price_rank"].to_numpy() - 0.5)
    )


def rank(train: Searches, candidates: Searches, threads: int):
    guard_split(train.keys, candidates.keys)
    a, b = train.features, candidates.features
    tree = fit_predict(train.keys, a, b, threads)
    x = normalize(a, b)
    net = fit_listwise(x, train.keys, candidates.keys["search_id"], threads)
    intent = fit_intent(x, train, candidates, threads)
    mixed = 0.25 * tree + 0.25 * net + 0.50 * intent
    return {
        "pctr": b["pctr"].to_numpy(), "CatBoost": tree, "SearchNet": net,
        "IntentNet": intent, "blend": mixed, "V4": mixed + adjustment(b),
    }


def fold(data: Searches, day: int):
    train = data.days(pl.col("day") <= day - 2)
    valid = data.days(pl.col("day") == day)
    labels = valid.keys
    candidates = Searches(labels.drop("target"), valid.features, valid.similarity)
    guard_split(train.keys, candidates.keys)
    return train, candidates, labels
