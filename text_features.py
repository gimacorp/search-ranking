"""Сходство запроса с заголовком и контекст остальных заголовков в выдаче."""

from collections import Counter
from functools import lru_cache
from itertools import groupby
from math import fsum, log
from operator import itemgetter
import re

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process


# «GTX750-Ti» и «gtx 750 ti» дают одинаковые токены. Числа сравниваем целиком.
_TOKEN = re.compile(r"[^\W\d_]+|\d+")
_NAMES = [
    "query_len", "title_len", "title_words", "title_caps", "title_latin",
    "query_numbers", "title_numbers", "number_recall", "number_extra",
    "recall", "precision", "prefix_recall", "idf_recall", "first_token",
    "substring", "ratio", "partial", "sorted_ratio", "duplicates", "centrality",
    "new", "original",
]


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("ё", "е"))


def _keys(words: list[str]) -> set[str]:
    # Совпадение по началу слова учитывает часть падежных окончаний.
    return {w if w.isdecimal() else w[:4] for w in words}


def _search_features(query: str, titles: list[str]):
    words = _tokens(query)
    q = set(words)
    q_digits = {w for w in q if w.isdecimal()}
    q_text = " ".join(words)
    q_keys = _keys(words)

    tokenized = [_tokens(t) for t in titles]
    normalized = [" ".join(t) for t in tokenized]
    counts = Counter(normalized)
    keys = [_keys(t) for t in tokenized]
    frequency = Counter(k for title in keys for k in title)
    # Внутри выдачи редкое слово запроса лучше выделяет подходящие объявления.
    idf = {k: 1 + log((len(titles) + 1) / (1 + frequency[k])) for k in q_keys}
    norm = fsum(idf.values()) or 1

    for raw, tokens, text, stems in zip(titles, tokenized, normalized, keys):
        title = set(tokens)
        digits = {w for w in title if w.isdecimal()}
        overlap = len(q & title)
        matched = q_keys & stems
        centrality = sum(frequency[k] - 1 for k in stems)
        yield (
            len(query), len(raw), len(tokens), sum(map(str.isupper, raw)),
            sum(w.isascii() and w.isalpha() for w in tokens),
            len(q_digits), len(digits), len(q_digits & digits) / max(1, len(q_digits)),
            len(digits - q_digits), overlap / max(1, len(q)), overlap / max(1, len(title)),
            len(matched) / max(1, len(q_keys)), fsum(idf[k] for k in matched) / norm,
            bool(words and words[0] in title), bool(q_text and q_text in text),
            fuzz.ratio(q_text, text) if q_text else 0,
            fuzz.partial_ratio(q_text, text) if q_text else 0,
            fuzz.token_sort_ratio(q_text, text) if q_text else 0,
            counts[text], centrality / max(1, len(stems) * (len(titles) - 1)),
            "новый" in title or "новая" in title or "новые" in title or "новое" in title,
            "оригинал" in title or "original" in title,
        )


_STOP = {"для", "на", "из", "с", "по", "и", "к", "в", "от", "под", "купить", "продам"}
_TRANS = str.maketrans(dict(zip(
    "абвгдежзийклмнопрстуфхцчшщъыьэюя",
    "a b v g d e zh z i i k l m n o p r s t u f h ts ch sh shch _ i _ e yu ya".split(),
    strict=True,
)))
_ALIAS = {
    "айфон": "iphone", "самсунг": "samsung", "макбук": "macbook",
    "пс": "ps", "плейстейшен": "ps", "playstation": "ps", "иксбокс": "xbox",
    "пк": "pc", "бмв": "bmw", "гб": "gb", "тб": "tb", "про": "pro",
}
_SOFT_NAMES = ["soft_recall", "soft_precision", "soft_f1", "soft_idf", "soft_distinct",
          "soft_missed", "soft_bigram", "soft_sorted", "soft_numeric"]


@lru_cache(maxsize=80_000)
def _key(token):
    return _ALIAS.get(token) or token.translate(_TRANS).replace("_", "")


def _transliterated(text):
    words = _tokens(text)
    return list(dict.fromkeys(_key(w) for w in words if w not in _STOP)) or [""]


def _number_gap(q, t):
    # Ближайшая к запросу модель, размер или год. Отдельный код при отсутствии чисел.
    if not q:
        return -1
    numbers = [int(w) for w in t if w.isdecimal()]
    return min((abs(a - b) / max(1, a, b) for a in q for b in numbers), default=2)


def _soft_matches(query, titles):
    q = _transliterated(query)
    tokens = [_transliterated(t) for t in titles]
    flat = [word for t in tokens for word in t]
    offsets = np.cumsum([0] + [len(t) for t in tokens[:-1]])

    # Матрица сходства всех слов выдачи с запросом. Степень уменьшает вклад
    # случайных частичных совпадений. Для чисел нужно точное совпадение.
    similarity = (process.cdist(q, flat, scorer=fuzz.ratio, score_cutoff=55) * 0.01) ** 3
    for row, word in zip(similarity, q):
        if word.isdecimal():
            row[:] = row == 1
        if not word:
            row[:] = 0
    # Для каждого слова запроса оставляем лучшее соответствие в каждом заголовке.
    matches = np.maximum.reduceat(similarity, offsets, axis=1)
    weight = np.sqrt([min(10, len(w)) for w in q])
    recall = weight @ matches / max(1, weight.sum())
    precision = np.add.reduceat(similarity.max(axis=0), offsets) / np.diff(np.r_[offsets, len(flat)])
    f1 = 2 * precision * recall / (precision + recall + 1e-6)

    idf = np.log((1 + len(titles)) / (1 + matches.sum(axis=1)))
    weighted = (weight * idf) @ matches / max(1, (weight * idf).sum())
    distinct = (idf[:, None] * matches).max(axis=0)
    missed = (idf[:, None] * (matches.max(axis=1, keepdims=True) - matches)).max(axis=0)

    pairs = set(zip(q, q[1:]))
    bigram = [len(pairs.intersection(zip(t, t[1:]))) for t in tokens]
    q_text = " ".join(q)
    sorted_ratio = [fuzz.token_sort_ratio(q_text, " ".join(t)) if q_text else 0 for t in tokens]
    nums = [int(w) for w in q if w.isdecimal()]
    gap = [_number_gap(nums, t) for t in tokens]
    return np.column_stack([recall, precision, f1, weighted, distinct, missed, bigram, sorted_ratio, gap])


def text_features(df: pl.DataFrame) -> pl.DataFrame:
    """Принимает смежные строки каждой выдачи. Сохраняет порядок строк."""
    rows = df.select("search_id", "query", "title").iter_rows()
    values = np.empty((len(df), len(_NAMES)), dtype=np.float32)
    soft = np.empty((len(df), len(_SOFT_NAMES)), dtype=np.float32)
    start = 0
    for _, group in groupby(rows, key=itemgetter(0)):
        batch = list(group)
        query = batch[0][1] or ""
        end = start + len(batch)
        titles = [t or "" for _, _, t in batch]
        values[start:end] = list(_search_features(query, titles))
        soft[start:end] = _soft_matches(query, titles)
        start = end

    result = pl.DataFrame(values, schema=_NAMES, orient="row")
    # Разрыв с лучшим совпадением: одна и та же близость имеет разный смысл
    # в выдаче со слабым и со строгим соответствием запросу.
    scores = pl.col("idf_recall", "sorted_ratio", "partial")
    result = result.with_columns(
        (scores - scores.max().over(df["search_id"])).name.suffix("_gap"),
        (pl.col("title_len") - pl.col("title_len").mean().over(df["search_id"])).alias("len_diff"),
    )
    scores = pl.col("soft_f1", "soft_idf")
    g = df["search_id"]
    aligned = pl.DataFrame(soft, schema=_SOFT_NAMES, orient="row").with_columns(
        (scores - scores.max().over(g)).name.suffix("_gap"),
        ((scores - scores.mean().over(g)) / (scores.std(ddof=0).over(g) + 0.05)).name.suffix("_z"),
    )
    return result.select(pl.all().name.prefix("txt_")).hstack(aligned)
