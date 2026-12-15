"""Сходство запроса с заголовком и контекст остальных заголовков в выдаче."""

from collections import Counter
from itertools import groupby
from math import log
from operator import itemgetter
import re

import numpy as np
import polars as pl
from rapidfuzz import fuzz


# «GTX750-Ti» и «gtx 750 ti» дают одинаковые токены. Числа сравниваем целиком.
_TOKEN = re.compile(r"[^\W\d_]+|\d+")
_NAMES = [
    "query_len", "title_len", "title_words", "title_caps", "title_latin",
    "query_numbers", "title_numbers", "number_recall", "number_extra",
    "recall", "precision", "prefix_recall", "idf_recall", "first_token",
    "phrase", "ratio", "partial", "sorted_ratio", "duplicates", "centrality",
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
    norm = sum(idf.values()) or 1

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
            len(matched) / max(1, len(q_keys)), sum(idf[k] for k in matched) / norm,
            bool(words and words[0] in title), bool(q_text and q_text in text),
            fuzz.ratio(q_text, text) if q_text else 0,
            fuzz.partial_ratio(q_text, text) if q_text else 0,
            fuzz.token_sort_ratio(q_text, text) if q_text else 0,
            counts[text], centrality / max(1, len(stems) * (len(titles) - 1)),
            "новый" in title or "новая" in title or "новые" in title or "новое" in title,
            "оригинал" in title or "original" in title,
        )


def text_features(df: pl.DataFrame) -> pl.DataFrame:
    """Принимает смежные строки каждой выдачи. Сохраняет порядок строк."""
    rows = df.select("search_id", "query", "title").iter_rows()
    values = np.empty((len(df), len(_NAMES)), dtype=np.float32)
    start = 0
    for _, group in groupby(rows, key=itemgetter(0)):
        batch = list(group)
        query = batch[0][1] or ""
        end = start + len(batch)
        values[start:end] = list(_search_features(query, [t or "" for _, _, t in batch]))
        start = end

    result = pl.DataFrame(values, schema=_NAMES, orient="row")
    # Разрыв с лучшим совпадением: одна и та же близость имеет разный смысл
    # в выдаче со слабым и со строгим соответствием запросу.
    scores = pl.col("idf_recall", "sorted_ratio", "partial")
    result = result.with_columns(
        (scores - scores.max().over(df["search_id"])).name.suffix("_gap"),
        (pl.col("title_len") - pl.col("title_len").mean().over(df["search_id"])).alias("len_diff"),
    )
    return result.select(pl.all().name.prefix("txt_"))
