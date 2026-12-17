import hashlib

import numpy as np
import polars as pl


def example(search, day, age, count=3):
    return pl.DataFrame({
        "search_id": [search] * count, "day": [day] * count,
        "item_id": [str(i) for i in range(count)],
        "category": [5] * count, "query": ["телефон"] * count,
        "title": [f"Телефон {i}" for i in range(count)],
        "pctr": [0.04 * (i + 1) for i in range(count)],
        "price": [300 + 70 * i for i in range(count)],
        "item_age_days": [float(age + i) for i in range(count)],
        "user_known": [1] * count, "user_history_present": [1] * count,
        "user_views_7d": [10] * count, "user_item_views_7d": [1] + [0] * (count - 1),
        "user_logcat_views_7d": [3] * count, "user_logcat_view_share_7d": [0.3] * count,
        "user_item_hours_since_view": [47.5] + [None] * (count - 1),
        "user_logcat_hours_since_view": [27.0] * count,
        "user_logcat_median_view_price_7d": [320] * count,
        "price_vs_user_logcat_median_7d": [np.log((300 + 70 * i) / 320) for i in range(count)],
        "target": [1] + [0] * (count - 1),
    })


def encode_fixture(texts, device):
    """Фиксированное отображение текста для запуска тестов без скачивания весов."""
    hashes = [hashlib.sha256(str(row).encode()).digest()[0] for row in texts.rows()]
    if texts.width == 2:
        return np.asarray(hashes, np.float32) / 255
    return np.eye(384, dtype=np.float32)[hashes]
