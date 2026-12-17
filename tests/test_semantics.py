import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

from search_rank.language import cache_path, codes
from search_rank.semantics import semantic_features


def mock_encode(texts, device):
    if texts.width == 2:
        return np.arange(len(texts), dtype=np.float32)
    return np.eye(len(texts), 384, dtype=np.float32)


class TestSemantics(unittest.TestCase):
    def test_unique_texts_cache_and_missing_query(self):
        df = pl.DataFrame({
            "search_id": [1, 1, 1, 2],
            "query": ["телефон", "телефон", "телефон", None],
            "title": ["телефон", "чехол", "телефон", None],
            "price": [100, 10, 200, 0], "pctr": [0.2, 0.1, 0.3, 0.5],
            "user_logcat_median_view_price_7d": [150, 150, 150, None],
            "user_item_views_7d": [0, 0, 1, 0],
            "item_age_days": [1, 2, 3, 4],
        })
        features = pl.DataFrame({"soft_f1_z": [0.0] * 4, "soft_idf_z": [0.0] * 4})
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            self.assertNotEqual(cache_path(df, cache), cache_path(df.reverse(), cache))
            with patch("search_rank.language.encode", side_effect=mock_encode) as encoder:
                codes(df, cache, "cpu")
                output = semantic_features(df, features, cache, "cpu")
                self.assertEqual(encoder.call_count, 3)
        self.assertEqual(output["rr"].to_list(), [0, 1, 0, 2])
        self.assertEqual(output["semantic"].to_list()[:3], [1, 0, 1])
        self.assertTrue(np.isfinite(output.to_numpy()).all())
