import unittest

import polars as pl

from repeats import pair_context


class TestPairs(unittest.TestCase):
    def test_overlap_and_day_boundary(self):
        df = pl.DataFrame({
            "search_id": ["a", "a", "b", "b", "c"],
            "item_id": ["x", "y", "x", "y", "x"],
            "day": [3, 3, 3, 3, 4],
            "pctr": [0.12, 0.1, 0.17, 0.11, 0.75],
            "item_age_days": [1.0, 3.0, 1.01, 3.01, 2.0],
            "query": ["часы", "часы", "часы", "часы", None],
            "user_views_7d": [12] * 5,
            "user_logcat_views_7d": [7] * 5,
            "user_logcat_median_view_price_7d": [1000] * 5,
        })
        values = pair_context(df)
        self.assertEqual(values["next_common"].to_list(), [2, 2, -999, -999, -999])
        self.assertAlmostEqual(values["next_centered"][0], 0.02)
        self.assertAlmostEqual(values["prior_diff"][2], -0.05)
        self.assertEqual(values["prior_gap"][-1], -999)
        permuted = df.reverse().with_columns(target=pl.lit(3))
        self.assertTrue(pair_context(permuted).reverse().equals(values))
