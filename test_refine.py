import unittest

import numpy as np
import polars as pl

from refine import combine


class TestRefinement(unittest.TestCase):
    def test_calibration_and_single_appearance(self):
        table = pl.DataFrame({
            "day_count": [1, 2, 2],
            "past": [0.0, 0.0, 0.0],
            "batch": [100.0, 1.0, 1.0],
            "net": [0.0] * 3,
            "expert": [1000.0, 2.0, 0.0],
            "cost_concentrated": [0.0] * 3,
            "price_rank": [0.5] * 3,
            "rr": [0.0] * 3,
            "title_focus": [0.0] * 3,
        })
        np.testing.assert_allclose(combine(table), [0, 1, 0])
        shifted = table.with_columns(pl.col("expert") + 10)
        np.testing.assert_allclose(combine(shifted), combine(table))
        np.testing.assert_allclose(combine(table.head(1)), [0])
