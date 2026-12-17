import unittest

import numpy as np
import polars as pl

from search_rank.metrics import ndcg_by_search


class TestNDCG(unittest.TestCase):
    def test_grades_ties_and_empty_search(self):
        data = pl.DataFrame({
            "search_id": ["q", "z", "q", "r"],
            "item_id": ["2", "x", "10", "a"],
            "target": [3, 0, 1, 1],
        })
        scores = ndcg_by_search(data, [0.4, 0, 0.4, -2])
        self.assertEqual(scores["search_id"].to_list(), ["q", "r"])
        d = 1 / np.log2(3)
        self.assertAlmostEqual(scores["ndcg"][0], (1 + 3 * d) / (3 + d))
        self.assertEqual(scores["ndcg"][1], 1)

    def test_cutoff(self):
        data = pl.DataFrame({
            "search_id": ["q"] * 11,
            "item_id": list("abcdefghijk"),
            "target": [0] * 10 + [3],
        })
        self.assertEqual(ndcg_by_search(data, [0] * 11)["ndcg"][0], 0)
        self.assertEqual(ndcg_by_search(data, data["target"])["ndcg"][0], 1)
        with self.assertRaises(ValueError):
            ndcg_by_search(data, [0] * 10 + [np.nan])


if __name__ == "__main__":
    unittest.main()
