import unittest

import numpy as np
import polars as pl

from model import training_weights
from predict import align


class TestWeights(unittest.TestCase):
    def test_weight_per_query(self):
        rows = pl.DataFrame({"search_id": [1, 1, 1, 2], "target": [0, 3, 1, 1]})
        best = 3 + 1 / np.log2(3)
        np.testing.assert_allclose(training_weights(rows), [1 / best, 3 / best, 1 / best, 1])

    def test_empty_query(self):
        rows = pl.DataFrame({"search_id": [0, 0], "target": [0, 0]})
        with self.assertRaises(ValueError):
            training_weights(rows)


class TestOutput(unittest.TestCase):
    def setUp(self):
        self.keys = pl.DataFrame({"search_id": ["a", "a", "b"], "item_id": ["02", "1", "1"]})

    def test_template_order(self):
        template = self.keys.reverse()
        answer = align(template, self.keys, np.array([1, 2, 3]))
        self.assertEqual(answer["score"].to_list(), [3, 2, 1])
        self.assertTrue(answer.drop("score").equals(template))

    def test_bad_predictions(self):
        with self.assertRaises(ValueError):
            align(self.keys, self.keys, np.array([0, np.inf, 1]))
        with self.assertRaises(ValueError):
            align(self.keys, self.keys, np.array([1, 2]))
        with self.assertRaises(ValueError):
            align(self.keys, self.keys.with_columns(search_id=pl.lit("z") + pl.col("search_id")), np.arange(3))

    def test_duplicate_pair(self):
        with self.assertRaises(pl.exceptions.ComputeError):
            align(self.keys, self.keys.with_columns(item_id=pl.lit("x")), np.arange(3))


class TestCombination(unittest.TestCase):
    def test_center_within_search(self):
        from model import combine

        groups = pl.Series([0, 0, 1, 1])
        past = np.array([0.0, 1.0, 1.0, 0.0])
        daily = np.array([0.0, 3.0, 4.0, 3.0])
        repeat = np.array([False, True, True, True])
        expected = [0.0, 4.0, 4.0, 3.0]
        np.testing.assert_allclose(combine(past, daily, repeat, groups), expected)
