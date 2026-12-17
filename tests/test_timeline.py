import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

from search_rank.intent_net import IntentNet
from search_rank.listwise import normalize
from search_rank.baseline import fold, guard_split, rank
from search_rank.data import check_keys, impressions, prepare
from tests.fixtures import encode_fixture, example


class TestTimeline(unittest.TestCase):
    def test_sparse_context_keeps_whole_searches_and_training_history(self):
        raw = pl.concat([example(f"{day}_{i}", day, 5 + day + i / 100)
                         for day in (1, 4) for i in range(15)])
        full = impressions(raw)
        thin = impressions(raw, sparse_day=4)
        self.assertTrue(full.filter(pl.col("day") == 1).equals(thin.filter(pl.col("day") == 1)))
        self.assertTrue(thin.select("search_id", "item_id").equals(raw.select("search_id", "item_id")))
        self.assertLess((thin["prev_seconds"] > 0).sum(), (full["prev_seconds"] > 0).sum())
        self.assertEqual(thin["prev_share"].unique().sort().to_list(), [0.0, 1.0])

    def test_equal_age_and_day_boundary(self):
        a, b = example("q", 2, 4.0), example("r", 2, 4.0)
        older = example("p", 2, 3.75).with_columns(target=pl.lit(0, dtype=pl.Int64))
        new_day = example("n", 3, 4.2)
        h = impressions(pl.concat([b, older, a, new_day]))
        self.assertNotIn("target", h.columns)
        for q in ("q", "r"):
            np.testing.assert_allclose(h.filter(pl.col("search_id") == q)["prev_seconds"], 21600)
        self.assertEqual(h.filter(pl.col("search_id") == "n")["prev_seconds"].max(), -999)

    def test_guard(self):
        train = example("t", 1, 1)
        valid = example("v", 3, 3).drop("target")
        guard_split(train, valid)
        with self.assertRaises(ValueError):
            guard_split(train, valid.with_columns(day=pl.lit(2)))
        with self.assertRaises(ValueError):
            guard_split(train, valid.with_columns(search_id=pl.lit("t")))
        with self.assertRaises(ValueError):
            guard_split(train, valid.with_columns(target=pl.lit(0, dtype=pl.Int64)))
        with self.assertRaises(ValueError):
            check_keys(pl.concat([train, train]))
        with self.assertRaises(ValueError):
            check_keys(pl.concat([train.head(1), example("t", 2, 2).tail(1)]))

    def test_future_and_labels_cannot_change_earlier_predictions(self):
        current = example("now", 3, 5.0)
        past = example("old", 3, 4.8).with_columns(target=pl.lit(0, dtype=pl.Int64))
        future = example("later", 3, 5.3, 5).with_columns(
            pctr=pl.lit(0.91), price=pl.lit(10_000, dtype=pl.Int64), title=pl.lit("Другая вещь")
        )
        original = pl.concat([past, current])
        extended = pl.concat([original, future, example("tomorrow", 4, 6.2)]).reverse()
        extended = extended.with_columns(
            target=pl.lit(3), day_count=pl.lit(87), next_diff=pl.lit(42.0),
        )
        labeled = pl.concat([example("x", 0, 2), example("y", 1, 3), example("gap", 2, 4),
                             past, current])
        with tempfile.TemporaryDirectory() as tmp, patch("search_rank.language.encode", encode_fixture), \
                contextlib.redirect_stdout(io.StringIO()):
            def build(rows, labels=False):
                path = Path(tmp) / "sample.csv"
                rows.write_csv(path)
                return prepare(path, labeled=labels, cache=Path(tmp), device="cpu")

            train, val, truth = fold(build(labeled, True), 3)
            self.assertEqual(train.keys["day"].max(), 1)
            self.assertEqual(truth.height, len(current))
            self.assertNotIn("target", val.keys.columns)
            self.assertGreater(val.features["prev_seconds"].min(), 0)
            a, b = build(original), build(extended)
            first = a.keys["search_id"] == "now"
            second = b.keys["search_id"] == "now"
            self.assertTrue(a.features.filter(first).equals(b.features.filter(second)))
            self.assertTrue(val.features.equals(a.features.filter(first)))
            p = rank(train, a, 1)["V4"][first.to_numpy()]
            q = rank(train, b, 1)["V4"][second.to_numpy()]
            np.testing.assert_allclose(p, q, atol=1e-5)


class TestIntentNet(unittest.TestCase):
    def test_permutation_and_padding(self):
        torch.manual_seed(7)
        net = IntentNet(4).eval()
        x = torch.randn(1, 4, 4)
        prices = torch.rand(1, 4)
        sim = torch.rand(1, 4, 4)
        mask = torch.tensor([[True, True, True, False]])
        pred = net(x, mask, prices, sim)
        order = [2, 0, 1, 3]
        x[:, -1] = 100
        prices[:, -1] = 100
        sim[:, :, -1] = 100
        sim[:, -1, :] = 100
        other = net(x[:, order], mask, prices[:, order], sim[:, order][:, :, order])
        torch.testing.assert_close(pred[:, order], other)

    def test_scaler_fitted_on_train(self):
        train = pl.DataFrame({"price": [1, 2, 3], "category": [3, 3, 5]})
        extra = pl.DataFrame({"price": [1000000], "category": [77]})
        a = normalize(train, train)
        b = normalize(train, pl.concat([train, extra]))
        torch.testing.assert_close(a, b[:-1])
