"""Регрессия по времени, независимость от pctr и устойчивость V5."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

from tests.fixtures import encode_fixture, example
from search_rank.data import prepare
from search_rank.ensemble import combine, independent_features, predict, price_signal
from search_rank.market import BINS, price_adjustment, price_distribution, title_vectors
from search_rank.validation import metrics, validate


class TestPrice(unittest.TestCase):
    def test_price_order_and_isolation(self):
        prob = np.zeros((4, len(BINS)), np.float32)
        prob[:, 12] = 1
        prices = [100, 200, 1000, 1_000_000]
        groups = pl.Series(["s", "s", "s", "t"])
        score = price_adjustment(prob, prices, groups)
        self.assertTrue(np.all(np.isfinite(score)))
        self.assertTrue(score[0] > score[1] > score[2])
        np.testing.assert_allclose(score[:3], price_adjustment(prob[:3], prices[:3], groups[:3]))
        with self.assertRaises(ValueError):
            price_adjustment(prob[:3], prices, groups)

    def test_combination_threshold(self):
        base = {"V4": np.array([1., 2., 3.]), "blend": np.array([0., 1., 2.]),
                "pctr": np.array([0.1, 0.2, 0.3])}
        f = pl.DataFrame({"ctr_mean": [0.1, 0.25, 0.25]})
        s = combine(base, np.array([0.1, 0.2, 0.3]), np.array([8., 2., 0.]), f)
        np.testing.assert_allclose(s["V4_price"], [1.1, 2.2, 3.3])
        np.testing.assert_allclose(s["V5"], [1.1, 2.6, 2.5])
        self.assertAlmostEqual(metrics(s, "test")["gain"], (0.1 + 0.6 - 0.5) / 3)


class TestV5(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.options = {"cache": self.root / "cache", "device": "cpu"}
        self.enterContext(patch("search_rank.language.encode", encode_fixture))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def data(self, rows, name, labeled=False):
        path = self.root / (name + ".csv")
        rows.write_csv(path)
        return prepare(path, labeled=labeled, **self.options), path

    def test_expert_features_ignore_pctr(self):
        raw = pl.concat([example("one", 3, 2), example("two", 3, 2.1)])
        a, _ = self.data(raw, "original")
        altered = raw.with_columns(pctr=pl.Series([0.2, 0.1, 0.5, 0.9, 0.01, 0.1]))
        b, _ = self.data(altered, "altered")
        self.assertFalse(a.features.equals(b.features))
        self.assertTrue(independent_features(a.features).equals(independent_features(b.features)))
        np.testing.assert_array_equal(a.similarity, b.similarity)

    def test_no_future_information(self):
        history = pl.concat([example("train1", 0, 2.0), example("train2", 1, 3.0)])
        train, tr = self.data(history, "train", True)
        today = example("now", 3, 5.0).with_columns(pctr=pl.col("pctr") * 3)
        tomorrow = example("later", 4, 6.0, 5)
        late = example("again", 3, 5.5, 4).with_columns(
            pctr=pl.lit(0.97), title=pl.lit("Текст из следующей выдачи")
        )
        a, pa = self.data(today.drop("target"), "test")
        extra = pl.concat([today, tomorrow, late]).reverse().with_columns(
            target=pl.lit(3), day_count=pl.lit(20), next_diff=pl.lit(99.0)
        )
        b, pb = self.data(extra, "extended")
        first = predict(train, a, tr, pa, self.options, 1)
        second = predict(train, b, tr, pb, self.options, 1)
        np.testing.assert_allclose(first, second[(b.keys["search_id"] == "now").to_numpy()],
                                   atol=1e-5, rtol=1e-6)
        with self.assertRaises(ValueError):
            price_signal(train, train, None, None, 1)
        emb = title_vectors(tr, train.keys, by_day=True, **self.options)
        self.assertEqual(tuple(emb.shape), (6, 384))
        prob = price_distribution(train, emb, torch.zeros(4, 384), 1)
        self.assertEqual(prob.shape, (4, 33))
        np.testing.assert_allclose(prob.sum(1), np.ones(4), atol=1e-6)

    def test_validation_weights_each_search_equally(self):
        raw = pl.concat([example(f"{day}_{i}", day, 2 + day + 0.1 * i)
                         for day in range(5) for i in range(day + 2)])
        train, path = self.data(raw.reverse(), "folds", True)
        vectors = title_vectors(path, train.keys, by_day=True, **self.options)
        result = validate(train, vectors, threads=1, days=(2, 3, 4))
        self.assertEqual(result["day"].to_list(), ["2", "3", "4", "all"])
        self.assertEqual(result["queries"].to_list(), [4, 5, 6, 15])
        for name in ("pctr", "V4", "V4_price", "V5", "gain"):
            expected = np.average(result[name][:-1].to_numpy(), weights=[4, 5, 6])
            self.assertAlmostEqual(result[name][-1], expected)
