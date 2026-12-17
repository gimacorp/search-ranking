"""Сквозная проверка обучения и выгрузки на небольших сжатых таблицах."""

import contextlib
import gzip
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl

from search_rank.__main__ import main
from search_rank.submission import KEYS
from tests.fixtures import encode_fixture, example


class TestCLI(unittest.TestCase):
    def test_predict_gzip(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            train = pl.concat([example("a", 0, 1), example("b", 1, 2)])
            test = pl.concat([example("01", 3, 3), example("10", 3, 3.2, 5)]).drop("target")
            template = test.select(KEYS).reverse().with_columns(score=pl.lit(0))
            for name, frame in [("train", train), ("test", test), ("sample_submission", template)]:
                with gzip.open(data / f"{name}.csv.gz", "wt", encoding="utf-8") as f:
                    f.write(frame.write_csv())

            args = ["search_rank", "predict", "--data-dir", tmp, "--threads", "1",
                    "--out", str(data / "out"), "--cache", str(data / "cache")]
            with patch.object(sys, "argv", args), patch("search_rank.language.encode", encode_fixture), \
                    contextlib.redirect_stdout(io.StringIO()):
                main()
            result = pl.read_csv(data / "out/submission.csv", schema_overrides={k: pl.String for k in KEYS})
            self.assertEqual(result.columns, template.columns)
            self.assertTrue(result.select(KEYS).equals(template.select(KEYS)))
            self.assertTrue(result["score"].is_finite().all())
            self.assertGreater(result["score"].n_unique(), 1)
