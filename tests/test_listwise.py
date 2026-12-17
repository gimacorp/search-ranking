import unittest

import numpy as np
import polars as pl
import torch

from search_rank.listwise import SearchNet, batches, list_weights, normalize


class TestListwise(unittest.TestCase):
    def test_weights_and_padding(self):
        lengths = np.array([1, 3, 2])
        y = np.array([3, 1, 0, 3, 1, 0])
        w = list_weights(y, lengths).numpy()
        z = 3 + 1 / np.log2(3)
        np.testing.assert_allclose(w, [1, 1 / z, 0, 3 / z, 1, 0])
        idx, mask = next(batches(lengths))
        self.assertEqual(sorted(idx[mask].tolist()), list(range(6)))
        net = SearchNet(4).eval()
        x = torch.randn(6, 4)[idx]
        expected = net(x, mask)
        x[~mask] = 1000
        torch.testing.assert_close(expected, net(x, mask))

    def test_train_only_normalization(self):
        train = pl.DataFrame({"x": [1, 2, 3], "category": [1, 2, 1]})
        test = pl.DataFrame({"x": [-999], "category": [9]})
        a = normalize(train, test)
        b = normalize(train, train)
        torch.testing.assert_close(a[:3], b[:3])
        self.assertEqual(a[3].abs().sum(), 0)
