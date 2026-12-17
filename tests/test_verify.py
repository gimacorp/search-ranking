import base64
import hashlib
import unittest
import zlib

import numpy as np
import polars as pl

from search_rank.verify import check_top10


def packed(keys, indices):
    fingerprint = hashlib.sha256(keys.encode()).hexdigest()
    payload = base64.b64encode(zlib.compress(indices)).decode()
    return f"BOOTCAMP-TOP10-1\n{fingerprint}\n{payload}\n"


class TestPackedAnswer(unittest.TestCase):
    def test_ties_and_wrong_order(self):
        frame = pl.DataFrame({
            "search_id": ["z", "a", "a", "a"], "item_id": ["x", "2", "10", "3"],
            "score": [0.0, 0.2, 0.2, 0.3],
        })
        keys = "1:a2:101:a1:21:a1:31:z1:x"
        self.assertEqual(check_top10(frame, packed(keys, bytes([2, 0, 1, 0]))), 4)
        for wrong in (bytes([2, 1, 0, 0]), bytes([2, 0, 1])):
            with self.assertRaises(ValueError):
                check_top10(frame, packed(keys, wrong))
        with self.assertRaises(ValueError):
            check_top10(frame, packed("other", bytes(4)))

    def test_cutoff_and_two_byte_positions(self):
        items = [f"{i:03}" for i in range(257)]
        frame = pl.DataFrame({"search_id": ["a"] * 257, "item_id": items, "score": np.arange(257)})
        keys = "".join(f"1:a3:{i}" for i in items)
        answer = packed(keys, np.arange(256, 246, -1, dtype="<u2").tobytes())
        self.assertEqual(check_top10(frame, answer), 10)
