import unittest

import polars as pl

from features import numeric_features


class TestFeatures(unittest.TestCase):
    def setUp(self):
        self.df = pl.DataFrame({
            "search_id": ["s", "s", "s", "t"],
            "category": [10] * 4,
            "price": [100, 100, 300, 0],
            "pctr": [0.25, 0.15, 0.20, 0.2],
            "item_age_days": [4.0, 9.0, 3.5, 0.5],
            "user_known": [1] * 4,
            "user_history_present": [1] * 4,
            "user_views_7d": [12] * 4,
            "user_item_views_7d": [0, 1, 0, 0],
            "user_logcat_views_7d": [5] * 4,
            "user_logcat_view_share_7d": [5 / 12] * 4,
            "user_item_hours_since_view": [None, 23.0, None, None],
            "user_logcat_hours_since_view": [21.0] * 4,
            "user_logcat_median_view_price_7d": [100] * 4,
            "price_vs_user_logcat_median_7d": [0.0, 0.0, 1.0986, None],
        })

    def test_competitors(self):
        x = numeric_features(self.df)
        self.assertEqual(x["price_count"].to_list(), [2, 2, 1, 1])
        self.assertEqual(x["age_nearest"].to_list()[:3], [0.5, 5, 0.5])
        self.assertEqual(x["seen_in_search"].to_list(), [1, 1, 1, 0])
        self.assertEqual(x["ctr_z"][3], 0)
        self.assertTrue(all(x.select(pl.all().is_finite().all()).row(0)))

    def test_search_isolation(self):
        a = numeric_features(self.df.head(3))
        b = numeric_features(self.df.reverse()).reverse().head(3)
        self.assertTrue(a.equals(b))


class TestPeers(unittest.TestCase):
    def test_shared_word_excludes_self(self):
        from peers import peer_features

        df = pl.DataFrame({
            "search_id": ["s", "s", "t"],
            "title": ["Стол стол", "стол", "стол"],
            "price": [300, 200, 100],
            "pctr": [0.5, 0.1, 0.9],
        })
        x = peer_features(df)
        self.assertEqual(x["peer_count"].to_list(), [2, 2, 1])
        self.assertAlmostEqual(x["peer_mean"][0], -1 / 3, places=5)
        self.assertAlmostEqual(x["peer_mean"][1], 1 / 3, places=5)
        self.assertEqual(x["peer_mean"][2], 0)


class TestText(unittest.TestCase):
    def test_missing_text_and_model_numbers(self):
        from text_features import text_features

        df = pl.DataFrame({
            "search_id": [0, 0, 1],
            "query": ["gtx750 ti", "gtx750 ti", None],
            "title": ["GTX 750-Ti", "GTX 7500", None],
        })
        x = text_features(df)
        self.assertEqual(x["txt_number_recall"].to_list(), [1, 0, 0])
        self.assertEqual(x["txt_ratio"][0], 100)
        self.assertEqual(x["txt_substring"][2], 0)

    def test_transliteration_and_sizes(self):
        from text_features import text_features

        df = pl.DataFrame({
            "search_id": ["x", "x"],
            "query": ["айфон 15"] * 2,
            "title": ["iPhone 15", "iPhone 14"],
        })
        x = text_features(df)
        self.assertGreater(x["soft_idf"][0], x["soft_idf"][1])
        self.assertEqual(x["soft_numeric"][0], 0)


class TestHistory(unittest.TestCase):
    def test_strictly_earlier_events_in_same_day(self):
        from history import previous_impressions

        x = pl.DataFrame({
            "search_id": list("abcde"),
            "item_id": ["x"] * 5,
            "day": [1, 1, 1, 1, 2],
            "item_age_days": [4.01, 4, 4, 4.02, 5],
            "query": ["a", "a", "a", "b", "a"],
            "pctr": [0.25, 0.1, 0.2, 0.9, 0.8],
        })
        history = previous_impressions(x)
        self.assertAlmostEqual(history["prev_pctr_shift"][0], 0.1)
        self.assertEqual(history["prev_same_recent"].to_list(), [1, 0, 0, 0, 0])
        self.assertTrue(previous_impressions(x.head(3)).equals(history.head(3)))


class TestPrices(unittest.TestCase):
    def test_nearby_prices_and_singleton(self):
        from prices import price_context

        x = pl.DataFrame({
            "search_id": [1, 1, 1, 2],
            "price": [250, 250, 3000, 0],
            "pctr": [0.8, 0.3, 0.1, 0.2],
            "soft_f1_z": [0.0] * 4,
            "soft_idf_z": [0.0] * 4,
            "user_logcat_median_view_price_7d": [250, 250, 250, None],
        })
        signals = price_context(x)
        self.assertGreater(signals["cost_density"][1], signals["cost_density"][2])
        self.assertEqual(signals.row(3), (0.0,) * signals.width)
        self.assertTrue(all(signals.select(pl.all().is_finite().all()).row(0)))


class TestDaily(unittest.TestCase):
    def test_scope_and_permutation(self):
        from daily import daily_features

        frame = pl.DataFrame({
            "day": [1, 1, 1, 1, 2],
            "search_id": ["s", "s", "t", "u", "v"],
            "item_id": ["x", "y", "x", "x", "x"],
            "pctr": [0.1, 0.2, 0.3, 0.5, 0.9],
            "item_age_days": [2, 3, 2.1, 2.2, 3],
            "query": ["a", "a", "b", "b", "c"],
            "user_views_7d": [1, 1, 2, 1, 1],
            "user_logcat_views_7d": [1] * 5,
            "user_logcat_median_view_price_7d": [100] * 5,
        }, strict=False)
        x = daily_features(frame)
        self.assertEqual(x["day_count"].to_list(), [3, -999, 3, 3, -999])
        self.assertEqual(x["context_count"][0], 2)
        self.assertAlmostEqual(x["day_other"][0], 0.4)
        self.assertEqual(x["context_other"][0], 0.5)
        self.assertEqual(x["day_repeat_share"][0], 0.5)
        changed = frame.with_columns(target=pl.lit(3)).reverse()
        self.assertTrue(daily_features(changed).reverse().equals(x))
        self.assertTrue(daily_features(frame.head(2))["day_count"].eq(-999).all())
