"""Feature rows must be numerically sane before a model ever sees them."""

from __future__ import annotations

import math
import unittest

from core.features import FEATURE_NAMES, build_features, feature_vector
from core.models import Candle


def candles(closes: list[float], start: int = 1_700_000_000) -> list[Candle]:
    bars = []
    for index, close in enumerate(closes):
        open_price = closes[index - 1] if index else close
        bars.append(
            Candle(
                time=start + index * 60,
                open=open_price,
                high=max(open_price, close) + 0.2,
                low=min(open_price, close) - 0.2,
                close=close,
            )
        )
    return bars


class FeatureTests(unittest.TestCase):
    def test_short_history_returns_none(self) -> None:
        self.assertIsNone(build_features(candles([1.0] * 30)))

    def test_flat_market_is_neutral(self) -> None:
        features = build_features(candles([100.0] * 90))
        self.assertIsNotNone(features)
        assert features is not None
        self.assertAlmostEqual(features["ema_dist_atr"], 0.0, places=4)
        self.assertAlmostEqual(features["ret1_atr"], 0.0, places=4)
        self.assertAlmostEqual(features["ema_slope_atr"], 0.0, places=4)

    def test_uptrend_has_positive_distance_and_rsi(self) -> None:
        features = build_features(candles([100.0 + i * 0.5 for i in range(90)]))
        assert features is not None
        self.assertGreater(features["ema_dist_atr"], 0.0)
        self.assertGreater(features["rsi"], 0.5)
        self.assertGreater(features["ema_slope_atr"], 0.0)

    def test_downtrend_has_negative_distance(self) -> None:
        features = build_features(candles([150.0 - i * 0.5 for i in range(90)]))
        assert features is not None
        self.assertLess(features["ema_dist_atr"], 0.0)
        self.assertLess(features["rsi"], 0.5)

    def test_vector_matches_feature_order(self) -> None:
        features = build_features(candles([100.0 + i * 0.3 for i in range(90)]))
        assert features is not None
        vector = feature_vector(features)
        self.assertEqual(len(vector), len(FEATURE_NAMES))
        self.assertEqual(vector, [features[name] for name in FEATURE_NAMES])
        self.assertTrue(all(math.isfinite(value) for value in vector))

    def test_hour_features_are_cyclical(self) -> None:
        features = build_features(candles([100.0] * 90))
        assert features is not None
        radius = math.hypot(features["hour_sin"], features["hour_cos"])
        self.assertAlmostEqual(radius, 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
