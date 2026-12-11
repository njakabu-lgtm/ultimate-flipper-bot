from __future__ import annotations

import unittest
from datetime import datetime, timezone

from core.models import Candle
from core.timeframe_council import (
    DEFAULT_WEIGHTS,
    TimeframeCouncil,
    choppiness_index,
    efficiency_ratio,
    session_bucket,
)


def bar(index: int, open_price: float, close_price: float) -> Candle:
    high = max(open_price, close_price) + 0.15
    low = min(open_price, close_price) - 0.15
    return Candle(
        time=1_700_000_000 + index * 300,
        open=open_price,
        high=high,
        low=low,
        close=close_price,
    )


def trending(count: int = 48) -> list[Candle]:
    candles: list[Candle] = []
    price = 100.0
    for index in range(count):
        target = price + 1.0
        candles.append(bar(index, price, target))
        price = target
    return candles


def chopping(count: int = 48) -> list[Candle]:
    candles: list[Candle] = []
    price = 100.0
    for index in range(count):
        target = price + (1.0 if index % 2 == 0 else -1.0)
        candles.append(bar(index, price, target))
        price = target
    return candles


def structure(trend: str) -> dict:
    return {"trend": trend}


class RegimeMetricTests(unittest.TestCase):
    def test_efficiency_ratio_separates_path(self):
        self.assertGreater(efficiency_ratio(trending()), 0.90)
        self.assertLess(efficiency_ratio(chopping()), 0.20)

    def test_choppiness_range_is_high(self):
        self.assertGreater(choppiness_index(chopping()), 61.8)
        self.assertLess(choppiness_index(trending()), 38.2)

    def test_session_bucket_boundaries(self):
        def at(hour: int, minute: int = 0) -> str:
            return session_bucket(
                datetime(2026, 12, 7, hour, minute, tzinfo=timezone.utc)
            )

        self.assertEqual(at(3), "asia")
        self.assertEqual(at(8), "london")
        self.assertEqual(at(13), "overlap")
        self.assertEqual(at(18), "newyork")
        self.assertEqual(at(22, 0), "rollover")


class CouncilTests(unittest.TestCase):
    def test_m5_owns_active_trend(self):
        council = TimeframeCouncil(confirm_bars=1)
        now = datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc)
        result = council.evaluate(
            trending(),
            trending(),
            structure("UP"),
            structure("UP"),
            structure("UP"),
            now=now,
        )
        self.assertEqual(result["primary"], "M5")
        self.assertEqual(result["reason"], "m5_trend")
        self.assertAlmostEqual(sum(result["weights"].values()), 1.0)
        self.assertEqual(result["weights"]["m5"], 0.40)
        self.assertEqual(result["session_risk"], 1.0)

    def test_asia_hands_ownership_to_m15(self):
        council = TimeframeCouncil(confirm_bars=1)
        now = datetime(2026, 12, 7, 3, 0, tzinfo=timezone.utc)
        result = council.evaluate(
            trending(),
            trending(),
            structure("UP"),
            structure("UP"),
            structure("UP"),
            now=now,
        )
        self.assertEqual(result["primary"], "M15")
        self.assertEqual(result["reason"], "asia_m15")
        self.assertEqual(result["session"], "asia")
        self.assertEqual(result["session_risk"], 0.60)
        self.assertEqual(result["weights"]["m15"], 0.40)

    def test_hysteresis_needs_three_closes(self):
        council = TimeframeCouncil(confirm_bars=3)
        now = datetime(2026, 12, 7, 3, 0, tzinfo=timezone.utc)
        first = council.evaluate(
            trending(), trending(), structure("UP"), structure("UP"),
            structure("UP"), now=now,
        )
        second = council.evaluate(
            trending(), trending(), structure("UP"), structure("UP"),
            structure("UP"), now=now,
        )
        self.assertEqual(first["primary"], "M5")
        self.assertEqual(second["primary"], "M5")
        self.assertEqual(second["pending"], "M15")
        self.assertEqual(second["pending_count"], 2)
        third = council.evaluate(
            trending(), trending(), structure("UP"), structure("UP"),
            structure("UP"), now=now,
        )
        self.assertEqual(third["primary"], "M15")

    def test_h1_and_m15_conflict_forces_m15(self):
        council = TimeframeCouncil(confirm_bars=1)
        now = datetime(2026, 12, 7, 14, 0, tzinfo=timezone.utc)
        result = council.evaluate(
            trending(),
            trending(),
            structure("UP"),
            structure("DOWN"),
            structure("DOWN"),
            now=now,
        )
        self.assertEqual(result["primary"], "M15")
        self.assertEqual(result["reason"], "h1_m15_conflict")

    def test_rollover_blackout(self):
        council = TimeframeCouncil(confirm_bars=1)
        now = datetime(2026, 12, 7, 22, 0, tzinfo=timezone.utc)
        result = council.evaluate(
            trending(),
            trending(),
            structure("UP"),
            structure("UP"),
            structure("UP"),
            now=now,
        )
        self.assertEqual(result["session"], "rollover")
        self.assertEqual(result["session_risk"], 0.0)
        self.assertEqual(result["reason"], "rollover_blackout")

    def test_weight_books_sum_to_one(self):
        for mode, weights in DEFAULT_WEIGHTS.items():
            self.assertAlmostEqual(sum(weights.values()), 1.0, msg=mode)


if __name__ == "__main__":
    unittest.main()
