"""The spread gate must be cheap to reason about and impossible to fool."""

from __future__ import annotations

import unittest

from core.spread_filter import check_spread, parse_hours, spread_ratio


class SpreadRatioTests(unittest.TestCase):
    def test_ratio_is_spread_over_atr(self) -> None:
        self.assertAlmostEqual(spread_ratio(0.5, 2.0), 0.25)

    def test_zero_atr_is_infinite(self) -> None:
        self.assertEqual(spread_ratio(0.5, 0.0), float("inf"))

    def test_negative_spread_is_clamped(self) -> None:
        self.assertEqual(spread_ratio(-1.0, 2.0), 0.0)


class SpreadGateTests(unittest.TestCase):
    def test_cheap_book_and_open_hour_allows(self) -> None:
        decision = check_spread(
            spread_price=0.1,
            atr_price=2.0,
            max_ratio=0.35,
            hour=10,
            blocked_hours=frozenset({21, 22}),
        )
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.reason, "ok")

    def test_wide_book_blocks(self) -> None:
        decision = check_spread(
            spread_price=1.0,
            atr_price=2.0,
            max_ratio=0.35,
            hour=10,
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "spread_ratio_high")

    def test_blocked_hour_blocks_even_when_cheap(self) -> None:
        decision = check_spread(
            spread_price=0.01,
            atr_price=2.0,
            max_ratio=0.35,
            hour=21,
            blocked_hours=parse_hours("21,22"),
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "session_blocked")

    def test_zero_ratio_limit_disables_the_ratio_guard(self) -> None:
        decision = check_spread(
            spread_price=100.0,
            atr_price=1.0,
            max_ratio=0.0,
            hour=10,
        )
        self.assertTrue(decision.allowed)


class HourParsingTests(unittest.TestCase):
    def test_comma_list(self) -> None:
        self.assertEqual(parse_hours("21,22"), frozenset({21, 22}))

    def test_range(self) -> None:
        self.assertEqual(parse_hours("21-23"), frozenset({21, 22, 23}))

    def test_garbage_is_ignored(self) -> None:
        self.assertEqual(parse_hours("foo,-3,99"), frozenset())

    def test_empty(self) -> None:
        self.assertEqual(parse_hours(""), frozenset())


if __name__ == "__main__":
    unittest.main()
