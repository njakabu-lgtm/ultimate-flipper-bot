from __future__ import annotations

import unittest

from config import Settings
from core.engine import (
    OFIEngine,
    atr,
    micro_price,
    order_flow_imbalance,
    tick_flow,
)
from core.models import BookLevel, Candle, OrderBook, Tick


def make_book(
    bid_size: float, ask_size: float, source: str = "dom"
) -> OrderBook:
    return OrderBook(
        symbol="BTCUSD",
        bids=(BookLevel(100.0, bid_size), BookLevel(99.9, bid_size / 2)),
        asks=(BookLevel(100.1, ask_size), BookLevel(100.2, ask_size / 2)),
        source=source,
    )


def make_settings(**overrides) -> Settings:
    base = dict(
        engine="ofi",
        ofi_threshold=0.40,
        ai_buy_threshold=0.60,
        ai_sell_threshold=0.40,
        ai_entropy_limit=0.85,
    )
    base.update(overrides)
    return Settings(**base)


class TickFlowTests(unittest.TestCase):
    def test_buy_sell_flags_are_counted(self):
        rows = [
            {"bid": 1.0, "ask": 1.1, "volume": 2.0, "flags": 32},
            {"bid": 1.1, "ask": 1.2, "volume": 3.0, "flags": 64},
        ]
        buy, sell, count = tick_flow(rows)
        self.assertAlmostEqual(buy, 2.0)
        self.assertAlmostEqual(sell, 3.0)
        self.assertEqual(count, 2)

    def test_price_direction_classifies_ticks_without_flags(self):
        rows = [
            {"bid": 1.0, "ask": 1.1, "volume": 2.0, "flags": 0},
            {"bid": 1.1, "ask": 1.2, "volume": 3.0, "flags": 0},
            {"bid": 1.0, "ask": 1.1, "volume": 4.0, "flags": 0},
        ]
        buy, sell, count = tick_flow(rows)
        self.assertAlmostEqual(buy, 3.0)
        self.assertAlmostEqual(sell, 4.0)
        self.assertEqual(count, 3)

    def test_empty_stream_is_safe(self):
        self.assertEqual(tick_flow(None), (0.0, 0.0, 0))
        self.assertEqual(tick_flow([]), (0.0, 0.0, 0))

    def test_numpy_tick_array_is_not_truth_tested(self):
        try:
            import numpy as np
        except ImportError:
            raise unittest.SkipTest("numpy not installed")

        dtype = [
            ("time", "i8"),
            ("bid", "f8"),
            ("ask", "f8"),
            ("last", "f8"),
            ("volume", "i8"),
            ("time_msc", "i8"),
            ("flags", "i4"),
            ("volume_real", "f8"),
        ]
        rows = np.array(
            [
                (1, 1.0, 1.1, 0.0, 2, 0, 32, 2.0),
                (2, 1.1, 1.2, 0.0, 3, 0, 64, 3.0),
            ],
            dtype=dtype,
        )
        buy, sell, count = tick_flow(rows)
        self.assertAlmostEqual(buy, 2.0)
        self.assertAlmostEqual(sell, 3.0)
        self.assertEqual(count, 2)


class OFIEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = OFIEngine(make_settings())
        self.tick = Tick(bid=100.0, ask=100.2)
        self.ai = {
            "probability": 0.75,
            "entropy": 0.20,
            "regime": "TREND",
        }

    def test_imbalance_formula(self):
        self.assertAlmostEqual(order_flow_imbalance(80, 20), 0.6)
        self.assertAlmostEqual(order_flow_imbalance(20, 80), -0.6)
        self.assertEqual(order_flow_imbalance(0, 0), 0.0)

    def test_buy_requires_ofi_price_and_ai(self):
        signal = self.engine.evaluate(
            make_book(80, 20), self.tick, 99.0, self.ai
        )
        self.assertEqual(signal.direction, "BUY")
        self.assertAlmostEqual(signal.ofi, 0.6)

    def test_weak_imbalance_is_neutral(self):
        signal = self.engine.evaluate(
            make_book(60, 40), self.tick, 99.0, self.ai
        )
        self.assertIsNone(signal.direction)
        self.assertIn("inside", signal.reason)

    def test_tick_book_uses_tick_threshold(self):
        signal = self.engine.evaluate(
            make_book(60, 40, source="tick"), self.tick, 99.0, self.ai
        )
        self.assertEqual(signal.direction, "BUY")
        self.assertAlmostEqual(signal.threshold, 0.01)
        dom = self.engine.evaluate(
            make_book(60, 40), self.tick, 99.0, self.ai
        )
        self.assertIsNone(dom.direction)

    def test_m1_open_no_longer_vetoes_buy(self):
        signal = self.engine.evaluate(
            make_book(80, 20), self.tick, 101.0, self.ai
        )
        self.assertEqual(signal.direction, "BUY")

    def test_ai_vetoes_buy(self):
        signal = self.engine.evaluate(
            make_book(80, 20),
            self.tick,
            99.0,
            {"probability": 0.55, "entropy": 0.2, "regime": "TREND"},
        )
        self.assertIsNone(signal.direction)
        self.assertIn("veto BUY", signal.reason)

    def test_sell_side(self):
        signal = self.engine.evaluate(
            make_book(20, 80),
            self.tick,
            101.0,
            {"probability": 0.25, "entropy": 0.2, "regime": "TREND"},
        )
        self.assertEqual(signal.direction, "SELL")
        self.assertAlmostEqual(signal.ofi, -0.6)

    def test_high_entropy_forces_cash(self):
        signal = self.engine.evaluate(
            make_book(80, 20),
            self.tick,
            99.0,
            {"probability": 0.9, "entropy": 0.95, "regime": "CHOP"},
        )
        self.assertIsNone(signal.direction)
        self.assertIn("sitting in cash", signal.reason)

    def test_empty_book_is_neutral(self):
        signal = self.engine.evaluate(
            OrderBook(symbol="BTCUSD"), self.tick, 99.0, self.ai
        )
        self.assertIsNone(signal.direction)
        self.assertIn("unavailable", signal.reason)


class ATRTests(unittest.TestCase):
    def test_average_true_range_uses_recent_window(self):
        candles = [
            Candle(time=1, open=9.0, close=9.5, high=10.0, low=9.0),
            Candle(time=2, open=9.5, close=10.5, high=11.0, low=10.0),
            Candle(time=3, open=10.5, close=12.0, high=13.0, low=11.0),
        ]
        self.assertAlmostEqual(atr(candles, 2), 2.0)

    def test_atr_needs_two_candles(self):
        self.assertEqual(
            atr([Candle(time=1, open=9.0, close=9.5, high=10.0, low=9.0)], 14),
            0.0,
        )
        self.assertEqual(atr([], 14), 0.0)


class MicroPriceTests(unittest.TestCase):
    def test_bid_heavy_book_pushes_micro_above_mid(self):
        micro = micro_price(make_book(80.0, 20.0))
        self.assertIsNotNone(micro)
        self.assertGreater(micro, 100.05)

    def test_ask_heavy_book_pushes_micro_below_mid(self):
        micro = micro_price(make_book(20.0, 80.0))
        self.assertIsNotNone(micro)
        self.assertLess(micro, 100.05)

    def test_empty_book_has_no_micro_price(self):
        self.assertIsNone(micro_price(OrderBook(symbol="BTCUSD")))


if __name__ == "__main__":
    unittest.main()
