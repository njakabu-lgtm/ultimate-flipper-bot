from __future__ import annotations

import unittest

from config import Settings
from core.indicators import atr_series, last_valid, rsi_series
from core.models import Candle
from strategy.engine import FlipperStrategy


def candles_from_closes(closes: list[float]) -> list[Candle]:
    result = []
    for index, close in enumerate(closes):
        open_price = closes[index - 1] if index else close
        result.append(
            Candle(
                time=1_700_000_000 + index * 900,
                open=open_price,
                high=max(open_price, close) + 1.0,
                low=min(open_price, close) - 1.0,
                close=close,
                tick_volume=100,
            )
        )
    return result


class IndicatorTests(unittest.TestCase):
    def test_rsi_rising_is_high(self):
        closes = [100.0 + i for i in range(40)]
        value = last_valid(rsi_series(closes, 7))
        self.assertIsNotNone(value)
        self.assertGreater(value, 95.0)

    def test_rsi_falling_is_low(self):
        closes = [200.0 - i for i in range(40)]
        value = last_valid(rsi_series(closes, 7))
        self.assertIsNotNone(value)
        self.assertLess(value, 5.0)

    def test_rsi_flat_is_neutral(self):
        closes = [100.0] * 40
        value = last_valid(rsi_series(closes, 7))
        self.assertEqual(value, 50.0)

    def test_rsi_warmup_is_none(self):
        series = rsi_series([100.0 + i for i in range(5)], 7)
        self.assertEqual(series, [None] * 5)

    def test_atr_positive(self):
        candles = candles_from_closes([100.0 + (i % 3) for i in range(40)])
        value = last_valid(atr_series(candles, 14))
        self.assertIsNotNone(value)
        self.assertGreater(value, 0.0)

    def test_strategy_buys_oversold(self):
        settings = Settings(rsi_period=7, atr_period=14)
        strategy = FlipperStrategy(settings)
        signal = strategy.evaluate(candles_from_closes([200.0 - i for i in range(40)]))
        self.assertEqual(signal.direction, "BUY")
        self.assertLess(signal.rsi, 30.0)
        self.assertIsNotNone(signal.atr)

    def test_strategy_sells_overbought(self):
        settings = Settings(rsi_period=7, atr_period=14)
        strategy = FlipperStrategy(settings)
        signal = strategy.evaluate(candles_from_closes([100.0 + i for i in range(40)]))
        self.assertEqual(signal.direction, "SELL")
        self.assertGreater(signal.rsi, 70.0)

    def test_strategy_neutral(self):
        settings = Settings(rsi_period=7, atr_period=14)
        strategy = FlipperStrategy(settings)
        closes = [100.0 + (1.0 if i % 2 else -1.0) for i in range(40)]
        signal = strategy.evaluate(candles_from_closes(closes))
        self.assertIsNone(signal.direction)

    def test_strategy_always_mode_enters_neutral(self):
        settings = Settings(rsi_period=7, atr_period=14, entry_mode="always")
        strategy = FlipperStrategy(settings)
        closes = [100.0 + (1.0 if i % 2 else -1.0) for i in range(40)]
        signal = strategy.evaluate(candles_from_closes(closes))
        self.assertIsNotNone(signal.direction)
        self.assertIn("always-in mode", signal.reason)

    def test_strategy_always_mode_fades_overbought(self):
        settings = Settings(rsi_period=7, atr_period=14, entry_mode="always")
        strategy = FlipperStrategy(settings)
        signal = strategy.evaluate(candles_from_closes([100.0 + i for i in range(40)]))
        self.assertEqual(signal.direction, "SELL")

    def test_confirmation_blocks_falling_knife(self):
        settings = Settings(
            rsi_period=14, atr_period=14, confirm_reversal=True
        )
        strategy = FlipperStrategy(settings)
        signal = strategy.evaluate(
            candles_from_closes([200.0 - 2.0 * i for i in range(60)])
        )
        self.assertIsNone(signal.direction)
        self.assertIn("waiting for a cross back above", signal.reason)

    def test_confirmation_allows_cross_back_above_oversold(self):
        settings = Settings(
            rsi_period=14,
            atr_period=14,
            rsi_oversold=20.0,
            rsi_overbought=80.0,
            confirm_reversal=True,
        )
        strategy = FlipperStrategy(settings)
        closes = [200.0 - 2.0 * i for i in range(60)] + [86.0, 90.0, 90.0]
        signal = strategy.evaluate(candles_from_closes(closes))
        self.assertEqual(signal.direction, "BUY")
        self.assertIn("crossed back above 20", signal.reason)

    def test_confirmation_allows_cross_back_below_overbought(self):
        settings = Settings(
            rsi_period=14,
            atr_period=14,
            rsi_oversold=20.0,
            rsi_overbought=80.0,
            confirm_reversal=True,
        )
        strategy = FlipperStrategy(settings)
        closes = [100.0 + 2.0 * i for i in range(60)] + [214.0, 210.0, 210.0]
        signal = strategy.evaluate(candles_from_closes(closes))
        self.assertEqual(signal.direction, "SELL")
        self.assertIn("crossed back below 80", signal.reason)

    def test_trend_filter_blocks_counter_trend_buy(self):
        settings = Settings(
            rsi_period=7,
            atr_period=14,
            trend_timeframe="M15",
            trend_ema_period=10,
        )
        strategy = FlipperStrategy(settings)
        signal = strategy.evaluate(
            candles_from_closes([200.0 - i for i in range(40)]),
            candles_from_closes([200.0 - i for i in range(40)]),
        )
        self.assertIsNone(signal.direction)
        self.assertIn("trend filter", signal.reason)

    def test_trend_filter_allows_aligned_buy(self):
        settings = Settings(
            rsi_period=7,
            atr_period=14,
            trend_timeframe="M15",
            trend_ema_period=10,
        )
        strategy = FlipperStrategy(settings)
        signal = strategy.evaluate(
            candles_from_closes([200.0 - i for i in range(40)]),
            candles_from_closes([100.0 + i for i in range(40)]),
        )
        self.assertEqual(signal.direction, "BUY")

    def test_strategy_short_history(self):
        settings = Settings(rsi_period=7, atr_period=14)
        strategy = FlipperStrategy(settings)
        signal = strategy.evaluate(candles_from_closes([100.0, 101.0, 99.0]))
        self.assertIsNone(signal.direction)
        self.assertEqual(signal.reason, "not enough candles")

    def test_auto_trend_mapping_walks_one_step_higher(self):
        settings = Settings(trend_timeframe="AUTO")
        self.assertEqual(settings.trend_timeframe_for("M1"), "M15")
        self.assertEqual(settings.trend_timeframe_for("M5"), "M30")
        self.assertEqual(settings.trend_timeframe_for("M15"), "H1")
        self.assertEqual(settings.trend_timeframe_for("M30"), "H4")
        self.assertEqual(settings.trend_timeframe_for("H4"), "D1")
        self.assertEqual(settings.trend_timeframe_for("W1"), "")

    def test_active_timeframes_deduplicate_and_keep_order(self):
        settings = Settings(timeframes=("m1", "M5", "M1", "H1"))
        self.assertEqual(settings.active_timeframes(), ("M1", "M5", "H1"))

    def test_signal_reports_its_timeframe(self):
        settings = Settings(rsi_period=7, atr_period=14)
        strategy = FlipperStrategy(settings)
        signal = strategy.evaluate(
            candles_from_closes([200.0 - i for i in range(40)]),
            timeframe="M5",
        )
        self.assertEqual(signal.timeframe, "M5")
        self.assertEqual(signal.to_dict()["timeframe"], "M5")

    def test_profile_thresholds_apply_to_timeframe(self):
        settings = Settings(
            rsi_period=14,
            atr_period=14,
            rsi_profile="M5:9:20:80",
        )
        strategy = FlipperStrategy(settings)
        signal = strategy.evaluate(
            candles_from_closes([200.0 - i for i in range(40)]),
            timeframe="M5",
        )
        self.assertEqual(signal.direction, "BUY")
        self.assertIn("below 20", signal.reason)

    def test_symbol_override_wins_over_profile(self):
        settings = Settings(
            rsi_period=14,
            atr_period=14,
            rsi_profile="M5:9:20:80",
            rsi_symbol_levels="BITCOIN:25:75",
        )
        strategy = FlipperStrategy(settings)
        signal = strategy.evaluate(
            candles_from_closes([200.0 - i for i in range(40)]),
            timeframe="M5",
            symbol="BITCOIN",
        )
        self.assertEqual(signal.direction, "BUY")
        self.assertIn("below 25", signal.reason)


if __name__ == "__main__":
    unittest.main()
