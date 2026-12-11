from __future__ import annotations

import unittest

from core.market_structure import (
    STRUCTURE_FEATURE_NAMES,
    StructureSnapshot,
    Swing,
    _dealing_range,
    analyze_structure,
    combine_structure,
    structure_features,
)
from core.models import Candle


def series(closes: list[float], wick: float = 0.3) -> list[Candle]:
    bars: list[Candle] = []
    for index, close in enumerate(closes):
        open_ = closes[index - 1] if index else close
        high = max(open_, close) + wick
        low = min(open_, close) - wick
        bars.append(
            Candle(
                time=index * 60,
                open=open_,
                high=high,
                low=low,
                close=close,
            )
        )
    return bars


UP_CLOSES = [
    100,
    101,
    102,
    101.5,
    101,
    101.5,
    103,
    102,
    101.5,
    102.5,
    104,
    103,
    102.5,
    103.5,
    105,
    104,
    103.5,
    104.5,
    106,
]

SWEEP_CLOSES = [
    100,
    101,
    102,
    101.5,
    101,
    102,
    103,
    102.5,
    102,
    104.8,
    105,
    104.5,
    104,
    104.5,
]


class SwingStructureTests(unittest.TestCase):
    def test_uptrend_prints_bos_up(self):
        snapshot = analyze_structure(series(UP_CLOSES), closed_only=False)
        self.assertEqual(snapshot.trend, "UP")
        self.assertEqual(snapshot.bos, 1)
        self.assertEqual(snapshot.event, "BOS_UP")
        self.assertGreaterEqual(snapshot.swing_high or 0.0, 105.0)

    def test_close_below_protected_low_prints_choch_down(self):
        # The last confirmed swing low in this series is 102.2.  The
        # reversal bar must close below that level, not merely below the
        # prior bar's low.
        closes = UP_CLOSES[:18] + [101.8, 102.5]
        bars = series(closes)
        last = bars[-1]
        # Keep the confirmation bar above the swept low so the CHoCH event
        # is not replaced by a later bullish sweep.
        bars[-1] = Candle(
            time=last.time,
            open=102.2,
            high=102.8,
            low=102.2,
            close=102.5,
        )
        snapshot = analyze_structure(bars, closed_only=False)
        self.assertEqual(snapshot.trend, "DOWN")
        self.assertEqual(snapshot.choch, -1)
        self.assertEqual(snapshot.event, "CHOCH_DOWN")
        self.assertLess(snapshot.choch, 0)

    def test_wick_above_swing_that_closes_back_inside_is_a_sweep(self):
        bars = series(SWEEP_CLOSES)
        last = bars[-1]
        bars[-1] = Candle(
            time=last.time,
            open=last.open,
            high=106.0,
            low=last.low,
            close=last.close,
        )
        snapshot = analyze_structure(bars, closed_only=False)
        self.assertEqual(snapshot.sweep, -1)
        self.assertTrue(snapshot.fake_break)
        self.assertEqual(snapshot.event, "SWEEP_HIGH")
        self.assertIsNotNone(snapshot.sweep_level)

    def test_flat_market_is_range(self):
        bars = [
            Candle(
                time=index * 60,
                open=100.0,
                high=100.5,
                low=99.5,
                close=100.0,
            )
            for index in range(20)
        ]
        snapshot = analyze_structure(bars, closed_only=False)
        self.assertEqual(snapshot.trend, "RANGE")
        self.assertEqual(snapshot.bos, 0)
        self.assertEqual(snapshot.choch, 0)
        self.assertEqual(snapshot.sweep, 0)
        self.assertAlmostEqual(snapshot.range_pos, 0.0, places=3)

    def test_empty_history_is_neutral(self):
        snapshot = analyze_structure([])
        self.assertEqual(snapshot.trend, "RANGE")
        self.assertEqual(snapshot.bars, 0)


class MultiTimeframeStructureTests(unittest.TestCase):
    def test_three_timeframes_agree_on_uptrend(self):
        m1 = StructureSnapshot(trend="UP", trend_score=1.5, bars=100)
        m5 = StructureSnapshot(trend="UP", trend_score=1.2, bars=100)
        m15 = StructureSnapshot(trend="UP", trend_score=1.0, bars=100)
        combined = combine_structure(m1, m5, m15)
        self.assertEqual(combined["trend"], "UP")
        self.assertTrue(combined["alignment"])
        self.assertEqual(combined["bias"], "BUY")
        features = structure_features(combined)
        self.assertEqual(len(features), len(STRUCTURE_FEATURE_NAMES))
        self.assertEqual(features[8], 1.0)
        self.assertEqual(features[14], 1.0)

    def test_conflicting_timeframes_are_mixed(self):
        m1 = StructureSnapshot(trend="UP", trend_score=1.5, bars=100, sweep=1)
        m5 = StructureSnapshot(trend="UP", trend_score=1.2, bars=100)
        m15 = StructureSnapshot(trend="DOWN", trend_score=-1.4, bars=100)
        combined = combine_structure(m1, m5, m15)
        self.assertEqual(combined["trend"], "MIXED")
        self.assertFalse(combined["alignment"])
        self.assertIsNone(combined["bias"])
        self.assertEqual(combined["sweep"], 1)
        self.assertTrue(combined["fake_break"])
        features = structure_features(combined)
        self.assertEqual(features[3], 1.0)
        self.assertEqual(features[14], 0.0)


    def test_h1_is_part_of_the_structural_book(self):
        m1 = StructureSnapshot(trend="DOWN", trend_score=-1.5, bars=100)
        m5 = StructureSnapshot(trend="UP", trend_score=1.2, bars=100)
        m15 = StructureSnapshot(trend="UP", trend_score=1.0, bars=100)
        h1 = StructureSnapshot(trend="UP", trend_score=0.8, bars=100)
        weights = {"m1": 0.10, "m5": 0.40, "m15": 0.20, "h1": 0.30}
        combined = combine_structure(m1, m5, m15, h1, weights=weights)
        self.assertEqual(combined["trend"], "UP")
        self.assertEqual(combined["bias"], "BUY")
        self.assertTrue(combined["alignment"])
        self.assertEqual(combined["h1"]["trend"], "UP")
        self.assertEqual(combined["weights"]["h1"], 0.30)

    def test_h1_opposition_breaks_alignment(self):
        m1 = StructureSnapshot(trend="UP", trend_score=1.5, bars=100)
        m5 = StructureSnapshot(trend="UP", trend_score=1.2, bars=100)
        m15 = StructureSnapshot(trend="UP", trend_score=1.0, bars=100)
        h1 = StructureSnapshot(trend="DOWN", trend_score=-1.1, bars=100)
        weights = {"m1": 0.10, "m5": 0.40, "m15": 0.20, "h1": 0.30}
        combined = combine_structure(m1, m5, m15, h1, weights=weights)
        self.assertEqual(combined["trend"], "MIXED")
        self.assertFalse(combined["alignment"])
        self.assertEqual(combined["weights"]["m5"], 0.40)


class SmartMoneyTests(unittest.TestCase):
    def test_dealing_range_splits_premium_and_discount(self):
        high = Swing(index=0, price=106.0, kind="high")
        low = Swing(index=1, price=100.0, kind="low")
        premium = _dealing_range(high, low, 106.0, 100.0, 105.5)
        self.assertEqual(premium["zone"], "PREMIUM")
        self.assertAlmostEqual(premium["equilibrium"], 103.0, places=3)
        self.assertGreater(premium["pos"], 0.0)

        discount = _dealing_range(high, low, 106.0, 100.0, 100.5)
        self.assertEqual(discount["zone"], "DISCOUNT")
        self.assertLess(discount["pos"], 0.0)

        equilibrium = _dealing_range(high, low, 106.0, 100.0, 103.0)
        self.assertEqual(equilibrium["zone"], "EQUILIBRIUM")
        self.assertAlmostEqual(equilibrium["pos"], 0.0, places=3)

    def test_bullish_order_block_from_up_displacement(self):
        snapshot = analyze_structure(series(UP_CLOSES), closed_only=False)
        block = snapshot.smc["order_blocks"]["bull"]
        self.assertIsNotNone(block)
        self.assertEqual(block["side"], "bull")
        self.assertFalse(block["mitigated"])
        self.assertLess(block["bottom"], block["top"])
        # Price sits above the block, so the block is support below.
        self.assertGreater(block["dist_atr"], 0.0)

    def test_bearish_fair_value_gap_is_detected(self):
        bars = [
            Candle(0, open=104.0, high=104.4, low=103.6, close=104.0),
            Candle(60, open=104.0, high=104.1, low=103.4, close=103.5),
            Candle(120, open=103.5, high=103.0, low=102.2, close=102.5),
            Candle(180, open=102.5, high=102.5, low=100.0, close=100.4),
            Candle(240, open=100.4, high=100.8, low=99.0, close=99.4),
        ]
        snapshot = analyze_structure(bars, closed_only=False)
        gap = snapshot.smc["fvg"]["bear"]
        self.assertIsNotNone(gap)
        self.assertEqual(gap["side"], "bear")
        self.assertAlmostEqual(gap["top"], 102.2, places=3)
        self.assertAlmostEqual(gap["bottom"], 100.8, places=3)
        self.assertFalse(gap["filled"])

    def test_smc_features_are_exposed_to_the_model(self):
        snapshot = analyze_structure(series(UP_CLOSES), closed_only=False)
        combined = combine_structure(snapshot)
        features = structure_features(combined)
        self.assertEqual(len(features), len(STRUCTURE_FEATURE_NAMES))
        index = STRUCTURE_FEATURE_NAMES.index("m1_ob_bull")
        self.assertEqual(features[index], 1.0)
        self.assertEqual(
            features[STRUCTURE_FEATURE_NAMES.index("m1_pd_premium")], 1.0
        )
        self.assertEqual(len(features), 24)

    def test_missing_smc_stays_neutral(self):
        empty = {"m1": {"close": 100.0, "atr": 1.0}, "alignment": False}
        features = structure_features(empty)
        self.assertEqual(features[STRUCTURE_FEATURE_NAMES.index("m1_pd_pos")], 0.0)
        self.assertEqual(features[STRUCTURE_FEATURE_NAMES.index("m1_ob_bull")], 0.0)
        self.assertEqual(features[STRUCTURE_FEATURE_NAMES.index("m1_fvg_bear")], 0.0)

    def test_range_width_is_log_scaled(self):
        # A raw ATR multiple runs into double digits on gold and swamps the
        # dot product; the feature must stay compressed.
        snapshot = analyze_structure(series(UP_CLOSES), closed_only=False)
        self.assertGreater(snapshot.range_width_atr, 0.0)
        self.assertLess(snapshot.range_width_atr, 5.0)


if __name__ == "__main__":
    unittest.main()
