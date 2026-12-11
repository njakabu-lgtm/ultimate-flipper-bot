from __future__ import annotations

import unittest

from config import Settings
from core.ai_agent import (
    FEATURE_NAMES,
    PIN_PATIENCE,
    WEIGHT_CLIP,
    MicropriceAI,
    shannon_entropy,
)
from core.market_structure import (
    STRUCTURE_FEATURE_NAMES,
    analyze_structure,
    combine_structure,
)
from core.models import BookLevel, Candle, OrderBook, Tick


def make_book(bias: float) -> OrderBook:
    bid_size = 100.0 * (1.0 + bias)
    ask_size = 100.0 * (1.0 - bias)
    return OrderBook(
        symbol="BTCUSD",
        bids=(BookLevel(100.0, bid_size),),
        asks=(BookLevel(100.2, ask_size),),
    )


def make_settings(**overrides) -> Settings:
    base = dict(
        engine="ofi",
        ai_enabled=True,
        ai_window=50,
        ai_entropy_limit=0.85,
    )
    base.update(overrides)
    return Settings(**base)


class EntropyTests(unittest.TestCase):
    def test_constant_series_has_zero_entropy(self):
        self.assertEqual(shannon_entropy([1.0] * 50), 0.0)

    def test_uniform_series_has_high_entropy(self):
        values = [float(index % 8) for index in range(64)]
        self.assertGreater(shannon_entropy(values), 0.9)


class MicropriceAITests(unittest.TestCase):
    def test_probability_tracks_order_imbalance(self):
        ai = MicropriceAI(make_settings())
        tick = Tick(bid=100.0, ask=100.2)
        snapshot = ai.observe(make_book(0.8), tick)
        self.assertGreater(snapshot["probability"], 0.6)
        self.assertEqual(snapshot["regime"], "TREND")

    def test_negative_imbalance_pushes_probability_down(self):
        ai = MicropriceAI(make_settings())
        tick = Tick(bid=100.0, ask=100.2)
        snapshot = ai.observe(make_book(-0.8), tick)
        self.assertLess(snapshot["probability"], 0.4)

    def test_snapshot_restores_weights_and_samples(self):
        ai = MicropriceAI(make_settings())
        ai.weights = [0.1] * len(ai.weights)
        ai.samples = 42
        snapshot = ai.snapshot()
        restored = MicropriceAI(make_settings())
        restored.load(snapshot)
        self.assertEqual(restored.samples, 42)
        self.assertEqual(
            restored.weights, [0.1] * len(restored.weights)
        )

    def test_probability_stays_in_bounds_after_learning(self):
        ai = MicropriceAI(make_settings(ai_entropy_limit=0.99))
        for index in range(120):
            price = 100.0 + index * 0.1
            tick = Tick(bid=price, ask=price + 0.2)
            snapshot = ai.observe(make_book(0.9), tick)
            self.assertGreaterEqual(snapshot["probability"], 0.0)
            self.assertLessEqual(snapshot["probability"], 1.0)
        self.assertGreater(snapshot["samples"], 100)

    def test_entropy_regime_can_be_choppy(self):
        ai = MicropriceAI(make_settings(ai_entropy_limit=0.55))
        for index in range(80):
            price = 100.0 + (1.0 if index % 2 else -1.0)
            tick = Tick(bid=price, ask=price + 0.2)
            snapshot = ai.observe(make_book(0.0), tick)
        self.assertEqual(snapshot["regime"], "CHOP")
        self.assertGreaterEqual(snapshot["entropy"], 0.55)

    def test_candle_block_enters_the_feature_vector(self):
        ai = MicropriceAI(make_settings())
        candles = [
            Candle(
                time=index * 60,
                open=100.0 + index * 0.1,
                high=100.0 + index * 0.1 + 0.3,
                low=100.0 + index * 0.1 - 0.2,
                close=100.0 + index * 0.1 + 0.2,
            )
            for index in range(30)
        ]
        tick = Tick(bid=103.0, ask=103.2)
        snapshot = ai.observe(make_book(0.1), tick, candles)
        self.assertEqual(len(snapshot["features"]), len(FEATURE_NAMES))
        self.assertNotEqual(snapshot["features"]["body"], 0.0)
        self.assertNotEqual(snapshot["features"]["ret3"], 0.0)
        self.assertGreaterEqual(snapshot["features"]["dist_high_atr"], 0.0)
        self.assertGreater(snapshot["features"]["vol_atr"], 0.0)

    def test_structure_block_enters_the_feature_vector(self):
        ai = MicropriceAI(make_settings())
        candles = [
            Candle(
                time=index * 60,
                open=100.0 + index * 0.1,
                high=100.0 + index * 0.1 + 0.3,
                low=100.0 + index * 0.1 - 0.2,
                close=100.0 + index * 0.1 + 0.2,
            )
            for index in range(60)
        ]
        structure = combine_structure(
            analyze_structure(candles, closed_only=False)
        )
        tick = Tick(bid=106.0, ask=106.2)
        snapshot = ai.observe(
            make_book(0.1), tick, candles, structure=structure
        )
        self.assertEqual(len(snapshot["features"]), len(FEATURE_NAMES))
        self.assertEqual(snapshot["features"]["m1_trend_up"], 1.0)
        self.assertIn("m1_bos", snapshot["features"])
        self.assertIn("m1_sweep", snapshot["features"])
        self.assertIn("mtf_alignment", snapshot["features"])
        self.assertIn("m1_pd_pos", snapshot["features"])
        self.assertIn("m1_ob_bull", snapshot["features"])
        self.assertIn("m1_fvg_bull", snapshot["features"])

    def test_old_weights_are_padded_not_reset(self):
        ai = MicropriceAI(make_settings())
        old = {
            "weights": [0.1] * 15,
            "samples": 2597,
        }
        ai.load(old)
        self.assertEqual(ai.samples, 2597)
        self.assertEqual(len(ai.weights), len(FEATURE_NAMES))
        self.assertEqual(ai.weights[:15], [0.1] * 15)
        self.assertTrue(all(value == 0.0 for value in ai.weights[15:]))
        self.assertEqual(len(STRUCTURE_FEATURE_NAMES), 24)

    def test_missing_candles_still_work(self):
        ai = MicropriceAI(make_settings())
        snapshot = ai.observe(make_book(0.5), Tick(bid=100.0, ask=100.2))
        self.assertEqual(len(snapshot["features"]), len(FEATURE_NAMES))
        self.assertEqual(snapshot["features"]["body"], 0.0)

    def test_thread_starts_and_stops(self):
        ai = MicropriceAI(make_settings(ai_interval_ms=100))
        ai.start()
        ai.start()  # idempotent
        ai.stop()
        self.assertFalse(ai._thread is not None and ai._thread.is_alive())


class LearningGuardTests(unittest.TestCase):
    """The learner must keep learning instead of parking on the clip."""

    def test_learning_rate_cools_as_samples_grow(self):
        ai = MicropriceAI(make_settings())
        early = ai._effective_rate()
        ai.samples = 20_000
        late = ai._effective_rate()
        self.assertLess(late, early)
        self.assertGreaterEqual(late, ai.min_learning_rate)

    def test_labels_wait_for_the_full_horizon(self):
        ai = MicropriceAI(make_settings(ai_label_horizon=5))
        tick = Tick(bid=100.0, ask=100.0)
        for _ in range(5):
            ai.observe(make_book(0.1), tick)
        self.assertEqual(ai.samples, 0)
        ai.observe(make_book(0.1), tick)
        self.assertEqual(ai.samples, 1)

    def test_entropy_still_tracks_tick_returns(self):
        ai = MicropriceAI(make_settings(ai_label_horizon=10))
        for index in range(60):
            price = 100.0 + (1.0 if index % 2 else -1.0)
            ai.observe(make_book(0.0), Tick(bid=price, ask=price + 0.2))
        self.assertEqual(ai.regime, "CHOP")
        self.assertGreater(len(ai.returns), 10)

    def test_saturated_weights_are_released_on_load(self):
        ai = MicropriceAI(make_settings())
        ai.load({"weights": [-WEIGHT_CLIP] * len(FEATURE_NAMES), "samples": 900})
        self.assertTrue(all(abs(w) < WEIGHT_CLIP for w in ai.weights))
        self.assertAlmostEqual(ai.weights[0], -WEIGHT_CLIP * 0.5)
        self.assertTrue(all(pin == 0 for pin in ai._pins))

    def test_pinned_weight_is_released(self):
        ai = MicropriceAI(make_settings())
        features = [1.0] + [0.0] * (len(ai.weights) - 1)
        ai.weights[0] = WEIGHT_CLIP
        ai._pins[0] = PIN_PATIENCE - 1
        ai._learn(features, 1.0)
        self.assertEqual(ai._pins[0], 0)
        self.assertLess(abs(ai.weights[0]), WEIGHT_CLIP * 0.6)

    def test_weights_stay_inside_the_envelope(self):
        ai = MicropriceAI(
            make_settings(ai_learning_rate=1.0, ai_min_learning_rate=1.0)
        )
        features = [1.0] + [0.0] * (len(ai.weights) - 1)
        for _ in range(2000):
            ai._learn(features, 0.0)
        self.assertTrue(
            all(abs(w) <= WEIGHT_CLIP for w in ai.weights)
        )
        self.assertLess(ai._pins[0], PIN_PATIENCE)

    def test_snapshot_reports_learning_controls(self):
        ai = MicropriceAI(make_settings(ai_label_horizon=7))
        snapshot = ai.snapshot()
        self.assertEqual(snapshot["label_horizon"], 7)
        self.assertIn("learning_rate", snapshot)
        self.assertIn("pinned", snapshot)
        self.assertEqual(snapshot["version"], 3)


class SkillAndCalibrationTests(unittest.TestCase):
    """The model must be able to say how good it is, not just guess."""

    def test_skill_metrics_track_accuracy(self):
        ai = MicropriceAI(make_settings(ai_label_horizon=1))
        features = [1.0] + [0.0] * (len(FEATURE_NAMES) - 1)
        for _ in range(200):
            ai._learn(features, 1.0)
        skill = ai.snapshot()["skill"]
        self.assertGreater(skill["labels"], 0)
        self.assertGreaterEqual(skill["brier"], 0.0)
        self.assertLessEqual(skill["brier"], 1.0)
        self.assertIn("hit_rate", skill)
        self.assertIn("edge", skill)

    def test_calibration_survives_reload(self):
        ai = MicropriceAI(make_settings())
        ai._cal_a = 0.7
        ai._cal_b = -0.2
        snapshot = ai.snapshot()
        other = MicropriceAI(make_settings())
        other.load(snapshot)
        self.assertAlmostEqual(other._cal_a, 0.7, places=3)
        self.assertAlmostEqual(other._cal_b, -0.2, places=3)

    def test_raw_probability_until_calibration_is_ready(self):
        ai = MicropriceAI(make_settings())
        ai.probability = 0.9
        ai.calibrated = 0.1
        self.assertAlmostEqual(ai.probability_for_decision(), 0.9)
        ai._skill_n = 1000
        ai._brier_ewma = 0.1
        self.assertAlmostEqual(ai.probability_for_decision(), 0.1)

    def test_trade_outcomes_are_tracked(self):
        ai = MicropriceAI(make_settings())
        ai.record_trade(5.0)
        ai.record_trade(-2.0)
        ai.record_trade(3.0)
        trades = ai.snapshot()["trade_skill"]
        self.assertEqual(trades["trades"], 3)
        self.assertEqual(trades["wins"], 2)
        self.assertAlmostEqual(trades["win_rate"], 2.0 / 3.0, places=3)
        self.assertAlmostEqual(trades["profit_factor"], 4.0, places=3)
        self.assertAlmostEqual(trades["net"], 6.0, places=2)

    def test_trade_skill_survives_reload(self):
        ai = MicropriceAI(make_settings())
        ai.record_trade(4.0)
        ai.record_trade(-1.0)
        other = MicropriceAI(make_settings())
        other.load(ai.snapshot())
        trades = other.snapshot()["trade_skill"]
        self.assertEqual(trades["trades"], 2)
        self.assertEqual(trades["wins"], 1)
        self.assertAlmostEqual(trades["net"], 3.0, places=2)

    def test_quiet_feature_still_learns_when_rate_is_cool(self):
        ai = MicropriceAI(make_settings())
        ai.samples = 50_000  # cooling schedule is already at the floor
        index = FEATURE_NAMES.index("m1_ob_bull")
        before = ai.weights[index]
        features = [0.0] * len(FEATURE_NAMES)
        features[0] = 1.0
        features[index] = 1.0
        for _ in range(120):
            ai._learn(features, 1.0)
        self.assertGreater(abs(ai.weights[index] - before), 0.02)


if __name__ == "__main__":
    unittest.main()
