"""The model gate can only approve; a missing artefact never trades."""

from __future__ import annotations

import unittest

from core.features import FEATURE_NAMES
from core.ml_entry import EntryModel, ai_gate


class StubBooster:
    def __init__(self, value: float):
        self.value = value

    def predict(self, rows):
        return [self.value for _ in rows]


def features() -> dict[str, float]:
    return {name: 0.0 for name in FEATURE_NAMES}


class AiGateTests(unittest.TestCase):
    def test_buy_needs_probability_up(self) -> None:
        allowed, reason, prob = ai_gate(0.60, "BUY", 0.55)
        self.assertTrue(allowed)
        self.assertEqual(reason, "ai_ok")
        self.assertAlmostEqual(prob, 0.60)

    def test_sell_mirrors_the_probability(self) -> None:
        allowed, reason, prob = ai_gate(0.40, "SELL", 0.55)
        self.assertTrue(allowed)
        self.assertEqual(reason, "ai_ok")
        self.assertAlmostEqual(prob, 0.60)

    def test_sell_is_blocked_when_model_leans_up(self) -> None:
        allowed, reason, _ = ai_gate(0.60, "SELL", 0.55)
        self.assertFalse(allowed)
        self.assertEqual(reason, "ai_low_probability")

    def test_warming_model_refuses(self) -> None:
        allowed, reason, prob = ai_gate(0.9, "BUY", 0.55, ready=False)
        self.assertFalse(allowed)
        self.assertEqual(reason, "ai_warming_up")
        self.assertIsNone(prob)

    def test_untrusted_model_refuses_even_with_high_probability(self) -> None:
        allowed, reason, _ = ai_gate(
            0.9, "BUY", 0.55, ready=True, trusted=False
        )
        self.assertFalse(allowed)
        self.assertEqual(reason, "ai_untrusted")


class EntryModelTests(unittest.TestCase):
    def test_missing_artefact_reports_model_missing(self) -> None:
        model = EntryModel("does/not/exist.txt", 0.6)
        allowed, reason, prob = model.decide(features(), "BUY")
        self.assertFalse(allowed)
        self.assertEqual(reason, "model_missing")
        self.assertIsNone(prob)

    def test_short_features_are_rejected(self) -> None:
        model = EntryModel("x", 0.6, booster=StubBooster(0.9))
        allowed, reason, _ = model.decide(None, "BUY")
        self.assertFalse(allowed)
        self.assertEqual(reason, "features_short")

    def test_high_probability_approves_buy(self) -> None:
        model = EntryModel("x", 0.6, booster=StubBooster(0.80))
        allowed, reason, prob = model.decide(features(), "BUY")
        self.assertTrue(allowed)
        self.assertEqual(reason, "ok")
        self.assertAlmostEqual(prob, 0.80)

    def test_high_up_probability_vetoes_sell(self) -> None:
        model = EntryModel("x", 0.6, booster=StubBooster(0.80))
        allowed, reason, prob = model.decide(features(), "SELL")
        self.assertFalse(allowed)
        self.assertEqual(reason, "ml_low_probability")
        self.assertAlmostEqual(prob, 0.20)

    def test_low_probability_vetoes_buy(self) -> None:
        model = EntryModel("x", 0.6, booster=StubBooster(0.40))
        allowed, reason, _ = model.decide(features(), "BUY")
        self.assertFalse(allowed)
        self.assertEqual(reason, "ml_low_probability")

    def test_threshold_can_be_overridden_per_call(self) -> None:
        model = EntryModel("x", 0.6, booster=StubBooster(0.55))
        self.assertFalse(model.decide(features(), "BUY")[0])
        self.assertTrue(model.decide(features(), "BUY", 0.50)[0])

    def test_predict_failure_is_contained(self) -> None:
        class Broken:
            def predict(self, rows):
                raise RuntimeError("boom")

        model = EntryModel("x", 0.6, booster=Broken())
        allowed, reason, _ = model.decide(features(), "BUY")
        self.assertFalse(allowed)
        self.assertEqual(reason, "model_error")


if __name__ == "__main__":
    unittest.main()
