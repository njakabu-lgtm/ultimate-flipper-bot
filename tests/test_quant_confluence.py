from __future__ import annotations

import unittest

from core.engine import capital_gate, cot_veto, quant_confluence

SAFE = ("GBPJPY", "USDJPY", "AUDUSD", "NZDUSD", "USDCAD", "EURGBP")
HIGH_VOL = ("XAUUSD", "GOLD", "NAS100", "US100")


def gate(symbol: str, balance: float):
    return capital_gate(
        symbol,
        balance,
        safe_symbols=SAFE,
        high_vol_symbols=HIGH_VOL,
        safe_capital=300.0,
        a_plus_prob=0.85,
        standard_prob=0.60,
    )


class CapitalGateTests(unittest.TestCase):
    def test_small_account_trades_safe_fx_at_standard_threshold(self) -> None:
        allowed, required, reason = gate("GBPJPY", 50.0)
        self.assertTrue(allowed)
        self.assertAlmostEqual(required, 0.60)
        self.assertEqual(reason, "safe_symbol")

    def test_small_account_locks_gold_to_a_plus(self) -> None:
        allowed, required, reason = gate("GOLD#", 50.0)
        self.assertTrue(allowed)
        self.assertAlmostEqual(required, 0.85)
        self.assertEqual(reason, "a_plus_required")

    def test_gold_alias_matches_canonical_name(self) -> None:
        _, required, reason = gate("XAUUSDm", 50.0)
        self.assertAlmostEqual(required, 0.85)
        self.assertEqual(reason, "a_plus_required")

    def test_capital_unlocks_high_vol_symbols(self) -> None:
        _, required, reason = gate("NAS100", 1000.0)
        self.assertAlmostEqual(required, 0.60)
        self.assertEqual(reason, "capital_unlocked")


class CotVetoTests(unittest.TestCase):
    def test_long_is_vetoed_when_crowding_is_extreme(self) -> None:
        vetoed, reason = cot_veto("BUY", 2.3, 2.0)
        self.assertTrue(vetoed)
        self.assertIn("long_crowded", reason)

    def test_short_survives_equally_extreme_long_crowding(self) -> None:
        vetoed, _ = cot_veto("SELL", 2.3, 2.0)
        self.assertFalse(vetoed)

    def test_short_is_vetoed_by_extreme_short_crowding(self) -> None:
        vetoed, reason = cot_veto("SELL", -2.4, 2.0)
        self.assertTrue(vetoed)
        self.assertIn("short_crowded", reason)

    def test_disabled_filter_never_vetoes(self) -> None:
        vetoed, reason = cot_veto("BUY", 9.0, 0.0)
        self.assertFalse(vetoed)
        self.assertEqual(reason, "cot_disabled")


class ConfluenceTests(unittest.TestCase):
    def base(self, **overrides):
        params = dict(
            side="BUY",
            probability=0.72,
            w1_bias="BUY",
            h4_bias="BUY",
            cot_z=0.4,
            min_prob=0.60,
        )
        params.update(overrides)
        return quant_confluence(**params)

    def test_all_three_timeframes_agree(self) -> None:
        result = self.base()
        self.assertTrue(result["allowed"])
        self.assertEqual(result["reason"], "confluence")
        self.assertTrue(all(result["votes"].values()))

    def test_weekly_conflict_halves_size_instead_of_blocking(self) -> None:
        result = self.base(w1_bias="SELL")
        self.assertTrue(result["allowed"])
        self.assertEqual(result["reason"], "w1_conflict_half")
        self.assertAlmostEqual(result["size_scale"], 0.5)
        self.assertFalse(result["votes"]["w1"])

    def test_neutral_weekly_blocks(self) -> None:
        result = self.base(w1_bias=None)
        self.assertFalse(result["allowed"])
        self.assertEqual(result["reason"], "w1_neutral")

    def test_probability_at_threshold_is_allowed(self) -> None:
        result = self.base(probability=0.60)
        self.assertTrue(result["allowed"])
        self.assertEqual(result["reason"], "confluence")

    def test_probability_below_threshold_blocks(self) -> None:
        result = self.base(probability=0.59)
        self.assertFalse(result["allowed"])
        self.assertEqual(result["reason"], "d1_below_threshold")

    def test_a_plus_threshold_requires_more_confidence(self) -> None:
        result = self.base(probability=0.70, required_prob=0.85)
        self.assertFalse(result["allowed"])
        self.assertEqual(result["reason"], "d1_below_threshold")

    def test_h4_trigger_must_agree(self) -> None:
        result = self.base(h4_bias="SELL")
        self.assertFalse(result["allowed"])
        self.assertEqual(result["reason"], "h4_conflict")

    def test_cot_veto_blocks_crowded_long(self) -> None:
        result = self.base(cot_z=2.5)
        self.assertFalse(result["allowed"])
        self.assertTrue(result["reason"].startswith("cot_long_crowded"))

    def test_sell_confidence_is_inverted_probability(self) -> None:
        result = quant_confluence(
            side="SELL",
            probability=0.28,
            w1_bias="SELL",
            h4_bias="SELL",
            cot_z=-0.3,
            min_prob=0.60,
        )
        self.assertTrue(result["allowed"])
        self.assertAlmostEqual(result["confidence"], 0.72)
        self.assertEqual(result["reason"], "confluence")

    def test_weak_sell_confidence_still_blocks(self) -> None:
        result = quant_confluence(
            side="SELL",
            probability=0.42,
            w1_bias="SELL",
            h4_bias="SELL",
            cot_z=0.0,
            min_prob=0.60,
        )
        self.assertFalse(result["allowed"])
        self.assertEqual(result["reason"], "d1_below_threshold")

    def test_sell_requires_a_plus_when_routed_high_vol(self) -> None:
        result = quant_confluence(
            side="SELL",
            probability=0.28,
            w1_bias="SELL",
            h4_bias="SELL",
            cot_z=0.0,
            min_prob=0.60,
            required_prob=0.85,
        )
        self.assertFalse(result["allowed"])
        self.assertEqual(result["reason"], "d1_below_threshold")

    def test_no_model_side_abstains(self) -> None:
        result = self.base(side=None)
        self.assertFalse(result["allowed"])
        self.assertEqual(result["reason"], "no_side")


if __name__ == "__main__":
    unittest.main()
