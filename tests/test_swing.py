from __future__ import annotations

import unittest

from core.risk import calculate_dynamic_lot
from core.swing import (
    add_allowed,
    breakeven_stop,
    build_plan,
    extension_target,
    normalize_volume,
    partial_trigger_hit,
    partial_volume,
    r_multiple,
    should_extend,
    trail_stop,
)


class BuildPlanTests(unittest.TestCase):
    def test_buy_barriers_are_symmetric(self) -> None:
        plan = build_plan(
            "BUY", 1.1000, 0.0050, sl_atr=1.75, tp_atr=1.75, partial_at=0.35
        )
        self.assertAlmostEqual(plan.stop, 1.1000 - 0.00875, places=6)
        self.assertAlmostEqual(plan.target, 1.1000 + 0.00875, places=6)
        self.assertAlmostEqual(
            plan.partial_trigger, 1.1000 + 0.00875 * 0.35, places=6
        )

    def test_sell_barriers_point_down(self) -> None:
        plan = build_plan("SELL", 1.1000, 0.0050)
        self.assertGreater(plan.stop, plan.entry)
        self.assertLess(plan.target, plan.entry)
        self.assertLess(plan.partial_trigger, plan.entry)

    def test_invalid_side_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_plan("HOLD", 1.0, 0.01)


class PartialTests(unittest.TestCase):
    def test_partial_never_closes_the_whole_position(self) -> None:
        amount = partial_volume(
            0.01, 0.99, min_lot=0.01, max_lot=100.0, step=0.01
        )
        self.assertEqual(amount, 0.0)

    def test_partial_banks_forty_percent_and_leaves_a_runner(self) -> None:
        amount = partial_volume(
            0.10, 0.40, min_lot=0.01, max_lot=100.0, step=0.01
        )
        self.assertAlmostEqual(amount, 0.04, places=8)
        self.assertLess(amount, 0.10)

    def test_trigger_direction(self) -> None:
        self.assertTrue(partial_trigger_hit("BUY", 1.105, 1.104))
        self.assertFalse(partial_trigger_hit("BUY", 1.103, 1.104))
        self.assertTrue(partial_trigger_hit("SELL", 1.095, 1.096))
        self.assertFalse(partial_trigger_hit("SELL", 1.097, 1.096))


class TrailTests(unittest.TestCase):
    def test_trail_only_moves_beyond_break_even(self) -> None:
        self.assertEqual(
            trail_stop(
                "BUY",
                1.101,
                0.002,
                trail_atr=1.0,
                current_sl=1.100,
                entry=1.100,
            ),
            0.0,
        )

    def test_trail_tightens_but_never_loosens(self) -> None:
        candidate = trail_stop(
            "BUY",
            1.120,
            0.002,
            trail_atr=1.0,
            current_sl=1.110,
            entry=1.100,
        )
        self.assertAlmostEqual(candidate, 1.118, places=6)
        # A later, lower candidate must not replace the tighter stop.
        self.assertEqual(
            trail_stop(
                "BUY",
                1.121,
                0.003,
                trail_atr=1.0,
                current_sl=1.118,
                entry=1.100,
            ),
            0.0,
        )

    def test_sell_trail_mirrors(self) -> None:
        candidate = trail_stop(
            "SELL",
            1.080,
            0.002,
            trail_atr=1.0,
            current_sl=1.090,
            entry=1.100,
        )
        self.assertAlmostEqual(candidate, 1.082, places=6)


class SizingTests(unittest.TestCase):
    def test_min_lot_is_used_instead_of_skipping(self) -> None:
        lot = calculate_dynamic_lot(
            account_balance=0.5,
            trail_distance_points=100.0,
            risk_percent=1.0,
            tick_value=0.01,
            point=0.0001,
            tick_size=0.0001,
            contract_size=100000.0,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
        )
        self.assertEqual(lot, 0.01)

    def test_lot_scales_with_balance(self) -> None:
        small = calculate_dynamic_lot(
            account_balance=100.0,
            trail_distance_points=100.0,
            risk_percent=1.0,
            tick_value=1.0,
            point=0.01,
            tick_size=0.01,
            contract_size=100000.0,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
        )
        large = calculate_dynamic_lot(
            account_balance=10000.0,
            trail_distance_points=100.0,
            risk_percent=1.0,
            tick_value=1.0,
            point=0.01,
            tick_size=0.01,
            contract_size=100000.0,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
        )
        self.assertGreater(large, small)
        self.assertAlmostEqual(large, 1.0, places=6)

    def test_volume_is_floored_to_step_and_clamped(self) -> None:
        self.assertAlmostEqual(
            normalize_volume(
                0.049, min_lot=0.01, max_lot=100.0, step=0.01
            ),
            0.04,
            places=8,
        )
        self.assertEqual(
            normalize_volume(
                0.005, min_lot=0.01, max_lot=100.0, step=0.01
            ),
            0.0,
        )
        self.assertEqual(
            normalize_volume(
                500.0, min_lot=0.01, max_lot=50.0, step=0.01
            ),
            50.0,
        )


class ExtensionAndAddTests(unittest.TestCase):
    def test_extension_target_uses_more_atr(self) -> None:
        target = extension_target("BUY", 1.100, 0.002, extension_atr=3.5)
        self.assertAlmostEqual(target, 1.107, places=6)

    def test_extend_requires_model_agreement_and_room(self) -> None:
        self.assertTrue(
            should_extend(
                probability=0.80,
                side="BUY",
                min_prob=0.60,
                price=1.104,
                target=1.105,
                extension_target_price=1.107,
            )
        )
        self.assertFalse(
            should_extend(
                probability=0.40,
                side="BUY",
                min_prob=0.60,
                price=1.104,
                target=1.105,
                extension_target_price=1.107,
            )
        )

    def test_add_blocked_at_max_levels_and_risk_cap(self) -> None:
        allowed, why = add_allowed(
            side="BUY",
            probability=0.75,
            min_prob=0.60,
            advanced=1.0,
            step=0.5,
            levels=4,
            max_levels=4,
            open_risk=10.0,
            next_risk=1.0,
            risk_cap=0.0,
        )
        self.assertFalse(allowed)
        self.assertEqual(why, "max_levels")
        allowed, why = add_allowed(
            side="BUY",
            probability=0.75,
            min_prob=0.60,
            advanced=1.0,
            step=0.5,
            levels=1,
            max_levels=4,
            open_risk=10.0,
            next_risk=2.0,
            risk_cap=11.0,
        )
        self.assertFalse(allowed)
        self.assertEqual(why, "risk_cap")

    def test_add_allowed_after_progress_and_model_vote(self) -> None:
        allowed, why = add_allowed(
            side="SELL",
            probability=0.25,
            min_prob=0.60,
            advanced=0.6,
            step=0.5,
            levels=1,
            max_levels=4,
            open_risk=5.0,
            next_risk=1.0,
            risk_cap=10.0,
        )
        self.assertTrue(allowed)
        self.assertEqual(why, "ok")


class RMuitipleTests(unittest.TestCase):
    def test_r_multiple_direction(self) -> None:
        self.assertAlmostEqual(
            r_multiple("BUY", 1.100, 1.105, 0.0025), 2.0
        )
        self.assertAlmostEqual(
            r_multiple("SELL", 1.100, 1.095, 0.0025), 2.0
        )

    def test_breakeven_buffer(self) -> None:
        self.assertAlmostEqual(breakeven_stop("BUY", 1.1, 0.001), 1.101)
        self.assertAlmostEqual(breakeven_stop("SELL", 1.1, 0.001), 1.099)


if __name__ == "__main__":
    unittest.main()
