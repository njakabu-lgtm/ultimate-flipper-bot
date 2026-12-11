from __future__ import annotations

import unittest
from dataclasses import replace

from config import Settings
from core.basket_manager import BasketManager
from core.models import Position, SymbolInfo, Tick


def make_position(
    ticket: int,
    volume: float,
    price: float,
    time: int,
    tp: float = 101.0,
    comment: str = "",
) -> Position:
    return Position(
        ticket=ticket,
        symbol="BTCUSD",
        side="BUY",
        volume=volume,
        price_open=price,
        price_current=price,
        tp=tp,
        magic=20261205,
        comment=comment,
        time=time,
    )


class BasketTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(
            base_lot=0.01,
            martingale_mult=1.6,
            max_levels=6,
            grid_step_atr=0.75,
            basket_tp_atr=0.15,
            basket_tp_spread_mult=1.5,
            tp_update_tolerance_points=20.0,
            max_total_volume=10.0,
            free_margin_buffer=0.5,
        )
        self.manager = BasketManager(self.settings)
        self.info = SymbolInfo(
            name="BTCUSD",
            point=0.01,
            digits=2,
            volume_min=0.01,
            volume_max=10.0,
            volume_step=0.01,
            contract_size=1.0,
        )
        self.tick = Tick(bid=100.0, ask=102.0)

    def test_weighted_average_and_grouping(self):
        positions = [
            make_position(1, 0.01, 100.0, 1),
            make_position(2, 0.02, 90.0, 2),
            make_position(3, 0.04, 80.0, 3),
        ]
        baskets = self.manager.build_baskets(positions)
        self.assertEqual(len(baskets), 1)
        basket = baskets[0]
        self.assertEqual(basket.levels, 3)
        self.assertAlmostEqual(basket.volume, 0.07)
        self.assertAlmostEqual(basket.avg_entry, 6.0 / 0.07)
        self.assertEqual(basket.last_entry, 80.0)
        self.assertEqual(basket.tp, 101.0)

    def test_basket_timeframe_is_read_from_comment(self):
        positions = [
            make_position(1, 0.01, 100.0, 1, comment="M15 B1-L1"),
            make_position(2, 0.01, 99.0, 2, comment="M15 B1-L2"),
        ]
        basket = self.manager.build_baskets(positions)[0]
        self.assertEqual(basket.timeframe, "M15")
        self.assertEqual(basket.to_dict()["timeframe"], "M15")

    def test_legacy_comment_has_no_timeframe(self):
        positions = [make_position(1, 0.01, 100.0, 1, comment="FLIP-B1-L1")]
        basket = self.manager.build_baskets(positions)[0]
        self.assertEqual(basket.timeframe, "")

    def test_mixed_tps_are_unknown(self):
        positions = [
            make_position(1, 0.01, 100.0, 1, tp=101.0),
            make_position(2, 0.02, 90.0, 2, tp=102.0),
        ]
        basket = self.manager.build_baskets(positions)[0]
        self.assertIsNone(basket.tp)

    def test_zero_volume_max_does_not_cap_rounding(self):
        info = replace(self.info, volume_max=0.0)
        self.assertAlmostEqual(
            self.manager.round_volume(0.016, info, round_up=True), 0.02
        )

    def test_basket_tp_includes_spread_buffer(self):
        target = self.manager.compute_tp(
            "BUY", 100.0, atr=10.0, symbol=self.info, tick=self.tick
        )
        self.assertAlmostEqual(target, 103.0)
        target = self.manager.compute_tp(
            "SELL", 100.0, atr=10.0, symbol=self.info, tick=self.tick
        )
        self.assertAlmostEqual(target, 97.0)

    def test_basket_tp_respects_broker_stops_level(self):
        info = replace(
            self.info, trade_stops_level=5000, trade_freeze_level=1000
        )
        target = self.manager.compute_tp(
            "BUY", 100.0, atr=10.0, symbol=info, tick=self.tick
        )
        self.assertAlmostEqual(target, 166.0)
        target = self.manager.compute_tp(
            "SELL", 100.0, atr=10.0, symbol=info, tick=self.tick
        )
        self.assertAlmostEqual(target, 34.0)

    def test_grid_step_and_trigger(self):
        positions = [
            make_position(1, 0.01, 100.0, 1),
            make_position(2, 0.02, 90.0, 2),
            make_position(3, 0.04, 80.0, 3),
        ]
        basket = self.manager.build_baskets(positions)[0]
        self.assertAlmostEqual(self.manager.grid_step(10.0, self.info), 7.5)
        self.assertTrue(
            self.manager.should_add(basket, 72.0, 10.0, self.info)
        )
        self.assertFalse(
            self.manager.should_add(basket, 73.0, 10.0, self.info)
        )

    def test_martingale_rounds_up(self):
        positions = [
            make_position(1, 0.01, 100.0, 1),
            make_position(2, 0.02, 90.0, 2),
            make_position(3, 0.04, 80.0, 3),
        ]
        basket = self.manager.build_baskets(positions)[0]
        self.assertAlmostEqual(self.manager.next_volume(basket, self.info), 0.07)
        total, next_lot = self.manager.total_volume_with_next(
            basket, self.info
        )
        self.assertAlmostEqual(next_lot, 0.07)
        self.assertAlmostEqual(total, 0.14)

    def test_volume_rounding(self):
        self.assertAlmostEqual(
            self.manager.round_volume(0.016, self.info), 0.01
        )
        self.assertAlmostEqual(
            self.manager.round_volume(0.016, self.info, round_up=True), 0.02
        )

    def test_max_levels_blocks_grid(self):
        positions = [
            make_position(i + 1, 0.01, 100.0 - i, i + 1)
            for i in range(6)
        ]
        basket = self.manager.build_baskets(positions)[0]
        allowed, reason, _ = self.manager.can_add_level(
            basket, self.info, self.tick, 10_000.0, 100
        )
        self.assertFalse(allowed)
        self.assertIn("max levels", reason)

    def test_max_total_volume_blocks_grid(self):
        settings = Settings(
            base_lot=0.01,
            martingale_mult=1.6,
            max_levels=10,
            grid_step_atr=0.75,
            basket_tp_atr=0.15,
            max_total_volume=0.1,
            free_margin_buffer=0.5,
        )
        manager = BasketManager(settings)
        positions = [
            make_position(1, 0.01, 100.0, 1),
            make_position(2, 0.02, 90.0, 2),
            make_position(3, 0.04, 80.0, 3),
        ]
        basket = manager.build_baskets(positions)[0]
        allowed, reason, _ = manager.can_add_level(
            basket, self.info, self.tick, 10_000.0, 100
        )
        self.assertFalse(allowed)
        self.assertIn("max total volume", reason)

    def test_margin_blocks_grid(self):
        positions = [make_position(1, 0.01, 100.0, 1)]
        basket = self.manager.build_baskets(positions)[0]
        allowed, reason, _ = self.manager.can_add_level(
            basket, self.info, self.tick, 0.0001, 100
        )
        self.assertFalse(allowed)
        self.assertIn("free margin", reason)

    def test_tp_update_tolerance(self):
        position = make_position(1, 0.01, 100.0, 1, tp=101.0)
        self.assertFalse(
            self.manager.needs_tp_update(position, 101.19, self.info)
        )
        self.assertTrue(
            self.manager.needs_tp_update(position, 101.21, self.info)
        )
        missing = make_position(1, 0.01, 100.0, 1, tp=0.0)
        self.assertTrue(
            self.manager.needs_tp_update(missing, 101.0, self.info)
        )

    def test_basket_for_picks_oldest(self):
        buy = make_position(1, 0.01, 100.0, 10)
        sell = Position(
            ticket=2,
            symbol="BTCUSD",
            side="SELL",
            volume=0.01,
            price_open=110.0,
            time=20,
        )
        baskets = self.manager.build_baskets([sell, buy])
        chosen = self.manager.basket_for(baskets, "BTCUSD")
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.opened_at, 10)

    def test_magic_numbers_are_stable_per_slot(self):
        settings = Settings(
            symbols=("BTCUSD",),
            magic=20_261_205,
            max_baskets_per_symbol=3,
        )
        manager = BasketManager(settings)
        self.assertEqual(manager.magic_for("BTCUSD", 0), 20_261_205)
        self.assertEqual(manager.magic_for("BTCUSD", 2), 20_261_207)
        self.assertEqual(manager.slot_for_magic(20_261_207, "BTCUSD"), 2)
        magics = manager.bot_magics()
        self.assertIn(20_261_205, magics)
        self.assertIn(20_261_999, magics)

    def test_build_baskets_groups_by_magic(self):
        settings = Settings(
            symbols=("BTCUSD",),
            magic=20_261_205,
            max_baskets_per_symbol=3,
        )
        manager = BasketManager(settings)
        positions = [
            make_position(1, 0.01, 100.0, 1),
            make_position(2, 0.02, 99.0, 2),
            Position(
                ticket=3,
                symbol="BTCUSD",
                side="BUY",
                volume=0.01,
                price_open=101.0,
                price_current=101.0,
                tp=102.0,
                magic=20_261_206,
                time=3,
            ),
        ]
        baskets = manager.build_baskets(positions)
        self.assertEqual(len(baskets), 2)
        self.assertEqual([b.slot for b in baskets], [0, 1])
        self.assertEqual(baskets[0].levels, 2)
        self.assertEqual(baskets[1].levels, 1)

    def test_tp_ladder_spaces_independent_baskets(self):
        settings = Settings(
            symbols=("BTCUSD",),
            basket_tp_atr=0.15,
            basket_tp_spread_mult=1.5,
            basket_tp_ladder_atr=0.10,
            max_baskets_per_symbol=5,
        )
        manager = BasketManager(settings)
        base = manager.compute_tp(
            "BUY", 100.0, 10.0, self.info, self.tick, slot=0
        )
        second = manager.compute_tp(
            "BUY", 100.0, 10.0, self.info, self.tick, slot=2
        )
        self.assertAlmostEqual(base, 103.0)
        self.assertAlmostEqual(second, 105.0)

    def test_adaptive_count_scales_with_account_equity(self):
        settings = Settings(
            symbols=("BTCUSD",),
            base_lot=0.01,
            max_baskets_per_symbol=100,
            signal_risk_percent=10.0,
            basket_risk_atr=0.75,
            max_daily_drawdown=30.0,
            max_global_volume=0.5,
            free_margin_buffer=0.5,
        )
        manager = BasketManager(settings)
        info = replace(
            self.info,
            contract_size=1.0,
            volume_max=100.0,
        )
        tick = Tick(bid=44_000.0, ask=44_010.0)

        large, large_details = manager.adaptive_basket_count(
            equity=10_000.0,
            free_margin=10_000.0,
            leverage=10_000,
            direction="BUY",
            atr=600.0,
            symbol=info,
            tick=tick,
            global_volume=0.0,
            drawdown_pct=0.0,
            signal_strength=1.0,
        )
        small, small_details = manager.adaptive_basket_count(
            equity=780.0,
            free_margin=780.0,
            leverage=10_000,
            direction="BUY",
            atr=600.0,
            symbol=info,
            tick=tick,
            global_volume=0.0,
            drawdown_pct=0.0,
            signal_strength=1.0,
        )

        self.assertGreater(large, small)
        self.assertGreater(large_details["risk_budget"], 0)
        self.assertGreater(small_details["risk_per_basket"], 0)
        self.assertEqual(large, 50)  # global volume ceiling, not 100 slots
        self.assertLessEqual(small, 20)

    def test_global_volume_blocks_grid_add(self):
        settings = Settings(
            base_lot=0.01,
            martingale_mult=1.6,
            max_levels=10,
            grid_step_atr=0.75,
            basket_tp_atr=0.15,
            max_total_volume=10.0,
            max_global_volume=0.05,
            free_margin_buffer=0.5,
        )
        manager = BasketManager(settings)
        positions = [
            make_position(1, 0.01, 100.0, 1),
            make_position(2, 0.03, 99.0, 2),
        ]
        basket = manager.build_baskets(positions)[0]
        allowed, reason, _ = manager.can_add_level(
            basket,
            self.info,
            self.tick,
            10_000.0,
            100,
            global_volume=0.04,
        )
        self.assertFalse(allowed)
        self.assertIn("max global volume", reason)


if __name__ == "__main__":
    unittest.main()
