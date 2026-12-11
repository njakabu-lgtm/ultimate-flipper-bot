from __future__ import annotations

import logging
import os
import tempfile
import time
import types
import unittest
from dataclasses import replace
from types import SimpleNamespace

from config import Settings
from core.basket_manager import Basket, BasketManager
from core.risk import calculate_dynamic_lot
from core.models import Position, Tick
from core.simulator import SimulatedMT5Client
from core.state_store import StateStore
from main import FlipperBot


def make_settings(path: str) -> Settings:
    return Settings(
        symbols=("GOLD",),
        timeframe="M1",
        engine="flip",
        base_lot=0.01,
        max_total_volume=10.0,
        max_global_volume=10.0,
        max_baskets_per_symbol=1,
        max_open_positions=1,
        trailing_distance_points=10,
        gold_trailing_points=100,
        flip_risk_percent=0.01,
        atr_period=14,
        atr_min_points=10.0,
        flip_atr_stop_mult=0.0,
        flip_stop_cooldown_seconds=0.0,
        flip_ofi_min_samples=1,
        sl_update_tolerance_points=1,
        ofi_entry_buffer_points=1,
        ofi_threshold=0.4,
        ai_enabled=False,
        max_daily_drawdown=90.0,
        dry_run=False,
        state_file=path,
        log_file="",
        # These tests isolate the flip engine's original momentum path.
        # The structure gate and fake-break veto have their own tests.
        flip_structure_filter=False,
        flip_fake_break_veto=False,
        flip_h1_filter=False,
        # Legacy execution tests predate the model artefact; the gate has
        # its own tests.  Structure mode keeps this suite about plumbing.
        flip_entry_model="structure",
        flip_trade_db=":memory:",
    )


def make_logger() -> logging.Logger:
    logger = logging.getLogger("test.flip")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    return logger


class DynamicLotTests(unittest.TestCase):
    def test_risk_percent_sizes_the_lot(self):
        lot = calculate_dynamic_lot(
            1000.0,
            100.0,
            2.0,
            tick_value=0.01,
            point=0.01,
            tick_size=0.01,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
        )
        self.assertAlmostEqual(lot, 20.0)

    def test_clamps_to_broker_minimum(self):
        lot = calculate_dynamic_lot(
            1.0,
            100000.0,
            2.0,
            tick_value=0.01,
            point=0.01,
            tick_size=0.01,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
        )
        self.assertAlmostEqual(lot, 0.01)

    def test_clamps_to_broker_maximum(self):
        lot = calculate_dynamic_lot(
            1_000_000.0,
            1.0,
            100.0,
            tick_value=0.01,
            point=0.01,
            tick_size=0.01,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
        )
        self.assertAlmostEqual(lot, 100.0)


class FlipLoopTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tempdir.name, "state.json")
        self.settings = make_settings(self.path)
        self.settings.validate(require_credentials=False)
        self.logger = make_logger()
        self.sim = SimulatedMT5Client(
            self.settings, self.logger, start_index=225
        )
        self.bot = FlipperBot(
            self.settings,
            self.sim,
            StateStore(self.path),
            self.logger,
            mode="simulate",
        )

    def tearDown(self):
        self.bot.shutdown()
        self.tempdir.cleanup()

    def _positions(self):
        return [
            position
            for position in self.sim.positions
            if position.magic in self.bot.bot_magics
        ]

    def _run_with(self, **overrides) -> dict:
        settings = replace(self.settings, **overrides)
        settings.validate(require_credentials=False)
        bot = FlipperBot(
            settings,
            self.sim,
            StateStore(self.path),
            self.logger,
            mode="simulate",
        )
        try:
            return bot.run_once()
        finally:
            bot.shutdown()

    def test_idle_opens_one_market_trade(self):
        self.sim.book_bias = 0.8
        self.bot.run_once()
        positions = self._positions()
        self.assertEqual(len(positions), 1)
        position = positions[0]
        self.assertEqual(position.comment, "FLIP")
        self.assertEqual(position.side, "BUY")
        self.assertAlmostEqual(
            abs(position.price_open - position.sl), 1.0
        )
        self.assertEqual(self.sim.orders, [])

    def test_stop_loss_reenters_only_when_filters_align(self):
        self.sim.book_bias = 0.8
        self.bot.run_once()
        position = self._positions()[0]
        side = position.side

        next_index = self.sim.index + 1
        if side == "BUY":
            crash = position.sl - 50.0
            self.sim.candles[next_index] = replace(
                self.sim.candles[next_index],
                open=position.sl + 5.0,
                high=position.sl + 10.0,
                low=crash - 10.0,
                close=crash,
            )
        else:
            spike = position.sl + 50.0
            self.sim.candles[next_index] = replace(
                self.sim.candles[next_index],
                open=position.sl - 5.0,
                low=position.sl - 10.0,
                high=spike + 10.0,
                close=spike,
            )
        self.sim.advance()
        self.assertEqual(self._positions(), [])
        # let the crash candle close so the M1 trend flips down
        self.sim.advance()

        self.sim.book_bias = -0.8
        # This test covers the re-entry plumbing, not the structure veto:
        # the synthetic crash leaves price in a discount, where the SMC gate
        # (correctly) refuses to sell.  Turn that gate off for the plumbing
        # assertion; a dedicated test covers the veto itself.
        self.bot.settings = replace(self.bot.settings, flip_smc_veto=False)
        # the OFI average needs a couple of samples to flip sign
        self.bot.run_once()
        self.bot.run_once()
        positions = self._positions()
        self.assertEqual(len(positions), 1)
        self.assertNotEqual(positions[0].side, side)
        self.assertEqual(positions[0].comment, "FLIP")

    def test_idle_waits_when_atr_is_below_threshold(self):
        self.sim.book_bias = 0.8
        state = self._run_with(atr_min_points=1_000_000.0)
        self.assertEqual(self._positions(), [])
        waits = [
            action
            for action in state["actions"]
            if action["action"] == "flip_wait"
        ]
        self.assertTrue(waits)
        self.assertEqual(waits[-1]["reason"], "atr_below_threshold")

    def test_idle_waits_when_ofi_is_below_threshold(self):
        self.sim.book_bias = 0.0
        state = self._run_with()
        self.assertEqual(self._positions(), [])
        waits = [
            action
            for action in state["actions"]
            if action["action"] == "flip_wait"
        ]
        self.assertTrue(waits)
        self.assertEqual(waits[-1]["reason"], "ofi_below_threshold")

    def test_idle_waits_when_m1_trend_disagrees(self):
        self.sim.book_bias = 0.8
        index = self.sim.index - 1
        candle = self.sim.candles[index]
        self.sim.candles[index] = replace(
            candle,
            open=candle.close + 10.0,
            close=candle.close,
            high=candle.high + 10.0,
        )
        state = self._run_with()
        self.assertEqual(self._positions(), [])
        waits = [
            action
            for action in state["actions"]
            if action["action"] == "flip_wait"
        ]
        self.assertTrue(waits)
        self.assertEqual(waits[-1]["reason"], "trend_not_aligned")

    def test_stop_distance_scales_with_atr(self):
        settings = replace(self.settings, flip_atr_stop_mult=1.5)
        bot = FlipperBot(
            settings,
            self.sim,
            StateStore(self.path),
            self.logger,
            mode="simulate",
        )
        try:
            gold = self.sim.get_symbol_info("GOLD")
            self.assertAlmostEqual(bot._trailing_distance(gold, 200.0), 3.0)
            self.assertAlmostEqual(bot._trailing_distance(gold, 10.0), 1.0)
        finally:
            bot.shutdown()

    def test_cooldown_blocks_reentry_after_stop(self):
        settings = replace(
            self.settings, flip_stop_cooldown_seconds=300.0
        )
        bot = FlipperBot(
            settings,
            self.sim,
            StateStore(self.path),
            self.logger,
            mode="simulate",
        )
        try:
            bot._last_stop["GOLD"] = time.time()
            self.sim.book_bias = 0.8
            state = bot.run_once()
        finally:
            bot.shutdown()
        self.assertEqual(self._positions(), [])
        waits = [
            action
            for action in state["actions"]
            if action["action"] == "flip_wait"
        ]
        self.assertTrue(waits)
        self.assertEqual(waits[-1]["reason"], "cooldown_after_stop")

    def test_ai_reversal_exit_needs_conviction_and_loss(self):
        # Entropy is too high: the model is guessing.
        self.assertFalse(
            self.bot._ai_reversal_exit(
                "BUY", 0.10, 0.95, True, -2.0, 120.0, 30.0
            )
        )
        # Probability is not beyond the exit threshold.
        self.assertFalse(
            self.bot._ai_reversal_exit(
                "BUY", 0.40, 0.50, True, -2.0, 120.0, 30.0
            )
        )
        # Losing, strong, and old enough, but the structure is still up.
        self.assertFalse(
            self.bot._ai_reversal_exit(
                "BUY",
                0.10,
                0.50,
                True,
                -2.0,
                120.0,
                30.0,
                {"m1": {"trend": "UP", "choch": 1}},
            )
        )
        # Structure confirms the reversal.
        self.assertTrue(
            self.bot._ai_reversal_exit(
                "BUY",
                0.10,
                0.50,
                True,
                -2.0,
                120.0,
                30.0,
                {"m1": {"trend": "DOWN", "choch": -1}},
            )
        )
        # A winner is never cut by the model.
        self.assertFalse(
            self.bot._ai_reversal_exit(
                "BUY", 0.10, 0.50, True, 1.0, 120.0, 30.0
            )
        )
        # Too young: the old rule cut trades after one second.
        self.assertFalse(
            self.bot._ai_reversal_exit(
                "SELL", 0.90, 0.50, True, -2.0, 5.0, 30.0
            )
        )
        # Too small: -0.57 is noise, not a reversal.
        self.assertFalse(
            self.bot._ai_reversal_exit(
                "SELL", 0.90, 0.50, True, -0.57, 120.0, 30.0
            )
        )
        # Not persistent: a one-tick flip is ignored.
        self.assertFalse(
            self.bot._ai_reversal_exit(
                "SELL", 0.90, 0.50, True, -2.0, 120.0, 2.0
            )
        )
        # A short is not invalidated while M1 is still bearish.
        self.assertFalse(
            self.bot._ai_reversal_exit(
                "SELL",
                0.90,
                0.50,
                True,
                -2.0,
                120.0,
                30.0,
                {"m1": {"trend": "DOWN", "choch": -1}},
            )
        )
        # Full confirmation for a short.
        self.assertTrue(
            self.bot._ai_reversal_exit(
                "SELL",
                0.90,
                0.50,
                True,
                -2.0,
                120.0,
                30.0,
                {"m1": {"trend": "UP", "choch": 1}},
            )
        )

    def test_broker_stop_records_growth(self):
        settings = replace(
            self.settings,
            flip_basket_tp_usd=1_000_000.0,
            flip_basket_tp_min_usd=0.0,
            flip_basket_sl_usd=1_000_000.0,
        )
        bot = FlipperBot(
            settings,
            self.sim,
            StateStore(self.path),
            self.logger,
            mode="simulate",
        )
        try:
            self.sim.book_bias = 0.8
            for _ in range(4):
                bot.run_once()
                self.sim.advance()
            self.assertTrue(self.sim.positions)
            self.sim.positions.clear()
            state = bot.run_once()
            actions = state["actions"]
            self.assertTrue(
                any(action["action"] == "stop" for action in actions)
            )
            self.assertTrue(
                any(action["action"] == "growth" for action in actions)
            )
            self.assertGreaterEqual(
                bot.growth.snapshot(1000.0)["cycles"], 1
            )
        finally:
            bot.shutdown()

    def test_pyramid_adds_while_price_advances(self):
        settings = replace(
            self.settings,
            flip_basket_tp_usd=1_000_000.0,
            flip_basket_tp_min_usd=0.0,
            flip_basket_sl_usd=1_000_000.0,
            max_total_volume=100.0,
            max_global_volume=100.0,
        )
        bot = FlipperBot(
            settings,
            self.sim,
            StateStore(self.path),
            self.logger,
            mode="simulate",
        )
        try:
            self.sim.book_bias = 0.8
            bot.run_once()
            self.assertEqual(len(self._positions()), 1)
            # next candle runs in favour, enough to clear the 0.25 ATR step
            next_index = self.sim.index + 1
            candle = self.sim.candles[next_index]
            self.sim.candles[next_index] = replace(
                candle,
                open=candle.open,
                high=candle.high + 100.0,
                close=candle.close + 60.0,
            )
            self.sim.advance()
            state = bot.run_once()
            # the simulator's 1.0 minimum lot needs more margin than the
            # demo account holds, so the add is attempted and skipped.
            adds = [
                action
                for action in state["actions"]
                if action.get("action") == "flip_skip"
                and action.get("side") == "BUY"
            ]
            self.assertTrue(adds)
            self.assertIn("margin", adds[-1]["reason"])
        finally:
            bot.shutdown()

    def test_basket_close_flattens_everything(self):
        self.sim.book_bias = 0.8
        self.bot.run_once()
        positions = self.sim.get_positions()
        self.assertEqual(len(positions), 1)
        basket = self.bot.baskets.build_baskets(positions)[0]
        info = self.sim.get_symbol_info("GOLD")
        actions: list[dict] = []
        self.bot._close_flip_basket(
            "GOLD", basket, info, actions, "basket_tp", 10.0
        )
        self.assertEqual(self.sim.get_positions(), [])
        self.assertIn("GOLD", self.bot._cycle_time)
        self.assertTrue(
            any(a.get("action") == "basket_close" for a in actions)
        )

    def test_trailing_distance_uses_gold_points(self):
        gold = self.sim.get_symbol_info("GOLD")
        self.assertAlmostEqual(self.bot._trailing_distance(gold), 1.0)

    def test_trailing_stop_ratchets_down_for_a_short(self):
        manager = self.bot.baskets
        position = Position(
            ticket=1,
            symbol="GOLD",
            side="SELL",
            volume=0.01,
            price_open=100.0,
            price_current=90.0,
            sl=105.0,
        )
        basket = manager.build_baskets([position])[0]
        tick = Tick(bid=89.98, ask=90.02)
        stop = manager.trailing_stop(basket, tick, 1.0, current_sl=105.0)
        self.assertAlmostEqual(stop, 91.02, places=2)
        self.assertLess(stop, 105.0)
        self.assertGreater(stop, tick.ask)

    def test_trailing_stop_ratchets_up_for_a_long(self):
        manager = self.bot.baskets
        position = Position(
            ticket=2,
            symbol="GOLD",
            side="BUY",
            volume=0.01,
            price_open=100.0,
            price_current=110.0,
            sl=95.0,
        )
        basket = manager.build_baskets([position])[0]
        tick = Tick(bid=109.98, ask=110.02)
        stop = manager.trailing_stop(basket, tick, 1.0, current_sl=95.0)
        self.assertAlmostEqual(stop, 108.98, places=2)
        self.assertGreater(stop, 95.0)
        self.assertLess(stop, tick.bid)



class ChochTests(unittest.TestCase):
    def make_bot(self):
        class FakeBot:
            _m1_trend = FlipperBot._m1_trend
            _smc_entry_veto = FlipperBot._smc_entry_veto

            def __init__(self, settings):
                self.settings = settings

        return FakeBot(make_settings(":memory:"))

    def candle(self, open_, high, low, close):
        from types import SimpleNamespace
        return SimpleNamespace(
            open=open_, high=high, low=low, close=close
        )

    def bullish_break(self):
        bars = []
        for index in range(22):
            base = 105.0 - index * 0.25
            bars.append(
                self.candle(base, base + 0.4, base - 0.4, base - 0.15)
            )
        bars[20] = self.candle(100.0, 101.8, 99.6, 100.2)
        bars[21] = self.candle(100.2, 100.6, 99.2, 99.6)
        bars.append(self.candle(99.8, 103.6, 99.7, 103.4))
        bars.append(self.candle(103.4, 103.8, 103.2, 103.5))
        return bars

    def test_detects_bullish_choch(self):
        bot = self.make_bot()
        structure = FlipperBot._detect_choch(bot, self.bullish_break())
        self.assertIsNotNone(structure)
        self.assertEqual(structure["direction"], "BUY")
        self.assertGreater(structure["body_atr"], 0.6)
        self.assertGreaterEqual(structure["close_pos"], 0.65)

    def test_rejects_small_body(self):
        bot = self.make_bot()
        bars = self.bullish_break()
        bars[-2] = self.candle(99.8, 100.0, 99.7, 99.9)
        self.assertIsNone(FlipperBot._detect_choch(bot, bars))

    def test_counter_trend_choch_scales_risk(self):
        bot = self.make_bot()
        structure = FlipperBot._detect_choch(bot, self.bullish_break())
        htf = [
            self.candle(100.0, 100.2, 99.8, 100.1),
            self.candle(100.1, 103.5, 100.0, 103.2),
        ]
        htf2 = [
            self.candle(104.0, 104.2, 103.8, 103.9),
            self.candle(103.9, 104.0, 102.5, 102.7),
        ]
        direction, reason, risk_mult, distance = FlipperBot._choch_entry(
            bot, structure, htf, htf2, 0.20, True
        )
        self.assertEqual(direction, "BUY")
        self.assertEqual(reason, "choch_break")
        self.assertAlmostEqual(risk_mult, 0.25)
        self.assertGreater(distance, 0.0)

    def test_m5_conflict_blocks_entry(self):
        bot = self.make_bot()
        structure = FlipperBot._detect_choch(bot, self.bullish_break())
        htf = [
            self.candle(104.0, 104.2, 103.8, 103.9),
            self.candle(103.9, 104.0, 102.5, 102.7),
        ]
        direction, reason, _, _ = FlipperBot._choch_entry(
            bot, structure, htf, [], 0.9, True
        )
        self.assertIsNone(direction)
        self.assertEqual(reason, "choch_m5_conflict")
    def test_h1_opposition_blocks_choch_entry(self):
        settings = replace(
            make_settings(":memory:"),
            flip_h1_filter=True,
            flip_h1_veto=True,
        )

        class FakeBot:
            _m1_trend = FlipperBot._m1_trend
            _smc_entry_veto = FlipperBot._smc_entry_veto
            _timeframe_risk_multiplier = (
                FlipperBot._timeframe_risk_multiplier
            )

            def __init__(self, bot_settings):
                self.settings = bot_settings

        bot = FakeBot(settings)
        structure = FlipperBot._detect_choch(
            bot, self.bullish_break()
        )
        htf = [
            self.candle(100.0, 100.2, 99.8, 100.1),
            self.candle(100.1, 103.5, 100.0, 103.2),
        ]
        htf2 = [
            self.candle(100.0, 100.3, 99.8, 100.1),
            self.candle(100.1, 103.4, 100.0, 103.1),
        ]
        market = {
            "m1": {"trend": "UP", "choch": 1, "sweep": 0},
            "m5": {"trend": "UP"},
            "m15": {"trend": "UP"},
            "h1": {"trend": "DOWN"},
            "trend": "UP",
            "alignment": True,
        }
        direction, reason, _, _ = FlipperBot._choch_entry(
            bot, structure, htf, htf2, 0.60, True, market
        )
        self.assertIsNone(direction)
        self.assertEqual(reason, "choch_h1_conflict")

        market["h1"] = {"trend": "UP"}
        direction, reason, _, _ = FlipperBot._choch_entry(
            bot, structure, htf, htf2, 0.60, True, market
        )
        self.assertEqual(direction, "BUY")
        self.assertEqual(reason, "choch_break")



class DirectionSymmetryTests(unittest.TestCase):
    """A flip entry must work identically in both directions."""

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tempdir.name, "state.json")
        self.settings = make_settings(self.path)
        self.settings.validate(require_credentials=False)
        self.sim = SimulatedMT5Client(
            self.settings, make_logger(), start_index=225
        )
        self.bot = FlipperBot(
            self.settings,
            self.sim,
            StateStore(self.path),
            make_logger(),
            mode="simulate",
        )

    def tearDown(self):
        self.bot.shutdown()
        self.tempdir.cleanup()

    def open_side(self, direction):
        tick = self.sim.get_tick("GOLD")
        info = self.sim.get_symbol_info("GOLD")
        account = self.sim.get_account()
        actions: list[dict] = []
        self.bot._open_flip_position(
            "GOLD",
            direction,
            tick,
            info,
            account,
            [],
            actions,
            distance=2.0,
            risk_percent=0.01,
        )
        self.assertTrue(actions)
        self.assertTrue(
            any(a.get("action") == "open" for a in actions), actions
        )
        return tick, self.sim.positions[-1]

    def test_buy_enters_at_ask_with_stop_below(self):
        tick, position = self.open_side("BUY")
        self.assertEqual(position.side, "BUY")
        self.assertAlmostEqual(position.price_open, tick.ask, places=2)
        self.assertAlmostEqual(position.sl, tick.ask - 2.0, places=2)
        self.assertLess(position.sl, position.price_open)

    def test_sell_enters_at_bid_with_stop_above(self):
        tick, position = self.open_side("SELL")
        self.assertEqual(position.side, "SELL")
        self.assertAlmostEqual(position.price_open, tick.bid, places=2)
        self.assertAlmostEqual(position.sl, tick.bid + 2.0, places=2)
        self.assertGreater(position.sl, position.price_open)

    def test_place_carries_the_stop_for_both_sides(self):
        info = self.sim.get_symbol_info("GOLD")
        tick = self.sim.get_tick("GOLD")
        for side, stop in (
            ("BUY", round(tick.bid - 5.0, info.digits)),
            ("SELL", round(tick.ask + 5.0, info.digits)),
        ):
            actions: list[dict] = []
            self.bot._place(
                "GOLD",
                side,
                0.01,
                0.0,
                "sym",
                actions,
                sl=stop,
            )
            self.assertEqual(self.sim.positions[-1].side, side)
            self.assertAlmostEqual(
                self.sim.positions[-1].sl, stop, places=2
            )


class BasketTrailTests(unittest.TestCase):
    class Probe:
        _basket_trail = FlipperBot._basket_trail
        _update_basket_tp = FlipperBot._update_basket_tp

        def __init__(self, settings):
            self.settings = settings
            self._basket_peak = {}

    def make_probe(self, **overrides):
        base = {
            "flip_trail_enabled": True,
            "flip_trail_arm_usd": 2.0,
            "flip_trail_giveback_usd": 2.5,
            "flip_trail_giveback_frac": 0.35,
        }
        base.update(overrides)
        settings = replace(Settings(), **base)
        return self.Probe(settings)

    def test_hard_tp_is_disabled_by_default(self):
        settings = Settings()
        self.assertEqual(settings.flip_basket_tp_usd, 0.0)
        settings.validate(require_credentials=False)

    def test_trail_does_not_arm_below_arm_threshold(self):
        probe = self.make_probe()
        basket = SimpleNamespace(direction="BUY")
        trail = probe._basket_trail("GOLD", basket, 1.0)
        self.assertFalse(trail["armed"])
        self.assertEqual(trail["peak"], 1.0)

    def test_trail_arms_and_ratchets_the_peak(self):
        probe = self.make_probe()
        basket = SimpleNamespace(direction="BUY")
        first = probe._basket_trail("GOLD", basket, 3.0)
        self.assertTrue(first["armed"])
        self.assertAlmostEqual(first["floor"], 0.5)
        pulled_back = probe._basket_trail("GOLD", basket, 1.0)
        self.assertEqual(pulled_back["peak"], 3.0)
        self.assertAlmostEqual(pulled_back["floor"], 0.5)
        self.assertTrue(pulled_back["armed"])

    def test_armed_trail_never_floors_below_breakeven(self):
        probe = self.make_probe()
        trail = probe._basket_trail(
            "GOLD", SimpleNamespace(direction="BUY"), 2.0
        )
        self.assertTrue(trail["armed"])
        self.assertEqual(trail["floor"], 0.0)

    def test_giveback_scales_with_the_peak(self):
        probe = self.make_probe()
        basket = SimpleNamespace(direction="BUY")
        trail = probe._basket_trail("GOLD", basket, 20.0)
        self.assertAlmostEqual(trail["giveback"], 7.0)
        self.assertAlmostEqual(trail["floor"], 13.0)

    def test_default_giveback_protects_most_of_the_peak(self):
        # Live case: peak 6.24 with the old 2.5 floor exited at 3.48.
        # The default shape must bank clearly more than half the peak.
        probe = self.Probe(Settings())
        trail = probe._basket_trail(
            "GOLD", SimpleNamespace(direction="BUY"), 6.24
        )
        self.assertTrue(trail["armed"])
        self.assertGreater(trail["floor"], 4.0)
        self.assertAlmostEqual(trail["giveback"], 1.87, places=2)

    def test_arm_scales_with_open_risk(self):
        probe = self.make_probe(flip_trail_arm_r=0.25)
        basket = SimpleNamespace(direction="BUY")
        early = probe._basket_trail("GOLD", basket, 4.0, risk_usd=20.0)
        self.assertFalse(early["armed"])
        self.assertAlmostEqual(early["arm_usd"], 5.0)
        armed = probe._basket_trail("GOLD", basket, 6.0, risk_usd=20.0)
        self.assertTrue(armed["armed"])

    def test_small_basket_keeps_the_flat_dollar_floor(self):
        probe = self.make_probe(flip_trail_arm_r=0.25)
        trail = probe._basket_trail(
            "GOLD", SimpleNamespace(direction="BUY"), 2.5, risk_usd=4.0
        )
        self.assertAlmostEqual(trail["arm_usd"], 2.0)
        self.assertTrue(trail["armed"])

    def test_direction_flip_resets_the_peak(self):
        probe = self.make_probe()
        probe._basket_trail("GOLD", SimpleNamespace(direction="BUY"), 9.0)
        trail = probe._basket_trail(
            "GOLD", SimpleNamespace(direction="SELL"), -4.0
        )
        self.assertEqual(trail["direction"], "SELL")
        self.assertEqual(trail["peak"], -4.0)
        self.assertFalse(trail["armed"])

    def test_trail_disabled_never_arms(self):
        probe = self.make_probe(flip_trail_enabled=False)
        trail = probe._basket_trail(
            "GOLD", SimpleNamespace(direction="BUY"), 15.0
        )
        self.assertFalse(trail["armed"])

    def test_broker_tp_suppressed_while_trailing(self):
        probe = self.make_probe()
        result = probe._update_basket_tp(
            "GOLD", None, 1.0, None, None, []
        )
        self.assertEqual(result, 0.0)

    def test_state_publishes_trail_and_zero_tp(self):
        tempdir = tempfile.TemporaryDirectory()
        path = os.path.join(tempdir.name, "state.json")
        settings = replace(make_settings(path), flip_trail_enabled=True)
        settings.validate(require_credentials=False)
        sim = SimulatedMT5Client(settings, make_logger(), start_index=211)
        bot = FlipperBot(
            settings, sim, StateStore(path), make_logger(), mode="simulate"
        )
        try:
            sim.book_bias = 0.8
            for _ in range(4):
                bot.run_once()
                sim.advance()
            flip = bot.run_once()["symbols"]["GOLD"]["flip"]
            self.assertEqual(flip["tp_usd"], 0.0)
            self.assertTrue(flip["trail"]["enabled"])
            self.assertIn("floor", flip["trail"])
            self.assertIn("peak", flip["trail"])
        finally:
            bot.shutdown()
            tempdir.cleanup()


class SmcVetoTests(unittest.TestCase):
    """Structure gate: never buy into supply or sell into demand."""

    class FakeBot:
        _smc_entry_veto = FlipperBot._smc_entry_veto

        def __init__(self, settings):
            self.settings = settings

    def make_bot(self, **overrides):
        settings = make_settings(":memory:")
        settings.validate(require_credentials=False)
        if overrides:
            settings = replace(settings, **overrides)
        return self.FakeBot(settings)

    def market(self, score=0.0, bear_ob=None, bull_ob=None):
        smc = {
            "confluence": {"score": score, "bias": None},
            "order_blocks": {"bear": bear_ob, "bull": bull_ob},
        }
        frame = {"trend": "UP", "smc": smc}
        return {
            "trend": "UP",
            "alignment": True,
            "m1": frame,
            "m5": frame,
            "m15": frame,
            "h1": frame,
        }

    def test_neutral_structure_is_not_vetoed(self):
        bot = self.make_bot()
        self.assertIsNone(bot._smc_entry_veto("BUY", self.market()))
        self.assertIsNone(bot._smc_entry_veto("SELL", self.market()))

    def test_confluence_against_trade_is_vetoed(self):
        bot = self.make_bot()
        bearish = self.market(score=-2.0)
        self.assertEqual(
            bot._smc_entry_veto("BUY", bearish),
            "smc_confluence_conflict",
        )
        bullish = self.market(score=2.0)
        self.assertEqual(
            bot._smc_entry_veto("SELL", bullish),
            "smc_confluence_conflict",
        )
        # same structure, trade that agrees, stays allowed
        self.assertIsNone(bot._smc_entry_veto("SELL", bearish))
        self.assertIsNone(bot._smc_entry_veto("BUY", bullish))

    def test_overhead_order_block_blocks_buy(self):
        bot = self.make_bot()
        bear_ob = {"side": "bear", "dist_atr": 0.6, "mitigated": False}
        market = self.market(bear_ob=bear_ob)
        self.assertEqual(
            bot._smc_entry_veto("BUY", market),
            "smc_order_block_overhead",
        )
        # the mirror trade into a bull block below price is the same trap
        bull_ob = {"side": "bull", "dist_atr": 0.6, "mitigated": False}
        self.assertEqual(
            bot._smc_entry_veto("SELL", self.market(bull_ob=bull_ob)),
            "smc_order_block_overhead",
        )

    def test_far_or_mitigated_blocks_do_not_block(self):
        bot = self.make_bot()
        far = {"side": "bear", "dist_atr": 3.0, "mitigated": False}
        spent = {"side": "bear", "dist_atr": 0.6, "mitigated": True}
        self.assertIsNone(
            bot._smc_entry_veto("BUY", self.market(bear_ob=far))
        )
        self.assertIsNone(
            bot._smc_entry_veto("BUY", self.market(bear_ob=spent))
        )

    def test_switch_disables_the_gate(self):
        bot = self.make_bot(flip_smc_veto=False)
        bearish = self.market(score=-3.0)
        self.assertIsNone(bot._smc_entry_veto("BUY", bearish))


class ChochStopTests(unittest.TestCase):
    """The CHoCH stop is capped to the structure stop, not the bar range."""

    _m1_trend = FlipperBot._m1_trend
    _smc_entry_veto = FlipperBot._smc_entry_veto

    def setUp(self):
        self.settings = make_settings(":memory:")
        self.settings.validate(require_credentials=False)

    def candle(self, open_, high, low, close):
        return SimpleNamespace(
            open=open_, high=high, low=low, close=close
        )

    def test_wide_trigger_bar_does_not_widen_the_stop(self):
        self.settings = replace(
            self.settings,
            flip_choch_stop_atr=1.2,
            flip_stop_atr_floor=0.6,
        )
        structure = {
            "direction": "BUY",
            "atr": 2.0,
            "range": 6.0,
            "body_atr": 1.0,
            "close_pos": 0.9,
            "sweep": 0,
        }
        htf = [
            self.candle(100.0, 100.2, 99.8, 100.0),
            self.candle(100.0, 102.4, 99.9, 102.2),
        ]
        market = {
            "m1": {"trend": "UP", "choch": 1, "sweep": 0},
            "m5": {"trend": "UP"},
            "m15": {"trend": "UP"},
            "h1": {"trend": "UP"},
            "trend": "UP",
            "alignment": True,
        }
        direction, reason, _, distance = FlipperBot._choch_entry(
            self, structure, htf, htf, 0.6, True, market
        )
        self.assertEqual(direction, "BUY")
        self.assertEqual(reason, "choch_break")
        # 1.1 x 6.0 would be 6.6; the structure cap is 1.2 x ATR = 2.4
        self.assertAlmostEqual(distance, 2.4)
        self.assertLessEqual(distance, 1.2 * 2.0 + 1e-9)

    def test_narrow_bar_keeps_at_least_the_floor(self):
        self.settings = replace(
            self.settings,
            flip_choch_stop_atr=1.2,
            flip_stop_atr_floor=0.6,
        )
        structure = {
            "direction": "BUY",
            "atr": 4.0,
            "range": 0.4,
            "body_atr": 1.0,
            "close_pos": 0.9,
            "sweep": 0,
        }
        htf = [
            self.candle(100.0, 100.2, 99.8, 100.0),
            self.candle(100.0, 102.4, 99.9, 102.2),
        ]
        market = {
            "trend": "UP",
            "m1": {"trend": "UP"},
            "m5": {"trend": "UP"},
        }
        _, _, _, distance = FlipperBot._choch_entry(
            self, structure, htf, htf, 0.6, True, market
        )
        self.assertAlmostEqual(distance, 0.6 * 4.0)


class BasketRiskTests(unittest.TestCase):
    """Cash risk accounting used by the per-basket risk cap."""

    class FakeBot:
        _price_value_per_lot = FlipperBot._price_value_per_lot
        _volume_risk_usd = FlipperBot._volume_risk_usd
        _basket_risk_usd = FlipperBot._basket_risk_usd

        def __init__(self):
            self.settings = make_settings(":memory:")

    def setUp(self):
        self.bot = self.FakeBot()
        self.info = SimpleNamespace(
            trade_tick_value=1.0,
            trade_tick_size=0.01,
            contract_size=100.0,
            point=0.01,
        )

    def basket(self, volumes):
        positions = tuple(
            SimpleNamespace(volume=volume) for volume in volumes
        )
        return Basket(
            symbol="GOLD",
            direction="BUY",
            positions=positions,
            volume=sum(volumes),
            avg_entry=100.0,
            last_entry=100.0,
            tp=None,
            profit=0.0,
            opened_at=0,
        )

    def test_price_value_for_gold(self):
        # 1.00 tick value every 0.01 price move = $100 per price unit / lot
        self.assertAlmostEqual(
            self.bot._price_value_per_lot(self.info), 100.0
        )

    def test_leg_risk_matches_broker_maths(self):
        # gold 0.01 lot = $0.01 per point = $1 per price unit
        self.assertAlmostEqual(
            self.bot._volume_risk_usd(0.01, self.info, 2.0), 2.0
        )

    def test_basket_risk_sums_every_leg(self):
        basket = self.basket([0.01, 0.01, 0.02])
        self.assertAlmostEqual(
            self.bot._basket_risk_usd(basket, self.info, 2.0), 8.0
        )


class TradeJournalTests(unittest.TestCase):
    """Closed baskets must leave an audit trail in the state file."""

    def test_close_writes_side_entry_and_reason(self):
        tempdir = tempfile.TemporaryDirectory()
        path = os.path.join(tempdir.name, "state.json")
        settings = make_settings(path)
        settings.validate(require_credentials=False)
        logger = make_logger()
        sim = SimulatedMT5Client(settings, logger, start_index=225)
        bot = FlipperBot(
            settings, sim, StateStore(path), logger, mode="simulate"
        )
        try:
            sim.book_bias = 0.8
            bot.run_once()
            positions = sim.get_positions()
            basket = bot.baskets.build_baskets(positions)[0]
            info = sim.get_symbol_info("GOLD")
            actions: list[dict] = []
            bot._close_flip_basket(
                "GOLD", basket, info, actions, "basket_trail", 4.25
            )
            state = bot.run_once()
        finally:
            bot.shutdown()
            tempdir.cleanup()
        journal = state["trade_journal"]
        self.assertTrue(journal)
        closes = [
            entry for entry in journal if entry["reason"] == "basket_trail"
        ]
        self.assertTrue(closes)
        entry = closes[-1]
        self.assertEqual(entry["side"], basket.direction)
        self.assertAlmostEqual(entry["profit"], 4.25)
        self.assertEqual(entry["levels"], len(basket.positions))
        self.assertGreater(entry["entry"], 0)


class ExternalAdoptionTests(unittest.TestCase):
    """A manual trade on the bot symbol is carried, not ignored."""

    def _bot_magics(self, settings):
        return BasketManager(settings).bot_magics()

    def test_foreign_magic_is_marked_external(self):
        settings = make_settings("state.json")
        manager = BasketManager(settings)
        magics = manager.bot_magics()
        manual = Position(
            ticket=1,
            symbol="GOLD",
            side="BUY",
            volume=0.01,
            price_open=3787.0,
            magic=0,
        )
        own = Position(
            ticket=2,
            symbol="GOLD",
            side="BUY",
            volume=0.02,
            price_open=3785.0,
            magic=manager.magic_for("GOLD", 0),
        )
        baskets = manager.build_baskets([manual, own], known_magics=magics)
        external = [b for b in baskets if b.external]
        self.assertEqual(len(external), 1)
        self.assertEqual(external[0].name, "EXT")
        self.assertEqual(external[0].volume, 0.01)
        internal = [b for b in baskets if not b.external]
        self.assertEqual(len(internal), 1)
        self.assertEqual(internal[0].name, "B1")

    def test_managed_positions_take_only_configured_symbols(self):
        settings = make_settings("state.json")
        probe = SimpleNamespace(
            settings=settings,
            bot_magics=self._bot_magics(settings),
        )
        probe._flip_managed_positions = types.MethodType(
            FlipperBot._flip_managed_positions, probe
        )
        manual = Position(
            ticket=3,
            symbol="GOLD",
            side="SELL",
            volume=0.01,
            magic=0,
        )
        other = Position(
            ticket=4,
            symbol="EURUSD",
            side="BUY",
            volume=0.5,
            magic=0,
        )
        managed = probe._flip_managed_positions([manual, other])
        self.assertEqual([p.ticket for p in managed], [3])

    def test_manual_position_never_gets_a_stop(self):
        tempdir = tempfile.TemporaryDirectory()
        path = os.path.join(tempdir.name, "state.json")
        settings = make_settings(path)
        settings.validate(require_credentials=False)
        logger = make_logger()
        sim = SimulatedMT5Client(settings, logger, start_index=225)
        manual = Position(
            ticket=4242,
            symbol="GOLD",
            side="BUY",
            volume=0.01,
            price_open=sim.candles[sim.index].close,
            price_current=sim.candles[sim.index].close,
            magic=0,
            comment="manual",
            time=int(time.time()),
        )
        sim.positions.append(manual)
        bot = FlipperBot(
            settings, sim, StateStore(path), logger, mode="simulate"
        )
        try:
            sim.book_bias = 0.8
            state = bot.run_once()
            manual_now = next(
                p for p in sim.get_positions() if p.ticket == 4242
            )
            self.assertEqual(manual_now.sl, 0.0)
            self.assertEqual(manual_now.tp, 0.0)
            ext = [
                b
                for b in state["baskets"]
                if b.get("name") == "EXT"
            ]
            self.assertTrue(ext)
            self.assertTrue(ext[0]["external"])
        finally:
            bot.shutdown()
            tempdir.cleanup()

    def test_adoption_can_be_disabled(self):
        settings = replace(
            make_settings("state.json"), flip_adopt_external=False
        )
        probe = SimpleNamespace(
            settings=settings,
            bot_magics=self._bot_magics(settings),
        )
        probe._flip_managed_positions = types.MethodType(
            FlipperBot._flip_managed_positions, probe
        )
        manual = Position(
            ticket=5,
            symbol="GOLD",
            side="BUY",
            volume=0.01,
            magic=0,
        )
        self.assertEqual(probe._flip_managed_positions([manual]), [])


class StructureDirectionTests(unittest.TestCase):
    """With the structure filter on, analysed M5 owns the direction."""

    _m1_trend = FlipperBot._m1_trend
    _smc_entry_veto = FlipperBot._smc_entry_veto
    _smart_direction = FlipperBot._smart_direction

    def setUp(self):
        self.settings = make_settings(":memory:")
        self.settings.validate(require_credentials=False)
        self.settings = replace(
            self.settings,
            flip_structure_filter=True,
            flip_range_guard=False,
            flip_h1_filter=False,
            flip_require_htf2=False,
            flip_smc_veto=False,
        )
        self.tick = Tick(bid=100.4, ask=100.6)
        self.raw = {
            "atr_points": 100.0,
            "atr": 1.0,
            "micro_price": 100.5,
            "mid": 100.4,
            "ofi": 0.5,
        }

    def candle(self, open_, close):
        return SimpleNamespace(
            open=open_, high=max(open_, close) + 0.2,
            low=min(open_, close) - 0.2, close=close
        )

    def htf(self):
        # last closed candle is green: the one-candle view says BUY
        return [self.candle(100.0, 100.3), self.candle(100.3, 100.8)]

    def market(self, m5_trend):
        return {
            "trend": m5_trend,
            "alignment": True,
            "m1": {"trend": m5_trend},
            "m5": {"trend": m5_trend},
            "m15": {"trend": m5_trend},
            "h1": {"trend": m5_trend},
        }

    def test_structural_down_trend_blocks_a_green_candle_buy(self):
        direction, reason = self._smart_direction_call(self.market("DOWN"))
        self.assertIsNone(direction)
        self.assertEqual(reason, "trend_not_aligned")

    def test_structural_up_trend_allows_the_buy(self):
        direction, reason = self._smart_direction_call(self.market("UP"))
        self.assertEqual(direction, "BUY")
        self.assertEqual(reason, "ok")

    def test_filter_off_falls_back_to_the_last_candle(self):
        self.settings = replace(
            self.settings, flip_structure_filter=False
        )
        direction, reason = self._smart_direction_call(self.market("DOWN"))
        self.assertEqual(direction, "BUY")
        self.assertEqual(reason, "ok")

    def _smart_direction_call(self, market):
        return self._smart_direction(
            self.raw,
            self.tick,
            self.htf(),
            self.htf(),
            0.5,
            0.5,
            0.0,
            False,
            None,
            market,
            None,
        )



class ChochEntropyTests(unittest.TestCase):
    """A CHoCH printed inside chop is a sweep, not a reversal."""

    _m1_trend = FlipperBot._m1_trend
    _smc_entry_veto = FlipperBot._smc_entry_veto
    _choch_entry = FlipperBot._choch_entry

    def setUp(self):
        self.settings = make_settings(":memory:")
        self.settings.validate(require_credentials=False)

    def candle(self, open_, high, low, close):
        return SimpleNamespace(
            open=open_, high=high, low=low, close=close
        )

    def test_chop_regime_blocks_the_trigger(self):
        structure = {
            "direction": "BUY",
            "atr": 2.0,
            "range": 1.0,
            "body_atr": 1.0,
            "close_pos": 0.9,
            "sweep": 0,
        }
        htf = [
            self.candle(100.0, 100.2, 99.8, 100.0),
            self.candle(100.0, 102.4, 99.9, 102.2),
        ]
        market = {
            "trend": "UP",
            "m1": {"trend": "UP"},
            "m5": {"trend": "UP"},
        }
        direction, reason, _, _ = FlipperBot._choch_entry(
            self, structure, htf, htf, 0.6, True, market, None, 0.95
        )
        self.assertIsNone(direction)
        self.assertEqual(reason, "choch_chop")
        direction, reason, _, _ = FlipperBot._choch_entry(
            self, structure, htf, htf, 0.6, True, market, None, 0.70
        )
        self.assertEqual(direction, "BUY")
        self.assertEqual(reason, "choch_break")


if __name__ == "__main__":
    unittest.main()
