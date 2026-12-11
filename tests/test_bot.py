from __future__ import annotations

import json
import logging
import os
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace

from config import Settings
from core.risk_manager import utc_date
from core.simulator import SimulatedMT5Client
from core.state_store import StateStore, default_state
from main import FlipperBot


def make_settings(path: str, dry_run: bool = False) -> Settings:
    return Settings(
        symbols=("BTCUSD",),
        timeframe="M15",
        history_candles=400,
        rsi_period=7,
        atr_period=14,
        base_lot=0.01,
        martingale_mult=1.6,
        max_levels=6,
        grid_step_atr=0.75,
        basket_tp_atr=0.15,
        basket_tp_spread_mult=1.5,
        tp_update_tolerance_points=20.0,
        max_total_volume=0.5,
        max_global_volume=0.5,
        max_baskets_per_symbol=1,
        max_daily_drawdown=30.0,
        magic=20_261_205,
        dry_run=dry_run,
        state_file=path,
        log_file="",
    )


def make_logger() -> logging.Logger:
    logger = logging.getLogger("test.flipper")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    return logger


class BotSimulationTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.state_path = os.path.join(self.tempdir.name, "state.json")
        self.store = StateStore(self.state_path)
        self.logger = make_logger()

    def tearDown(self):
        self.tempdir.cleanup()

    def test_select_signal_prefers_higher_timeframe(self):
        low = SimpleNamespace(direction="BUY", timeframe="M1", rsi=10.0)
        high = SimpleNamespace(direction="SELL", timeframe="H1", rsi=90.0)
        chosen = FlipperBot._select_signal({"M1": low, "H1": high})
        self.assertIs(chosen, high)

    def test_select_signal_ignores_neutral(self):
        neutral = SimpleNamespace(
            direction=None, timeframe="M15", rsi=50.0
        )
        self.assertIsNone(FlipperBot._select_signal({"M15": neutral}))

    def test_full_basket_cycle(self):
        settings = replace(
            make_settings(self.state_path),
            flip_trail_enabled=False,
            flip_basket_tp_usd=10.0,
        )
        settings.validate(require_credentials=False)
        sim = SimulatedMT5Client(settings, self.logger, start_index=211)
        bot = FlipperBot(settings, sim, self.store, self.logger, mode="simulate")

        first = bot.run_once()
        self.assertEqual(len(sim.positions), 1)
        self.assertEqual(sim.positions[0].side, "BUY")
        self.assertEqual(len(first["baskets"]), 1)
        self.assertGreater(first["account"]["equity"], 0)
        self.assertTrue(first["symbols"]["BTCUSD"]["chart"])
        self.assertTrue(
            any(a["action"] == "open" for a in first["actions"])
        )

        max_levels_seen = 1
        closed_balance = None
        for _ in range(45):
            bot.run_once()
            max_levels_seen = max(max_levels_seen, len(sim.positions))
            had_positions = bool(sim.positions)
            sim.advance()
            if had_positions and not sim.positions:
                closed_balance = sim.balance
                break

        self.assertGreaterEqual(max_levels_seen, 2)
        self.assertIsNotNone(closed_balance)
        self.assertGreater(closed_balance, 10_000.0)

        final = self.store.load()
        self.assertIn("BTCUSD", final["symbols"])
        self.assertGreater(len(final["history"]), 0)
        self.assertNotIn("password", json.dumps(final).lower())

    def test_multi_basket_burst_opens_independent_baskets(self):
        settings = make_settings(self.state_path).with_overrides(
            max_baskets_per_symbol=3,
            basket_tp_ladder_atr=0.10,
        )
        settings.validate(require_credentials=False)
        sim = SimulatedMT5Client(settings, self.logger, start_index=211)
        bot = FlipperBot(settings, sim, self.store, self.logger, mode="simulate")

        state = bot.run_once()

        self.assertEqual(len(sim.positions), 3)
        self.assertEqual(len(state["baskets"]), 3)
        self.assertEqual(
            {position.magic for position in sim.positions},
            {
                bot.baskets.magic_for("BTCUSD", 0),
                bot.baskets.magic_for("BTCUSD", 1),
                bot.baskets.magic_for("BTCUSD", 2),
            },
        )
        tps = {round(position.tp, 2) for position in sim.positions}
        self.assertEqual(len(tps), 3)

        # A restart rebuilds the same three baskets instead of opening more.
        bot2 = FlipperBot(
            settings, sim, self.store, self.logger, mode="simulate"
        )
        second = bot2.run_once()
        self.assertEqual(len(sim.positions), 3)
        self.assertEqual(len(second["baskets"]), 3)

    def test_netting_account_limits_burst_to_one_basket(self):
        settings = make_settings(self.state_path).with_overrides(
            max_baskets_per_symbol=3,
        )
        settings.validate(require_credentials=False)
        sim = SimulatedMT5Client(settings, self.logger, start_index=211)
        sim.margin_mode = 0  # netting account
        bot = FlipperBot(settings, sim, self.store, self.logger, mode="simulate")

        state = bot.run_once()

        self.assertEqual(len(sim.positions), 1)
        self.assertEqual(len(state["baskets"]), 1)
        self.assertTrue(
            any(
                action["action"] == "entry_skip"
                and "merges same-symbol positions" in str(action.get("reason"))
                for action in state["actions"]
            )
        )

    def test_global_volume_caps_basket_burst(self):
        settings = make_settings(self.state_path).with_overrides(
            max_baskets_per_symbol=3,
            max_global_volume=0.02,
        )
        settings.validate(require_credentials=False)
        sim = SimulatedMT5Client(settings, self.logger, start_index=211)
        bot = FlipperBot(settings, sim, self.store, self.logger, mode="simulate")

        state = bot.run_once()

        self.assertEqual(len(sim.positions), 2)
        self.assertEqual(len(state["baskets"]), 2)
        self.assertTrue(
            any(
                action["action"] == "basket_plan"
                and action.get("count") == 2
                for action in state["actions"]
            )
        )

    def test_daily_burst_cap_blocks_new_entries(self):
        settings = make_settings(self.state_path).with_overrides(
            max_bursts_per_day=1,
        )
        settings.validate(require_credentials=False)
        state = default_state()
        state["daily"]["date"] = utc_date()
        state["daily"]["start_equity"] = 10_000.0
        state["daily"]["peak_equity"] = 10_000.0
        state["daily"]["bursts"] = 1
        self.store.save(state)
        sim = SimulatedMT5Client(settings, self.logger, start_index=211)
        bot = FlipperBot(settings, sim, self.store, self.logger, mode="simulate")

        result = bot.run_once()

        self.assertEqual(sim.positions, [])
        self.assertTrue(
            any(
                action["action"] == "entry_skip"
                and action.get("reason") == "daily burst cap reached"
                for action in result["actions"]
            )
        )

    def test_dry_run_places_no_orders(self):
        settings = make_settings(self.state_path, dry_run=True)
        settings.validate(require_credentials=False)
        sim = SimulatedMT5Client(settings, self.logger, start_index=211)
        bot = FlipperBot(
            settings, sim, self.store, self.logger, mode="dry_run"
        )
        state = bot.run_once()
        self.assertEqual(sim.positions, [])
        self.assertEqual(state["baskets"], [])
        self.assertTrue(
            any(
                action["action"] == "open" and action.get("dry_run")
                for action in state["actions"]
            )
        )

    def test_circuit_breaker_flattens_and_halts(self):
        settings = make_settings(self.state_path)
        settings.validate(require_credentials=False)
        state = default_state()
        state["daily"]["date"] = utc_date()
        state["daily"]["start_equity"] = 20_000.0
        state["daily"]["peak_equity"] = 20_000.0
        self.store.save(state)

        sim = SimulatedMT5Client(settings, self.logger, start_index=211)
        bot = FlipperBot(settings, sim, self.store, self.logger, mode="simulate")
        result = bot.run_once()

        self.assertTrue(result["daily"]["halted"])
        self.assertEqual(sim.positions, [])
        self.assertTrue(
            any(
                action["action"] == "circuit_breaker"
                for action in result["actions"]
            )
        )
        self.assertIn("drawdown", result["daily"]["halt_reason"].lower())

    def test_halted_state_skips_trading(self):
        settings = make_settings(self.state_path)
        settings.validate(require_credentials=False)
        state = default_state()
        state["daily"]["date"] = utc_date()
        state["daily"]["start_equity"] = 10_000.0
        state["daily"]["peak_equity"] = 10_000.0
        state["daily"]["halted"] = True
        state["daily"]["halt_reason"] = "manual halt"
        self.store.save(state)

        sim = SimulatedMT5Client(settings, self.logger, start_index=211)
        bot = FlipperBot(settings, sim, self.store, self.logger, mode="simulate")
        result = bot.run_once()
        self.assertEqual(result["last_run"]["status"], "halted")
        self.assertEqual(sim.positions, [])


if __name__ == "__main__":
    unittest.main()
