from __future__ import annotations

import logging
import os
import tempfile
import unittest
from types import SimpleNamespace

from config import Settings
from core.simulator import SimulatedMT5Client
from core.state_store import StateStore
from main import FlipperBot


def make_settings(path: str) -> Settings:
    return Settings(
        symbols=("BTCUSD",),
        timeframe="M1",
        engine="ofi",
        base_lot=0.01,
        max_total_volume=1.0,
        max_global_volume=1.0,
        max_baskets_per_symbol=1,
        max_open_positions=10,
        trailing_distance_points=10,
        pyramid_step_points=5,
        sl_update_tolerance_points=1,
        ofi_entry_buffer_points=1,
        ofi_threshold=0.4,
        ai_enabled=True,
        ai_entropy_limit=0.99,
        max_daily_drawdown=90.0,
        dry_run=False,
        state_file=path,
        log_file="",
    )


def make_logger() -> logging.Logger:
    logger = logging.getLogger("test.scalper")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    return logger


class ScalperTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tempdir.name, "state.json")
        self.settings = make_settings(self.path)
        self.settings.validate(require_credentials=False)
        self.logger = make_logger()
        self.sim = SimulatedMT5Client(
            self.settings, self.logger, start_index=225
        )
        self.sim.book_bias = 0.8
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

    def test_entry_stop_is_not_duplicated(self):
        self.bot.run_once()
        entries = [
            order
            for order in self.sim.orders
            if order.comment.startswith("OFI-ENTRY")
        ]
        self.assertEqual(len(entries), 1)
        self.bot.run_once()
        entries = [
            order
            for order in self.sim.orders
            if order.comment.startswith("OFI-ENTRY")
        ]
        self.assertEqual(len(entries), 1)

    def test_idle_places_oco_straddle(self):
        self.sim.book_bias = 0.0
        self.bot.run_once()
        straddles = [
            order
            for order in self.sim.orders
            if order.comment.startswith("OFI-STRADDLE")
        ]
        self.assertEqual(len(straddles), 2)
        self.assertEqual({order.side for order in straddles}, {"BUY", "SELL"})

    def test_ten_trade_cap_and_no_take_profit(self):
        highest = 0
        for _ in range(40):
            self.bot.run_once()
            highest = max(highest, len(self.sim.positions))
            self.sim.advance()
        self.assertEqual(highest, 10)
        self.assertEqual(len(self.sim.positions), 10)
        self.assertTrue(all(position.tp == 0 for position in self.sim.positions))
        self.assertEqual(
            len({round(position.sl, 5) for position in self.sim.positions}), 1
        )

    def test_trailing_stop_never_moves_backward(self):
        last = 0.0
        seen = 0
        for _ in range(14):
            self.bot.run_once()
            basket = self.bot.baskets.build_baskets(self.sim.positions)
            if basket:
                stop = self.bot.baskets.basket_sl(basket[0])
                self.assertGreaterEqual(stop, last)
                last = stop
                seen += 1
            self.sim.advance()
        self.assertGreater(seen, 3)
        self.assertGreater(last, 0)

    def _open_buy_basket(self) -> None:
        if self.bot.ai is not None:
            self.bot.ai.stop()
            self.bot.ai = None
        self.sim.book_bias = 0.8
        for _ in range(4):
            self.bot.run_once()
            self.sim.advance()
        self.assertTrue(
            [p for p in self.sim.positions if p.side == "BUY"]
        )

    def test_market_flip_closes_and_reverses(self):
        self._open_buy_basket()
        self.sim.book_bias = -0.8
        self.bot.run_once()

        self.assertFalse(
            [p for p in self.sim.positions if p.side == "BUY"]
        )
        sells = [p for p in self.sim.positions if p.side == "SELL"]
        self.assertTrue(sells)
        self.assertTrue(all(position.tp == 0 for position in sells))
        self.assertFalse(
            [
                order
                for order in self.sim.orders
                if order.comment.startswith("OFI-REV")
            ]
        )

    def test_flip_cooldown_blocks_churn(self):
        self._open_buy_basket()
        self.sim.book_bias = -0.8
        self.bot.run_once()
        self.assertTrue(
            [p for p in self.sim.positions if p.side == "SELL"]
        )

        self.sim.book_bias = 0.8
        self.bot.run_once()
        self.assertFalse(
            [p for p in self.sim.positions if p.side == "BUY"]
        )
        self.assertTrue(
            [p for p in self.sim.positions if p.side == "SELL"]
        )

    def test_gold_uses_tight_trailing_distance(self):
        gold = self.sim.get_symbol_info("GOLD")
        self.assertAlmostEqual(
            self.bot._trailing_distance(gold), 1.0
        )
        btc = self.sim.get_symbol_info("BTCUSD")
        self.assertAlmostEqual(self.bot._trailing_distance(btc), 0.10)

    def test_trailing_holds_in_drawdown_and_follows_profit(self):
        basket = SimpleNamespace(direction="BUY", avg_entry=100.0)
        drawdown = SimpleNamespace(bid=99.0, ask=99.2)
        self.assertEqual(
            self.bot.baskets.trailing_stop(
                basket, drawdown, 0.30, current_sl=98.0
            ),
            98.0,
        )
        profit = SimpleNamespace(bid=100.5, ask=100.7)
        self.assertAlmostEqual(
            self.bot.baskets.trailing_stop(
                basket, profit, 0.30, current_sl=98.0
            ),
            100.2,
        )
        shallow = SimpleNamespace(bid=100.1, ask=100.3)
        self.assertEqual(
            self.bot.baskets.trailing_stop(
                basket, shallow, 0.30, current_sl=98.0
            ),
            98.0,
        )

    def test_keep_connected_mode_keeps_terminal_open(self):
        self.bot.run_once(keep_connected=True)
        self.assertTrue(self.sim.connected)
        self.bot.run_once(keep_connected=True)
        self.assertTrue(self.sim.connected)
        self.sim.shutdown()
        self.assertFalse(self.sim.connected)

    def test_flatten_cancels_pending_orders(self):
        self.bot.run_once()
        self.assertTrue(self.sim.orders)
        actions = []
        self.bot._flatten_if_needed(actions)
        self.assertEqual(self.sim.positions, [])
        self.assertEqual(
            [o for o in self.sim.orders if o.magic in self.bot.bot_magics],
            [],
        )


if __name__ == "__main__":
    unittest.main()
