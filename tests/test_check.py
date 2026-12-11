from __future__ import annotations

import json
import os
import tempfile
import time
import unittest

from core.simulator import SimulatedMT5Client
from core.state_store import StateStore, default_state, utc_now_iso
from main import FlipperBot, save_check_state
from tests.test_bot import make_logger, make_settings


class CheckStateTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.state_path = os.path.join(self.tempdir.name, "state.json")
        self.store = StateStore(self.state_path)
        state = default_state()
        state["mode"] = "live"
        state["account"] = {"login": "****1111", "equity": 1000.0}
        state["baskets"] = [{"symbol": "BTCUSD", "direction": "BUY", "levels": 2}]
        state["daily"]["halted"] = True
        self.store.save(state)
        self.settings = make_settings(self.state_path)
        self.started_at = utc_now_iso()
        self.started = time.monotonic()

    def tearDown(self):
        self.tempdir.cleanup()

    def test_success_writes_read_only_check(self):
        report = {
            "account": {
                "login": "****7788",
                "server": "Broker-Demo",
                "balance": 5000.0,
                "equity": 5010.0,
                "currency": "USD",
                "leverage": 500,
            },
            "terminal": {
                "connected": True,
                "trade_allowed": True,
                "tradeapi_disabled": False,
                "build": 4755,
            },
            "symbols": {
                "BTCUSD": {
                    "signal": {"direction": "BUY", "rsi": 22.0, "atr": 12.0},
                    "tick": {"bid": 60000.0, "ask": 60001.0, "spread_points": 10},
                }
            },
            "dry_run": False,
            "mode": "check",
        }

        state = save_check_state(
            self.store,
            self.settings,
            report,
            None,
            self.started,
            self.started_at,
        )

        self.assertEqual(state["check"]["status"], "ok")
        self.assertEqual(state["check"]["account"]["login"], "****7788")
        self.assertEqual(state["check"]["terminal"]["build"], 4755)
        self.assertIn("BTCUSD", state["check"]["symbols"])
        self.assertEqual(state["last_run"]["kind"], "check")
        self.assertEqual(state["last_run"]["status"], "ok")
        self.assertEqual(state["mode"], "live")
        self.assertTrue(state["daily"]["halted"])
        self.assertEqual(state["baskets"][0]["symbol"], "BTCUSD")
        self.assertEqual(state["actions"][-1]["action"], "check")
        self.assertTrue(state["actions"][-1]["ok"])
        self.assertEqual(state["account"]["login"], "****7788")

        saved = self.store.load()
        self.assertEqual(saved["check"]["status"], "ok")
        self.assertTrue(saved["history"])
        self.assertNotIn("password", json.dumps(saved).lower())

    def test_failure_is_persisted_without_wiping_state(self):
        state = save_check_state(
            self.store,
            self.settings,
            None,
            "MT5 initialize failed: invalid account",
            self.started,
            self.started_at,
        )

        self.assertEqual(state["check"]["status"], "error")
        self.assertIn("invalid account", state["check"]["error"])
        self.assertEqual(state["last_run"]["kind"], "check")
        self.assertEqual(state["last_run"]["status"], "error")
        self.assertEqual(state["baskets"][0]["symbol"], "BTCUSD")
        self.assertTrue(state["daily"]["halted"])
        self.assertEqual(state["mode"], "live")
        self.assertFalse(state["actions"][-1]["ok"])

    def test_symbol_error_keeps_login_verified(self):
        report = {
            "account": {
                "login": "****7788",
                "server": "FxPro-MT5 Demo",
                "balance": 430.28,
                "equity": 430.28,
                "currency": "USD",
                "leverage": 10000,
            },
            "terminal": {
                "connected": True,
                "trade_allowed": True,
                "tradeapi_disabled": False,
                "build": 6380,
            },
            "symbols": {"BTCUSD": {"error": "symbol not found"}},
            "errors": [{"symbol": "BTCUSD", "error": "symbol not found"}],
            "dry_run": True,
            "mode": "check",
        }

        state = save_check_state(
            self.store,
            self.settings,
            report,
            None,
            self.started,
            self.started_at,
        )

        self.assertEqual(state["check"]["status"], "warning")
        self.assertEqual(state["check"]["account"]["balance"], 430.28)
        self.assertEqual(state["check"]["errors"][0]["symbol"], "BTCUSD")
        self.assertEqual(state["last_run"]["status"], "warning")
        self.assertEqual(state["mode"], "live")

    def test_run_check_with_simulator(self):
        logger = make_logger()
        sim = SimulatedMT5Client(self.settings, logger, start_index=211)
        bot = FlipperBot(self.settings, sim, self.store, logger, mode="check")

        report = bot.run_check()

        self.assertIn("account", report)
        self.assertTrue(report["terminal"]["trade_allowed"])
        self.assertIn("BTCUSD", report["symbols"])
        self.assertGreater(report["symbols"]["BTCUSD"]["candles"], 0)
        self.assertIn("signal", report["symbols"]["BTCUSD"])

        state = save_check_state(
            self.store,
            self.settings,
            report,
            None,
            self.started,
            self.started_at,
        )
        self.assertEqual(state["check"]["status"], "ok")
        self.assertEqual(state["last_run"]["kind"], "check")
        self.assertEqual(state["check"]["symbols"]["BTCUSD"]["candles"], report["symbols"]["BTCUSD"]["candles"])


if __name__ == "__main__":
    unittest.main()
