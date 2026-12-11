"""SQLite journal: open/close round-trip and signal rows."""

from __future__ import annotations

import os
import tempfile
import unittest

from core.trade_db import TradeDB


class TradeDBTests(unittest.TestCase):
    def setUp(self) -> None:
        handle, self.path = tempfile.mkstemp(suffix=".sqlite")
        os.close(handle)
        os.unlink(self.path)
        self.db = TradeDB(self.path)

    def tearDown(self) -> None:
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_open_then_close_updates_the_same_row(self) -> None:
        trade_id = self.db.log_open(
            symbol="GOLD",
            side="BUY",
            price=2000.0,
            volume=0.10,
            sl=1990.0,
            tp=0.0,
            magic=7,
            opened_at="2026-01-01T00:00:00+00:00",
            deal_id="42",
            notes="flip",
        )
        self.assertIsNotNone(trade_id)
        self.db.log_close(
            symbol="GOLD",
            side="BUY",
            close_price=2010.0,
            profit=1.0,
            closed_at="2026-01-01T01:00:00+00:00",
            exit_reason="basket_trail",
        )
        import sqlite3

        with sqlite3.connect(self.path) as connection:
            rows = connection.execute(
                "SELECT status, close_price, profit, exit_reason FROM trades"
            ).fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], "CLOSED")
        self.assertAlmostEqual(rows[0][1], 2010.0)
        self.assertAlmostEqual(rows[0][2], 1.0)
        self.assertEqual(rows[0][3], "basket_trail")

    def test_close_without_open_appends_a_flat_row(self) -> None:
        self.db.log_close(
            symbol="GOLD",
            side="SELL",
            close_price=2000.0,
            profit=-2.0,
            closed_at="2026-01-01T00:00:00+00:00",
            exit_reason="broker_stop",
        )
        import sqlite3

        with sqlite3.connect(self.path) as connection:
            count = connection.execute("SELECT COUNT(*) FROM trades").fetchone()
        self.assertEqual(count[0], 1)

    def test_signal_round_trip(self) -> None:
        self.db.log_signal(
            time_iso="2026-01-01T00:00:00+00:00",
            symbol="GOLD",
            direction="BUY",
            source="ml",
            allowed=False,
            reason="ml_low_probability",
            ml_prob=0.41,
            spread_ratio=0.12,
            features={"rsi": 0.5},
        )
        import json
        import sqlite3

        with sqlite3.connect(self.path) as connection:
            row = connection.execute(
                "SELECT allowed, reason, features FROM signals"
            ).fetchone()
        self.assertEqual(row[0], 0)
        self.assertEqual(row[1], "ml_low_probability")
        self.assertEqual(json.loads(row[2]), {"rsi": 0.5})

    def test_unwritable_path_does_not_raise(self) -> None:
        db = TradeDB("/proc/nope/flipper.sqlite")
        self.assertIsNone(
            db.log_open(
                symbol="GOLD",
                side="BUY",
                price=1.0,
                volume=0.1,
                sl=0.5,
                tp=0.0,
                magic=1,
                opened_at="now",
            )
        )


if __name__ == "__main__":
    unittest.main()
