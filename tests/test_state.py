from __future__ import annotations

import json
import os
import tempfile
import unittest

from core.state_store import StateStore, default_state


class StateTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tempdir.name, "state.json")
        self.store = StateStore(self.path)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_roundtrip(self):
        state = default_state()
        state["mode"] = "dry_run"
        state["account"] = {"equity": 12_345.67}
        state["baskets"] = [{"symbol": "BTCUSD"}]
        self.store.save(state)
        loaded = self.store.load()
        self.assertEqual(loaded["mode"], "dry_run")
        self.assertEqual(loaded["account"]["equity"], 12_345.67)
        self.assertEqual(loaded["baskets"][0]["symbol"], "BTCUSD")
        self.assertIn("updated_at", loaded)

    def test_missing_file_returns_default(self):
        loaded = self.store.load()
        self.assertEqual(loaded["schema_version"], 1)
        self.assertEqual(loaded["baskets"], [])

    def test_corrupt_file_returns_default(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        loaded = self.store.load()
        self.assertEqual(loaded["baskets"], [])

    def test_deep_merge_fills_new_defaults(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump({"mode": "live", "daily": {"halted": True}}, handle)
        loaded = self.store.load()
        self.assertEqual(loaded["mode"], "live")
        self.assertTrue(loaded["daily"]["halted"])
        self.assertEqual(loaded["daily"]["start_equity"], 0.0)

    def test_no_password_key(self):
        state = default_state()
        state["account"] = {"login": "****1234", "server": "Broker-Demo"}
        self.store.save(state)
        with open(self.path, "r", encoding="utf-8") as handle:
            text = handle.read()
        self.assertNotIn("password", text.lower())

    def test_history_cap(self):
        state = default_state()
        state["account"] = {"equity": 10_000.0, "balance": 10_000.0}
        state["daily"] = {"drawdown_pct": 1.0}
        for _ in range(520):
            self.store.append_history(state, max_points=500)
        self.assertEqual(len(state["history"]), 500)

    def test_update_helper(self):
        updated = self.store.update(mode="live")
        self.assertEqual(updated["mode"], "live")
        self.assertEqual(self.store.load()["mode"], "live")


if __name__ == "__main__":
    unittest.main()
