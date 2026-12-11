from __future__ import annotations

import unittest
from datetime import datetime, timezone

from config import Settings
from core.risk import risk_cap_breach
from core.risk_manager import DailyState, RiskManager


class RiskTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(max_daily_drawdown=30.0)
        self.manager = RiskManager(self.settings)
        self.now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)

    def test_drawdown_calculation(self):
        daily = DailyState(
            date="2026-12-05", start_equity=10_000.0, peak_equity=10_000.0
        )
        self.assertAlmostEqual(
            self.manager.drawdown_pct(daily, 7_000.0), 30.0
        )
        self.assertAlmostEqual(
            self.manager.drawdown_pct(daily, 9_000.0), 10.0
        )
        self.assertEqual(self.manager.drawdown_pct(daily, 11_000.0), 0.0)

    def test_breach_at_threshold(self):
        daily = DailyState(
            date="2026-12-05", start_equity=10_000.0, peak_equity=10_000.0
        )
        self.assertTrue(self.manager.breached(daily, 6_999.0))
        self.assertFalse(self.manager.breached(daily, 7_001.0))

    def test_new_day_resets(self):
        daily = DailyState(
            date="2026-12-04",
            start_equity=10_000.0,
            peak_equity=10_000.0,
            halted=True,
            halt_reason="old",
        )
        rolled = self.manager.roll(daily, 8_000.0, self.now)
        self.assertEqual(rolled.date, "2026-12-05")
        self.assertFalse(rolled.halted)
        self.assertEqual(rolled.start_equity, 8_000.0)
        self.assertEqual(rolled.peak_equity, 8_000.0)

    def test_same_day_preserves_halt(self):
        daily = DailyState(
            date="2026-12-05",
            start_equity=10_000.0,
            peak_equity=10_000.0,
            halted=True,
            halt_reason="drawdown",
        )
        rolled = self.manager.roll(daily, 9_000.0, self.now)
        self.assertTrue(rolled.halted)
        self.assertEqual(rolled.halt_reason, "drawdown")

    def test_update_tracks_peak(self):
        daily = DailyState(
            date="2026-12-05", start_equity=10_000.0, peak_equity=10_000.0
        )
        updated = self.manager.update(daily, 11_000.0, self.now)
        self.assertEqual(updated.peak_equity, 11_000.0)
        updated = self.manager.update(updated, 9_500.0, self.now)
        self.assertEqual(updated.peak_equity, 11_000.0)
        self.assertAlmostEqual(updated.drawdown_pct, 5.0)

    def test_daily_bursts_round_trip(self):
        daily = DailyState(
            date="2026-12-05",
            start_equity=10_000.0,
            peak_equity=10_000.0,
            bursts=3,
        )
        restored = DailyState.from_dict(daily.to_dict(), 9_500.0)
        self.assertEqual(restored.bursts, 3)

    def test_new_day_resets_bursts(self):
        daily = DailyState(
            date="2026-12-04",
            start_equity=10_000.0,
            peak_equity=10_000.0,
            bursts=4,
        )
        rolled = self.manager.roll(daily, 8_000.0, self.now)
        self.assertEqual(rolled.bursts, 0)

    def test_min_lot_risk_guard_rejects_gold_stop(self):
        breached, risk, cap = risk_cap_breach(
            1108.21, 0.01, 192.29, 100.0, 2.0
        )
        self.assertTrue(breached)
        self.assertAlmostEqual(risk, 192.29, places=4)
        self.assertAlmostEqual(cap, 22.1642, places=4)

    def test_min_lot_risk_guard_allows_nasdaq_stop(self):
        breached, risk, cap = risk_cap_breach(
            1108.21, 0.01, 1425.81, 1.0, 2.0
        )
        self.assertFalse(breached)
        self.assertAlmostEqual(risk, 14.2581, places=4)
        self.assertAlmostEqual(cap, 22.1642, places=4)

    def test_min_lot_risk_guard_disabled(self):
        breached, risk, cap = risk_cap_breach(
            1108.21, 0.01, 192.29, 100.0, 0.0
        )
        self.assertFalse(breached)
        self.assertEqual((risk, cap), (0.0, 0.0))

    def test_halt_sets_timestamp(self):
        daily = DailyState(
            date="2026-12-05", start_equity=10_000.0, peak_equity=10_000.0
        )
        halted = self.manager.halt(daily, "limit hit", self.now)
        self.assertTrue(halted.halted)
        self.assertEqual(halted.halt_reason, "limit hit")
        self.assertIn("2026-12-05", halted.halt_time)


if __name__ == "__main__":
    unittest.main()
