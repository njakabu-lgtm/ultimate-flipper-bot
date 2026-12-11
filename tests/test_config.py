from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from config import Settings


class ConfigTests(unittest.TestCase):
    def test_timeframes_and_chart_timeframe_are_independent(self):
        env = {
            "TIMEFRAMES": "M1,M5,M15,M30,H1,H4",
            "TIMEFRAME": "M15",
            "MT5_LOGIN": "123",
            "MT5_PASSWORD": "secret",
            "MT5_SERVER": "FxPro-MT5 Demo",
        }
        with patch.dict(os.environ, env, clear=False):
            settings = Settings.from_env()
        self.assertEqual(
            settings.active_timeframes(),
            ("M1", "M5", "M15", "M30", "H1", "H4"),
        )
        self.assertEqual(settings.timeframe, "M15")

    def test_auto_trend_never_points_at_the_same_frame(self):
        settings = Settings(
            timeframes=("M1", "M5", "M15", "M30", "H1", "H4", "D1"),
            trend_timeframe="auto",
        )
        for frame in settings.active_timeframes():
            self.assertNotEqual(settings.trend_timeframe_for(frame), frame)

    def test_timeframe_list_rejects_unknown_labels(self):
        settings = Settings(timeframes=("M1", "M7"))
        with self.assertRaises(ValueError):
            settings.validate(require_credentials=False)

    def test_rsi_profile_resolves_per_timeframe(self):
        settings = Settings(rsi_profile="M1:5:15:85,M15:9:30:70")
        self.assertEqual(settings.rsi_params_for("m1"), (5, 15.0, 85.0))
        self.assertEqual(settings.rsi_params_for("M15"), (9, 30.0, 70.0))
        self.assertEqual(settings.rsi_params_for("H1"), (7, 30.0, 70.0))

    def test_rsi_symbol_levels_override_timeframe(self):
        settings = Settings(
            rsi_profile="M15:9:30:70",
            rsi_symbol_levels="BITCOIN:25:75",
        )
        self.assertEqual(
            settings.rsi_params_for("M15", "BITCOIN"), (9, 25.0, 75.0)
        )
        self.assertEqual(
            settings.rsi_params_for("M15", "XAUUSD"), (9, 30.0, 70.0)
        )

    def test_rsi_symbol_levels_can_pin_period(self):
        settings = Settings(rsi_symbol_levels="bitcoin:14:25:75")
        self.assertEqual(
            settings.rsi_params_for("M1", "BITCOIN"), (14, 25.0, 75.0)
        )

    def test_invalid_rsi_profile_is_rejected(self):
        for raw in ("M1:5:80:20", "M1:5:20", "M7:5:20:80"):
            settings = Settings(rsi_profile=raw)
            with self.assertRaises(ValueError):
                settings.validate(require_credentials=False)

    def test_from_env_ships_a_default_profile(self):
        env = {
            "MT5_LOGIN": "123",
            "MT5_PASSWORD": "secret",
            "MT5_SERVER": "FxPro-MT5 Demo",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = Settings.from_env()
        self.assertEqual(settings.rsi_params_for("H1"), (14, 30.0, 70.0))
        self.assertEqual(settings.rsi_params_for("M1"), (7, 20.0, 80.0))


if __name__ == "__main__":
    unittest.main()
