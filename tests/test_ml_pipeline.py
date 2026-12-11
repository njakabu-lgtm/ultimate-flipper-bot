from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from core.ml_pipeline import (
    FEATURES,
    _merge_backward,
    _shifted,
    walk_forward,
)
from core.symbols import canonical_symbol


class ShiftTests(unittest.TestCase):
    def test_shift_moves_values_one_period_forward(self) -> None:
        frame = pd.DataFrame(
            {
                "Date": pd.to_datetime(
                    ["2020-01-03", "2020-01-10", "2020-01-17"], utc=True
                ),
                "w1_ret_1": [0.01, 0.02, 0.03],
            }
        )
        shifted = _shifted(frame, 1)
        # The first period has no prior observation, so it must disappear.
        self.assertEqual(len(shifted), 2)
        self.assertAlmostEqual(
            float(shifted.iloc[0]["w1_ret_1"]), 0.01
        )
        # The second week carries the value observed the week before.
        self.assertAlmostEqual(
            float(shifted.iloc[1]["w1_ret_1"]), 0.02
        )

    def test_merge_backward_never_uses_a_future_bar(self) -> None:
        left = pd.DataFrame(
            {
                "Date": pd.to_datetime(
                    ["2020-01-08", "2020-01-10", "2020-01-18"], utc=True
                )
            }
        )
        weekly = pd.DataFrame(
            {
                "Date": pd.to_datetime(
                    ["2020-01-03", "2020-01-10", "2020-01-17"], utc=True
                ),
                "dxy": [100.0, 200.0, 300.0],
            }
        )
        shifted = _shifted(weekly, 1)
        merged = _merge_backward(left, shifted)
        merged = merged.sort_values("Date").reset_index(drop=True)
        # On Jan 10 the bot can only know the Jan 3 value (100), never the
        # Jan 10 value which is not published until that week closes.
        jan10 = merged[merged["Date"] == pd.Timestamp("2020-01-10", tz="UTC")]
        self.assertEqual(float(jan10.iloc[0]["dxy"]), 100.0)
        # On Jan 18 the Jan 10 value has become usable.
        jan18 = merged[merged["Date"] == pd.Timestamp("2020-01-18", tz="UTC")]
        self.assertEqual(float(jan18.iloc[0]["dxy"]), 200.0)


    def test_mixed_datetime_resolutions_still_merge(self) -> None:
        left = pd.DataFrame(
            {
                "Date": pd.to_datetime(
                    ["2020-01-10"], utc=True
                ).astype("datetime64[s, UTC]")
            }
        )
        right = pd.DataFrame(
            {
                "Date": pd.to_datetime(
                    ["2020-01-03"], utc=True
                ).astype("datetime64[us, UTC]"),
                "dxy": [100.0],
            }
        )
        merged = _merge_backward(left, right)
        self.assertEqual(float(merged.iloc[0]["dxy"]), 100.0)


class WalkForwardTests(unittest.TestCase):
    def _frame(self, years: int = 9) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        dates = pd.date_range("2015-01-01", periods=years * 365, freq="D", tz="UTC")
        rows = {"Date": dates}
        for index, name in enumerate(FEATURES):
            rows[name] = rng.normal(0, 1, len(dates)) + index * 0.01
        frame = pd.DataFrame(rows)
        frame["label"] = (rng.random(len(dates)) > 0.5).astype(float)
        return frame

    def test_folds_have_a_strict_embargo(self) -> None:
        frame = self._frame()
        report, scores = walk_forward(
            frame,
            symbol="TEST",
            train_years=5,
            test_years=1,
            embargo_days=10,
            backend="logistic",
        )
        self.assertGreaterEqual(len(report.folds), 2)
        self.assertGreater(len(scores), 0)
        for fold in report.folds:
            train_end = pd.Timestamp(fold.train_end, tz="UTC")
            test_start = pd.Timestamp(fold.test_start, tz="UTC")
            gap = (test_start - train_end).days
            self.assertGreaterEqual(gap, 10)
            self.assertLessEqual(fold.train_start, fold.train_end)
            self.assertLessEqual(fold.test_start, fold.test_end)


class CanonicalSymbolTests(unittest.TestCase):
    def test_aliases_and_broker_suffixes(self) -> None:
        cases = {
            "GOLD": "XAUUSD",
            "GOLD#": "XAUUSD",
            "XAUUSDm": "XAUUSD",
            "XAUUSD.pro": "XAUUSD",
            "NAS100": "NAS100",
            "US100": "NAS100",
            "NAS100m": "NAS100",
            "EURUSD.a": "EURUSD",
            "GBPJPY+": "GBPJPY",
        }
        for raw, expected in cases.items():
            self.assertEqual(canonical_symbol(raw), expected, raw)


if __name__ == "__main__":
    unittest.main()
