from __future__ import annotations

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from config import Settings
from core.institutional import (
    in_windows,
    metaorder_room,
    parse_windows,
    slice_due,
    volatility_target_volume,
)
from main import FlipperBot


class WindowTests(unittest.TestCase):
    def test_parse_skips_junk(self):
        windows = parse_windows("13:00-16:00, bad, 18:00-21:00")
        self.assertEqual(len(windows), 2)

    def test_overlap_window_is_open(self):
        now = datetime(2026, 12, 8, 14, 30, tzinfo=timezone.utc)
        allowed, reason = in_windows("13:00-16:00,18:00-21:00", now)
        self.assertTrue(allowed)
        self.assertEqual(reason, "in_window")

    def test_asia_is_closed(self):
        now = datetime(2026, 12, 8, 3, 0, tzinfo=timezone.utc)
        allowed, reason = in_windows("13:00-16:00,18:00-21:00", now)
        self.assertFalse(allowed)
        self.assertEqual(reason, "outside_institutional_window")

    def test_window_wraps_midnight(self):
        now = datetime(2026, 12, 8, 0, 30, tzinfo=timezone.utc)
        allowed, _ = in_windows("22:00-01:00", now)
        self.assertTrue(allowed)

    def test_empty_spec_never_blocks(self):
        allowed, reason = in_windows("")
        self.assertTrue(allowed)
        self.assertEqual(reason, "no_window_filter")


class PacingTests(unittest.TestCase):
    def test_slice_waits_for_the_clock(self):
        now = 1_000_000.0
        self.assertFalse(slice_due(now - 600.0, now, 20.0))
        self.assertTrue(slice_due(now - 1260.0, now, 20.0))

    def test_metaorder_room_caps_children(self):
        self.assertTrue(metaorder_room(5, 6))
        self.assertFalse(metaorder_room(6, 6))

    def test_volatility_target_scales_with_atr(self):
        calm = volatility_target_volume(
            1000.0, 0.5, atr_price=2.0, value_per_lot=100.0,
            stop_atr_multiple=1.5,
        )
        wild = volatility_target_volume(
            1000.0, 0.5, atr_price=6.0, value_per_lot=100.0,
            stop_atr_multiple=1.5,
        )
        self.assertAlmostEqual(calm, 5.0 / 300.0, places=6)
        self.assertLess(wild, calm)


class InstitutionalDirectionTests(unittest.TestCase):
    class Probe:
        _institutional_direction = FlipperBot._institutional_direction

        def __init__(self, **overrides):
            base = {
                "flip_inst_min_ai": 0.35,
                "atr_min_points": 10.0,
                "flip_inst_h1_conviction": 1.5,
                "flip_inst_veto_conviction": 1.2,
                "flip_inst_override_scale": 0.5,
                "flip_inst_m5_veto": False,
            }
            base.update(overrides)
            self.settings = SimpleNamespace(**base)

    @staticmethod
    def snapshot(trend: str, score: float = 0.0):
        return SimpleNamespace(trend=trend, trend_score=score)

    def direction(
        self,
        probe,
        h1,
        m15,
        m5,
        prob=0.5,
        entropy=0.5,
        trusted=True,
        h1_score=2.5,
        m15_score=0.4,
        m5_score=0.4,
    ):
        def score(trend, value):
            return value if trend in {"UP", "DOWN"} else 0.0

        return probe._institutional_direction(
            {"atr_points": 50.0},
            self.snapshot("RANGE"),
            self.snapshot(m5, score(m5, m5_score)),
            self.snapshot(m15, score(m15, m15_score)),
            self.snapshot(h1, score(h1, h1_score)),
            prob,
            entropy,
            True,
            trusted,
        )

    def test_h1_owns_direction(self):
        direction, reason, scale = self.direction(
            self.Probe(), "UP", "UP", "UP"
        )
        self.assertEqual(direction, "BUY")
        self.assertEqual(reason, "institutional_h1")
        self.assertAlmostEqual(scale, 1.0)

    def test_weak_m15_against_strong_h1_only_halves_size(self):
        # A 0.4-score M15 carve-out inside a 2.5-score H1 is the pullback a
        # desk buys, not a reason to stand down.
        direction, reason, scale = self.direction(
            self.Probe(), "UP", "DOWN", "UP",
            m15_score=0.4, h1_score=2.5,
        )
        self.assertEqual(direction, "BUY")
        self.assertEqual(reason, "institutional_h1_override")
        self.assertAlmostEqual(scale, 0.5)

    def test_decisive_m15_against_undecided_h1_blocks(self):
        direction, reason, scale = self.direction(
            self.Probe(), "UP", "DOWN", "UP",
            m15_score=2.0, h1_score=0.5,
        )
        self.assertIsNone(direction)
        self.assertEqual(reason, "m15_conflict")
        self.assertAlmostEqual(scale, 0.0)

    def test_m5_conflict_never_vetoes_by_default(self):
        direction, reason, scale = self.direction(
            self.Probe(), "UP", "UP", "DOWN",
            m5_score=3.0, h1_score=0.4,
        )
        self.assertEqual(direction, "BUY")
        self.assertEqual(reason, "institutional_h1_override")
        self.assertAlmostEqual(scale, 0.5)

    def test_m5_veto_can_be_armed(self):
        probe = self.Probe(flip_inst_m5_veto=True)
        direction, reason, _ = self.direction(
            probe, "UP", "UP", "DOWN",
            m5_score=3.0, h1_score=0.4,
        )
        self.assertIsNone(direction)
        self.assertEqual(reason, "m5_conflict")

    def test_ai_is_only_a_decisive_veto(self):
        probe = self.Probe()
        direction, reason, _ = self.direction(
            probe, "UP", "UP", "UP", prob=0.10, entropy=0.40
        )
        self.assertIsNone(direction)
        self.assertEqual(reason, "ai_against")
        # A high-entropy model is not decisive, so the desk entry stands.
        direction, _, _ = self.direction(
            probe, "UP", "UP", "UP", prob=0.10, entropy=0.97
        )
        self.assertEqual(direction, "BUY")

    def test_sick_model_loses_its_vote(self):
        probe = self.Probe()
        direction, _, _ = self.direction(
            probe, "UP", "UP", "UP",
            prob=0.05, entropy=0.30, trusted=False,
        )
        self.assertEqual(direction, "BUY")

    def test_range_h1_waits(self):
        direction, reason, _ = self.direction(
            self.Probe(), "RANGE", "RANGE", "RANGE"
        )
        self.assertIsNone(direction)
        self.assertEqual(reason, "h1_range")


class ConfigTests(unittest.TestCase):
    def test_profile_is_scalp_by_default(self):
        self.assertEqual(Settings().flip_profile, "scalp")

    def test_ai_gate_defaults(self):
        settings = Settings()
        self.assertAlmostEqual(settings.flip_ai_gate_skill, 0.0)
        self.assertEqual(settings.flip_ai_gate_labels, 300)
        self.assertAlmostEqual(settings.flip_inst_h1_conviction, 1.5)
        self.assertFalse(settings.flip_inst_m5_veto)

    def test_institutional_distance_uses_h1_atr(self):
        probe = SimpleNamespace(
            settings=Settings(),
        )
        probe._institutional_distance = (
            FlipperBot._institutional_distance.__get__(probe)
        )
        info = SimpleNamespace(point=0.01)
        distance = probe._institutional_distance(
            SimpleNamespace(atr=4.0), {"atr_points": 100.0}, info
        )
        self.assertAlmostEqual(distance, 6.0, places=6)


if __name__ == "__main__":
    unittest.main()
