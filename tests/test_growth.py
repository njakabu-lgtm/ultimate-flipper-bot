from __future__ import annotations

import unittest

from core.growth import GrowthController


class GrowthControllerTests(unittest.TestCase):
    def test_wins_raise_the_risk_multiplier(self):
        growth = GrowthController()
        start = growth.multiplier(1000.0)
        features = growth.features(0.85, 4, 220.0, 15.0, 2.0)
        for index in range(8):
            growth.record_cycle(8.0, features, 1000.0 + index * 8.0)
        after = growth.multiplier(1064.0)
        self.assertGreater(after, start)
        self.assertGreaterEqual(after, 1.0)
        self.assertLessEqual(after, GrowthController.MAX_MULTIPLIER)

    def test_losses_cut_the_risk_multiplier(self):
        growth = GrowthController()
        growth.multiplier(1000.0)
        features = growth.features(0.9, 4, 200.0, 15.0, 2.0)
        for index in range(6):
            growth.record_cycle(-6.0, features, 1000.0 - index * 6.0)
        after = growth.multiplier(964.0)
        self.assertLess(after, 1.0)

    def test_drawdown_brakes_hard(self):
        growth = GrowthController()
        growth.multiplier(1000.0)
        drawdown = growth.multiplier(880.0)
        self.assertLess(drawdown, 0.7)
        self.assertGreaterEqual(drawdown, GrowthController.MIN_MULTIPLIER)

    def test_snapshot_reports_learning(self):
        growth = GrowthController()
        features = growth.features(0.8, 3, 210.0, 15.0, 2.0)
        growth.record_cycle(9.0, features, 1000.0)
        growth.record_cycle(-5.0, features, 1004.0)
        snapshot = growth.snapshot(1004.0)
        self.assertEqual(snapshot["cycles"], 2)
        self.assertEqual(snapshot["wins"], 1)
        self.assertEqual(snapshot["losses"], 1)
        self.assertAlmostEqual(snapshot["win_rate"], 50.0)
        self.assertIn("multiplier", snapshot)
        self.assertEqual(len(snapshot["weights"]), 6)

    def test_persistence_round_trip(self):
        growth = GrowthController()
        features = growth.features(0.75, 5, 180.0, 14.0, 1.5)
        for index in range(3):
            growth.record_cycle(7.0, features, 1000.0 + index * 7.0)
        restored = GrowthController.from_dict(growth.to_dict())
        self.assertEqual(restored.cycles, growth.cycles)
        self.assertEqual(restored.wins, growth.wins)
        self.assertAlmostEqual(restored.gross_profit, growth.gross_profit)
        self.assertEqual(len(restored.weights), len(growth.weights))
        self.assertAlmostEqual(
            restored.multiplier(1021.0), growth.multiplier(1021.0)
        )

    def test_state_snapshot_restores_probability(self):
        growth = GrowthController()
        features = growth.features(0.8, 4, 210.0, 15.0, 2.0)
        growth.record_cycle(8.0, features, 1000.0)
        snapshot = growth.snapshot(1008.0)
        restored = GrowthController.from_dict(snapshot)
        self.assertAlmostEqual(
            restored.last_win_probability,
            growth.last_win_probability,
            places=4,
        )
        self.assertAlmostEqual(
            restored.multiplier(1008.0),
            growth.multiplier(1008.0),
            places=3,
        )

    def test_bad_payload_is_ignored(self):
        growth = GrowthController.from_dict({"weights": [1, 2], "cycles": "x"})
        self.assertEqual(growth.cycles, 0)
        self.assertEqual(len(growth.weights), 6)


if __name__ == "__main__":
    unittest.main()
