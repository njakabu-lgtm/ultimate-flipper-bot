from __future__ import annotations

import unittest

from config import Settings
from core.simulator import SimulatedMT5Client


def make_settings() -> Settings:
    return Settings(
        mt5_login=12345678,
        mt5_password="secret",
        mt5_server="Broker-Demo",
        symbols=("BTCUSD",),
        timeframe="M15",
        history_candles=60,
        dry_run=False,
        log_file="",
    )


class SimulatorTests(unittest.TestCase):
    def test_positions_are_marked_to_market(self):
        simulator = SimulatedMT5Client(make_settings())
        simulator.connect()
        result = simulator.place_order("BTCUSD", "BUY", 0.10)
        self.assertTrue(result.ok)

        first = simulator.get_positions("BTCUSD")[0]
        self.assertGreater(first.price_current, 0)
        self.assertLessEqual(first.profit, 0.0)

        for _ in range(4):
            simulator.advance()

        later = simulator.get_positions("BTCUSD")[0]
        self.assertNotEqual(later.price_current, first.price_current)
        self.assertNotEqual(later.profit, first.profit)
        self.assertAlmostEqual(later.profit, simulator.get_account().profit, places=2)


if __name__ == "__main__":
    unittest.main()
