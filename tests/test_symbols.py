from __future__ import annotations

import logging
import unittest

from config import Settings
from core.mt5_client import MT5Client
from core.symbols import broker_symbol_candidates, canonical_symbol


class CanonicalSymbolTests(unittest.TestCase):
    def test_broker_nasdaq_spot_maps_to_dataset(self) -> None:
        self.assertEqual(canonical_symbol("#USNDAQ100"), "NAS100")

    def test_suffixed_gold_maps_to_dataset(self) -> None:
        self.assertEqual(canonical_symbol("XAUUSDm"), "XAUUSD")

    def test_futures_contract_maps_to_dataset(self) -> None:
        self.assertEqual(canonical_symbol("#US100_Z26"), "NAS100")

    def test_candidates_keep_configured_name_first(self) -> None:
        candidates = broker_symbol_candidates("US100")
        self.assertEqual(candidates[0], "US100")
        self.assertIn("#USNDAQ100", candidates)


class FakeMT5:
    def __init__(self, available: set[str]) -> None:
        self.available = available
        self.selected: list[str] = []

    def symbol_info(self, name: str):
        return object() if name in self.available else None

    def symbol_select(self, name: str, enable: bool = True) -> bool:
        self.selected.append(name)
        return name in self.available

    def last_error(self):
        return (-4, "Terminal: Not found")


class ResolveSymbolsTests(unittest.TestCase):
    def test_canonical_name_resolves_to_broker_spelling(self) -> None:
        fake = FakeMT5({"#USNDAQ100"})
        client = MT5Client(Settings(), logging.getLogger("test"), mt5_module=fake)
        resolved = client.resolve_symbols(("US100",))
        self.assertEqual(resolved, ("#USNDAQ100",))
        self.assertEqual(fake.selected, ["#USNDAQ100"])

    def test_exact_name_wins_over_aliases(self) -> None:
        fake = FakeMT5({"GOLD", "XAUUSD"})
        client = MT5Client(Settings(), logging.getLogger("test"), mt5_module=fake)
        resolved = client.resolve_symbols(("GOLD",))
        self.assertEqual(resolved, ("GOLD",))

    def test_unknown_symbol_is_left_untouched(self) -> None:
        fake = FakeMT5(set())
        client = MT5Client(Settings(), logging.getLogger("test"), mt5_module=fake)
        resolved = client.resolve_symbols(("WHATEVER",))
        self.assertEqual(resolved, ("WHATEVER",))


if __name__ == "__main__":
    unittest.main()
