"""Print the broker's actual symbol names so config can use them.

Run through the GitHub Actions workflow (``action=inspect``) or locally on a
Windows MT5 host. It never places an order and never prints credentials.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Settings
from core.mt5_client import MT5Client

TOKENS = (
    "EUR",
    "GBP",
    "JPY",
    "AUD",
    "NZD",
    "CAD",
    "CHF",
    "XAU",
    "GOLD",
    "SILVER",
    "NAS",
    "US100",
    "USTEC",
    "US500",
    "SPX",
    "GER",
    "DAX",
    "BTC",
    "BITCOIN",
    "US30",
    "DOW",
    "OIL",
    "WTI",
)


def main() -> int:
    settings = Settings.from_env()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logger = logging.getLogger("inspect")
    client = MT5Client(settings, logger)
    try:
        client.connect(require_trading=False)
        mt5 = client.mt5
        names = mt5.symbols_get() or []
        print("broker_symbols_total", len(names), flush=True)
        for info in sorted(names, key=lambda item: item.name.upper()):
            upper = info.name.upper()
            description = str(getattr(info, "description", "")).upper()
            path = str(getattr(info, "path", "")).upper()
            is_index = "INDICES" in path or "NASDAQ" in description
            if not is_index and not any(token in upper for token in TOKENS):
                continue
            print(
                "CANDIDATE",
                info.name,
                "|",
                getattr(info, "description", ""),
                "|",
                getattr(info, "path", ""),
                "|",
                "digits=" + str(getattr(info, "digits", "")),
                "point=" + str(getattr(info, "point", "")),
                "trade_mode=" + str(getattr(info, "trade_mode", "")),
                flush=True,
            )
        requested = [
            item.strip()
            for item in (os.environ.get("SYMBOLS") or "").split(",")
            if item.strip()
        ]
        for name in requested:
            mt5.symbol_select(name, True)
            info = mt5.symbol_info(name)
            print(
                "LOOKUP",
                name,
                "found=" + str(bool(info)),
                "visible=" + str(getattr(info, "visible", None)),
                "digits=" + str(getattr(info, "digits", None)),
                flush=True,
            )
            if not info:
                continue
            tick = mt5.symbol_info_tick(name)
            print(
                "TICK",
                name,
                "bid=" + str(getattr(tick, "bid", None) if tick else None),
                "ask=" + str(getattr(tick, "ask", None) if tick else None),
                "time=" + str(getattr(tick, "time", None) if tick else None),
                "spread=" + str(getattr(info, "spread", None)),
                flush=True,
            )
            print(
                "SPEC",
                name,
                "contract=" + str(getattr(info, "trade_contract_size", None)),
                "vol_min=" + str(getattr(info, "volume_min", None)),
                "vol_step=" + str(getattr(info, "volume_step", None)),
                "tick_value=" + str(getattr(info, "trade_tick_value", None)),
                "tick_size=" + str(getattr(info, "trade_tick_size", None)),
                "stop_level=" + str(getattr(info, "trade_stops_level", None)),
                "freeze=" + str(getattr(info, "trade_freeze_level", None)),
                flush=True,
            )
        return 0
    finally:
        try:
            client.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
