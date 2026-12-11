#!/usr/bin/env python3
"""Build the entry-model training set from MT5 history or a CSV export.

Labels use a triple barrier: from each bar, walk forward until price touches
``+k*ATR`` (up) or ``-k*ATR`` (down), whichever comes first inside the
horizon.  Bars that touch neither are dropped -- an ambiguous label teaches a
model nothing.

    python scripts/build_training_set.py --symbol GOLD --count 60000 \
        --timeframe M5 --db data/training.sqlite

On a machine without MT5, pass ``--csv path`` with columns
``time,open,high,low,close`` (unix seconds or ISO-8601 in ``time``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.features import FEATURE_NAMES, build_features  # noqa: E402
from core.models import Candle  # noqa: E402

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time INTEGER,
    symbol TEXT,
    timeframe TEXT,
    label INTEGER,
    features TEXT
);
CREATE INDEX IF NOT EXISTS idx_samples_time ON samples(time);
"""


def _parse_time(raw: str) -> int:
    raw = str(raw).strip()
    if raw.isdigit():
        return int(raw)
    stamp = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return int(stamp.timestamp())


def candles_from_csv(path: str) -> list[Candle]:
    bars: list[Candle] = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            lowered = {str(k).strip().lower(): v for k, v in row.items()}
            bars.append(
                Candle(
                    time=_parse_time(lowered.get("time", "0")),
                    open=float(lowered["open"]),
                    high=float(lowered["high"]),
                    low=float(lowered["low"]),
                    close=float(lowered["close"]),
                )
            )
    bars.sort(key=lambda bar: bar.time)
    return bars


def candles_from_mt5(symbol: str, count: int, timeframe: str) -> list[Candle]:
    from config import Settings
    from core.mt5_client import MT5Client

    settings = Settings.from_env(require_credentials=True)
    client = MT5Client(settings)
    client.connect(require_trading=False)
    try:
        return client.get_rates(symbol, count=count, timeframe=timeframe)
    finally:
        client.shutdown()


def triple_barrier(
    bars: list[Candle],
    index: int,
    atr: float,
    horizon: int,
    scale: float,
) -> int | None:
    """Return 1 for up, 0 for down, None when no barrier is touched."""

    if atr <= 0 or index + horizon >= len(bars):
        return None
    entry = bars[index].close
    upper = entry + scale * atr
    lower = entry - scale * atr
    for step in range(1, horizon + 1):
        bar = bars[index + step]
        hit_up = bar.high >= upper
        hit_down = bar.low <= lower
        if hit_up and hit_down:
            return None  # ambiguous within one bar
        if hit_up:
            return 1
        if hit_down:
            return 0
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="GOLD")
    parser.add_argument("--timeframe", default="M5")
    parser.add_argument("--count", type=int, default=60000)
    parser.add_argument("--csv", default="")
    parser.add_argument("--db", default="data/training.sqlite")
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--barrier", type=float, default=1.0)
    parser.add_argument("--atr-period", type=int, default=14)
    args = parser.parse_args(argv)

    from core.indicators import atr_series

    if args.csv:
        bars = candles_from_csv(args.csv)
    else:
        bars = candles_from_mt5(args.symbol, args.count, args.timeframe)
    if len(bars) < 200:
        print(f"not enough bars: {len(bars)}")
        return 2

    atr_values = atr_series(bars, args.atr_period)
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(args.db)
    connection.executescript(SCHEMA)
    connection.execute(
        "DELETE FROM samples WHERE symbol=? AND timeframe=?",
        (args.symbol, args.timeframe),
    )

    kept = 0
    up = 0
    for index in range(60, len(bars)):
        atr = atr_values[index] if index < len(atr_values) else None
        if not atr or atr <= 0:
            continue
        label = triple_barrier(
            bars, index, atr, args.horizon, args.barrier
        )
        if label is None:
            continue
        features = build_features(bars[max(0, index - 120) : index + 1])
        if features is None:
            continue
        connection.execute(
            "INSERT INTO samples (time, symbol, timeframe, label, features) "
            "VALUES (?,?,?,?,?)",
            (
                bars[index].time,
                args.symbol,
                args.timeframe,
                label,
                json.dumps(features, separators=(",", ":")),
            ),
        )
        kept += 1
        up += label
    connection.commit()
    connection.close()
    print(
        f"samples={kept} up={up} down={kept - up} "
        f"features={len(FEATURE_NAMES)} db={args.db}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
