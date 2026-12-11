"""SQLite trade journal.

Schema ported from EbrahimAR/AI-Powered-Crypto-Trading-Bot (MIT): the same
``trades`` shape with open/close rows, deal ids and notes.  The bot keeps
``state.json`` as the single source the Android app reads; this database is
the durable, queryable record beside it and the training corpus for the entry
model.

Every write is best effort.  A locked or missing database must never stop a
trade or a stop-loss update.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT,
    action TEXT,
    side TEXT,
    open_price REAL,
    close_price REAL,
    volume REAL,
    opened_at TEXT,
    closed_at TEXT,
    status TEXT,
    profit REAL,
    pnl REAL,
    sl REAL,
    tp REAL,
    magic INTEGER,
    deal_id TEXT,
    exit_reason TEXT,
    notes TEXT
);
CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol);
CREATE INDEX IF NOT EXISTS idx_trades_opened ON trades(opened_at);

CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT,
    symbol TEXT,
    direction TEXT,
    source TEXT,
    allowed INTEGER,
    reason TEXT,
    ml_prob REAL,
    spread_ratio REAL,
    features TEXT
);
CREATE INDEX IF NOT EXISTS idx_signals_time ON signals(time);
"""


class TradeDB:
    """Append-only journal with the reference schema plus model fields."""

    def __init__(self, path: str = "data/flipper.sqlite"):
        self.path = path
        self._ready = False
        self._ensure()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5.0)

    def _ensure(self) -> None:
        try:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as conn:
                conn.executescript(SCHEMA)
                conn.commit()
            self._ready = True
        except Exception as exc:  # noqa: BLE001 - journal is optional
            logger.warning("Trade database unavailable: %s", exc)
            self._ready = False

    def log_signal(
        self,
        *,
        time_iso: str,
        symbol: str,
        direction: str | None,
        source: str,
        allowed: bool,
        reason: str,
        ml_prob: float | None = None,
        spread_ratio: float | None = None,
        features: dict[str, Any] | None = None,
    ) -> None:
        if not self._ready:
            return
        try:
            with closing(self._connect()) as conn:
                conn.execute(
                    "INSERT INTO signals (time, symbol, direction, source, "
                    "allowed, reason, ml_prob, spread_ratio, features) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        time_iso,
                        symbol,
                        direction or "",
                        source,
                        1 if allowed else 0,
                        reason,
                        ml_prob,
                        spread_ratio,
                        json.dumps(features or {}, separators=(",", ":")),
                    ),
                )
                conn.commit()
        except Exception as exc:  # noqa: BLE001
            logger.debug("signal log failed: %s", exc)

    def log_open(
        self,
        *,
        symbol: str,
        side: str,
        price: float,
        volume: float,
        sl: float,
        tp: float,
        magic: int,
        opened_at: str,
        deal_id: str = "",
        notes: str = "",
        dry_run: bool = False,
    ) -> int | None:
        if not self._ready:
            return None
        try:
            with closing(self._connect()) as conn:
                cursor = conn.execute(
                    "INSERT INTO trades (symbol, action, side, open_price, "
                    "volume, opened_at, status, sl, tp, magic, deal_id, "
                    "notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        symbol,
                        "BUY" if str(side).upper() == "BUY" else "SELL",
                        str(side).upper(),
                        price,
                        volume,
                        opened_at,
                        "DRY" if dry_run else "OPEN",
                        sl,
                        tp,
                        magic,
                        deal_id,
                        notes,
                    ),
                )
                conn.commit()
                return int(cursor.lastrowid or 0)
        except Exception as exc:  # noqa: BLE001
            logger.debug("open log failed: %s", exc)
            return None

    def log_close(
        self,
        *,
        symbol: str,
        side: str,
        close_price: float,
        profit: float,
        closed_at: str,
        exit_reason: str,
        notes: str = "",
    ) -> None:
        """Close the newest open row for this symbol, or append a flat row."""

        if not self._ready:
            return
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT id FROM trades WHERE symbol=? AND "
                    "status IN ('OPEN','DRY') ORDER BY id DESC LIMIT 1",
                    (symbol,),
                ).fetchone()
                if row:
                    conn.execute(
                        "UPDATE trades SET close_price=?, closed_at=?, "
                        "status='CLOSED', profit=?, pnl=?, exit_reason=?, "
                        "notes=? WHERE id=?",
                        (
                            close_price,
                            closed_at,
                            profit,
                            profit,
                            exit_reason,
                            notes,
                            row[0],
                        ),
                    )
                else:
                    conn.execute(
                        "INSERT INTO trades (symbol, action, side, "
                        "close_price, closed_at, status, profit, pnl, "
                        "exit_reason, notes) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (
                            symbol,
                            "CLOSE",
                            str(side).upper(),
                            close_price,
                            closed_at,
                            "CLOSED",
                            profit,
                            profit,
                            exit_reason,
                            notes,
                        ),
                    )
                conn.commit()
        except Exception as exc:  # noqa: BLE001
            logger.debug("close log failed: %s", exc)
