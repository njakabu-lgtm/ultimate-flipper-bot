"""Timeframe arbitration for the GOLD flip bot.

The bot has four views of the same market:

* M1  -- trigger only: CHoCH, sweep, order-flow, microprice
* M5  -- primary execution view most of the time
* M15 -- confirmation / range view
* H1  -- regime and veto layer

The council does not vote on direction.  It decides which timeframe owns
the decision right now, and returns weights for ``combine_structure``.
Direction still comes from price structure and the entry trigger.

The shift is regime- and session-based, not clock-only:

* M5 owns the decision in London/New York when M5 is efficient and not
  chopping.
* M15 owns it in Asia, during a range, when M5 is compressed, or when H1
  and M15 both stand against M5.
* A new owner must hold for ``confirm_bars`` M5 closes (15 minutes at the
  default of three) before the council switches.
"""

from __future__ import annotations

import math
from datetime import datetime, time as dt_time, timezone
from typing import Any, Sequence


DEFAULT_WEIGHTS = {
    "M5": {"m1": 0.10, "m5": 0.40, "m15": 0.20, "h1": 0.30},
    "M15": {"m1": 0.10, "m5": 0.20, "m15": 0.40, "h1": 0.30},
    "MIXED": {"m1": 0.10, "m5": 0.30, "m15": 0.30, "h1": 0.30},
}

SESSION_RISK = {
    "overlap": 1.00,
    "london": 0.90,
    "newyork": 0.90,
    "asia": 0.60,
    "rollover": 0.00,
}


def _value(bar: Any, name: str, default: float = 0.0) -> float:
    if isinstance(bar, dict):
        raw = bar.get(name, default)
    else:
        raw = getattr(bar, name, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) else float(default)


def _closes(candles: Sequence[Any]) -> list[float]:
    return [_value(candle, "close") for candle in candles]


def efficiency_ratio(
    candles: Sequence[Any], period: int = 20
) -> float:
    """Kaufman efficiency ratio: net move divided by total path."""

    closes = _closes(candles)
    if len(closes) < 2:
        return 0.0
    period = max(2, min(int(period), len(closes) - 1))
    net = abs(closes[-1] - closes[-1 - period])
    path = sum(
        abs(closes[index] - closes[index - 1])
        for index in range(len(closes) - period, len(closes))
    )
    if path <= 0:
        return 0.0
    return max(0.0, min(1.0, net / path))


def choppiness_index(
    candles: Sequence[Any], period: int = 14
) -> float:
    """Dreiss choppiness: 0 is clean trend, 100 is heavy chop."""

    if len(candles) < 3:
        return 50.0
    period = max(2, min(int(period), len(candles) - 1))
    window = list(candles[-period - 1 :])
    true_ranges: list[float] = []
    for index in range(1, len(window)):
        high = _value(window[index], "high")
        low = _value(window[index], "low")
        previous_close = _value(window[index - 1], "close")
        true_ranges.append(
            max(
                high - low,
                abs(high - previous_close),
                abs(low - previous_close),
            )
        )
    high = max(_value(candle, "high") for candle in window[1:])
    low = min(_value(candle, "low") for candle in window[1:])
    span = high - low
    total = sum(true_ranges)
    if span <= 0 or total <= 0:
        return 50.0
    value = 100.0 * math.log10(total / span) / math.log10(period)
    return max(0.0, min(100.0, value))


def adx(candles: Sequence[Any], period: int = 14) -> float:
    """Wilder ADX.  Returns 0 when there is not enough history."""

    if len(candles) < period * 2:
        return 0.0
    true_ranges: list[float] = []
    plus_dm: list[float] = []
    minus_dm: list[float] = []
    for index in range(1, len(candles)):
        high = _value(candles[index], "high")
        low = _value(candles[index], "low")
        previous_high = _value(candles[index - 1], "high")
        previous_low = _value(candles[index - 1], "low")
        previous_close = _value(candles[index - 1], "close")
        true_ranges.append(
            max(
                high - low,
                abs(high - previous_close),
                abs(low - previous_close),
            )
        )
        up = high - previous_high
        down = previous_low - low
        plus_dm.append(up if up > down and up > 0 else 0.0)
        minus_dm.append(down if down > up and down > 0 else 0.0)

    tr_smooth = sum(true_ranges[:period])
    plus_smooth = sum(plus_dm[:period])
    minus_smooth = sum(minus_dm[:period])
    dx_values: list[float] = []
    for index in range(period, len(true_ranges)):
        tr_smooth = tr_smooth - (tr_smooth / period) + true_ranges[index]
        plus_smooth = (
            plus_smooth - (plus_smooth / period) + plus_dm[index]
        )
        minus_smooth = (
            minus_smooth - (minus_smooth / period) + minus_dm[index]
        )
        if tr_smooth <= 0:
            continue
        plus_di = 100.0 * plus_smooth / tr_smooth
        minus_di = 100.0 * minus_smooth / tr_smooth
        total = plus_di + minus_di
        if total <= 0:
            continue
        dx_values.append(100.0 * abs(plus_di - minus_di) / total)
    if len(dx_values) < period:
        return 0.0
    value = sum(dx_values[:period]) / period
    for dx in dx_values[period:]:
        value = ((value * (period - 1)) + dx) / period
    return max(0.0, min(100.0, value))


def atr(candles: Sequence[Any], period: int = 14) -> float:
    if len(candles) < 2:
        return 0.0
    period = max(1, min(int(period), len(candles) - 1))
    ranges: list[float] = []
    for index in range(1, len(candles)):
        high = _value(candles[index], "high")
        low = _value(candles[index], "low")
        previous_close = _value(candles[index - 1], "close")
        ranges.append(
            max(
                high - low,
                abs(high - previous_close),
                abs(low - previous_close),
            )
        )
    return sum(ranges[-period:]) / len(ranges[-period:])


def session_bucket(now: datetime | None = None) -> str:
    """UTC session bucket used by the council."""

    now = now or datetime.now(timezone.utc)
    if now.tzinfo is not None:
        now = now.astimezone(timezone.utc)
    current = now.time().replace(tzinfo=None)
    if dt_time(21, 55) <= current < dt_time(22, 10):
        return "rollover"
    hour = now.hour
    if 12 <= hour < 16:
        return "overlap"
    if 7 <= hour < 12:
        return "london"
    if 16 <= hour < 22:
        return "newyork"
    return "asia"


def _trend(structure: dict[str, Any] | None) -> str:
    return str((structure or {}).get("trend") or "RANGE")


def _same_direction(left: str, right: str) -> bool:
    return left in {"UP", "DOWN"} and left == right


class TimeframeCouncil:
    """Pick M5 or M15 as the decision owner, with hysteresis."""

    def __init__(self, confirm_bars: int = 3):
        self.confirm_bars = max(1, int(confirm_bars))
        self.primary = "M5"
        self.pending: str | None = None
        self.pending_count = 0

    def reset(self) -> None:
        self.primary = "M5"
        self.pending = None
        self.pending_count = 0

    def _switch(self, desired: str) -> None:
        if desired == self.primary:
            self.pending = None
            self.pending_count = 0
            return
        if self.pending != desired:
            self.pending = desired
            self.pending_count = 1
        else:
            self.pending_count += 1
        if self.pending_count >= self.confirm_bars:
            self.primary = desired
            self.pending = None
            self.pending_count = 0

    def evaluate(
        self,
        m5_candles: Sequence[Any],
        m15_candles: Sequence[Any],
        m5_structure: dict[str, Any] | None = None,
        m15_structure: dict[str, Any] | None = None,
        h1_structure: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        session = session_bucket(now)
        m5_trend = _trend(m5_structure)
        m15_trend = _trend(m15_structure)
        h1_trend = _trend(h1_structure)
        m5_er = efficiency_ratio(m5_candles, 20)
        m5_chop = choppiness_index(m5_candles, 14)
        m5_adx = adx(m5_candles, 14)
        m15_er = efficiency_ratio(m15_candles, 20)
        m15_chop = choppiness_index(m15_candles, 14)
        m5_atr = atr(m5_candles, 14)
        m15_atr = atr(m15_candles, 14)
        atr_ratio = m5_atr / m15_atr if m15_atr > 0 else 0.0

        m5_votes = [
            m5_er >= 0.40,
            m5_chop <= 55.0,
            m5_adx >= 20.0,
        ]
        m5_ok = sum(1 for vote in m5_votes if vote) >= 2
        m15_pressure = [
            m5_er < 0.30,
            m5_chop > 61.8,
            m5_adx < 18.0,
            m15_atr > 0 and atr_ratio < 0.60,
            session == "asia",
        ]
        pressure = sum(1 for vote in m15_pressure if vote)

        if session == "rollover":
            desired = "M15"
            reason = "rollover_blackout"
        elif session == "asia":
            desired = "M15"
            reason = "asia_m15"
        elif m5_ok and pressure < 2:
            desired = "M5"
            reason = "m5_trend"
        else:
            desired = "M15"
            reason = "m15_range"

        if (
            m5_trend in {"UP", "DOWN"}
            and m15_trend in {"UP", "DOWN"}
            and h1_trend in {"UP", "DOWN"}
            and not _same_direction(m15_trend, m5_trend)
            and not _same_direction(h1_trend, m5_trend)
        ):
            desired = "M15"
            reason = "h1_m15_conflict"

        self._switch(desired)
        mode = self.primary if self.primary in {"M5", "M15"} else "MIXED"
        weights = dict(DEFAULT_WEIGHTS[mode])
        known = [trend for trend in (m5_trend, m15_trend, h1_trend) if trend in {"UP", "DOWN"}]
        aligned = len(known) == 3 and len(set(known)) == 1
        return {
            "primary": self.primary,
            "desired": desired,
            "pending": self.pending,
            "pending_count": self.pending_count,
            "confirm_bars": self.confirm_bars,
            "mode": mode,
            "weights": weights,
            "reason": reason,
            "session": session,
            "session_risk": SESSION_RISK.get(session, 0.60),
            "m5_trend": m5_trend,
            "m15_trend": m15_trend,
            "h1_trend": h1_trend,
            "alignment": aligned,
            "m5_er": round(m5_er, 3),
            "m5_chop": round(m5_chop, 1),
            "m5_adx": round(m5_adx, 1),
            "m15_er": round(m15_er, 3),
            "m15_chop": round(m15_chop, 1),
            "atr_ratio": round(atr_ratio, 3),
        }
