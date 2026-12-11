"""Institutional desk mechanics reduced to tradeable rules.

The published facts this module encodes:

* Desks slice a meta-order and work it over one to two hours against a
  VWAP/TWAP/POV benchmark instead of hitting the market in one print
  (BNP Paribas, Nasdaq, CFA Institute execution material).
* Price impact follows a square-root law in traded volume, so the cost of
  a position is set by size and volatility, not by the number of child
  orders.  Small, evenly paced children are therefore cheap.
* Informed flow in metals concentrates in the New York session; volatility
  peaks at the London and New York opens, and the 08:00-11:00 New York
  window carries several times its pro-rata share of the day's variance
  with the cheapest spread.
* Systematic trend programs hold for weeks, not ten ticks, and size by
  volatility rather than by a fixed lot.

The helpers here are pure functions so the execution loop stays readable.
"""

from __future__ import annotations

from datetime import datetime, time, timezone


def _parse_clock(value: str) -> time:
    hour, minute = value.strip().split(":")
    return time(int(hour), int(minute))


def parse_windows(spec: str) -> list[tuple[time, time]]:
    """`"13:00-16:00,18:00-21:00"` -> list of time pairs (UTC)."""

    windows: list[tuple[time, time]] = []
    for chunk in (spec or "").split(","):
        chunk = chunk.strip()
        if not chunk or "-" not in chunk:
            continue
        start, end = chunk.split("-", 1)
        try:
            windows.append((_parse_clock(start), _parse_clock(end)))
        except (TypeError, ValueError):
            continue
    return windows


def in_windows(
    spec: str, now: datetime | None = None
) -> tuple[bool, str]:
    """Return whether ``now`` sits inside an institutional window.

    Windows wrap past midnight when the end is before the start.
    """

    now = now or datetime.now(timezone.utc)
    if now.tzinfo is not None:
        now = now.astimezone(timezone.utc)
    current = now.time().replace(tzinfo=None)
    windows = parse_windows(spec)
    if not windows:
        return True, "no_window_filter"
    for start, end in windows:
        if start <= end:
            if start <= current < end:
                return True, "in_window"
        elif current >= start or current < end:
            return True, "in_window"
    return False, "outside_institutional_window"


def slice_due(
    last_entry: float, now: float, minutes: float
) -> bool:
    """Time-paced child order: has the desk waited long enough?"""

    if minutes <= 0:
        return True
    if last_entry <= 0:
        return True
    return (now - last_entry) >= minutes * 60.0


def metaorder_room(
    levels: int, slices: int
) -> bool:
    """Can one more child order be added to the meta-order?"""

    return levels < max(1, int(slices))


def volatility_target_volume(
    equity: float,
    risk_percent: float,
    atr_price: float,
    value_per_lot: float,
    stop_atr_multiple: float,
) -> float:
    """Lots that put ``risk_percent`` of equity at risk on an ATR stop.

    This is the desk version of position sizing: the distance is a
    multiple of realised volatility, so a quiet tape gets a larger size
    and a violent one gets a smaller size for the same cash risk.
    """

    if equity <= 0 or value_per_lot <= 0 or atr_price <= 0:
        return 0.0
    if risk_percent <= 0 or stop_atr_multiple <= 0:
        return 0.0
    risk_usd = equity * risk_percent / 100.0
    distance = atr_price * stop_atr_multiple
    if distance <= 0:
        return 0.0
    return risk_usd / (distance * value_per_lot)
