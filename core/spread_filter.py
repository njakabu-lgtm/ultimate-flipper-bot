"""Spread and session gate for entries.

The reference bots treat a tick as tradable whenever the signal fires.  A
market maker does not: it prices the cost of crossing the book against the
expected move and it refuses the hours where the book is thin.  This module
is that refusal, kept deliberately small so it can be reasoned about.

``spread_ratio = spread / ATR`` -- both in price units.  A ratio near 0.05 is
a cheap book; the default ceiling is 0.35 because above that the spread eats
a third of the average bar before the trade is even on.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpreadDecision:
    allowed: bool
    reason: str
    ratio: float


def parse_hours(spec: str) -> frozenset[int]:
    """Parse ``"21,22"`` / ``"21 22"`` / ``"21-23"`` into blocked UTC hours."""

    hours: set[int] = set()
    for chunk in str(spec or "").replace(";", ",").replace(" ", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start, _, end = chunk.partition("-")
            try:
                first, last = int(start), int(end)
            except ValueError:
                continue
            if first <= last:
                hours.update(range(max(0, first), min(23, last) + 1))
            else:
                hours.update(range(max(0, first), 24))
                hours.update(range(0, min(23, last) + 1))
            continue
        try:
            hour = int(chunk)
        except ValueError:
            continue
        if 0 <= hour <= 23:
            hours.add(hour)
    return frozenset(hours)


def spread_ratio(spread_price: float, atr_price: float) -> float:
    """Cost of crossing relative to the average true range."""

    if atr_price <= 0:
        return float("inf")
    return max(0.0, float(spread_price)) / float(atr_price)


def check_spread(
    *,
    spread_price: float,
    atr_price: float,
    max_ratio: float,
    hour: int | None,
    blocked_hours: frozenset[int] | set[int] = frozenset(),
) -> SpreadDecision:
    """Return whether the book is cheap enough and the hour is open."""

    ratio = spread_ratio(spread_price, atr_price)
    if hour is not None and int(hour) in blocked_hours:
        return SpreadDecision(False, "session_blocked", ratio)
    if max_ratio > 0 and ratio > max_ratio:
        return SpreadDecision(False, "spread_ratio_high", ratio)
    return SpreadDecision(True, "ok", ratio)
