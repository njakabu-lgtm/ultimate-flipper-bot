"""Position sizing helpers."""

from __future__ import annotations

import math


def _round_step(value: float, step: float) -> float:
    if step <= 0:
        return value
    return math.floor(value / step + 1e-9) * step


def calculate_dynamic_lot(
    account_balance: float,
    trail_distance_points: float,
    risk_percent: float = 2.0,
    tick_value: float = 0.0,
    point: float = 0.01,
    tick_size: float = 0.0,
    contract_size: float = 1.0,
    volume_min: float = 0.01,
    volume_max: float = 100.0,
    volume_step: float = 0.01,
) -> float:
    """Return the lot that risks ``risk_percent`` of balance over the trail.

    ``trail_distance_points`` is measured in broker points.  ``tick_value``
    is the value of one ``tick_size`` move for one lot.  When the broker does
    not publish a tick value the contract size and point are used instead.
    The result is floored to ``volume_step`` and clamped to the symbol limits.
    """

    minimum = max(0.0, float(volume_min or 0.0))
    maximum = max(minimum, float(volume_max or minimum))
    step = float(volume_step or 0.0)

    balance = float(account_balance or 0.0)
    points = float(trail_distance_points or 0.0)
    risk = float(risk_percent or 0.0)
    if balance <= 0 or points <= 0 or risk <= 0:
        return _round_step(minimum, step)

    per_point = float(tick_value or 0.0)
    if per_point > 0 and tick_size > 0 and point > 0:
        per_point = per_point * (point / tick_size)
    if per_point <= 0:
        per_point = max(0.0, float(contract_size or 1.0)) * point
    if per_point <= 0:
        return _round_step(minimum, step)

    risk_money = balance * (risk / 100.0)
    lots = risk_money / (points * per_point)
    lots = _round_step(lots, step)
    if lots < minimum:
        lots = minimum
    if lots > maximum:
        lots = maximum
    return round(lots, 8)


def risk_cap_breach(
    account_balance: float,
    volume: float,
    distance: float,
    price_value_per_lot: float,
    max_risk_percent: float,
) -> tuple[bool, float, float]:
    """Return ``(breached, risk_usd, cap_usd)`` for a minimum-lot entry.

    Brokers clamp tiny calculated lots up to ``volume_min``. When the
    symbol's stop is wide, that minimum lot can risk far more than the
    configured budget. This guard refuses that entry instead of silently
    over-risking the account.
    """

    balance = float(account_balance or 0.0)
    cap_percent = float(max_risk_percent or 0.0)
    if balance <= 0 or cap_percent <= 0:
        return False, 0.0, 0.0
    risk = (
        max(0.0, float(volume or 0.0))
        * max(0.0, float(distance or 0.0))
        * max(0.0, float(price_value_per_lot or 0.0))
    )
    cap = balance * cap_percent / 100.0
    return risk > cap + 1e-9, risk, cap
