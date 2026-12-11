"""Long-hold swing mechanics: barrier plan, partial, break-even, trail, adds.

The Ezee pipeline holds a position to a symmetric ATR barrier, banks 40% at
35% of the distance, moves the stop to break-even, then lets the runner
extend.  This module keeps that arithmetic pure so the execution loop stays
boring and the unit tests can pin every number.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SwingPlan:
    side: str
    entry: float
    atr: float
    distance: float
    tp_distance: float
    stop: float
    target: float
    partial_trigger: float

    def to_dict(self) -> dict:
        return {
            "side": self.side,
            "entry": round(self.entry, 5),
            "atr": round(self.atr, 5),
            "distance": round(self.distance, 5),
            "tp_distance": round(self.tp_distance, 5),
            "stop": round(self.stop, 5),
            "target": round(self.target, 5),
            "partial_trigger": round(self.partial_trigger, 5),
        }


def build_plan(
    side: str,
    entry: float,
    atr: float,
    *,
    sl_atr: float = 1.75,
    tp_atr: float = 1.75,
    partial_at: float = 0.35,
) -> SwingPlan:
    """Symmetric barrier plan with the early partial trigger."""

    side = side.upper()
    if side not in {"BUY", "SELL"}:
        raise ValueError(f"invalid side: {side}")
    atr = max(0.0, float(atr))
    distance = atr * float(sl_atr)
    tp_distance = atr * float(tp_atr)
    sign = 1.0 if side == "BUY" else -1.0
    stop = entry - sign * distance
    target = entry + sign * tp_distance
    partial = entry + sign * tp_distance * float(partial_at)
    return SwingPlan(
        side=side,
        entry=float(entry),
        atr=atr,
        distance=distance,
        tp_distance=tp_distance,
        stop=stop,
        target=target,
        partial_trigger=partial,
    )


def partial_trigger_hit(
    side: str, price: float, trigger: float
) -> bool:
    if trigger <= 0:
        return False
    return price >= trigger if side.upper() == "BUY" else price <= trigger


def normalize_volume(
    volume: float,
    *,
    min_lot: float,
    max_lot: float,
    step: float,
) -> float:
    """Floor a volume to the broker's step and clamp it to its limits."""

    volume = float(volume)
    if volume <= 0:
        return 0.0
    step = float(step or 0.0)
    if step > 0:
        volume = _floor(volume, step)
    if max_lot > 0:
        volume = min(volume, float(max_lot))
    if min_lot > 0 and volume < float(min_lot):
        return 0.0
    return round(volume, 8)


def _floor(value: float, step: float) -> float:
    # 1e-9 keeps 0.3/0.1 from flooring to 0.2999999.
    return int((value + 1e-9) // step) * step


def partial_volume(
    volume: float,
    fraction: float,
    *,
    min_lot: float,
    max_lot: float,
    step: float,
) -> float:
    """Volume to close early, never the whole position, never below min lot."""

    volume = float(volume)
    fraction = min(max(float(fraction), 0.0), 0.99)
    if volume <= 0 or fraction <= 0:
        return 0.0
    raw = volume * fraction
    close = normalize_volume(
        raw, min_lot=min_lot, max_lot=max_lot, step=step
    )
    if close <= 0:
        return 0.0
    if close >= volume:
        remainder = normalize_volume(
            volume - close, min_lot=min_lot, max_lot=max_lot, step=step
        )
        if remainder <= 0:
            return 0.0
        close = normalize_volume(
            volume - remainder,
            min_lot=min_lot,
            max_lot=max_lot,
            step=step,
        )
    if close >= volume:
        return 0.0
    return close


def r_multiple(side: str, entry: float, price: float, distance: float) -> float:
    if distance <= 0:
        return 0.0
    sign = 1.0 if side.upper() == "BUY" else -1.0
    return (price - entry) * sign / distance


def breakeven_stop(
    side: str, entry: float, buffer: float = 0.0
) -> float:
    sign = 1.0 if side.upper() == "BUY" else -1.0
    return entry + sign * max(0.0, float(buffer))


def trail_stop(
    side: str,
    price: float,
    atr: float,
    *,
    trail_atr: float,
    current_sl: float,
    entry: float,
) -> float:
    """ATR trail that only ever tightens and only beyond break-even."""

    atr = max(0.0, float(atr))
    distance = atr * float(trail_atr)
    if distance <= 0:
        return 0.0
    side = side.upper()
    if side == "BUY":
        candidate = price - distance
        if candidate <= entry:
            return 0.0
        if current_sl > 0 and candidate <= current_sl:
            return 0.0
        return candidate
    candidate = price + distance
    if candidate >= entry:
        return 0.0
    if current_sl > 0 and candidate >= current_sl:
        return 0.0
    return candidate


def extension_target(
    side: str, entry: float, atr: float, *, extension_atr: float
) -> float:
    sign = 1.0 if side.upper() == "BUY" else -1.0
    return entry + sign * max(0.0, float(atr)) * float(extension_atr)


def should_extend(
    *,
    probability: float,
    side: str,
    min_prob: float,
    price: float,
    target: float,
    extension_target_price: float,
) -> bool:
    """Extend only when the model still leans our way and there is room."""

    if extension_target_price <= 0:
        return False
    if side.upper() == "BUY":
        leaning = probability >= min_prob
        room = extension_target_price > target and price < extension_target_price
    else:
        leaning = probability <= 1.0 - min_prob
        room = extension_target_price < target and price > extension_target_price
    return bool(leaning and room)


def add_allowed(
    *,
    side: str,
    probability: float,
    min_prob: float,
    advanced: float,
    step: float,
    levels: int,
    max_levels: int,
    open_risk: float,
    next_risk: float,
    risk_cap: float,
) -> tuple[bool, str]:
    """Re-confirmation scale-in gate for a held swing basket."""

    if levels >= max_levels:
        return False, "max_levels"
    if step <= 0 or advanced < step:
        return False, "not_advanced"
    if side.upper() == "BUY":
        leaning = probability >= min_prob
    else:
        leaning = probability <= 1.0 - min_prob
    if not leaning:
        return False, "model_disagrees"
    if risk_cap > 0 and open_risk + next_risk > risk_cap:
        return False, "risk_cap"
    return True, "ok"
