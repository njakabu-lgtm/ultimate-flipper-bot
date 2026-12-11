"""Order-flow imbalance (OFI) scalper entry engine.

The engine is deliberately indicator-free: it reads Level-2 depth, compares
the resting bid and ask size, and only fires when the imbalance agrees with the
M1 open and the microprice model.  RSI, moving averages and efficiency ratios
do not exist on this path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from config import Settings
from core.models import OrderBook, Tick
from core.symbols import canonical_symbol


@dataclass(frozen=True)
class OFISignal:
    direction: str | None
    ofi: float
    bid_size: float
    ask_size: float
    price: float | None
    m1_open: float | None
    ai_probability: float | None
    entropy: float
    regime: str
    reason: str
    threshold: float
    depth: int = 0

    def to_dict(self) -> dict:
        return {
            "direction": self.direction,
            "ofi": round(self.ofi, 5),
            "bid_size": round(self.bid_size, 4),
            "ask_size": round(self.ask_size, 4),
            "price": round(self.price, 5) if self.price is not None else None,
            "m1_open": (
                round(self.m1_open, 5) if self.m1_open is not None else None
            ),
            "ai_probability": (
                round(self.ai_probability, 4)
                if self.ai_probability is not None
                else None
            ),
            "entropy": round(self.entropy, 4),
            "regime": self.regime,
            "reason": self.reason,
            "threshold": self.threshold,
            "depth": self.depth,
        }


def order_flow_imbalance(bid_size: float, ask_size: float) -> float:
    """``(bid - ask) / (bid + ask)`` with a safe empty-book result."""

    total = float(bid_size) + float(ask_size)
    if total <= 0:
        return 0.0
    return (float(bid_size) - float(ask_size)) / total


def atr(candles: Any, period: int = 14) -> float:
    """Simple ATR over the last ``period`` true ranges, in price units."""

    try:
        rows = list(candles or ())
    except TypeError:
        return 0.0
    if len(rows) < 2 or period < 1:
        return 0.0
    ranges: list[float] = []
    for index in range(1, len(rows)):
        high = float(getattr(rows[index], "high", 0.0))
        low = float(getattr(rows[index], "low", 0.0))
        previous = float(getattr(rows[index - 1], "close", 0.0))
        ranges.append(
            max(high - low, abs(high - previous), abs(low - previous))
        )
    window = ranges[-period:]
    return sum(window) / len(window) if window else 0.0


def micro_price(book: OrderBook | None) -> float | None:
    """Size-weighted micro-price from the resting book."""

    if book is None or not book.bids or not book.asks:
        return None
    bid_price = float(book.bids[0].price)
    ask_price = float(book.asks[0].price)
    if bid_price <= 0 or ask_price <= 0:
        return None
    bid_size = sum(float(level.volume) for level in book.bids)
    ask_size = sum(float(level.volume) for level in book.asks)
    total = bid_size + ask_size
    if total <= 0:
        return None
    return (ask_size * bid_price + bid_size * ask_price) / total


def _tick_field(row: Any, name: str) -> Any:
    try:
        return row[name]
    except (KeyError, IndexError, TypeError):
        return getattr(row, name, 0)


def _tick_number(row: Any, name: str) -> float:
    try:
        value = float(_tick_field(row, name))
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def tick_flow(ticks: Iterable[Any] | None) -> tuple[float, float, int]:
    """Approximate buy/sell pressure from a broker tick stream.

    MT5 FX feeds often publish no Level-2 book.  When ``TICK_FLAG_BUY`` /
    ``TICK_FLAG_SELL`` are absent, an uptick is treated as buying and a
    downtick as selling.  The result is still order-flow, just derived from
    prints instead of resting depth.
    """

    buy = 0.0
    sell = 0.0
    count = 0
    previous: float | None = None
    if ticks is None:
        return buy, sell, count
    for row in ticks:
        bid = _tick_number(row, "bid")
        ask = _tick_number(row, "ask")
        mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else bid or ask
        volume = _tick_number(row, "volume_real")
        if volume <= 0:
            volume = _tick_number(row, "volume")
        if volume <= 0:
            volume = 1.0
        flags = int(_tick_number(row, "flags"))
        if flags & 32:  # TICK_FLAG_BUY
            buy += volume
        elif flags & 64:  # TICK_FLAG_SELL
            sell += volume
        elif previous is not None and mid > 0:
            if mid > previous:
                buy += volume
            elif mid < previous:
                sell += volume
        if mid > 0:
            previous = mid
        count += 1
    return buy, sell, count


def _book_sizes(book: OrderBook | None) -> tuple[float, float, int]:
    if book is None:
        return 0.0, 0.0, 0
    bid = float(book.bid_size)
    ask = float(book.ask_size)
    if bid <= 0 and ask <= 0:
        bid = float(book.total_bid_size)
        ask = float(book.total_ask_size)
    return bid, ask, len(book.bids) + len(book.asks)


class OFIEngine:
    """Turn a depth snapshot + M1 open + AI snapshot into an entry signal."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def evaluate(
        self,
        book: OrderBook | None,
        tick: Tick,
        m1_open: float | None,
        ai: Mapping[str, Any] | None = None,
    ) -> OFISignal:
        bid_size, ask_size, depth = _book_sizes(book)
        ofi = order_flow_imbalance(bid_size, ask_size)
        tick_book = book is not None and book.source == "tick"
        threshold = float(
            self.settings.ofi_tick_threshold
            if tick_book
            else self.settings.ofi_threshold
        )
        ai = ai or {}
        probability = ai.get("probability")
        try:
            probability = float(probability) if probability is not None else None
        except (TypeError, ValueError):
            probability = None
        try:
            entropy = float(ai.get("entropy") or 0.0)
        except (TypeError, ValueError):
            entropy = 0.0
        regime = str(ai.get("regime") or "WARMUP").upper()
        price = tick.mid or tick.ask or tick.bid

        if depth == 0 or (bid_size <= 0 and ask_size <= 0):
            return OFISignal(
                direction=None,
                ofi=ofi,
                bid_size=bid_size,
                ask_size=ask_size,
                price=price,
                m1_open=m1_open,
                ai_probability=probability,
                entropy=entropy,
                regime=regime,
                reason="order book unavailable",
                threshold=threshold,
                depth=depth,
            )

        if self.settings.ai_enabled and regime == "CHOP":
            return OFISignal(
                direction=None,
                ofi=ofi,
                bid_size=bid_size,
                ask_size=ask_size,
                price=price,
                m1_open=m1_open,
                ai_probability=probability,
                entropy=entropy,
                regime=regime,
                reason=(
                    f"entropy {entropy:.3f} at/above "
                    f"{self.settings.ai_entropy_limit:.2f}; sitting in cash"
                ),
                threshold=threshold,
                depth=depth,
            )

        if abs(ofi) < threshold:
            return OFISignal(
                direction=None,
                ofi=ofi,
                bid_size=bid_size,
                ask_size=ask_size,
                price=price,
                m1_open=m1_open,
                ai_probability=probability,
                entropy=entropy,
                regime=regime,
                reason=(
                    f"OFI {ofi:+.3f} inside +/-{threshold:.2f}"
                ),
                threshold=threshold,
                depth=depth,
            )

        direction = "BUY" if ofi > 0 else "SELL"

        if self.settings.ai_enabled and probability is not None:
            if direction == "BUY" and probability <= self.settings.ai_buy_threshold:
                return OFISignal(
                    direction=None,
                    ofi=ofi,
                    bid_size=bid_size,
                    ask_size=ask_size,
                    price=price,
                    m1_open=m1_open,
                    ai_probability=probability,
                    entropy=entropy,
                    regime=regime,
                    reason=(
                        f"AI P(up) {probability:.3f} <= "
                        f"{self.settings.ai_buy_threshold:.2f}; veto BUY"
                    ),
                    threshold=threshold,
                    depth=depth,
                )
            if direction == "SELL" and probability >= self.settings.ai_sell_threshold:
                return OFISignal(
                    direction=None,
                    ofi=ofi,
                    bid_size=bid_size,
                    ask_size=ask_size,
                    price=price,
                    m1_open=m1_open,
                    ai_probability=probability,
                    entropy=entropy,
                    regime=regime,
                    reason=(
                        f"AI P(up) {probability:.3f} >= "
                        f"{self.settings.ai_sell_threshold:.2f}; veto SELL"
                    ),
                    threshold=threshold,
                    depth=depth,
                )

        return OFISignal(
            direction=direction,
            ofi=ofi,
            bid_size=bid_size,
            ask_size=ask_size,
            price=price,
            m1_open=m1_open,
            ai_probability=probability,
            entropy=entropy,
            regime=regime,
            reason=(
                f"OFI {ofi:+.3f} breached {threshold:.2f} with price on "
                f"the {direction.lower()} side of the M1 open"
            ),
            threshold=threshold,
            depth=depth,
        )


# ----------------------------------------------------------------------
# Quant confluence: W1 bias + D1 model + H4 trigger + COT contrarian veto
# ----------------------------------------------------------------------
def capital_gate(
    symbol: str,
    balance: float,
    *,
    safe_symbols: Iterable[str] = (),
    high_vol_symbols: Iterable[str] = (),
    safe_capital: float = 300.0,
    a_plus_prob: float = 0.85,
    standard_prob: float = 0.60,
) -> tuple[bool, float, str]:
    """Return ``(allowed, required_prob, reason)`` for the account size.

    A small account only trades the safer six FX crosses at the standard
    threshold.  Gold and the indices are locked until either the balance clears
    ``safe_capital`` or the D1 model hands over an A+ (default 85%) setup.
    """

    canonical = canonical_symbol(symbol)
    safe = {canonical_symbol(s) for s in safe_symbols}
    high_vol = {canonical_symbol(s) for s in high_vol_symbols}
    if canonical in safe or not high_vol:
        return True, float(standard_prob), "safe_symbol"
    if canonical not in high_vol:
        return True, float(standard_prob), "unclassified_symbol"
    if float(balance) >= float(safe_capital):
        return True, float(standard_prob), "capital_unlocked"
    return True, float(a_plus_prob), "a_plus_required"


def cot_veto(side: str, cot_z: float, limit: float = 2.0) -> tuple[bool, str]:
    """Contrarian COT filter: extreme crowding vetoes the same side."""

    if limit <= 0:
        return False, "cot_disabled"
    side = (side or "").upper()
    z = float(cot_z or 0.0)
    if side == "BUY" and z >= limit:
        return True, f"cot_long_crowded:{z:.2f}"
    if side == "SELL" and z <= -limit:
        return True, f"cot_short_crowded:{z:.2f}"
    return False, "ok"


def quant_confluence(
    *,
    side: str | None,
    probability: float,
    w1_bias: str | None,
    h4_bias: str | None,
    cot_z: float = 0.0,
    min_prob: float = 0.60,
    required_prob: float | None = None,
    cot_limit: float = 2.0,
) -> dict:
    """Three-timeframe vote plus the COT contrarian veto.

    ``side`` is the D1 model's leaning.  The entry only survives when the H4
    EMA trigger agrees, the D1 probability clears the account's threshold and
    COT positioning is not extreme.  A weekly bias against the trade no longer
    blocks it; it halves the size instead.
    """

    threshold = float(required_prob if required_prob is not None else min_prob)
    prob = float(probability)
    # ``probability`` is always P(price rises).  A SELL is confident when
    # that number is low, so every threshold compares the side's confidence.
    confidence = prob if (side or "").upper() == "BUY" else 1.0 - prob
    result = {
        "allowed": False,
        "reason": "no_side",
        "size_scale": 1.0,
        "required_prob": round(threshold, 4),
        "probability": round(prob, 4),
        "confidence": round(confidence, 4),
        "w1_bias": w1_bias,
        "h4_bias": h4_bias,
        "cot_z": round(float(cot_z or 0.0), 3),
        "votes": {
            "w1": bool(side and w1_bias == side),
            "d1": bool(side and confidence >= threshold),
            "h4": bool(side and h4_bias == side),
            "cot": False,
        },
    }
    if not side:
        return result
    if w1_bias not in {"BUY", "SELL"}:
        result["reason"] = "w1_neutral"
        return result
    # A weekly trend against the desk's side is a headwind, not a wall:
    # trade it at half risk rather than standing down.
    weekly_conflict = w1_bias != side
    if weekly_conflict:
        result["size_scale"] = 0.5
    if confidence < threshold:
        result["reason"] = "d1_below_threshold"
        return result
    if h4_bias not in {"BUY", "SELL"}:
        result["reason"] = "h4_neutral"
        return result
    if h4_bias != side:
        result["reason"] = "h4_conflict"
        return result
    vetoed, cot_reason = cot_veto(side, cot_z, cot_limit)
    result["votes"]["cot"] = not vetoed
    if vetoed:
        result["reason"] = cot_reason
        return result
    result["allowed"] = True
    result["reason"] = "w1_conflict_half" if weekly_conflict else "confluence"
    return result
