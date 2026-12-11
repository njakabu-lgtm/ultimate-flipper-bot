"""Price-structure engine for the GOLD flip bot.

The bot used to look at the last candle and call that a trend.  That is not
structure.  Structure is the sequence of confirmed swing highs and swing lows,
the break of those swings, and the difference between a real break and a wick
that takes liquidity and closes back inside the range.

This module is deliberately stateless: every call receives the candle history
and returns a snapshot.  The AI can therefore recover the full structure after
a restart by simply re-reading the candles, while the learned weights live in
``state.json``.

Definitions used here:

* swing high/low: a confirmed fractal (``swing_strength`` bars on the left,
  one confirmation bar on the right) for the live break state machine; a
  stricter two-sided fractal is kept for the swing list
* BOS: a close through the most recent unbroken swing in the current direction
* CHoCH: a close through the swing that protected the previous direction
* sweep / fake break: a wick through a prior swing that closes back inside
* range: the high/low envelope of the lookback window

The one-bar right confirmation matters: if the break bar itself is allowed to
confirm the swing, a close through a low also makes that low a lower low and
the CHoCH disappears.  The break must be measured against a swing that existed
before the break.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence


STRUCTURE_FEATURE_NAMES = (
    "m1_trend_score",
    "m1_bos",
    "m1_choch",
    "m1_sweep",
    "m1_dist_high_atr",
    "m1_dist_low_atr",
    "m1_range_pos",
    "m1_range_width_atr",
    "m1_trend_up",
    "m1_trend_down",
    "m1_bars_since_high",
    "m1_bars_since_low",
    "m5_trend_score",
    "m15_trend_score",
    "mtf_alignment",
    # Smart-money block: premium/discount, order blocks, fair value gaps.
    "m1_pd_pos",
    "m1_pd_premium",
    "m1_pd_discount",
    "m1_ob_bull",
    "m1_ob_bear",
    "m1_ob_dist_atr",
    "m1_fvg_bull",
    "m1_fvg_bear",
    "m1_fvg_dist_atr",
)

# Minimum body/gap sizes, expressed in ATR, so a doji or a one-tick seam does
# not get promoted to an institutional zone.
OB_MIN_BODY_ATR = 0.30
FVG_MIN_GAP_ATR = 0.10
OB_LOOKBACK = 30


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


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _atr(bars: Sequence[Any], period: int) -> float:
    if not bars:
        return 0.0
    ranges: list[float] = []
    for index in range(1, len(bars)):
        previous = _value(bars[index - 1], "close")
        high = _value(bars[index], "high")
        low = _value(bars[index], "low")
        ranges.append(max(high - low, abs(high - previous), abs(low - previous)))
    if not ranges:
        high = _value(bars[-1], "high")
        low = _value(bars[-1], "low")
        return max(high - low, 0.0)
    window = ranges[-max(1, period) :]
    return sum(window) / len(window)


def _ema(values: Sequence[float], period: int) -> float:
    if not values:
        return 0.0
    period = max(1, period)
    alpha = 2.0 / (period + 1.0)
    value = values[0]
    for sample in values[1:]:
        value = alpha * sample + (1.0 - alpha) * value
    return value


@dataclass(frozen=True)
class Swing:
    index: int
    price: float
    kind: str  # "high" or "low"


@dataclass
class StructureSnapshot:
    trend: str = "RANGE"
    trend_score: float = 0.0
    bos: int = 0
    choch: int = 0
    sweep: int = 0
    fake_break: bool = False
    event: str = "NONE"
    event_age: int = 0
    close: float = 0.0
    atr: float = 0.0
    swing_high: float | None = None
    swing_low: float | None = None
    swing_high_index: int | None = None
    swing_low_index: int | None = None
    bars_since_high: int = 0
    bars_since_low: int = 0
    range_high: float | None = None
    range_low: float | None = None
    range_pos: float = 0.0
    range_width_atr: float = 0.0
    dist_high_atr: float = 0.0
    dist_low_atr: float = 0.0
    sweep_level: float | None = None
    sweep_age: int = 0
    swing_highs: list[float] = field(default_factory=list)
    swing_lows: list[float] = field(default_factory=list)
    smc: dict[str, Any] = field(default_factory=dict)
    bars: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "trend": self.trend,
            "trend_score": round(self.trend_score, 3),
            "bos": self.bos,
            "choch": self.choch,
            "sweep": self.sweep,
            "fake_break": self.fake_break,
            "event": self.event,
            "event_age": self.event_age,
            "close": round(self.close, 4),
            "atr": round(self.atr, 4),
            "swing_high": (
                round(self.swing_high, 4)
                if self.swing_high is not None
                else None
            ),
            "swing_low": (
                round(self.swing_low, 4)
                if self.swing_low is not None
                else None
            ),
            "bars_since_high": self.bars_since_high,
            "bars_since_low": self.bars_since_low,
            "range_high": (
                round(self.range_high, 4)
                if self.range_high is not None
                else None
            ),
            "range_low": (
                round(self.range_low, 4)
                if self.range_low is not None
                else None
            ),
            "range_pos": round(self.range_pos, 3),
            "range_width_atr": round(self.range_width_atr, 3),
            "dist_high_atr": round(self.dist_high_atr, 3),
            "dist_low_atr": round(self.dist_low_atr, 3),
            "sweep_level": (
                round(self.sweep_level, 4)
                if self.sweep_level is not None
                else None
            ),
            "sweep_age": self.sweep_age,
            "swing_highs": [round(value, 4) for value in self.swing_highs],
            "swing_lows": [round(value, 4) for value in self.swing_lows],
            "smc": self.smc,
            "bars": self.bars,
        }


def _pivots(
    bars: Sequence[Any],
    strength: int,
    right_strength: int | None = None,
) -> list[Swing]:
    strength = max(1, int(strength))
    right = max(1, int(right_strength or strength))
    pivots: list[Swing] = []
    for index in range(strength, len(bars) - right):
        high = _value(bars[index], "high")
        low = _value(bars[index], "low")
        left_highs = [
            _value(bars[offset], "high")
            for offset in range(index - strength, index)
        ]
        right_highs = [
            _value(bars[offset], "high")
            for offset in range(index + 1, index + right + 1)
        ]
        left_lows = [
            _value(bars[offset], "low")
            for offset in range(index - strength, index)
        ]
        right_lows = [
            _value(bars[offset], "low")
            for offset in range(index + 1, index + right + 1)
        ]
        if high >= max(left_highs) and high > max(right_highs):
            pivots.append(Swing(index=index, price=high, kind="high"))
        if low <= min(left_lows) and low < min(right_lows):
            pivots.append(Swing(index=index, price=low, kind="low"))
    return pivots


def _fallback_trend(
    bars: Sequence[Any], atr_value: float
) -> tuple[str, float]:
    closes = [_value(bar, "close") for bar in bars]
    if len(closes) < 5:
        return "RANGE", 0.0
    fast = _ema(closes, min(10, len(closes)))
    slow = _ema(closes, min(30, len(closes)))
    score = (fast - slow) / max(atr_value, 1e-9)
    score = _clip(score, -3.0, 3.0)
    if score > 0.20:
        return "UP", score
    if score < -0.20:
        return "DOWN", score
    return "RANGE", score


def _suffix_extreme(bars: Sequence[Any], field: str, mode: str) -> list[float]:
    """Rolling extreme over ``bars[i:]`` for every index, in one pass.

    The order-block mitigation test and the fair-value-gap fill test both ask
    "what did price do *after* this bar?"  Computing the suffix once keeps the
    whole SMC pass linear instead of quadratic.
    """

    total = len(bars)
    out = [0.0] * total
    acc: float | None = None
    for index in range(total - 1, -1, -1):
        value = _value(bars[index], field)
        if acc is None:
            acc = value
        elif mode == "min":
            acc = min(acc, value)
        else:
            acc = max(acc, value)
        out[index] = acc
    return out


def _dealing_range(
    latest_high: Swing | None,
    latest_low: Swing | None,
    range_high: float,
    range_low: float,
    close: float,
) -> dict[str, Any]:
    """Premium / equilibrium / discount inside the current dealing range.

    The range is drawn between the last confirmed swing high and swing low,
    which is the ICT construction.  If either swing is missing, the lookback
    envelope is used instead.
    """

    if latest_high is not None and latest_low is not None:
        top = latest_high.price
        bottom = latest_low.price
    else:
        top, bottom = range_high, range_low
    if top <= bottom:
        top, bottom = range_high, range_low
    span = max(top - bottom, 1e-9)
    pos = _clip(2.0 * (close - bottom) / span - 1.0, -1.0, 1.0)
    if pos > 0.15:
        zone = "PREMIUM"
    elif pos < -0.15:
        zone = "DISCOUNT"
    else:
        zone = "EQUILIBRIUM"
    return {
        "high": round(top, 4),
        "low": round(bottom, 4),
        "equilibrium": round((top + bottom) / 2.0, 4),
        "pos": round(pos, 3),
        "zone": zone,
    }


def _order_block(
    bars: Sequence[Any],
    atr_value: float,
    break_index: int,
    side: str,
    current_close: float,
    suffix_min_close: Sequence[float],
    suffix_max_close: Sequence[float],
) -> dict[str, Any] | None:
    """Last opposing candle before a displacement that broke structure.

    Bullish block: the last down-close candle before the up break.  Bearish
    block: the last up-close candle before the down break.  The zone is the
    candle body; the wick extreme is carried separately.  A block is
    *mitigated* once price closes back through it, and mitigated blocks are
    skipped in favour of the most recent clean one.
    """

    if break_index <= 1 or not bars:
        return None
    start = max(1, break_index - OB_LOOKBACK)
    fallback: dict[str, Any] | None = None
    for index in range(break_index - 1, start - 1, -1):
        open_ = _value(bars[index], "open")
        close = _value(bars[index], "close")
        high = _value(bars[index], "high")
        low = _value(bars[index], "low")
        if side == "bull" and close >= open_:
            continue
        if side == "bear" and close <= open_:
            continue
        top = max(open_, close)
        bottom = min(open_, close)
        if top - bottom < OB_MIN_BODY_ATR * atr_value:
            continue
        last = len(bars) - 1
        if side == "bull":
            mitigated = suffix_min_close[index + 1 : last + 1]
            was_mitigated = bool(mitigated) and min(mitigated) < bottom
            distance = (current_close - (top + bottom) / 2.0) / max(atr_value, 1e-9)
        else:
            mitigated = suffix_max_close[index + 1 : last + 1]
            was_mitigated = bool(mitigated) and max(mitigated) > top
            distance = ((top + bottom) / 2.0 - current_close) / max(atr_value, 1e-9)
        block = {
            "side": side,
            "top": round(top, 4),
            "bottom": round(bottom, 4),
            "mid": round((top + bottom) / 2.0, 4),
            "wick": round(low if side == "bull" else high, 4),
            "index": index,
            "age": last - index,
            "mitigated": was_mitigated,
            "dist_atr": round(_clip(distance, -10.0, 10.0), 3),
        }
        if fallback is None:
            fallback = block
        if not was_mitigated:
            return block
    return fallback


def _fair_value_gap(
    bars: Sequence[Any],
    atr_value: float,
    side: str,
    suffix_min_low: Sequence[float],
    suffix_max_high: Sequence[float],
) -> dict[str, Any] | None:
    """Most recent unmitigated three-candle imbalance on one side."""

    if len(bars) < 3:
        return None
    minimum = FVG_MIN_GAP_ATR * atr_value
    last = len(bars) - 1
    most_recent: dict[str, Any] | None = None
    latest_open: dict[str, Any] | None = None
    for index in range(2, len(bars)):
        high_two = _value(bars[index - 2], "high")
        low_two = _value(bars[index - 2], "low")
        high_now = _value(bars[index], "high")
        low_now = _value(bars[index], "low")
        if side == "bull":
            if low_now - high_two <= minimum:
                continue
            top, bottom = low_now, high_two
            after = suffix_min_low[index + 1 : last + 1]
            touched = min(after) if after else top
            filled = bool(after) and touched <= bottom
            fill = 0.0 if not after else _clip((top - touched) / (top - bottom), 0.0, 1.0)
        else:
            if low_two - high_now <= minimum:
                continue
            top, bottom = low_two, high_now
            after = suffix_max_high[index + 1 : last + 1]
            touched = max(after) if after else bottom
            filled = bool(after) and touched >= top
            fill = 0.0 if not after else _clip((touched - bottom) / (top - bottom), 0.0, 1.0)
        gap = {
            "side": side,
            "top": round(top, 4),
            "bottom": round(bottom, 4),
            "ce": round((top + bottom) / 2.0, 4),
            "index": index,
            "age": last - index,
            "filled": filled,
            "fill": round(fill, 3),
        }
        most_recent = gap
        if not filled:
            latest_open = gap
    return latest_open or most_recent


def _smc_block(
    bars: Sequence[Any],
    atr_value: float,
    latest_high: Swing | None,
    latest_low: Swing | None,
    range_high: float,
    range_low: float,
    close: float,
    last_up_break: int,
    last_down_break: int,
) -> dict[str, Any]:
    """Assemble the smart-money view: PD array, order blocks, imbalances."""

    suffix_min_low = _suffix_extreme(bars, "low", "min")
    suffix_max_high = _suffix_extreme(bars, "high", "max")
    suffix_min_close = _suffix_extreme(bars, "close", "min")
    suffix_max_close = _suffix_extreme(bars, "close", "max")
    pd = _dealing_range(latest_high, latest_low, range_high, range_low, close)
    blocks = {
        "bull": _order_block(
            bars,
            atr_value,
            last_up_break,
            "bull",
            close,
            suffix_min_close,
            suffix_max_close,
        ),
        "bear": _order_block(
            bars,
            atr_value,
            last_down_break,
            "bear",
            close,
            suffix_min_close,
            suffix_max_close,
        ),
    }
    gaps = {
        "bull": _fair_value_gap(
            bars, atr_value, "bull", suffix_min_low, suffix_max_high
        ),
        "bear": _fair_value_gap(
            bars, atr_value, "bear", suffix_min_low, suffix_max_high
        ),
    }

    # One-glance confluence: where price sits in the dealing range, plus which
    # live zones are close enough to matter.  Positive leans long, negative
    # leans short.  This is exposed for judgement; the learner consumes the
    # individual features above.
    score = 0.0
    if pd["zone"] == "DISCOUNT":
        score += 1.0
    elif pd["zone"] == "PREMIUM":
        score -= 1.0
    for side, sign in (("bull", 1.0), ("bear", -1.0)):
        block = blocks[side]
        if block and not block["mitigated"] and abs(block["dist_atr"]) <= 2.0:
            score += sign
    bull_gap = gaps["bull"]
    if bull_gap and not bull_gap["filled"] and close >= bull_gap["ce"]:
        score += 0.5
    bear_gap = gaps["bear"]
    if bear_gap and not bear_gap["filled"] and close <= bear_gap["ce"]:
        score -= 0.5
    score = _clip(score, -3.0, 3.0)
    return {
        "pd": pd,
        "order_blocks": blocks,
        "fvg": gaps,
        "confluence": {
            "score": round(score, 2),
            "bias": "BUY" if score >= 1.0 else "SELL" if score <= -1.0 else None,
        },
    }


def analyze_structure(
    candles: Sequence[Any] | None,
    *,
    swing_strength: int = 2,
    lookback: int = 120,
    atr_period: int = 14,
    closed_only: bool = True,
    event_ttl: int = 10,
    sweep_lookback: int = 3,
) -> StructureSnapshot:
    """Return a full structure snapshot for one timeframe.

    ``closed_only`` drops the final (possibly still forming) candle.  The live
    bot passes the raw MT5 history, where the last bar is still open, so the
    default is ``True``.  Tests can set it to ``False`` to include every bar.
    """

    bars = list(candles or [])
    if closed_only and len(bars) > 1:
        bars = bars[:-1]
    if not bars:
        return StructureSnapshot()

    strength = max(1, int(swing_strength))
    window = max(10, int(lookback))
    bars = bars[-window:]
    if len(bars) < 5:
        return StructureSnapshot(bars=len(bars))

    atr_value = max(_atr(bars, atr_period), 1e-9)
    signal_right = 1
    signal_pivots = _pivots(
        bars, strength, right_strength=signal_right
    )
    clean_pivots = _pivots(bars, strength)
    signal_highs = [
        pivot for pivot in signal_pivots if pivot.kind == "high"
    ]
    signal_lows = [
        pivot for pivot in signal_pivots if pivot.kind == "low"
    ]
    clean_highs = [
        pivot for pivot in clean_pivots if pivot.kind == "high"
    ]
    clean_lows = [
        pivot for pivot in clean_pivots if pivot.kind == "low"
    ]

    # Walk the bars in order, activating confirmed pivots and recording the
    # first close beyond each unbroken level.  This is the BOS/CHoCH state
    # machine used by structure traders: a break in the same direction as the
    # last break is a BOS, an opposite break is a CHoCH.
    up_level: float | None = None
    down_level: float | None = None
    up_broken = True
    down_broken = True
    direction = 0
    last_event = "NONE"
    last_event_index = -1
    last_bos = 0
    last_choch = 0
    pivot_cursor = 0
    last_up_break = -1
    last_down_break = -1

    for index in range(len(bars)):
        while (
            pivot_cursor < len(signal_pivots)
            and signal_pivots[pivot_cursor].index + signal_right <= index
        ):
            pivot = signal_pivots[pivot_cursor]
            if pivot.kind == "high":
                up_level = pivot.price
                up_broken = False
            else:
                down_level = pivot.price
                down_broken = False
            pivot_cursor += 1

        close = _value(bars[index], "close")
        if up_level is not None and not up_broken and close > up_level:
            kind = "CHOCH" if direction < 0 else "BOS"
            last_event = f"{kind}_UP"
            last_event_index = index
            last_bos = 1 if kind == "BOS" else 0
            last_choch = 1 if kind == "CHOCH" else 0
            direction = 1
            last_up_break = index
            up_broken = True
        if down_level is not None and not down_broken and close < down_level:
            kind = "CHOCH" if direction > 0 else "BOS"
            last_event = f"{kind}_DOWN"
            last_event_index = index
            last_bos = -1 if kind == "BOS" else 0
            last_choch = -1 if kind == "CHOCH" else 0
            direction = -1
            last_down_break = index
            down_broken = True

    latest_close = _value(bars[-1], "close")
    fallback_trend, fallback_score = _fallback_trend(bars, atr_value)
    if direction > 0:
        trend = "UP"
    elif direction < 0:
        trend = "DOWN"
    else:
        trend = fallback_trend
    trend_score = fallback_score if direction == 0 else _clip(
        fallback_score * 0.5 + direction * 1.5, -3.0, 3.0
    )

    latest_high = signal_highs[-1] if signal_highs else None
    latest_low = signal_lows[-1] if signal_lows else None
    range_high = max(_value(bar, "high") for bar in bars)
    range_low = min(_value(bar, "low") for bar in bars)
    range_span = max(range_high - range_low, 1e-9)
    range_pos = 2.0 * (latest_close - range_low) / range_span - 1.0
    # Range width in ATR grows linearly with the lookback window and quietly
    # saturates the feature vector on gold (a 20-point range over a 2-point
    # ATR reads as 10, which swamps the logit and acts as a hidden constant
    # bias).  Compress it so the feature carries shape, not scale.
    range_width_atr = math.log1p(
        max(range_high - range_low, 0.0) / max(atr_value, 1e-9)
    )

    swing_high = latest_high.price if latest_high else range_high
    swing_low = latest_low.price if latest_low else range_low
    bars_since_high = (
        len(bars) - 1 - latest_high.index if latest_high else len(bars)
    )
    bars_since_low = (
        len(bars) - 1 - latest_low.index if latest_low else len(bars)
    )
    dist_high_atr = max(0.0, (swing_high - latest_close) / atr_value)
    dist_low_atr = max(0.0, (latest_close - swing_low) / atr_value)

    # Sweep / fake break: a wick through a confirmed swing that closes back
    # inside.  This is the exact pattern that made the old bot buy a range
    # high and get stopped on the reversal.
    sweep = 0
    sweep_level: float | None = None
    sweep_age = 0
    sweep_index = -1
    start = max(0, len(bars) - max(1, int(sweep_lookback)))
    for index in range(start, len(bars)):
        bar_high = _value(bars[index], "high")
        bar_low = _value(bars[index], "low")
        close = _value(bars[index], "close")
        span = max(bar_high - bar_low, 1e-9)
        close_pos = (close - bar_low) / span
        prior_highs = [
            pivot.price
            for pivot in signal_highs
            if pivot.index + signal_right <= index
        ]
        prior_lows = [
            pivot.price
            for pivot in signal_lows
            if pivot.index + signal_right <= index
        ]
        if prior_highs:
            level = prior_highs[-1]
            if bar_high > level and close < level and close_pos <= 0.5:
                sweep = -1
                sweep_level = level
                sweep_index = index
        if prior_lows:
            level = prior_lows[-1]
            if bar_low < level and close > level and close_pos >= 0.5:
                sweep = 1
                sweep_level = level
                sweep_index = index

    if sweep_index > last_event_index:
        last_event = "SWEEP_HIGH" if sweep < 0 else "SWEEP_LOW"
        last_event_index = sweep_index
    sweep_age = (
        len(bars) - 1 - sweep_index if sweep_index >= 0 else 0
    )
    event_age = (
        len(bars) - 1 - last_event_index if last_event_index >= 0 else 0
    )
    if event_age > max(1, int(event_ttl)):
        last_bos = 0
        last_choch = 0
        sweep = 0
        sweep_age = 0

    smc = _smc_block(
        bars,
        atr_value,
        latest_high,
        latest_low,
        range_high,
        range_low,
        latest_close,
        last_up_break,
        last_down_break,
    )

    return StructureSnapshot(
        trend=trend,
        trend_score=trend_score,
        bos=last_bos,
        choch=last_choch,
        sweep=sweep,
        fake_break=sweep != 0,
        event=last_event,
        event_age=event_age,
        close=latest_close,
        atr=atr_value,
        swing_high=swing_high,
        swing_low=swing_low,
        swing_high_index=latest_high.index if latest_high else None,
        swing_low_index=latest_low.index if latest_low else None,
        bars_since_high=bars_since_high,
        bars_since_low=bars_since_low,
        range_high=range_high,
        range_low=range_low,
        range_pos=range_pos,
        range_width_atr=range_width_atr,
        dist_high_atr=dist_high_atr,
        dist_low_atr=dist_low_atr,
        sweep_level=sweep_level,
        sweep_age=sweep_age,
        swing_highs=[
            pivot.price for pivot in (clean_highs or signal_highs)[-6:]
        ],
        swing_lows=[
            pivot.price for pivot in (clean_lows or signal_lows)[-6:]
        ],
        smc=smc,
        bars=len(bars),
    )


def combine_structure(
    m1: StructureSnapshot | None,
    m5: StructureSnapshot | None = None,
    m15: StructureSnapshot | None = None,
    h1: StructureSnapshot | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Merge timeframes into one bias for the bot and the AI.

    ``weights`` is supplied by the timeframe council.  When it is absent the
    book defaults are used, which keeps historical callers and tests stable.
    M1 is a trigger view and never carries alignment on its own; M5, M15 and
    H1 are the structural owners.
    """

    book = {"m1": 0.10, "m5": 0.35, "m15": 0.25, "h1": 0.30}
    if weights:
        for key in book:
            try:
                book[key] = float(weights.get(key, book[key]))
            except (TypeError, ValueError):
                pass

    parts: list[tuple[StructureSnapshot, float]] = []
    if m1 is not None:
        parts.append((m1, book["m1"]))
    if m5 is not None:
        parts.append((m5, book["m5"]))
    if m15 is not None:
        parts.append((m15, book["m15"]))
    if h1 is not None:
        parts.append((h1, book["h1"]))

    score = 0.0
    for snapshot, weight in parts:
        if snapshot.trend == "UP":
            score += weight
        elif snapshot.trend == "DOWN":
            score -= weight

    core = [
        snapshot.trend
        for snapshot in (m5, m15, h1)
        if snapshot is not None and snapshot.bars > 0
    ]
    if not core:
        core = [
            snapshot.trend
            for snapshot, _ in parts
            if snapshot.bars > 0
        ]
    aligned = bool(core) and len(set(core)) == 1 and core[0] != "RANGE"
    if abs(score) >= 0.55:
        trend = "UP" if score > 0 else "DOWN"
    elif aligned:
        trend = core[0]
    elif core and all(value == "RANGE" for value in core):
        trend = "RANGE"
    else:
        trend = "MIXED"

    sweep = 0
    for snapshot, _ in parts:
        if snapshot.sweep:
            sweep = snapshot.sweep
            break

    event = m1.event if m1 is not None else "NONE"
    return {
        "trend": trend,
        "bias": "BUY" if trend == "UP" else "SELL" if trend == "DOWN" else None,
        "score": round(score, 3),
        "weights": {key: round(value, 2) for key, value in book.items()},
        "alignment": aligned,
        "sweep": sweep,
        "fake_break": sweep != 0,
        "event": event,
        "m1": m1.to_dict() if m1 is not None else {},
        "m5": m5.to_dict() if m5 is not None else {},
        "m15": m15.to_dict() if m15 is not None else {},
        "h1": h1.to_dict() if h1 is not None else {},
    }


def structure_features(structure: dict[str, Any] | None) -> list[float]:
    """Feature vector for the online model.  Missing structure is neutral."""

    if not structure:
        return [0.0] * len(STRUCTURE_FEATURE_NAMES)
    m1 = structure.get("m1") or {}
    m5 = structure.get("m5") or {}
    m15 = structure.get("m15") or {}
    smc = m1.get("smc") or {}
    pd = smc.get("pd") or {}
    blocks = smc.get("order_blocks") or {}
    gaps = smc.get("fvg") or {}
    close = float(m1.get("close") or 0.0)
    atr = float(m1.get("atr") or 0.0) or 1e-9

    def _live(block: dict[str, Any] | None) -> dict[str, Any] | None:
        if not block or block.get("mitigated"):
            return None
        return block

    bull_ob = _live(blocks.get("bull"))
    bear_ob = _live(blocks.get("bear"))
    ob_distance = 0.0
    live_obs = [block for block in (bull_ob, bear_ob) if block]
    if live_obs:
        nearest = min(
            live_obs,
            key=lambda block: abs(float(block.get("dist_atr") or 0.0)),
        )
        ob_distance = _clip(float(nearest.get("dist_atr") or 0.0), -5.0, 5.0)

    bull_fvg = gaps.get("bull")
    bear_fvg = gaps.get("bear")
    fvg_distance = 0.0
    live_gaps = [gap for gap in (bull_fvg, bear_fvg) if gap]
    if live_gaps:
        nearest_gap = min(
            live_gaps,
            key=lambda gap: abs(close - float(gap.get("ce") or 0.0)),
        )
        fvg_distance = _clip(
            (close - float(nearest_gap.get("ce") or 0.0)) / atr, -5.0, 5.0
        )

    pd_pos = _clip(float(pd.get("pos") or 0.0), -1.0, 1.0)
    return [
        _clip(float(m1.get("trend_score") or 0.0), -3.0, 3.0),
        float(m1.get("bos") or 0),
        float(m1.get("choch") or 0),
        float(m1.get("sweep") or 0),
        _clip(float(m1.get("dist_high_atr") or 0.0), 0.0, 5.0),
        _clip(float(m1.get("dist_low_atr") or 0.0), 0.0, 5.0),
        _clip(float(m1.get("range_pos") or 0.0), -1.0, 1.0),
        _clip(float(m1.get("range_width_atr") or 0.0), 0.0, 10.0),
        1.0 if m1.get("trend") == "UP" else 0.0,
        1.0 if m1.get("trend") == "DOWN" else 0.0,
        _clip(float(m1.get("bars_since_high") or 0) / 50.0, 0.0, 1.0),
        _clip(float(m1.get("bars_since_low") or 0) / 50.0, 0.0, 1.0),
        _clip(float(m5.get("trend_score") or 0.0), -3.0, 3.0),
        _clip(float(m15.get("trend_score") or 0.0), -3.0, 3.0),
        1.0 if structure.get("alignment") else 0.0,
        pd_pos,
        1.0 if pd.get("zone") == "PREMIUM" else 0.0,
        1.0 if pd.get("zone") == "DISCOUNT" else 0.0,
        1.0 if bull_ob else 0.0,
        1.0 if bear_ob else 0.0,
        ob_distance,
        1.0 if bull_fvg else 0.0,
        1.0 if bear_fvg else 0.0,
        fvg_distance,
    ]
