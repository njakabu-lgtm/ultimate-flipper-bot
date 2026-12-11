"""Feature engineering for the entry model.

Ported from the reference bot's approach (EbrahimAR/AI-Powered-Crypto-Trading-Bot,
MIT) but rebuilt around the fields a spread-and-session market actually needs:
EMA distance in ATR, RSI velocity, Bollinger compression, ATR-normalised
returns and candle anatomy.  Everything is pure Python so the same code runs
on the Windows runner, the VPS and inside the test suite.

None of these values are decisions.  They are the rows the model scores.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Sequence

from core.indicators import atr_series, ema_series, rsi_series

# Order matters: a trained booster binds to this vector positionally.
FEATURE_NAMES: tuple[str, ...] = (
    "ema_dist_atr",
    "ema_slope_atr",
    "rsi",
    "rsi_velocity",
    "bb_width",
    "bb_compression",
    "atr_ratio",
    "ret1_atr",
    "ret3_atr",
    "ret5_atr",
    "range_pos",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
)

MIN_CANDLES = 60


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _value(candle: Any, field: str) -> float:
    if isinstance(candle, dict):
        return float(candle.get(field, 0.0) or 0.0)
    return float(getattr(candle, field, 0.0) or 0.0)


def _time(candle: Any) -> int:
    if isinstance(candle, dict):
        return int(candle.get("time", 0) or 0)
    return int(getattr(candle, "time", 0) or 0)


def build_features(
    candles: Sequence[Any] | None,
    *,
    atr_period: int = 14,
    ema_period: int = 20,
    rsi_period: int = 14,
    bb_period: int = 20,
) -> dict[str, float] | None:
    """Return one feature row, or None while the history is still short."""

    bars = list(candles or [])
    if len(bars) < MIN_CANDLES:
        return None

    closes = [_value(bar, "close") for bar in bars]
    if closes[-1] <= 0:
        return None

    atr = atr_series(bars, atr_period)
    last_atr = atr[-1] if atr else None
    if not last_atr or last_atr <= 0:
        return None

    ema = ema_series(closes, ema_period)
    last_ema = ema[-1] if ema else None
    if last_ema is None:
        return None
    slope_ema = ema[-5] if len(ema) >= 5 else None
    if slope_ema is None:
        return None

    rsi = rsi_series(closes, rsi_period)
    last_rsi = rsi[-1] if rsi else None
    if last_rsi is None:
        return None
    rsi_back = rsi[-4] if len(rsi) >= 4 else None

    window = closes[-bb_period:]
    mid = statistics.fmean(window)
    sigma = statistics.pstdev(window) if len(window) > 1 else 0.0
    width = (4.0 * sigma / mid) if mid > 0 else 0.0
    widths = []
    for end in range(bb_period, len(closes) + 1):
        sample = closes[end - bb_period:end]
        centre = statistics.fmean(sample)
        spread = statistics.pstdev(sample)
        widths.append((4.0 * spread / centre) if centre > 0 else 0.0)
    baseline = statistics.fmean(widths) if widths else width
    compression = width / baseline if baseline > 0 else 1.0

    close = closes[-1]
    bar = bars[-1]
    high = _value(bar, "high")
    low = _value(bar, "low")
    open_price = _value(bar, "open")
    span = max(high - low, 1e-9)

    window_high = max(_value(b, "high") for b in bars[-bb_period:])
    window_low = min(_value(b, "low") for b in bars[-bb_period:])
    range_span = max(window_high - window_low, 1e-9)

    def ret_atr(back: int) -> float:
        if len(closes) <= back:
            return 0.0
        return (close - closes[-1 - back]) / last_atr

    stamp = _time(bar)
    if stamp <= 0:
        hour = 0.0
        dow = 0.0
    else:
        hour = (stamp % 86400) / 3600.0
        dow = ((stamp // 86400) + 4) % 7  # epoch day 0 = Thursday

    features = {
        "ema_dist_atr": (close - last_ema) / last_atr,
        "ema_slope_atr": (last_ema - slope_ema) / last_atr,
        "rsi": last_rsi / 100.0,
        "rsi_velocity": ((last_rsi - (rsi_back or last_rsi)) / 100.0),
        "bb_width": width,
        "bb_compression": compression,
        "atr_ratio": last_atr / close,
        "ret1_atr": ret_atr(1),
        "ret3_atr": ret_atr(3),
        "ret5_atr": ret_atr(5),
        "range_pos": 2.0 * (close - window_low) / range_span - 1.0,
        "body_ratio": (close - open_price) / span,
        "upper_wick_ratio": (high - max(open_price, close)) / span,
        "lower_wick_ratio": (min(open_price, close) - low) / span,
        "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
        "dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
        "dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
    }
    return {
        name: round(_clip(float(features[name]), -50.0, 50.0), 6)
        for name in FEATURE_NAMES
    }


def feature_vector(features: dict[str, float]) -> list[float]:
    """Return the row in the exact order the booster was trained on."""

    return [float(features.get(name, 0.0)) for name in FEATURE_NAMES]
