"""Pure-Python indicators.  No TA-Lib, no pandas requirement at runtime."""

from __future__ import annotations

from typing import Iterable, Sequence

from core.models import Candle


def _closes(candles: Sequence[Candle] | Iterable[float]) -> list[float]:
    values: list[float] = []
    for item in candles:
        if isinstance(item, Candle):
            values.append(float(item.close))
        else:
            values.append(float(item))
    return values


def rsi_series(
    candles: Sequence[Candle] | Iterable[float], period: int = 14
) -> list[float | None]:
    """Wilder's RSI aligned with the input closes.

    The first ``period`` entries are ``None``.  A flat series yields 50.0.
    """

    closes = _closes(candles)
    if period < 2:
        raise ValueError("RSI period must be at least 2")
    if len(closes) <= period:
        return [None] * len(closes)

    gains: list[float] = []
    losses: list[float] = []
    for previous, current in zip(closes, closes[1:]):
        delta = current - previous
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))

    def value(avg_gain: float, avg_loss: float) -> float:
        if avg_loss == 0:
            return 100.0 if avg_gain > 0 else 50.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    output: list[float | None] = [None] * len(closes)
    output[period] = value(avg_gain, avg_loss)

    for index in range(period, len(gains)):
        avg_gain = ((avg_gain * (period - 1)) + gains[index]) / period
        avg_loss = ((avg_loss * (period - 1)) + losses[index]) / period
        output[index + 1] = value(avg_gain, avg_loss)

    return output


def atr_series(candles: Sequence[Candle], period: int = 14) -> list[float | None]:
    """Wilder's Average True Range aligned with the input candles."""

    if period < 2:
        raise ValueError("ATR period must be at least 2")
    if len(candles) < period:
        return [None] * len(candles)

    true_ranges: list[float] = []
    for index, candle in enumerate(candles):
        if index == 0:
            true_ranges.append(candle.high - candle.low)
            continue
        previous_close = candles[index - 1].close
        true_ranges.append(
            max(
                candle.high - candle.low,
                abs(candle.high - previous_close),
                abs(candle.low - previous_close),
            )
        )

    output: list[float | None] = [None] * len(candles)
    average = sum(true_ranges[:period]) / period
    output[period - 1] = average

    for index in range(period, len(true_ranges)):
        average = ((average * (period - 1)) + true_ranges[index]) / period
        output[index] = average

    return output


def ema_series(values: Sequence[float], period: int) -> list[float | None]:
    if period < 1:
        raise ValueError("EMA period must be positive")
    if not values:
        return []
    multiplier = 2.0 / (period + 1.0)
    output: list[float | None] = [None] * len(values)
    seed = values[0]
    output[0] = seed
    for index in range(1, len(values)):
        seed = (values[index] - seed) * multiplier + seed
        output[index] = seed
    return output


def last_valid(series: Sequence[float | None]) -> float | None:
    for value in reversed(series):
        if value is not None:
            return float(value)
    return None
