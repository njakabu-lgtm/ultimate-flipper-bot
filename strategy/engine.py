"""The Flipper entry signal: M15 RSI(7) mean reversion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from config import Settings
from core.indicators import atr_series, ema_series, last_valid, rsi_series
from core.models import Candle


@dataclass(frozen=True)
class Signal:
    direction: str | None
    rsi: float | None
    atr: float | None
    price: float | None
    reason: str
    candle_count: int
    timeframe: str = ""
    trend_timeframe: str = ""

    def to_dict(self) -> dict:
        return {
            "direction": self.direction,
            "rsi": round(self.rsi, 2) if self.rsi is not None else None,
            "atr": round(self.atr, 5) if self.atr is not None else None,
            "price": round(self.price, 5) if self.price is not None else None,
            "reason": self.reason,
            "candle_count": self.candle_count,
            "timeframe": self.timeframe,
            "trend_timeframe": self.trend_timeframe,
        }


class FlipperStrategy:
    def __init__(self, settings: Settings):
        self.settings = settings

    def evaluate(
        self,
        candles: Sequence[Candle],
        trend_candles: Sequence[Candle] | None = None,
        timeframe: str | None = None,
        trend_timeframe: str | None = None,
        symbol: str | None = None,
    ) -> Signal:
        label = (timeframe or self.settings.timeframe).upper()
        trend_label = (
            self.settings.trend_timeframe_for(label)
            if trend_timeframe is None
            else (trend_timeframe or "").strip().upper()
        )
        period, oversold, overbought = self.settings.rsi_params_for(
            label, symbol or ""
        )
        # MT5 returns the still-forming bar as the last element.  Trading the
        # previous closed bar keeps the signal stable across the fast scan loop.
        series = candles
        if self.settings.use_closed_candles and len(candles) > 1:
            series = candles[:-1]

        if len(series) <= period:
            return Signal(
                direction=None,
                rsi=None,
                atr=None,
                price=series[-1].close if series else None,
                reason="not enough candles",
                candle_count=len(series),
                timeframe=label,
                trend_timeframe=trend_label,
            )

        closes = [c.close for c in series]
        rsi = last_valid(rsi_series(closes, period))
        atr = last_valid(atr_series(series, self.settings.atr_period))
        price = closes[-1]

        if rsi is None or atr is None:
            return Signal(
                direction=None,
                rsi=rsi,
                atr=atr,
                price=price,
                reason="indicator warm-up incomplete",
                candle_count=len(series),
                timeframe=label,
                trend_timeframe=trend_label,
            )

        if self.settings.entry_mode == "always":
            direction = "BUY" if rsi <= 50.0 else "SELL"
            reason = f"always-in mode: RSI {rsi:.2f} -> {direction}"
        elif self.settings.confirm_reversal:
            previous = last_valid(rsi_series(closes[:-1], period))
            if (
                previous is not None
                and previous <= oversold
                and rsi > oversold
            ):
                direction = "BUY"
                reason = f"RSI {rsi:.2f} crossed back above {oversold:.0f}"
            elif (
                previous is not None
                and previous >= overbought
                and rsi < overbought
            ):
                direction = "SELL"
                reason = f"RSI {rsi:.2f} crossed back below {overbought:.0f}"
            elif rsi < oversold:
                direction = None
                reason = (
                    f"RSI {rsi:.2f} below {oversold:.0f}; waiting for a "
                    "cross back above"
                )
            elif rsi > overbought:
                direction = None
                reason = (
                    f"RSI {rsi:.2f} above {overbought:.0f}; waiting for a "
                    "cross back below"
                )
            else:
                direction = None
                reason = f"RSI {rsi:.2f} inside neutral band"
        elif rsi < oversold:
            direction = "BUY"
            reason = f"RSI {rsi:.2f} below {oversold:.0f}"
        elif rsi > overbought:
            direction = "SELL"
            reason = f"RSI {rsi:.2f} above {overbought:.0f}"
        else:
            direction = None
            reason = f"RSI {rsi:.2f} inside neutral band"

        if direction and trend_label:
            trend_series = list(trend_candles or [])
            if self.settings.use_closed_candles and len(trend_series) > 1:
                trend_series = trend_series[:-1]
            trend_closes = [candle.close for candle in trend_series]
            trend_ema = last_valid(
                ema_series(trend_closes, self.settings.trend_ema_period)
            )
            if trend_ema is None or not trend_closes:
                reason = (
                    f"{trend_label} trend filter "
                    "warm-up incomplete"
                )
                direction = None
            else:
                trend_price = trend_closes[-1]
                aligned = (
                    (direction == "BUY" and trend_price >= trend_ema)
                    or (direction == "SELL" and trend_price <= trend_ema)
                )
                if not aligned:
                    reason = (
                        f"{trend_label} trend filter "
                        f"EMA{self.settings.trend_ema_period}: price "
                        f"{trend_price:.2f} is on the wrong side of "
                        f"{trend_ema:.2f}"
                    )
                    direction = None

        return Signal(
            direction=direction,
            rsi=rsi,
            atr=atr,
            price=price,
            reason=reason,
            candle_count=len(series),
            timeframe=label,
            trend_timeframe=trend_label,
        )
