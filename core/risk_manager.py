"""Daily drawdown circuit breaker."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from config import Settings


def utc_date(now: datetime | None = None) -> str:
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).date().isoformat()


def utc_iso(now: datetime | None = None) -> str:
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


@dataclass
class DailyState:
    date: str
    start_equity: float = 0.0
    peak_equity: float = 0.0
    drawdown_pct: float = 0.0
    halted: bool = False
    halt_reason: str = ""
    halt_time: str | None = None
    bursts: int = 0

    @classmethod
    def from_dict(cls, raw: dict | None, equity: float = 0.0) -> "DailyState":
        if not isinstance(raw, dict):
            return cls(date=utc_date(), start_equity=equity, peak_equity=equity)
        return cls(
            date=str(raw.get("date") or utc_date()),
            start_equity=float(raw.get("start_equity") or equity or 0.0),
            peak_equity=float(raw.get("peak_equity") or equity or 0.0),
            drawdown_pct=float(raw.get("drawdown_pct") or 0.0),
            halted=bool(raw.get("halted", False)),
            halt_reason=str(raw.get("halt_reason") or ""),
            halt_time=raw.get("halt_time") or None,
            bursts=int(raw.get("bursts") or 0),
        )

    def to_dict(self) -> dict:
        return {
            "date": self.date,
            "start_equity": round(self.start_equity, 2),
            "peak_equity": round(self.peak_equity, 2),
            "drawdown_pct": round(self.drawdown_pct, 2),
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "halt_time": self.halt_time,
            "bursts": self.bursts,
        }


class RiskManager:
    def __init__(self, settings: Settings):
        self.settings = settings

    def roll(
        self, daily: DailyState | None, equity: float, now: datetime | None = None
    ) -> DailyState:
        today = utc_date(now)
        if daily is None:
            return DailyState(
                date=today, start_equity=equity, peak_equity=equity
            )

        if daily.date != today:
            return DailyState(
                date=today, start_equity=equity, peak_equity=equity
            )

        if daily.start_equity <= 0:
            daily.start_equity = equity
        if daily.peak_equity <= 0:
            daily.peak_equity = equity
        daily.peak_equity = max(daily.peak_equity, equity)
        return daily

    def update(
        self, daily: DailyState, equity: float, now: datetime | None = None
    ) -> DailyState:
        daily = self.roll(daily, equity, now)
        daily.peak_equity = max(daily.peak_equity, equity)
        daily.drawdown_pct = self.drawdown_pct(daily, equity)
        return daily

    def drawdown_pct(self, daily: DailyState, equity: float) -> float:
        if daily.start_equity <= 0:
            return 0.0
        loss = daily.start_equity - equity
        if loss <= 0:
            return 0.0
        return (loss / daily.start_equity) * 100.0

    def breached(self, daily: DailyState, equity: float) -> bool:
        return self.drawdown_pct(daily, equity) >= self.settings.max_daily_drawdown

    def halt(self, daily: DailyState, reason: str, now: datetime | None = None) -> DailyState:
        daily.halted = True
        daily.halt_reason = reason
        daily.halt_time = utc_iso(now)
        return daily
