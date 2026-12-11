"""Account-growth controller.

The flip engine already decides *direction*.  This module decides *how much*
risk the account can carry, and it learns from every closed cycle.

Two things happen here:

* an online logistic model learns the probability that a cycle closes green
  from the conditions at entry (AI edge, entry count, ATR, spread, risk);
* a deterministic allocator turns that probability, the realised win/loss
  record, the streak and the drawdown from peak into a risk multiplier.

The multiplier is deliberately capped.  It compounds when the account is
making new highs and cutting risk when it gives money back, but it can never
size the account into a single bad cycle.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

FEATURE_NAMES = (
    "bias",
    "ai_edge",
    "entries",
    "atr_norm",
    "spread_norm",
    "risk_norm",
)


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-min(value, 60.0)))
    z = math.exp(max(value, -60.0))
    return z / (1.0 + z)


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class GrowthController:
    """Learned risk allocator for the flip basket cycle."""

    MIN_MULTIPLIER = 0.40
    MAX_MULTIPLIER = 1.50

    def __init__(self) -> None:
        self.learning_rate = 0.12
        # bias, edge, entries, atr, spread, risk
        self.weights = [0.0, 0.8, 0.2, -0.2, -0.3, 0.0]
        self.cycles = 0
        self.wins = 0
        self.losses = 0
        self.gross_profit = 0.0
        self.gross_loss = 0.0
        self.streak = 0
        self.best_streak = 0
        self.worst_streak = 0
        self.peak_balance = 0.0
        self.start_balance = 0.0
        self.last_win_probability = 0.5
        self.last_multiplier = 1.0

    # ------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------
    @staticmethod
    def features(
        ai_probability: float,
        entries: int,
        atr_points: float,
        spread_points: float,
        risk_percent: float,
    ) -> list[float]:
        edge = min(1.0, abs(float(ai_probability) - 0.5) * 2.0)
        return [
            1.0,
            edge,
            min(1.0, max(0, int(entries)) / 10.0),
            min(1.0, max(0.0, float(atr_points)) / 1000.0),
            min(1.0, max(0.0, float(spread_points)) / 100.0),
            min(1.0, max(0.0, float(risk_percent)) / 5.0),
        ]

    def win_probability(self, features: Sequence[float]) -> float:
        dot = sum(
            weight * feature
            for weight, feature in zip(self.weights, features)
        )
        return _sigmoid(dot)

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------
    def record_cycle(
        self,
        profit: float,
        features: Sequence[float],
        balance: float,
    ) -> dict[str, Any]:
        """Learn from one closed basket and return the fresh snapshot."""

        profit = float(profit)
        probability = self.win_probability(features)
        label = 1.0 if profit > 0 else 0.0
        error = label - probability
        for index, feature in enumerate(features):
            weight = self.weights[index] + self.learning_rate * error * feature
            self.weights[index] = _clip(weight, -8.0, 8.0)

        self.cycles += 1
        if profit > 0:
            self.wins += 1
            self.gross_profit += profit
            self.streak = self.streak + 1 if self.streak > 0 else 1
            self.best_streak = max(self.best_streak, self.streak)
        elif profit < 0:
            self.losses += 1
            self.gross_loss += abs(profit)
            self.streak = self.streak - 1 if self.streak < 0 else -1
            self.worst_streak = min(self.worst_streak, self.streak)

        balance = float(balance)
        if self.start_balance <= 0 and balance > 0:
            self.start_balance = balance
        current = self.bot_equity(balance)
        if current > self.peak_balance:
            self.peak_balance = current
        self.last_win_probability = round(probability, 5)
        return self.snapshot(balance)

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------
    def bot_equity(self, account_balance: float) -> float:
        """Equity of the bot's own curve, ignoring non-bot positions.

        The account balance swings with trades the bot does not own.  The
        growth allocator must only react to the bot's realised cycle P/L.
        """
        account_balance = float(account_balance)
        if self.start_balance <= 0 and account_balance > 0:
            self.start_balance = account_balance
        if self.start_balance > 0:
            return (
                self.start_balance
                + self.gross_profit
                - self.gross_loss
            )
        return account_balance

    def multiplier(self, balance: float) -> float:
        balance = float(balance)
        if balance > self.peak_balance:
            self.peak_balance = balance

        multiplier = 1.0

        # Drawdown brake: give back 2% and risk starts shrinking; at 10%
        # the allocator is down to roughly half size.
        if self.peak_balance > 0 and balance > 0:
            drawdown = max(
                0.0, (self.peak_balance - balance) / self.peak_balance
            )
            if drawdown > 0.02:
                multiplier *= max(0.45, 1.0 - drawdown * 5.5)

        # Learned edge: 50% win probability is neutral, 65% is +15%.
        multiplier *= 0.75 + 0.5 * self.last_win_probability

        # Streak: press winners gently, cut losers faster.
        if self.streak > 0:
            multiplier *= 1.0 + min(0.20, 0.04 * self.streak)
        elif self.streak < 0:
            multiplier *= max(0.60, 1.0 + 0.06 * self.streak)

        # Profit factor: only reward a proven positive expectancy.
        if self.gross_loss > 0:
            profit_factor = self.gross_profit / self.gross_loss
            if profit_factor > 1.2:
                multiplier *= 1.0 + min(
                    0.20, (profit_factor - 1.2) * 0.20
                )

        return _clip(
            multiplier, self.MIN_MULTIPLIER, self.MAX_MULTIPLIER
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def snapshot(self, balance: float = 0.0) -> dict[str, Any]:
        current = self.bot_equity(balance)
        multiplier = self.multiplier(current)
        self.last_multiplier = round(multiplier, 4)
        win_rate = (
            self.wins / self.cycles * 100.0 if self.cycles else 0.0
        )
        profit_factor = (
            self.gross_profit / self.gross_loss
            if self.gross_loss > 0
            else (float("inf") if self.gross_profit > 0 else 0.0)
        )
        growth = (
            (current / self.start_balance - 1.0) * 100.0
            if self.start_balance > 0 and current > 0
            else 0.0
        )
        return {
            "cycles": self.cycles,
            "wins": self.wins,
            "losses": self.losses,
            "win_rate": round(win_rate, 2),
            "gross_profit": round(self.gross_profit, 2),
            "gross_loss": round(self.gross_loss, 2),
            "profit_factor": (
                round(profit_factor, 3)
                if math.isfinite(profit_factor)
                else 99.0
            ),
            "streak": self.streak,
            "best_streak": self.best_streak,
            "worst_streak": self.worst_streak,
            "peak_balance": round(self.peak_balance, 2),
            "start_balance": round(self.start_balance, 2),
            "growth_pct": round(growth, 2),
            "win_probability": round(self.last_win_probability, 4),
            "last_win_probability": round(self.last_win_probability, 4),
            "multiplier": self.last_multiplier,
            "weights": [round(weight, 4) for weight in self.weights],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": list(self.weights),
            "cycles": self.cycles,
            "wins": self.wins,
            "losses": self.losses,
            "gross_profit": self.gross_profit,
            "gross_loss": self.gross_loss,
            "streak": self.streak,
            "best_streak": self.best_streak,
            "worst_streak": self.worst_streak,
            "peak_balance": self.peak_balance,
            "start_balance": self.start_balance,
            "last_win_probability": self.last_win_probability,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "GrowthController":
        controller = cls()
        if not isinstance(raw, dict):
            return controller
        weights = raw.get("weights")
        if isinstance(weights, list) and len(weights) == len(controller.weights):
            controller.weights = [
                _clip(float(value), -8.0, 8.0) for value in weights
            ]
        for name in (
            "cycles",
            "wins",
            "losses",
            "streak",
            "best_streak",
            "worst_streak",
        ):
            try:
                setattr(controller, name, int(raw.get(name, 0) or 0))
            except (TypeError, ValueError):
                pass
        for name in (
            "gross_profit",
            "gross_loss",
            "peak_balance",
            "start_balance",
        ):
            try:
                setattr(controller, name, float(raw.get(name, 0.0) or 0.0))
            except (TypeError, ValueError):
                pass
        raw_probability = raw.get(
            "last_win_probability", raw.get("win_probability")
        )
        if raw_probability is not None:
            try:
                controller.last_win_probability = float(raw_probability)
            except (TypeError, ValueError):
                controller.last_win_probability = 0.5
        if not 0.0 <= controller.last_win_probability <= 1.0:
            controller.last_win_probability = 0.5
        return controller
