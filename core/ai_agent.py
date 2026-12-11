"""Microprice inference and entropy regime filter.

The model is intentionally tiny and dependency-free: an online logistic
regression over order-flow, microprice deviation, the last tick return,
spread, a compact candlestick block (body, wicks, 3/5-bar returns, range
position, distance to the 20-bar high/low, slope and volatility), and a
market-structure block (swings, BOS/CHoCH, liquidity sweeps, range position
and multi-timeframe trend).  It learns from every new tick while a daemon
thread refreshes the published probability every ``AI_INTERVAL_MS`` ms.

``P(up)`` is the probability that the mid-price rises over ``AI_LABEL_HORIZON``
observations.  The entropy of the last ``AI_WINDOW`` tick returns decides
whether the market is choppy; when entropy is high the scalper sits in cash and
never leaves a reverse pending order behind.

Weights are migrated, not discarded: if a new release adds structure features,
the old weights are padded with zeros and the sample counter is preserved.
Weights are also kept honest: the learning rate cools with every sample, a small
L2 term pulls unused features toward zero, the envelope is narrow enough to keep
the output calibrated, and a weight that sits on the boundary long enough is
released instead of learning nothing for the rest of the session.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Any, Sequence

from config import Settings
from core.market_structure import STRUCTURE_FEATURE_NAMES, structure_features
from core.models import OrderBook, Tick


def shannon_entropy(values: Sequence[float], bins: int = 8) -> float:
    """Normalised Shannon entropy of a numeric sample in ``[0, 1]``.

    ``0`` means perfectly predictable (all samples in one bin); ``1`` means a
    uniform spread across every bin.
    """

    data = [float(value) for value in values if math.isfinite(float(value))]
    if len(data) < 2 or bins < 2:
        return 0.0
    low = min(data)
    high = max(data)
    if high - low <= 1e-15:
        return 0.0
    width = (high - low) / bins
    counts = [0] * bins
    for value in data:
        index = int((value - low) / width)
        if index >= bins:
            index = bins - 1
        counts[index] += 1
    total = float(len(data))
    entropy = 0.0
    occupied = 0
    for count in counts:
        if count:
            p = count / total
            entropy -= p * math.log2(p)
            occupied += 1
    # Normalise by the outcomes actually present.  A two-state market can be
    # maximally uncertain even though it only fills two of the eight bins.
    ceiling = math.log2(max(2, min(bins, occupied)))
    return max(0.0, min(1.0, entropy / ceiling)) if ceiling else 0.0


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -60.0))
    return z / (1.0 + z)


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# Weight envelope and the number of saturated updates before a weight is
# released.  Without the release the model parks at the boundary and stops
# learning anything at all.
WEIGHT_CLIP = 3.0
PIN_PATIENCE = 400


FEATURE_NAMES = (
    "bias",
    "ofi",
    "micro_dev",
    "tick_ret",
    "spread_bp",
    "body",
    "upper_wick",
    "lower_wick",
    "ret3",
    "ret5",
    "range_pos",
    "dist_high_atr",
    "dist_low_atr",
    "slope_atr",
    "vol_atr",
) + STRUCTURE_FEATURE_NAMES


def _candle_block(candles: Sequence[Any] | None) -> list[float]:
    """Ten structure features from closed M1 candles.

    All values are clipped so a single bad print cannot dominate the dot
    product.  ``candles[-1]`` may still be forming, so the block uses the
    closed history only.
    """
    zeros = [0.0] * 10
    if not candles:
        return zeros
    history = list(candles[:-1]) if len(candles) > 1 else list(candles)
    if not history:
        return zeros
    bar = history[-1]
    high = float(bar.high)
    low = float(bar.low)
    open_ = float(bar.open)
    close = float(bar.close)
    span = max(high - low, 1e-9)
    body = (close - open_) / span
    upper = (high - max(open_, close)) / span
    lower = (min(open_, close) - low) / span

    closes = [float(c.close) for c in history]
    last = closes[-1]
    ret3 = (last / closes[-4] - 1.0) * 10000.0 if len(closes) >= 4 and closes[-4] else 0.0
    ret5 = (last / closes[-6] - 1.0) * 10000.0 if len(closes) >= 6 and closes[-6] else 0.0

    window = history[-20:]
    hi = max(float(c.high) for c in window)
    lo = min(float(c.low) for c in window)
    span20 = max(hi - lo, 1e-9)
    range_pos = 2.0 * (close - lo) / span20 - 1.0

    true_ranges = []
    for index in range(1, len(history)):
        previous = float(history[index - 1].close)
        h = float(history[index].high)
        l = float(history[index].low)
        true_ranges.append(max(h - l, abs(h - previous), abs(l - previous)))
    atr_use = (
        sum(true_ranges[-14:]) / len(true_ranges[-14:])
        if true_ranges
        else span
    )
    atr_use = max(atr_use, span, 1e-9)

    count = min(5, len(closes))
    ys = closes[-count:]
    xs = list(range(count))
    mean_x = sum(xs) / count
    mean_y = sum(ys) / count
    denominator = sum((x - mean_x) ** 2 for x in xs) or 1e-9
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denominator

    return [
        _clip(body, -1.0, 1.0),
        _clip(upper, 0.0, 1.0),
        _clip(lower, 0.0, 1.0),
        _clip(ret3, -5.0, 5.0),
        _clip(ret5, -5.0, 5.0),
        _clip(range_pos, -1.0, 1.0),
        _clip((hi - close) / atr_use, 0.0, 5.0),
        _clip((close - lo) / atr_use, 0.0, 5.0),
        _clip(slope / atr_use, -5.0, 5.0),
        _clip((atr_use / max(close, 1e-9)) * 100.0, 0.0, 5.0),
    ]


class MicropriceAI:
    """Online microprice model with a 500 ms refresh thread."""

    def __init__(self, settings: Settings, logger=None):
        self.settings = settings
        self.logger = logger
        self.window = max(5, int(settings.ai_window))
        self.returns: deque[float] = deque(maxlen=self.window)
        # Bias the initial model toward depth imbalance so it can trade while
        # it is still learning.  Candle and structure weights start at zero
        # and are learned from realised ticks.
        self.weights = [0.0, 2.0, 0.5, 0.5, 0.0] + [
            0.0
        ] * (len(FEATURE_NAMES) - 5)
        self.learning_rate = max(1e-4, float(settings.ai_learning_rate))
        self.min_learning_rate = max(1e-4, float(settings.ai_min_learning_rate))
        self.weight_decay = max(0.0, float(settings.ai_weight_decay))
        self.label_horizon = max(1, int(settings.ai_label_horizon))
        self.probability = 0.5
        self.calibrated = 0.5
        self.entropy = 0.0
        self.regime = "WARMUP"
        self.samples = 0
        self._pending: deque[tuple[list[float], float]] = deque(
            maxlen=self.label_horizon + 1
        )
        self._last_mid = 0.0
        self._pins = [0] * len(self.weights)
        self._structure_features = [0.0] * len(STRUCTURE_FEATURE_NAMES)
        self._features = [1.0] + [0.0] * (len(FEATURE_NAMES) - 1)
        self._lock = threading.RLock()
        # AdaGrad accumulators: one per weight, so a rare-but-informative
        # feature keeps a usable step size even after the global rate cools.
        self._grad_sq = [0.0] * len(self.weights)
        # Platt calibration on the raw logit.  Raw logistic output is
        # monotone but not a probability; this maps it onto realised
        # frequencies without touching the features.
        self._cal_a = 1.0
        self._cal_b = 0.0
        # Rolling self-score.  EWMA so it tracks regime drift instead of
        # averaging over the whole life of the model.
        self._skill_n = 0
        self._brier_ewma = 0.25
        self._logloss_ewma = 0.6931
        self._hit_ewma = 0.5
        # Realised trade results, so the model can report its own edge rather
        # than only its tick-level guess.
        self._trade_n = 0
        self._trade_wins = 0
        self._trade_gross_profit = 0.0
        self._trade_gross_loss = 0.0
        self._trade_net = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if not self.settings.ai_enabled or self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop,
            name="microprice-ai",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        self._thread = None

    def _loop(self) -> None:
        interval = max(0.1, self.settings.ai_interval_ms / 1000.0)
        while not self._stop.wait(interval):
            with self._lock:
                self._refresh_locked()

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------
    def observe(
        self,
        book: OrderBook | None,
        tick: Tick,
        candles: Sequence[Any] | None = None,
        structure: dict[str, Any] | None = None,
    ) -> dict:
        """Feed one depth/tick/candle/structure snapshot and return the view.

        The label is the mid-price move over ``AI_LABEL_HORIZON`` observations,
        not a single tick.  One-second direction is close to coin-flip noise,
        which is what drove every weight into the clip boundary and turned the
        probability into a 0/1 switch.
        """

        mid = float(tick.mid or tick.ask or tick.bid or 0.0)
        with self._lock:
            if mid <= 0:
                return self.snapshot()

            features = self._build_features(
                book, tick, mid, candles, structure
            )
            self._features = features
            # Entropy always watches tick-to-tick returns; only the label uses
            # the longer horizon, otherwise a steady two-sided chop aliases to
            # a flat series and the regime filter goes blind.
            if self._last_mid > 0:
                self.returns.append((mid - self._last_mid) / self._last_mid)
            self._last_mid = mid
            self._pending.append((list(features), mid))

            if len(self._pending) == self.label_horizon + 1:
                old_features, old_mid = self._pending[0]
                change = mid - old_mid
                label = 1.0 if change > 0 else 0.0
                self._learn(old_features, label)
                self.samples += 1

            self._refresh_locked()
            return self.snapshot()

    def _effective_rate(self) -> float:
        """Learning rate that cools as the sample counter grows."""

        decayed = self.learning_rate / (1.0 + self.samples / 2000.0)
        return max(self.min_learning_rate, decayed)

    def _learn(self, features: Sequence[float], label: float) -> None:
        logit = self._dot(features)
        probability = _sigmoid(logit)
        error = label - probability
        rate = self._effective_rate()
        if len(features) > len(self.weights):
            extra = len(features) - len(self.weights)
            self.weights.extend([0.0] * extra)
            self._pins.extend([0] * extra)
            self._grad_sq.extend([0.0] * extra)
        for index, feature in enumerate(features):
            gradient = error * feature
            # RMSprop on the squared gradient.  Lifetime accumulation (plain
            # AdaGrad) over-shrinks a feature that fires every tick and
            # freezes a rare one; the running second moment adapts to recent
            # scale instead, so a rare-but-informative feature (an order-block
            # touch) can reach its true weight while a noisy one is damped.
            self._grad_sq[index] = (
                0.9 * self._grad_sq[index] + 0.1 * gradient * gradient
            )
            adaptive = rate / math.sqrt(self._grad_sq[index] + 1e-6)
            weight = self.weights[index]
            if self.weight_decay:
                # L2 shrink keeps a noisy feature from owning the model.
                weight -= rate * self.weight_decay * weight
            weight += adaptive * gradient
            if abs(weight) >= WEIGHT_CLIP:
                weight = WEIGHT_CLIP if weight > 0 else -WEIGHT_CLIP
                self._pins[index] += 1
                if self._pins[index] >= PIN_PATIENCE:
                    # Pinned weights stop learning; release the grip.
                    weight *= 0.5
                    self._pins[index] = 0
            else:
                self._pins[index] = 0
            self.weights[index] = _clip(weight, -WEIGHT_CLIP, WEIGHT_CLIP)
        self._score(probability, label)
        self._update_calibration(logit, label)

    def _score(self, probability: float, label: float) -> None:
        """Track how good the raw probability actually is.

        Brier and log-loss are proper scoring rules: they punish confident
        mistakes, so the model cannot look good by shouting 0.99 at everything.
        Both are EWMA so a regime change shows up in the score.
        """

        p = _clip(float(probability), 1e-6, 1.0 - 1e-6)
        brier = (p - label) ** 2
        logloss = -(label * math.log(p) + (1.0 - label) * math.log(1.0 - p))
        hit = 1.0 if (p >= 0.5) == (label >= 0.5) else 0.0
        alpha = 0.02
        self._brier_ewma += alpha * (brier - self._brier_ewma)
        self._logloss_ewma += alpha * (logloss - self._logloss_ewma)
        self._hit_ewma += alpha * (hit - self._hit_ewma)
        self._skill_n += 1

    def _update_calibration(self, logit: float, label: float) -> None:
        """Online Platt scaling: map the raw logit onto realised frequency."""

        predicted = _sigmoid(self._cal_a * logit + self._cal_b)
        error = label - predicted
        step = 0.01
        self._cal_a = _clip(self._cal_a + step * error * logit, 0.05, 3.0)
        self._cal_b = _clip(self._cal_b + step * error, -2.0, 2.0)

    def _skill_stats(self) -> dict[str, Any]:
        ready = self._skill_n >= 300 and self._brier_ewma < 0.25
        return {
            "labels": self._skill_n,
            "brier": round(self._brier_ewma, 4),
            "logloss": round(self._logloss_ewma, 4),
            "hit_rate": round(self._hit_ewma, 4),
            "edge": round(2.0 * self._hit_ewma - 1.0, 4),
            "skill": round(1.0 - self._brier_ewma / 0.25, 4),
            "ready": ready,
        }

    def _trade_stats(self) -> dict[str, Any]:
        losses = self._trade_gross_loss
        return {
            "trades": self._trade_n,
            "wins": self._trade_wins,
            "win_rate": round(self._trade_wins / self._trade_n, 4)
            if self._trade_n
            else 0.0,
            "profit_factor": round(
                self._trade_gross_profit / losses, 3
            )
            if losses > 0
            else None,
            "expectancy": round(self._trade_net / self._trade_n, 4)
            if self._trade_n
            else 0.0,
            "net": round(self._trade_net, 2),
        }

    def record_trade(self, profit: float) -> None:
        """Feed a realised basket result back into the model's self-report."""

        try:
            value = float(profit)
        except (TypeError, ValueError):
            return
        with self._lock:
            self._trade_n += 1
            self._trade_net += value
            if value > 0:
                self._trade_wins += 1
                self._trade_gross_profit += value
            else:
                self._trade_gross_loss += abs(value)

    def probability_for_decision(self) -> float:
        """Calibrated probability when the calibration has proven itself."""

        with self._lock:
            if self._skill_n >= 300 and self._brier_ewma < 0.25:
                return self.calibrated
            return self.probability

    def _build_features(
        self,
        book: OrderBook | None,
        tick: Tick,
        mid: float,
        candles: Sequence[Any] | None = None,
        structure: dict[str, Any] | None = None,
    ) -> list[float]:
        bid_size = float(book.bid_size) if book else 0.0
        ask_size = float(book.ask_size) if book else 0.0
        if bid_size <= 0 and ask_size <= 0 and book is not None:
            bid_size = float(book.total_bid_size)
            ask_size = float(book.total_ask_size)
        total = bid_size + ask_size
        ofi = (bid_size - ask_size) / total if total > 0 else 0.0

        spread = max(0.0, float(tick.spread))
        if bid_size > 0 and ask_size > 0 and book is not None:
            microprice = (
                book.best_ask * bid_size + book.best_bid * ask_size
            ) / total
        else:
            microprice = mid
        denominator = max(spread, mid * 1e-6, 1e-9)
        microprice_dev = (microprice - mid) / denominator

        last_return = self.returns[-1] if self.returns else 0.0
        if structure is not None:
            self._structure_features = structure_features(structure)
        return (
            [
                1.0,
                _clip(ofi, -1.0, 1.0),
                _clip(microprice_dev, -5.0, 5.0),
                _clip(last_return * 10_000.0, -5.0, 5.0),
                _clip((spread / max(mid, 1e-9)) * 10_000.0, 0.0, 5.0),
            ]
            + _candle_block(candles)
            + list(self._structure_features)
        )

    def _dot(self, features: Sequence[float]) -> float:
        return sum(
            weight * feature
            for weight, feature in zip(self.weights, features)
        )

    def _refresh_locked(self) -> None:
        logit = self._dot(self._features)
        self.probability = _sigmoid(logit)
        self.calibrated = _sigmoid(self._cal_a * logit + self._cal_b)
        self.entropy = self._sign_entropy()
        ofi = self._features[1] if len(self._features) > 1 else 0.0
        if self.entropy >= self.settings.ai_entropy_limit:
            self.regime = "CHOP"
        elif abs(ofi) >= self.settings.ofi_threshold:
            self.regime = "TREND"
        else:
            self.regime = "RANGE"

    def _sign_entropy(self) -> float:
        """Entropy of return *signs*; trends keep one sign, chops alternate."""

        if len(self.returns) < max(10, self.window // 5):
            return 0.0
        signs = [
            1.0 if value > 0 else -1.0 if value < 0 else 0.0
            for value in self.returns
        ]
        return shannon_entropy(signs)

    # ------------------------------------------------------------------
    # Read-only view
    # ------------------------------------------------------------------
    def load(self, snapshot: dict[str, Any] | None) -> None:
        """Restore weights and samples without ever shrinking the model.

        Older snapshots have fewer weights (the pre-structure model had 15).
        They are padded with zeros so the learned order-flow/candle weights
        survive the upgrade.  New structure weights then learn from new ticks.
        """

        if not isinstance(snapshot, dict):
            return
        with self._lock:
            weights = snapshot.get("weights")
            if isinstance(weights, (list, tuple)):
                cleaned: list[float] = []
                for weight in weights:
                    try:
                        value = float(weight)
                    except (TypeError, ValueError):
                        value = 0.0
                    cleaned.append(value if math.isfinite(value) else 0.0)
                target = len(FEATURE_NAMES)
                cleaned = (cleaned + [0.0] * target)[:target]
                # A weight sitting on the clip boundary has stopped learning.
                # Pull it back to half so the feature can find a new value.
                cleaned = [
                    (WEIGHT_CLIP * 0.5 if weight > 0 else -WEIGHT_CLIP * 0.5)
                    if abs(weight) >= WEIGHT_CLIP * 0.98
                    else weight
                    for weight in cleaned
                ]
                self.weights = cleaned
                self._pins = [0] * len(cleaned)
                self._grad_sq = [0.0] * len(cleaned)
            samples = snapshot.get("samples")
            if isinstance(samples, (int, float)) and samples >= 0:
                self.samples = int(samples)
            calibration = snapshot.get("calibration")
            if isinstance(calibration, dict):
                self._cal_a = _clip(
                    float(calibration.get("a", 1.0) or 1.0), 0.05, 3.0
                )
                self._cal_b = _clip(
                    float(calibration.get("b", 0.0) or 0.0), -2.0, 2.0
                )
            skill = snapshot.get("skill")
            if isinstance(skill, dict):
                self._skill_n = int(skill.get("labels", 0) or 0)
                self._brier_ewma = _clip(
                    float(skill.get("brier", 0.25) or 0.25), 1e-6, 1.0
                )
                self._logloss_ewma = _clip(
                    float(skill.get("logloss", 0.6931) or 0.6931), 1e-6, 5.0
                )
                self._hit_ewma = _clip(
                    float(skill.get("hit_rate", 0.5) or 0.5), 0.0, 1.0
                )
            trades = snapshot.get("trade_skill")
            if isinstance(trades, dict):
                self._trade_n = int(trades.get("trades", 0) or 0)
                self._trade_wins = int(trades.get("wins", 0) or 0)
                self._trade_net = float(trades.get("net", 0.0) or 0.0)
                self._trade_gross_profit = float(
                    trades.get("gross_profit", 0.0) or 0.0
                )
                self._trade_gross_loss = float(
                    trades.get("gross_loss", 0.0) or 0.0
                )
            self._refresh_locked()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            skill = self._skill_stats()
            trades = self._trade_stats()
            return {
                "version": 3,
                "feature_count": len(FEATURE_NAMES),
                "probability": round(self.probability, 5),
                "calibrated_probability": round(self.calibrated, 5),
                "entropy": round(self.entropy, 5),
                "regime": self.regime,
                "samples": self.samples,
                "window": self.window,
                "learning_rate": round(self._effective_rate(), 6),
                "label_horizon": self.label_horizon,
                "weight_decay": self.weight_decay,
                "pinned": sum(1 for pin in self._pins if pin),
                "weights": [round(weight, 4) for weight in self.weights],
                "skill": skill,
                "calibration": {
                    "a": round(self._cal_a, 4),
                    "b": round(self._cal_b, 4),
                    "active": bool(skill["ready"]),
                },
                "trade_skill": {
                    **trades,
                    "gross_profit": round(self._trade_gross_profit, 2),
                    "gross_loss": round(self._trade_gross_loss, 2),
                },
                "features": {
                    name: round(value, 4)
                    for name, value in zip(FEATURE_NAMES, self._features)
                },
                "entropy_limit": self.settings.ai_entropy_limit,
            }

    def probability_of_up(self) -> float:
        with self._lock:
            return self.probability
