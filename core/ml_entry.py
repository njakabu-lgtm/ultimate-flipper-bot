"""LightGBM entry gate.

The model answers one question: given the current feature row and the
direction the structure wants, what is the probability this trade reaches its
labelled target before it reaches the labelled stop?  It never picks a side.
It can only approve or veto the side the structure already chose.

LightGBM is an optional dependency.  When it is missing, or the artefact has
not been trained yet, :meth:`decide` reports ``model_missing`` so the caller
can choose between structural fallback and standing down.  A missing model is
never treated as an approval.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from core.features import FEATURE_NAMES, feature_vector


class EntryModel:
    """A thin, failure-tolerant wrapper around a trained booster."""

    def __init__(
        self,
        path: str = "models/entry_lgbm.txt",
        min_prob: float = 0.60,
        booster: Any | None = None,
    ):
        self.path = path
        self.min_prob = float(min_prob)
        self._booster = booster
        self._load_attempted = booster is not None
        self._load_error: str | None = None
        self._order: list[str] = list(FEATURE_NAMES)

    @property
    def ready(self) -> bool:
        if self._booster is None and not self._load_attempted:
            self._load()
        return self._booster is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _load(self) -> None:
        self._load_attempted = True
        if not self.path:
            self._load_error = "no path"
            return
        if not Path(self.path).exists():
            self._load_error = "model_missing"
            return
        try:
            import lightgbm as lgb  # type: ignore
        except Exception as exc:  # noqa: BLE001 - optional dependency
            self._load_error = f"lightgbm unavailable: {exc}"
            return
        try:
            self._booster = lgb.Booster(model_file=self.path)
            names = getattr(self._booster, "feature_name", None)
            if callable(names):
                trained = list(names())
                if trained:
                    self._order = trained
        except Exception as exc:  # noqa: BLE001 - corrupt artefact
            self._load_error = f"load failed: {exc}"
            return
        self._load_error = None

    def probability_up(self, features: dict[str, float]) -> float | None:
        """Probability the UP label is realised for this row."""

        if not self.ready:
            return None
        row = [float(features.get(name, 0.0)) for name in self._order]
        try:
            prediction = self._booster.predict([row])
        except Exception as exc:  # noqa: BLE001 - never kill the loop
            self._load_error = f"predict failed: {exc}"
            return None
        try:
            value = float(prediction[0])
        except (TypeError, IndexError, ValueError):
            return None
        return max(0.0, min(1.0, value))

    def decide(
        self,
        features: dict[str, float] | None,
        direction: str,
        min_prob: float | None = None,
    ) -> tuple[bool, str, float | None]:
        """Return ``(allowed, reason, probability)`` for the wanted side."""

        if features is None:
            return False, "features_short", None
        if not self.ready:
            return False, "model_missing", None
        threshold = self.min_prob if min_prob is None else float(min_prob)
        up = self.probability_up(features)
        if up is None:
            return False, "model_error", None
        prob = up if str(direction).upper() == "BUY" else 1.0 - up
        if prob < threshold:
            return False, "ml_low_probability", prob
        return True, "ok", prob


def ai_gate(
    prob_up: float,
    direction: str,
    min_prob: float,
    ready: bool = True,
    trusted: bool = True,
) -> tuple[bool, str, float | None]:
    """Score the online MicropriceAI for the wanted side.

    ``prob_up`` is the calibrated probability of the next move being up.
    The gate asks only whether the wanted side clears the threshold; the
    side itself came from H1 structure.
    """

    if not ready:
        return False, "ai_warming_up", None
    if not trusted:
        return False, "ai_untrusted", None
    wanted = float(prob_up) if str(direction).upper() == "BUY" else 1.0 - float(prob_up)
    wanted = max(0.0, min(1.0, wanted))
    if wanted < float(min_prob):
        return False, "ai_low_probability", wanted
    return True, "ai_ok", wanted


def load_metadata(path: str) -> dict:
    """Read the sidecar JSON written by the trainer, if present."""

    sidecar = os.path.splitext(path)[0] + ".json"
    try:
        with open(sidecar, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}
