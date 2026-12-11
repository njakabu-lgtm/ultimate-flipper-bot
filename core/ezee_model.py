"""Inference for the Ezee Kits 3H/10M LightGBM bundles.

The bundles were trained per symbol on ten-minute bars and label the next
three hours with a symmetric 1.75 ATR barrier.  ``predict_proba(...)[:, 1]``
is therefore P(TP hit before SL) -- the up-side probability.  The bot uses
that number as the *direction owner* in the swing profile, and as a
re-confirmation vote when a basket is being held or extended.

Two artefact layouts are supported:

* the original joblib pickle: ``{"model": LGBMClassifier, "features": [...]}``
* a native LightGBM pair produced by ``scripts/convert_ezee_models.py``:
  ``<symbol>.txt`` plus ``<symbol>.json`` (features + metadata)

Heavy imports are lazy so Termux, the simulator and the test suite keep
working without ``lightgbm``/``scikit-learn`` installed.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

SYMBOL_ALIASES = {
    "GOLD": "XAUUSD",
    "XAU": "XAUUSD",
    "SILVER": "XAGUSD",
    "XAG": "XAGUSD",
    "SPX": "US500",
    "SP500": "US500",
    "NAS": "US100",
    "NASDAQ": "US100",
    "GER": "GER40",
    "DAX": "GER40",
}

# Brokers append suffixes: EURUSD.pro, XAUUSDm, GBPUSD_raw, EURUSD.a.
_SUFFIX_RE = re.compile(r"[^A-Z]+$")


def normalize_symbol(symbol: str) -> str:
    """Reduce a broker symbol to the code the Ezee models were trained on."""

    raw = (symbol or "").upper().strip()
    if not raw:
        return ""
    letters = re.match(r"[A-Z]+", raw)
    base = letters.group(0) if letters else _SUFFIX_RE.sub("", raw)
    return SYMBOL_ALIASES.get(base, base)


@dataclass
class Prediction:
    symbol: str
    probability: float
    direction: str | None
    reason: str
    features: int = 0
    target: str = ""
    model: str = ""
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "probability": round(self.probability, 4),
            "direction": self.direction,
            "reason": self.reason,
            "features": self.features,
            "target": self.target,
            "model": self.model,
        }


class EzeeModel:
    """One symbol's bundle, loaded on first use."""

    def __init__(
        self,
        symbol: str,
        model_dir: str | Path,
        target: str = "THL_3H",
        candle_timeframe: str = "10M",
    ):
        self.symbol = normalize_symbol(symbol)
        self.model_dir = Path(model_dir)
        self.target = target
        self.candle_timeframe = candle_timeframe
        self._loaded = False
        self._error = ""
        self._model: Any = None
        self._features: list[str] = []
        self._metadata: dict = {}
        self._native = False

    # ------------------------------------------------------------------
    # Artefacts
    # ------------------------------------------------------------------
    @property
    def stem(self) -> str:
        return f"HL_MAIN_{self.target}_{self.candle_timeframe}_{self.symbol}"

    def _candidates(self) -> list[Path]:
        stem = self.stem
        return [
            self.model_dir / f"{stem}_model.pkl",
            self.model_dir / f"{stem}.pkl",
            self.model_dir / f"{self.symbol}.json",
        ]

    @property
    def ready(self) -> bool:
        if not self._loaded:
            self.load()
        return self._model is not None and bool(self._features)

    @property
    def error(self) -> str:
        return self._error

    def load(self) -> bool:
        if self._loaded:
            return self._model is not None
        self._loaded = True
        json_path = self.model_dir / f"{self.symbol}.json"
        txt_path = self.model_dir / f"{self.symbol}.txt"
        if json_path.exists() and txt_path.exists():
            return self._load_native(json_path, txt_path)
        pickle_path = self.model_dir / f"{self.stem}_model.pkl"
        if not pickle_path.exists():
            pickle_path = self.model_dir / f"{self.stem}.pkl"
        if pickle_path.exists():
            return self._load_pickle(pickle_path)
        self._error = "model_missing"
        return False

    def _load_native(self, json_path: Path, txt_path: Path) -> bool:
        try:
            import lightgbm as lgb  # type: ignore

            meta = json.loads(json_path.read_text())
            self._features = [str(name) for name in meta.get("features") or []]
            if not self._features:
                self._error = "features_missing"
                return False
            self._model = lgb.Booster(model_file=str(txt_path))
            self._metadata = meta
            self._native = True
            return True
        except Exception as exc:  # noqa: BLE001
            self._error = f"load_failed:{type(exc).__name__}"
            LOGGER.warning("ezee native load %s failed: %s", self.symbol, exc)
            return False

    def _load_pickle(self, path: Path) -> bool:
        try:
            import joblib  # type: ignore

            bundle = joblib.load(path)
            if not isinstance(bundle, dict):
                self._error = "bundle_not_dict"
                return False
            self._model = bundle.get("model")
            self._features = [str(name) for name in bundle.get("features") or []]
            self._metadata = {
                "target": bundle.get("target"),
                "val_auc": bundle.get("val_auc"),
                "best_iteration": bundle.get("best_iteration"),
            }
            if self._model is None or not self._features:
                self._error = "bundle_incomplete"
                return False
            return True
        except Exception as exc:  # noqa: BLE001
            self._error = f"load_failed:{type(exc).__name__}"
            LOGGER.warning("ezee pickle load %s failed: %s", self.symbol, exc)
            return False

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(
        self,
        frame: Any,
        min_prob: float = 0.55,
    ) -> Prediction:
        if frame is None or getattr(frame, "empty", True):
            return Prediction(
                self.symbol, 0.5, None, "features_unavailable", target=self.target
            )
        if not self.ready:
            return Prediction(
                self.symbol, 0.5, None, self._error or "model_missing",
                target=self.target,
            )
        missing = [name for name in self._features if name not in frame.columns]
        if missing:
            return Prediction(
                self.symbol,
                0.5,
                None,
                f"features_missing:{len(missing)}",
                features=len(self._features),
                target=self.target,
            )
        try:
            row = frame.iloc[[-1]][self._features]
            if self._native:
                raw = self._model.predict(row.to_numpy())
                prob = float(raw[0])
            else:
                prob = float(self._model.predict_proba(row)[0, 1])
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("ezee predict %s failed: %s", self.symbol, exc)
            return Prediction(
                self.symbol, 0.5, None, "predict_failed",
                features=len(self._features), target=self.target,
            )
        prob = min(1.0, max(0.0, prob))
        threshold = float(min_prob)
        direction: str | None = None
        reason = "below_threshold"
        if prob >= threshold:
            direction, reason = "BUY", "model_buy"
        elif prob <= 1.0 - threshold:
            direction, reason = "SELL", "model_sell"
        return Prediction(
            symbol=self.symbol,
            probability=prob,
            direction=direction,
            reason=reason,
            features=len(self._features),
            target=self.target,
            model=self.stem,
            meta=self._metadata,
        )


class EzeeBook:
    """Per-symbol model cache shared by the swing engine."""

    def __init__(
        self,
        model_dir: str | Path = "models/ezee",
        target: str = "THL_3H",
        candle_timeframe: str = "10M",
    ):
        self.model_dir = Path(model_dir)
        self.target = target
        self.candle_timeframe = candle_timeframe
        self._models: dict[str, EzeeModel] = {}

    def model_for(self, symbol: str) -> EzeeModel:
        key = normalize_symbol(symbol)
        if key not in self._models:
            self._models[key] = EzeeModel(
                key, self.model_dir, self.target, self.candle_timeframe
            )
        return self._models[key]

    def predict(
        self, symbol: str, frame: Any, min_prob: float = 0.55
    ) -> Prediction:
        return self.model_for(symbol).predict(frame, min_prob=min_prob)

    def status(self) -> dict[str, dict]:
        return {
            key: {
                "ready": model.ready,
                "error": model.error,
                "features": len(model._features),
            }
            for key, model in self._models.items()
        }
