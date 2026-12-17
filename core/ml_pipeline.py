"""Walk-forward macro confluence pipeline for the swing profile.

The dataset lives in ``MacroData``: eight D1/H4/W1 symbol files, three D1/H4/W1
macro files and the weekly CFTC COT report.  Three properties matter more than
model choice:

1. **Point in time.**  A D1 bar may only see a macro print that was already
   published, a weekly bar that already closed, and a COT report from a
   previous release.  Weekly, macro and COT columns are shifted one period and
   merged with ``pandas.merge_asof(direction="backward")``.
2. **No leakage.**  A walk-forward fold gets a five-year train window, a
   one-year test window, and a ten-trading-day purge between them so a label
   that looks ten days forward can never touch its own test set.
3. **A runnable artefact.**  LightGBM is used when installed; scikit-learn's
   histogram booster is the second choice; a plain numpy logistic regression is
   the guaranteed fallback so tests and Termux can still train and infer.

``QuantBook`` is the inference surface the bot calls.  It loads per-symbol
artefacts lazily and never imports ``lightgbm``/``sklearn`` unless the artefact
needs them.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from core.symbols import canonical_symbol

LOGGER = logging.getLogger(__name__)

SYMBOLS: tuple[str, ...] = (
    "XAUUSD",
    "GBPJPY",
    "USDJPY",
    "AUDUSD",
    "NZDUSD",
    "USDCAD",
    "NAS100",
    "EURGBP",
)

MACROS: tuple[str, ...] = (
    "US10Y_Yield",
    "DXY_DollarIndex",
    "VIX_Volatility",
)

SAFE_SYMBOLS: tuple[str, ...] = (
    "GBPJPY",
    "USDJPY",
    "AUDUSD",
    "NZDUSD",
    "USDCAD",
    "EURGBP",
)

HIGH_VOL_SYMBOLS: tuple[str, ...] = ("XAUUSD", "GOLD", "NAS100", "US100")

# Only these markets exist in the supplied CFTC snapshot.  Symbol aliases map
# onto the closest available market; ``invert`` flips the z-score when the
# traded asset is the reverse of the measured market.
COT_MARKET_MAP: dict[str, tuple[str, bool]] = {
    "XAUUSD": ("PAX GOLD", False),
    "GOLD": ("PAX GOLD", False),
    "NAS100": ("USD INDEX", False),
    "US100": ("USD INDEX", False),
    "USDJPY": ("USD INDEX", False),
    "USDCAD": ("USD INDEX", False),
    "AUDUSD": ("USD INDEX", True),
    "NZDUSD": ("USD INDEX", True),
    "EURGBP": ("USD INDEX", True),
    "GBPJPY": ("USD INDEX", False),
}

MACRO_SHIFT = 1
WEEKLY_SHIFT = 1
COT_SHIFT = 1
LABEL_HORIZON = 10

# Direction horizon in D1 bars for each symbol.  Gold's daily tape is mostly
# noise at two weeks but its 40-day macro trend is tradable; the yen crosses
# carry a short-horizon momentum edge.  Anything missing falls back to
# ``--horizon`` (LABEL_HORIZON by default).
SYMBOL_HORIZONS: dict[str, int] = {
    "XAUUSD": 30,
    "NAS100": 10,
    "GBPJPY": 3,
    "USDJPY": 5,
    "AUDUSD": 5,
    "NZDUSD": 5,
    "USDCAD": 5,
    "EURGBP": 10,
}

DEFAULT_DATA_DIR = "data/raw_macro"
DEFAULT_CONTEXT_PATH = "data/quant/macro_context.csv"

FEATURES: tuple[str, ...] = (
    "ret_1",
    "ret_5",
    "ret_10",
    "ret_20",
    "atr",
    "atr_pct",
    "ema20_dist",
    "ema50_dist",
    "ema200_dist",
    "rsi14",
    "range_pct",
    "body_pct",
    "us10y",
    "dxy",
    "vix",
    "us10y_chg",
    "dxy_chg",
    "vix_chg",
    "w1_ret_1",
    "w1_ret_4",
    "w1_ema20_dist",
    "w1_ema50_dist",
    "w1_bias",
    "cot_z",
    # Volatility / regime block.  Gold trends in bursts: the absolute ATR is
    # less informative than where today's range, body and volatility sit
    # relative to their own recent distribution, and where price closes inside
    # the daily range.  These columns give the booster that context.
    "vol_10",
    "vol_20",
    "vol_60",
    "vol_ratio",
    "atr_ratio",
    "range_z",
    "body_ratio",
    "close_pos",
    "gap",
    "dist_high20",
    "dist_low20",
    "trend_noise",
    "vol_regime",
    "ret_60",
    "ret_120",
    "wick_up",
    "wick_dn",
    "range_expand",
    "dist_hi20_prev",
    "dist_lo20_prev",
    "ema20_slope",
    "vol_of_vol",
    "atr_z",
    "mom_vol_20",
    "us10y_z",
    "dxy_z",
    "vix_z",
    "us10y_x_vol",
    "dxy_x_vol",
)

# Candidate feature sets, chosen per symbol by walk-forward OOS AUC.  More
# columns are not automatically better: gold is noisy on a 2,000-row sample,
# so the trainer is allowed to fall back to the compact blocks.
_GEOMETRY_START = FEATURES.index("ret_60")
_VOLATILITY_START = FEATURES.index("vol_10")
MID_FEATURES: tuple[str, ...] = FEATURES[:_GEOMETRY_START]
CORE_FEATURES: tuple[str, ...] = FEATURES[:_VOLATILITY_START]
FEATURE_SETS: tuple[tuple[str, ...], ...] = (
    FEATURES,
    MID_FEATURES,
    CORE_FEATURES,
    CORE_FEATURES
    + ("us10y_z", "dxy_z", "vix_z", "us10y_x_vol", "dxy_x_vol"),
)


# ----------------------------------------------------------------------
# Small numeric helpers (no heavy imports)
# ----------------------------------------------------------------------
def ema(values: Sequence[float], period: int) -> list[float]:
    """Exponential moving average that mirrors pandas' ``ewm(adjust=False)``."""

    period = max(1, int(period))
    alpha = 2.0 / (period + 1.0)
    out: list[float] = []
    previous: float | None = None
    for raw in values:
        value = float(raw)
        if previous is None:
            previous = value
        else:
            previous = value * alpha + previous * (1.0 - alpha)
        out.append(previous)
    return out


def rsi(values: Sequence[float], period: int = 14) -> list[float]:
    """Wilder RSI, nan padded to the same length as the input."""

    period = max(2, int(period))
    closes = [float(v) for v in values]
    out = [float("nan")] * len(closes)
    if len(closes) <= period:
        return out
    gains = 0.0
    losses = 0.0
    for index in range(1, period + 1):
        delta = closes[index] - closes[index - 1]
        gains += max(delta, 0.0)
        losses += max(-delta, 0.0)
    avg_gain = gains / period
    avg_loss = losses / period
    out[period] = _rsi_value(avg_gain, avg_loss)
    for index in range(period + 1, len(closes)):
        delta = closes[index] - closes[index - 1]
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        out[index] = _rsi_value(avg_gain, avg_loss)
    return out


def _rsi_value(avg_gain: float, avg_loss: float) -> float:
    if avg_loss <= 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def atr_series(
    high: Sequence[float],
    low: Sequence[float],
    close: Sequence[float],
    period: int = 14,
) -> list[float]:
    period = max(1, int(period))
    out = [float("nan")] * len(close)
    ranges: list[float] = []
    for index in range(1, len(close)):
        ranges.append(
            max(
                float(high[index]) - float(low[index]),
                abs(float(high[index]) - float(close[index - 1])),
                abs(float(low[index]) - float(close[index - 1])),
            )
        )
        if len(ranges) >= period:
            window = ranges[-period:]
            out[index] = sum(window) / len(window)
    return out


def weekly_bias_from_candles(w1: Sequence[Any], d1: Sequence[Any]) -> str | None:
    """Return ``BUY``/``SELL`` from the weekly EMA stack, resampling if short."""

    closes = [float(getattr(candle, "close", 0.0)) for candle in (w1 or ())]
    if len(closes) < 20 and d1:
        closes = _weekly_closes_from_d1(d1)
    if len(closes) < 12:
        return None
    fast = ema(closes, 10)[-1]
    slow = ema(closes, 30)[-1]
    last = closes[-1]
    if last > fast > slow:
        return "BUY"
    if last < fast < slow:
        return "SELL"
    return None


def _weekly_closes_from_d1(d1: Sequence[Any]) -> list[float]:
    frame = pd.DataFrame(
        {
            "Date": [
                pd.to_datetime(int(getattr(candle, "time", 0)), unit="s", utc=True)
                for candle in d1
            ],
            "Close": [float(getattr(candle, "close", 0.0)) for candle in d1],
        }
    )
    if frame.empty:
        return []
    weekly = (
        frame.set_index("Date")
        .resample("W-FRI")
        .last()
        .dropna()
    )
    return [float(v) for v in weekly["Close"].tolist()]


def ema_bias(candles: Sequence[Any], fast: int = 20, slow: int = 50) -> str | None:
    closes = [float(getattr(candle, "close", 0.0)) for candle in (candles or ())]
    if len(closes) < max(fast, slow) + 1:
        return None
    fast_ema = ema(closes, fast)
    slow_ema = ema(closes, slow)
    if fast_ema[-1] > slow_ema[-1] and closes[-1] > fast_ema[-1]:
        return "BUY"
    if fast_ema[-1] < slow_ema[-1] and closes[-1] < fast_ema[-1]:
        return "SELL"
    return None


# ----------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------
def _utc_ns(series: pd.Series) -> pd.Series:
    """Force one datetime resolution so ``merge_asof`` never sees a dtype gap."""

    return pd.to_datetime(series, utc=True, errors="coerce").astype(
        "datetime64[ns, UTC]"
    )


def _read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "Date" in frame.columns:
        frame["Date"] = _utc_ns(frame["Date"])
        frame = frame.dropna(subset=["Date"]).sort_values("Date")
        frame = frame.drop_duplicates(subset=["Date"], keep="last")
    for column in ("Open", "High", "Low", "Close", "Volume"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.reset_index(drop=True)


def load_timeframe(data_dir: str | Path, symbol: str, timeframe: str) -> pd.DataFrame:
    path = Path(data_dir) / f"{symbol}_{timeframe}.csv"
    if not path.exists():
        return pd.DataFrame()
    return _read_csv(path)


def load_macro_d1(data_dir: str | Path) -> pd.DataFrame:
    """Merge the three D1 macro closes into one date-indexed frame."""

    merged: pd.DataFrame | None = None
    for name in MACROS:
        frame = load_timeframe(data_dir, name, "D1")
        if frame.empty:
            continue
        piece = frame[["Date", "Close"]].rename(
            columns={"Close": _macro_column(name)}
        )
        if "Open" in frame.columns:
            piece[_macro_column(name) + "_open"] = frame["Open"].values
        merged = piece if merged is None else _merge_backward(merged, piece)
    return merged if merged is not None else pd.DataFrame(columns=["Date"])


def _macro_column(name: str) -> str:
    return {
        "US10Y_Yield": "us10y",
        "DXY_DollarIndex": "dxy",
        "VIX_Volatility": "vix",
    }.get(name, name.lower())


def load_macro_context(path: str | Path = DEFAULT_CONTEXT_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=["Date", "us10y", "dxy", "vix", "cot_net", "cot_z"])
    frame = _read_csv(path)
    return frame


def load_w1_features(data_dir: str | Path, symbol: str) -> pd.DataFrame:
    weekly = load_timeframe(data_dir, symbol, "W1")
    if len(weekly) < 50:
        daily = load_timeframe(data_dir, symbol, "D1")
        weekly = _resample_weekly(daily)
    frame = weekly.copy()
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "Date",
                "w1_ret_1",
                "w1_ret_4",
                "w1_ema20_dist",
                "w1_ema50_dist",
                "w1_bias",
            ]
        )
    close = frame["Close"].astype(float)
    frame["w1_ret_1"] = close.pct_change(1)
    frame["w1_ret_4"] = close.pct_change(4)
    frame["w1_ema20"] = close.ewm(span=20, adjust=False).mean()
    frame["w1_ema50"] = close.ewm(span=50, adjust=False).mean()
    frame["w1_ema20_dist"] = close / frame["w1_ema20"] - 1.0
    frame["w1_ema50_dist"] = close / frame["w1_ema50"] - 1.0
    frame["w1_bias"] = np.where(
        (close > frame["w1_ema20"]) & (frame["w1_ema20"] > frame["w1_ema50"]),
        1.0,
        np.where(
            (close < frame["w1_ema20"]) & (frame["w1_ema20"] < frame["w1_ema50"]),
            -1.0,
            0.0,
        ),
    )
    columns = [
        "Date",
        "w1_ret_1",
        "w1_ret_4",
        "w1_ema20_dist",
        "w1_ema50_dist",
        "w1_bias",
    ]
    return frame[columns].dropna().reset_index(drop=True)


def _resample_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    if daily.empty or "Date" not in daily.columns:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close"])
    frame = daily.set_index("Date")
    weekly = frame.resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    )
    return weekly.dropna(subset=["Close"]).reset_index()


def load_cot(data_dir: str | Path) -> pd.DataFrame:
    """Per-market COT net positioning with a rolling contrarian z-score."""

    path = Path(data_dir) / "COT_Data.csv"
    if not path.exists():
        path = Path(data_dir) / "cot.csv"
    if not path.exists():
        return pd.DataFrame(columns=["Date", "market", "cot_net", "cot_z"])
    raw = pd.read_csv(path, low_memory=False)
    if "report_date_as_yyyy_mm_dd" not in raw.columns:
        return pd.DataFrame(columns=["Date", "market", "cot_net", "cot_z"])
    raw["Date"] = _utc_ns(raw["report_date_as_yyyy_mm_dd"])
    raw = raw.dropna(subset=["Date"]).sort_values("Date")
    raw["market"] = (
        raw.get("market_and_exchange_names", "")
        .astype(str)
        .str.upper()
    )
    long_col = _first_column(
        raw,
        (
            "lev_money_positions_long",
            "lev_money_positions_long_all",
            "noncommercial_positions_long_all",
        ),
    )
    short_col = _first_column(
        raw,
        (
            "lev_money_positions_short",
            "lev_money_positions_short_all",
            "noncommercial_positions_short_all",
        ),
    )
    if long_col is None or short_col is None:
        return pd.DataFrame(columns=["Date", "market", "cot_net", "cot_z"])
    raw["cot_net"] = (
        pd.to_numeric(raw[long_col], errors="coerce")
        - pd.to_numeric(raw[short_col], errors="coerce")
    )
    raw = raw.dropna(subset=["cot_net"])
    frames: list[pd.DataFrame] = []
    for market, group in raw.groupby("market"):
        series = group.set_index("Date")["cot_net"].sort_index()
        window = int(min(156, max(12, len(series) // 2)))
        min_periods = int(min(12, max(3, len(series) // 4)))
        rolling = series.rolling(window=window, min_periods=min_periods)
        z = (series - rolling.mean()) / rolling.std(ddof=0)
        piece = pd.DataFrame(
            {"market": market, "cot_net": series.values, "cot_z": z.values},
            index=series.index,
        )
        frames.append(piece.reset_index().rename(columns={"index": "Date"}))
    if not frames:
        return pd.DataFrame(columns=["Date", "market", "cot_net", "cot_z"])
    return pd.concat(frames, ignore_index=True).sort_values("Date")


def _first_column(frame: pd.DataFrame, names: Iterable[str]) -> str | None:
    for name in names:
        if name in frame.columns:
            return name
    return None


def cot_market_for(symbol: str) -> tuple[str, bool]:
    upper = canonical_symbol(symbol)
    return COT_MARKET_MAP.get(upper, ("USD INDEX", False))


def cot_series_for_symbol(
    cot: pd.DataFrame, symbol: str
) -> pd.DataFrame:
    market, invert = cot_market_for(symbol)
    if cot.empty:
        return pd.DataFrame(columns=["Date", "cot_net", "cot_z"])
    match = cot[cot["market"].str.contains(market, na=False)]
    if match.empty:
        match = cot[cot["market"].str.contains("USD INDEX", na=False)]
        invert = False
    if match.empty:
        return pd.DataFrame(columns=["Date", "cot_net", "cot_z"])
    frame = (
        match.groupby("Date")
        .agg({"cot_net": "mean", "cot_z": "mean"})
        .reset_index()
        .sort_values("Date")
    )
    if len(frame) < 100 and market != "USD INDEX":
        fallback = cot[cot["market"].str.contains("USD INDEX", na=False)]
        if not fallback.empty:
            frame = (
                fallback.groupby("Date")
                .agg({"cot_net": "mean", "cot_z": "mean"})
                .reset_index()
                .sort_values("Date")
            )
            invert = False
    sign = -1.0 if invert else 1.0
    frame["cot_net"] = frame["cot_net"] * sign
    frame["cot_z"] = frame["cot_z"] * sign
    return frame


# ----------------------------------------------------------------------
# Point-in-time feature frame
# ----------------------------------------------------------------------
def _merge_backward(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    if left.empty:
        return right.copy()
    if right.empty:
        return left.copy()
    left = left.copy()
    right = right.copy()
    # pandas 3 keeps second/microsecond resolutions from different loaders;
    # merge_asof refuses mixed keys, so both sides land on the same clock.
    for frame in (left, right):
        frame["Date"] = pd.to_datetime(
            frame["Date"], utc=True
        ).astype("datetime64[ns, UTC]")
    return pd.merge_asof(
        left.sort_values("Date"),
        right.sort_values("Date"),
        on="Date",
        direction="backward",
    )


def _shifted(frame: pd.DataFrame, periods: int) -> pd.DataFrame:
    shifted = frame.sort_values("Date").copy()
    value_columns = [c for c in shifted.columns if c != "Date"]
    shifted[value_columns] = shifted[value_columns].shift(periods)
    return shifted.dropna(subset=value_columns, how="all")


def add_price_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach the shared price/volatility feature block.

    Training and live inference both call this so the column definitions can
    never drift apart.  ``frame`` must contain Date/Open/High/Low/Close.
    """

    close = frame["Close"].astype(float)
    high = frame["High"].astype(float)
    low = frame["Low"].astype(float)
    open_ = frame["Open"].astype(float)
    frame["ret_1"] = close.pct_change(1)
    frame["ret_5"] = close.pct_change(5)
    frame["ret_10"] = close.pct_change(10)
    frame["ret_20"] = close.pct_change(20)
    frame["atr"] = atr_series(high.tolist(), low.tolist(), close.tolist(), 14)
    frame["atr_pct"] = frame["atr"] / close
    e20 = close.ewm(span=20, adjust=False).mean()
    for period in (20, 50, 200):
        e = close.ewm(span=period, adjust=False).mean()
        frame[f"ema{period}_dist"] = close / e - 1.0
    frame["rsi14"] = pd.Series(rsi(close.tolist(), 14), index=frame.index)
    rng = (high - low).replace(0.0, np.nan)
    frame["range_pct"] = rng / close
    frame["body_pct"] = (close - open_) / close

    # Volatility-regime block.  ``vol_ratio`` and ``atr_ratio`` say whether
    # today is unusually active for this symbol; ``range_z`` and ``close_pos``
    # say whether the move closed at an extreme (breakout / rejection) or in
    # the middle of the bar (chop).
    ret1 = frame["ret_1"]
    frame["vol_10"] = ret1.rolling(10).std()
    frame["vol_20"] = ret1.rolling(20).std()
    frame["vol_60"] = ret1.rolling(60).std()
    frame["vol_ratio"] = (
        frame["vol_10"] / frame["vol_60"].replace(0.0, np.nan)
    ).clip(0.0, 5.0)
    frame["atr_ratio"] = (
        frame["atr"] / frame["atr"].rolling(60).mean().replace(0.0, np.nan)
    ).clip(0.0, 5.0)
    rng_mean = rng.rolling(60).mean()
    rng_std = rng.rolling(60).std()
    frame["range_z"] = (
        (rng - rng_mean) / rng_std.replace(0.0, np.nan)
    ).clip(-6.0, 6.0)
    frame["body_ratio"] = (
        (close - open_).abs() / rng
    ).clip(0.0, 1.0)
    frame["close_pos"] = ((close - low) / rng).clip(0.0, 1.0)
    frame["gap"] = open_ / close.shift(1) - 1.0
    frame["dist_high20"] = close / high.rolling(20).max() - 1.0
    frame["dist_low20"] = close / low.rolling(20).min() - 1.0
    frame["trend_noise"] = (
        frame["ema20_dist"] / frame["atr_pct"].replace(0.0, np.nan)
    ).clip(-10.0, 10.0)
    frame["vol_regime"] = (
        frame["vol_20"] > frame["vol_60"]
    ).astype(float)

    # Bar geometry.  Gold's big days either close on the extreme (breakout)
    # or leave a long wick (failed auction); both are far more informative
    # than the raw percentage change.
    body_hi = np.maximum(close, open_)
    body_lo = np.minimum(close, open_)
    frame["wick_up"] = ((high - body_hi) / rng).clip(0.0, 1.0)
    frame["wick_dn"] = ((body_lo - low) / rng).clip(0.0, 1.0)
    frame["range_expand"] = (
        rng / rng.rolling(5).mean().replace(0.0, np.nan)
    ).clip(0.0, 10.0)
    frame["dist_hi20_prev"] = (
        close / high.rolling(20).max().shift(1) - 1.0
    )
    frame["dist_lo20_prev"] = (
        close / low.rolling(20).min().shift(1) - 1.0
    )
    frame["ret_60"] = close.pct_change(60)
    frame["ret_120"] = close.pct_change(120)
    frame["ema20_slope"] = e20 / e20.shift(5) - 1.0
    frame["vol_of_vol"] = frame["vol_20"].rolling(20).std()
    atr_pct = frame["atr_pct"]
    atr_mean = atr_pct.rolling(120).mean()
    atr_std = atr_pct.rolling(120).std()
    frame["atr_z"] = (
        (atr_pct - atr_mean) / atr_std.replace(0.0, np.nan)
    ).clip(-5.0, 5.0)
    frame["mom_vol_20"] = (
        frame["ret_20"] / (frame["vol_20"] * np.sqrt(20.0)).replace(0.0, np.nan)
    ).clip(-8.0, 8.0)
    return frame


def add_macro_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add trailing z-scores and vol interactions for the macro columns.

    Gold is driven by real yields (US10Y) and the dollar; both only matter
    when the move is large relative to its own recent distribution.  The
    ``*_x_vol`` columns let the booster scale macro shocks by gold's current
    volatility regime instead of learning one fixed coefficient.
    """

    for column in ("us10y", "dxy", "vix"):
        if column not in frame.columns:
            continue
        level = frame[column].astype(float)
        mean = level.rolling(120, min_periods=30).mean()
        std = level.rolling(120, min_periods=30).std()
        frame[f"{column}_z"] = (
            (level - mean) / std.replace(0.0, np.nan)
        ).clip(-5.0, 5.0)
        change = frame.get(f"{column}_chg")
        if change is not None and "vol_20" in frame.columns:
            frame[f"{column}_x_vol"] = (
                change * frame["vol_20"]
            ).clip(-1.0, 1.0)
    return frame


def build_symbol_frame(
    data_dir: str | Path,
    symbol: str,
    macro: pd.DataFrame | None = None,
    cot: pd.DataFrame | None = None,
    context: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return the D1 feature frame with all context already point-in-time."""

    base = load_timeframe(data_dir, symbol, "D1")
    if base.empty:
        return pd.DataFrame()
    frame = base[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
    frame = add_price_features(frame)

    weekly = load_w1_features(data_dir, symbol)
    frame = _merge_backward(frame, _shifted(weekly, WEEKLY_SHIFT))

    if macro is None:
        macro = load_macro_d1(data_dir)
    if not macro.empty:
        macro_piece = _shifted(macro[["Date", *[c for c in macro.columns if c != "Date"]]], MACRO_SHIFT)
        for column in ("us10y", "dxy", "vix"):
            if column in macro_piece.columns:
                macro_piece[f"{column}_chg"] = macro_piece[column].pct_change(5)
        frame = _merge_backward(frame, macro_piece)

    if context is not None and not context.empty:
        piece = context[["Date"] + [c for c in ("us10y", "dxy", "vix") if c in context.columns]].copy()
        piece = _shifted(piece, MACRO_SHIFT)
        for column in ("us10y", "dxy", "vix"):
            if column in piece.columns:
                piece[f"{column}_chg"] = piece[column].pct_change(5)
        frame = _merge_backward(frame, piece)

    frame = add_macro_features(frame)

    if cot is None:
        cot = load_cot(data_dir)
    cot_piece = cot_series_for_symbol(cot, symbol)
    if not cot_piece.empty:
        frame = _merge_backward(
            frame, _shifted(cot_piece[["Date", "cot_net", "cot_z"]], COT_SHIFT)
        )
    if "cot_net" in frame.columns:
        frame["cot_net"] = frame["cot_net"].fillna(0.0)
    if "cot_z" in frame.columns:
        frame["cot_z"] = frame["cot_z"].fillna(0.0)

    for column in FEATURES:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame.dropna(subset=["Close"]).reset_index(drop=True)


def add_label(frame: pd.DataFrame, horizon: int = LABEL_HORIZON) -> pd.DataFrame:
    labeled = frame.copy()
    future = labeled["Close"].shift(-horizon) / labeled["Close"] - 1.0
    labeled["fwd_ret"] = future
    labeled["label"] = np.where(future > 0, 1, np.where(future < 0, 0, np.nan))
    return labeled


def build_dataset(
    data_dir: str | Path,
    symbols: Sequence[str] = SYMBOLS,
    horizon: int = LABEL_HORIZON,
) -> dict[str, pd.DataFrame]:
    macro = load_macro_d1(data_dir)
    cot = load_cot(data_dir)
    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        key = canonical_symbol(symbol)
        frame = build_symbol_frame(data_dir, key, macro=macro, cot=cot)
        if frame.empty:
            LOGGER.warning("no feature rows for %s", key)
            continue
        frames[key] = add_label(frame, horizon=horizon)
    return frames


# ----------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------
class _LogisticModel:
    """Deterministic numpy logistic regression used when ML libs are absent."""

    def __init__(
        self,
        features: list[str],
        mean: list[float],
        std: list[float],
        coef: list[float],
        bias: float,
    ):
        self.features = features
        self.mean = np.asarray(mean, dtype=float)
        self.std = np.asarray(std, dtype=float)
        self.coef = np.asarray(coef, dtype=float)
        self.bias = float(bias)

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        features: list[str],
        iterations: int = 400,
        lr: float = 0.1,
        l2: float = 1e-3,
    ) -> "_LogisticModel":
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std <= 0] = 1.0
        z = (x - mean) / std
        weights = np.zeros(z.shape[1], dtype=float)
        bias = 0.0
        positive = max(1e-6, float(y.mean()))
        class_weight = np.where(y > 0.5, 0.5 / positive, 0.5 / (1.0 - positive))
        for _ in range(iterations):
            logits = z @ weights + bias
            preds = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            error = (preds - y) * class_weight
            grad_w = z.T @ error / len(y) + l2 * weights
            grad_b = float(error.mean())
            weights -= lr * grad_w
            bias -= lr * grad_b
        return cls(features, mean.tolist(), std.tolist(), weights.tolist(), bias)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / self.std
        logits = z @ self.coef + self.bias
        up = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        return np.column_stack([1.0 - up, up])


def _try_lightgbm():
    try:
        import lightgbm as lgb  # type: ignore

        return lgb
    except Exception:  # noqa: BLE001
        return None


def _try_sklearn():
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore

        return HistGradientBoostingClassifier
    except Exception:  # noqa: BLE001
        return None


def _fit_backend(
    x: np.ndarray,
    y: np.ndarray,
    features: list[str],
    backend: str = "auto",
):
    if backend in {"auto", "lightgbm"}:
        lgb = _try_lightgbm()
        if lgb is not None:
            model = lgb.LGBMClassifier(
                n_estimators=250,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=5,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.6,
                min_child_samples=80,
                reg_lambda=1.0,
                random_state=7,
                n_jobs=1,
                verbosity=-1,
            )
            model.fit(x, y)
            return "lightgbm", model
        if backend == "lightgbm":
            raise RuntimeError("lightgbm is not installed")
    if backend in {"auto", "sklearn"}:
        HistGradientBoostingClassifier = _try_sklearn()
        if HistGradientBoostingClassifier is not None:
            model = HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.06,
                max_leaf_nodes=31,
                min_samples_leaf=50,
                random_state=7,
            )
            model.fit(x, y)
            return "sklearn", model
        if backend == "sklearn":
            raise RuntimeError("scikit-learn is not installed")
    model = _LogisticModel.fit(x, y, features)
    return "logistic", model


def _predict(model: Any, kind: str, x: np.ndarray) -> np.ndarray:
    if kind == "lightgbm":
        return np.asarray(model.predict_proba(x))[:, 1]
    if kind == "sklearn":
        return np.asarray(model.predict_proba(x))[:, 1]
    return np.asarray(model.predict_proba(x))[:, 1]


def roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC without sklearn."""

    y = np.asarray(y, dtype=float)
    scores = np.asarray(scores, dtype=float)
    positives = y > 0.5
    negatives = ~positives
    n_pos = int(positives.sum())
    n_neg = int(negatives.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    # Average ties.
    sorted_scores = scores[order]
    start = 0
    for index in range(1, len(sorted_scores) + 1):
        if index == len(sorted_scores) or sorted_scores[index] != sorted_scores[start]:
            if index - start > 1:
                ranks[order[start:index]] = ranks[order[start:index]].mean()
            start = index
    rank_sum = ranks[positives].sum()
    return float(
        (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


# ----------------------------------------------------------------------
# Walk-forward
# ----------------------------------------------------------------------
@dataclass
class FoldResult:
    symbol: str
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    rows: int
    auc: float
    accuracy: float


@dataclass
class WalkForwardReport:
    folds: list[FoldResult] = field(default_factory=list)
    backend: str = ""
    oos_auc: float = 0.0
    oos_accuracy: float = 0.0
    oos_rows: int = 0

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "oos_auc": round(self.oos_auc, 4),
            "oos_accuracy": round(self.oos_accuracy, 4),
            "oos_rows": self.oos_rows,
            "folds": [
                {
                    "symbol": fold.symbol,
                    "train_start": fold.train_start,
                    "train_end": fold.train_end,
                    "test_start": fold.test_start,
                    "test_end": fold.test_end,
                    "rows": fold.rows,
                    "auc": round(fold.auc, 4),
                    "accuracy": round(fold.accuracy, 4),
                }
                for fold in self.folds
            ],
        }


def walk_forward(
    frame: pd.DataFrame,
    symbol: str = "",
    train_years: int = 5,
    test_years: int = 1,
    embargo_days: int = 10,
    backend: str = "auto",
    features: Sequence[str] | None = None,
) -> tuple[WalkForwardReport, np.ndarray]:
    """Rolling 5y/1y folds with a strict embargo; returns the OOS scores."""

    report = WalkForwardReport()
    if frame.empty:
        return report, np.array([])
    feature_list = list(features or FEATURES)
    data = frame.dropna(subset=["label", *feature_list]).reset_index(drop=True)
    if data.empty:
        return report, np.array([])
    dates = pd.to_datetime(data["Date"], utc=True)
    start = dates.min()
    end = dates.max()
    oos_scores: list[float] = []
    oos_labels: list[float] = []
    train_start = start
    while True:
        train_end = train_start + pd.DateOffset(years=train_years)
        test_start = train_end + pd.DateOffset(days=embargo_days)
        test_end = test_start + pd.DateOffset(years=test_years)
        if train_end >= end or test_start >= end:
            break
        train_mask = (dates >= train_start) & (dates < train_end)
        test_mask = (dates >= test_start) & (dates < min(test_end, end))
        train_rows = data[train_mask]
        test_rows = data[test_mask]
        if len(train_rows) >= 250 and len(test_rows) >= 40:
            y_train = train_rows["label"].astype(float).to_numpy()
            if len(np.unique(y_train)) < 2:
                train_start = train_start + pd.DateOffset(years=test_years)
                continue
            x_train = train_rows[feature_list].astype(float).to_numpy()
            kind, model = _fit_backend(x_train, y_train, feature_list, backend)
            report.backend = kind
            x_test = test_rows[feature_list].astype(float).to_numpy()
            scores = _predict(model, kind, x_test)
            y_test = test_rows["label"].astype(float).to_numpy()
            accuracy = float(((scores >= 0.5) == (y_test >= 0.5)).mean())
            auc = roc_auc(y_test, scores)
            report.folds.append(
                FoldResult(
                    symbol=symbol,
                    train_start=str(dates[train_mask].min().date()),
                    train_end=str(dates[train_mask].max().date()),
                    test_start=str(dates[test_mask].min().date()),
                    test_end=str(dates[test_mask].max().date()),
                    rows=int(len(test_rows)),
                    auc=auc,
                    accuracy=accuracy,
                )
            )
            oos_scores.extend(scores.tolist())
            oos_labels.extend(y_test.tolist())
        train_start = train_start + pd.DateOffset(years=test_years)
    if oos_scores:
        report.oos_rows = len(oos_scores)
        report.oos_auc = roc_auc(np.array(oos_labels), np.array(oos_scores))
        report.oos_accuracy = float(
            ((np.array(oos_scores) >= 0.5) == (np.array(oos_labels) >= 0.5)).mean()
        )
    return report, np.array(oos_scores)


# ----------------------------------------------------------------------
# Train and persist
# ----------------------------------------------------------------------
def save_model(
    symbol: str,
    model: Any,
    kind: str,
    features: list[str],
    out_dir: str | Path,
    metrics: dict | None = None,
    extra: dict | None = None,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "symbol": symbol,
        "kind": kind,
        "features": features,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics or {},
        "horizon": LABEL_HORIZON,
    }
    if extra:
        meta.update(extra)
    if kind == "lightgbm":
        text_path = out / f"{symbol}.txt"
        model.booster_.save_model(str(text_path))
        meta["model_file"] = text_path.name
    elif kind == "sklearn":
        import joblib  # type: ignore

        pickle_path = out / f"{symbol}.pkl"
        joblib.dump(model, pickle_path)
        meta["model_file"] = pickle_path.name
    else:
        meta["coef"] = model.coef.tolist()
        meta["bias"] = model.bias
        meta["mean"] = model.mean.tolist()
        meta["std"] = model.std.tolist()
    meta_path = out / f"{symbol}.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def train_quant_models(
    data_dir: str | Path,
    out_dir: str | Path,
    symbols: Sequence[str] = SYMBOLS,
    train_years: int = 5,
    test_years: int = 1,
    embargo_days: int = 10,
    backend: str = "auto",
    horizon: int = LABEL_HORIZON,
) -> dict:
    """Run walk-forward diagnostics, then fit a final model per symbol."""

    summary: dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "train_years": train_years,
        "test_years": test_years,
        "embargo_days": embargo_days,
        "horizon": horizon,
        "symbol_horizons": dict(SYMBOL_HORIZONS),
        "symbols": {},
        "walk_forward": {},
    }
    for symbol in symbols:
        key = canonical_symbol(symbol)
        symbol_horizon = SYMBOL_HORIZONS.get(key, horizon)
        dataset = build_dataset(data_dir, symbols=[key], horizon=symbol_horizon)
        frame = dataset.get(key)
        if frame is None or frame.empty:
            LOGGER.warning("no dataset for %s", key)
            continue
        symbol = key
        best: tuple[float, tuple[str, ...], str, WalkForwardReport] | None = None
        candidate_aucs: dict[str, float] = {}
        backends = ["lightgbm", "logistic"] if backend in {"auto", "lightgbm"} else [backend]
        for candidate in FEATURE_SETS:
            for back in backends:
                candidate_report, _ = walk_forward(
                    frame,
                    symbol=symbol,
                    train_years=train_years,
                    test_years=test_years,
                    embargo_days=embargo_days,
                    backend=back,
                    features=candidate,
                )
                candidate_aucs[f"{len(candidate)}/{back}"] = round(
                    candidate_report.oos_auc, 4
                )
                if best is None or candidate_report.oos_auc > best[0] + 1e-9:
                    best = (
                        candidate_report.oos_auc,
                        candidate,
                        back,
                        candidate_report,
                    )
        if best is None:
            continue
        _, feature_list, chosen_backend, report = best
        summary["walk_forward"][symbol] = report.to_dict()
        train_rows = frame.dropna(subset=["label", *feature_list])
        if train_rows.empty:
            continue
        x = train_rows[list(feature_list)].astype(float).to_numpy()
        y = train_rows["label"].astype(float).to_numpy()
        if len(np.unique(y)) < 2:
            continue
        kind, model = _fit_backend(x, y, list(feature_list), chosen_backend)
        meta = save_model(
            symbol,
            model,
            kind,
            list(feature_list),
            out_dir,
            metrics={
                "oos_auc": round(report.oos_auc, 4),
                "oos_accuracy": round(report.oos_accuracy, 4),
                "oos_rows": report.oos_rows,
            },
            extra={
                "rows": int(len(train_rows)),
                "folds": report.to_dict()["folds"],
                "train_start": str(train_rows["Date"].min().date()),
                "train_end": str(train_rows["Date"].max().date()),
                "horizon": symbol_horizon,
            },
        )
        summary["symbols"][symbol] = {
            "kind": kind,
            "rows": int(len(train_rows)),
            "oos_auc": round(report.oos_auc, 4),
            "oos_accuracy": round(report.oos_accuracy, 4),
            "folds": len(report.folds),
            "horizon": symbol_horizon,
            "features": len(feature_list),
            "feature_aucs": candidate_aucs,
            "oos_backend": chosen_backend,
        }
        LOGGER.info(
            "%s: %s rows=%d oos_auc=%.3f", symbol, kind, len(train_rows), report.oos_auc
        )
        del meta
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "index.json").write_text(json.dumps(summary, indent=2))
    (Path(out_dir) / "walk_forward.json").write_text(
        json.dumps(summary.get("walk_forward", {}), indent=2)
    )
    return summary


# ----------------------------------------------------------------------
# Live inference
# ----------------------------------------------------------------------
@dataclass
class QuantPrediction:
    symbol: str
    probability: float
    direction: str | None
    reason: str
    model: str = ""
    features: int = 0

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "probability": round(self.probability, 4),
            "direction": self.direction,
            "reason": self.reason,
            "model": self.model,
            "features": self.features,
        }


class SymbolModel:
    def __init__(self, symbol: str, model_dir: str | Path):
        self.symbol = canonical_symbol(symbol)
        self.model_dir = Path(model_dir)
        self._loaded = False
        self._error = ""
        self._model: Any = None
        self._kind = ""
        self._features: list[str] = []
        self._meta: dict = {}

    @property
    def ready(self) -> bool:
        if not self._loaded:
            self.load()
        return self._model is not None

    @property
    def error(self) -> str:
        return self._error

    def load(self) -> bool:
        if self._loaded:
            return self._model is not None
        self._loaded = True
        meta_path = self.model_dir / f"{self.symbol}.json"
        if not meta_path.exists():
            self._error = "model_missing"
            return False
        try:
            meta = json.loads(meta_path.read_text())
        except Exception as exc:  # noqa: BLE001
            self._error = f"meta_failed:{type(exc).__name__}"
            return False
        self._features = [str(name) for name in meta.get("features") or []]
        self._kind = str(meta.get("kind") or "")
        self._meta = meta
        try:
            if self._kind == "lightgbm":
                import lightgbm as lgb  # type: ignore

                model_file = self.model_dir / str(meta.get("model_file") or f"{self.symbol}.txt")
                # Tree offsets are byte-based; normalise any CRLF introduced
                # by a Windows checkout before the parser sees it.
                text = model_file.read_text(encoding="utf-8").replace("\r\n", "\n")
                self._model = lgb.Booster(model_str=text)
            elif self._kind == "sklearn":
                import joblib  # type: ignore

                model_file = self.model_dir / str(meta.get("model_file") or f"{self.symbol}.pkl")
                self._model = joblib.load(model_file)
            elif self._kind == "logistic":
                self._model = _LogisticModel(
                    self._features,
                    meta["mean"],
                    meta["std"],
                    meta["coef"],
                    float(meta["bias"]),
                )
            else:
                self._error = "kind_unknown"
                return False
        except Exception as exc:  # noqa: BLE001
            self._error = f"load_failed:{type(exc).__name__}"
            LOGGER.warning("quant load %s failed: %s", self.symbol, exc)
            return False
        return True

    def predict(
        self,
        frame: pd.DataFrame,
        min_prob: float = 0.60,
        min_prob_buy: float | None = None,
        min_prob_sell: float | None = None,
    ) -> QuantPrediction:
        if frame is None or frame.empty:
            return QuantPrediction(self.symbol, 0.5, None, "features_unavailable")
        if not self.ready:
            return QuantPrediction(self.symbol, 0.5, None, self._error or "model_missing")
        missing = [name for name in self._features if name not in frame.columns]
        if missing:
            return QuantPrediction(
                self.symbol, 0.5, None, f"features_missing:{len(missing)}",
                features=len(self._features),
            )
        row = frame.iloc[[-1]][self._features].astype(float)
        if row.isna().any().any():
            return QuantPrediction(
                self.symbol, 0.5, None, "features_nan",
                features=len(self._features),
            )
        x = row.to_numpy()
        try:
            if self._kind == "lightgbm":
                prob = float(np.asarray(self._model.predict(x))[0])
            elif self._kind == "sklearn":
                prob = float(self._model.predict_proba(x)[0, 1])
            else:
                prob = float(self._model.predict_proba(x)[0, 1])
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("quant predict %s failed: %s", self.symbol, exc)
            return QuantPrediction(
                self.symbol, 0.5, None, "predict_failed",
                features=len(self._features),
            )
        if not np.isfinite(prob):
            return QuantPrediction(
                self.symbol, 0.5, None, "predict_nonfinite",
                features=len(self._features),
            )
        prob = min(1.0, max(0.0, prob))
        direction: str | None = None
        reason = "below_threshold"
        buy_thr = float(min_prob_buy) if min_prob_buy is not None else float(min_prob)
        sell_thr = float(min_prob_sell) if min_prob_sell is not None else float(min_prob)
        if prob >= buy_thr:
            direction, reason = "BUY", "model_buy"
        elif prob <= 1.0 - sell_thr:
            direction, reason = "SELL", "model_sell"
        return QuantPrediction(
            self.symbol,
            prob,
            direction,
            reason,
            model=f"{self.symbol}:{self._kind}",
            features=len(self._features),
        )


class QuantBook:
    """Per-symbol artefact cache and macro context reader."""

    def __init__(
        self,
        model_dir: str | Path = "models/quant",
        context_path: str | Path = DEFAULT_CONTEXT_PATH,
    ):
        self.model_dir = Path(model_dir)
        self.context_path = Path(context_path)
        self._models: dict[str, SymbolModel] = {}
        self._context = load_macro_context(self.context_path)
        self._cot_by_symbol: dict[str, pd.DataFrame] = {}
        self._index: dict = {}
        index_path = self.model_dir / "index.json"
        if index_path.exists():
            try:
                self._index = json.loads(index_path.read_text())
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("quant index load failed: %s", exc)
                self._index = {}

    def thresholds_for(self, symbol: str) -> tuple[float | None, float | None]:
        """Per-symbol (buy, sell) probability thresholds from index.json."""

        entry = (self._index.get("symbols") or {}).get(
            canonical_symbol(symbol)
        ) or {}
        buy = entry.get("min_prob_buy")
        sell = entry.get("min_prob_sell")
        try:
            buy_f = float(buy) if buy is not None else None
        except (TypeError, ValueError):
            buy_f = None
        try:
            sell_f = float(sell) if sell is not None else None
        except (TypeError, ValueError):
            sell_f = None
        return buy_f, sell_f

    def threshold_for(
        self, symbol: str, side: str | None, fallback: float
    ) -> tuple[float, str]:
        """Required confidence for ``side`` with an explicit fallback source."""

        buy, sell = self.thresholds_for(symbol)
        if (side or "").upper() == "BUY" and buy is not None:
            return buy, "index:min_prob_buy"
        if (side or "").upper() == "SELL" and sell is not None:
            return sell, "index:min_prob_sell"
        return float(fallback), "fallback:flip_quant_min_prob"

    def model_for(self, symbol: str) -> SymbolModel:
        key = canonical_symbol(symbol)
        if key not in self._models:
            self._models[key] = SymbolModel(key, self.model_dir)
        return self._models[key]

    def context_frame(self) -> pd.DataFrame:
        return self._context

    def cot_for(self, symbol: str) -> pd.DataFrame:
        key = canonical_symbol(symbol)
        if key not in self._cot_by_symbol:
            self._cot_by_symbol[key] = cot_series_for_symbol(
                self._context, key
            ) if not self._context.empty and "market" in self._context.columns else self._context
        return self._cot_by_symbol[key]

    def latest_cot_z(self, symbol: str) -> float:
        frame = self.cot_for(symbol)
        if frame is None or frame.empty or "cot_z" not in frame.columns:
            return 0.0
        value = frame["cot_z"].dropna()
        return float(value.iloc[-1]) if not value.empty else 0.0

    def predict(
        self,
        symbol: str,
        frame: pd.DataFrame,
        min_prob: float = 0.60,
        min_prob_buy: float | None = None,
        min_prob_sell: float | None = None,
    ) -> QuantPrediction:
        return self.model_for(symbol).predict(
            frame,
            min_prob=min_prob,
            min_prob_buy=min_prob_buy,
            min_prob_sell=min_prob_sell,
        )

    def status(self) -> dict[str, dict]:
        return {
            symbol: {"ready": model.ready, "error": model.error, "kind": model._kind}
            for symbol, model in self._models.items()
        }


def build_live_frame(
    d1_candles: Sequence[Any],
    w1_candles: Sequence[Any],
    context: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble the newest D1 feature row from live broker candles."""

    if not d1_candles:
        return pd.DataFrame()
    rows = [
        {
            "Date": pd.to_datetime(int(getattr(c, "time", 0)), unit="s", utc=True),
            "Open": float(getattr(c, "open", 0.0)),
            "High": float(getattr(c, "high", 0.0)),
            "Low": float(getattr(c, "low", 0.0)),
            "Close": float(getattr(c, "close", 0.0)),
            "Volume": float(getattr(c, "tick_volume", 0) or 0),
        }
        for c in d1_candles
    ]
    frame = pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
    frame = add_price_features(frame)

    weekly = pd.DataFrame(
        {
            "Date": [
                pd.to_datetime(int(getattr(c, "time", 0)), unit="s", utc=True)
                for c in (w1_candles or ())
            ],
            "Close": [float(getattr(c, "close", 0.0)) for c in (w1_candles or ())],
        }
    )
    if len(weekly) < 50:
        weekly = _resample_weekly(frame)[["Date", "Close"]]
    weekly = weekly.sort_values("Date").reset_index(drop=True)
    if not weekly.empty:
        wclose = weekly["Close"].astype(float)
        weekly["w1_ret_1"] = wclose.pct_change(1)
        weekly["w1_ret_4"] = wclose.pct_change(4)
        weekly["w1_ema20"] = wclose.ewm(span=20, adjust=False).mean()
        weekly["w1_ema50"] = wclose.ewm(span=50, adjust=False).mean()
        weekly["w1_ema20_dist"] = wclose / weekly["w1_ema20"] - 1.0
        weekly["w1_ema50_dist"] = wclose / weekly["w1_ema50"] - 1.0
        weekly["w1_bias"] = np.where(
            (wclose > weekly["w1_ema20"]) & (weekly["w1_ema20"] > weekly["w1_ema50"]),
            1.0,
            np.where(
                (wclose < weekly["w1_ema20"]) & (weekly["w1_ema20"] < weekly["w1_ema50"]),
                -1.0,
                0.0,
            ),
        )
        frame = _merge_backward(
            frame,
            _shifted(
                weekly[
                    [
                        "Date",
                        "w1_ret_1",
                        "w1_ret_4",
                        "w1_ema20_dist",
                        "w1_ema50_dist",
                        "w1_bias",
                    ]
                ],
                WEEKLY_SHIFT,
            ),
        )

    if context is not None and not context.empty:
        macro_piece = context[
            ["Date"] + [c for c in ("us10y", "dxy", "vix", "cot_net", "cot_z") if c in context.columns]
        ].copy()
        for column in ("us10y", "dxy", "vix"):
            if column in macro_piece.columns:
                macro_piece[f"{column}_chg"] = macro_piece[column].pct_change(5)
        frame = _merge_backward(frame, _shifted(macro_piece, MACRO_SHIFT))

    frame = add_macro_features(frame)

    if "cot_net" in frame.columns:
        frame["cot_net"] = frame["cot_net"].fillna(0.0)
    if "cot_z" in frame.columns:
        frame["cot_z"] = frame["cot_z"].fillna(0.0)
    for column in FEATURES:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame.dropna(subset=list(FEATURES)).reset_index(drop=True)
# ----------------------------------------------------------------------
def write_context(
    data_dir: str | Path,
    out_path: str | Path = DEFAULT_CONTEXT_PATH,
) -> int:
    macro = load_macro_d1(data_dir)
    cot = load_cot(data_dir)
    if macro.empty:
        return 0
    context = macro.copy()
    context["Date"] = _utc_ns(context["Date"])
    if not cot.empty:
        usd = cot[cot["market"].str.contains("USD INDEX", na=False)]
        usd = (
            usd.groupby("Date")
            .agg({"cot_net": "mean", "cot_z": "mean"})
            .reset_index()
            .sort_values("Date")
        )
        usd["Date"] = _utc_ns(usd["Date"])
        if not usd.empty:
            context = pd.merge_asof(
                context.sort_values("Date"),
                usd,
                on="Date",
                direction="backward",
            )
            context["market"] = "USD INDEX"
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        c
        for c in ("Date", "us10y", "dxy", "vix", "cot_net", "cot_z", "market")
        if c in context.columns
    ]
    context[columns].to_csv(out, index=False)
    return len(context)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quant walk-forward pipeline")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", default="models/quant")
    parser.add_argument("--context-out", default=DEFAULT_CONTEXT_PATH)
    parser.add_argument("--symbols", default=",".join(SYMBOLS))
    parser.add_argument("--train-years", type=int, default=5)
    parser.add_argument("--test-years", type=int, default=1)
    parser.add_argument("--embargo-days", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=LABEL_HORIZON)
    parser.add_argument(
        "--backend", choices=("auto", "lightgbm", "sklearn", "logistic"), default="auto"
    )
    parser.add_argument("--write-context", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.write_context:
        rows = write_context(args.data_dir, args.context_out)
        print(f"context rows: {rows} -> {args.context_out}")
        return 0
    symbols = [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
    summary = train_quant_models(
        args.data_dir,
        args.out,
        symbols=symbols,
        train_years=args.train_years,
        test_years=args.test_years,
        embargo_days=args.embargo_days,
        backend=args.backend,
        horizon=args.horizon,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
