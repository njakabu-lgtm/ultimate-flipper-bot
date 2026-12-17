"""Runtime configuration for the Ultimate Flipper bot.

Every value is sourced from the environment so the same code can run on a
Windows GitHub Actions runner, a local workstation, or the simulator without
edits.  Secrets are never given a ``repr``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Iterable

from dotenv import load_dotenv

load_dotenv()

VALID_TIMEFRAMES = {"M1", "M5", "M10", "M15", "M30", "H1", "H4", "D1", "W1"}


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None else value.strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    return default if raw == "" else int(raw)


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    return default if raw == "" else float(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if raw == "":
        return default
    return raw.lower() in {"1", "true", "yes", "y", "on"}


def _env_symbols(name: str, default: str) -> tuple[str, ...]:
    raw = _env(name, default)
    symbols = tuple(s.strip().upper() for s in raw.split(",") if s.strip())
    return symbols or (default,)


def _env_timeframes(name: str, default: str) -> tuple[str, ...]:
    raw = _env(name, default)
    frames = tuple(tf.strip().upper() for tf in raw.split(",") if tf.strip())
    return frames or (default.upper(),)


# Evidence-based starting points: faster RSI where the chart moves fast, the
# classic 14 on the higher frames.  Every value can be overridden from the
# workflow environment without touching this file.
DEFAULT_RSI_PROFILE = (
    "M1:7:20:80,"
    "M5:9:25:75,"
    "M15:9:30:70,"
    "M30:14:30:70,"
    "H1:14:30:70,"
    "H4:14:30:70"
)


def _parse_rsi_profile(raw: str) -> dict[str, tuple[int, float, float]]:
    """Parse ``TF:PERIOD:OVERSOLD:OVERBOUGHT`` entries into a lookup."""

    profile: dict[str, tuple[int, float, float]] = {}
    cleaned = (raw or "").strip()
    if not cleaned:
        return profile
    for chunk in cleaned.split(","):
        token = chunk.strip()
        if not token:
            continue
        parts = [part.strip() for part in token.split(":")]
        if len(parts) != 4:
            raise ValueError(
                "RSI_PROFILE entries must look like "
                f"TF:PERIOD:OVERSOLD:OVERBOUGHT, got {token!r}"
            )
        frame, period_raw, oversold_raw, overbought_raw = parts
        frame = frame.upper()
        if frame not in VALID_TIMEFRAMES:
            raise ValueError(
                f"RSI_PROFILE timeframe {frame!r} is not one of "
                f"{sorted(VALID_TIMEFRAMES)}"
            )
        try:
            period = int(period_raw)
            oversold = float(oversold_raw)
            overbought = float(overbought_raw)
        except ValueError as exc:
            raise ValueError(
                f"RSI_PROFILE entry {token!r} has a non-numeric value"
            ) from exc
        if period < 2:
            raise ValueError(
                f"RSI_PROFILE period for {frame} must be at least 2"
            )
        if not 0 < oversold < 50:
            raise ValueError(
                f"RSI_PROFILE oversold for {frame} must be between 0 and 50"
            )
        if not 50 < overbought < 100:
            raise ValueError(
                f"RSI_PROFILE overbought for {frame} must be between 50 and 100"
            )
        if oversold >= overbought:
            raise ValueError(
                f"RSI_PROFILE for {frame} needs oversold below overbought"
            )
        profile[frame] = (period, oversold, overbought)
    return profile


def _parse_rsi_symbol_levels(
    raw: str,
) -> dict[str, tuple[int | None, float, float]]:
    """Parse ``SYMBOL:OVERSOLD:OVERBOUGHT`` or ``SYMBOL:PERIOD:OVERSOLD:OVERBOUGHT``."""

    levels: dict[str, tuple[int | None, float, float]] = {}
    cleaned = (raw or "").strip()
    if not cleaned:
        return levels
    for chunk in cleaned.split(","):
        token = chunk.strip()
        if not token:
            continue
        parts = [part.strip() for part in token.split(":")]
        if len(parts) == 3:
            symbol, oversold_raw, overbought_raw = parts
            period: int | None = None
        elif len(parts) == 4:
            symbol, period_raw, oversold_raw, overbought_raw = parts
            try:
                period = int(period_raw)
            except ValueError as exc:
                raise ValueError(
                    f"RSI_SYMBOL_LEVELS period in {token!r} must be an integer"
                ) from exc
            if period < 2:
                raise ValueError(
                    f"RSI_SYMBOL_LEVELS period for {symbol.upper()} must be at least 2"
                )
        else:
            raise ValueError(
                "RSI_SYMBOL_LEVELS entries must look like "
                "SYMBOL:OVERSOLD:OVERBOUGHT or SYMBOL:PERIOD:OVERSOLD:OVERBOUGHT, "
                f"got {token!r}"
            )
        symbol = symbol.upper()
        if not symbol:
            raise ValueError("RSI_SYMBOL_LEVELS requires a non-empty symbol name")
        try:
            oversold = float(oversold_raw)
            overbought = float(overbought_raw)
        except ValueError as exc:
            raise ValueError(
                f"RSI_SYMBOL_LEVELS entry {token!r} has a non-numeric level"
            ) from exc
        if not 0 < oversold < 50:
            raise ValueError(
                f"RSI_SYMBOL_LEVELS oversold for {symbol} must be between 0 and 50"
            )
        if not 50 < overbought < 100:
            raise ValueError(
                f"RSI_SYMBOL_LEVELS overbought for {symbol} must be between 50 and 100"
            )
        if oversold >= overbought:
            raise ValueError(
                f"RSI_SYMBOL_LEVELS for {symbol} needs oversold below overbought"
            )
        levels[symbol] = (period, oversold, overbought)
    return levels


@dataclass(frozen=True)
class Settings:
    """Immutable bot settings.

    ``mt5_password`` is excluded from ``repr`` so a stray log line can never
    print the account password.
    """

    mt5_login: int | None = None
    mt5_password: str = field(default="", repr=False)
    mt5_server: str = ""
    mt5_path: str = ""
    mt5_portable: bool = False
    mt5_timeout_ms: int = 60_000
    mt5_connect_retries: int = 3

    # When set, talk to a MetaTrader 5 terminal through the mt5linux RPC
    # bridge instead of the native Windows MetaTrader5 package.
    mt5_rpc_host: str = ""
    mt5_rpc_port: int = 8001

    symbols: tuple[str, ...] = ("BITCOIN",)
    timeframe: str = "M15"
    timeframes: tuple[str, ...] = ()
    history_candles: int = 400

    rsi_period: int = 7
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    # Optional per-timeframe and per-symbol RSI overrides.  Blank means the
    # global RSI_PERIOD/RSI_OVERSOLD/RSI_OVERBOUGHT values above apply.
    rsi_profile: str = ""
    rsi_symbol_levels: str = ""
    entry_mode: str = "signal"
    atr_period: int = 14
    use_closed_candles: bool = True

    # Cleaner entries: confirm the RSI turn, require the higher-timeframe
    # trend to agree, and optionally restrict trading to UTC hours.
    confirm_reversal: bool = False
    trend_timeframe: str = ""
    trend_ema_period: int = 50
    trade_hours_utc: str = ""
    max_bursts_per_day: int = 0

    base_lot: float = 0.01
    martingale_mult: float = 1.6
    max_levels: int = 6
    grid_step_atr: float = 0.75
    grid_step_min_points: float = 0.0

    # Independent baskets.  The engine decides how many to open from account
    # equity, free margin, drawdown headroom, volatility and signal strength.
    max_baskets_per_symbol: int = 100
    signal_risk_percent: float = 10.0
    basket_risk_atr: float = 0.75
    basket_tp_ladder_atr: float = 0.0

    basket_tp_atr: float = 0.15
    basket_tp_min_points: float = 0.0
    basket_tp_spread_mult: float = 1.5
    tp_update_tolerance_points: float = 20.0

    max_daily_drawdown: float = 30.0
    max_total_volume: float = 0.50
    max_global_volume: float = 10.0
    max_spread_points: float = 0.0
    free_margin_buffer: float = 0.50
    breaker_close_scope: str = "bot"

    magic: int = 20_261_205
    deviation: int = 30
    dry_run: bool = True

    state_file: str = "state.json"
    log_file: str = "logs/flipper.log"
    log_level: str = "INFO"
    chart_candles: int = 120
    loop_interval: int = 60

    # Entry engine.  "ofi" is the scalper; "legacy" keeps the RSI basket
    # engine available for the older deployment and its test suite.
    engine: str = "legacy"

    # OFI scalper (Level-2 order flow imbalance).
    ofi_threshold: float = 0.40
    ofi_depth: int = 5
    ofi_entry_buffer_points: float = 50.0
    ofi_pending_ttl: int = 300
    ofi_tick_fallback: bool = True
    ofi_tick_threshold: float = 0.01
    ofi_tick_count: int = 500
    ofi_tick_window_minutes: int = 30

    # Microprice AI / entropy regime filter.
    ai_enabled: bool = True
    ai_interval_ms: int = 500
    ai_window: int = 50
    ai_candle_window: int = 240
    ai_buy_threshold: float = 0.52
    ai_sell_threshold: float = 0.48
    ai_entropy_limit: float = 0.90
    ai_min_samples: int = 30
    ai_learning_rate: float = 0.01
    ai_min_learning_rate: float = 0.001
    ai_weight_decay: float = 0.01
    ai_label_horizon: int = 10

    # Market structure: confirmed swings, BOS/CHoCH, liquidity sweeps and
    # multi-timeframe trend.  The lookback is in bars per timeframe.
    structure_lookback: int = 120
    structure_swing_strength: int = 2

    # Scalper basket management.
    max_open_positions: int = 10
    trailing_distance_points: float = 2000.0
    gold_trailing_points: float = 100.0
    flip_risk_percent: float = 2.0
    atr_min_points: float = 10.0
    pyramid_step_points: float = 1000.0
    sl_update_tolerance_points: float = 5.0
    reverse_pending: bool = True
    ofi_flip_threshold: float = 0.05
    flip_cooldown_seconds: float = 5.0
    flip_atr_stop_mult: float = 1.5
    flip_stop_cooldown_seconds: float = 300.0
    flip_ofi_window: int = 10
    flip_ofi_min_samples: int = 4
    flip_htf: str = "M5"
    flip_htf2: str = "M15"
    flip_htf3: str = "H1"
    flip_h1_filter: bool = True
    flip_h1_veto: bool = True
    flip_session_filter: bool = True
    flip_timeframe_confirm_bars: int = 3
    flip_require_htf2: bool = True
    flip_range_guard: bool = True
    flip_min_extreme_atr: float = 0.35
    flip_loss_guard_seconds: float = 900.0
    flip_choch_enabled: bool = True
    flip_choch_body_atr: float = 0.60
    flip_choch_body_avg_mult: float = 1.6
    flip_choch_close_pos: float = 0.65
    flip_choch_risk_percent: float = 1.0
    flip_choch_cooldown_seconds: float = 90.0
    flip_choch_lookback: int = 60
    flip_choch_stop_atr: float = 1.2
    flip_choch_respect_entropy: bool = True
    flip_stop_atr_floor: float = 0.6
    flip_smc_veto: bool = True
    flip_smc_ob_near_atr: float = 1.0
    flip_smc_veto_score: float = 1.0
    flip_scale_in_max_levels: int = 10
    flip_scale_in_min_ai: float = 0.35
    flip_basket_risk_cap_percent: float = 2.0
    flip_structure_filter: bool = True
    flip_fake_break_veto: bool = True
    flip_structure_risk_mult: float = 1.2
    daily_drawdown_use_balance: bool = True
    flip_pyramid_atr_mult: float = 0.5
    flip_add_risk_percent: float = 0.5
    flip_basket_tp_usd: float = 0.0  # 0 disables the hard basket TP
    flip_basket_tp_min_usd: float = 3.0
    flip_basket_sl_usd: float = 12.0
    flip_trail_enabled: bool = True
    flip_adopt_external: bool = True
    flip_trail_arm_usd: float = 2.0
    flip_trail_arm_r: float = 0.25
    flip_trail_giveback_usd: float = 1.0
    flip_trail_giveback_frac: float = 0.30
    flip_ai_exit_enabled: bool = True
    flip_ai_exit_min_seconds: float = 60.0
    flip_ai_exit_min_loss_usd: float = 1.5
    flip_ai_exit_entropy: float = 0.65
    flip_ai_exit_prob: float = 0.72
    flip_ai_exit_confirm_seconds: float = 8.0
    flip_ai_exit_require_structure: bool = True
    flip_ai_exit_cooldown_seconds: float = 300.0
    flip_cycle_cooldown_seconds: float = 20.0
    # Institutional profile: fewer, larger, longer-lived meta-orders that
    # are paced like a desk's child orders instead of single-candle bets.
    flip_profile: str = "scalp"
    flip_inst_windows: str = "13:00-16:00,18:00-21:00"
    flip_inst_slices: int = 6
    flip_inst_slice_minutes: float = 20.0
    flip_inst_slice_atr: float = 0.25
    flip_inst_stop_atr: float = 1.5
    flip_inst_risk_percent: float = 0.5
    flip_inst_min_ai: float = 0.35
    # H1 dominance.  The desk only lets a lower timeframe veto when the
    # higher timeframe has no conviction of its own; a weak M15 painted
    # against a strong H1 is noise, so it halves size instead of blocking.
    flip_inst_h1_conviction: float = 1.5
    flip_inst_veto_conviction: float = 1.2
    flip_inst_override_scale: float = 0.5
    flip_inst_m5_veto: bool = False
    # The learned model is a guest in the desk, not a doorman.  It only gets
    # a vote while its own out-of-sample skill is non-negative.
    flip_ai_gate_skill: float = 0.0
    flip_ai_gate_labels: int = 300
    # Entry gate.  "ml" asks the LightGBM booster to approve the structural
    # direction; "structure" keeps the old behaviour.  When the artefact is
    # missing, ``flip_ml_fallback_structure`` decides between trading the
    # structure anyway (fallback) and standing down (strict).
    flip_entry_model: str = "ai"
    flip_ml_model_path: str = "models/entry_lgbm.txt"
    flip_ml_min_prob: float = 0.60
    flip_ai_entry_min_prob: float = 0.55
    flip_ml_fallback_structure: bool = False
    flip_spread_ratio_max: float = 0.35
    flip_block_hours: str = "21,22"
    flip_trade_db: str = "data/flipper.sqlite"
    # Hard profit target on realised equity (balance + floating P/L, credit
    # excluded).  When crossed the bot flattens every position it owns and
    # halts for the rest of the day.  0 disables the guard.
    flip_profit_target: float = 0.0
    # Floating-profit take-profit for the open book.  When the summed
    # floating P/L of every bot-owned position reaches this many USD the
    # bot closes them all at market and carries on scanning.  0 disables.
    flip_book_profit_target: float = 0.0

    # Swing profile: the Ezee 3H/10M model owns the side, the position is
    # held to an ATR barrier, 40% is banked early, the rest trails and
    # re-adds only while the model keeps confirming.  Sizing compounds with
    # the account balance because risk is a percentage of live equity.
    flip_swing_model_dir: str = "models/ezee"
    flip_swing_target: str = "THL_3H"
    flip_swing_candle_tf: str = "M10"
    flip_swing_model_bars: int = 900
    flip_swing_min_prob: float = 0.55
    flip_swing_sl_atr: float = 1.75
    flip_swing_tp_atr: float = 1.75
    flip_swing_partial_frac: float = 0.40
    flip_swing_partial_at: float = 0.35
    flip_swing_be_buffer_atr: float = 0.02
    flip_swing_trail_atr: float = 1.0
    flip_swing_trail_arm_r: float = 1.0
    flip_swing_extend_prob: float = 0.60
    flip_swing_extend_atr: float = 3.5
    flip_swing_risk_percent: float = 0.5
    flip_swing_add_atr: float = 0.5
    flip_swing_max_levels: int = 4
    flip_swing_add_risk_percent: float = 0.25
    flip_swing_windows: str = "07:00-20:00"
    flip_swing_h1_veto: bool = True
    flip_swing_fallback_structure: bool = False
    flip_swing_basket_sl_usd: float = 0.0
    flip_swing_cycle_cooldown_seconds: float = 300.0

    # Ultimate quant engine: W1 macro bias, D1 LightGBM probability, H4 EMA
    # trigger, CFTC COT contrarian veto, ATR stop and autonomous lot sizing.
    flip_quant_enabled: bool = True
    flip_quant_model_dir: str = "models/quant"
    flip_quant_context_path: str = "data/quant/macro_context.csv"
    flip_quant_min_prob: float = 0.60
    flip_quant_a_plus_prob: float = 0.85
    flip_quant_risk_percent: float = 1.5
    flip_quant_max_risk_percent: float = 2.0
    flip_quant_cot_z: float = 2.0
    # Fixed tiny lot for the swing book: every entry/add is this size.
    # The risk-percent sizing stays in the config for display, but this lot
    # is the one actually sent.
    flip_quant_fixed_lot: float = 0.01
    # A minimum-lot (fixed 0.01) ticket risks more than a tiny account's
    # percentage cap allows.  When true the percentage risk caps never block
    # a 0.01-lot ticket; the measured risk is still logged against the cap.
    flip_quant_ignore_risk_cap_for_min_lot: bool = True
    flip_quant_safe_capital: float = 300.0
    flip_quant_safe_symbols: str = (
        "GBPJPY,USDJPY,AUDUSD,NZDUSD,USDCAD"
    )
    flip_quant_high_vol_symbols: str = "XAUUSD,GOLD,NAS100,US100"
    flip_quant_h4_ema_fast: int = 20
    flip_quant_h4_ema_slow: int = 50
    flip_quant_d1_bars: int = 700
    flip_quant_h4_bars: int = 400
    flip_quant_w1_bars: int = 300
    flip_quant_fallback_ezee: bool = True

    def active_timeframes(self) -> tuple[str, ...]:
        """Return the deduplicated scan universe in caller order."""

        raw = self.timeframes or (self.timeframe,)
        seen: set[str] = set()
        frames: list[str] = []
        for frame in raw:
            label = (frame or "").strip().upper()
            if label and label not in seen:
                seen.add(label)
                frames.append(label)
        return tuple(frames)

    def trend_timeframe_for(self, timeframe: str) -> str:
        """Pick the confirmation timeframe for one entry timeframe.

        ``TREND_TIMEFRAME=auto`` walks one meaningful step higher.  An explicit
        value overrides it for every timeframe; blank or ``off`` disables the
        filter.
        """

        configured = (self.trend_timeframe or "").strip().upper()
        if configured in {"", "OFF", "NONE"}:
            return ""
        if configured != "AUTO":
            return configured
        return {
            "M1": "M15",
            "M5": "M30",
            "M15": "H1",
            "M30": "H4",
            "H1": "D1",
            "H4": "D1",
            "D1": "W1",
            "W1": "",
        }.get((timeframe or "").strip().upper(), "")

    def rsi_profile_map(self) -> dict[str, tuple[int, float, float]]:
        """Return the parsed per-timeframe RSI presets."""

        return _parse_rsi_profile(self.rsi_profile)

    def rsi_symbol_level_map(
        self,
    ) -> dict[str, tuple[int | None, float, float]]:
        """Return the parsed per-symbol RSI overrides."""

        return _parse_rsi_symbol_levels(self.rsi_symbol_levels)

    def rsi_params_for(
        self, timeframe: str, symbol: str = ""
    ) -> tuple[int, float, float]:
        """Resolve ``(period, oversold, overbought)`` for one scan.

        Resolution order: global defaults, per-timeframe profile, then the
        symbol override.  A symbol entry may also pin its own period.
        """

        label = (timeframe or self.timeframe).strip().upper()
        period = self.rsi_period
        oversold = self.rsi_oversold
        overbought = self.rsi_overbought

        preset = self.rsi_profile_map().get(label)
        if preset is not None:
            period, oversold, overbought = preset

        override = self.rsi_symbol_level_map().get(
            (symbol or "").strip().upper()
        )
        if override is not None:
            override_period, override_oversold, override_overbought = override
            if override_period is not None:
                period = override_period
            oversold = override_oversold
            overbought = override_overbought

        return period, oversold, overbought

    @classmethod
    def from_env(cls) -> "Settings":
        login_raw = _env("MT5_LOGIN")
        frames = _env_timeframes(
            "TIMEFRAMES",
            _env("TIMEFRAME", "M15"),
        )
        chart_frame = _env("TIMEFRAME", frames[0]).upper()
        settings = cls(
            mt5_login=int(login_raw) if login_raw else None,
            mt5_password=_env("MT5_PASSWORD"),
            mt5_server=_env("MT5_SERVER"),
            mt5_path=_env("MT5_PATH"),
            mt5_portable=_env_bool("MT5_PORTABLE", False),
            mt5_timeout_ms=_env_int("MT5_TIMEOUT_MS", 60_000),
            mt5_connect_retries=_env_int("MT5_CONNECT_RETRIES", 3),
            mt5_rpc_host=_env("MT5_RPC_HOST"),
            mt5_rpc_port=_env_int("MT5_RPC_PORT", 8001),
            symbols=_env_symbols("SYMBOLS", "BITCOIN"),
            timeframe=chart_frame,
            timeframes=frames,
            history_candles=_env_int("HISTORY_CANDLES", 400),
            rsi_period=_env_int("RSI_PERIOD", 7),
            rsi_oversold=_env_float("RSI_OVERSOLD", 30.0),
            rsi_overbought=_env_float("RSI_OVERBOUGHT", 70.0),
            rsi_profile=_env("RSI_PROFILE", DEFAULT_RSI_PROFILE),
            rsi_symbol_levels=_env("RSI_SYMBOL_LEVELS", ""),
            entry_mode=_env("ENTRY_MODE", "signal").lower(),
            atr_period=_env_int("ATR_PERIOD", 14),
            use_closed_candles=_env_bool("SIGNAL_ON_CLOSED_CANDLES", True),
            confirm_reversal=_env_bool("CONFIRM_REVERSAL", False),
            trend_timeframe=_env("TREND_TIMEFRAME", "").upper(),
            trend_ema_period=_env_int("TREND_EMA_PERIOD", 50),
            trade_hours_utc=_env("TRADE_HOURS_UTC", ""),
            max_bursts_per_day=_env_int("MAX_BURSTS_PER_DAY", 0),
            base_lot=_env_float("BASE_LOT", 0.01),
            martingale_mult=_env_float("MARTINGALE_MULT", 1.6),
            max_levels=_env_int("MAX_LEVELS", 6),
            grid_step_atr=_env_float("GRID_STEP_ATR", 0.75),
            grid_step_min_points=_env_float("GRID_STEP_MIN_POINTS", 0.0),
            max_baskets_per_symbol=_env_int("MAX_BASKETS_PER_SYMBOL", 100),
            signal_risk_percent=_env_float("SIGNAL_RISK_PERCENT", 10.0),
            basket_risk_atr=_env_float("BASKET_RISK_ATR", 0.75),
            basket_tp_ladder_atr=_env_float("BASKET_TP_LADDER_ATR", 0.10),
            basket_tp_atr=_env_float("BASKET_TP_ATR", 0.15),
            basket_tp_min_points=_env_float("BASKET_TP_MIN_POINTS", 0.0),
            basket_tp_spread_mult=_env_float("BASKET_TP_SPREAD_MULT", 1.5),
            tp_update_tolerance_points=_env_float(
                "TP_UPDATE_TOLERANCE_POINTS", 20.0
            ),
            max_daily_drawdown=_env_float("MAX_DAILY_DRAWDOWN", 30.0),
            max_total_volume=_env_float("MAX_TOTAL_VOLUME", 0.50),
            max_global_volume=_env_float("MAX_GLOBAL_VOLUME", 10.0),
            max_spread_points=_env_float("MAX_SPREAD_POINTS", 0.0),
            free_margin_buffer=_env_float("FREE_MARGIN_BUFFER", 0.50),
            breaker_close_scope=_env("BREAKER_CLOSE_SCOPE", "bot").lower(),
            magic=_env_int("MAGIC", 20_261_205),
            deviation=_env_int("DEVIATION", 30),
            dry_run=_env_bool("DRY_RUN", True),
            state_file=_env("STATE_FILE", "state.json"),
            log_file=_env("LOG_FILE", "logs/flipper.log"),
            log_level=_env("LOG_LEVEL", "INFO").upper(),
            chart_candles=_env_int("CHART_CANDLES", 120),
            loop_interval=_env_int("LOOP_INTERVAL", 60),
            engine=_env("ENGINE", "legacy").lower(),
            ofi_threshold=_env_float("OFI_THRESHOLD", 0.40),
            ofi_depth=_env_int("OFI_DEPTH", 5),
            ofi_entry_buffer_points=_env_float(
                "OFI_ENTRY_BUFFER_POINTS", 50.0
            ),
            ofi_pending_ttl=_env_int("OFI_PENDING_TTL", 300),
            ofi_tick_fallback=_env_bool("OFI_TICK_FALLBACK", True),
            ofi_tick_threshold=_env_float("OFI_TICK_THRESHOLD", 0.01),
            ofi_tick_count=_env_int("OFI_TICK_COUNT", 500),
            ofi_tick_window_minutes=_env_int(
                "OFI_TICK_WINDOW_MINUTES", 30
            ),
            ai_enabled=_env_bool("AI_ENABLED", True),
            ai_interval_ms=_env_int("AI_INTERVAL_MS", 500),
            ai_window=_env_int("AI_WINDOW", 50),
            ai_candle_window=_env_int("AI_CANDLE_WINDOW", 240),
            ai_buy_threshold=_env_float("AI_BUY_THRESHOLD", 0.52),
            ai_sell_threshold=_env_float("AI_SELL_THRESHOLD", 0.48),
            ai_entropy_limit=_env_float("AI_ENTROPY_LIMIT", 0.90),
            ai_min_samples=_env_int("AI_MIN_SAMPLES", 30),
            ai_learning_rate=_env_float("AI_LEARNING_RATE", 0.01),
            ai_min_learning_rate=_env_float("AI_MIN_LEARNING_RATE", 0.001),
            ai_weight_decay=_env_float("AI_WEIGHT_DECAY", 0.01),
            ai_label_horizon=_env_int("AI_LABEL_HORIZON", 10),
            structure_lookback=_env_int("STRUCTURE_LOOKBACK", 120),
            structure_swing_strength=_env_int(
                "STRUCTURE_SWING_STRENGTH", 2
            ),
            max_open_positions=_env_int("MAX_OPEN_POSITIONS", 10),
            trailing_distance_points=_env_float(
                "TRAILING_DISTANCE_POINTS", 2000.0
            ),
            gold_trailing_points=_env_float(
                "GOLD_TRAILING_POINTS", 100.0
            ),
            flip_risk_percent=_env_float("FLIP_RISK_PERCENT", 2.0),
            atr_min_points=_env_float("ATR_MIN_POINTS", 10.0),
            pyramid_step_points=_env_float(
                "PYRAMID_STEP_POINTS", 1000.0
            ),
            sl_update_tolerance_points=_env_float(
                "SL_UPDATE_TOLERANCE_POINTS", 5.0
            ),
            reverse_pending=_env_bool("REVERSE_PENDING", True),
            ofi_flip_threshold=_env_float("OFI_FLIP_THRESHOLD", 0.05),
            flip_cooldown_seconds=_env_float(
                "FLIP_COOLDOWN_SECONDS", 5.0
            ),
            flip_atr_stop_mult=_env_float("FLIP_ATR_STOP_MULT", 1.5),
            flip_stop_cooldown_seconds=_env_float(
                "FLIP_STOP_COOLDOWN_SECONDS", 300.0
            ),
            flip_ofi_window=_env_int("FLIP_OFI_WINDOW", 10),
            flip_ofi_min_samples=_env_int("FLIP_OFI_MIN_SAMPLES", 4),
            flip_htf=_env("FLIP_HTF", "M5").upper() or "M5",
            flip_htf2=_env("FLIP_HTF2", "M15").upper() or "M15",
            flip_htf3=_env("FLIP_HTF3", "H1").upper() or "H1",
            flip_h1_filter=_env_bool("FLIP_H1_FILTER", True),
            flip_h1_veto=_env_bool("FLIP_H1_VETO", True),
            flip_session_filter=_env_bool("FLIP_SESSION_FILTER", True),
            flip_timeframe_confirm_bars=_env_int(
                "FLIP_TIMEFRAME_CONFIRM_BARS", 3
            ),
            flip_require_htf2=_env_bool("FLIP_REQUIRE_HTF2", True),
            flip_range_guard=_env_bool("FLIP_RANGE_GUARD", True),
            flip_min_extreme_atr=_env_float(
                "FLIP_MIN_EXTREME_ATR", 0.35
            ),
            flip_loss_guard_seconds=_env_float(
                "FLIP_LOSS_GUARD_SECONDS", 900.0
            ),
            flip_choch_enabled=_env_bool("FLIP_CHOCH_ENABLED", True),
            flip_choch_body_atr=_env_float(
                "FLIP_CHOCH_BODY_ATR", 0.60
            ),
            flip_choch_body_avg_mult=_env_float(
                "FLIP_CHOCH_BODY_AVG_MULT", 1.6
            ),
            flip_choch_close_pos=_env_float(
                "FLIP_CHOCH_CLOSE_POS", 0.65
            ),
            flip_choch_risk_percent=_env_float(
                "FLIP_CHOCH_RISK_PERCENT", 1.0
            ),
            flip_choch_cooldown_seconds=_env_float(
                "FLIP_CHOCH_COOLDOWN_SECONDS", 90.0
            ),
            flip_choch_lookback=_env_int("FLIP_CHOCH_LOOKBACK", 60),
            flip_choch_stop_atr=_env_float("FLIP_CHOCH_STOP_ATR", 1.2),
            flip_choch_respect_entropy=_env_bool(
                "FLIP_CHOCH_RESPECT_ENTROPY", True
            ),
            flip_stop_atr_floor=_env_float("FLIP_STOP_ATR_FLOOR", 0.6),
            flip_smc_veto=_env_bool("FLIP_SMC_VETO", True),
            flip_smc_ob_near_atr=_env_float("FLIP_SMC_OB_NEAR_ATR", 1.0),
            flip_smc_veto_score=_env_float("FLIP_SMC_VETO_SCORE", 1.0),
            flip_scale_in_max_levels=_env_int(
                "FLIP_SCALE_IN_MAX_LEVELS", 10
            ),
            flip_scale_in_min_ai=_env_float("FLIP_SCALE_IN_MIN_AI", 0.35),
            flip_basket_risk_cap_percent=_env_float(
                "FLIP_BASKET_RISK_CAP_PERCENT", 2.0
            ),
            flip_structure_filter=_env_bool("FLIP_STRUCTURE_FILTER", True),
            flip_fake_break_veto=_env_bool("FLIP_FAKE_BREAK_VETO", True),
            flip_structure_risk_mult=_env_float(
                "FLIP_STRUCTURE_RISK_MULT", 1.2
            ),
            daily_drawdown_use_balance=_env_bool(
                "DAILY_DRAWDOWN_USE_BALANCE", True
            ),
            flip_pyramid_atr_mult=_env_float(
                "FLIP_PYRAMID_ATR_MULT", 0.5
            ),
            flip_add_risk_percent=_env_float(
                "FLIP_ADD_RISK_PERCENT", 0.5
            ),
            flip_basket_tp_usd=_env_float("FLIP_BASKET_TP_USD", 0.0),
            flip_basket_tp_min_usd=_env_float(
                "FLIP_BASKET_TP_MIN_USD", 3.0
            ),
            flip_basket_sl_usd=_env_float("FLIP_BASKET_SL_USD", 12.0),
            flip_trail_enabled=_env_bool("FLIP_TRAIL_ENABLED", True),
            flip_adopt_external=_env_bool("FLIP_ADOPT_EXTERNAL", True),
            flip_trail_arm_usd=_env_float("FLIP_TRAIL_ARM_USD", 2.0),
            flip_trail_arm_r=_env_float("FLIP_TRAIL_ARM_R", 0.25),
            flip_trail_giveback_usd=_env_float(
                "FLIP_TRAIL_GIVEBACK_USD", 1.0
            ),
            flip_trail_giveback_frac=_env_float(
                "FLIP_TRAIL_GIVEBACK_FRAC", 0.30
            ),
            flip_ai_exit_enabled=_env_bool("FLIP_AI_EXIT_ENABLED", True),
            flip_ai_exit_min_seconds=_env_float(
                "FLIP_AI_EXIT_MIN_SECONDS", 60.0
            ),
            flip_ai_exit_min_loss_usd=_env_float(
                "FLIP_AI_EXIT_MIN_LOSS_USD", 1.5
            ),
            flip_ai_exit_entropy=_env_float(
                "FLIP_AI_EXIT_ENTROPY", 0.65
            ),
            flip_ai_exit_prob=_env_float("FLIP_AI_EXIT_PROB", 0.72),
            flip_ai_exit_confirm_seconds=_env_float(
                "FLIP_AI_EXIT_CONFIRM_SECONDS", 8.0
            ),
            flip_ai_exit_require_structure=_env_bool(
                "FLIP_AI_EXIT_REQUIRE_STRUCTURE", True
            ),
            flip_ai_exit_cooldown_seconds=_env_float(
                "FLIP_AI_EXIT_COOLDOWN_SECONDS", 300.0
            ),
            flip_cycle_cooldown_seconds=_env_float(
                "FLIP_CYCLE_COOLDOWN_SECONDS", 20.0
            ),
            flip_profile=(os.environ.get("FLIP_PROFILE") or "scalp").strip().lower(),
            flip_profit_target=_env_float("FLIP_PROFIT_TARGET", 0.0),
            flip_book_profit_target=_env_float(
                "FLIP_BOOK_PROFIT_TARGET", 0.0
            ),
            flip_inst_windows=(
                os.environ.get("FLIP_INST_WINDOWS")
                or "13:00-16:00,18:00-21:00"
            ),
            flip_inst_slices=_env_int("FLIP_INST_SLICES", 6),
            flip_inst_slice_minutes=_env_float(
                "FLIP_INST_SLICE_MINUTES", 20.0
            ),
            flip_inst_slice_atr=_env_float("FLIP_INST_SLICE_ATR", 0.25),
            flip_inst_stop_atr=_env_float("FLIP_INST_STOP_ATR", 1.5),
            flip_inst_risk_percent=_env_float(
                "FLIP_INST_RISK_PERCENT", 0.5
            ),
            flip_inst_min_ai=_env_float("FLIP_INST_MIN_AI", 0.35),
            flip_inst_h1_conviction=_env_float(
                "FLIP_INST_H1_CONVICTION", 1.5
            ),
            flip_inst_veto_conviction=_env_float(
                "FLIP_INST_VETO_CONVICTION", 1.2
            ),
            flip_inst_override_scale=_env_float(
                "FLIP_INST_OVERRIDE_SCALE", 0.5
            ),
            flip_inst_m5_veto=_env_bool("FLIP_INST_M5_VETO", False),
            flip_ai_gate_skill=_env_float("FLIP_AI_GATE_SKILL", 0.0),
            flip_ai_gate_labels=_env_int("FLIP_AI_GATE_LABELS", 300),
            flip_entry_model=(
                _env("FLIP_ENTRY_MODEL", "ai").lower() or "ai"
            ),
            flip_ml_model_path=_env(
                "FLIP_ML_MODEL_PATH", "models/entry_lgbm.txt"
            ),
            flip_ml_min_prob=_env_float("FLIP_ML_MIN_PROB", 0.60),
            flip_ai_entry_min_prob=_env_float(
                "FLIP_AI_ENTRY_MIN_PROB", 0.55
            ),
            flip_ml_fallback_structure=_env_bool(
                "FLIP_ML_FALLBACK_STRUCTURE", False
            ),
            flip_spread_ratio_max=_env_float(
                "FLIP_SPREAD_RATIO_MAX", 0.35
            ),
            flip_block_hours=_env("FLIP_BLOCK_HOURS", "21,22"),
            flip_trade_db=_env("FLIP_TRADE_DB", "data/flipper.sqlite"),
            flip_swing_model_dir=_env("FLIP_SWING_MODEL_DIR", "models/ezee"),
            flip_swing_target=_env("FLIP_SWING_TARGET", "THL_3H"),
            flip_swing_candle_tf=_env("FLIP_SWING_CANDLE_TF", "M10"),
            flip_swing_model_bars=_env_int("FLIP_SWING_MODEL_BARS", 900),
            flip_swing_min_prob=_env_float("FLIP_SWING_MIN_PROB", 0.55),
            flip_swing_sl_atr=_env_float("FLIP_SWING_SL_ATR", 1.75),
            flip_swing_tp_atr=_env_float("FLIP_SWING_TP_ATR", 1.75),
            flip_swing_partial_frac=_env_float(
                "FLIP_SWING_PARTIAL_FRAC", 0.40
            ),
            flip_swing_partial_at=_env_float("FLIP_SWING_PARTIAL_AT", 0.35),
            flip_swing_be_buffer_atr=_env_float(
                "FLIP_SWING_BE_BUFFER_ATR", 0.02
            ),
            flip_swing_trail_atr=_env_float("FLIP_SWING_TRAIL_ATR", 1.0),
            flip_swing_trail_arm_r=_env_float(
                "FLIP_SWING_TRAIL_ARM_R", 1.0
            ),
            flip_swing_extend_prob=_env_float(
                "FLIP_SWING_EXTEND_PROB", 0.60
            ),
            flip_swing_extend_atr=_env_float("FLIP_SWING_EXTEND_ATR", 3.5),
            flip_swing_risk_percent=_env_float(
                "FLIP_SWING_RISK_PERCENT", 0.5
            ),
            flip_swing_add_atr=_env_float("FLIP_SWING_ADD_ATR", 0.5),
            flip_swing_max_levels=_env_int("FLIP_SWING_MAX_LEVELS", 4),
            flip_swing_add_risk_percent=_env_float(
                "FLIP_SWING_ADD_RISK_PERCENT", 0.25
            ),
            flip_swing_windows=_env(
                "FLIP_SWING_WINDOWS", "07:00-20:00"
            ),
            flip_swing_h1_veto=_env_bool("FLIP_SWING_H1_VETO", True),
            flip_swing_fallback_structure=_env_bool(
                "FLIP_SWING_FALLBACK_STRUCTURE", False
            ),
            flip_swing_basket_sl_usd=_env_float(
                "FLIP_SWING_BASKET_SL_USD", 0.0
            ),
            flip_swing_cycle_cooldown_seconds=_env_float(
                "FLIP_SWING_CYCLE_COOLDOWN_SECONDS", 300.0
            ),
            flip_quant_enabled=_env_bool("FLIP_QUANT_ENABLED", True),
            flip_quant_model_dir=_env(
                "FLIP_QUANT_MODEL_DIR", "models/quant"
            ),
            flip_quant_context_path=_env(
                "FLIP_QUANT_CONTEXT_PATH", "data/quant/macro_context.csv"
            ),
            flip_quant_min_prob=_env_float("FLIP_QUANT_MIN_PROB", 0.60),
            flip_quant_a_plus_prob=_env_float(
                "FLIP_QUANT_A_PLUS_PROB", 0.85
            ),
            flip_quant_risk_percent=_env_float(
                "FLIP_QUANT_RISK_PERCENT", 1.5
            ),
            flip_quant_max_risk_percent=_env_float(
                "FLIP_QUANT_MAX_RISK_PERCENT", 2.0
            ),
            flip_quant_cot_z=_env_float("FLIP_QUANT_COT_Z", 2.0),
            flip_quant_fixed_lot=_env_float(
                "FLIP_QUANT_FIXED_LOT", 0.01
            ),
            flip_quant_ignore_risk_cap_for_min_lot=_env_bool(
                "FLIP_QUANT_IGNORE_RISK_CAP_FOR_MIN_LOT", True
            ),
            flip_quant_safe_capital=_env_float(
                "FLIP_QUANT_SAFE_CAPITAL", 300.0
            ),
            flip_quant_safe_symbols=_env(
                "FLIP_QUANT_SAFE_SYMBOLS",
                "GBPJPY,USDJPY,AUDUSD,NZDUSD,USDCAD",
            ),
            flip_quant_high_vol_symbols=_env(
                "FLIP_QUANT_HIGH_VOL_SYMBOLS",
                "XAUUSD,GOLD,NAS100,US100",
            ),
            flip_quant_h4_ema_fast=_env_int(
                "FLIP_QUANT_H4_EMA_FAST", 20
            ),
            flip_quant_h4_ema_slow=_env_int(
                "FLIP_QUANT_H4_EMA_SLOW", 50
            ),
            flip_quant_d1_bars=_env_int("FLIP_QUANT_D1_BARS", 700),
            flip_quant_h4_bars=_env_int("FLIP_QUANT_H4_BARS", 400),
            flip_quant_w1_bars=_env_int("FLIP_QUANT_W1_BARS", 300),
            flip_quant_fallback_ezee=_env_bool(
                "FLIP_QUANT_FALLBACK_EZEE", True
            ),
        )
        return settings

    def with_overrides(self, **kwargs) -> "Settings":
        return replace(self, **kwargs)

    def validate(self, require_credentials: bool = True) -> None:
        errors: list[str] = []

        frames = self.active_timeframes()
        if not frames:
            errors.append("TIMEFRAMES must contain at least one timeframe")
        for frame in frames:
            if frame not in VALID_TIMEFRAMES:
                errors.append(
                    f"TIMEFRAMES must use {sorted(VALID_TIMEFRAMES)}, "
                    f"got {frame!r}"
                )
        if self.timeframe not in VALID_TIMEFRAMES:
            errors.append(
                f"TIMEFRAME must be one of {sorted(VALID_TIMEFRAMES)}, got {self.timeframe!r}"
            )
        if not self.symbols:
            errors.append("SYMBOLS must contain at least one symbol")
        if self.history_candles < 50:
            errors.append("HISTORY_CANDLES must be at least 50")
        if self.rsi_period < 2:
            errors.append("RSI_PERIOD must be at least 2")
        if not 0 < self.rsi_oversold < 50:
            errors.append("RSI_OVERSOLD must be between 0 and 50")
        if not 50 < self.rsi_overbought < 100:
            errors.append("RSI_OVERBOUGHT must be between 50 and 100")
        for parser in (self.rsi_profile_map, self.rsi_symbol_level_map):
            try:
                parser()
            except ValueError as exc:
                errors.append(str(exc))
        if self.entry_mode not in {"signal", "always"}:
            errors.append("ENTRY_MODE must be 'signal' or 'always'")
        if self.atr_period < 2:
            errors.append("ATR_PERIOD must be at least 2")
        trend_label = (self.trend_timeframe or "").strip().upper()
        if (
            trend_label
            and trend_label not in VALID_TIMEFRAMES
            and trend_label not in {"AUTO", "OFF", "NONE"}
        ):
            errors.append(
                f"TREND_TIMEFRAME must be blank, AUTO, OFF or one of "
                f"{sorted(VALID_TIMEFRAMES)}, got {self.trend_timeframe!r}"
            )
        if self.trend_ema_period < 2:
            errors.append("TREND_EMA_PERIOD must be at least 2")
        if self.max_bursts_per_day < 0:
            errors.append("MAX_BURSTS_PER_DAY cannot be negative")
        if self.trade_hours_utc:
            parts = self.trade_hours_utc.split("-")
            valid_hours = False
            if len(parts) == 2:
                try:
                    start_hour, end_hour = (int(part) for part in parts)
                    valid_hours = (
                        0 <= start_hour <= 23 and 0 <= end_hour <= 24
                    )
                except ValueError:
                    valid_hours = False
            if not valid_hours:
                errors.append(
                    "TRADE_HOURS_UTC must be blank or HH-HH in UTC, "
                    "for example 7-21"
                )
        if self.base_lot <= 0:
            errors.append("BASE_LOT must be positive")
        if self.martingale_mult < 1:
            errors.append("MARTINGALE_MULT must be at least 1")
        if self.max_levels < 1:
            errors.append("MAX_LEVELS must be at least 1")
        if not 1 <= self.max_baskets_per_symbol <= 999:
            errors.append("MAX_BASKETS_PER_SYMBOL must be between 1 and 999")
        if not 0 < self.signal_risk_percent <= 100:
            errors.append("SIGNAL_RISK_PERCENT must be in (0, 100]")
        if self.basket_risk_atr <= 0:
            errors.append("BASKET_RISK_ATR must be positive")
        if self.basket_tp_ladder_atr < 0:
            errors.append("BASKET_TP_LADDER_ATR cannot be negative")
        if self.grid_step_atr <= 0 and self.grid_step_min_points <= 0:
            errors.append("Set GRID_STEP_ATR or GRID_STEP_MIN_POINTS above zero")
        if self.basket_tp_atr <= 0 and self.basket_tp_min_points <= 0:
            errors.append("Set BASKET_TP_ATR or BASKET_TP_MIN_POINTS above zero")
        if not 0 < self.max_daily_drawdown <= 100:
            errors.append("MAX_DAILY_DRAWDOWN must be in (0, 100]")
        if self.max_total_volume <= 0:
            errors.append("MAX_TOTAL_VOLUME must be positive")
        if self.max_total_volume < self.base_lot:
            errors.append("MAX_TOTAL_VOLUME must be at least BASE_LOT")
        if self.max_global_volume <= 0:
            errors.append("MAX_GLOBAL_VOLUME must be positive")
        if self.max_global_volume < self.base_lot:
            errors.append("MAX_GLOBAL_VOLUME must be at least BASE_LOT")
        if self.breaker_close_scope not in {"all", "bot"}:
            errors.append("BREAKER_CLOSE_SCOPE must be 'all' or 'bot'")
        if self.free_margin_buffer < 0:
            errors.append("FREE_MARGIN_BUFFER cannot be negative")
        if self.chart_candles < 10:
            errors.append("CHART_CANDLES must be at least 10")
        if self.engine not in {"ofi", "legacy", "flip"}:
            errors.append("ENGINE must be 'ofi', 'legacy' or 'flip'")
        if not 0 < self.ofi_threshold < 1:
            errors.append("OFI_THRESHOLD must be between 0 and 1")
        if self.ofi_depth < 1:
            errors.append("OFI_DEPTH must be at least 1")
        if self.ofi_entry_buffer_points < 0:
            errors.append("OFI_ENTRY_BUFFER_POINTS cannot be negative")
        if self.ofi_pending_ttl < 0:
            errors.append("OFI_PENDING_TTL cannot be negative")
        if self.ofi_tick_count < 10:
            errors.append("OFI_TICK_COUNT must be at least 10")
        if self.ofi_tick_window_minutes < 1:
            errors.append("OFI_TICK_WINDOW_MINUTES must be at least 1")
        if not 0 < self.ofi_tick_threshold < 1:
            errors.append("OFI_TICK_THRESHOLD must be between 0 and 1")
        if self.ai_interval_ms < 100:
            errors.append("AI_INTERVAL_MS must be at least 100")
        if self.ai_window < 5:
            errors.append("AI_WINDOW must be at least 5")
        if self.ai_candle_window < 20:
            errors.append("AI_CANDLE_WINDOW must be at least 20")
        if self.structure_lookback < 20:
            errors.append("STRUCTURE_LOOKBACK must be at least 20")
        if self.structure_swing_strength < 1:
            errors.append("STRUCTURE_SWING_STRENGTH must be at least 1")
        if not 0 < self.ai_sell_threshold < self.ai_buy_threshold < 1:
            errors.append(
                "AI thresholds must satisfy 0 < AI_SELL_THRESHOLD < "
                "AI_BUY_THRESHOLD < 1"
            )
        if not 0 < self.ai_entropy_limit <= 1:
            errors.append("AI_ENTROPY_LIMIT must be in (0, 1]")
        if self.ai_min_samples < 0:
            errors.append("AI_MIN_SAMPLES cannot be negative")
        if not 1 <= self.max_open_positions <= 100:
            errors.append("MAX_OPEN_POSITIONS must be between 1 and 100")
        if self.trailing_distance_points <= 0:
            errors.append("TRAILING_DISTANCE_POINTS must be positive")
        if self.gold_trailing_points <= 0:
            errors.append("GOLD_TRAILING_POINTS must be positive")
        if not 0 < self.flip_risk_percent <= 100:
            errors.append("FLIP_RISK_PERCENT must be in (0, 100]")
        if self.atr_min_points < 0:
            errors.append("ATR_MIN_POINTS cannot be negative")
        if self.ofi_flip_threshold < 0:
            errors.append("OFI_FLIP_THRESHOLD cannot be negative")
        if self.flip_cooldown_seconds < 0:
            errors.append("FLIP_COOLDOWN_SECONDS cannot be negative")
        if self.flip_atr_stop_mult < 0:
            errors.append("FLIP_ATR_STOP_MULT cannot be negative")
        if self.flip_stop_cooldown_seconds < 0:
            errors.append("FLIP_STOP_COOLDOWN_SECONDS cannot be negative")
        if self.flip_ofi_window < 1:
            errors.append("FLIP_OFI_WINDOW must be at least 1")
        if not 1 <= self.flip_ofi_min_samples <= self.flip_ofi_window:
            errors.append(
                "FLIP_OFI_MIN_SAMPLES must be between 1 and FLIP_OFI_WINDOW"
            )
        if self.flip_htf not in VALID_TIMEFRAMES:
            errors.append("FLIP_HTF must be a valid timeframe")
        if self.flip_htf2 not in VALID_TIMEFRAMES:
            errors.append("FLIP_HTF2 must be a valid timeframe")
        if self.flip_htf3 not in VALID_TIMEFRAMES:
            errors.append("FLIP_HTF3 must be a valid timeframe")
        if self.flip_timeframe_confirm_bars < 1:
            errors.append("FLIP_TIMEFRAME_CONFIRM_BARS must be at least 1")
        if self.flip_loss_guard_seconds < 0:
            errors.append("FLIP_LOSS_GUARD_SECONDS cannot be negative")
        if self.flip_min_extreme_atr < 0:
            errors.append("FLIP_MIN_EXTREME_ATR cannot be negative")
        if self.flip_choch_body_atr <= 0:
            errors.append("FLIP_CHOCH_BODY_ATR must be positive")
        if self.flip_choch_body_avg_mult <= 0:
            errors.append("FLIP_CHOCH_BODY_AVG_MULT must be positive")
        if not 0.5 <= self.flip_choch_close_pos < 1.0:
            errors.append("FLIP_CHOCH_CLOSE_POS must be in [0.5, 1.0)")
        if not 0 < self.flip_choch_risk_percent <= 100:
            errors.append("FLIP_CHOCH_RISK_PERCENT must be in (0, 100]")
        if self.flip_choch_cooldown_seconds < 0:
            errors.append("FLIP_CHOCH_COOLDOWN_SECONDS cannot be negative")
        if self.flip_choch_lookback < 24:
            errors.append("FLIP_CHOCH_LOOKBACK must be at least 24")
        if self.flip_choch_stop_atr <= 0:
            errors.append("FLIP_CHOCH_STOP_ATR must be positive")
        if self.flip_stop_atr_floor <= 0:
            errors.append("FLIP_STOP_ATR_FLOOR must be positive")
        if self.flip_stop_atr_floor > self.flip_choch_stop_atr:
            errors.append(
                "FLIP_STOP_ATR_FLOOR cannot exceed FLIP_CHOCH_STOP_ATR"
            )
        if self.flip_smc_ob_near_atr < 0:
            errors.append("FLIP_SMC_OB_NEAR_ATR cannot be negative")
        if self.flip_smc_veto_score < 0:
            errors.append("FLIP_SMC_VETO_SCORE cannot be negative")
        if self.flip_scale_in_max_levels < 1:
            errors.append("FLIP_SCALE_IN_MAX_LEVELS must be at least 1")
        if not 0 <= self.flip_scale_in_min_ai <= 1:
            errors.append("FLIP_SCALE_IN_MIN_AI must be in [0, 1]")
        if not 0 < self.flip_basket_risk_cap_percent <= 100:
            errors.append("FLIP_BASKET_RISK_CAP_PERCENT must be in (0, 100]")
        if not 1.0 <= self.flip_structure_risk_mult <= 1.5:
            errors.append("FLIP_STRUCTURE_RISK_MULT must be in [1.0, 1.5]")
        if self.flip_pyramid_atr_mult <= 0:
            errors.append("FLIP_PYRAMID_ATR_MULT must be positive")
        if not 0 < self.flip_add_risk_percent <= 100:
            errors.append("FLIP_ADD_RISK_PERCENT must be in (0, 100]")
        if self.flip_basket_tp_usd < 0:
            errors.append("FLIP_BASKET_TP_USD cannot be negative")
        if self.flip_basket_tp_usd > 0 and not (
            0 <= self.flip_basket_tp_min_usd <= self.flip_basket_tp_usd
        ):
            errors.append(
                "FLIP_BASKET_TP_MIN_USD must be between 0 and the max"
            )
        if self.flip_basket_sl_usd <= 0:
            errors.append("FLIP_BASKET_SL_USD must be positive")
        if self.flip_trail_arm_usd < 0:
            errors.append("FLIP_TRAIL_ARM_USD cannot be negative")
        if self.flip_trail_arm_r < 0:
            errors.append("FLIP_TRAIL_ARM_R cannot be negative")
        if self.flip_trail_giveback_usd <= 0:
            errors.append("FLIP_TRAIL_GIVEBACK_USD must be positive")
        if not 0 <= self.flip_trail_giveback_frac < 1:
            errors.append("FLIP_TRAIL_GIVEBACK_FRAC must be in [0, 1)")
        if self.flip_ai_exit_min_seconds < 0:
            errors.append("FLIP_AI_EXIT_MIN_SECONDS cannot be negative")
        if self.flip_ai_exit_min_loss_usd < 0:
            errors.append("FLIP_AI_EXIT_MIN_LOSS_USD cannot be negative")
        if not 0 < self.flip_ai_exit_entropy <= 1:
            errors.append("FLIP_AI_EXIT_ENTROPY must be in (0, 1]")
        if not 0.5 < self.flip_ai_exit_prob < 1:
            errors.append("FLIP_AI_EXIT_PROB must be in (0.5, 1)")
        if self.flip_ai_exit_confirm_seconds < 0:
            errors.append("FLIP_AI_EXIT_CONFIRM_SECONDS cannot be negative")
        if self.flip_ai_exit_cooldown_seconds < 0:
            errors.append("FLIP_AI_EXIT_COOLDOWN_SECONDS cannot be negative")
        if self.flip_cycle_cooldown_seconds < 0:
            errors.append("FLIP_CYCLE_COOLDOWN_SECONDS cannot be negative")
        if self.pyramid_step_points <= 0:
            errors.append("PYRAMID_STEP_POINTS must be positive")
        if self.flip_inst_slices < 1:
            errors.append("FLIP_INST_SLICES must be at least 1")
        if self.flip_inst_stop_atr <= 0:
            errors.append("FLIP_INST_STOP_ATR must be positive")
        if self.flip_inst_risk_percent < 0:
            errors.append("FLIP_INST_RISK_PERCENT cannot be negative")
        if self.flip_inst_h1_conviction <= 0:
            errors.append("FLIP_INST_H1_CONVICTION must be positive")
        if self.flip_inst_veto_conviction <= 0:
            errors.append("FLIP_INST_VETO_CONVICTION must be positive")
        if not 0.0 <= self.flip_inst_override_scale <= 1.0:
            errors.append("FLIP_INST_OVERRIDE_SCALE must be in [0, 1]")
        if self.flip_ai_gate_labels < 0:
            errors.append("FLIP_AI_GATE_LABELS cannot be negative")
        if self.flip_entry_model not in {"ai", "ml", "structure"}:
            errors.append("FLIP_ENTRY_MODEL must be ai, ml or structure")
        if not 0.0 < self.flip_ml_min_prob < 1.0:
            errors.append("FLIP_ML_MIN_PROB must be in (0, 1)")
        if not 0.0 < self.flip_ai_entry_min_prob < 1.0:
            errors.append("FLIP_AI_ENTRY_MIN_PROB must be in (0, 1)")
        if self.flip_spread_ratio_max < 0:
            errors.append("FLIP_SPREAD_RATIO_MAX cannot be negative")
        if self.flip_inst_windows.strip():
            from core.institutional import parse_windows

            if not parse_windows(self.flip_inst_windows):
                errors.append(
                    "FLIP_INST_WINDOWS must look like 13:00-16:00,18:00-21:00"
                )
        if self.sl_update_tolerance_points < 0:
            errors.append("SL_UPDATE_TOLERANCE_POINTS cannot be negative")
        if not 0.5 <= self.flip_swing_min_prob < 1.0:
            errors.append("FLIP_SWING_MIN_PROB must be in [0.5, 1)")
        if self.flip_quant_fixed_lot < 0:
            errors.append("FLIP_QUANT_FIXED_LOT cannot be negative")
        if self.flip_book_profit_target < 0:
            errors.append("FLIP_BOOK_PROFIT_TARGET cannot be negative")
        if self.flip_swing_sl_atr <= 0:
            errors.append("FLIP_SWING_SL_ATR must be positive")
        if self.flip_swing_tp_atr <= 0:
            errors.append("FLIP_SWING_TP_ATR must be positive")
        if not 0.0 < self.flip_swing_partial_frac < 1.0:
            errors.append("FLIP_SWING_PARTIAL_FRAC must be in (0, 1)")
        if not 0.0 < self.flip_swing_partial_at < 1.0:
            errors.append("FLIP_SWING_PARTIAL_AT must be in (0, 1)")
        if self.flip_swing_be_buffer_atr < 0:
            errors.append("FLIP_SWING_BE_BUFFER_ATR cannot be negative")
        if self.flip_swing_trail_atr <= 0:
            errors.append("FLIP_SWING_TRAIL_ATR must be positive")
        if self.flip_swing_trail_arm_r < 0:
            errors.append("FLIP_SWING_TRAIL_ARM_R cannot be negative")
        if not 0.5 <= self.flip_swing_extend_prob < 1.0:
            errors.append("FLIP_SWING_EXTEND_PROB must be in [0.5, 1)")
        if self.flip_swing_extend_atr <= 0:
            errors.append("FLIP_SWING_EXTEND_ATR must be positive")
        if not 0.0 < self.flip_swing_risk_percent <= 100.0:
            errors.append("FLIP_SWING_RISK_PERCENT must be in (0, 100]")
        if self.flip_swing_add_atr <= 0:
            errors.append("FLIP_SWING_ADD_ATR must be positive")
        if self.flip_swing_max_levels < 1:
            errors.append("FLIP_SWING_MAX_LEVELS must be at least 1")
        if self.flip_swing_add_risk_percent < 0:
            errors.append("FLIP_SWING_ADD_RISK_PERCENT cannot be negative")
        if self.flip_swing_basket_sl_usd < 0:
            errors.append("FLIP_SWING_BASKET_SL_USD cannot be negative")
        if self.flip_swing_cycle_cooldown_seconds < 0:
            errors.append(
                "FLIP_SWING_CYCLE_COOLDOWN_SECONDS cannot be negative"
            )
        if self.flip_swing_candle_tf.upper() not in VALID_TIMEFRAMES:
            errors.append(
                f"FLIP_SWING_CANDLE_TF must be one of {sorted(VALID_TIMEFRAMES)}"
            )
        if self.flip_swing_windows.strip():
            from core.institutional import parse_windows

            if not parse_windows(self.flip_swing_windows):
                errors.append(
                    "FLIP_SWING_WINDOWS must look like 07:00-20:00"
                )
        if not 0.5 <= self.flip_quant_min_prob < 1.0:
            errors.append("FLIP_QUANT_MIN_PROB must be in [0.5, 1)")
        if not 0.5 <= self.flip_quant_a_plus_prob < 1.0:
            errors.append("FLIP_QUANT_A_PLUS_PROB must be in [0.5, 1)")
        if self.flip_quant_risk_percent <= 0 or self.flip_quant_risk_percent > 100:
            errors.append("FLIP_QUANT_RISK_PERCENT must be in (0, 100]")
        if (
            self.flip_quant_max_risk_percent <= 0
            or self.flip_quant_max_risk_percent > 100
        ):
            errors.append(
                "FLIP_QUANT_MAX_RISK_PERCENT must be in (0, 100]"
            )
        if self.flip_quant_cot_z < 0:
            errors.append("FLIP_QUANT_COT_Z cannot be negative")
        if self.flip_quant_safe_capital < 0:
            errors.append("FLIP_QUANT_SAFE_CAPITAL cannot be negative")
        if self.flip_quant_h4_ema_fast < 1:
            errors.append("FLIP_QUANT_H4_EMA_FAST must be positive")
        if self.flip_quant_h4_ema_slow <= self.flip_quant_h4_ema_fast:
            errors.append(
                "FLIP_QUANT_H4_EMA_SLOW must exceed FLIP_QUANT_H4_EMA_FAST"
            )
        if self.flip_quant_d1_bars < 260:
            errors.append("FLIP_QUANT_D1_BARS must be at least 260")
        if self.flip_quant_h4_bars < self.flip_quant_h4_ema_slow + 2:
            errors.append(
                "FLIP_QUANT_H4_BARS must exceed FLIP_QUANT_H4_EMA_SLOW"
            )
        if self.flip_quant_w1_bars < 60:
            errors.append("FLIP_QUANT_W1_BARS must be at least 60")

        if require_credentials:
            if not self.mt5_login:
                errors.append("MT5_LOGIN is required")
            elif self.mt5_login <= 0:
                errors.append("MT5_LOGIN must be a positive integer")
            if not self.mt5_password:
                errors.append("MT5_PASSWORD is required")
            if not self.mt5_server:
                errors.append("MT5_SERVER is required")

        if errors:
            raise ValueError("Invalid configuration: " + "; ".join(errors))

    def public_snapshot(self) -> dict:
        """A credential-free view safe to write into state.json."""

        return {
            "symbols": list(self.symbols),
            "timeframe": self.timeframe,
            "timeframes": list(self.active_timeframes()),
            "rsi_period": self.rsi_period,
            "rsi_oversold": self.rsi_oversold,
            "rsi_overbought": self.rsi_overbought,
            "rsi_profile": self.rsi_profile,
            "rsi_symbol_levels": self.rsi_symbol_levels,
            "entry_mode": self.entry_mode,
            "atr_period": self.atr_period,
            "use_closed_candles": self.use_closed_candles,
            "confirm_reversal": self.confirm_reversal,
            "trend_timeframe": self.trend_timeframe,
            "trend_ema_period": self.trend_ema_period,
            "trade_hours_utc": self.trade_hours_utc,
            "max_bursts_per_day": self.max_bursts_per_day,
            "base_lot": self.base_lot,
            "martingale_mult": self.martingale_mult,
            "max_levels": self.max_levels,
            "grid_step_atr": self.grid_step_atr,
            "grid_step_min_points": self.grid_step_min_points,
            "max_baskets_per_symbol": self.max_baskets_per_symbol,
            "signal_risk_percent": self.signal_risk_percent,
            "basket_risk_atr": self.basket_risk_atr,
            "basket_tp_ladder_atr": self.basket_tp_ladder_atr,
            "basket_tp_atr": self.basket_tp_atr,
            "basket_tp_min_points": self.basket_tp_min_points,
            "max_daily_drawdown": self.max_daily_drawdown,
            "max_total_volume": self.max_total_volume,
            "max_global_volume": self.max_global_volume,
            "max_spread_points": self.max_spread_points,
            "breaker_close_scope": self.breaker_close_scope,
            "magic": self.magic,
            "deviation": self.deviation,
            "dry_run": self.dry_run,
            "engine": self.engine,
            "flip_profile": self.flip_profile,
            "flip_inst_windows": self.flip_inst_windows,
            "flip_inst_slices": self.flip_inst_slices,
            "flip_inst_slice_minutes": self.flip_inst_slice_minutes,
            "flip_inst_slice_atr": self.flip_inst_slice_atr,
            "flip_inst_stop_atr": self.flip_inst_stop_atr,
            "flip_inst_risk_percent": self.flip_inst_risk_percent,
            "ofi_threshold": self.ofi_threshold,
            "ofi_depth": self.ofi_depth,
            "ofi_entry_buffer_points": self.ofi_entry_buffer_points,
            "ofi_tick_fallback": self.ofi_tick_fallback,
            "ofi_tick_threshold": self.ofi_tick_threshold,
            "ofi_tick_count": self.ofi_tick_count,
            "ofi_tick_window_minutes": self.ofi_tick_window_minutes,
            "ai_enabled": self.ai_enabled,
            "ai_interval_ms": self.ai_interval_ms,
            "ai_window": self.ai_window,
            "ai_candle_window": self.ai_candle_window,
            "ai_buy_threshold": self.ai_buy_threshold,
            "ai_sell_threshold": self.ai_sell_threshold,
            "ai_entropy_limit": self.ai_entropy_limit,
            "ai_min_samples": self.ai_min_samples,
            "structure_lookback": self.structure_lookback,
            "structure_swing_strength": self.structure_swing_strength,
            "max_open_positions": self.max_open_positions,
            "trailing_distance_points": self.trailing_distance_points,
            "gold_trailing_points": self.gold_trailing_points,
            "flip_risk_percent": self.flip_risk_percent,
            "atr_min_points": self.atr_min_points,
            "pyramid_step_points": self.pyramid_step_points,
            "sl_update_tolerance_points": self.sl_update_tolerance_points,
            "reverse_pending": self.reverse_pending,
            "ofi_flip_threshold": self.ofi_flip_threshold,
            "flip_cooldown_seconds": self.flip_cooldown_seconds,
            "flip_atr_stop_mult": self.flip_atr_stop_mult,
            "flip_stop_cooldown_seconds": self.flip_stop_cooldown_seconds,
            "flip_ofi_window": self.flip_ofi_window,
            "flip_ofi_min_samples": self.flip_ofi_min_samples,
            "flip_htf": self.flip_htf,
            "flip_htf2": self.flip_htf2,
            "flip_htf3": self.flip_htf3,
            "flip_h1_filter": self.flip_h1_filter,
            "flip_h1_veto": self.flip_h1_veto,
            "flip_session_filter": self.flip_session_filter,
            "flip_timeframe_confirm_bars": self.flip_timeframe_confirm_bars,
            "flip_require_htf2": self.flip_require_htf2,
            "flip_range_guard": self.flip_range_guard,
            "flip_min_extreme_atr": self.flip_min_extreme_atr,
            "flip_loss_guard_seconds": self.flip_loss_guard_seconds,
            "flip_choch_enabled": self.flip_choch_enabled,
            "flip_choch_body_atr": self.flip_choch_body_atr,
            "flip_choch_body_avg_mult": self.flip_choch_body_avg_mult,
            "flip_choch_close_pos": self.flip_choch_close_pos,
            "flip_choch_risk_percent": self.flip_choch_risk_percent,
            "flip_choch_cooldown_seconds": self.flip_choch_cooldown_seconds,
            "flip_choch_lookback": self.flip_choch_lookback,
            "flip_choch_stop_atr": self.flip_choch_stop_atr,
            "flip_choch_respect_entropy": self.flip_choch_respect_entropy,
            "flip_stop_atr_floor": self.flip_stop_atr_floor,
            "flip_smc_veto": self.flip_smc_veto,
            "flip_smc_ob_near_atr": self.flip_smc_ob_near_atr,
            "flip_smc_veto_score": self.flip_smc_veto_score,
            "flip_scale_in_max_levels": self.flip_scale_in_max_levels,
            "flip_scale_in_min_ai": self.flip_scale_in_min_ai,
            "flip_basket_risk_cap_percent": self.flip_basket_risk_cap_percent,
            "flip_structure_filter": self.flip_structure_filter,
            "flip_fake_break_veto": self.flip_fake_break_veto,
            "flip_structure_risk_mult": self.flip_structure_risk_mult,
            "daily_drawdown_use_balance": self.daily_drawdown_use_balance,
            "flip_pyramid_atr_mult": self.flip_pyramid_atr_mult,
            "flip_add_risk_percent": self.flip_add_risk_percent,
            "flip_basket_tp_usd": self.flip_basket_tp_usd,
            "flip_basket_tp_min_usd": self.flip_basket_tp_min_usd,
            "flip_basket_sl_usd": self.flip_basket_sl_usd,
            "flip_trail_enabled": self.flip_trail_enabled,
            "flip_adopt_external": self.flip_adopt_external,
            "flip_trail_arm_usd": self.flip_trail_arm_usd,
            "flip_trail_arm_r": self.flip_trail_arm_r,
            "flip_trail_giveback_usd": self.flip_trail_giveback_usd,
            "flip_trail_giveback_frac": self.flip_trail_giveback_frac,
            "flip_ai_exit_enabled": self.flip_ai_exit_enabled,
            "flip_ai_exit_min_seconds": self.flip_ai_exit_min_seconds,
            "flip_ai_exit_min_loss_usd": self.flip_ai_exit_min_loss_usd,
            "flip_ai_exit_entropy": self.flip_ai_exit_entropy,
            "flip_ai_exit_prob": self.flip_ai_exit_prob,
            "flip_ai_exit_confirm_seconds": self.flip_ai_exit_confirm_seconds,
            "flip_ai_exit_require_structure": self.flip_ai_exit_require_structure,
            "flip_ai_exit_cooldown_seconds": self.flip_ai_exit_cooldown_seconds,
            "flip_cycle_cooldown_seconds": self.flip_cycle_cooldown_seconds,
            "flip_profile": self.flip_profile,
            "flip_profit_target": self.flip_profit_target,
            "flip_book_profit_target": self.flip_book_profit_target,
            "flip_entry_model": self.flip_entry_model,
            "flip_ml_model_path": self.flip_ml_model_path,
            "flip_ml_min_prob": self.flip_ml_min_prob,
            "flip_ai_entry_min_prob": self.flip_ai_entry_min_prob,
            "flip_ml_fallback_structure": self.flip_ml_fallback_structure,
            "flip_spread_ratio_max": self.flip_spread_ratio_max,
            "flip_block_hours": self.flip_block_hours,
            "flip_inst_windows": self.flip_inst_windows,
            "flip_inst_slices": self.flip_inst_slices,
            "flip_inst_slice_minutes": self.flip_inst_slice_minutes,
            "flip_inst_slice_atr": self.flip_inst_slice_atr,
            "flip_inst_stop_atr": self.flip_inst_stop_atr,
            "flip_inst_risk_percent": self.flip_inst_risk_percent,
            "flip_inst_min_ai": self.flip_inst_min_ai,
            "flip_inst_h1_conviction": self.flip_inst_h1_conviction,
            "flip_inst_veto_conviction": self.flip_inst_veto_conviction,
            "flip_inst_override_scale": self.flip_inst_override_scale,
            "flip_inst_m5_veto": self.flip_inst_m5_veto,
            "flip_ai_gate_skill": self.flip_ai_gate_skill,
            "flip_ai_gate_labels": self.flip_ai_gate_labels,
            "flip_swing_model_dir": self.flip_swing_model_dir,
            "flip_swing_target": self.flip_swing_target,
            "flip_swing_candle_tf": self.flip_swing_candle_tf,
            "flip_swing_min_prob": self.flip_swing_min_prob,
            "flip_swing_sl_atr": self.flip_swing_sl_atr,
            "flip_swing_tp_atr": self.flip_swing_tp_atr,
            "flip_swing_partial_frac": self.flip_swing_partial_frac,
            "flip_swing_partial_at": self.flip_swing_partial_at,
            "flip_swing_trail_atr": self.flip_swing_trail_atr,
            "flip_swing_trail_arm_r": self.flip_swing_trail_arm_r,
            "flip_swing_extend_prob": self.flip_swing_extend_prob,
            "flip_swing_extend_atr": self.flip_swing_extend_atr,
            "flip_swing_risk_percent": self.flip_swing_risk_percent,
            "flip_swing_add_atr": self.flip_swing_add_atr,
            "flip_swing_max_levels": self.flip_swing_max_levels,
            "flip_swing_add_risk_percent": self.flip_swing_add_risk_percent,
            "flip_swing_windows": self.flip_swing_windows,
            "flip_swing_h1_veto": self.flip_swing_h1_veto,
            "flip_swing_basket_sl_usd": self.flip_swing_basket_sl_usd,
            "flip_quant_enabled": self.flip_quant_enabled,
            "flip_quant_model_dir": self.flip_quant_model_dir,
            "flip_quant_min_prob": self.flip_quant_min_prob,
            "flip_quant_a_plus_prob": self.flip_quant_a_plus_prob,
            "flip_quant_risk_percent": self.flip_quant_risk_percent,
            "flip_quant_max_risk_percent": self.flip_quant_max_risk_percent,
            "flip_quant_cot_z": self.flip_quant_cot_z,
            "flip_quant_safe_capital": self.flip_quant_safe_capital,
            "flip_quant_safe_symbols": self.flip_quant_safe_symbols,
            "flip_quant_fixed_lot": self.flip_quant_fixed_lot,
            "flip_quant_ignore_risk_cap_for_min_lot": (
                self.flip_quant_ignore_risk_cap_for_min_lot
            ),
            "flip_quant_high_vol_symbols": self.flip_quant_high_vol_symbols,
            "flip_quant_h4_ema_fast": self.flip_quant_h4_ema_fast,
            "flip_quant_h4_ema_slow": self.flip_quant_h4_ema_slow,
            "loop_interval": self.loop_interval,
        }


def parse_symbols(raw: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(raw, str):
        values = raw.split(",")
    else:
        values = list(raw)
    cleaned = tuple(str(v).strip().upper() for v in values if str(v).strip())
    return cleaned
