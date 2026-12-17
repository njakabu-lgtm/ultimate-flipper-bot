"""Ultimate Flipper bot entry point.

``python main.py --once`` is the GitHub Actions path: connect, scan, trade,
write ``state.json`` and exit.  ``--simulate`` exercises the full loop on a
deterministic synthetic market without Windows or MT5.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import urllib.error
import urllib.request
import sys
import time
from collections import deque
from logging.handlers import RotatingFileHandler
from datetime import datetime, timezone
from dataclasses import replace
from typing import Any, Sequence

from config import Settings, parse_symbols
from core.ai_agent import MicropriceAI
from core.basket_manager import Basket, BasketManager
from core.engine import (
    OFIEngine,
    atr,
    capital_gate,
    micro_price,
    order_flow_imbalance,
    quant_confluence,
)
from core.ezee_features import feature_frame
from core.ezee_model import EzeeBook
from core.ml_pipeline import (
    QuantBook,
    build_live_frame,
    ema_bias,
    weekly_bias_from_candles,
)
from core.symbols import canonical_symbol
from core.features import build_features
from core.growth import GrowthController
from core.institutional import (
    in_windows,
    metaorder_room,
    slice_due,
    volatility_target_volume,
)
from core.market_structure import analyze_structure, combine_structure
from core.ml_entry import EntryModel, ai_gate
from core.models import Account, Order, OrderBook, OrderResult, SymbolInfo, Tick
from core.mt5_client import MT5Client, MT5Error
from core.risk import calculate_dynamic_lot, risk_cap_breach
from core.risk_manager import DailyState, RiskManager
from core.simulator import SimulatedMT5Client
from core.spread_filter import check_spread, parse_hours, spread_ratio
from core.state_store import StateStore, utc_now_iso
from core.swing import (
    add_allowed,
    breakeven_stop,
    build_plan,
    extension_target,
    normalize_volume,
    partial_trigger_hit,
    partial_volume,
    r_multiple,
    should_extend,
    trail_stop,
)
from core.timeframe_council import TimeframeCouncil
from core.trade_db import TradeDB
from strategy.engine import FlipperStrategy

# Ceiling for the cash risk carried by every open swing basket combined,
# expressed as a share of balance.  Scale-ins are refused once the book
# would cross it.  Set to 0.0 to disable the ceiling.
MAX_AGGREGATE_RISK_PCT = 0.06

TIMEFRAME_MINUTES = {
    "M1": 1,
    "M5": 5,
    "M10": 10,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
    "W1": 10080,
}


def _ai_memory_key(snapshot: Any) -> tuple[int, int]:
    """Rank an AI snapshot by learned samples, then weight count."""

    if not isinstance(snapshot, dict):
        return (-1, -1)
    try:
        samples = int(snapshot.get("samples") or 0)
    except (TypeError, ValueError):
        samples = 0
    weights = snapshot.get("weights")
    trades = 0
    stats = snapshot.get("trade_skill")
    if isinstance(stats, dict):
        try:
            trades = int(stats.get("trades") or 0)
        except (TypeError, ValueError):
            trades = 0
    return (
        samples,
        len(weights) if isinstance(weights, (list, tuple)) else 0,
        trades,
    )


def build_logger(settings: Settings) -> logging.Logger:
    logger = logging.getLogger("flipper")
    logger.setLevel(getattr(logging, settings.log_level, logging.INFO))
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    if settings.log_file:
        directory = os.path.dirname(os.path.abspath(settings.log_file))
        os.makedirs(directory, exist_ok=True)
        file_handler = RotatingFileHandler(
            settings.log_file,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logging.getLogger("flipper.mt5").setLevel(logger.level)
    logging.getLogger("flipper.sim").setLevel(logger.level)
    return logger


def redact(text: str, secrets: Sequence[str]) -> str:
    cleaned = str(text)
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(str(secret), "***")
    return cleaned


def record(actions: list[dict], action: str, **fields: Any) -> dict:
    entry = {"time": utc_now_iso(), "action": action}
    entry.update(fields)
    actions.append(entry)
    return entry


def handoff_due(
    remaining: float,
    window: float,
    attempts: int,
    sent: bool,
    now: float,
    next_at: float,
    max_attempts: int = 3,
) -> bool:
    """Return true when the current block should dispatch its successor."""

    if sent or attempts >= max_attempts:
        return False
    if window <= 0:
        return False
    if remaining <= 0 or remaining > window:
        return False
    return now >= next_at


def dispatch_successor(
    logger: logging.Logger,
    *,
    repo: str | None = None,
    token: str | None = None,
    ref: str | None = None,
    dry_run: bool = False,
    max_seconds: int = 0,
    profile: str = "",
    symbols: str = "",
    workflow: str = "mt5_bot.yml",
    opener=None,
) -> bool:
    """Ask GitHub for the next continuous block before this one dies.

    A GitHub-hosted job stops at ``MAX_SECONDS`` whether or not the next cron
    actually fired.  Relying on the scheduler alone leaves a hole whenever a
    scheduled run is delayed or skipped, so the running block hands off to a
    fresh dispatch while it still has time to spare.  The successor is a
    ``workflow_dispatch`` against this branch, which picks up the same
    secrets, the same concurrency group and the same environment.

    The function is deliberately conservative: it refuses to fire outside
    Actions, refuses without a repository or token, and reports failure
    instead of raising so the trading loop is never poisoned by it.
    """

    if opener is None:
        opener = urllib.request.urlopen
    repo = (repo or os.environ.get("GITHUB_REPOSITORY") or "").strip()
    ref = (ref or os.environ.get("GITHUB_REF_NAME") or "main").strip()
    if os.environ.get("GITHUB_ACTIONS", "").lower() != "true":
        logger.info("Handoff skipped: not running inside GitHub Actions")
        return False
    if not repo or "/" not in repo:
        logger.warning("Handoff skipped: missing repository")
        return False

    # The state-sync token is often a Contents-only PAT, which cannot
    # dispatch.  Try it first, then fall back to the workflow's own token.
    candidates: list[str] = []
    for candidate in (
        token,
        os.environ.get("GH_TOKEN"),
        os.environ.get("GITHUB_TOKEN"),
    ):
        value = (candidate or "").strip()
        if value and value not in candidates:
            candidates.append(value)
    if not candidates:
        logger.warning("Handoff skipped: no token available")
        return False

    url = (
        f"https://api.github.com/repos/{repo}"
        f"/actions/workflows/{workflow}/dispatches"
    )
    payload = {
        "ref": ref,
        "inputs": {
            "action": "trade",
            "dry_run": "true" if dry_run else "false",
            "max_seconds": str(int(max_seconds or 20400)),
        },
    }
    if profile:
        payload["inputs"]["profile"] = profile
    if symbols:
        payload["inputs"]["symbols"] = symbols
    body = json.dumps(payload).encode("utf-8")

    for candidate in candidates:
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {candidate}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "ultimate-flipper-handoff",
            },
        )
        try:
            with opener(request, timeout=20) as response:
                status = getattr(response, "status", 0) or 0
        except urllib.error.HTTPError as exc:
            logger.warning("Handoff dispatch failed: HTTP %s", exc.code)
            continue
        except Exception as exc:  # noqa: BLE001 - never kill the loop
            logger.warning("Handoff dispatch failed: %s", exc)
            continue
        if status not in (200, 201, 204):
            logger.warning("Handoff dispatch returned %s", status)
            continue
        logger.info("Handoff dispatched: %s on %s", workflow, ref)
        return True
    return False


def save_check_state(
    store: StateStore,
    settings: Settings,
    report: dict | None,
    error: str | None,
    started: float,
    started_at: str,
) -> dict:
    """Persist a login/connection check without touching baskets or daily risk."""

    state = store.load()
    finished_at = utc_now_iso()
    ok = error is None
    report = report or {}
    account = report.get("account") or {}
    symbol_errors = report.get("errors") or []
    if account:
        state["account"] = account

    state["check"] = {
        "status": "ok" if ok and not symbol_errors else ("warning" if ok else "error"),
        "error": error,
        "errors": symbol_errors,
        "checked_at": finished_at,
        "account": account,
        "terminal": report.get("terminal") or {},
        "symbols": report.get("symbols") or {},
        "dry_run": settings.dry_run,
    }
    state["last_run"] = {
        "status": "ok" if ok and not symbol_errors else ("warning" if ok else "error"),
        "kind": "check",
        "error": error,
        "errors": symbol_errors,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_ms": int((time.monotonic() - started) * 1000),
        "actions": 0,
    }
    state.setdefault("actions", [])
    state["actions"] = (state.get("actions") or [])[-99:] + [
        {
            "time": finished_at,
            "action": "check",
            "ok": ok,
            "error": error,
        }
    ]
    if state.get("mode") in (None, "", "unknown"):
        state["mode"] = "check"
    if ok:
        store.append_history(state)
    store.save(state)
    return state


class FlipperBot:
    def __init__(
        self,
        settings: Settings,
        client: Any,
        store: StateStore,
        logger: logging.Logger,
        mode: str = "live",
    ):
        self.settings = settings
        self.client = client
        self.store = store
        self.logger = logger
        self.mode = mode
        self.strategy = FlipperStrategy(settings)
        self.baskets = BasketManager(settings)
        self.risk = RiskManager(settings)
        self.timeframe_council = TimeframeCouncil(
            confirm_bars=settings.flip_timeframe_confirm_bars
        )
        try:
            prior_state = store.load() or {}
        except Exception:
            prior_state = {}
        self.growth = GrowthController.from_dict(prior_state.get("growth"))
        self.bot_magics = self.baskets.bot_magics()
        self._adopted_tickets: set[int] = set()
        self._regime_seen: dict[str, str] = {}
        self._last_flip: dict[str, float] = {}
        self._flip_side: dict[str, str] = {}
        self._ofi_history: dict[str, deque] = {}
        self._last_stop: dict[str, float] = {}
        self._had_positions: dict[str, bool] = {}
        self._cycle_time: dict[str, float] = {}
        self._cycle_context: dict[str, dict] = {}
        self._loss_guard: dict[str, dict] = {}
        self._choch_time: dict[str, float] = {}
        self._ai_reversal_since: dict[str, tuple[str, float]] = {}
        self._basket_peak: dict[str, dict] = {}
        self._threshold_logged: dict[tuple[str, str | None], tuple] = {}
        self._trade_journal: deque = deque(
            prior_state.get("trade_journal") or [], maxlen=200
        )
        self.engine_name = (settings.engine or "legacy").lower()
        self.institutional = str(
            getattr(settings, "flip_profile", "scalp") or "scalp"
        ).lower().startswith("inst")
        self.swing = str(
            getattr(settings, "flip_profile", "scalp") or "scalp"
        ).lower().startswith("swing")
        self.ezee = (
            EzeeBook(
                getattr(settings, "flip_swing_model_dir", "models/ezee"),
                getattr(settings, "flip_swing_target", "THL_3H"),
                getattr(settings, "flip_swing_candle_tf", "M10"),
            )
            if self.swing
            else None
        )
        self.quant = (
            QuantBook(
                getattr(settings, "flip_quant_model_dir", "models/quant"),
                getattr(
                    settings,
                    "flip_quant_context_path",
                    "data/quant/macro_context.csv",
                ),
            )
            if getattr(settings, "flip_quant_enabled", True)
            else None
        )
        self._swing_state: dict[str, dict] = dict(
            prior_state.get("swing") or {}
        )
        self.ofi = OFIEngine(settings) if self.engine_name == "ofi" else None
        self.ai = (
            MicropriceAI(settings, logger) if settings.ai_enabled else None
        )
        if self.ai is not None:
            self.ai.start()
            prior_ai = prior_state.get("ai")
            prior_backup = prior_state.get("ai_backup")
            if _ai_memory_key(prior_backup) > _ai_memory_key(prior_ai):
                prior_ai = prior_backup
            self.ai.load(prior_ai)
        self.entry_model = EntryModel(
            getattr(settings, "flip_ml_model_path", "models/entry_lgbm.txt"),
            getattr(settings, "flip_ml_min_prob", 0.60),
        )
        self.trade_db = TradeDB(
            getattr(settings, "flip_trade_db", "data/flipper.sqlite")
        )
        self._blocked_hours = parse_hours(
            getattr(settings, "flip_block_hours", "21,22")
        )
        self._entry_gate: dict = {}

    def shutdown(self) -> None:
        if self.ai is not None:
            self.ai.stop()

    # ------------------------------------------------------------------
    # Entry gate
    # ------------------------------------------------------------------
    def _entry_allowed(
        self,
        symbol: str,
        direction: str,
        candles: Sequence[Any],
        raw: dict,
        tick: Tick,
        info: SymbolInfo,
        ai_prob: float = 0.5,
        ai_ready: bool = False,
        ai_trusted: bool = False,
    ) -> dict:
        """Spread, session and model approval for a structural direction.

        The gate never chooses a side.  It can only say no.  On a missing
        artefact it either falls back to the structure (configured) or
        stands down, so an untrained model can never silently trade.
        """

        mode = str(
            getattr(self.settings, "flip_entry_model", "ml") or "ml"
        ).lower()
        point = float(info.point or 0.0)
        atr_price = float(raw.get("atr_points", 0.0) or 0.0) * point
        spread_price = float(tick.spread or 0.0) * point
        ratio = spread_ratio(spread_price, atr_price)
        hour = datetime.now(timezone.utc).hour
        spread_decision = check_spread(
            spread_price=spread_price,
            atr_price=atr_price,
            max_ratio=float(self.settings.flip_spread_ratio_max),
            hour=hour,
            blocked_hours=self._blocked_hours,
        )
        gate = {
            "allowed": False,
            "reason": spread_decision.reason,
            "spread_ratio": round(ratio, 4),
            "ml_prob": None,
            "model_ready": (
                (ai_ready and ai_trusted)
                if mode == "ai"
                else self.entry_model.ready
            ),
            "mode": mode,
        }
        features = None
        if spread_decision.allowed and mode == "ai":
            allowed, reason, prob = ai_gate(
                ai_prob,
                direction,
                float(self.settings.flip_ai_entry_min_prob),
                ready=bool(ai_ready),
                trusted=bool(ai_trusted),
            )
            if reason in {"ai_untrusted", "ai_warming_up"} and bool(
                self.settings.flip_ml_fallback_structure
            ):
                allowed = True
                reason = f"{reason}_fallback"
            gate["allowed"] = allowed
            gate["reason"] = reason
            gate["ml_prob"] = round(prob, 4) if prob is not None else None
        elif spread_decision.allowed and mode == "ml":
            features = build_features(candles)
            allowed, reason, prob = self.entry_model.decide(
                features,
                direction,
                float(self.settings.flip_ml_min_prob),
            )
            if reason == "model_missing" and bool(
                self.settings.flip_ml_fallback_structure
            ):
                allowed = True
                reason = "model_missing_fallback"
            gate["allowed"] = allowed
            gate["reason"] = reason
            gate["ml_prob"] = round(prob, 4) if prob is not None else None
        elif spread_decision.allowed:
            gate["allowed"] = True
            gate["reason"] = "structure"
        try:
            self.trade_db.log_signal(
                time_iso=utc_now_iso(),
                symbol=symbol,
                direction=direction,
                source=mode,
                allowed=bool(gate["allowed"]),
                reason=str(gate["reason"]),
                ml_prob=gate["ml_prob"],
                spread_ratio=gate["spread_ratio"],
                features=features,
            )
        except Exception:  # noqa: BLE001 - journal must never block a trade
            pass
        self._entry_gate = gate
        return gate

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------
    def run_once(self, keep_connected: bool = False) -> dict:
        started = time.monotonic()
        started_at = utc_now_iso()
        actions: list[dict] = []
        state = self.store.load()
        state["mode"] = self.mode
        # Snapshot what the previous loop left behind so an inherited or
        # broker-closed basket can still be attributed to a balance delta.
        self._prior_baskets = list(state.get("baskets") or [])
        self._prior_balance = float(state.get("last_balance") or 0.0)

        try:
            if not (keep_connected and self.client.connected):
                self.client.connect(require_trading=not self.settings.dry_run)
            account = self.client.get_account()
            # Non-bot positions swing account equity hard enough to trip
            # the breaker on their own.  By default the daily drawdown
            # tracks closed balance so only realised losses count.
            dd_equity = (
                account.balance
                if self.settings.daily_drawdown_use_balance
                else account.equity
            )
            daily = DailyState.from_dict(state.get("daily"), dd_equity)
            daily = self.risk.roll(daily, dd_equity)
            daily = self.risk.update(daily, dd_equity)

            # Hard profit target.  Compare against realised equity only
            # (balance + floating P/L); broker credit is excluded so the
            # target means real, keepable money.  On hit we flatten what
            # the bot owns and halt for the day, locking the win instead
            # of handing it back.
            target = float(self.settings.flip_profit_target or 0.0)
            realised_equity = float(account.balance) + float(account.profit)
            if target > 0 and realised_equity >= target:
                daily = self.risk.halt(
                    daily,
                    f"Profit target {target:.2f} USD reached "
                    f"(realised {realised_equity:.2f})",
                )
                record(
                    actions,
                    "profit_target",
                    target=round(target, 2),
                    balance=round(account.balance, 2),
                    profit=round(account.profit, 2),
                    realised_equity=round(realised_equity, 2),
                )
                self._flatten_if_needed(actions)
                account = self.client.get_account()
                return self._finish(
                    state,
                    account,
                    daily,
                    actions,
                    started,
                    started_at,
                    status="target",
                )

            if daily.halted:
                record(
                    actions,
                    "halted",
                    reason=daily.halt_reason,
                    date=daily.date,
                )
                self._flatten_if_needed(actions)
                return self._finish(
                    state,
                    account,
                    daily,
                    actions,
                    started,
                    started_at,
                    status="halted",
                )

            if self.risk.breached(daily, dd_equity):
                daily = self.risk.halt(
                    daily,
                    f"Daily drawdown {daily.drawdown_pct:.2f}% reached "
                    f"{self.settings.max_daily_drawdown:.2f}%",
                )
                record(
                    actions,
                    "circuit_breaker",
                    drawdown_pct=round(daily.drawdown_pct, 2),
                    limit=self.settings.max_daily_drawdown,
                )
                self._flatten_if_needed(actions)
                account = self.client.get_account()
                return self._finish(
                    state,
                    account,
                    daily,
                    actions,
                    started,
                    started_at,
                    status="halted",
                )

            positions = self.client.get_positions()
            bot_positions = [
                p for p in positions if p.magic in self.bot_magics
            ]
            managed_positions = self._flip_managed_positions(
                positions
            ) if self.engine_name == "flip" else bot_positions
            baskets = self.baskets.build_baskets(
                managed_positions,
                known_magics=self.bot_magics,
            )
            self._record_adopted(managed_positions, actions)

            # Report the aggregate risk picture every loop, independent of
            # whether the percentage caps are being enforced on a ticket.
            if self.swing:
                book_risk = self._aggregate_swing_risk_usd(baskets)
                risk_cap_usd = round(
                    float(account.balance) * MAX_AGGREGATE_RISK_PCT, 2
                )
                self.logger.info(
                    "risk budget: aggregate_open_risk_usd=%.2f cap_usd=%.2f balance=%.2f",
                    book_risk,
                    risk_cap_usd,
                    float(account.balance),
                )
                state["risk_budget"] = {
                    "aggregate_open_risk_usd": round(book_risk, 2),
                    "cap_usd": risk_cap_usd,
                    "balance": round(float(account.balance), 2),
                }

            # Book take-profit: once the summed floating P/L of every
            # bot-owned position reaches FLIP_BOOK_PROFIT_TARGET, bank it —
            # cancel resting orders and close the whole bot book at market.
            # The bot stays alive and keeps scanning on the next loop.
            book_target = float(
                self.settings.flip_book_profit_target or 0.0
            )
            if book_target > 0 and bot_positions:
                book_profit = round(
                    sum(float(p.profit or 0.0) for p in bot_positions), 2
                )
                if book_profit >= book_target:
                    record(
                        actions,
                        "book_target",
                        target=round(book_target, 2),
                        profit=book_profit,
                        positions=len(bot_positions),
                        balance=round(float(account.balance), 2),
                    )
                    self._flatten_if_needed(actions, scope="bot")
                    account = self.client.get_account()
                    return self._finish(
                        state,
                        account,
                        daily,
                        actions,
                        started,
                        started_at,
                        status="book_target",
                    )

            # Manual/out-of-universe baskets get price-only management before
            # the entry scanner runs, so a NAS or gold fill is trailed even
            # though its symbol is not part of the swing universe.
            if self.swing and self.engine_name == "flip":
                universe = {name.upper() for name in self.settings.symbols}
                for basket in baskets:
                    if basket.symbol.upper() in universe:
                        continue
                    try:
                        outside_tick = self.client.get_tick(basket.symbol)
                        outside_state = (
                            self._swing_state.get(basket.symbol) or {}
                        )
                        self.manage_out_of_universe(
                            basket.symbol,
                            outside_state,
                            outside_tick,
                            actions=actions,
                            account=account,
                            basket=basket,
                        )
                    except Exception as exc:  # noqa: BLE001
                        self.logger.warning(
                            "out-of-universe manage %s failed: %s",
                            basket.symbol,
                            exc,
                        )

            symbols_state: dict[str, dict] = {}
            symbol_errors: list[str] = []
            for symbol in self.settings.symbols:
                try:
                    if self.engine_name == "ofi":
                        symbols_state[symbol] = self._process_symbol_ofi(
                            symbol, account, daily, baskets, actions
                        )
                    elif self.engine_name == "flip":
                        if self.swing:
                            symbols_state[symbol] = (
                                self._process_symbol_swing(
                                    symbol, account, baskets, actions
                                )
                            )
                        else:
                            symbols_state[symbol] = (
                                self._process_symbol_flip(
                                    symbol, account, baskets, actions
                                )
                            )
                    else:
                        symbols_state[symbol] = self._process_symbol(
                            symbol, account, daily, baskets, actions
                        )
                except Exception as exc:
                    message = redact(
                        str(exc), [self.settings.mt5_password]
                    )
                    self.logger.exception("Symbol %s failed: %s", symbol, message)
                    symbols_state[symbol] = {
                        "error": message,
                        "chart": [],
                        "signal": {},
                    }
                    symbol_errors.append(f"{symbol}: {message}")
                    record(actions, "symbol_error", symbol=symbol, error=message)

            account = self.client.get_account()
            dd_equity = (
                account.balance
                if self.settings.daily_drawdown_use_balance
                else account.equity
            )
            daily = self.risk.update(daily, dd_equity)
            if self.risk.breached(daily, dd_equity):
                daily = self.risk.halt(
                    daily,
                    f"Daily drawdown {daily.drawdown_pct:.2f}% reached "
                    f"{self.settings.max_daily_drawdown:.2f}%",
                )
                record(
                    actions,
                    "circuit_breaker",
                    drawdown_pct=round(daily.drawdown_pct, 2),
                    limit=self.settings.max_daily_drawdown,
                )
                self._flatten_if_needed(actions)
                account = self.client.get_account()

            state["symbols"] = symbols_state
            status = "partial" if symbol_errors else "ok"
            return self._finish(
                state,
                account,
                daily,
                actions,
                started,
                started_at,
                status=status,
                errors=symbol_errors or None,
            )
        except Exception as exc:
            message = redact(str(exc), [self.settings.mt5_password])
            self.logger.exception("Run failed: %s", message)
            state["mode"] = self.mode
            state["last_run"] = {
                "status": "error",
                "error": message,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "duration_ms": int((time.monotonic() - started) * 1000),
            }
            state.setdefault("actions", [])
            state["actions"] = (state.get("actions") or [])[-99:] + [
                {
                    "time": utc_now_iso(),
                    "action": "error",
                    "error": message,
                }
            ]
            self.store.save(state)
            if keep_connected:
                try:
                    self.client.shutdown()
                except Exception:
                    pass
            raise
        finally:
            if not keep_connected:
                try:
                    self.client.shutdown()
                except Exception:
                    pass

    def run_check(self) -> dict:
        self.client.connect(require_trading=False)
        try:
            if self.engine_name == "ofi":
                return self._run_check_ofi()
            account = self.client.get_account()
            terminal = self.client.check_trading_ready()
            symbols: dict[str, dict] = {}
            errors: list[dict] = []
            for symbol in self.settings.symbols:
                try:
                    self.client.ensure_symbol(symbol)
                    signals, candles_by_tf, chart_tf, chosen = (
                        self._scan_timeframes(symbol)
                    )
                    signal = chosen or signals[chart_tf]
                    candles = candles_by_tf[chart_tf]
                    tick = self.client.get_tick(symbol)
                    info = self.client.get_symbol_info(symbol)
                    positions = self.client.get_positions(symbol=symbol)
                    positions = [
                        p for p in positions if p.magic in self.bot_magics
                    ]
                    baskets = self.baskets.build_baskets(positions)
                    basket = self.baskets.basket_for(baskets, symbol)
                    target_tp = None
                    if basket:
                        basket_frame = (
                            basket.timeframe or self.settings.timeframe
                        )
                        basket_signal = (
                            signals.get(basket_frame) or signal
                        )
                        target_tp = self.baskets.basket_tp(
                            basket, basket_signal.atr, info, tick
                        )
                    symbols[symbol] = {
                        "signal": signal.to_dict(),
                        "timeframes": {
                            frame: candidate.to_dict()
                            for frame, candidate in signals.items()
                        },
                        "chart_timeframe": chart_tf,
                        "tick": {
                            "bid": tick.bid,
                            "ask": tick.ask,
                            "spread": round(tick.spread, info.digits),
                            "spread_points": round(tick.spread / info.point, 1),
                        },
                        "symbol": info.to_dict(),
                        "candles": len(candles),
                        "basket": basket.to_dict() if basket else None,
                        "baskets": [b.to_dict() for b in baskets],
                        "basket_tp": target_tp,
                    }
                except Exception as exc:
                    # A missing or not-yet-synchronised symbol must not hide
                    # a successful login and account read.
                    errors.append({"symbol": symbol, "error": str(exc)})
                    symbols[symbol] = {"error": str(exc)}
            return {
                "account": account.to_dict(),
                "terminal": terminal,
                "symbols": symbols,
                "errors": errors,
                "dry_run": self.settings.dry_run,
                "mode": self.mode,
            }
        finally:
            self.client.shutdown()

    # ------------------------------------------------------------------
    # OFI scalper
    # ------------------------------------------------------------------
    def _order_book(self, symbol: str) -> OrderBook:
        getter = getattr(self.client, "get_order_book", None)
        if getter is None:
            return OrderBook(symbol=symbol)
        try:
            book = getter(symbol, self.settings.ofi_depth)
        except TypeError:
            try:
                book = getter(symbol)
            except Exception as exc:
                self.logger.warning("order book %s failed: %s", symbol, exc)
                return OrderBook(symbol=symbol)
        except Exception as exc:
            self.logger.warning("order book %s failed: %s", symbol, exc)
            return OrderBook(symbol=symbol)
        if not book.bids and not book.asks:
            self.logger.warning(
                "order book %s empty (no DOM, no tick flow)", symbol
            )
        return book

    def _m1_open(self, symbol: str) -> tuple[float | None, list]:
        try:
            candles = self.client.get_rates(symbol, 2, timeframe="M1")
        except Exception:
            return None, []
        if not candles:
            return None, []
        return float(candles[-1].open), candles

    def _ai_observe(
        self,
        symbol: str,
        book: OrderBook | None,
        tick: Tick,
        candles: list | None = None,
    ) -> dict:
        """Feed the model the full feature set on every code path.

        The OFI engine called ``observe(book, tick)`` with no candles and no
        structure, feeding 25 of the 30 features as zeros and corrupting the
        learned weights.  Every observation now carries the same view the flip
        engine does.
        """

        if self.ai is None:
            return {}
        history = list(candles) if candles else []
        if len(history) < 6:
            try:
                history = self.client.get_rates(
                    symbol, self.settings.ai_candle_window, timeframe="M1"
                )
            except Exception:
                history = []
        structure = None
        if history:
            try:
                structure = combine_structure(
                    analyze_structure(
                        history,
                        swing_strength=self.settings.structure_swing_strength,
                        lookback=self.settings.structure_lookback,
                        atr_period=self.settings.atr_period,
                    )
                )
            except Exception:
                structure = None
        return self.ai.observe(book, tick, history, structure=structure)

    def _ai_reversal_vote(
        self,
        direction: str,
        ai_prob: float,
        ai_entropy: float,
        ai_ready: bool,
        ai_trusted: bool = True,
    ) -> bool:
        """Return true only when the model is genuinely against the basket."""

        if not self.settings.flip_ai_exit_enabled or not ai_ready:
            return False
        if not ai_trusted:
            return False
        if ai_entropy >= self.settings.flip_ai_exit_entropy:
            return False
        threshold = self.settings.flip_ai_exit_prob
        if direction == "BUY":
            return ai_prob < (1.0 - threshold)
        return ai_prob > threshold

    def _ai_reversal_exit(
        self,
        direction: str,
        ai_prob: float,
        ai_entropy: float,
        ai_ready: bool,
        basket_profit: float,
        held_seconds: float = 0.0,
        against_seconds: float = 0.0,
        structure: dict | None = None,
        ai_trusted: bool = True,
    ) -> bool:
        """Cut a losing basket only on a confirmed, persistent AI reversal.

        The old rule fired on a single tick where probability crossed 0.60.
        The model currently swings between 0 and 1 in seconds, so that was
        closing trades on noise before the structure had actually turned.
        """

        if not self.settings.flip_ai_exit_enabled:
            return False
        if basket_profit >= 0:
            return False
        if basket_profit > -abs(self.settings.flip_ai_exit_min_loss_usd):
            return False
        if held_seconds < self.settings.flip_ai_exit_min_seconds:
            return False
        if against_seconds < self.settings.flip_ai_exit_confirm_seconds:
            return False
        if not self._ai_reversal_vote(
            direction, ai_prob, ai_entropy, ai_ready, ai_trusted
        ):
            return False
        if self.settings.flip_ai_exit_require_structure and structure:
            m1 = structure.get("m1") or {}
            choch = int(m1.get("choch") or 0)
            trend = m1.get("trend")
            if direction == "BUY":
                # A long is only invalidated by a bearish M1 turn.
                if not (choch < 0 or trend == "DOWN"):
                    return False
            else:
                # A short is only invalidated by a bullish M1 turn.
                if not (choch > 0 or trend == "UP"):
                    return False
        return True

    def _trailing_distance(
        self, info: SymbolInfo, atr_points: float = 0.0
    ) -> float:
        points = self.settings.trailing_distance_points
        if (info.name or "").upper() in {"GOLD", "XAU", "XAUUSD"}:
            points = self.settings.gold_trailing_points
            # A fixed 100-point stop is smaller than one M1 ATR on GOLD,
            # so normal noise stops it out.  Scale the stop with volatility
            # and let the lot sizer keep the cash risk constant.
            atr_stop = self.settings.flip_atr_stop_mult * max(
                0.0, atr_points
            )
            points = max(points, atr_stop)
        distance = max(0.0, points * info.point)
        if distance <= 0:
            distance = info.point * 100.0
        return distance

    def _ofi_volume(self, symbol: SymbolInfo) -> float:
        return self.baskets.round_volume(self.settings.base_lot, symbol)

    def _ofi_buffer(self, tick: Tick, info: SymbolInfo) -> float:
        stops = max(0, info.trade_stops_level) + max(
            0, info.trade_freeze_level
        )
        return max(
            tick.spread,
            self.settings.ofi_entry_buffer_points * info.point,
            stops * info.point * 1.10,
            info.point * 10.0,
        )

    def _cancel_order(
        self, order: Order, actions: list[dict], reason: str
    ) -> None:
        if self.settings.dry_run:
            record(
                actions,
                "cancel",
                ticket=order.ticket,
                symbol=order.symbol,
                side=order.side,
                comment=order.comment,
                reason=reason,
                dry_run=True,
            )
            return
        result = self.client.cancel_order(order.ticket)
        record(
            actions,
            "cancel",
            ticket=order.ticket,
            symbol=order.symbol,
            side=order.side,
            comment=order.comment,
            reason=reason,
            ok=result.ok,
            retcode=result.retcode,
        )

    def _place_ofi_entry(
        self,
        symbol: str,
        direction: str,
        tick: Tick,
        info: SymbolInfo,
        account: Account,
        global_volume: float,
        actions: list[dict],
    ) -> None:
        volume = self._ofi_volume(info)
        if volume <= 0 or volume > self.settings.max_total_volume + 1e-9:
            record(
                actions,
                "entry_skip",
                symbol=symbol,
                reason="base lot exceeds MAX_TOTAL_VOLUME",
            )
            return
        buffer = self._ofi_buffer(tick, info)
        price = (
            tick.ask + buffer if direction == "BUY" else tick.bid - buffer
        )
        distance = self._trailing_distance(info)
        sl = (
            price - distance if direction == "BUY" else price + distance
        )
        can_open, reason = self.baskets.can_open_basket(
            volume,
            price,
            info,
            account.margin_free,
            account.leverage,
            global_volume,
        )
        if not can_open:
            record(
                actions,
                "entry_skip",
                symbol=symbol,
                direction=direction,
                reason=reason,
            )
            return
        magic = self.baskets.magic_for(symbol, 0)
        if self.settings.dry_run:
            record(
                actions,
                "open",
                symbol=symbol,
                side=direction,
                volume=round(volume, 4),
                price=round(price, info.digits),
                sl=round(sl, info.digits),
                tp=0,
                comment="OFI-ENTRY",
                magic=magic,
                pending=True,
                dry_run=True,
            )
            return
        result = self.client.place_pending_stop(
            symbol,
            direction,
            volume,
            price,
            sl=sl,
            tp=0,
            comment="OFI-ENTRY",
            magic=magic,
        )
        record(
            actions,
            "open",
            symbol=symbol,
            side=direction,
            volume=round(volume, 4),
            price=round(price, info.digits),
            sl=round(sl, info.digits),
            tp=0,
            comment="OFI-ENTRY",
            magic=magic,
            pending=True,
            ok=result.ok,
            retcode=result.retcode,
            order=result.order,
        )

    def _place_ofi_straddle(
        self,
        symbol: str,
        tick: Tick,
        info: SymbolInfo,
        account: Account,
        global_volume: float,
        actions: list[dict],
    ) -> None:
        """OCO stop pair so the bot is never idle without an active trigger."""

        buffer = self._ofi_buffer(tick, info)
        distance = self._trailing_distance(info)
        volume = self._ofi_volume(info)
        if volume <= 0 or volume > self.settings.max_total_volume + 1e-9:
            record(
                actions,
                "straddle_skip",
                symbol=symbol,
                reason="base lot exceeds MAX_TOTAL_VOLUME",
            )
            return
        magic = self.baskets.magic_for(symbol, 0)
        for side, price in (
            ("BUY", tick.ask + buffer),
            ("SELL", tick.bid - buffer),
        ):
            sl = price - distance if side == "BUY" else price + distance
            can_open, reason = self.baskets.can_open_basket(
                volume,
                price,
                info,
                account.margin_free,
                account.leverage,
                global_volume,
            )
            if not can_open:
                record(
                    actions,
                    "straddle_skip",
                    symbol=symbol,
                    side=side,
                    reason=reason,
                )
                continue
            if self.settings.dry_run:
                record(
                    actions,
                    "open",
                    symbol=symbol,
                    side=side,
                    volume=round(volume, 4),
                    price=round(price, info.digits),
                    sl=round(sl, info.digits),
                    tp=0,
                    comment="OFI-STRADDLE",
                    magic=magic,
                    pending=True,
                    dry_run=True,
                )
                continue
            result = self.client.place_pending_stop(
                symbol,
                side,
                volume,
                price,
                sl=sl,
                tp=0,
                comment="OFI-STRADDLE",
                magic=magic,
            )
            record(
                actions,
                "open",
                symbol=symbol,
                side=side,
                volume=round(volume, 4),
                price=round(price, info.digits),
                sl=round(sl, info.digits),
                tp=0,
                comment="OFI-STRADDLE",
                magic=magic,
                pending=True,
                ok=result.ok,
                retcode=result.retcode,
                order=result.order,
            )

    def _manage_ofi_pending(
        self,
        symbol: str,
        signal: Any,
        tick: Tick,
        info: SymbolInfo,
        account: Account,
        orders: list[Order],
        global_volume: float,
        actions: list[dict],
    ) -> None:
        entries = [
            order
            for order in orders
            if order.comment.upper().startswith("OFI-ENTRY")
        ]
        reverses = [
            order
            for order in orders
            if order.comment.upper().startswith("OFI-REV")
        ]
        now = int(time.time())
        for order in entries:
            stale = (
                self.settings.ofi_pending_ttl > 0
                and order.time > 0
                and now - order.time > self.settings.ofi_pending_ttl
            )
            flipped = (
                signal.direction is not None
                and signal.direction != order.side
            )
            if (
                flipped
                or stale
                or signal.regime == "CHOP"
            ):
                reason = (
                    "choppy regime"
                    if signal.regime == "CHOP"
                    else "stale"
                    if stale
                    else "signal flipped"
                )
                self._cancel_order(order, actions, reason)
        entries = [
            order
            for order in entries
            if not (
                (
                    signal.direction is not None
                    and signal.direction != order.side
                )
                or signal.regime == "CHOP"
                or (
                    self.settings.ofi_pending_ttl > 0
                    and order.time > 0
                    and now - order.time > self.settings.ofi_pending_ttl
                )
            )
        ]

        buffer = self._ofi_buffer(tick, info)
        max_distance = max(buffer * 10.0, info.point * 200.0)
        kept_reverses = []
        for order in reverses:
            stale = (
                self.settings.ofi_pending_ttl > 0
                and order.time > 0
                and now - order.time > self.settings.ofi_pending_ttl
            )
            far = abs(order.price_open - tick.mid) > max_distance
            if signal.regime == "CHOP" or stale or far:
                reason = (
                    "choppy regime"
                    if signal.regime == "CHOP"
                    else "stale reverse"
                    if stale
                    else "reverse too far"
                )
                self._cancel_order(order, actions, reason)
            else:
                kept_reverses.append(order)
        reverses = kept_reverses

        straddles = [
            order
            for order in orders
            if order.comment.upper().startswith("OFI-STRADDLE")
        ]

        if not entries and not reverses and not straddles:
            if signal.direction:
                self._place_ofi_entry(
                    symbol,
                    signal.direction,
                    tick,
                    info,
                    account,
                    global_volume,
                    actions,
                )
            else:
                self._place_ofi_straddle(
                    symbol,
                    tick,
                    info,
                    account,
                    global_volume,
                    actions,
                )

    def _manage_ofi_basket(
        self,
        symbol: str,
        basket: Basket,
        signal: Any,
        tick: Tick,
        info: SymbolInfo,
        account: Account,
        orders: list[Order],
        global_volume: float,
        open_positions: int,
        actions: list[dict],
    ) -> None:
        # A live basket supersedes any resting entry or reverse order.
        for order in orders:
            if order.comment.upper().startswith(
                ("OFI-ENTRY", "OFI-STRADDLE", "OFI-REV")
            ):
                self._cancel_order(order, actions, "basket already open")

        if self._should_flip(symbol, basket, signal):
            self._market_flip(
                symbol, basket, signal.direction, tick, info, actions
            )
            return

        distance = self._trailing_distance(info)
        current_sl = self.baskets.basket_sl(basket)
        new_sl = self.baskets.trailing_stop(
            basket, tick, distance, current_sl
        )
        for position in basket.positions:
            if not self.baskets.needs_sl_update(position, new_sl, info):
                continue
            if self.settings.dry_run:
                record(
                    actions,
                    "trail",
                    symbol=symbol,
                    basket=basket.name,
                    ticket=position.ticket,
                    old_sl=round(position.sl, info.digits),
                    new_sl=round(new_sl, info.digits),
                    dry_run=True,
                )
                continue
            result = self.client.modify_position(
                position.ticket, new_sl, 0.0, symbol=symbol
            )
            record(
                actions,
                "trail",
                symbol=symbol,
                basket=basket.name,
                ticket=position.ticket,
                old_sl=round(position.sl, info.digits),
                new_sl=round(new_sl, info.digits),
                ok=result.ok,
                retcode=result.retcode,
            )

        price = tick.ask if basket.direction == "BUY" else tick.bid
        can_pyramid = (
            open_positions < self.settings.max_open_positions
            and signal.regime != "CHOP"
        )
        if can_pyramid and self.baskets.should_pyramid(basket, price, info):
            volume = self._ofi_volume(info)
            if basket.volume + volume > self.settings.max_total_volume + 1e-9:
                record(
                    actions,
                    "pyramid_skip",
                    symbol=symbol,
                    basket=basket.name,
                    levels=basket.levels,
                    reason="MAX_TOTAL_VOLUME would be exceeded",
                )
            else:
                can_open, reason = self.baskets.can_open_basket(
                    volume,
                    price,
                    info,
                    account.margin_free,
                    account.leverage,
                    global_volume,
                )
                if can_open:
                    if self.settings.dry_run:
                        record(
                            actions,
                            "open",
                            symbol=symbol,
                            side=basket.direction,
                            volume=round(volume, 4),
                            sl=round(new_sl, info.digits),
                            tp=0,
                            comment="OFI-PYR",
                            magic=basket.magic,
                            pyramid=True,
                            dry_run=True,
                        )
                    else:
                        result = self.client.place_order(
                            symbol,
                            basket.direction,
                            volume,
                            sl=new_sl,
                            tp=0,
                            comment="OFI-PYR",
                            magic=basket.magic,
                        )
                        record(
                            actions,
                            "open",
                            symbol=symbol,
                            side=basket.direction,
                            volume=round(volume, 4),
                            sl=round(new_sl, info.digits),
                            tp=0,
                            comment="OFI-PYR",
                            magic=basket.magic,
                            pyramid=True,
                            ok=result.ok,
                            retcode=result.retcode,
                            order=result.order,
                        )
                        if result.ok:
                            global_volume += volume
                            open_positions += 1
                else:
                    record(
                        actions,
                        "pyramid_skip",
                        symbol=symbol,
                        basket=basket.name,
                        levels=basket.levels,
                        reason=reason,
                    )

    def _should_flip(
        self, symbol: str, basket: Basket, signal: Any
    ) -> bool:
        """Flip only on a strong opposite signal and outside cooldown."""

        if not signal.direction or signal.direction == basket.direction:
            return False
        if signal.regime == "CHOP":
            return False
        threshold = max(
            float(signal.threshold or 0.0),
            float(self.settings.ofi_flip_threshold),
        )
        if abs(float(signal.ofi)) < threshold:
            return False
        last = self._last_flip.get(symbol, 0.0)
        return (
            time.time() - last
            >= self.settings.flip_cooldown_seconds
        )

    def _market_flip(
        self,
        symbol: str,
        basket: Basket,
        direction: str,
        tick: Tick,
        info: SymbolInfo,
        actions: list[dict],
    ) -> None:
        """Close the basket at market and open the opposite side at market."""

        volume = self.baskets.reverse_volume(basket, info)
        if volume <= 0:
            return
        for position in basket.positions:
            if self.settings.dry_run:
                record(
                    actions,
                    "close",
                    symbol=symbol,
                    ticket=position.ticket,
                    side=position.side,
                    volume=round(position.volume, 4),
                    reason="market flip",
                    dry_run=True,
                )
                continue
            result = self.client.close_position(
                position, comment="flip close"
            )
            record(
                actions,
                "close",
                symbol=symbol,
                ticket=position.ticket,
                side=position.side,
                volume=round(position.volume, 4),
                reason="market flip",
                ok=result.ok,
                retcode=result.retcode,
            )

        distance = self._trailing_distance(info)
        price = tick.ask if direction == "BUY" else tick.bid
        sl = (
            price - distance if direction == "BUY" else price + distance
        )
        magic = self.baskets.magic_for(symbol, 0)
        if self.settings.dry_run:
            record(
                actions,
                "open",
                symbol=symbol,
                side=direction,
                volume=round(volume, 4),
                price=round(price, info.digits),
                sl=round(sl, info.digits),
                tp=0,
                comment="OFI-FLIP",
                magic=magic,
                market=True,
                dry_run=True,
            )
        else:
            result = self.client.place_order(
                symbol,
                direction,
                volume,
                sl=sl,
                tp=0,
                comment="OFI-FLIP",
                magic=magic,
            )
            record(
                actions,
                "open",
                symbol=symbol,
                side=direction,
                volume=round(volume, 4),
                price=round(price, info.digits),
                sl=round(sl, info.digits),
                tp=0,
                comment="OFI-FLIP",
                magic=magic,
                market=True,
                ok=result.ok,
                retcode=result.retcode,
                order=result.order,
            )
        self._last_flip[symbol] = time.time()

    def _flip_snapshot(
        self, symbol: str, tick: Tick, info: SymbolInfo
    ) -> tuple[dict, dict, list, list, list, list, OrderBook]:
        m1_count = max(
            2,
            self.settings.atr_period + 1,
            self.settings.chart_candles,
            self.settings.ai_candle_window,
            self.settings.structure_lookback
            + self.settings.structure_swing_strength
            + 2,
        )
        htf_count = max(
            2,
            self.settings.atr_period + 1,
            self.settings.chart_candles,
            self.settings.structure_lookback,
        )
        try:
            candles = self.client.get_rates(
                symbol,
                m1_count,
                timeframe="M1",
            )
        except Exception as exc:
            self.logger.warning("rates %s failed: %s", symbol, exc)
            candles = []
        try:
            htf_candles = self.client.get_rates(
                symbol,
                htf_count,
                timeframe=self.settings.flip_htf,
            )
        except Exception as exc:
            self.logger.warning("htf rates %s failed: %s", symbol, exc)
            htf_candles = []
        try:
            htf2_candles = self.client.get_rates(
                symbol,
                htf_count,
                timeframe=self.settings.flip_htf2,
            )
        except Exception as exc:
            self.logger.warning("htf2 rates %s failed: %s", symbol, exc)
            htf2_candles = []
        try:
            htf3_candles = self.client.get_rates(
                symbol,
                htf_count,
                timeframe=self.settings.flip_htf3,
            )
        except Exception as exc:
            self.logger.warning("htf3 rates %s failed: %s", symbol, exc)
            htf3_candles = []
        atr_value = atr(candles, self.settings.atr_period)
        atr_points = atr_value / info.point if info.point > 0 else 0.0
        book = self._order_book(symbol)
        micro = micro_price(book)
        bid_size = sum(float(level.volume) for level in book.bids)
        ask_size = sum(float(level.volume) for level in book.asks)
        ofi = order_flow_imbalance(bid_size, ask_size)
        mid = (
            (tick.bid + tick.ask) / 2.0
            if tick.bid > 0 and tick.ask > 0
            else 0.0
        )
        snapshot = {
            "atr": round(atr_value, info.digits),
            "atr_points": round(atr_points, 1),
            "micro_price": (
                round(micro, info.digits) if micro is not None else None
            ),
            "mid": round(mid, info.digits),
            "ofi": round(ofi, 4),
            "bid_size": round(bid_size, 2),
            "ask_size": round(ask_size, 2),
        }
        raw = {
            "atr_points": atr_points,
            "micro_price": micro,
            "mid": mid,
            "ofi": ofi,
            "book_source": getattr(book, "source", "dom") or "dom",
        }
        return (
            snapshot,
            raw,
            candles,
            htf_candles,
            htf2_candles,
            htf3_candles,
            book,
        )

    def _m1_trend(self, candles: list) -> str | None:
        if not candles:
            return None
        candle = candles[-2] if len(candles) >= 2 else candles[-1]
        if candle.close > candle.open:
            return "BUY"
        if candle.close < candle.open:
            return "SELL"
        return None

    def _institutional_direction(
        self,
        raw: dict,
        structure_m1,
        structure_m5,
        structure_m15,
        structure_h1,
        ai_prob: float,
        ai_entropy: float,
        ai_ready: bool,
        ai_trusted: bool = True,
    ) -> tuple[str | None, str, float]:
        """Desk view: H1 owns the position, lower frames only shade size.

        A trend that survives on the hourly bar is a different object from a
        fifteen-minute carve-out inside it.  The academic result is old and
        boring: time-series momentum lives at the horizon you measure it on,
        and volatility-scaled trend sleeves are the only place it survives
        costs.  So the hourly structure carries direction.  M15 and M5 cannot
        overrule it while it has conviction -- a weak counter-move there is
        the pullback a desk wants to buy into, not a veto.  They can only
        veto when H1 is itself undecided, and even then only with conviction.

        The learned model is an assistant, not a doorman.  A model whose
        measured skill is negative does not get to block a trade; that is the
        selective-classification rule applied honestly -- abstain when the
        classifier cannot beat its own baseline.
        """

        if raw["atr_points"] < self.settings.atr_min_points:
            return None, "atr_below_threshold", 0.0
        bias_map = {"UP": "BUY", "DOWN": "SELL"}
        h1 = bias_map.get(structure_h1.trend, structure_h1.trend)
        m15 = bias_map.get(structure_m15.trend, structure_m15.trend)
        m5 = bias_map.get(structure_m5.trend, structure_m5.trend)
        if h1 not in {"BUY", "SELL"}:
            return None, "h1_range", 0.0

        def conviction(snapshot) -> float:
            return abs(float(getattr(snapshot, "trend_score", 0.0) or 0.0))

        h1_conviction = conviction(structure_h1)
        veto_conviction = float(self.settings.flip_inst_veto_conviction)
        h1_floor = float(self.settings.flip_inst_h1_conviction)
        override_scale = float(self.settings.flip_inst_override_scale)
        decisive = veto_conviction
        strong_h1 = h1_conviction >= h1_floor

        scale = 1.0
        reason = "institutional_h1"

        if m15 in {"BUY", "SELL"} and m15 != h1:
            if conviction(structure_m15) >= decisive and not strong_h1:
                return None, "m15_conflict", 0.0
            scale = min(scale, override_scale)
            reason = "institutional_h1_override"

        if m5 in {"BUY", "SELL"} and m5 != h1:
            if (
                self.settings.flip_inst_m5_veto
                and conviction(structure_m5) >= decisive
                and not strong_h1
            ):
                return None, "m5_conflict", 0.0
            scale = min(scale, override_scale)
            reason = "institutional_h1_override"

        # The learned model may only veto a desk entry when it is decisive
        # about the opposite *and* its own skill says it still knows anything.
        min_ai = float(self.settings.flip_inst_min_ai)
        if min_ai > 0 and ai_ready and ai_trusted and ai_entropy < 0.85:
            against = (
                ai_prob < min_ai
                if h1 == "BUY"
                else ai_prob > 1.0 - min_ai
            )
            if against:
                return None, "ai_against", 0.0
        return h1, reason, scale

    def _institutional_distance(
        self, structure_h1, raw: dict, info: SymbolInfo
    ) -> float:
        """ATR-normalised stop distance for a desk-sized meta-order."""

        atr_price = float(getattr(structure_h1, "atr", 0.0) or 0.0)
        if atr_price <= 0:
            atr_price = float(raw["atr_points"]) * info.point
        distance = atr_price * float(
            self.settings.flip_inst_stop_atr
        )
        floor = info.point * max(1.0, float(raw["atr_points"]) * 0.5)
        return max(distance, floor)

    def _smart_direction(
        self,
        raw: dict,
        tick: Tick,
        candles: list,
        htf_candles: list,
        ofi_mean: float,
        ai_prob: float = 0.5,
        ai_entropy: float = 0.0,
        ai_ready: bool = False,
        htf2_candles: list | None = None,
        structure: dict | None = None,
        htf3_candles: list | None = None,
    ) -> tuple[str | None, str]:
        if raw["atr_points"] < self.settings.atr_min_points:
            return None, "atr_below_threshold"
        micro = raw["micro_price"]
        mid = raw["mid"]
        ofi = raw["ofi"]
        tick_book = raw.get("book_source") == "tick"
        if not tick_book and (micro is None or mid <= 0):
            return None, "micro_price_unavailable"
        if abs(ofi_mean) < self.settings.ofi_flip_threshold:
            return None, "ofi_below_threshold"
        if ofi_mean * ofi < 0:
            return None, "ofi_not_persistent"

        # M5 is the execution view.  M1 is a trigger, not a direction owner.
        # The structural M5 verdict owns the direction when it is available:
        # one candle's body is noise, the analysed swing structure is not.
        bias_map = {"UP": "BUY", "DOWN": "SELL"}
        m5 = None
        if structure and self.settings.flip_structure_filter:
            raw_m5 = (structure.get("m5") or {}).get("trend")
            m5 = bias_map.get(raw_m5, raw_m5)
            if m5 not in {"BUY", "SELL"}:
                m5 = None
        if m5 is None:
            m5 = self._m1_trend(htf_candles)
        m15 = (
            self._m1_trend(htf2_candles)
            if htf2_candles is not None
            else None
        )
        if m5 is None:
            return None, "m5_unavailable"
        if self.settings.flip_require_htf2 and htf2_candles is not None:
            if m15 is None:
                return None, "m15_unavailable"
        if self.settings.flip_h1_filter and htf3_candles is not None:
            if not htf3_candles:
                return None, "h1_unavailable"

        # A close at the extreme of the window is only "exhaustion" while
        # the higher timeframes disagree.  When the structure is aligned
        # with the trade, closing at the high *is* the trend, and refusing
        # it would veto every strong continuation candle.
        aligned_with = None
        if structure and structure.get("alignment"):
            aligned_with = {
                "UP": "BUY",
                "DOWN": "SELL",
            }.get(structure.get("trend"))
        if self.settings.flip_range_guard and m5 != aligned_with:
            guard_candles = htf_candles or candles
            if guard_candles:
                window = guard_candles[-20:]
                high = max(candle.high for candle in window)
                low = min(candle.low for candle in window)
                close = guard_candles[-1].close
                atr_value = atr(guard_candles, self.settings.atr_period)
                if atr_value > 0:
                    if (
                        m5 == "SELL"
                        and (close - low) / atr_value
                        < self.settings.flip_min_extreme_atr
                    ):
                        return None, "range_low_exhaustion"
                    if (
                        m5 == "BUY"
                        and (high - close) / atr_value
                        < self.settings.flip_min_extreme_atr
                    ):
                        return None, "range_high_exhaustion"
        if ai_ready and ai_entropy >= self.settings.ai_entropy_limit:
            return None, "ai_chop"
        candidate = None
        if tick_book:
            # A synthetic tick-flow book has one level per side, so its
            # micro-price always sits on the pressured quote and would make
            # one direction untradeable forever.  Use the flow sign only.
            if ofi > 0:
                candidate = "BUY"
            elif ofi < 0:
                candidate = "SELL"
            else:
                return None, "ofi_flat"
        elif tick.bid < micro and micro > mid and ofi > 0:
            candidate = "BUY"
        elif tick.ask > micro and micro < mid and ofi < 0:
            candidate = "SELL"
        else:
            return None, "micro_ofi_not_aligned"
        if m5 != candidate:
            return None, "trend_not_aligned"
        if ai_ready:
            if candidate == "BUY" and ai_prob < self.settings.ai_buy_threshold:
                return None, "ai_disagrees"
            if candidate == "SELL" and ai_prob > self.settings.ai_sell_threshold:
                return None, "ai_disagrees"

        if structure and self.settings.flip_h1_filter:
            h1_struct = structure.get("h1") or {}
            h1_trend = h1_struct.get("trend")
            h1_bias = {"UP": "BUY", "DOWN": "SELL"}.get(
                h1_trend, h1_trend
            )
            if (
                self.settings.flip_h1_veto
                and h1_bias in {"BUY", "SELL"}
                and h1_bias != candidate
            ):
                return None, "h1_conflict"

        if structure and self.settings.flip_structure_filter:
            m1 = structure.get("m1") or {}
            mtf = structure.get("trend")
            sign = 1 if candidate == "BUY" else -1
            choch = int(m1.get("choch") or 0)
            # Fighting a clean higher-timeframe trend is only allowed when
            # the M1 has just printed a CHoCH in the entry direction.
            if mtf in {"UP", "DOWN"}:
                bias = 1 if mtf == "UP" else -1
                if bias != sign and choch != sign:
                    return None, "structure_conflict"
            # A wick through the opposite swing that closes back inside is
            # liquidity, not a breakout.  Do not buy the high or sell the
            # low into it unless the M1 CHoCH already confirms the reversal.
            if self.settings.flip_fake_break_veto:
                sweep = int(m1.get("sweep") or 0)
                if sign > 0 and sweep < 0 and choch != 1:
                    return None, "fake_break_high"
                if sign < 0 and sweep > 0 and choch != -1:
                    return None, "fake_break_low"
        veto = self._smc_entry_veto(candidate, structure)
        if veto:
            return None, veto
        return candidate, "ok"

    def _detect_choch(self, candles: list) -> dict | None:
        if not self.settings.flip_choch_enabled or len(candles) < 24:
            return None
        lookback = max(24, int(self.settings.flip_choch_lookback))
        history = candles[-lookback:-2]
        closed = candles[-2]
        atr_value = atr(candles[:-1], self.settings.atr_period)
        if atr_value <= 0:
            return None
        body = abs(closed.close - closed.open)
        span = max(closed.high - closed.low, 1e-9)
        close_pos = (closed.close - closed.low) / span
        average_body = sum(
            abs(candle.close - candle.open) for candle in history
        ) / len(history)
        if body < self.settings.flip_choch_body_atr * atr_value:
            return None
        if body < self.settings.flip_choch_body_avg_mult * average_body:
            return None

        swing_high = None
        swing_low = None
        for index in range(len(history) - 2, 0, -1):
            bar = history[index]
            if (
                swing_high is None
                and bar.high >= history[index - 1].high
                and bar.high >= history[index + 1].high
            ):
                swing_high = bar.high
            if (
                swing_low is None
                and bar.low <= history[index - 1].low
                and bar.low <= history[index + 1].low
            ):
                swing_low = bar.low
            if swing_high is not None and swing_low is not None:
                break
        if swing_high is None:
            swing_high = max(bar.high for bar in history)
        if swing_low is None:
            swing_low = min(bar.low for bar in history)

        if (
            closed.close > swing_high
            and close_pos >= self.settings.flip_choch_close_pos
        ):
            return {
                "direction": "BUY",
                "level": round(swing_high, 4),
                "body_atr": round(body / atr_value, 2),
                "close_pos": round(close_pos, 2),
                "range": round(closed.high - closed.low, 4),
                "sweep": closed.low < swing_low,
                "atr": atr_value,
            }
        if (
            closed.close < swing_low
            and close_pos <= 1.0 - self.settings.flip_choch_close_pos
        ):
            return {
                "direction": "SELL",
                "level": round(swing_low, 4),
                "body_atr": round(body / atr_value, 2),
                "close_pos": round(close_pos, 2),
                "range": round(closed.high - closed.low, 4),
                "sweep": closed.high > swing_high,
                "atr": atr_value,
            }
        return None

    def _choch_entry(
        self,
        structure: dict,
        htf_candles: list,
        htf2_candles: list,
        ai_prob: float,
        ai_ready: bool,
        market_structure: dict | None = None,
        htf3_candles: list | None = None,
        ai_entropy: float = 0.0,
    ) -> tuple[str | None, str, float, float]:
        direction = structure["direction"]
        if (
            self.settings.flip_choch_respect_entropy
            and ai_ready
            and ai_entropy >= self.settings.ai_entropy_limit
        ):
            # A CHoCH inside a chop regime is a liquidity sweep, not a
            # reversal.  The same entropy gate that guards the micro path
            # must guard this one.
            return None, "choch_chop", 1.0, 0.0
        sign = 1 if direction == "BUY" else -1
        market_structure = market_structure or {}
        m1_struct = market_structure.get("m1") or {}
        m5_struct = market_structure.get("m5") or {}
        m15_struct = market_structure.get("m15") or {}
        if not htf_candles:
            return None, "choch_m5_unavailable", 1.0, 0.0
        m5_last = (
            htf_candles[-2] if len(htf_candles) >= 2 else htf_candles[-1]
        )
        m5_agree = (
            m5_last.close > m5_last.open
            if direction == "BUY"
            else m5_last.close < m5_last.open
        )
        bias_map = {"UP": "BUY", "DOWN": "SELL"}
        m5_trend = m5_struct.get("trend") or self._m1_trend(htf_candles)
        m5_bias = bias_map.get(m5_trend, m5_trend)
        if not m5_agree and m5_bias != direction:
            return None, "choch_m5_conflict", 1.0, 0.0
        risk_mult = 1.0
        m15 = m15_struct.get("trend") or self._m1_trend(htf2_candles)
        m15_bias = bias_map.get(m15, m15)
        if m15_bias in {"BUY", "SELL"} and m15_bias != direction:
            risk_mult *= 0.5
        h1_struct = market_structure.get("h1") or {}
        h1 = h1_struct.get("trend")
        h1_bias = bias_map.get(h1, h1)
        if (
            self.settings.flip_h1_filter
            and self.settings.flip_h1_veto
            and h1_bias in {"BUY", "SELL"}
            and h1_bias != direction
        ):
            return None, "choch_h1_conflict", 1.0, 0.0
        if ai_ready:
            ai_align = (
                ai_prob >= 0.5 if direction == "BUY" else ai_prob <= 0.5
            )
            if not ai_align:
                risk_mult *= 0.5
        if self.settings.flip_structure_filter:
            mtf = market_structure.get("trend")
            mtf_bias = bias_map.get(mtf, mtf)
            if mtf_bias in {"BUY", "SELL"} and mtf_bias != direction:
                risk_mult *= 0.75
        sweep = int(m1_struct.get("sweep") or 0)
        choch = int(m1_struct.get("choch") or 0)
        if sweep == sign and (choch == sign or structure.get("sweep")):
            risk_mult *= self.settings.flip_structure_risk_mult
        risk_mult = max(0.25, min(1.5, risk_mult))
        veto = self._smc_entry_veto(direction, market_structure)
        if veto:
            return None, f"choch_{veto}", 1.0, 0.0
        # Structure stop: sit beyond the trigger candle's invalidation but
        # never let a single displacement bar blow the risk budget open.
        atr = max(float(structure["atr"]), 1e-9)
        distance = max(0.5 * atr, 1.1 * float(structure["range"]))
        distance = min(
            distance, self.settings.flip_choch_stop_atr * atr
        )
        distance = max(
            distance, self.settings.flip_stop_atr_floor * atr
        )
        return direction, "choch_break", risk_mult, distance

    def _smc_entry_veto(
        self,
        direction: str,
        market_structure: dict | None,
    ) -> str | None:
        """Structure-level veto: do not buy into supply or sell into demand.

        Two independent checks, both symmetric:

        1. Weighted M5/M15/H1 smart-money confluence stands opposite the
           trade by at least ``flip_smc_veto_score``.
        2. An unmitigated opposing order block sits within
           ``flip_smc_ob_near_atr`` of price on the trade's forward path.

        A confirmed CHoCH on its own is only the trigger candle; this is the
        check that the wider structure agrees with it.
        """

        if not self.settings.flip_smc_veto or not market_structure:
            return None
        if direction not in {"BUY", "SELL"}:
            return None
        sign = 1.0 if direction == "BUY" else -1.0
        score = 0.0
        for key, weight in (("m5", 1.0), ("m15", 1.0), ("h1", 0.5)):
            smc = (market_structure.get(key) or {}).get("smc") or {}
            conf = smc.get("confluence") or {}
            score += weight * float(conf.get("score") or 0.0)
        score /= 2.5
        threshold = self.settings.flip_smc_veto_score
        if threshold > 0 and sign * score <= -threshold:
            return "smc_confluence_conflict"
        near = self.settings.flip_smc_ob_near_atr
        if near > 0:
            opposing = "bull" if direction == "SELL" else "bear"
            for key in ("m5", "m15", "h1"):
                smc = (market_structure.get(key) or {}).get("smc") or {}
                block = (smc.get("order_blocks") or {}).get(opposing)
                if not block or block.get("mitigated"):
                    continue
                dist = float(block.get("dist_atr") or 0.0)
                # dist_atr is already oriented forward: positive means the
                # zone sits ahead of price in the trade's direction.
                if 0 < dist <= near:
                    return "smc_order_block_overhead"
        return None

    def _timeframe_risk_multiplier(
        self,
        direction: str,
        market_structure: dict,
        timeframe: dict,
    ) -> float:
        """Session and higher-timeframe risk scaler.

        H1 is the hard context layer: if it stands opposite the trade the
        entry path has already blocked it.  Here H1 alignment earns full
        size, a neutral H1 earns three quarters, and an opposing M15 takes
        another forty percent.  Session liquidity scales the rest.
        """

        session_risk = float(timeframe.get("session_risk", 1.0))
        if session_risk <= 0:
            return 0.0
        bias_map = {"UP": "BUY", "DOWN": "SELL"}
        h1 = (market_structure.get("h1") or {}).get("trend")
        m15 = (market_structure.get("m15") or {}).get("trend")
        h1_bias = bias_map.get(h1, h1)
        m15_bias = bias_map.get(m15, m15)
        mult = session_risk
        if self.settings.flip_h1_filter:
            if h1_bias in {"BUY", "SELL"}:
                if h1_bias != direction:
                    return 0.0
            else:
                mult *= 0.75
        if m15_bias in {"BUY", "SELL"}:
            if m15_bias != direction:
                mult *= 0.60
        else:
            mult *= 0.85
        return max(0.25, min(1.0, mult))

    def _price_value_per_lot(self, info: SymbolInfo) -> float:
        """Cash P&L for a one-price-unit move on one lot."""

        if info.trade_tick_size > 0 and info.trade_tick_value > 0:
            return info.trade_tick_value / info.trade_tick_size
        contract = float(getattr(info, "contract_size", 0.0) or 0.0)
        return contract

    def _volume_risk_usd(
        self, volume: float, info: SymbolInfo, distance: float
    ) -> float:
        if volume <= 0 or distance <= 0:
            return 0.0
        return volume * distance * self._price_value_per_lot(info)

    def _basket_risk_usd(
        self, basket: Basket, info: SymbolInfo, distance: float
    ) -> float:
        """Open cash risk of every leg in the basket at the structure stop."""

        total = 0.0
        for position in basket.positions:
            total += self._volume_risk_usd(
                position.volume, info, distance
            )
        return total

    def _position_risk_usd(self, position: Position, info: SymbolInfo) -> float:
        """Cash at risk on one leg, measured from its fill to its live stop."""

        stop = float(position.sl or 0.0)
        if stop <= 0:
            return 0.0
        distance = abs(float(position.price_open or 0.0) - stop)
        return self._volume_risk_usd(float(position.volume), info, distance)

    def _aggregate_swing_risk_usd(self, baskets: list[Basket]) -> float:
        """Total cash risk across every open basket's live stops."""

        total = 0.0
        for basket in baskets:
            try:
                info = self.client.get_symbol_info(basket.symbol)
            except Exception:  # noqa: BLE001
                continue
            for position in basket.positions:
                total += self._position_risk_usd(position, info)
        return total

    def _flip_lot(
        self,
        account: Account,
        info: SymbolInfo,
        distance: float,
        risk_percent: float | None = None,
    ) -> float:
        fixed = float(self.settings.flip_quant_fixed_lot or 0.0)
        if fixed > 0:
            lot = fixed
            if info.volume_min > 0 and lot < info.volume_min:
                lot = info.volume_min
            step = float(info.volume_step or 0.0)
            if step > 0:
                lot = round(round(lot / step) * step, 8)
            if info.volume_max > 0 and lot > info.volume_max:
                lot = info.volume_max
            return lot
        points = distance / info.point if info.point > 0 else 0.0
        return calculate_dynamic_lot(
            account.balance,
            points,
            (
                self.settings.flip_risk_percent
                if risk_percent is None
                else risk_percent
            ),
            tick_value=info.trade_tick_value,
            point=info.point,
            tick_size=info.trade_tick_size,
            contract_size=info.contract_size,
            volume_min=info.volume_min,
            volume_max=info.volume_max,
            volume_step=info.volume_step,
        )

    def _min_lot_cap_exempt(self, volume: float) -> bool:
        """True when a fixed minimum-lot ticket must bypass the risk caps.

        The percentage caps are meaningless for a ticket that cannot be made
        any smaller.  When the fixed-lot mode is on and the ticket equals that
        lot, the caps are reported but never block the trade.
        """

        if not self.settings.flip_quant_ignore_risk_cap_for_min_lot:
            return False
        fixed = float(self.settings.flip_quant_fixed_lot or 0.0)
        if fixed <= 0:
            return False
        return abs(float(volume) - fixed) <= 1e-6

    def _open_flip_position(
        self,
        symbol: str,
        direction: str,
        tick: Tick,
        info: SymbolInfo,
        account: Account,
        baskets: list[Basket],
        actions: list[dict],
        distance: float,
        risk_percent: float | None = None,
        mode: str = "micro",
        tp: float = 0.0,
    ) -> None:
        volume = self._flip_lot(account, info, distance, risk_percent)
        if volume <= 0:
            record(actions, "flip_skip", symbol=symbol, reason="lot is zero")
            return
        price = tick.ask if direction == "BUY" else tick.bid
        sl = price - distance if direction == "BUY" else price + distance
        target = round(tp, info.digits) if tp > 0 else 0.0
        global_volume = self.baskets.global_volume(baskets)
        can_open, reason = self.baskets.can_open_basket(
            volume,
            price,
            info,
            account.margin_free,
            account.leverage,
            global_volume,
        )
        if not can_open:
            record(
                actions,
                "flip_skip",
                symbol=symbol,
                side=direction,
                reason=reason,
            )
            return
        magic = self.baskets.magic_for(symbol, 0)
        deal_id = ""
        if self.settings.dry_run:
            record(
                actions,
                "open",
                symbol=symbol,
                side=direction,
                volume=round(volume, 4),
                price=round(price, info.digits),
                sl=round(sl, info.digits),
                tp=round(target, info.digits) if target > 0 else 0,
                comment=(
                    "FLIP-CHOCH" if mode == "choch_break" else "FLIP"
                ),
                magic=magic,
                market=True,
                dry_run=True,
                mode=mode,
            )
        else:
            result = self.client.place_order(
                symbol,
                direction,
                volume,
                sl=sl,
                tp=target,
                comment="FLIP",
                magic=magic,
            )
            record(
                actions,
                "open",
                symbol=symbol,
                side=direction,
                volume=round(volume, 4),
                price=round(price, info.digits),
                sl=round(sl, info.digits),
                tp=round(target, info.digits) if target > 0 else 0,
                comment=(
                    "FLIP-CHOCH" if mode == "choch_break" else "FLIP"
                ),
                magic=magic,
                market=True,
                mode=mode,
                ok=result.ok,
                retcode=result.retcode,
                order=result.order,
            )
            if not result.ok:
                return
            deal_id = str(getattr(result, "deal", "") or "")
        self.trade_db.log_open(
            symbol=symbol,
            side=direction,
            price=price,
            volume=volume,
            sl=sl,
            tp=float(target),
            magic=magic,
            opened_at=utc_now_iso(),
            deal_id=deal_id,
            notes=str(mode),
            dry_run=bool(self.settings.dry_run),
        )
        self._flip_side[symbol] = direction

    def _basket_trail(
        self,
        symbol: str,
        basket: Basket,
        profit: float,
        risk_usd: float = 0.0,
    ) -> dict:
        """Ratchet a USD profit trail behind the basket's best mark.

        The trail only arms once the basket has banked ``flip_trail_arm_usd``
        so ordinary noise never clips a fresh entry.  Above the floor the
        basket rides; a giveback of ``flip_trail_giveback_usd`` or
        ``flip_trail_giveback_frac`` of the peak (whichever is wider) closes
        it.  The hard SL stays untouched at ``flip_basket_sl_usd``.
        """
        state = self._basket_peak.get(symbol)
        if state is None or state["direction"] != basket.direction:
            peak = profit
        else:
            peak = max(float(state["peak"]), profit)
        giveback = max(
            self.settings.flip_trail_giveback_usd,
            peak * self.settings.flip_trail_giveback_frac,
        )
        # A scaled-in basket carries several legs of risk: arming after a
        # flat $2 would clip a ten-leg position before it ever pays.  When
        # an R multiple is configured, arm after that many times the open
        # risk, never below the flat dollar floor.
        arm_usd = max(
            self.settings.flip_trail_arm_usd,
            self.settings.flip_trail_arm_r * max(0.0, risk_usd),
        )
        armed = (
            self.settings.flip_trail_enabled
            and peak >= arm_usd
        )
        floor = peak - giveback
        if armed:
            # Never hand back an armed winner's whole gain.
            floor = max(floor, 0.0)
        trail = {
            "direction": basket.direction,
            "peak": round(peak, 2),
            "floor": round(floor, 2),
            "giveback": round(giveback, 2),
            "arm_usd": round(arm_usd, 2),
            "risk_usd": round(risk_usd, 2),
            "armed": armed,
            "enabled": self.settings.flip_trail_enabled,
        }
        self._basket_peak[symbol] = trail
        return trail

    def _flip_managed_positions(
        self,
        positions: list[Position],
        symbol: str | None = None,
    ) -> list[Position]:
        """Bot positions plus any manual trade on a symbol the bot trades.

        A manual position carries a foreign magic, so the basket builder
        used to drop it and the trail never saw it.  Adoption keeps it
        inside the same stop/trail machinery without letting it block new
        bot entries or absorb scale-in legs.
        """

        managed = [
            position
            for position in positions
            if position.magic in self.bot_magics
        ]
        if not self.settings.flip_adopt_external:
            return managed
        wanted = (
            {symbol.upper()}
            if symbol
            else {s.upper() for s in self.settings.symbols}
        )
        for position in positions:
            if position.magic in self.bot_magics:
                continue
            if position.volume <= 0:
                continue
            if position.symbol.upper() not in wanted:
                continue
            managed.append(position)
        return managed

    def _record_adopted(
        self, positions: list[Position], actions: list[dict]
    ) -> None:
        live: set[int] = set()
        for position in positions:
            if position.magic in self.bot_magics:
                continue
            live.add(int(position.ticket))
            if int(position.ticket) in self._adopted_tickets:
                continue
            self._adopted_tickets.add(int(position.ticket))
            record(
                actions,
                "adopt_external",
                symbol=position.symbol.upper(),
                ticket=position.ticket,
                side=position.side,
                volume=round(position.volume, 4),
                entry=round(position.price_open, 5),
                magic=position.magic,
            )
        self._adopted_tickets &= live

    def _journal_trade(
        self,
        symbol: str,
        basket: Basket | None,
        reason: str,
        profit: float,
        side: str | None = None,
    ) -> None:
        """Append one closed basket to the audit journal.

        The AI self-report only knows whether a basket won; this keeps the
        side, the average entry, the peak mark and the exit reason so the
        edge can be measured from the state file alone.
        """

        volume = 0.0
        entry = 0.0
        levels = 0
        if basket is not None:
            volume = sum(position.volume for position in basket.positions)
            levels = len(basket.positions)
            if volume > 0:
                entry = sum(
                    position.price_open * position.volume
                    for position in basket.positions
                ) / volume
        peak = (self._basket_peak.get(symbol) or {}).get("peak")
        self._trade_journal.append(
            {
                "time": utc_now_iso(),
                "symbol": symbol,
                "side": side or (basket.direction if basket else None),
                "levels": levels,
                "volume": round(volume, 4),
                "entry": round(entry, 4),
                "reason": reason,
                "profit": round(profit, 2),
                "peak": round(float(peak), 2) if peak is not None else None,
                "external": bool(basket.external) if basket else False,
            }
        )
        close_price = 0.0
        if basket is not None and basket.positions:
            close_price = sum(
                position.price_current for position in basket.positions
            ) / len(basket.positions)
        try:
            self.trade_db.log_close(
                symbol=symbol,
                side=side or (basket.direction if basket else ""),
                close_price=close_price,
                profit=float(profit),
                closed_at=utc_now_iso(),
                exit_reason=reason,
            )
        except Exception:  # noqa: BLE001 - journal must never block a close
            pass

    def _close_flip_basket(
        self,
        symbol: str,
        basket: Basket,
        info: SymbolInfo,
        actions: list[dict],
        reason: str,
        profit: float,
        account: Account | None = None,
    ) -> None:
        self._journal_trade(symbol, basket, reason, profit)
        for position in basket.positions:
            if self.settings.dry_run:
                record(
                    actions,
                    "close",
                    symbol=symbol,
                    basket=basket.name,
                    ticket=position.ticket,
                    volume=round(position.volume, 4),
                    profit=round(position.profit, 2),
                    reason=reason,
                    dry_run=True,
                )
                continue
            result = self.client.close_position(
                position.ticket, comment="flip basket"
            )
            record(
                actions,
                "close",
                symbol=symbol,
                basket=basket.name,
                ticket=position.ticket,
                volume=round(position.volume, 4),
                profit=round(position.profit, 2),
                reason=reason,
                ok=result.ok,
                retcode=result.retcode,
            )
        record(
            actions,
            "basket_close",
            symbol=symbol,
            basket=basket.name,
            direction=basket.direction,
            profit=round(profit, 2),
            reason=reason,
        )
        self._had_positions[symbol] = False
        self._cycle_time[symbol] = time.time()
        if reason == "basket_sl":
            self._last_stop[symbol] = time.time()
            if self.settings.flip_loss_guard_seconds > 0:
                self._loss_guard[symbol] = {
                    "side": basket.direction,
                    "until": time.time()
                    + self.settings.flip_loss_guard_seconds,
                }
        elif reason == "ai_reversal" and profit < 0:
            # A model-driven cut is still a loss.  Do not let the bot
            # re-enter the same chop on the next loop.
            cooldown = self.settings.flip_ai_exit_cooldown_seconds
            if cooldown > 0:
                self._last_stop[symbol] = time.time()
                self._loss_guard[symbol] = {
                    "side": basket.direction,
                    "until": time.time()
                    + min(
                        cooldown,
                        self.settings.flip_loss_guard_seconds,
                    ),
                }
        elif profit > 0:
            self._loss_guard.pop(symbol, None)
        context = self._cycle_context.pop(symbol, None)
        if context is not None and account is not None:
            features = self.growth.features(
                context.get("ai_probability", 0.5),
                len(basket.positions),
                context.get("atr_points", 0.0),
                context.get("spread_points", 0.0),
                context.get("risk_percent", 0.0),
            )
            snapshot = self.growth.record_cycle(
                profit, features, account.balance
            )
            record(
                actions,
                "growth",
                symbol=symbol,
                profit=round(profit, 2),
                multiplier=snapshot["multiplier"],
                win_rate=snapshot["win_rate"],
                streak=snapshot["streak"],
                cycles=snapshot["cycles"],
            )

    def _process_symbol_flip(
        self,
        symbol: str,
        account: Account,
        baskets: list[Basket],
        actions: list[dict],
    ) -> dict:
        tick = self.client.get_tick(symbol)
        info = self.client.get_symbol_info(symbol)
        self._entry_gate = {}
        positions = self._flip_managed_positions(
            self.client.get_positions(symbol=symbol), symbol=symbol
        )
        bot_positions = [
            position
            for position in positions
            if position.magic in self.bot_magics
        ]
        orders = [
            order
            for order in self.client.get_orders(symbol=symbol)
            if order.magic in self.bot_magics
        ]
        for order in orders:
            self._cancel_order(order, actions, "flip mode has no pendings")

        (
            snapshot,
            raw,
            m1_candles,
            htf_candles,
            htf2_candles,
            htf3_candles,
            book,
        ) = self._flip_snapshot(symbol, tick, info)
        structure_m1 = analyze_structure(
            m1_candles,
            swing_strength=self.settings.structure_swing_strength,
            lookback=self.settings.structure_lookback,
            atr_period=self.settings.atr_period,
        )
        structure_m5 = analyze_structure(
            htf_candles,
            swing_strength=self.settings.structure_swing_strength,
            lookback=self.settings.structure_lookback,
            atr_period=self.settings.atr_period,
        )
        structure_m15 = analyze_structure(
            htf2_candles,
            swing_strength=self.settings.structure_swing_strength,
            lookback=self.settings.structure_lookback,
            atr_period=self.settings.atr_period,
        )
        structure_h1 = analyze_structure(
            htf3_candles,
            swing_strength=self.settings.structure_swing_strength,
            lookback=self.settings.structure_lookback,
            atr_period=self.settings.atr_period,
        )
        timeframe = self.timeframe_council.evaluate(
            htf_candles,
            htf2_candles,
            structure_m5.to_dict(),
            structure_m15.to_dict(),
            structure_h1.to_dict(),
        )
        market_structure = combine_structure(
            structure_m1,
            structure_m5,
            structure_m15,
            structure_h1,
            weights=timeframe.get("weights"),
        )
        ai_snapshot = (
            self.ai.observe(
                book,
                tick,
                m1_candles,
                structure=market_structure,
            )
            if self.ai is not None
            else {}
        )
        ai_prob = float(ai_snapshot.get("probability", 0.5))
        if (ai_snapshot.get("skill") or {}).get("ready"):
            # Once the calibration has proven itself on real labels, trade the
            # calibrated number rather than the raw logistic output.
            ai_prob = float(ai_snapshot.get("calibrated_probability", ai_prob))
        ai_entropy = float(ai_snapshot.get("entropy", 0.0))
        ai_ready = (
            self.ai is not None
            and int(ai_snapshot.get("samples", 0))
            >= self.settings.ai_min_samples
        )
        ai_skill_block = ai_snapshot.get("skill") or {}
        ai_labels = int(ai_skill_block.get("labels", 0) or 0)
        ai_skill = float(ai_skill_block.get("skill", 0.0) or 0.0)
        # Selective classification: a model that cannot beat its own
        # baseline abstains.  Below the skill gate it keeps learning but
        # loses every vote -- no vetoes, no scale-in blocks, no exits.
        ai_trusted = (
            self.ai is not None
            and ai_labels >= int(self.settings.flip_ai_gate_labels)
            and ai_skill >= float(self.settings.flip_ai_gate_skill)
        )
        distance = self._trailing_distance(info, raw["atr_points"])
        guard = self._loss_guard.get(symbol) or {}
        guard_left = max(0.0, float(guard.get("until", 0.0)) - time.time())
        if guard and guard_left <= 0:
            self._loss_guard.pop(symbol, None)
            guard = {}
        history = self._ofi_history.setdefault(
            symbol, deque(maxlen=max(1, self.settings.flip_ofi_window))
        )
        history.append(raw["ofi"])
        ofi_mean = sum(history) / len(history)
        symbol_baskets = self.baskets.baskets_for_symbol(
            self.baskets.build_baskets(
                positions, known_magics=self.bot_magics
            ),
            symbol,
        )
        # A manual trade is carried for visibility only: the bot never puts
        # a stop on it, never trails it and never closes it.
        bot_baskets = [
            basket for basket in symbol_baskets if not basket.external
        ]
        basket_profit = round(
            sum(
                p.profit
                for p in positions
                if p.magic in self.bot_magics
            ),
            2,
        )
        if bot_baskets:
            basket = bot_baskets[0]
            side_sign = 1 if basket.direction == "BUY" else -1
            flow_faded = ofi_mean * side_sign <= 0
            opened_at = min(
                (position.time or 0) for position in basket.positions
            )
            held_seconds = (
                max(0.0, time.time() - opened_at) if opened_at else 0.0
            )
            against_seconds = 0.0
            if self._ai_reversal_vote(
                basket.direction,
                ai_prob,
                ai_entropy,
                ai_ready,
                ai_trusted,
            ):
                reversal_state = self._ai_reversal_since.get(symbol)
                if (
                    reversal_state is None
                    or reversal_state[0] != basket.direction
                ):
                    self._ai_reversal_since[symbol] = (
                        basket.direction,
                        time.time(),
                    )
                against_seconds = max(
                    0.0,
                    time.time() - self._ai_reversal_since[symbol][1],
                )
            else:
                self._ai_reversal_since.pop(symbol, None)
            trail = self._basket_trail(
                symbol,
                basket,
                basket_profit,
                self._basket_risk_usd(basket, info, distance),
            )
            close_reason = ""
            if basket_profit <= -self.settings.flip_basket_sl_usd:
                close_reason = "basket_sl"
            elif trail["armed"] and basket_profit <= trail["floor"]:
                close_reason = "basket_trail"
            elif (
                self.settings.flip_basket_tp_usd > 0
                and basket_profit >= self.settings.flip_basket_tp_usd
            ):
                close_reason = "basket_tp"
            elif (
                not self.settings.flip_trail_enabled
                and basket_profit >= self.settings.flip_basket_tp_min_usd
                and flow_faded
            ):
                close_reason = "basket_tp_flow_faded"
            elif self._ai_reversal_exit(
                basket.direction,
                ai_prob,
                ai_entropy,
                ai_ready,
                basket_profit,
                held_seconds,
                against_seconds,
                market_structure,
                ai_trusted,
            ):
                close_reason = "ai_reversal"
            if close_reason:
                if close_reason == "ai_reversal":
                    m1_structure = market_structure.get("m1") or {}
                    record(
                        actions,
                        "ai_reversal_exit",
                        symbol=symbol,
                        side=basket.direction,
                        profit=round(basket_profit, 2),
                        ai_prob=round(ai_prob, 4),
                        ai_entropy=round(ai_entropy, 4),
                        held_seconds=round(held_seconds, 1),
                        against_seconds=round(against_seconds, 1),
                        m1_trend=m1_structure.get("trend"),
                        m1_choch=m1_structure.get("choch"),
                        m1_sweep=m1_structure.get("sweep"),
                    )
                self._close_flip_basket(
                    symbol,
                    basket,
                    info,
                    actions,
                    close_reason,
                    basket_profit,
                    account=account,
                )
                if self.ai is not None:
                    self.ai.record_trade(basket_profit)
                self._ai_reversal_since.pop(symbol, None)
                self._basket_peak.pop(symbol, None)
                symbol_baskets = []
                positions = []
                basket_profit = 0.0

        context = self._cycle_context.get(symbol)
        if context is not None and positions:
            context["last_basket_profit"] = basket_profit
            context["levels"] = len(positions)

        for basket in bot_baskets:
            self._flip_side[symbol] = basket.direction
            current_sl = self.baskets.basket_sl(basket)
            new_sl = self.baskets.trailing_stop(
                basket, tick, distance, current_sl
            )
            for position in basket.positions:
                if not self.baskets.needs_sl_update(
                    position, new_sl, info
                ):
                    continue
                if self.settings.dry_run:
                    record(
                        actions,
                        "trail",
                        symbol=symbol,
                        basket=basket.name,
                        ticket=position.ticket,
                        old_sl=round(position.sl, info.digits),
                        new_sl=round(new_sl, info.digits),
                        dry_run=True,
                    )
                    continue
                result = self.client.modify_position(
                    position.ticket, new_sl, 0.0, symbol=symbol
                )
                record(
                    actions,
                    "trail",
                    symbol=symbol,
                    basket=basket.name,
                    ticket=position.ticket,
                    old_sl=round(position.sl, info.digits),
                    new_sl=round(new_sl, info.digits),
                    ok=result.ok,
                    retcode=result.retcode,
                )

        direction = None
        wait_reason = "ok"
        had_positions = self._had_positions.get(symbol, False)
        if had_positions and not positions:
            # The basket vanished between loops: a stop or a broker close.
            # Record it so the growth model learns from server-side exits
            # instead of only from baskets the bot closes itself.
            self._last_stop[symbol] = time.time()
            context = self._cycle_context.pop(symbol, None)
            if context is not None and account is not None:
                profit = float(context.get("last_basket_profit", 0.0))
                if self.ai is not None:
                    self.ai.record_trade(profit)
                features = self.growth.features(
                    context.get("ai_probability", 0.5),
                    int(context.get("levels", 1)),
                    context.get("atr_points", 0.0),
                    context.get("spread_points", 0.0),
                    context.get("risk_percent", 0.0),
                )
                snapshot = self.growth.record_cycle(
                    profit, features, account.balance
                )
                record(
                    actions,
                    "stop",
                    symbol=symbol,
                    profit=round(profit, 2),
                    reason="broker_stop",
                )
                self._journal_trade(
                    symbol,
                    None,
                    "broker_stop",
                    profit,
                    side=context.get("side"),
                )
                record(
                    actions,
                    "growth",
                    symbol=symbol,
                    profit=round(profit, 2),
                    multiplier=snapshot["multiplier"],
                    win_rate=snapshot["win_rate"],
                    streak=snapshot["streak"],
                    cycles=snapshot["cycles"],
                )
        self._had_positions[symbol] = bool(positions)
        if not positions:
            self._basket_peak.pop(symbol, None)
            # A basket inherited from an earlier block (or closed by the
            # broker between loops) leaves no in-process record.  Attribute
            # the balance delta so the journal still sees the trade, without
            # feeding an unattributed number into the learner.
            closed_here = any(
                action.get("action") == "basket_close"
                for action in actions
            )
            prior_baskets = [
                basket
                for basket in getattr(self, "_prior_baskets", [])
                if basket.get("symbol") == symbol
            ]
            prior_balance = float(
                getattr(self, "_prior_balance", 0.0) or 0.0
            )
            if (
                account is not None
                and not closed_here
                and prior_baskets
                and prior_balance > 0
                and len(self.settings.symbols) == 1
            ):
                delta = account.balance - prior_balance
                if abs(delta) > 0.005:
                    self._journal_trade(
                        symbol,
                        None,
                        "broker_external",
                        delta,
                        side=prior_baskets[0].get("direction"),
                    )
                    record(
                        actions,
                        "trade_attributed",
                        symbol=symbol,
                        side=prior_baskets[0].get("direction"),
                        profit=round(delta, 2),
                        reason="broker_external",
                    )

        cooldown_left = 0.0
        last_stop = self._last_stop.get(symbol)
        if last_stop is not None:
            cooldown_left = (
                self.settings.flip_stop_cooldown_seconds
                - (time.time() - last_stop)
            )
        cycle_left = 0.0
        cycle_time = self._cycle_time.get(symbol)
        if cycle_time is not None:
            cycle_left = (
                self.settings.flip_cycle_cooldown_seconds
                - (time.time() - cycle_time)
            )
        structure = None
        if self.settings.flip_choch_enabled and m1_candles:
            structure = self._detect_choch(m1_candles)
            if structure is not None:
                holding = (
                    m1_candles[-1].close > structure["level"]
                    if structure["direction"] == "BUY"
                    else m1_candles[-1].close < structure["level"]
                )
                if not holding:
                    structure = None
                else:
                    structure["m1_trend"] = structure_m1.trend
                    structure["m5_trend"] = structure_m5.trend
                    structure["m15_trend"] = structure_m15.trend
                    structure["h1_trend"] = structure_h1.trend
                    structure["market_trend"] = market_structure.get("trend")
                    structure["sweep_confirmed"] = (
                        structure_m1.sweep
                        == (1 if structure["direction"] == "BUY" else -1)
                    )
        if not bot_positions:
            choch = None
            inst_scale = 1.0
            choch_ready = (
                structure is not None
                and time.time() - self._choch_time.get(symbol, 0.0)
                >= self.settings.flip_choch_cooldown_seconds
            )
            if choch_ready:
                choch = self._choch_entry(
                    structure,
                    htf_candles,
                    htf2_candles,
                    ai_prob,
                    ai_ready,
                    market_structure,
                    htf3_candles,
                    ai_entropy,
                )
            if cooldown_left > 0:
                wait_reason = "cooldown_after_stop"
            elif cycle_left > 0:
                wait_reason = "cycle_cooldown"
            elif choch is not None:
                if choch[0] is not None:
                    direction = choch[0]
                    wait_reason = choch[1]
                else:
                    wait_reason = choch[1]
            elif len(history) < self.settings.flip_ofi_min_samples:
                wait_reason = "ofi_warming_up"
            else:
                if self.institutional:
                    direction, wait_reason, inst_scale = (
                        self._institutional_direction(
                            raw,
                            structure_m1,
                            structure_m5,
                            structure_m15,
                            structure_h1,
                            ai_prob,
                            ai_entropy,
                            ai_ready,
                            ai_trusted,
                        )
                    )
                    if direction:
                        allowed, window_reason = in_windows(
                            self.settings.flip_inst_windows
                        )
                        if not allowed:
                            direction = None
                            wait_reason = window_reason
                else:
                    direction, wait_reason = self._smart_direction(
                        raw,
                        tick,
                        m1_candles,
                        htf_candles,
                        ofi_mean,
                        ai_prob,
                        ai_entropy,
                        ai_ready,
                        htf2_candles,
                        market_structure,
                        htf3_candles,
                    )
            if direction and guard_left > 0 and guard.get("side") == direction:
                direction = None
                wait_reason = "loss_guard"
            timeframe_risk = (
                self._timeframe_risk_multiplier(
                    direction, market_structure, timeframe
                )
                if direction
                else 0.0
            )
            if direction and timeframe_risk <= 0:
                direction = None
                wait_reason = "session_blackout"
            if direction:
                gate = self._entry_allowed(
                    symbol,
                    direction,
                    m1_candles,
                    raw,
                    tick,
                    info,
                    ai_prob=ai_prob,
                    ai_ready=ai_ready,
                    ai_trusted=ai_trusted,
                )
                if not gate["allowed"]:
                    direction = None
                    wait_reason = str(gate["reason"])
            if direction:
                growth_equity = self.growth.bot_equity(account.balance)
                if self.institutional:
                    risk_percent = (
                        self.settings.flip_inst_risk_percent
                        * self.growth.multiplier(growth_equity)
                        * timeframe_risk
                        * inst_scale
                    )
                    entry_distance = self._institutional_distance(
                        structure_h1, raw, info
                    )
                elif wait_reason == "choch_break":
                    risk_percent = (
                        self.settings.flip_choch_risk_percent
                        * self.growth.multiplier(growth_equity)
                        * choch[2]
                        * timeframe_risk
                    )
                    entry_distance = choch[3]
                    self._choch_time[symbol] = time.time()
                else:
                    risk_percent = (
                        self.settings.flip_risk_percent
                        * self.growth.multiplier(growth_equity)
                        * timeframe_risk
                    )
                    if ai_ready:
                        edge = min(1.0, abs(ai_prob - 0.5) * 2.0)
                        risk_percent *= 0.5 + 0.5 * edge
                    entry_distance = distance
                self._cycle_context[symbol] = {
                    "side": direction,
                    "entry": tick.ask if direction == "BUY" else tick.bid,
                    "ai_probability": ai_prob,
                    "atr_points": raw["atr_points"],
                    "spread_points": (
                        tick.spread / info.point if info.point else 0.0
                    ),
                    "risk_percent": risk_percent,
                    "timeframe_risk": timeframe_risk,
                    "timeframe_primary": timeframe.get("primary"),
                    "session": timeframe.get("session"),
                    "entry_mode": wait_reason,
                }
                self._open_flip_position(
                    symbol,
                    direction,
                    tick,
                    info,
                    account,
                    baskets,
                    actions,
                    entry_distance,
                    risk_percent,
                    mode=wait_reason,
                )
            else:
                record(
                    actions,
                    "flip_wait",
                    symbol=symbol,
                    reason=wait_reason,
                    ofi_mean=round(ofi_mean, 4),
                    cooldown_left=round(max(0.0, cooldown_left), 1),
                    cycle_left=round(max(0.0, cycle_left), 1),
                    **snapshot,
                )
        elif any(not basket.external for basket in symbol_baskets):
            # Scale in on strength.  The basket is not a single candle bet:
            # every time price extends in our direction by half an ATR the
            # structure has proven itself again, so another leg is added.
            # Margin, the per-basket risk cap and the level cap are the only
            # limits, not a fixed "one entry" rule.
            basket = next(
                basket
                for basket in symbol_baskets
                if not basket.external
            )
            side = basket.direction
            side_sign = 1 if side == "BUY" else -1
            price = tick.ask if side == "BUY" else tick.bid
            step_mult = (
                self.settings.flip_inst_slice_atr
                if self.institutional
                else self.settings.flip_pyramid_atr_mult
            )
            step = step_mult * raw["atr_points"] * info.point
            advanced = (price - basket.last_entry) * side_sign
            latest = max(
                basket.positions, key=lambda p: p.time or 0
            )
            risk_distance = (
                self._institutional_distance(structure_h1, raw, info)
                if self.institutional
                else distance
            )
            level_cap = (
                min(
                    self.settings.flip_scale_in_max_levels,
                    self.settings.flip_inst_slices,
                )
                if self.institutional
                else self.settings.flip_scale_in_max_levels
            )
            pace_ok = (
                slice_due(
                    float(latest.time or 0),
                    time.time(),
                    self.settings.flip_inst_slice_minutes,
                )
                if self.institutional
                else True
            )
            advance_ok = (
                advanced >= -0.5 * step
                if self.institutional
                else advanced >= step
            )
            profit_ok = (
                latest.profit >= 0
                if self.institutional
                else latest.profit > 0
            )
            flow_ok = (
                True
                if self.institutional
                else ofi_mean * side_sign > 0
            )
            bias_map = {"UP": "BUY", "DOWN": "SELL"}
            htf = self._m1_trend(htf_candles)
            structure_bias = bias_map.get(
                market_structure.get("trend"),
                market_structure.get("trend"),
            )
            htf2 = bias_map.get(structure_m15.trend, structure_m15.trend)
            h1 = bias_map.get(structure_h1.trend, structure_h1.trend)
            add_risk = self._timeframe_risk_multiplier(
                side, market_structure, timeframe
            )
            if htf2 in {"BUY", "SELL"} and htf2 != side:
                add_risk *= 0.5
            # AI is no longer an all-or-nothing doorman on adds: it only
            # blocks when it leans hard against the trade.  The structure
            # and the price extension carry the decision.
            min_ai = self.settings.flip_scale_in_min_ai
            ai_blocks = ai_trusted and ai_ready and (
                ai_prob < min_ai
                if side == "BUY"
                else ai_prob > 1.0 - min_ai
            )
            structure_ok = (
                h1 == side
                if self.institutional
                else structure_bias == side or htf == side
            )
            add_pct = (
                self.settings.flip_add_risk_percent
                * self.growth.multiplier(
                    self.growth.bot_equity(account.balance)
                )
                * add_risk
            )
            risk_cap = (
                self.settings.flip_basket_risk_cap_percent
                * account.balance
                / 100.0
            )
            open_risk = self._basket_risk_usd(
                basket, info, risk_distance
            )
            next_volume = (
                self._flip_lot(account, info, risk_distance, add_pct)
                if add_pct > 0
                else 0.0
            )
            next_risk = self._volume_risk_usd(
                next_volume, info, risk_distance
            )
            room = risk_cap - open_risk - next_risk
            if (
                step > 0
                and advance_ok
                and pace_ok
                and structure_ok
                and basket.levels < level_cap
                and not (
                    self.settings.flip_h1_filter
                    and self.settings.flip_h1_veto
                    and h1 in {"BUY", "SELL"}
                    and h1 != side
                )
                and add_risk > 0
                and not (guard_left > 0 and guard.get("side") == side)
                and flow_ok
                and profit_ok
                and not ai_blocks
                and next_volume > 0
                and room >= 0
                and raw["atr_points"] >= self.settings.atr_min_points
            ):
                self._open_flip_position(
                    symbol,
                    side,
                    tick,
                    info,
                    account,
                    baskets,
                    actions,
                    risk_distance,
                    add_pct,
                )

        symbol_state: dict = {
            "price": round(tick.mid, info.digits),
            "bid": round(tick.bid, info.digits),
            "ask": round(tick.ask, info.digits),
            "spread": round(tick.spread, info.digits),
            "spread_points": round(tick.spread / info.point, 1),
            "m1_open": None,
            "ofi": {},
            "signal": {},
            "ai": {},
            "basket": None,
            "baskets": [],
            "pending_orders": [],
            "total_volume": 0.0,
            "chart": [
                candle.to_dict()
                for candle in m1_candles[-self.settings.chart_candles :]
            ],
            "structure": market_structure,
            "flip": {
                "side": self._flip_side.get(symbol),
                "distance_points": round(distance / info.point, 1),
                "ofi_mean": round(ofi_mean, 4),
                "cooldown_left": round(max(0.0, cooldown_left), 1),
                "cycle_left": round(max(0.0, cycle_left), 1),
                "loss_guard_left": round(guard_left, 1),
                "loss_guard_side": guard.get("side"),
                "htf2": self._m1_trend(htf2_candles),
                "htf3": self._m1_trend(htf3_candles),
                "timeframe": timeframe,
                "structure": structure,
                "market_structure": market_structure,
                "structure_trend": market_structure.get("trend"),
                "structure_event": market_structure.get("event"),
                "structure_sweep": market_structure.get("sweep"),
                "entry_mode": wait_reason if direction else None,
                "decision": {
                    "m1": self._m1_trend(m1_candles),
                    "m5": self._m1_trend(htf_candles),
                    "m15": self._m1_trend(htf2_candles),
                    "h1": self._m1_trend(htf3_candles),
                    "timeframe_primary": timeframe.get("primary"),
                    "timeframe_desired": timeframe.get("desired"),
                    "timeframe_reason": timeframe.get("reason"),
                    "session": timeframe.get("session"),
                    "structure_trend": market_structure.get("trend"),
                    "structure_event": market_structure.get("event"),
                    "structure_sweep": market_structure.get("sweep"),
                    "smc": (market_structure.get("m1") or {}).get("smc") or {},
                    "ofi_mean": round(ofi_mean, 4),
                    "ai_probability": round(ai_prob, 4),
                    "ai_entropy": round(ai_entropy, 4),
                    "ai_regime": ai_snapshot.get("regime"),
                    "ai_skill": round(ai_skill, 4),
                    "ai_trusted": ai_trusted,
                    "wait_reason": wait_reason,
                    "entry_gate": self._entry_gate or {},
                },
                "basket_profit": basket_profit,
                "tp_usd": self.settings.flip_basket_tp_usd,
                "sl_usd": self.settings.flip_basket_sl_usd,
                "trail": self._basket_peak.get(symbol)
                or {
                    "direction": None,
                    "peak": 0.0,
                    "floor": 0.0,
                    "giveback": 0.0,
                    "armed": False,
                    "enabled": self.settings.flip_trail_enabled,
                },
                "ai": ai_snapshot,
                "state": (
                    "OPEN"
                    if positions
                    else ("ENTER" if direction else "IDLE")
                ),
                **snapshot,
            },
        }

        refreshed_positions = [
            position
            for position in self.client.get_positions(symbol=symbol)
            if position.magic in self.bot_magics
        ]
        refreshed_baskets = self.baskets.baskets_for_symbol(
            self.baskets.build_baskets(refreshed_positions), symbol
        )
        refreshed_orders = [
            order
            for order in self.client.get_orders(symbol=symbol)
            if order.magic in self.bot_magics
        ]
        symbol_state["baskets"] = [
            basket.to_dict() for basket in refreshed_baskets
        ]
        symbol_state["pending_orders"] = [
            order.to_dict() for order in refreshed_orders
        ]
        symbol_state["total_volume"] = round(
            sum(basket.volume for basket in refreshed_baskets), 4
        )
        if refreshed_baskets:
            symbol_state["basket"] = refreshed_baskets[0].to_dict()
        symbol_state["flip"]["state"] = (
            "OPEN"
            if refreshed_baskets
            else ("ENTER" if direction else "IDLE")
        )
        return symbol_state

    # ------------------------------------------------------------------
    # Swing profile: W1 macro bias + D1 quant probability + H4 trigger
    # ------------------------------------------------------------------
    def _swing_prediction(
        self, symbol: str, d1: list, w1: list, h4: list
    ) -> tuple[Any, dict]:
        """D1 LightGBM probability with the Ezee 3H bundle as fallback."""

        frame = None
        if self.quant is not None:
            try:
                frame = build_live_frame(
                    d1, w1, self.quant.context_frame()
                )
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(
                    "swing quant frame %s failed: %s", symbol, exc
                )
                frame = None
        prediction = None
        if self.quant is not None and frame is not None and not frame.empty:
            buy_thr, sell_thr = self.quant.thresholds_for(symbol)
            prediction = self.quant.predict(
                symbol,
                frame,
                min_prob=self.settings.flip_quant_min_prob,
                min_prob_buy=buy_thr,
                min_prob_sell=sell_thr,
            )
            self._log_threshold_diff(symbol, prediction, buy_thr, sell_thr)
        if (
            prediction is not None
            and prediction.reason
            in {"model_buy", "model_sell", "below_threshold"}
        ):
            # A ready quant model owns the decision even when it abstains.
            # Falling back on a neutral D1 bar would smuggle a weaker model
            # into a vote the LightGBM already refused.
            return prediction, {"source": "quant", "frame": frame}
        fallback = getattr(self.settings, "flip_quant_fallback_ezee", True)
        if fallback and self.ezee is not None:
            m10: list = []
            try:
                m10 = self.client.get_rates(
                    symbol,
                    max(250, self.settings.flip_swing_model_bars),
                    timeframe=self.settings.flip_swing_candle_tf,
                )
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(
                    "swing ezee rates %s failed: %s", symbol, exc
                )
            ezee_frame = (
                feature_frame(m10, symbol) if m10 else None
            )
            if ezee_frame is not None and not ezee_frame.empty:
                ezee = self.ezee.predict(
                    symbol,
                    ezee_frame,
                    min_prob=self.settings.flip_swing_min_prob,
                )
                return ezee, {"source": "ezee", "frame": frame}
        return prediction, {"source": "quant", "frame": frame}

    def _log_threshold_diff(
        self,
        symbol: str,
        prediction: Any,
        buy_thr: float | None,
        sell_thr: float | None,
    ) -> None:
        """One line per symbol/side whenever the live threshold changes."""

        flat = float(self.settings.flip_quant_min_prob)
        side = getattr(prediction, "direction", None)
        if side == "BUY":
            sym, name = buy_thr, "min_prob_buy"
        elif side == "SELL":
            sym, name = sell_thr, "min_prob_sell"
        else:
            sym, name = None, "below_threshold"
        effective = float(sym) if sym is not None else flat
        prob = float(getattr(prediction, "probability", 0.5))
        key = (canonical_symbol(symbol), side)
        stamp = (round(effective, 4), round(flat, 4), round(prob, 4))
        if self._threshold_logged.get(key) == stamp:
            return
        self._threshold_logged[key] = stamp
        self.logger.info(
            "threshold %s side=%s %s=%.4f flat=%.4f diff=%+.4f prob=%.4f source=%s",
            symbol,
            side or "NONE",
            name,
            effective,
            flat,
            effective - flat,
            prob,
            "index.json" if sym is not None else "fallback:flip_quant_min_prob",
        )

    def _swing_entry(
        self,
        symbol: str,
        direction: str,
        tick: Tick,
        info: SymbolInfo,
        account: Account,
        baskets: list[Basket],
        actions: list[dict],
        plan,
        probability: float,
        reason: str,
        threshold: float,
        risk_scale: float = 1.0,
    ) -> bool:
        scale = max(0.0, min(1.0, float(risk_scale)))
        risk_percent = self.settings.flip_quant_risk_percent * scale
        volume = self._flip_lot(
            account,
            info,
            plan.distance,
            risk_percent,
        )
        if volume <= 0:
            record(actions, "swing_skip", symbol=symbol, reason="lot is zero")
            return False
        price = tick.ask if direction == "BUY" else tick.bid
        risk_usd = self._volume_risk_usd(volume, info, plan.distance)
        breached, risk_usd, risk_cap = risk_cap_breach(
            account.balance,
            volume,
            plan.distance,
            self._price_value_per_lot(info),
            self.settings.flip_quant_max_risk_percent,
        )
        if breached:
            if self._min_lot_cap_exempt(volume):
                record(
                    actions,
                    "min_lot_override",
                    symbol=symbol,
                    side=direction,
                    volume=round(volume, 4),
                    risk_usd=round(risk_usd, 2),
                    risk_cap_usd=round(risk_cap, 2),
                    risk_percent=round(risk_percent, 4),
                    min_lot=info.volume_min,
                    balance=round(float(account.balance), 2),
                )
                breached = False
        if breached:
            record(
                actions,
                "swing_skip",
                symbol=symbol,
                side=direction,
                reason="min_lot_risk",
                volume=round(volume, 4),
                risk_usd=round(risk_usd, 2),
                risk_cap_usd=round(risk_cap, 2),
                risk_percent=round(risk_percent, 4),
                size_scale=round(scale, 2),
                min_lot=info.volume_min,
            )
            return False
        global_volume = self.baskets.global_volume(baskets)
        can_open, why = self.baskets.can_open_basket(
            volume,
            price,
            info,
            account.margin_free,
            account.leverage,
            global_volume,
        )
        if not can_open:
            record(
                actions,
                "swing_skip",
                symbol=symbol,
                side=direction,
                reason=why,
            )
            return False
        magic = self.baskets.magic_for(symbol, 0)
        payload = {
            "symbol": symbol,
            "side": direction,
            "volume": round(volume, 4),
            "price": round(price, info.digits),
            "sl": round(plan.stop, info.digits),
            "tp": round(plan.target, info.digits),
            "probability": round(probability, 4),
            "threshold": round(threshold, 4),
            "reason": reason,
            "size_scale": round(scale, 2),
            "risk_percent": round(risk_percent, 4),
            "magic": magic,
        }
        if self.settings.dry_run:
            record(
                actions, "open", comment="QUANT-SWING",
                dry_run=True, **payload
            )
        else:
            result = self.client.place_order(
                symbol,
                direction,
                volume,
                sl=plan.stop,
                tp=plan.target,
                comment="QSWING",
                magic=magic,
            )
            record(
                actions,
                "open",
                comment="QUANT-SWING",
                ok=result.ok,
                retcode=result.retcode,
                order=result.order,
                **payload,
            )
            if not result.ok:
                return False
        self._swing_state[symbol] = {
            "side": direction,
            "entry": float(price),
            "atr": float(plan.atr),
            "stop": float(plan.stop),
            "target": float(plan.target),
            "partial_trigger": float(plan.partial_trigger),
            "partial_done": False,
            "be_done": False,
            "extended": False,
            "levels": 1,
            "probability": float(probability),
            "opened_at": time.time(),
            "sizing": {
                "volume": round(volume, 4),
                "risk_usd": round(risk_usd, 2),
                "risk_cap_usd": round(risk_cap, 2),
                "risk_percent": self.settings.flip_quant_risk_percent,
                "min_lot": info.volume_min,
            },
        }
        self._had_positions[symbol] = True
        return True

    def _swing_manage(
        self,
        symbol: str,
        basket: Basket,
        tick: Tick,
        info: SymbolInfo,
        account: Account,
        baskets: list[Basket],
        actions: list[dict],
        probability: float,
        threshold: float,
        h4_bias: str | None,
        model_side: str | None,
    ) -> float:
        """Partial, break-even, trail, extension, add and exit for one basket."""

        state = self._swing_state.get(symbol) or {}
        if not state or state.get("side") != basket.direction:
            state = {
                "side": basket.direction,
                "entry": float(basket.avg_entry),
                "atr": 0.0,
                "stop": 0.0,
                "target": float(basket.tp or 0.0),
                "partial_trigger": 0.0,
                "partial_done": False,
                "be_done": False,
                "extended": False,
                "levels": basket.levels,
                "probability": float(probability),
                "opened_at": float(basket.opened_at or time.time()),
            }
        atr_value = float(state.get("atr") or 0.0)
        side = basket.direction
        price = tick.bid if side == "BUY" else tick.ask
        entry = float(state.get("entry") or basket.avg_entry)
        stored_stop = float(state.get("stop") or 0.0)
        if stored_stop > 0:
            distance = (
                entry - stored_stop
                if side == "BUY"
                else stored_stop - entry
            )
        else:
            distance = 0.0
        distance = max(0.0, distance)
        if distance <= 0:
            distance = atr_value * self.settings.flip_swing_sl_atr
        target = float(state.get("target") or 0.0)
        partial_trigger = float(state.get("partial_trigger") or 0.0)

        # Hard dollar stop for the whole basket, if configured.
        limit = self.settings.flip_swing_basket_sl_usd
        if limit > 0 and basket.profit <= -limit:
            self._close_flip_basket(
                symbol, basket, info, actions, "basket_sl",
                basket.profit, account=account,
            )
            self._swing_state.pop(symbol, None)
            return basket.profit

        reversal = (
            model_side in {"BUY", "SELL"}
            and model_side != side
            and probability >= threshold
            and basket.profit < 0
        )
        if reversal:
            self._close_flip_basket(
                symbol, basket, info, actions, "swing_reversal",
                basket.profit, account=account,
            )
            self._swing_state.pop(symbol, None)
            return basket.profit

        # 40% partial at 35% of the barrier distance.
        if (
            not state.get("partial_done")
            and partial_trigger > 0
            and partial_trigger_hit(side, price, partial_trigger)
        ):
            for position in sorted(
                basket.positions, key=lambda p: p.volume, reverse=True
            ):
                amount = partial_volume(
                    position.volume,
                    self.settings.flip_swing_partial_frac,
                    min_lot=info.volume_min,
                    max_lot=info.volume_max,
                    step=info.volume_step,
                )
                if amount > 0:
                    if not self.settings.dry_run:
                        self.client.close_position(
                            position.ticket,
                            comment="swing partial",
                            volume=amount,
                        )
                    record(
                        actions,
                        "partial_close",
                        symbol=symbol,
                        ticket=position.ticket,
                        volume=round(amount, 4),
                        reason="swing_partial",
                    )
                    break
            state["partial_done"] = True
            self._swing_state[symbol] = state

        # Break-even once the partial is banked.
        if state.get("partial_done") and not state.get("be_done"):
            buffer = atr_value * self.settings.flip_swing_be_buffer_atr
            new_sl = breakeven_stop(side, entry, buffer)
            if new_sl > 0 and self._swing_set_stop(
                basket, info, new_sl, target, actions, "swing_breakeven"
            ):
                state["be_done"] = True
                state["stop"] = new_sl
                self._swing_state[symbol] = state

        # ATR trail after the first R.
        if distance > 0 and atr_value > 0:
            progress = r_multiple(side, entry, price, distance)
            if progress >= self.settings.flip_swing_trail_arm_r:
                candidate = trail_stop(
                    side,
                    price,
                    atr_value,
                    trail_atr=self.settings.flip_swing_trail_atr,
                    current_sl=float(state.get("stop") or 0.0),
                    entry=entry,
                )
                if candidate > 0:
                    candidate = round(candidate, info.digits)
                    if self._swing_set_stop(
                        basket, info, candidate, target, actions,
                        "swing_trail",
                    ):
                        state["stop"] = candidate
                        self._swing_state[symbol] = state

        # Let the runner extend when the model still leans our way.
        if (
            not state.get("extended")
            and atr_value > 0
            and should_extend(
                probability=float(probability),
                side=side,
                min_prob=threshold,
                price=price,
                target=target,
                extension_target_price=extension_target(
                    side,
                    entry,
                    atr_value,
                    extension_atr=self.settings.flip_swing_extend_atr,
                ),
            )
        ):
            new_target = round(
                extension_target(
                    side,
                    entry,
                    atr_value,
                    extension_atr=self.settings.flip_swing_extend_atr,
                ),
                info.digits,
            )
            self._swing_set_target(
                basket, info, new_target, actions, "swing_extension"
            )
            state["target"] = new_target
            state["extended"] = True
            self._swing_state[symbol] = state

        # Re-confirmed scale-in every 0.5 ATR of progress.
        step = atr_value * self.settings.flip_swing_add_atr
        advanced = abs(price - entry)
        add_pct = self.settings.flip_swing_add_risk_percent
        next_volume = (
            self._flip_lot(account, info, distance, add_pct)
            if distance > 0 and add_pct > 0
            else 0.0
        )
        open_risk = self._basket_risk_usd(basket, info, distance)
        next_risk = self._volume_risk_usd(next_volume, info, distance)
        aggregate_cap = float(account.balance) * MAX_AGGREGATE_RISK_PCT
        book_risk = 0.0
        if aggregate_cap > 0:
            book_risk = self._aggregate_swing_risk_usd(baskets)
            headroom = max(0.0, aggregate_cap - book_risk)
            # ``add_allowed`` compares open_risk + next_risk against the cap.
            # Hand it this basket's open risk plus the book headroom so the
            # test collapses to "does the new leg fit inside the headroom".
            risk_cap_value = open_risk + headroom
        else:
            risk_cap_value = 0.0
        cap_exempt = next_volume > 0 and self._min_lot_cap_exempt(next_volume)
        if cap_exempt:
            record(
                actions,
                "swing_add_cap_ignored",
                symbol=symbol,
                side=side,
                volume=round(next_volume, 4),
                next_risk_usd=round(next_risk, 2),
                open_risk_usd=round(open_risk, 2),
                aggregate_open_risk_usd=round(book_risk, 2),
                cap_usd=round(aggregate_cap, 2),
                levels=int(state.get("levels") or basket.levels),
                max_levels=int(self.settings.flip_swing_max_levels),
            )
        allowed, why = add_allowed(
            side=side,
            probability=float(probability),
            min_prob=threshold,
            advanced=advanced,
            step=step,
            levels=int(state.get("levels") or basket.levels),
            max_levels=int(self.settings.flip_swing_max_levels),
            open_risk=open_risk,
            next_risk=next_risk,
            risk_cap=0.0 if cap_exempt else risk_cap_value,
        )
        if allowed and next_volume > 0 and h4_bias == side:
            prior_partial = bool(state.get("partial_done"))
            prior_be = bool(state.get("be_done"))
            prior_extended = bool(state.get("extended"))
            prior_levels = int(state.get("levels") or basket.levels)
            prior_stop = float(state.get("stop") or 0.0)
            prior_trigger = float(state.get("partial_trigger") or 0.0)
            plan = build_plan(
                side,
                tick.ask if side == "BUY" else tick.bid,
                atr_value,
                sl_atr=self.settings.flip_swing_sl_atr,
                tp_atr=self.settings.flip_swing_tp_atr,
                partial_at=self.settings.flip_swing_partial_at,
            )
            if self._swing_entry(
                symbol,
                side,
                tick,
                info,
                account,
                baskets,
                actions,
                plan,
                probability,
                f"scale_in:{why}",
                threshold,
            ):
                # The add must inherit the original barrier and the partial /
                # break-even flags; otherwise every loop re-banks the partial
                # and re-anchors the trail on the new fill.
                fresh = self._swing_state.get(symbol) or {}
                fresh["entry"] = entry
                fresh["atr"] = atr_value
                fresh["stop"] = prior_stop or plan.stop
                fresh["target"] = float(state.get("target") or target)
                fresh["partial_trigger"] = prior_trigger or plan.partial_trigger
                fresh["partial_done"] = prior_partial
                fresh["be_done"] = prior_be
                fresh["extended"] = prior_extended
                fresh["levels"] = prior_levels + 1
                self._swing_state[symbol] = fresh
        return basket.profit

    def _swing_set_stop(
        self,
        basket: Basket,
        info: SymbolInfo,
        stop: float,
        target: float,
        actions: list[dict],
        reason: str,
    ) -> bool:
        changed = False
        for position in basket.positions:
            if abs(float(position.sl) - stop) < info.point / 2.0:
                continue
            if not self.settings.dry_run:
                self.client.modify_position(
                    position.ticket, sl=stop, tp=target
                )
            changed = True
        if changed:
            record(
                actions,
                "modify",
                symbol=basket.symbol,
                reason=reason,
                sl=round(stop, info.digits),
                tp=round(target, info.digits),
            )
        return changed

    def _swing_set_target(
        self,
        basket: Basket,
        info: SymbolInfo,
        target: float,
        actions: list[dict],
        reason: str,
    ) -> bool:
        changed = False
        for position in basket.positions:
            if abs(float(position.tp) - target) < info.point / 2.0:
                continue
            if not self.settings.dry_run:
                self.client.modify_position(
                    position.ticket, sl=position.sl, tp=target
                )
            changed = True
        if changed:
            record(
                actions,
                "modify",
                symbol=basket.symbol,
                reason=reason,
                tp=round(target, info.digits),
            )
        return changed

    def manage_out_of_universe(
        self,
        symbol: str,
        state: dict,
        tick: Tick,
        info: SymbolInfo | None = None,
        actions: list[dict] | None = None,
        account: Account | None = None,
        basket: Basket | None = None,
    ) -> float:
        """Price-only management for a basket the entry scanner ignores.

        Manual entries (NAS, gold) get the same partial and trail the swing
        engine applies to its own baskets, with two hard limits: no adds and
        no re-entries.  The symbol is never added to the trading universe, so
        nothing here can create a new position.
        """

        universe = {name.upper() for name in self.settings.symbols}
        if symbol.upper() in universe:
            return 0.0
        bucket = actions if actions is not None else []
        if info is None:
            info = self.client.get_symbol_info(symbol)
        if basket is None:
            positions = self._flip_managed_positions(
                self.client.get_positions(symbol=symbol), symbol=symbol
            )
            found = self.baskets.build_baskets(
                positions, known_magics=self.bot_magics
            )
            basket = found[0] if found else None
        if basket is None or not basket.positions:
            self._swing_state.pop(symbol, None)
            return 0.0

        side = basket.direction
        price = tick.bid if side == "BUY" else tick.ask
        entry = float(basket.avg_entry)
        atr_value = float((state or {}).get("atr") or 0.0)
        if atr_value <= 0:
            try:
                rates = self.client.get_rates(
                    symbol, 120, timeframe="D1"
                )
                atr_value = atr(rates, self.settings.atr_period)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(
                    "out-of-universe ATR %s failed: %s", symbol, exc
                )
                atr_value = 0.0
        if atr_value <= 0:
            return 0.0

        if not state:
            built = {
                "side": side,
                "entry": entry,
                "atr": atr_value,
                "stop": float(basket.positions[0].sl or 0.0),
                "target": float(basket.tp or 0.0),
                "partial_trigger": 0.0,
                "partial_done": False,
                "be_done": False,
                "extended": False,
                "levels": basket.levels,
                "probability": 0.0,
                "opened_at": float(basket.opened_at or time.time()),
                "out_of_universe": True,
            }
            if isinstance(state, dict):
                state.update(built)
            else:
                state = built
        state["atr"] = atr_value
        state["levels"] = basket.levels

        progress = (price - entry) if side == "BUY" else (entry - price)

        # 40% off at 0.35 ATR of progress.
        if not state.get("partial_done") and progress >= 0.35 * atr_value:
            for position in sorted(
                basket.positions, key=lambda p: p.volume, reverse=True
            ):
                amount = partial_volume(
                    position.volume,
                    self.settings.flip_swing_partial_frac,
                    min_lot=info.volume_min,
                    max_lot=info.volume_max,
                    step=info.volume_step,
                )
                if amount > 0:
                    if not self.settings.dry_run:
                        self.client.close_position(
                            position.ticket,
                            comment="oou partial",
                            volume=amount,
                        )
                    record(
                        bucket,
                        "partial_close",
                        symbol=symbol,
                        ticket=position.ticket,
                        volume=round(amount, 4),
                        reason="oou_partial",
                    )
                    break
            state["partial_done"] = True

        # 1 ATR trail, armed once the trade is 1 ATR in profit, ratcheting only.
        if progress >= atr_value:
            candidate = (
                price - atr_value if side == "BUY" else price + atr_value
            )
            candidate = round(candidate, info.digits)
            current = float(state.get("stop") or 0.0)
            better = (
                candidate > current
                if side == "BUY"
                else (current <= 0 or candidate < current)
            )
            if better and abs(candidate - price) > info.point * 2.0:
                if self._swing_set_stop(
                    basket,
                    info,
                    candidate,
                    float(basket.tp or 0.0),
                    bucket,
                    "oou_trail",
                ):
                    state["stop"] = candidate

        # Close what is left if price walks back through the trail level.
        stop = float(state.get("stop") or 0.0)
        if stop > 0 and progress > 0:
            breached = price <= stop if side == "BUY" else price >= stop
            if breached:
                if not self.settings.dry_run:
                    for position in basket.positions:
                        self.client.close_position(
                            position.ticket, comment="oou trail"
                        )
                record(
                    bucket,
                    "close",
                    symbol=symbol,
                    reason="oou_trail_hit",
                    price=round(price, info.digits),
                    profit=round(basket.profit, 2),
                )
                self._swing_state.pop(symbol, None)
                return basket.profit

        self._swing_state[symbol] = state
        return basket.profit

    def _process_symbol_swing(
        self,
        symbol: str,
        account: Account,
        baskets: list[Basket],
        actions: list[dict],
    ) -> dict:
        tick = self.client.get_tick(symbol)
        info = self.client.get_symbol_info(symbol)
        positions = self._flip_managed_positions(
            self.client.get_positions(symbol=symbol), symbol=symbol
        )
        for order in self.client.get_orders(symbol=symbol):
            if order.magic in self.bot_magics:
                self._cancel_order(order, actions, "swing has no pendings")

        def _rates(count: int, timeframe: str) -> list:
            try:
                return self.client.get_rates(
                    symbol, count, timeframe=timeframe
                )
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(
                    "swing %s rates %s failed: %s", symbol, timeframe, exc
                )
                return []

        w1 = _rates(self.settings.flip_quant_w1_bars, "W1")
        d1 = _rates(self.settings.flip_quant_d1_bars, "D1")
        h4 = _rates(self.settings.flip_quant_h4_bars, "H4")

        prediction, meta = self._swing_prediction(symbol, d1, w1, h4)
        probability = (
            float(getattr(prediction, "probability", 0.5))
            if prediction is not None
            else 0.5
        )
        model_side = (
            getattr(prediction, "direction", None)
            if prediction is not None
            else None
        )
        w1_bias = weekly_bias_from_candles(w1, d1)
        h4_bias = ema_bias(
            h4,
            self.settings.flip_quant_h4_ema_fast,
            self.settings.flip_quant_h4_ema_slow,
        )
        cot_z = (
            self.quant.latest_cot_z(symbol)
            if self.quant is not None
            else 0.0
        )
        canonical = canonical_symbol(symbol)
        allowed, threshold, capital_reason = capital_gate(
            canonical,
            account.balance,
            safe_symbols=parse_symbols(
                self.settings.flip_quant_safe_symbols
            ),
            high_vol_symbols=parse_symbols(
                self.settings.flip_quant_high_vol_symbols
            ),
            safe_capital=self.settings.flip_quant_safe_capital,
            a_plus_prob=self.settings.flip_quant_a_plus_prob,
            standard_prob=self.settings.flip_quant_min_prob,
        )
        # Per-symbol thresholds from models/quant/index.json replace the
        # flat FLIP_QUANT_MIN_PROB for the entry comparison.  Missing entries
        # fall back to the flat setting.
        effective_threshold = threshold
        threshold_source = f"capital_gate:{capital_reason}"
        if allowed and self.quant is not None:
            effective_threshold, threshold_source = self.quant.threshold_for(
                symbol, model_side, self.settings.flip_quant_min_prob
            )
        confluence = quant_confluence(
            side=model_side,
            probability=probability,
            w1_bias=w1_bias,
            h4_bias=h4_bias,
            cot_z=cot_z,
            min_prob=self.settings.flip_quant_min_prob,
            required_prob=effective_threshold if allowed else 1.1,
            cot_limit=self.settings.flip_quant_cot_z,
        )
        confluence["threshold_source"] = (
            threshold_source if allowed else "capital_blocked"
        )
        threshold = effective_threshold if allowed else threshold
        direction = model_side if confluence.get("allowed") else None

        symbol_baskets = self.baskets.baskets_for_symbol(
            self.baskets.build_baskets(positions), symbol
        )
        bot_baskets = [
            basket for basket in symbol_baskets if not basket.external
        ]

        plan = None
        basket_profit = 0.0
        side_confidence = (
            probability if model_side == "BUY" else 1.0 - probability
        )
        model_side_for_exit = (
            model_side
            if model_side in {"BUY", "SELL"}
            and side_confidence >= effective_threshold
            else None
        )
        if bot_baskets:
            basket = bot_baskets[0]
            basket_profit = round(
                sum(
                    position.profit
                    for position in basket.positions
                    if position.magic in self.bot_magics
                ),
                2,
            )
            self._swing_manage(
                symbol,
                basket,
                tick,
                info,
                account,
                baskets,
                actions,
                probability,
                self.settings.flip_quant_min_prob,
                h4_bias,
                model_side_for_exit,
            )
            state = self._swing_state.get(symbol) or {}
            if state.get("atr"):
                plan = build_plan(
                    basket.direction,
                    float(state.get("entry") or basket.avg_entry),
                    float(state["atr"]),
                    sl_atr=self.settings.flip_swing_sl_atr,
                    tp_atr=self.settings.flip_swing_tp_atr,
                    partial_at=self.settings.flip_swing_partial_at,
                )
        else:
            # No position: forget stale plan state and look for a fresh setup.
            self._swing_state.pop(symbol, None)

        if (
            direction in {"BUY", "SELL"}
            and not bot_baskets
            and self.settings.flip_quant_enabled
        ):
            atr_value = atr(d1, self.settings.atr_period)
            if atr_value <= 0:
                atr_value = float(
                    abs(tick.ask - tick.bid) * 10.0
                )
            entry_price = tick.ask if direction == "BUY" else tick.bid
            plan = build_plan(
                direction,
                entry_price,
                atr_value,
                sl_atr=self.settings.flip_swing_sl_atr,
                tp_atr=self.settings.flip_swing_tp_atr,
                partial_at=self.settings.flip_swing_partial_at,
            )
            self._swing_entry(
                symbol,
                direction,
                tick,
                info,
                account,
                baskets,
                actions,
                plan,
                probability,
                confluence.get("reason", "confluence"),
                threshold,
                risk_scale=confluence.get("size_scale", 1.0),
            )
        elif not bot_baskets and self.settings.flip_quant_enabled:
            record(
                actions,
                "swing_wait",
                symbol=symbol,
                reason=confluence.get("reason", "no_side"),
                direction=model_side,
                probability=round(probability, 4),
                threshold=round(threshold, 3),
                size_scale=confluence.get("size_scale", 1.0),
                w1_bias=w1_bias,
                h4_bias=h4_bias,
                cot_z=round(cot_z, 3),
            )

        chart = d1[-self.settings.chart_candles :] if d1 else []
        symbol_state: dict = {
            "price": round(tick.mid, info.digits),
            "bid": round(tick.bid, info.digits),
            "ask": round(tick.ask, info.digits),
            "spread": round(tick.spread, info.digits),
            "spread_points": round(tick.spread / info.point, 1),
            "signal": {},
            "basket": None,
            "baskets": [],
            "pending_orders": [],
            "total_volume": 0.0,
            "chart": [candle.to_dict() for candle in chart],
            "swing": {
                "direction": direction,
                "state": (
                    "OPEN"
                    if bot_baskets
                    else ("ENTER" if direction else "IDLE")
                ),
                "probability": round(probability, 4),
                "threshold": round(threshold, 4),
                "model_side": model_side,
                "model_reason": getattr(prediction, "reason", None),
                "model_source": meta.get("source"),
                "w1_bias": w1_bias,
                "h4_bias": h4_bias,
                "cot_z": round(cot_z, 3),
                "capital": {
                    "allowed": allowed,
                    "reason": capital_reason,
                    "symbol": canonical,
                    "balance": round(account.balance, 2),
                },
                "confluence": confluence,
                "plan": plan.to_dict() if plan is not None else None,
                "basket_profit": basket_profit,
                "risk_percent": self.settings.flip_quant_risk_percent,
            },
        }
        refreshed_positions = self.client.get_positions(symbol=symbol)
        refreshed_baskets = self.baskets.baskets_for_symbol(
            self.baskets.build_baskets(refreshed_positions), symbol
        )
        symbol_state["baskets"] = [
            basket.to_dict() for basket in refreshed_baskets
        ]
        symbol_state["pending_orders"] = [
            order.to_dict()
            for order in self.client.get_orders(symbol=symbol)
            if order.magic in self.bot_magics
        ]
        symbol_state["total_volume"] = round(
            sum(basket.volume for basket in refreshed_baskets), 4
        )
        if refreshed_baskets:
            symbol_state["basket"] = refreshed_baskets[0].to_dict()
        symbol_state["swing"]["state"] = (
            "OPEN"
            if refreshed_baskets
            else ("ENTER" if direction else "IDLE")
        )
        return symbol_state

    def _process_symbol_ofi(
        self,
        symbol: str,
        account: Account,
        daily: DailyState,
        baskets: list[Basket],
        actions: list[dict],
    ) -> dict:
        tick = self.client.get_tick(symbol)
        info = self.client.get_symbol_info(symbol)
        book = self._order_book(symbol)
        m1_open, m1_candles = self._m1_open(symbol)
        ai_snapshot = self._ai_observe(symbol, book, tick, m1_candles)
        regime = ai_snapshot.get("regime")
        if regime and self._regime_seen.get(symbol) != regime:
            self._regime_seen[symbol] = regime
            self.logger.info(
                "AI %s regime=%s entropy=%.4f probability=%s limit=%.2f",
                symbol,
                regime,
                float(ai_snapshot.get("entropy") or 0.0),
                ai_snapshot.get("probability"),
                self.settings.ai_entropy_limit,
            )
        signal = self.ofi.evaluate(book, tick, m1_open, ai_snapshot)
        positions = self.client.get_positions(symbol=symbol)
        bot_positions = [
            position
            for position in positions
            if position.magic in self.bot_magics
        ]
        symbol_baskets = self.baskets.baskets_for_symbol(
            self.baskets.build_baskets(bot_positions), symbol
        )
        orders = [
            order
            for order in self.client.get_orders(symbol=symbol)
            if order.magic in self.bot_magics
        ]
        global_volume = self.baskets.global_volume(baskets)

        symbol_state: dict[str, Any] = {
            "price": round(tick.mid, info.digits),
            "bid": round(tick.bid, info.digits),
            "ask": round(tick.ask, info.digits),
            "spread": round(tick.spread, info.digits),
            "spread_points": round(tick.spread / info.point, 1),
            "m1_open": (
                round(m1_open, info.digits)
                if m1_open is not None
                else None
            ),
            "ofi": signal.to_dict(),
            "signal": signal.to_dict(),
            "ai": ai_snapshot,
            "basket": None,
            "baskets": [],
            "pending_orders": [order.to_dict() for order in orders],
            "total_volume": round(
                sum(basket.volume for basket in symbol_baskets), 4
            ),
            "chart": [
                candle.to_dict()
                for candle in m1_candles[-self.settings.chart_candles :]
            ],
        }

        if symbol_baskets:
            for basket in symbol_baskets:
                self._manage_ofi_basket(
                    symbol,
                    basket,
                    signal,
                    tick,
                    info,
                    account,
                    orders,
                    global_volume,
                    len(bot_positions),
                    actions,
                )
        else:
            self._manage_ofi_pending(
                symbol,
                signal,
                tick,
                info,
                account,
                orders,
                global_volume,
                actions,
            )

        refreshed_positions = self.client.get_positions(symbol=symbol)
        refreshed_positions = [
            position
            for position in refreshed_positions
            if position.magic in self.bot_magics
        ]
        refreshed_baskets = self.baskets.baskets_for_symbol(
            self.baskets.build_baskets(refreshed_positions), symbol
        )
        refreshed_orders = [
            order
            for order in self.client.get_orders(symbol=symbol)
            if order.magic in self.bot_magics
        ]
        symbol_state["baskets"] = [
            basket.to_dict() for basket in refreshed_baskets
        ]
        symbol_state["pending_orders"] = [
            order.to_dict() for order in refreshed_orders
        ]
        symbol_state["total_volume"] = round(
            sum(basket.volume for basket in refreshed_baskets), 4
        )
        if refreshed_baskets:
            symbol_state["basket"] = refreshed_baskets[0].to_dict()
        return symbol_state

    def _run_check_ofi(self) -> dict:
        account = self.client.get_account()
        terminal = self.client.check_trading_ready()
        symbols: dict[str, dict] = {}
        errors: list[dict] = []
        for symbol in self.settings.symbols:
            try:
                self.client.ensure_symbol(symbol)
                tick = self.client.get_tick(symbol)
                info = self.client.get_symbol_info(symbol)
                book = self._order_book(symbol)
                m1_open, m1_candles = self._m1_open(symbol)
                ai_snapshot = self._ai_observe(
                    symbol, book, tick, m1_candles
                )
                signal = self.ofi.evaluate(
                    book, tick, m1_open, ai_snapshot
                )
                positions = self.client.get_positions(symbol=symbol)
                bot_positions = [
                    position
                    for position in positions
                    if position.magic in self.bot_magics
                ]
                baskets = self.baskets.build_baskets(bot_positions)
                orders = [
                    order
                    for order in self.client.get_orders(symbol=symbol)
                    if order.magic in self.bot_magics
                ]
                symbols[symbol] = {
                    "tick": {
                        "bid": tick.bid,
                        "ask": tick.ask,
                        "spread": round(tick.spread, info.digits),
                        "spread_points": round(
                            tick.spread / info.point, 1
                        ),
                    },
                    "order_book": book.to_dict(),
                    "m1_open": m1_open,
                    "candles": len(m1_candles),
                    "ofi": signal.to_dict(),
                    "ai": ai_snapshot,
                    "baskets": [basket.to_dict() for basket in baskets],
                    "pending_orders": [
                        order.to_dict() for order in orders
                    ],
                    "total_volume": round(
                        sum(basket.volume for basket in baskets), 4
                    ),
                }
            except Exception as exc:
                errors.append({"symbol": symbol, "error": str(exc)})
                symbols[symbol] = {"error": str(exc)}
        return {
            "account": account.to_dict(),
            "terminal": terminal,
            "engine": "ofi",
            "ai": self.ai.snapshot() if self.ai is not None else {},
            "symbols": symbols,
            "errors": errors,
            "dry_run": self.settings.dry_run,
            "mode": self.mode,
        }

    # ------------------------------------------------------------------
    # Symbol processing
    # ------------------------------------------------------------------
    def _process_symbol(
        self,
        symbol: str,
        account: Account,
        daily: DailyState,
        baskets: list[Basket],
        actions: list[dict],
    ) -> dict:
        signals, candles_by_tf, chart_tf, chosen = self._scan_timeframes(
            symbol
        )
        signal = chosen or signals[chart_tf]
        candles = candles_by_tf[chart_tf]
        tick = self.client.get_tick(symbol)
        info = self.client.get_symbol_info(symbol)
        symbol_baskets = self.baskets.baskets_for_symbol(baskets, symbol)
        global_volume = self.baskets.global_volume(baskets)
        free_margin = account.margin_free

        symbol_state: dict[str, Any] = {
            "price": round(tick.mid, info.digits),
            "bid": round(tick.bid, info.digits),
            "ask": round(tick.ask, info.digits),
            "spread": round(tick.spread, info.digits),
            "spread_points": round(tick.spread / info.point, 1),
            "rsi": round(signal.rsi, 2) if signal.rsi is not None else None,
            "atr": round(signal.atr, 5) if signal.atr is not None else None,
            "signal": signal.to_dict(),
            "timeframes": {
                frame: candidate.to_dict()
                for frame, candidate in signals.items()
            },
            "chart_timeframe": chart_tf,
            "basket": None,
            "baskets": [],
            "chart": [
                candle.to_dict()
                for candle in candles[-self.settings.chart_candles :]
            ],
        }

        if symbol_baskets:
            for basket in symbol_baskets:
                basket_frame = basket.timeframe or self.settings.timeframe
                basket_signal = signals.get(basket_frame) or signal
                basket_atr = basket_signal.atr
                target_tp = self._update_basket_tp(
                    symbol, basket, basket_atr, info, tick, actions
                )
                entry_price = (
                    tick.ask if basket.direction == "BUY" else tick.bid
                )
                if self.baskets.should_add(
                    basket, entry_price, basket_atr, info
                ):
                    can_add, reason, next_lot = self.baskets.can_add_level(
                        basket,
                        info,
                        tick,
                        free_margin,
                        account.leverage,
                        global_volume=global_volume,
                    )
                    if can_add:
                        result = self._place(
                            symbol,
                            basket.direction,
                            next_lot,
                            target_tp,
                            comment=(
                                f"{basket.timeframe or self.settings.timeframe} "
                                f"{basket.name}-L{basket.levels + 1}"
                            ),
                            actions=actions,
                            magic=basket.magic,
                            slot=basket.slot,
                            sl=self.baskets.basket_sl(basket),
                        )
                        if result is None or result.ok:
                            global_volume += next_lot
                            margin = self.baskets.required_margin(
                                next_lot,
                                entry_price,
                                info,
                                account.leverage,
                            )
                            free_margin -= margin * (
                                1.0 + self.settings.free_margin_buffer
                            )
                            self._rebalance_after_fill(
                                symbol, signals, basket_atr, actions
                            )
                    else:
                        record(
                            actions,
                            "grid_skip",
                            symbol=symbol,
                            basket=basket.name,
                            slot=basket.slot,
                            timeframe=basket.timeframe,
                            reason=reason,
                            levels=basket.levels,
                        )
                else:
                    record(
                        actions,
                        "hold",
                        symbol=symbol,
                        basket=basket.name,
                        slot=basket.slot,
                        timeframe=basket.timeframe,
                        direction=basket.direction,
                        levels=basket.levels,
                        tp=round(target_tp, info.digits),
                    )
        elif signal.direction:
            entry_price = (
                tick.ask if signal.direction == "BUY" else tick.bid
            )
            if not self._session_ok():
                record(
                    actions,
                    "entry_skip",
                    symbol=symbol,
                    timeframe=signal.timeframe,
                    reason="outside TRADE_HOURS_UTC",
                    hour_utc=datetime.now(timezone.utc).hour,
                )
            elif not self._spread_ok(tick, info):
                record(
                    actions,
                    "entry_skip",
                    symbol=symbol,
                    timeframe=signal.timeframe,
                    reason="spread filter",
                    spread_points=round(tick.spread / info.point, 1),
                )
            else:
                self._open_basket_burst(
                    symbol,
                    signal.direction,
                    signal,
                    tick,
                    info,
                    account,
                    daily,
                    baskets,
                    actions,
                )
        else:
            record(
                actions,
                "scan",
                symbol=symbol,
                timeframe=signal.timeframe,
                rsi=round(signal.rsi, 2) if signal.rsi is not None else None,
                reason=signal.reason,
                timeframes={
                    frame: candidate.direction
                    for frame, candidate in signals.items()
                },
            )

        refreshed_positions = self.client.get_positions(symbol=symbol)
        refreshed_positions = [
            p for p in refreshed_positions if p.magic in self.bot_magics
        ]
        refreshed_baskets = self.baskets.build_baskets(refreshed_positions)
        refreshed = self.baskets.baskets_for_symbol(
            refreshed_baskets, symbol
        )
        symbol_state["baskets"] = [b.to_dict() for b in refreshed]
        if refreshed:
            symbol_state["basket"] = refreshed[0].to_dict()
        return symbol_state

    def _open_basket_burst(
        self,
        symbol: str,
        direction: str,
        signal: Any,
        tick: Tick,
        info: SymbolInfo,
        account: Account,
        daily: DailyState,
        baskets: list[Basket],
        actions: list[dict],
    ) -> None:
        """Open an account-sized burst of independent baskets."""

        volume = self.baskets.round_volume(self.settings.base_lot, info)
        if volume > self.settings.max_total_volume + 1e-9:
            record(
                actions,
                "entry_skip",
                symbol=symbol,
                reason="base lot exceeds MAX_TOTAL_VOLUME",
            )
            return

        if (
            self.settings.max_bursts_per_day > 0
            and daily.bursts >= self.settings.max_bursts_per_day
        ):
            record(
                actions,
                "entry_skip",
                symbol=symbol,
                reason="daily burst cap reached",
                bursts=daily.bursts,
                limit=self.settings.max_bursts_per_day,
            )
            return

        max_slots = max(1, self.settings.max_baskets_per_symbol)
        global_volume = self.baskets.global_volume(baskets)
        free_margin = account.margin_free
        entry_price = tick.ask if direction == "BUY" else tick.bid
        if self.settings.entry_mode == "always":
            threshold = 50.0
        elif direction == "BUY":
            threshold = self.settings.rsi_oversold
        else:
            threshold = self.settings.rsi_overbought
        rsi = signal.rsi
        if rsi is None:
            strength = 0.75
        else:
            distance = abs(float(rsi) - threshold)
            strength = min(1.0, 0.5 + distance / 40.0)

        wanted, sizing = self.baskets.adaptive_basket_count(
            equity=account.equity,
            free_margin=free_margin,
            leverage=account.leverage,
            direction=direction,
            atr=signal.atr,
            symbol=info,
            tick=tick,
            global_volume=global_volume,
            drawdown_pct=daily.drawdown_pct,
            signal_strength=strength,
        )
        if wanted > 1 and not account.hedging:
            record(
                actions,
                "entry_skip",
                symbol=symbol,
                reason=(
                    f"{account.margin_mode_name} account merges same-symbol "
                    "positions; limiting burst to one basket"
                ),
                requested=wanted,
            )
            wanted = 1
            sizing["count"] = 1
            sizing["account_slots"] = 1
        record(
            actions,
            "basket_plan",
            symbol=symbol,
            direction=direction,
            timeframe=signal.timeframe,
            **sizing,
        )
        if wanted <= 0:
            record(
                actions,
                "entry_skip",
                symbol=symbol,
                reason="adaptive sizer found no safe basket budget",
                **sizing,
            )
            return

        opened = 0

        for slot in range(max_slots):
            if opened >= wanted:
                break
            magic = self.baskets.magic_for(symbol, slot)
            if any(b.magic == magic for b in baskets):
                continue
            can_open, reason = self.baskets.can_open_basket(
                volume,
                entry_price,
                info,
                free_margin,
                account.leverage,
                global_volume,
            )
            if not can_open:
                record(
                    actions,
                    "entry_skip",
                    symbol=symbol,
                    basket=f"B{slot + 1}",
                    slot=slot,
                    reason=reason,
                )
                if "global volume" in reason:
                    break
                continue

            target_tp = self.baskets.compute_tp(
                direction,
                entry_price,
                signal.atr,
                info,
                tick,
                slot=slot,
            )
            result = self._place(
                symbol,
                direction,
                volume,
                target_tp,
                comment=(
                    f"{signal.timeframe or self.settings.timeframe} "
                    f"B{slot + 1}-L1"
                ),
                actions=actions,
                magic=magic,
                slot=slot,
            )
            if result is not None and not result.ok:
                # A rejected order should not burn the whole burst on the same
                # broker error, but it also must not pretend the basket exists.
                break

            opened += 1
            global_volume += volume
            margin = self.baskets.required_margin(
                volume, entry_price, info, account.leverage
            )
            free_margin -= margin * (
                1.0 + self.settings.free_margin_buffer
            )

        if opened:
            daily.bursts += 1
            record(
                actions,
                "burst_opened",
                symbol=symbol,
                direction=direction,
                timeframe=signal.timeframe,
                baskets=opened,
                day_bursts=daily.bursts,
                limit=self.settings.max_bursts_per_day,
            )
            self._rebalance_after_fill(
                symbol, {signal.timeframe: signal}, signal.atr, actions
            )

    def _update_basket_tp(
        self,
        symbol: str,
        basket: Basket,
        atr: float | None,
        info: SymbolInfo,
        tick: Tick,
        actions: list[dict],
    ) -> float:
        if self.settings.flip_trail_enabled:
            # The USD profit trail owns the exit; a broker TP would cap it.
            return 0.0
        target_tp = self.baskets.basket_tp(basket, atr, info, tick)
        for position in basket.positions:
            if not self.baskets.needs_tp_update(position, target_tp, info):
                continue
            if self.settings.dry_run:
                record(
                    actions,
                    "tp_update",
                    symbol=symbol,
                    basket=basket.name,
                    slot=basket.slot,
                    ticket=position.ticket,
                    old_tp=round(position.tp, info.digits),
                    new_tp=round(target_tp, info.digits),
                    dry_run=True,
                )
                continue
            result = self.client.modify_position(
                position.ticket,
                position.sl,
                target_tp,
                symbol=symbol,
            )
            record(
                actions,
                "tp_update",
                symbol=symbol,
                basket=basket.name,
                slot=basket.slot,
                ticket=position.ticket,
                old_tp=round(position.tp, info.digits),
                new_tp=round(target_tp, info.digits),
                ok=result.ok,
                retcode=result.retcode,
            )
        return target_tp

    def _rebalance_after_fill(
        self,
        symbol: str,
        signals: dict[str, Any],
        fallback_atr: float | None,
        actions: list[dict],
    ) -> None:
        positions = self.client.get_positions(symbol=symbol)
        positions = [p for p in positions if p.magic in self.bot_magics]
        baskets = self.baskets.build_baskets(positions)
        info = self.client.get_symbol_info(symbol)
        tick = self.client.get_tick(symbol)
        for basket in self.baskets.baskets_for_symbol(baskets, symbol):
            basket_frame = basket.timeframe or self.settings.timeframe
            candidate = signals.get(basket_frame)
            atr = candidate.atr if candidate is not None else fallback_atr
            self._update_basket_tp(
                symbol, basket, atr, info, tick, actions
            )

    def _place(
        self,
        symbol: str,
        side: str,
        volume: float,
        tp: float,
        comment: str,
        actions: list[dict],
        magic: int | None = None,
        slot: int = 0,
        sl: float = 0.0,
    ) -> OrderResult | None:
        order_magic = int(
            magic if magic is not None else self.settings.magic
        )
        if self.settings.dry_run:
            record(
                actions,
                "open",
                symbol=symbol,
                side=side,
                volume=round(volume, 4),
                tp=round(tp, 5),
                sl=round(sl, 5),
                comment=comment,
                magic=order_magic,
                slot=slot,
                dry_run=True,
            )
            return None

        result = self.client.place_order(
            symbol,
            side,
            volume,
            sl=sl,
            tp=tp,
            comment=comment,
            magic=order_magic,
        )
        record(
            actions,
            "open",
            symbol=symbol,
            side=side,
            volume=round(volume, 4),
            tp=round(tp, 5),
            sl=round(sl, 5),
            comment=comment,
            magic=order_magic,
            slot=slot,
            ok=result.ok,
            retcode=result.retcode,
            order=result.order,
            fill_price=round(result.price, 5),
        )
        return result

    def _scan_timeframes(self, symbol: str):
        """Evaluate every configured timeframe for one symbol."""

        frames = self.settings.active_timeframes()
        signals: dict[str, Any] = {}
        candles_by_tf: dict[str, list] = {}
        trend_cache: dict[str, Any] = {}

        for frame in frames:
            candles = self.client.get_rates(
                symbol,
                self.settings.history_candles,
                timeframe=frame,
            )
            trend_frame = self.settings.trend_timeframe_for(frame)
            trend_candles = None
            if trend_frame:
                if trend_frame not in trend_cache:
                    trend_cache[trend_frame] = self._trend_candles(
                        symbol, trend_frame
                    )
                trend_candles = trend_cache[trend_frame]
            signals[frame] = self.strategy.evaluate(
                candles,
                trend_candles,
                timeframe=frame,
                trend_timeframe=trend_frame,
                symbol=symbol,
            )
            candles_by_tf[frame] = candles

        chosen = self._select_signal(signals)
        chart_frame = (
            self.settings.timeframe
            if self.settings.timeframe in candles_by_tf
            else frames[0]
        )
        return signals, candles_by_tf, chart_frame, chosen

    @staticmethod
    def _select_signal(signals: dict[str, Any]):
        """Pick the highest-timeframe actionable signal.

        Ties inside one timeframe go to the more stretched RSI.  A symbol only
        opens one burst at a time, so this is the arbitration rule.
        """

        actionable = [
            candidate
            for candidate in signals.values()
            if candidate.direction
        ]
        if not actionable:
            return None
        return max(
            actionable,
            key=lambda candidate: (
                TIMEFRAME_MINUTES.get(candidate.timeframe, 0),
                abs(
                    (candidate.rsi if candidate.rsi is not None else 50.0)
                    - 50.0
                ),
            ),
        )

    def _trend_candles(self, symbol: str, timeframe: str):
        trend = (timeframe or "").strip().upper()
        if not trend or trend in {"AUTO", "OFF", "NONE"}:
            return None
        count = max(
            self.settings.history_candles,
            self.settings.trend_ema_period * 4,
        )
        return self.client.get_rates(
            symbol,
            count,
            timeframe=trend,
        )

    def _session_ok(self) -> bool:
        window = self.settings.trade_hours_utc
        if not window:
            return True
        start_text, end_text = window.split("-")
        start_hour = int(start_text)
        end_hour = int(end_text)
        hour = datetime.now(timezone.utc).hour
        if start_hour == end_hour or (start_hour == 0 and end_hour == 24):
            return True
        if start_hour < end_hour:
            return start_hour <= hour < end_hour
        return hour >= start_hour or hour < end_hour

    def _spread_ok(self, tick: Tick, info: SymbolInfo) -> bool:
        if self.settings.max_spread_points <= 0:
            return True
        spread_points = tick.spread / info.point
        return spread_points <= self.settings.max_spread_points

    # ------------------------------------------------------------------
    # Circuit breaker and state
    # ------------------------------------------------------------------
    def _cancel_bot_orders(self, actions: list[dict]) -> None:
        if not hasattr(self.client, "get_orders"):
            return
        orders = [
            order
            for order in self.client.get_orders()
            if order.magic in self.bot_magics
        ]
        for order in orders:
            self._cancel_order(order, actions, "flatten")

    def _flatten_if_needed(
        self, actions: list[dict], scope: str | None = None
    ) -> None:
        self._cancel_bot_orders(actions)
        positions = self.client.get_positions()
        scope = scope or self.settings.breaker_close_scope
        if scope == "bot":
            positions = [
                p for p in positions if p.magic in self.bot_magics
            ]
        if not positions:
            return
        if self.settings.dry_run:
            record(
                actions,
                "close_all",
                scope=scope,
                count=len(positions),
                dry_run=True,
            )
            return
        results = self.client.close_all(
            scope=scope,
            magic=self.settings.magic,
            magics=self.bot_magics,
        )
        for position, result in results:
            record(
                actions,
                "close_all",
                scope=scope,
                ticket=position.ticket,
                symbol=position.symbol,
                volume=round(position.volume, 4),
                ok=result.ok,
                retcode=result.retcode,
            )

    def _finish(
        self,
        state: dict,
        account: Account,
        daily: DailyState,
        actions: list[dict],
        started: float,
        started_at: str,
        status: str = "ok",
        errors: list[str] | None = None,
    ) -> dict:
        positions = self.client.get_positions()
        bot_positions = [
            p for p in positions if p.magic in self.bot_magics
        ]
        managed_positions = bot_positions
        if self.engine_name == "flip" and self.settings.flip_adopt_external:
            # Manual trades are reported so they are visible, but they are
            # never managed: no stop, no trail, no close.
            managed_positions = self._flip_managed_positions(positions)
        baskets = self.baskets.build_baskets(
            managed_positions, known_magics=self.bot_magics
        )
        state["mode"] = self.mode
        state["engine"] = self.engine_name
        state["account"] = account.to_dict()
        state["daily"] = daily.to_dict()
        state["baskets"] = [basket.to_dict() for basket in baskets]
        state["total_volume"] = round(
            sum(
                p.volume for p in positions
                if p.magic in self.bot_magics
            ),
            4,
        )
        ai_snapshot = self.ai.snapshot() if self.ai is not None else {}
        prior_ai = state.get("ai")
        prior_backup = state.get("ai_backup")
        best_ai = (
            prior_backup
            if _ai_memory_key(prior_backup) > _ai_memory_key(prior_ai)
            else prior_ai
        )
        if (
            self.ai is not None
            and _ai_memory_key(ai_snapshot) >= _ai_memory_key(best_ai)
        ):
            ai_snapshot = dict(ai_snapshot)
            ai_snapshot["saved_at"] = utc_now_iso()
            state["ai"] = ai_snapshot
            state["ai_backup"] = ai_snapshot
        else:
            state["ai"] = best_ai or {}
            if best_ai:
                state["ai_backup"] = best_ai
        state["growth"] = self.growth.snapshot(account.balance)
        state["swing"] = dict(self._swing_state)
        state["trade_journal"] = list(self._trade_journal)[-200:]
        state["last_balance"] = round(float(account.balance), 2)
        pending = []
        if hasattr(self.client, "get_orders"):
            try:
                pending = [
                    order.to_dict()
                    for order in self.client.get_orders()
                    if order.magic in self.bot_magics
                ]
            except Exception:
                pending = []
        state["pending_orders"] = pending
        state["actions"] = (
            (state.get("actions") or [])[-99:] + actions[-99:]
        )[-100:]
        state["config"] = self.settings.public_snapshot()
        state["last_run"] = {
            "status": status,
            "kind": "trade",
            "error": None,
            "errors": errors or [],
            "started_at": started_at,
            "finished_at": utc_now_iso(),
            "duration_ms": int((time.monotonic() - started) * 1000),
            "actions": len(actions),
        }
        self.store.append_history(state)
        self.store.save(state)
        self.logger.info(
            "Run %s: equity=%.2f balance=%.2f drawdown=%.2f%% baskets=%s "
            "actions=%s",
            status,
            account.equity,
            account.balance,
            daily.drawdown_pct,
            len(baskets),
            len(actions),
        )
        return state


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ultimate Flipper — MT5 martingale basket bot"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--once",
        action="store_true",
        help="connect, scan, trade once, write state.json and exit",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="connect and print account, signal and basket diagnostics",
    )
    mode.add_argument(
        "--flatten",
        action="store_true",
        help="close every position, reset the daily breaker and exit",
    )
    mode.add_argument(
        "--simulate",
        action="store_true",
        help="run the deterministic local simulator",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=40,
        help="simulator steps (default: 40)",
    )
    parser.add_argument(
        "--max-seconds",
        type=int,
        default=0,
        help="stop the continuous loop after N seconds (0 = run forever)",
    )
    parser.add_argument(
        "--handoff-seconds",
        type=int,
        default=int(os.environ.get("FLIP_HANDOFF_SECONDS", "600")),
        help=(
            "dispatch the next block this many seconds before the current "
            "one expires (0 disables the handoff)"
        ),
    )
    parser.add_argument(
        "--no-handoff",
        action="store_true",
        help="never dispatch a successor block",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="override DRY_RUN=false for this process",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="override DRY_RUN=true for this process",
    )
    parser.add_argument("--symbols", help="comma-separated symbols")
    parser.add_argument(
        "--engine",
        choices=("ofi", "legacy"),
        help="override ENGINE for this process",
    )
    parser.add_argument("--state", help="state JSON path")
    parser.add_argument("--log", help="log file path")
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the resulting state as JSON",
    )
    return parser


def settings_for_args(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    overrides: dict[str, Any] = {}
    if args.live:
        overrides["dry_run"] = False
    if args.dry_run:
        overrides["dry_run"] = True
    if args.symbols:
        overrides["symbols"] = parse_symbols(args.symbols)
    if args.engine:
        overrides["engine"] = args.engine
    if args.state:
        overrides["state_file"] = args.state
    if args.log:
        overrides["log_file"] = args.log
    if args.simulate:
        overrides["dry_run"] = False
        if not args.state:
            overrides["state_file"] = "state.sim.json"
        if not args.log:
            overrides["log_file"] = "logs/sim.log"
    return settings.with_overrides(**overrides)


def print_state_summary(state: dict) -> None:
    account = state.get("account") or {}
    daily = state.get("daily") or {}
    baskets = state.get("baskets") or []
    last_run = state.get("last_run") or {}
    print(
        json.dumps(
            {
                "status": last_run.get("status"),
                "mode": state.get("mode"),
                "equity": account.get("equity"),
                "balance": account.get("balance"),
                "drawdown_pct": daily.get("drawdown_pct"),
                "halted": daily.get("halted"),
                "baskets": baskets,
                "actions": state.get("actions", [])[-10:],
                "error": last_run.get("error"),
            },
            indent=2,
            default=str,
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = settings_for_args(args)

    try:
        settings.validate(require_credentials=not args.simulate)
    except ValueError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    logger = build_logger(settings)
    store = StateStore(settings.state_file)

    if args.flatten:
        client = MT5Client(settings, logger)
        try:
            client.connect(require_trading=True)
            account = client.get_account()
            cancelled = []
            if hasattr(client, "get_orders"):
                for order in client.get_orders():
                    result = client.cancel_order(order.ticket)
                    cancelled.append(
                        {
                            "ticket": order.ticket,
                            "symbol": order.symbol,
                            "ok": result.ok,
                            "retcode": result.retcode,
                        }
                    )
            results = client.close_all(scope="all")
            closed = [
                {
                    "ticket": position.ticket,
                    "symbol": position.symbol,
                    "volume": round(position.volume, 4),
                    "ok": result.ok,
                    "retcode": result.retcode,
                }
                for position, result in results
            ]
            account = client.get_account()
            state = store.load()
            # Realised balance, not equity: floating P/L disappears the moment
            # the positions close and would otherwise fake a drawdown.
            equity = float(account.balance)
            state["daily"] = {
                "date": datetime.now(timezone.utc).date().isoformat(),
                "start_equity": equity,
                "peak_equity": equity,
                "drawdown_pct": 0.0,
                "halted": False,
                "halt_reason": "",
                "halt_time": None,
                "bursts": 0,
            }
            state["baskets"] = []
            state["actions"] = [
                {
                    "time": utc_now_iso(),
                    "action": "manual_flatten",
                    "count": len(closed),
                    "cancelled": len(cancelled),
                    "equity": round(equity, 2),
                }
            ]
            state["updated_at"] = utc_now_iso()
            store.save(state)
            print(
                json.dumps(
                    {
                        "closed": closed,
                        "cancelled": cancelled,
                        "equity": equity,
                    },
                    indent=2,
                )
            )
            return 0
        except Exception as exc:
            message = redact(str(exc), [settings.mt5_password])
            logger.error("flatten failed: %s", message)
            print(f"flatten failed: {message}", file=sys.stderr)
            return 1
        finally:
            client.shutdown()

    if args.check:
        client = MT5Client(settings, logger)
        bot = FlipperBot(settings, client, store, logger, mode="check")
        started = time.monotonic()
        started_at = utc_now_iso()
        try:
            report = bot.run_check()
        except Exception as exc:
            message = redact(str(exc), [settings.mt5_password])
            logger.error("check failed: %s", message)
            save_check_state(
                store, settings, None, message, started, started_at
            )
            print(f"check failed: {message}", file=sys.stderr)
            return 1
        finally:
            bot.shutdown()
        save_check_state(
            store, settings, report, None, started, started_at
        )
        print(json.dumps(report, indent=2, default=str))
        return 0

    if args.simulate:
        simulator = SimulatedMT5Client(settings, logger)
        bot = FlipperBot(settings, simulator, store, logger, mode="simulate")
        initial_balance = simulator.balance
        for step in range(1, max(1, args.steps) + 1):
            try:
                state = bot.run_once()
            except Exception as exc:
                logger.exception("Simulation step %s failed: %s", step, exc)
                bot.shutdown()
                return 1
            account = state.get("account") or {}
            baskets = state.get("baskets") or []
            logger.info(
                "sim step=%s index=%s equity=%s balance=%s baskets=%s",
                step,
                simulator.index,
                account.get("equity"),
                account.get("balance"),
                len(baskets),
            )
            simulator.advance()
        bot.shutdown()
        final = store.load()
        print_state_summary(final)
        final_account = final.get("account") or {}
        realized = float(final_account.get("balance", initial_balance)) - initial_balance
        print(f"\nsimulated realized P/L: {realized:.2f}")
        return 0

    client = MT5Client(settings, logger)
    # Resolve canonical names (US100, XAUUSD) to this broker's own strings
    # before building the strategy so orders and state keys agree.
    try:
        client.connect(require_trading=not settings.dry_run)
        resolved = client.resolve_symbols(settings.symbols)
        if resolved != settings.symbols:
            settings = replace(settings, symbols=resolved)
            client.settings = settings
    except MT5Error as exc:
        logger.warning("Pre-connect symbol resolution failed: %s", exc)
    bot = FlipperBot(
        settings,
        client,
        store,
        logger,
        mode="dry_run" if settings.dry_run else "live",
    )

    if args.once:
        try:
            state = bot.run_once()
        except MT5Error as exc:
            logger.error("run failed: %s", exc)
            return 1
        except Exception as exc:
            logger.exception("run failed: %s", exc)
            return 1
        bot.shutdown()
        if args.json:
            print(json.dumps(state, indent=2, default=str))
        else:
            print_state_summary(state)
        return 0

    deadline = (
        time.monotonic() + args.max_seconds
        if args.max_seconds and args.max_seconds > 0
        else None
    )
    handoff_enabled = (
        deadline is not None
        and not args.no_handoff
        and args.handoff_seconds > 0
        and args.max_seconds > args.handoff_seconds + 60
    )
    handoff_sent = False
    handoff_attempts = 0
    next_handoff_at = 0.0
    logger.info(
        "Starting loop: interval=%ss max_seconds=%s dry_run=%s symbols=%s "
        "handoff=%s",
        settings.loop_interval,
        args.max_seconds or "unlimited",
        settings.dry_run,
        ",".join(settings.symbols),
        f"{args.handoff_seconds}s" if handoff_enabled else "off",
    )
    try:
        while True:
            try:
                state = bot.run_once(keep_connected=True)
                print_state_summary(state)
                if (state.get("last_run") or {}).get("status") == "target":
                    logger.info("Profit target reached; stopping stream")
                    break
            except Exception as exc:
                logger.exception("Loop iteration failed: %s", exc)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.info(
                        "Continuous run duration reached; stopping cleanly"
                    )
                    break
                if handoff_enabled and handoff_due(
                    remaining,
                    float(args.handoff_seconds),
                    handoff_attempts,
                    handoff_sent,
                    time.monotonic(),
                    next_handoff_at,
                ):
                    handoff_attempts += 1
                    next_handoff_at = time.monotonic() + 60.0
                    handoff_sent = dispatch_successor(
                        logger,
                        dry_run=settings.dry_run,
                        max_seconds=args.max_seconds,
                        profile=str(
                            getattr(settings, "flip_profile", "") or ""
                        ),
                        symbols=",".join(settings.symbols),
                    )
                    if handoff_sent:
                        logger.info(
                            "Successor dispatched with %.0fs left; this "
                            "block will be replaced",
                            remaining,
                        )
            time.sleep(max(1, settings.loop_interval))
    except KeyboardInterrupt:
        logger.info("Stopped by user")
        return 0
    finally:
        try:
            bot.client.shutdown()
        except Exception:
            pass
        bot.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
