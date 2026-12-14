"""Place one manual ('sniper') order through the same MT5 connection the bot uses.

Reads everything from the environment so the workflow can drive it:

    SNIPER_SYMBOL   canonical or broker symbol (NAS100 -> US100Cash on XM)
    SNIPER_SIDE     BUY | SELL
    SNIPER_TYPE     limit | stop | market
    SNIPER_ENTRY    price for limit/stop (ignored for market)
    SNIPER_SL       stop loss price
    SNIPER_TP       take profit price
    SNIPER_VOLUME   lots (default 0.1)
    SNIPER_DRY      true -> validate and print only, never send
    SNIPER_COMMENT  order comment (default SNIPER)

Prints the resolved broker symbol, tick, lot risk, margin and the raw MT5
retcode so the run log is the audit trail.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Settings
from core.mt5_client import MT5Client


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def main() -> int:
    settings = Settings.from_env()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logger = logging.getLogger("sniper")

    symbol_in = _env("SNIPER_SYMBOL")
    side = _env("SNIPER_SIDE").upper()
    kind = _env("SNIPER_TYPE", "limit").lower()
    entry = float(_env("SNIPER_ENTRY", "0") or 0)
    sl = float(_env("SNIPER_SL", "0") or 0)
    tp = float(_env("SNIPER_TP", "0") or 0)
    volume = float(_env("SNIPER_VOLUME", "0.1") or 0.1)
    dry = _env("SNIPER_DRY", "true").lower() in {"1", "true", "yes", "on"}
    comment = _env("SNIPER_COMMENT", "SNIPER")

    if not symbol_in or side not in {"BUY", "SELL"}:
        print("sniper: SNIPER_SYMBOL and SNIPER_SIDE are required", flush=True)
        return 2

    client = MT5Client(settings, logger)
    try:
        client.connect(require_trading=True)
        mt5 = client.mt5

        resolved = client.resolve_symbols((symbol_in,))
        symbol = resolved[0] if resolved else symbol_in
        mt5.symbol_select(symbol, True)
        info = mt5.symbol_info(symbol)
        tick = mt5.symbol_info_tick(symbol)
        if info is None or tick is None:
            print(f"sniper: no symbol_info/tick for {symbol}", flush=True)
            return 3

        point = float(info.point)
        digits = int(info.digits)
        bid = float(tick.bid)
        ask = float(tick.ask)
        account = mt5.account_info()
        print(
            "sniper: symbol_in=%s resolved=%s digits=%d bid=%s ask=%s "
            "vol_min=%s vol_step=%s contract=%s tick_value=%s"
            % (
                symbol_in,
                symbol,
                digits,
                bid,
                ask,
                info.volume_min,
                info.volume_step,
                info.trade_contract_size,
                info.trade_tick_value,
            ),
            flush=True,
        )
        if account is not None:
            print(
                "sniper: balance=%s equity=%s free_margin=%s"
                % (account.balance, account.equity, account.margin_free),
                flush=True,
            )

        if kind == "market":
            price = ask if side == "BUY" else bid
        else:
            price = entry
        risk_points = abs(price - sl) / point if sl else 0.0
        reward_points = abs(tp - price) / point if tp else 0.0
        value_per_point = float(info.trade_tick_value) * (volume / max(float(info.trade_tick_size) / point, 1e-9))
        risk_usd = risk_points * value_per_point
        reward_usd = reward_points * value_per_point
        margin = mt5.order_calc_margin(
            mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL,
            symbol,
            volume,
            price,
        )
        print(
            "sniper: plan side=%s type=%s price=%.*f sl=%.*f tp=%.*f vol=%s "
            "risk_pts=%.1f risk_usd=%.2f reward_pts=%.1f reward_usd=%.2f margin=%s"
            % (
                side, kind, digits, price, digits, sl, digits, tp, volume,
                risk_points, risk_usd, reward_points, reward_usd, margin,
            ),
            flush=True,
        )

        if dry:
            print("sniper: DRY RUN — nothing sent", flush=True)
            return 0

        order_type = {
            ("BUY", "limit"): mt5.ORDER_TYPE_BUY_LIMIT,
            ("SELL", "limit"): mt5.ORDER_TYPE_SELL_LIMIT,
            ("BUY", "stop"): mt5.ORDER_TYPE_BUY_STOP,
            ("SELL", "stop"): mt5.ORDER_TYPE_SELL_STOP,
            ("BUY", "market"): mt5.ORDER_TYPE_BUY,
            ("SELL", "market"): mt5.ORDER_TYPE_SELL,
        }[(side, kind)]

        action = mt5.TRADE_ACTION_DEAL if kind == "market" else mt5.TRADE_ACTION_PENDING
        request = {
            "action": action,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 30,
            "magic": 20261205,
            "comment": comment,
        }
        if kind == "market":
            request["type_time"] = mt5.ORDER_TIME_GTC
            request["type_filling"] = mt5.ORDER_FILLING_IOC
        else:
            request["type_time"] = mt5.ORDER_TIME_GTC
            request["type_filling"] = mt5.ORDER_FILLING_RETURN

        result = mt5.order_send(request)
        if result is None:
            print(f"sniper: order_send returned None err={mt5.last_error()}", flush=True)
            return 4
        print(
            "sniper: retcode=%s (%s) order=%s deal=%s volume=%s price=%s comment=%s"
            % (
                result.retcode,
                getattr(result, "comment", ""),
                getattr(result, "order", None),
                getattr(result, "deal", None),
                getattr(result, "volume", None),
                getattr(result, "price", None),
                getattr(result, "request", {}).get("comment", "") if isinstance(getattr(result, "request", None), dict) else "",
            ),
            flush=True,
        )
        ok_codes = {mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_PLACED}
        try:
            orders = mt5.orders_get(symbol=symbol) or []
            for order in orders:
                print(
                    "sniper: open_order ticket=%s type=%s price=%s sl=%s tp=%s vol=%s comment=%s"
                    % (
                        getattr(order, "ticket", None),
                        getattr(order, "type", None),
                        getattr(order, "price_open", None),
                        getattr(order, "sl", None),
                        getattr(order, "tp", None),
                        getattr(order, "volume_current", None),
                        getattr(order, "comment", ""),
                    ),
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"sniper: orders_get failed: {exc}", flush=True)
        return 0 if result.retcode in ok_codes else 5
    finally:
        try:
            client.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
