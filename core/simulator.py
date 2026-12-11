"""Deterministic MT5 simulator used for local verification and tests.

It implements the same public surface as :class:`core.mt5_client.MT5Client`
so the bot can run end-to-end on a machine without Windows or a terminal.
"""

from __future__ import annotations

import logging
import random
from dataclasses import replace

from config import Settings
from core.models import (
    Account,
    BookLevel,
    Candle,
    Order,
    OrderBook,
    OrderResult,
    Position,
    SymbolInfo,
    Tick,
)


class SimulatedMT5Client:
    def __init__(
        self,
        settings: Settings,
        logger: logging.Logger | None = None,
        seed: int = 7,
        start_index: int = 211,
        starting_balance: float = 10_000.0,
    ):
        self.settings = settings
        self.logger = logger or logging.getLogger("flipper.sim")
        self.symbol = settings.symbols[0] if settings.symbols else "BITCOIN"
        self.candles = self._build_series(seed)
        self.index = max(1, min(start_index, len(self.candles) - 1))
        self.balance = float(starting_balance)
        self.positions: list[Position] = []
        self.orders: list[Order] = []
        self.next_ticket = 10_001
        self.next_order_ticket = 20_001
        self.connected = False
        self.spread_price = 2.0
        self.point = 0.01
        self.digits = 2
        self.leverage = 100
        self.contract_size = 1.0
        self.margin_mode = 2
        # Positive bias means more resting bids than asks, so OFI > 0.
        self.book_bias = 0.0
        self.book_depth = 5
        self.book_size = 50.0

    # ------------------------------------------------------------------
    # Market series
    # ------------------------------------------------------------------
    def _build_series(self, seed: int) -> list[Candle]:
        rng = random.Random(seed)
        price = 90_000.0
        timestamp = 1_700_000_000
        candles: list[Candle] = []

        def add(open_price: float, close_price: float) -> None:
            nonlocal timestamp
            high = max(open_price, close_price) + rng.uniform(3.0, 14.0)
            low = min(open_price, close_price) - rng.uniform(3.0, 14.0)
            candles.append(
                Candle(
                    time=timestamp,
                    open=round(open_price, 2),
                    high=round(high, 2),
                    low=round(low, 2),
                    close=round(close_price, 2),
                    tick_volume=rng.randint(80, 400),
                    spread=200,
                )
            )
            timestamp += 900

        for _ in range(200):
            open_price = price
            price = open_price + rng.uniform(-18.0, 18.0)
            add(open_price, price)

        # Strong decline: the 12th candle is the first live bar.
        for _ in range(20):
            open_price = price
            price = open_price - 120.0 - rng.uniform(0.0, 25.0)
            add(open_price, price)

        # Recovery that retraces the basket and trips the take profit.
        for _ in range(30):
            open_price = price
            price = open_price + 110.0 + rng.uniform(0.0, 22.0)
            add(open_price, price)

        return candles

    def advance(self) -> int:
        if self.index < len(self.candles) - 1:
            self.index += 1
        self._check_exits()
        self._check_pending()
        return self.index

    def _check_pending(self) -> None:
        for order in list(self.orders):
            tick = self.get_tick(order.symbol)
            triggered = (
                order.side == "BUY" and tick.ask >= order.price_open
            ) or (
                order.side == "SELL" and tick.bid <= order.price_open
            )
            if not triggered:
                continue
            self.orders = [item for item in self.orders if item.ticket != order.ticket]
            price = order.price_open
            position = Position(
                ticket=self.next_ticket,
                symbol=order.symbol,
                side=order.side,
                volume=order.volume,
                price_open=price,
                price_current=price,
                sl=order.sl,
                tp=order.tp,
                profit=0.0,
                magic=order.magic,
                comment=order.comment,
                time=self.candles[self.index].time,
            )
            self.next_ticket += 1
            self.positions.append(position)
            self.logger.info(
                "Simulated pending trigger %s %s %.4f @ %.2f ticket=%s",
                order.side,
                order.symbol,
                order.volume,
                price,
                position.ticket,
            )

    def _check_exits(self) -> None:
        for position in list(self.positions):
            tick = self.get_tick(position.symbol)
            if position.side == "BUY":
                if position.tp > 0 and tick.bid >= position.tp:
                    self._close_at(position, position.tp, "tp")
                elif position.sl > 0 and tick.bid <= position.sl:
                    self._close_at(position, position.sl, "sl")
            else:
                if position.tp > 0 and tick.ask <= position.tp:
                    self._close_at(position, position.tp, "tp")
                elif position.sl > 0 and tick.ask >= position.sl:
                    self._close_at(position, position.sl, "sl")

    def _close_at(
        self,
        position: Position,
        price: float,
        reason: str,
        volume: float | None = None,
    ) -> float:
        amount = float(position.volume if volume is None else volume)
        amount = min(max(amount, 0.0), float(position.volume))
        if amount <= 0:
            return 0.0
        if position.side == "BUY":
            pnl = (price - position.price_open) * amount * self.contract_size
        else:
            pnl = (position.price_open - price) * amount * self.contract_size
        self.balance += pnl
        if amount >= position.volume - 1e-9:
            self.positions = [
                p for p in self.positions if p.ticket != position.ticket
            ]
        else:
            for index, item in enumerate(self.positions):
                if item.ticket == position.ticket:
                    self.positions[index] = replace(
                        item, volume=round(item.volume - amount, 4)
                    )
                    break
        self.logger.info(
            "Simulated close %s %s %.4f @ %.2f (%s) pnl=%.2f",
            position.side,
            position.symbol,
            amount,
            price,
            reason,
            pnl,
        )
        return amount

    # ------------------------------------------------------------------
    # Client surface
    # ------------------------------------------------------------------
    def connect(self, require_trading: bool = True) -> Account:
        self.connected = True
        return self.get_account()

    def terminal_info(self) -> dict:
        return {
            "connected": self.connected,
            "trade_allowed": True,
            "tradeapi_disabled": False,
            "build": 0,
            "path": "simulator",
            "data_path": "simulator",
        }

    def check_trading_ready(self) -> dict:
        return {
            "connected": self.connected,
            "trade_allowed": True,
            "tradeapi_disabled": False,
            "build": 0,
            "path": "simulator",
            "data_path": "simulator",
        }

    def try_enable_autotrading(self) -> bool:
        return True

    def ensure_symbol(self, symbol: str) -> None:
        return None

    def get_rates(
        self,
        symbol: str,
        count: int | None = None,
        timeframe: str | None = None,
    ) -> list[Candle]:
        count = count or self.settings.history_candles
        return list(self.candles[: self.index + 1][-count:])

    def get_tick(self, symbol: str) -> Tick:
        candle = self.candles[self.index]
        mid = candle.close
        half = self.spread_price / 2.0
        return Tick(
            time=candle.time,
            bid=round(mid - half, self.digits),
            ask=round(mid + half, self.digits),
            last=mid,
            volume=float(candle.tick_volume),
        )

    def get_order_book(
        self, symbol: str, depth: int | None = None
    ) -> OrderBook:
        depth = max(1, int(depth or self.book_depth))
        tick = self.get_tick(symbol)
        bias = max(-0.95, min(0.95, float(self.book_bias)))
        base = max(1.0, float(self.book_size))
        bid_size = base * (1.0 + bias)
        ask_size = base * (1.0 - bias)
        bids = tuple(
            BookLevel(
                price=round(tick.bid - index * self.point, self.digits),
                volume=round(bid_size / (index + 1), 4),
            )
            for index in range(depth)
        )
        asks = tuple(
            BookLevel(
                price=round(tick.ask + index * self.point, self.digits),
                volume=round(ask_size / (index + 1), 4),
            )
            for index in range(depth)
        )
        return OrderBook(
            symbol=symbol,
            time=tick.time,
            bids=bids,
            asks=asks,
        )

    def get_symbol_info(self, symbol: str) -> SymbolInfo:
        return SymbolInfo(
            name=symbol,
            point=self.point,
            digits=self.digits,
            volume_min=0.01,
            volume_max=10.0,
            volume_step=0.01,
            trade_tick_value=0.01,
            trade_tick_size=0.01,
            contract_size=self.contract_size,
            spread=200,
            margin_initial=0.0,
            currency_profit="USD",
        )

    def get_account(self) -> Account:
        equity = self.balance
        floating = 0.0
        margin = 0.0
        for position in self.positions:
            tick = self.get_tick(position.symbol)
            if position.side == "BUY":
                floating += (tick.bid - position.price_open) * position.volume
            else:
                floating += (position.price_open - tick.ask) * position.volume
            margin += (position.volume * tick.mid) / self.leverage
        equity += floating
        return Account(
            login=999_999,
            server="Simulator",
            balance=round(self.balance, 2),
            equity=round(equity, 2),
            margin=round(margin, 2),
            margin_free=round(equity - margin, 2),
            margin_level=round((equity / margin) * 100.0, 2) if margin else 0.0,
            profit=round(floating, 2),
            currency="USD",
            leverage=self.leverage,
            margin_mode=self.margin_mode,
            company="Ultimate Flipper",
            name="Simulator",
        )

    def get_positions(
        self, symbol: str | None = None, magic: int | None = None
    ) -> list[Position]:
        positions = [self._mark(position) for position in self.positions]
        if symbol:
            positions = [p for p in positions if p.symbol == symbol]
        if magic is not None:
            positions = [p for p in positions if p.magic == magic]
        return positions

    def _mark(self, position: Position) -> Position:
        tick = self.get_tick(position.symbol)
        current = tick.bid if position.side == "BUY" else tick.ask
        if position.side == "BUY":
            profit = (current - position.price_open) * position.volume
        else:
            profit = (position.price_open - current) * position.volume
        return replace(
            position,
            price_current=round(current, 5),
            profit=round(profit, 2),
        )

    def find_position(self, ticket: int) -> Position | None:
        for position in self.get_positions():
            if position.ticket == ticket:
                return position
        return None

    def place_order(
        self,
        symbol: str,
        side: str,
        volume: float,
        sl: float = 0.0,
        tp: float = 0.0,
        comment: str = "flipper",
        magic: int | None = None,
    ) -> OrderResult:
        side = side.upper()
        tick = self.get_tick(symbol)
        price = tick.ask if side == "BUY" else tick.bid
        ticket = self.next_ticket
        self.next_ticket += 1
        position = Position(
            ticket=ticket,
            symbol=symbol,
            side=side,
            volume=float(volume),
            price_open=price,
            price_current=price,
            sl=sl,
            tp=tp,
            profit=0.0,
            magic=int(magic if magic is not None else self.settings.magic),
            comment=comment,
            time=self.candles[self.index].time,
        )
        self.positions.append(position)
        self.logger.info(
            "Simulated fill %s %s %.4f @ %.2f ticket=%s tp=%.2f",
            side,
            symbol,
            volume,
            price,
            ticket,
            tp,
        )
        return OrderResult(
            ok=True,
            retcode=10009,
            order=ticket,
            deal=ticket,
            volume=volume,
            price=price,
            comment="simulated",
        )

    def get_orders(
        self, symbol: str | None = None, magic: int | None = None
    ) -> list[Order]:
        orders = list(self.orders)
        if symbol:
            orders = [order for order in orders if order.symbol == symbol]
        if magic is not None:
            orders = [order for order in orders if order.magic == magic]
        return orders

    def place_pending_stop(
        self,
        symbol: str,
        side: str,
        volume: float,
        price: float,
        sl: float = 0.0,
        tp: float = 0.0,
        comment: str = "ofi",
        magic: int | None = None,
    ) -> OrderResult:
        side = side.upper()
        if side not in {"BUY", "SELL"}:
            raise ValueError(f"Invalid side: {side}")
        ticket = self.next_order_ticket
        self.next_order_ticket += 1
        order = Order(
            ticket=ticket,
            symbol=symbol,
            side=side,
            volume=float(volume),
            price_open=float(price),
            sl=float(sl),
            tp=float(tp),
            magic=int(magic if magic is not None else self.settings.magic),
            comment=comment,
            time=self.candles[self.index].time,
            type_name="BUY_STOP" if side == "BUY" else "SELL_STOP",
        )
        self.orders.append(order)
        self.logger.info(
            "Simulated pending %s %s %.4f @ %.2f ticket=%s",
            side,
            symbol,
            volume,
            price,
            ticket,
        )
        return OrderResult(
            ok=True,
            retcode=10009,
            order=ticket,
            volume=volume,
            price=price,
            comment="simulated pending",
        )

    def modify_pending_order(
        self,
        ticket: int,
        price: float,
        sl: float = 0.0,
        tp: float = 0.0,
        symbol: str | None = None,
    ) -> OrderResult:
        for index, order in enumerate(self.orders):
            if order.ticket == int(ticket):
                self.orders[index] = replace(
                    order, price_open=float(price), sl=sl, tp=tp
                )
                return OrderResult(
                    ok=True,
                    retcode=10009,
                    order=ticket,
                    comment="simulated pending modify",
                )
        return OrderResult(ok=False, comment=f"order {ticket} not found")

    def cancel_order(self, ticket: int) -> OrderResult:
        before = len(self.orders)
        self.orders = [
            order for order in self.orders if order.ticket != int(ticket)
        ]
        ok = len(self.orders) < before
        return OrderResult(
            ok=ok,
            retcode=10009 if ok else None,
            order=int(ticket),
            comment="simulated cancel" if ok else f"order {ticket} not found",
        )

    def modify_position(
        self,
        ticket: int,
        sl: float = 0.0,
        tp: float = 0.0,
        symbol: str | None = None,
    ) -> OrderResult:
        for index, position in enumerate(self.positions):
            if position.ticket == ticket:
                self.positions[index] = replace(position, sl=sl, tp=tp)
                return OrderResult(
                    ok=True,
                    retcode=10009,
                    order=ticket,
                    comment="simulated modify",
                )
        return OrderResult(ok=False, comment=f"position {ticket} not found")

    def close_position(
        self,
        position: Position | int,
        comment: str = "flipper close",
        volume: float | None = None,
    ) -> OrderResult:
        if isinstance(position, int):
            found = self.find_position(position)
            if found is None:
                return OrderResult(ok=False, comment=f"position {position} not found")
            position = found
        tick = self.get_tick(position.symbol)
        price = tick.bid if position.side == "BUY" else tick.ask
        amount = self._close_at(position, price, "manual", volume)
        if amount <= 0:
            return OrderResult(ok=False, comment="nothing to close")
        return OrderResult(
            ok=True,
            retcode=10009,
            order=position.ticket,
            volume=amount,
            price=price,
            comment="simulated close",
        )

    def close_all(
        self,
        scope: str = "bot",
        magic: int | None = None,
        magics: set[int] | None = None,
    ) -> list[tuple[Position, OrderResult]]:
        targets = list(self.positions)
        if scope == "bot":
            if magics is not None:
                targets = [p for p in targets if p.magic in magics]
            else:
                magic = magic if magic is not None else self.settings.magic
                targets = [p for p in targets if p.magic == magic]
        results: list[tuple[Position, OrderResult]] = []
        for position in targets:
            results.append((position, self.close_position(position)))
        return results

    def shutdown(self) -> None:
        self.connected = False

    def __enter__(self) -> "SimulatedMT5Client":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown()
