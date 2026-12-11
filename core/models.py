"""Small, dependency-free data models shared by the bot, simulator and tests."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return obj[key]
    except (KeyError, TypeError, IndexError):
        pass
    return getattr(obj, key, default)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _i(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Candle:
    time: int
    open: float
    high: float
    low: float
    close: float
    tick_volume: int = 0
    spread: int = 0
    real_volume: int = 0

    @classmethod
    def from_row(cls, row: Any) -> "Candle":
        return cls(
            time=_i(_get(row, "time")),
            open=_f(_get(row, "open")),
            high=_f(_get(row, "high")),
            low=_f(_get(row, "low")),
            close=_f(_get(row, "close")),
            tick_volume=_i(_get(row, "tick_volume")),
            spread=_i(_get(row, "spread")),
            real_volume=_i(_get(row, "real_volume")),
        )

    def to_dict(self) -> dict:
        return {
            "time": self.time,
            "open": round(self.open, 5),
            "high": round(self.high, 5),
            "low": round(self.low, 5),
            "close": round(self.close, 5),
        }


@dataclass(frozen=True)
class Account:
    login: int = 0
    server: str = ""
    balance: float = 0.0
    equity: float = 0.0
    margin: float = 0.0
    margin_free: float = 0.0
    margin_level: float = 0.0
    profit: float = 0.0
    currency: str = "USD"
    leverage: int = 0
    margin_mode: int = 0
    company: str = ""
    name: str = ""

    @classmethod
    def from_mt5(cls, info: Any) -> "Account":
        return cls(
            login=_i(_get(info, "login")),
            server=str(_get(info, "server", "") or ""),
            balance=_f(_get(info, "balance")),
            equity=_f(_get(info, "equity")),
            margin=_f(_get(info, "margin")),
            margin_free=_f(_get(info, "margin_free")),
            margin_level=_f(_get(info, "margin_level")),
            profit=_f(_get(info, "profit")),
            currency=str(_get(info, "currency", "USD") or "USD"),
            leverage=_i(_get(info, "leverage")),
            margin_mode=_i(_get(info, "margin_mode")),
            company=str(_get(info, "company", "") or ""),
            name=str(_get(info, "name", "") or ""),
        )

    @property
    def margin_mode_name(self) -> str:
        return {0: "netting", 1: "exchange", 2: "hedging"}.get(
            self.margin_mode, "unknown"
        )

    @property
    def hedging(self) -> bool:
        return self.margin_mode == 2

    def to_dict(self, mask_login: bool = True) -> dict:
        login = self.login
        if mask_login and login:
            login_text = f"****{str(login)[-4:]}"
        else:
            login_text = str(login) if login else ""
        # The account holder name is personal data. Never publish it to the
        # state.json that lives in a (possibly public) repository.
        holder = "Account Holder" if self.name else ""
        return {
            "login": login_text,
            "server": self.server,
            "balance": round(self.balance, 2),
            "equity": round(self.equity, 2),
            "margin": round(self.margin, 2),
            "margin_free": round(self.margin_free, 2),
            "margin_level": round(self.margin_level, 2),
            "profit": round(self.profit, 2),
            "currency": self.currency,
            "leverage": self.leverage,
            "margin_mode": self.margin_mode,
            "margin_mode_name": self.margin_mode_name,
            "company": self.company,
            "name": holder,
        }


@dataclass(frozen=True)
class SymbolInfo:
    name: str = ""
    point: float = 0.01
    digits: int = 2
    volume_min: float = 0.01
    volume_max: float = 100.0
    volume_step: float = 0.01
    trade_tick_value: float = 0.0
    trade_tick_size: float = 0.0
    contract_size: float = 1.0
    spread: int = 0
    margin_initial: float = 0.0
    trade_stops_level: int = 0
    trade_freeze_level: int = 0
    currency_profit: str = "USD"

    @classmethod
    def from_mt5(cls, info: Any) -> "SymbolInfo":
        return cls(
            name=str(_get(info, "name", "") or ""),
            point=_f(_get(info, "point"), 0.01) or 0.01,
            digits=_i(_get(info, "digits"), 2),
            volume_min=_f(_get(info, "volume_min"), 0.01) or 0.01,
            volume_max=_f(_get(info, "volume_max"), 100.0) or 100.0,
            volume_step=_f(_get(info, "volume_step"), 0.01) or 0.01,
            trade_tick_value=_f(_get(info, "trade_tick_value")),
            trade_tick_size=_f(_get(info, "trade_tick_size")),
            contract_size=_f(_get(info, "trade_contract_size"), 1.0) or 1.0,
            spread=_i(_get(info, "spread")),
            margin_initial=_f(_get(info, "margin_initial")),
            trade_stops_level=_i(_get(info, "trade_stops_level")),
            trade_freeze_level=_i(_get(info, "trade_freeze_level")),
            currency_profit=str(_get(info, "currency_profit", "USD") or "USD"),
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Tick:
    time: int = 0
    bid: float = 0.0
    ask: float = 0.0
    last: float = 0.0
    volume: float = 0.0

    @classmethod
    def from_mt5(cls, info: Any) -> "Tick":
        return cls(
            time=_i(_get(info, "time")),
            bid=_f(_get(info, "bid")),
            ask=_f(_get(info, "ask")),
            last=_f(_get(info, "last")),
            volume=_f(_get(info, "volume")),
        )

    @property
    def spread(self) -> float:
        return max(0.0, self.ask - self.bid)

    @property
    def mid(self) -> float:
        if self.bid and self.ask:
            return (self.bid + self.ask) / 2.0
        return self.bid or self.ask


def normalize_side(value: Any) -> str:
    """Return ``BUY`` or ``SELL`` from MT5's integer or string encodings."""

    if isinstance(value, str):
        text = value.upper()
        if "SELL" in text:
            return "SELL"
        if "BUY" in text:
            return "BUY"
        try:
            value = int(text)
        except ValueError:
            return "BUY"
    return "BUY" if _i(value) == 0 else "SELL"


@dataclass(frozen=True)
class Position:
    ticket: int = 0
    symbol: str = ""
    side: str = "BUY"
    volume: float = 0.0
    price_open: float = 0.0
    price_current: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    profit: float = 0.0
    swap: float = 0.0
    magic: int = 0
    comment: str = ""
    time: int = 0

    @classmethod
    def from_mt5(cls, info: Any) -> "Position":
        return cls(
            ticket=_i(_get(info, "ticket")),
            symbol=str(_get(info, "symbol", "") or ""),
            side=normalize_side(_get(info, "type", 0)),
            volume=_f(_get(info, "volume")),
            price_open=_f(_get(info, "price_open")),
            price_current=_f(_get(info, "price_current")),
            sl=_f(_get(info, "sl")),
            tp=_f(_get(info, "tp")),
            profit=_f(_get(info, "profit")),
            swap=_f(_get(info, "swap")),
            magic=_i(_get(info, "magic")),
            comment=str(_get(info, "comment", "") or ""),
            time=_i(_get(info, "time")),
        )

    def to_dict(self) -> dict:
        return {
            "ticket": self.ticket,
            "symbol": self.symbol,
            "side": self.side,
            "volume": round(self.volume, 4),
            "price_open": round(self.price_open, 5),
            "price_current": round(self.price_current, 5),
            "sl": round(self.sl, 5),
            "tp": round(self.tp, 5),
            "profit": round(self.profit, 2),
            "swap": round(self.swap, 2),
            "magic": self.magic,
            "comment": self.comment,
            "time": self.time,
        }


@dataclass(frozen=True)
class BookLevel:
    price: float = 0.0
    volume: float = 0.0

    @classmethod
    def from_mt5(cls, info: Any) -> "BookLevel":
        return cls(
            price=_f(_get(info, "price")),
            volume=_f(_get(info, "volume")),
        )


@dataclass(frozen=True)
class OrderBook:
    """Level-2 depth snapshot for one symbol."""

    symbol: str = ""
    time: int = 0
    bids: tuple[BookLevel, ...] = ()
    asks: tuple[BookLevel, ...] = ()
    source: str = "dom"

    @property
    def best_bid(self) -> float:
        return self.bids[0].price if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0].price if self.asks else 0.0

    @property
    def bid_size(self) -> float:
        return self.bids[0].volume if self.bids else 0.0

    @property
    def ask_size(self) -> float:
        return self.asks[0].volume if self.asks else 0.0

    @property
    def total_bid_size(self) -> float:
        return sum(level.volume for level in self.bids)

    @property
    def total_ask_size(self) -> float:
        return sum(level.volume for level in self.asks)

    @property
    def empty(self) -> bool:
        return self.bid_size <= 0 and self.ask_size <= 0

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "time": self.time,
            "best_bid": round(self.best_bid, 5),
            "best_ask": round(self.best_ask, 5),
            "bid_size": round(self.bid_size, 4),
            "ask_size": round(self.ask_size, 4),
            "total_bid_size": round(self.total_bid_size, 4),
            "total_ask_size": round(self.total_ask_size, 4),
            "bids": [
                {"price": round(level.price, 5), "volume": round(level.volume, 4)}
                for level in self.bids
            ],
            "asks": [
                {"price": round(level.price, 5), "volume": round(level.volume, 4)}
                for level in self.asks
            ],
        }


@dataclass(frozen=True)
class Order:
    """A pending order (the OFI engine uses STOP orders)."""

    ticket: int = 0
    symbol: str = ""
    side: str = "BUY"
    volume: float = 0.0
    price_open: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    magic: int = 0
    comment: str = ""
    time: int = 0
    type_name: str = ""

    @classmethod
    def from_mt5(cls, info: Any) -> "Order":
        raw_type = _get(info, "type", 0)
        type_name = str(raw_type)
        side = normalize_side(raw_type)
        if isinstance(raw_type, int):
            # MT5: 0 buy, 1 sell, 2 buy limit, 3 sell limit, 4 buy stop,
            # 5 sell stop, 6 buy stop limit, 7 sell stop limit.
            type_name = {
                0: "BUY",
                1: "SELL",
                2: "BUY_LIMIT",
                3: "SELL_LIMIT",
                4: "BUY_STOP",
                5: "SELL_STOP",
                6: "BUY_STOP_LIMIT",
                7: "SELL_STOP_LIMIT",
            }.get(raw_type, str(raw_type))
        if type_name in {"BUY", "BUY_LIMIT", "BUY_STOP", "BUY_STOP_LIMIT"}:
            side = "BUY"
        elif type_name in {"SELL", "SELL_LIMIT", "SELL_STOP", "SELL_STOP_LIMIT"}:
            side = "SELL"
        return cls(
            ticket=_i(_get(info, "ticket")),
            symbol=str(_get(info, "symbol", "") or ""),
            side=side,
            volume=_f(_get(info, "volume_current", _get(info, "volume"))),
            price_open=_f(_get(info, "price_open")),
            sl=_f(_get(info, "sl")),
            tp=_f(_get(info, "tp")),
            magic=_i(_get(info, "magic")),
            comment=str(_get(info, "comment", "") or ""),
            time=_i(_get(info, "time_setup", _get(info, "time"))),
            type_name=type_name,
        )

    def to_dict(self) -> dict:
        return {
            "ticket": self.ticket,
            "symbol": self.symbol,
            "side": self.side,
            "volume": round(self.volume, 4),
            "price_open": round(self.price_open, 5),
            "sl": round(self.sl, 5),
            "tp": round(self.tp, 5),
            "magic": self.magic,
            "comment": self.comment,
            "time": self.time,
            "type_name": self.type_name,
        }


@dataclass
class OrderResult:
    ok: bool
    retcode: int | None = None
    order: int = 0
    deal: int = 0
    volume: float = 0.0
    price: float = 0.0
    comment: str = ""
    request_id: int = 0
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_mt5(cls, result: Any, success_codes: set[int]) -> "OrderResult":
        if result is None:
            return cls(ok=False, comment="order_send returned None")
        retcode = _i(_get(result, "retcode"), -1)
        raw = {}
        try:
            raw = result._asdict()
        except AttributeError:
            if isinstance(result, dict):
                raw = dict(result)
        return cls(
            ok=retcode in success_codes,
            retcode=retcode,
            order=_i(_get(result, "order")),
            deal=_i(_get(result, "deal")),
            volume=_f(_get(result, "volume")),
            price=_f(_get(result, "price")),
            comment=str(_get(result, "comment", "") or ""),
            request_id=_i(_get(result, "request_id")),
            raw=raw,
        )

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "retcode": self.retcode,
            "order": self.order,
            "deal": self.deal,
            "volume": round(self.volume, 4),
            "price": round(self.price, 5),
            "comment": self.comment,
        }
