"""Martingale basket construction, grid triggers and basket-level take profit."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from config import Settings
from core.models import Position, SymbolInfo, Tick

TIMEFRAME_TOKENS = {"M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1"}


@dataclass(frozen=True)
class Basket:
    symbol: str
    direction: str
    positions: tuple[Position, ...]
    volume: float
    avg_entry: float
    last_entry: float
    tp: float | None
    profit: float
    opened_at: int
    magic: int = 0
    slot: int = 0
    timeframe: str = ""
    external: bool = False

    @property
    def levels(self) -> int:
        return len(self.positions)

    @property
    def name(self) -> str:
        return "EXT" if self.external else f"B{self.slot + 1}"

    @property
    def tickets(self) -> tuple[int, ...]:
        return tuple(p.ticket for p in self.positions)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "direction": self.direction,
            "name": self.name,
            "magic": self.magic,
            "slot": self.slot,
            "timeframe": self.timeframe,
            "external": self.external,
            "levels": self.levels,
            "volume": round(self.volume, 4),
            "avg_entry": round(self.avg_entry, 5),
            "last_entry": round(self.last_entry, 5),
            "tp": round(self.tp, 5) if self.tp else None,
            "profit": round(self.profit, 2),
            "opened_at": self.opened_at,
            "positions": [p.to_dict() for p in self.positions],
        }


class BasketManager:
    def __init__(self, settings: Settings):
        self.settings = settings

    # ------------------------------------------------------------------
    # Basket identity
    # ------------------------------------------------------------------
    def magic_for(self, symbol: str, slot: int) -> int:
        """Stable magic number for a symbol/slot pair.

        Slot zero keeps the original ``MAGIC`` so positions opened before
        multi-basket mode are still recognised.  Each additional symbol gets a
        1000-wide block, and each basket slot gets one number inside it.
        """

        symbol = symbol.upper()
        try:
            symbol_index = tuple(
                s.upper() for s in self.settings.symbols
            ).index(symbol)
        except ValueError:
            symbol_index = 0
        base = int(self.settings.magic) + symbol_index * 1000
        return base + max(0, int(slot))

    def slot_for_magic(self, magic: int, symbol: str) -> int:
        base = self.magic_for(symbol, 0)
        return max(0, int(magic) - base)

    def bot_magics(self) -> set[int]:
        magics: set[int] = set()
        # Recognise the whole 1000-slot block per symbol, not only the slots
        # currently enabled.  Lowering MAX_BASKETS_PER_SYMBOL must never orphan
        # positions that were opened under a higher setting.
        for symbol in self.settings.symbols:
            for slot in range(1000):
                magics.add(self.magic_for(symbol, slot))
        magics.add(int(self.settings.magic))
        return magics

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def build_baskets(
        self,
        positions: Iterable[Position],
        known_magics: set[int] | None = None,
    ) -> list[Basket]:
        """Group positions into baskets.

        ``known_magics`` marks every other magic as ``external`` so a manual
        trade on the bot's symbol can still be carried by the trail instead
        of being invisible to it.
        """
        groups: dict[tuple[int, str, str], list[Position]] = {}
        for position in positions:
            if position.volume <= 0:
                continue
            key = (
                int(position.magic),
                position.symbol.upper(),
                position.side,
            )
            groups.setdefault(key, []).append(position)

        baskets: list[Basket] = []
        for (magic, symbol, direction), group in groups.items():
            ordered = sorted(group, key=lambda p: (p.time, p.ticket))
            total_volume = sum(p.volume for p in ordered)
            if total_volume <= 0:
                continue
            weighted = sum(p.price_open * p.volume for p in ordered)
            avg_entry = weighted / total_volume
            last = ordered[-1]
            tp_values = {round(p.tp, 5) for p in ordered if p.tp > 0}
            tp = next(iter(tp_values)) if len(tp_values) == 1 else None
            baskets.append(
                Basket(
                    symbol=symbol,
                    direction=direction,
                    positions=tuple(ordered),
                    volume=total_volume,
                    avg_entry=avg_entry,
                    last_entry=last.price_open,
                    tp=tp,
                    profit=sum(p.profit + p.swap for p in ordered),
                    opened_at=ordered[0].time,
                    magic=magic,
                    slot=self.slot_for_magic(magic, symbol),
                    timeframe=self._timeframe_from_comment(
                        ordered[0].comment
                    ),
                    external=bool(
                        known_magics is not None
                        and magic not in known_magics
                    ),
                )
            )
        return sorted(
            baskets,
            key=lambda b: (b.symbol, b.slot, b.opened_at, b.magic),
        )

    @staticmethod
    def _timeframe_from_comment(comment: str) -> str:
        token = (comment or "").strip().split(" ", 1)[0].upper()
        return token if token in TIMEFRAME_TOKENS else ""

    def baskets_for_symbol(
        self, baskets: Sequence[Basket], symbol: str
    ) -> list[Basket]:
        symbol = symbol.upper()
        return sorted(
            [b for b in baskets if b.symbol.upper() == symbol],
            key=lambda b: (b.slot, b.opened_at),
        )

    def basket_for(self, baskets: Sequence[Basket], symbol: str) -> Basket | None:
        """Return the oldest basket for a symbol.

        Kept for the single-basket code paths and the check command.  The live
        engine uses :meth:`baskets_for_symbol` so every basket is managed.
        """

        matches = self.baskets_for_symbol(baskets, symbol)
        if not matches:
            return None
        return sorted(matches, key=lambda b: b.opened_at)[0]

    def global_volume(self, baskets: Sequence[Basket]) -> float:
        return sum(b.volume for b in baskets)

    def adaptive_basket_count(
        self,
        *,
        equity: float,
        free_margin: float,
        leverage: int,
        direction: str,
        atr: float | None,
        symbol: SymbolInfo,
        tick: Tick,
        global_volume: float,
        drawdown_pct: float,
        signal_strength: float = 1.0,
    ) -> tuple[int, dict]:
        """Decide how many independent baskets this signal can safely open.

        The count is the smallest of six budgets: hard slot ceiling, equity
        risk, remaining daily-drawdown room, global volume, free margin, and a
        volatility-scaled per-basket risk estimate.  Every input comes from the
        live account, so a small or stressed account opens fewer baskets.
        """

        volume = self.round_volume(self.settings.base_lot, symbol)
        if volume <= 0:
            return 0, {"reason": "base lot rounds to zero"}

        entry_price = tick.ask if direction == "BUY" else tick.bid
        atr_used = max(0.0, atr or 0.0)
        if atr_used <= 0:
            atr_used = max(symbol.point * 10.0, tick.mid * 0.0005)
        contract = symbol.contract_size or 1.0
        risk_per_basket = (
            volume
            * contract
            * atr_used
            * max(0.01, self.settings.basket_risk_atr)
        )
        strength = min(1.0, max(0.0, signal_strength))

        risk_budget = (
            max(0.0, equity)
            * self.settings.signal_risk_percent
            / 100.0
            * strength
        )
        risk_slots = (
            int(risk_budget / risk_per_basket)
            if risk_per_basket > 0
            else 0
        )

        drawdown_room = max(
            0.0,
            self.settings.max_daily_drawdown - max(0.0, drawdown_pct),
        )
        drawdown_budget = max(0.0, equity) * drawdown_room / 100.0
        drawdown_slots = (
            int(drawdown_budget / risk_per_basket)
            if risk_per_basket > 0
            else 0
        )

        volume_room = max(
            0.0, self.settings.max_global_volume - global_volume
        )
        volume_slots = int(volume_room / volume + 1e-9)

        margin = self.required_margin(
            volume, entry_price, symbol, leverage
        )
        margin_needed = margin * (
            1.0 + self.settings.free_margin_buffer
        )
        margin_slots = (
            int(max(0.0, free_margin) / margin_needed)
            if margin_needed > 0
            else self.settings.max_baskets_per_symbol
        )

        count = max(
            0,
            min(
                self.settings.max_baskets_per_symbol,
                risk_slots,
                drawdown_slots,
                volume_slots,
                margin_slots,
            ),
        )
        details = {
            "count": count,
            "risk_budget": round(risk_budget, 2),
            "risk_per_basket": round(risk_per_basket, 2),
            "risk_slots": risk_slots,
            "drawdown_slots": drawdown_slots,
            "volume_slots": volume_slots,
            "margin_slots": margin_slots,
            "signal_strength": round(strength, 2),
            "atr_used": round(atr_used, 5),
        }
        return count, details

    # ------------------------------------------------------------------
    # Grid and sizing
    # ------------------------------------------------------------------
    def grid_step(self, atr: float | None, symbol: SymbolInfo) -> float:
        atr_step = max(0.0, (atr or 0.0) * self.settings.grid_step_atr)
        fixed_step = max(0.0, self.settings.grid_step_min_points * symbol.point)
        step = max(atr_step, fixed_step)
        return step if step > 0 else symbol.point * 10.0

    def should_add(
        self,
        basket: Basket,
        entry_price: float,
        atr: float | None,
        symbol: SymbolInfo,
    ) -> bool:
        step = self.grid_step(atr, symbol)
        if basket.direction == "BUY":
            return entry_price <= basket.last_entry - step
        return entry_price >= basket.last_entry + step

    def next_volume(self, basket: Basket, symbol: SymbolInfo) -> float:
        # 1.6x the most recent level.  Rounding *up* matters: with a 0.01 lot
        # step, flooring 1.6 x 0.01 would silently keep the same size and
        # break the martingale progression.
        last_volume = (
            basket.positions[-1].volume
            if basket.positions
            else self.settings.base_lot
        )
        raw = last_volume * self.settings.martingale_mult
        return self.round_volume(raw, symbol, round_up=True)

    def round_volume(
        self, volume: float, symbol: SymbolInfo, round_up: bool = False
    ) -> float:
        step = symbol.volume_step or 0.01
        minimum = symbol.volume_min or step
        maximum = (
            symbol.volume_max
            if symbol.volume_max and symbol.volume_max > 0
            else float("inf")
        )
        if round_up:
            steps = math.ceil((volume / step) - 1e-9)
        else:
            steps = math.floor((volume / step) + 1e-9)
        rounded = steps * step
        rounded = max(rounded, minimum)
        rounded = min(rounded, maximum)
        return round(rounded, 8)

    def total_volume_with_next(
        self, basket: Basket, symbol: SymbolInfo
    ) -> tuple[float, float]:
        next_lot = self.next_volume(basket, symbol)
        return basket.volume + next_lot, next_lot

    # ------------------------------------------------------------------
    # Basket take profit
    # ------------------------------------------------------------------
    def tp_buffer(self, atr: float | None, symbol: SymbolInfo, tick: Tick) -> float:
        atr_buffer = max(0.0, (atr or 0.0) * self.settings.basket_tp_atr)
        fixed_buffer = max(
            0.0, self.settings.basket_tp_min_points * symbol.point
        )
        spread_buffer = max(
            0.0, tick.spread * self.settings.basket_tp_spread_mult
        )
        # FxPro and other crypto CFDs enforce a minimum distance between the
        # market price and any SL/TP.  Ignoring trade_stops_level produces
        # retcode 10016 "Invalid stops" even when the TP is on the right side.
        stops_points = max(0, symbol.trade_stops_level) + max(
            0, symbol.trade_freeze_level
        )
        # Keep a 10% cushion so normal tick movement between signal and order
        # does not turn an exactly-at-the-limit TP into 10016 again.
        stops_buffer = stops_points * symbol.point * 1.10
        buffer = max(atr_buffer, fixed_buffer, spread_buffer, stops_buffer)
        if buffer <= 0:
            buffer = symbol.point * 10.0
        return buffer

    def compute_tp(
        self,
        direction: str,
        reference_price: float,
        atr: float | None,
        symbol: SymbolInfo,
        tick: Tick,
        slot: int = 0,
    ) -> float:
        buffer = self.tp_buffer(atr, symbol, tick)
        # Multi-basket take-profit ladder.  Basket 1 takes the base target,
        # basket 2 a little farther, and so on.  This gives every independent
        # basket its own exit instead of closing every ticket at the same tick.
        ladder = (
            max(0, int(slot))
            * max(0.0, atr or 0.0)
            * max(0.0, self.settings.basket_tp_ladder_atr)
        )
        buffer += ladder
        if direction == "BUY":
            target = reference_price + buffer
        else:
            target = reference_price - buffer
        return round(target, symbol.digits)

    def basket_tp(
        self,
        basket: Basket,
        atr: float | None,
        symbol: SymbolInfo,
        tick: Tick,
    ) -> float:
        return self.compute_tp(
            basket.direction,
            basket.avg_entry,
            atr,
            symbol,
            tick,
            slot=basket.slot,
        )

    def needs_tp_update(
        self, position: Position, target_tp: float, symbol: SymbolInfo
    ) -> bool:
        if position.tp <= 0:
            return True
        tolerance = self.settings.tp_update_tolerance_points * symbol.point
        return abs(position.tp - target_tp) > tolerance

    # ------------------------------------------------------------------
    # OFI scalper: pyramiding and basket trailing stop
    # ------------------------------------------------------------------
    def basket_sl(self, basket: Basket) -> float:
        """Return the shared stop price, or ``0`` when the tickets disagree."""

        values = {
            round(position.sl, 5)
            for position in basket.positions
            if position.sl > 0
        }
        if len(values) == 1:
            return next(iter(values))
        return 0.0

    def trailing_stop(
        self,
        basket: Basket,
        tick: Tick,
        distance: float,
        current_sl: float = 0.0,
    ) -> float:
        """Trail behind price only once the basket is in profit.

        In drawdown the stop stays at the initial risk.  When price moves
        in favour the stop follows the price by ``distance`` and never
        moves backward.
        """

        distance = max(0.0, float(distance))
        if distance <= 0:
            return 0.0
        if basket.direction == "BUY":
            if current_sl <= 0:
                candidate = basket.avg_entry - distance
                if candidate >= tick.bid:
                    candidate = tick.bid - distance
                return candidate
            if tick.bid <= basket.avg_entry:
                return current_sl
            candidate = tick.bid - distance
            # Only tighten once the stop actually locks a profit.
            # Moving it while still below entry just widens the loss
            # zone and lets a normal pullback sweep it out.
            if candidate <= basket.avg_entry:
                return current_sl
            return max(current_sl, candidate)
        if current_sl <= 0:
            candidate = basket.avg_entry + distance
            if candidate <= tick.ask:
                candidate = tick.ask + distance
            return candidate
        if tick.ask >= basket.avg_entry:
            return current_sl
        candidate = tick.ask + distance
        if candidate >= basket.avg_entry:
            return current_sl
        return min(current_sl, candidate)

    def needs_sl_update(
        self, position: Position, target_sl: float, symbol: SymbolInfo
    ) -> bool:
        if target_sl <= 0:
            return False
        if position.sl <= 0:
            return True
        tolerance = (
            self.settings.sl_update_tolerance_points * symbol.point
        )
        return abs(position.sl - target_sl) > tolerance

    def pyramid_step(self, symbol: SymbolInfo) -> float:
        step = max(0.0, self.settings.pyramid_step_points * symbol.point)
        return step if step > 0 else symbol.point * 10.0

    def should_pyramid(
        self,
        basket: Basket,
        price: float,
        symbol: SymbolInfo,
        max_positions: int | None = None,
    ) -> bool:
        cap = (
            self.settings.max_open_positions
            if max_positions is None
            else int(max_positions)
        )
        if basket.levels >= max(1, cap):
            return False
        step = self.pyramid_step(symbol)
        if basket.direction == "BUY":
            return price >= basket.last_entry + step
        return price <= basket.last_entry - step

    def reverse_volume(self, basket: Basket, symbol: SymbolInfo) -> float:
        """Volume for the opposite pending STOP that follows the basket."""

        volume = min(
            max(0.0, basket.volume),
            max(0.0, self.settings.max_total_volume),
        )
        if volume <= 0:
            volume = self.settings.base_lot
        return self.round_volume(volume, symbol)

    # ------------------------------------------------------------------
    # Risk helpers
    # ------------------------------------------------------------------
    def required_margin(
        self, volume: float, price: float, symbol: SymbolInfo, leverage: int
    ) -> float:
        if symbol.margin_initial > 0:
            return volume * symbol.margin_initial
        if leverage <= 0:
            leverage = 100
        contract = symbol.contract_size or 1.0
        return (volume * contract * price) / leverage

    def can_add_level(
        self,
        basket: Basket,
        symbol: SymbolInfo,
        tick: Tick,
        free_margin: float,
        leverage: int,
        global_volume: float | None = None,
    ) -> tuple[bool, str, float]:
        if basket.levels >= self.settings.max_levels:
            return False, f"max levels reached ({self.settings.max_levels})", 0.0

        total_volume, next_lot = self.total_volume_with_next(basket, symbol)
        if total_volume > self.settings.max_total_volume + 1e-9:
            return (
                False,
                f"max total volume {self.settings.max_total_volume} would be exceeded",
                0.0,
            )
        if global_volume is not None:
            projected = global_volume + next_lot
            if projected > self.settings.max_global_volume + 1e-9:
                return (
                    False,
                    f"max global volume {self.settings.max_global_volume} would be exceeded",
                    0.0,
                )

        entry_price = tick.ask if basket.direction == "BUY" else tick.bid
        margin = self.required_margin(next_lot, entry_price, symbol, leverage)
        needed = margin * (1.0 + self.settings.free_margin_buffer)
        if free_margin < needed:
            return (
                False,
                f"free margin {free_margin:.2f} below required {needed:.2f}",
                0.0,
            )
        return True, "ok", next_lot

    def can_open_basket(
        self,
        volume: float,
        entry_price: float,
        symbol: SymbolInfo,
        free_margin: float,
        leverage: int,
        global_volume: float,
    ) -> tuple[bool, str]:
        if global_volume + volume > self.settings.max_global_volume + 1e-9:
            return (
                False,
                f"max global volume {self.settings.max_global_volume} would be exceeded",
            )
        margin = self.required_margin(volume, entry_price, symbol, leverage)
        needed = margin * (1.0 + self.settings.free_margin_buffer)
        if free_margin < needed:
            return (
                False,
                f"free margin {free_margin:.2f} below required {needed:.2f}",
            )
        return True, "ok"
