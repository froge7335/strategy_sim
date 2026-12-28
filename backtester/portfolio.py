from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_EVEN

from backtester.data.base import PositionEvent
from backtester.orders import Fill, Order, Side, add, to_step


@dataclass
class Position:
    size: float  # negative means short
    avg_price: float
    entry_fees: float  # not yet counted in closed_pnl


class Portfolio:
    def __init__(self, cash: float) -> None:
        self.cash = cash
        self.positions: dict[str, Position] = {}
        # Keyed by order ID, or by the event for payouts and a short's split fraction.
        self.closed_pnl: dict[str, float] = {}
        self._open: dict[int, Order] = {}
        self._paid_out: set[str] = set()
        self._share_left: dict[int, float] = {}  # by ID of each partly filled order

    def available_cash(self) -> float:
        return self._free_cash()

    def reserve(self, order: Order) -> str | None:
        """Round the order and set aside what it needs. Returns the reason if it's rejected."""
        instrument = order.instrument
        if instrument.symbol in self._paid_out:
            return "market paid out"
        order.round_prices()
        claimed = add(0.0, *(part for other, part in self._claims() if other.instrument.symbol == instrument.symbol and other.side is order.side))
        closable = add(self._closable(order), -claimed)
        size = _whole_short(order, to_step(order.size, instrument.size_step), closable)
        if size <= 0 or size < instrument.min_size:
            return "size below the minimum"
        order.size = size
        closing = min(size, closable)
        closes_position = 0 < closing == closable
        if size * order.reference_price < instrument.min_value and not closes_position:
            return "value below the minimum"
        if order.side is Side.SELL and size > closing and not instrument.shortable:
            return "can't be shorted"
        needed = self._set_aside(order, closing)
        if needed and needed > self._free_cash():
            return "not enough cash"
        self._open[order.id] = order
        return None

    def release(self, order: Order) -> None:
        self._open.pop(order.id, None)
        self._share_left.pop(order.id, None)

    def fit(self, order: Order, size: float) -> float:
        """Keep stock shorts in whole shares, whether this fill opens or closes one."""
        return _whole_short(order, size, self._closable(order))

    def max_size(self, order: Order, price: float, unit_fee: float) -> float:
        """The most of the order that fits free cash, fee included. Closing a position always fits."""
        closing = min(order.remaining, self._closable(order))
        freed = closing * (self._freed_per_share(order, price) - unit_fee) if closing else 0.0
        budget = max(0.0, self._free_cash(without=order) + freed)
        cost = price + unit_fee
        opening = to_step(budget / cost, order.instrument.size_step) if cost else order.remaining
        return self.fit(order, min(order.remaining, add(closing, opening)))

    def apply_fill(self, order: Order, fill: Fill) -> None:
        symbol = order.instrument.symbol
        direction = 1 if order.side is Side.BUY else -1
        closing = min(fill.size, self._closable(order))
        opening = add(fill.size, -closing)
        free = self._free_cash()
        self.cash -= direction * fill.size * fill.price + fill.fee
        if closing:
            self._close(symbol, closing, fill.price, fill.fee * closing / fill.size, str(order.id))
        if opening:
            position = self.positions.setdefault(symbol, Position(0.0, 0.0, 0.0))
            held = abs(position.size)
            position.avg_price = (held * position.avg_price + opening * fill.price) / (held + opening)
            position.size = add(position.size, direction * opening)
            position.entry_fees += fill.fee * opening / fill.size
        # A fill that cost more than planned must not use cash set aside for other orders.
        self._share_left[order.id] = max(0.0, self._free_cash(without=order) - free)

    def apply_event(self, event: PositionEvent, price: float) -> None:
        """price is the last raw close before the event."""
        symbol = event.instrument.symbol
        position = self.positions.get(symbol)
        if event.kind == "settlement":
            self._paid_out.add(symbol)
        if event.kind == "split":
            whole = [order for order, closing in self._claims() if order.instrument.symbol == symbol and order.remaining == closing == self._closable(order)]
            if position:
                self._split_position(event, position, price)
            self._split_orders(symbol, event.value, whole)
        elif position:
            self.cash += position.size * event.value
            if event.kind == "settlement":
                self._close(symbol, abs(position.size), event.value, 0.0, f"settlement {symbol}")

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(position.size * prices[symbol] for symbol, position in self.positions.items())

    def _close(self, symbol: str, size: float, price: float, fee: float, key: str) -> None:
        position = self.positions[symbol]
        direction = 1 if position.size > 0 else -1
        entry_fees = position.entry_fees * size / abs(position.size)
        profit = direction * size * (price - position.avg_price) - fee - entry_fees
        self.closed_pnl[key] = self.closed_pnl.get(key, 0.0) + profit
        position.entry_fees -= entry_fees
        position.size = add(position.size, -direction * size)
        if not position.size:
            del self.positions[symbol]

    def _split_position(self, event: PositionEvent, position: Position, price: float) -> None:
        symbol, ratio = event.instrument.symbol, event.value
        position.avg_price /= ratio
        position.size = to_step(position.size * ratio, event.instrument.size_step, ROUND_HALF_EVEN)
        if position.size < 0:
            fraction = add(-position.size, -to_step(-position.size, 1.0))
            if fraction:
                self.cash -= fraction * price / ratio
                self._close(symbol, fraction, price / ratio, 0.0, f"split {symbol} {event.ts}")

    def _split_orders(self, symbol: str, ratio: float, whole: list[Order]) -> None:
        """Restate open orders in new shares, including what they've already filled. Those in whole still close the position."""
        for order in self._open.values():
            if order.instrument.symbol != symbol:
                continue
            step = order.instrument.size_step
            left = self._closable(order) if order in whole else to_step(order.remaining * ratio, step)
            order.fills = [replace(fill, size=fill.size * ratio, price=fill.price / ratio) for fill in order.fills]
            # Rounded, or the float error in size would leave an unfillable remainder.
            order.filled = to_step(sum(fill.size for fill in order.fills), step, ROUND_HALF_EVEN)
            order.size = add(order.filled, left)
            order.signal_price /= ratio
            if order.limit_price is not None:
                order.limit_price /= ratio
            if order.stop_price is not None:
                order.stop_price /= ratio
            order.round_prices()
        for order, closing in list(self._claims()):
            if order.instrument.symbol == symbol:
                order.size = add(order.filled, _whole_short(order, order.remaining, closing))

    def _free_cash(self, without: Order | None = None) -> float:
        locked = sum(2 * -position.size * position.avg_price for position in self.positions.values() if position.size < 0)
        set_aside = sum(self._set_aside(order, closing) for order, closing in self._claims() if order is not without)
        return self.cash - locked - set_aside

    def _set_aside(self, order: Order, closing: float) -> float:
        """Cash held for an open order. Closing a position needs none, and helps pay for opening the other side."""
        price = order.reference_price
        opening = add(order.remaining, -closing)
        if not opening:
            return 0.0
        freed = closing * self._freed_per_share(order, price) if closing else 0.0
        needed = max(0.0, opening * price - max(0.0, freed))
        return min(needed, self._share_left.get(order.id, needed))

    def _freed_per_share(self, order: Order, price: float) -> float:
        """Cash that closing one share makes available. A short has twice its entry price locked."""
        if order.side is Side.SELL:
            return price
        return 2 * self.positions[order.instrument.symbol].avg_price - price

    def _claims(self) -> Iterator[tuple[Order, float]]:
        """Each open order with how much of it closes a position. Earlier orders claim shares first."""
        claimed: dict[tuple[str, Side], float] = defaultdict(float)
        for order in self._open.values():
            key = (order.instrument.symbol, order.side)
            closing = min(order.remaining, max(0.0, add(self._closable(order), -claimed[key])))
            claimed[key] = add(claimed[key], closing)
            yield order, closing

    def _closable(self, order: Order) -> float:
        position = self.positions.get(order.instrument.symbol)
        if position is None:
            return 0.0
        return max(0.0, position.size if order.side is Side.SELL else -position.size)


def _whole_short(order: Order, size: float, closable: float) -> float:
    """Round size down where it would leave a stock short with a fraction of a share."""
    if order.instrument.source != "stocks":
        return size
    if order.side is Side.BUY:
        return size if size >= closable else to_step(size, 1.0)
    return size if size <= closable else add(closable, to_step(add(size, -closable), 1.0))
