from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from enum import StrEnum

from backtester.data.base import FillLabel, Instrument


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderType(StrEnum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"  # becomes a market order when triggered


class OrderState(StrEnum):
    NEW = "new"
    PENDING = "pending"
    WORKING = "working"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass(frozen=True)
class Fill:
    order_id: int
    ts: int
    price: float
    size: float
    fee: float
    maker: bool  # True if the order was resting in the book
    label: FillLabel


@dataclass(eq=False)
class Order:
    id: int  # 1, 2, 3 ... in the order placed
    instrument: Instrument
    side: Side
    type: OrderType
    size: float
    detected_ts: int  # close time of the bar that caused it
    signal_price: float  # that bar's close, the reference for slippage
    limit_price: float | None = None
    stop_price: float | None = None
    state: OrderState = OrderState.NEW
    reason: str | None = None  # why it was cancelled or rejected
    fills: list[Fill] = field(default_factory=list)
    filled: float = 0.0

    @property
    def remaining(self) -> float:
        return add(self.size, -self.filled)

    @property
    def reference_price(self) -> float:
        """The price used to set cash aside: the limit, stop or signal price."""
        return next(price for price in (self.limit_price, self.stop_price, self.signal_price) if price is not None)

    def add_fill(self, fill: Fill) -> None:
        self.fills.append(fill)
        self.filled = add(self.filled, fill.size)

    def round_prices(self) -> None:
        if self.limit_price is not None:
            rounding = ROUND_FLOOR if self.side is Side.BUY else ROUND_CEILING
            self.limit_price = to_step(self.limit_price, _tick(self.instrument, self.limit_price), rounding)
        if self.stop_price is not None:
            self.stop_price = to_step(self.stop_price, _tick(self.instrument, self.stop_price), ROUND_HALF_EVEN)


def _tick(instrument: Instrument, price: float) -> float:
    return 0.0001 if instrument.source == "stocks" and price < 1 else instrument.tick_size


def add(*values: float) -> float:
    """Add as decimals, so 0.3 - 0.1 is exactly 0.2."""
    return float(sum(_decimal(value) for value in values))


def to_step(value: float, step: float, rounding: str = ROUND_FLOOR) -> float:
    """Round to a multiple of step. A value that only misses a multiple by float error counts as that multiple."""
    units = _decimal(value) / _decimal(step)
    nearest = units.to_integral_value(ROUND_HALF_EVEN)
    if abs(units - nearest) > 4 * math.ulp(value) / step:
        nearest = units.to_integral_value(rounding)
    return float(nearest * _decimal(step))


def _decimal(value: float) -> Decimal:
    return Decimal(repr(float(value)))
