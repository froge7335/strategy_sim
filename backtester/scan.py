from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtester.data.base import MINUTE_NS, DataStream, FillLabel, PositionEvent, WindowRequest
from backtester.fees import FeeModel
from backtester.fills import MARKET_ORDER_NS, MS_NS, Simulator, candidate_minutes
from backtester.orders import Fill, Order, OrderState, OrderType, Side
from backtester.portfolio import Portfolio


class ScanSimulator(Simulator):
    """Fills orders roughly from bars, and notes which order book windows the final run will need."""

    def __init__(self, stream: DataStream, portfolio: Portfolio, fees: FeeModel, latency_ms: int, bars: dict[str, pd.DataFrame]) -> None:
        self.stream = stream
        self.portfolio = portfolio
        self.fees = fees
        self.latency_ms = latency_ms
        self._bars = {symbol: {name: frame[name].to_numpy() for name in frame.columns} for symbol, frame in bars.items()}
        self._live: dict[int, _Live] = {}
        self._windows: list[WindowRequest] = []

    @property
    def requests(self) -> list[WindowRequest]:
        """Whole minutes, with overlapping windows merged."""
        merged: list[WindowRequest] = []
        for window in sorted(self._windows, key=lambda window: (window.instrument.symbol, window.start_ts)):
            last = merged[-1] if merged else None
            if last and last.instrument == window.instrument and window.start_ts <= last.end_ts:
                merged[-1] = WindowRequest(last.instrument, last.start_ts, max(last.end_ts, window.end_ts))
            else:
                merged.append(window)
        return merged

    def submit(self, order: Order) -> None:
        reason = self.portfolio.reserve(order)
        if reason:
            order.state, order.reason = OrderState.REJECTED, reason
            return
        order.state = OrderState.PENDING
        arrival_ts = self.stream.next_open_ts(order.detected_ts + self._delay(order))
        next_bar = int(np.searchsorted(self._bars[order.instrument.symbol]["open_ts"], order.detected_ts))
        self._live[order.id] = _Live(order, arrival_ts, next_bar)
        if order.type is OrderType.MARKET:
            self._need(order, arrival_ts, arrival_ts + MARKET_ORDER_NS)

    def cancel(self, order: Order, ts: int) -> None:
        if order.id in self._live:
            self._live[order.id].cancel_ts = ts + self._delay(order)

    def advance(self, to_ts: int) -> list[Fill]:
        fills = []
        for live in list(self._live.values()):
            if live.cancel_ts is not None:
                self._need_minutes(live, live.cancel_ts)
                self._finish(live, OrderState.CANCELLED, "cancelled by the strategy")
                continue
            bars = self._bars[live.order.instrument.symbol]
            while live.order.id in self._live and live.next_bar < len(bars["close_ts"]) and bars["close_ts"][live.next_bar] <= to_ts:
                live.order.state = OrderState.WORKING
                fills += self._try_bar(live, *(float(bars[name][live.next_bar]) for name in ("open", "low", "high")))
                live.next_bar += 1
        return fills

    def apply_event(self, event: PositionEvent, price: float) -> None:
        lives = [live for live in self._live.values() if live.order.instrument.symbol == event.instrument.symbol]
        if event.kind != "dividend":
            for live in lives:
                self._need_minutes(live, event.ts)
        if event.kind == "settlement":
            for live in lives:
                self._finish(live, OrderState.CANCELLED, "market paid out")
        self.portfolio.apply_event(event, price)
        if event.kind == "split":
            for live in lives:
                live.checked_to = max(live.checked_to, event.ts)
                if not live.order.remaining:
                    self._finish(live, OrderState.CANCELLED, "size below the minimum")

    def cancel_all(self, ts: int, reason: str, orders: list[Order] | None = None) -> None:
        for live in list(self._live.values()):
            if orders is None or live.order in orders:
                self._need_minutes(live, ts)
                self._finish(live, OrderState.CANCELLED, reason)

    def _delay(self, order: Order) -> int:
        return (self.latency_ms + order.instrument.extra_delay_ms) * MS_NS

    def _try_bar(self, live: _Live, open_price: float, low: float, high: float) -> list[Fill]:
        order = live.order
        if order.type is not OrderType.MARKET and not _touches(order, low, high):
            return []
        price = open_price if order.type is OrderType.MARKET else order.reference_price
        bars = self._bars[order.instrument.symbol]
        open_ts, close_ts = int(bars["open_ts"][live.next_bar]), int(bars["close_ts"][live.next_bar])
        ts, maker = max(open_ts, live.arrival_ts), order.type is OrderType.LIMIT
        unit_fee = self.fees.fee(order, order.remaining, price, ts, maker) / order.remaining
        size = self.portfolio.max_size(order, price, unit_fee)
        fills = []
        if size:
            fills = [Fill(order.id, ts, price, size, self.fees.fee(order, size, price, ts, maker), maker, FillLabel.ESTIMATED)]
            self.portfolio.apply_fill(order, fills[0])
            order.add_fill(fills[0])
        touched = self._end_of_touch(order, open_ts, close_ts)
        self._need_minutes(live, touched)
        # The next minute shows when the liquidity this fill took returns.
        after = ts + 1 if order.type is OrderType.MARKET else touched
        self._need(order, after + MINUTE_NS - 1, after + MINUTE_NS)
        if order.remaining:
            self._finish(live, OrderState.CANCELLED, "not enough cash")
        else:
            self._finish(live, OrderState.FILLED)
        return fills

    def _end_of_touch(self, order: Order, open_ts: int, close_ts: int) -> int:
        """The end of the first minute that reached the order's price, for bars that are longer than that."""
        if order.type is OrderType.MARKET or close_ts - open_ts <= MINUTE_NS:
            return close_ts
        minutes = self.stream.bars(order.instrument, open_ts, close_ts, "1m")
        touched = minutes["close_ts"][_touches(order, minutes["low"], minutes["high"])]
        return int(touched.iloc[0]) if len(touched) else close_ts

    def _need_minutes(self, live: _Live, to_ts: int) -> None:
        """Ask for the minutes a limit or stop order may have needed until to_ts."""
        order = live.order
        from_ts = max(live.arrival_ts, live.checked_to)
        if order.type is OrderType.MARKET or to_ts <= from_ts:
            return
        # A stop that triggers late in a minute still has 60 seconds to sell.
        length = 2 * MINUTE_NS if order.type is OrderType.STOP else MINUTE_NS
        for minute in candidate_minutes(order, self.stream, from_ts, to_ts):
            self._need(order, minute, minute + length)

    def _need(self, order: Order, start_ts: int, end_ts: int) -> None:
        self._windows.append(WindowRequest(order.instrument, start_ts // MINUTE_NS * MINUTE_NS, -(-end_ts // MINUTE_NS) * MINUTE_NS))

    def _finish(self, live: _Live, state: OrderState, reason: str | None = None) -> None:
        live.order.state, live.order.reason = state, reason
        del self._live[live.order.id]
        self.portfolio.release(live.order)


@dataclass(eq=False)
class _Live:
    order: Order
    arrival_ts: int
    next_bar: int  # the first bar that hasn't been tried yet
    cancel_ts: int | None = None
    checked_to: int = 0  # minutes before this were asked for already


def _touches(order: Order, low, high):
    comes_down = (order.side is Side.BUY) == (order.type is OrderType.LIMIT)
    return low <= order.reference_price if comes_down else high >= order.reference_price
