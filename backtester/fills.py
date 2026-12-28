from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from backtester.data.base import (
    DAY_NS,
    INTERVAL_NS,
    MINUTE_NS,
    BookSnapshot,
    BookWindow,
    DataStream,
    FillLabel,
    Instrument,
    PositionEvent,
)
from backtester.fees import FeeModel
from backtester.orders import Fill, Order, OrderState, OrderType, Side, add, to_step
from backtester.portfolio import Portfolio

MS_NS = 1_000_000
MARKET_ORDER_NS = MINUTE_NS
MAX_IMPACT_SHARE = 0.01
MAX_SKIPPED_NS = 60 * MINUTE_NS
LIMIT_MARGIN = 0.0005
LIMIT_MARGIN_TICKS = 2


class Simulator(Protocol):
    def submit(self, order: Order) -> None: ...

    def cancel(self, order: Order, ts: int) -> None: ...

    def advance(self, to_ts: int) -> list[Fill]: ...

    def apply_event(self, event: PositionEvent, price: float) -> None: ...

    def cancel_all(self, ts: int, reason: str, orders: list[Order] | None = None) -> None: ...


class FillSimulator(Simulator):
    def __init__(self, stream: DataStream, portfolio: Portfolio, fees: FeeModel, latency_ms: int, bar_interval: str = "1m") -> None:
        self.stream = stream
        self.portfolio = portfolio
        self.fees = fees
        self.latency_ms = latency_ms
        # Bars that decide when a waiting order needs the book. Use "1s" when the run steps in seconds,
        # or a minute's bar would give away its last seconds too early.
        self.bar_interval = bar_interval
        self._live: dict[int, _Live] = {}
        self._feeds: dict[str, _Feed] = {}
        self._bars: dict[str, tuple[int, np.ndarray, np.ndarray, np.ndarray, list[int]]] = {}
        self._fills: list[Fill] = []

    def submit(self, order: Order) -> None:
        reason = self.portfolio.reserve(order)
        if reason:
            order.state, order.reason = OrderState.REJECTED, reason
            return
        order.state = OrderState.PENDING
        self._live[order.id] = _Live(order, self.stream.next_open_ts(order.detected_ts + self._delay(order)))

    def cancel(self, order: Order, ts: int) -> None:
        live = self._live.get(order.id)
        if live and live.cancel_ts is None:
            live.cancel_ts = ts + self._delay(order)

    def advance(self, to_ts: int) -> list[Fill]:
        """Fill open orders up to, but not including, to_ts."""
        self._fills = []
        while (ts := self._next_ts(to_ts)) < to_ts:
            self._step(ts)
        return self._fills

    def apply_event(self, event: PositionEvent, price: float) -> None:
        """Call this after advance(event.ts). price is the last raw close before the event."""
        symbol = event.instrument.symbol
        lives = [live for live in self._live.values() if live.symbol == symbol]
        if event.kind == "settlement":
            for live in lives:
                self._finish(live, OrderState.CANCELLED, "market paid out")
        self.portfolio.apply_event(event, price)
        if event.kind == "split":
            self._feeds.pop(symbol, None)
            for live in lives:
                if not live.order.remaining:
                    self._finish(live, OrderState.CANCELLED, "size below the minimum")
                else:
                    live.look_again(event.ts)

    def cancel_all(self, ts: int, reason: str, orders: list[Order] | None = None) -> None:
        """Cancel every open order, or only the ones given, without the usual delay."""
        for live in list(self._live.values()):
            if orders is None or live.order in orders:
                self._finish(live, OrderState.CANCELLED, reason)

    def _delay(self, order: Order) -> int:
        return (self.latency_ms + order.instrument.extra_delay_ms) * MS_NS

    def _next_ts(self, to_ts: int) -> int:
        """The next moment something can happen, or to_ts if that comes first."""
        times = [to_ts]
        for live in self._live.values():
            if live.cancel_ts is not None:
                times.append(live.cancel_ts)
            if live.order.state is OrderState.PENDING:
                times.append(live.arrival_ts)
            elif live.watching:
                times += (live.watch_to, self._feeds[live.symbol].next_ts)
            else:
                self._find_minute(live, to_ts)
                if live.watch_from is not None:
                    times.append(live.watch_from)
        return min(times)

    def _step(self, ts: int) -> None:
        for live in list(self._live.values()):
            if live.watching and live.watch_to <= ts:
                self._stop_watching(live, ts)
        ready = []
        for live in self._live.values():
            if live.order.state is OrderState.PENDING and live.arrival_ts <= ts:
                self._arrive(live)
            if live.order.state is not OrderState.PENDING and not live.watching:
                self._find_minute(live, ts + 1)
                if live.watch_from is not None and live.watch_from <= ts:
                    live.watching = True
                    ready.append(live)
        moved = self._move_feeds(ts)
        ready += [live for live in self._live.values() if live.watching and live.symbol in moved and live not in ready]
        while ready:
            for live in sorted(ready, key=lambda live: (live.arrival_ts, live.order.id)):
                self._try_to_fill(live, ts)
            moved = self._move_feeds(ts)
            ready = [live for live in self._live.values() if live.watching and live.symbol in moved]
        for live in list(self._live.values()):
            if live.cancel_ts is not None and live.cancel_ts <= ts:
                self._finish(live, OrderState.CANCELLED, "cancelled by the strategy")

    def _move_feeds(self, ts: int) -> set[str]:
        moved = set()
        for instrument in {live.symbol: live.order.instrument for live in self._live.values() if live.watching}.values():
            if instrument.symbol not in self._feeds:
                self._feeds[instrument.symbol] = _Feed(self.stream, instrument)
            if self._feeds[instrument.symbol].move(ts):
                moved.add(instrument.symbol)
        return moved

    def _arrive(self, live: _Live) -> None:
        live.order.state = OrderState.WORKING
        if live.is_market:
            self._watch_as_market(live, live.arrival_ts)
        elif live.order.type is OrderType.LIMIT:
            self._place(live, live.arrival_ts)
        else:
            live.searched_to = live.arrival_ts

    def _place(self, live: _Live, ts: int) -> None:
        """Check a limit order that's new, or new to this session, because it may be able to trade straight away."""
        live.watch_from, live.watch_to = ts, _minute(ts) + MINUTE_NS
        live.searched_to = live.watch_to
        live.taking, live.first_miss = True, math.inf

    def _watch_as_market(self, live: _Live, start_ts: int) -> None:
        live.watch_from, live.watch_to = start_ts, start_ts + MARKET_ORDER_NS
        next_minute = _minute(start_ts) + MINUTE_NS
        if next_minute < live.watch_to and self.stream.next_open_ts(next_minute) != next_minute:
            live.watch_to, live.cut_by_close = next_minute, True

    def _stop_watching(self, live: _Live, ts: int) -> None:
        live.watching, live.watch_from = False, None
        if live.is_market:
            self._finish(live, OrderState.CANCELLED, "market closed" if live.cut_by_close else "no liquidity")
        elif live.trigger_at_end:
            live.triggered = True
            self._watch_as_market(live, self.stream.next_open_ts(ts))

    def _find_minute(self, live: _Live, to_ts: int) -> None:
        """Set when a waiting order next needs the book, if that's known from bars up to to_ts."""
        if live.watch_from is not None:
            return
        while not live.minutes and live.searched_to < to_ts:
            day = live.searched_to // DAY_NS * DAY_NS
            open_ts, low, high, session_opens = self._day_bars(live.order.instrument, day)
            end = day + DAY_NS
            if live.order.type is OrderType.LIMIT:
                if live.searched_to in session_opens:
                    self._place(live, live.searched_to)
                    return
                end = min([ts for ts in session_opens if ts > live.searched_to], default=end)
            later = (open_ts + INTERVAL_NS[self.bar_interval] > live.searched_to) & (open_ts < end)
            reached = _reached(live.order, low, high)
            hits, misses = open_ts[later & reached], open_ts[later & ~reached]
            for minute in np.unique(_minute(hits)).tolist():
                inside = hits[_minute(hits) == minute]
                live.minutes.append((int(inside[0]), int(inside[-1])))
            if len(misses):
                live.first_miss = min(live.first_miss, int(misses[0]))
            live.searched_to = end
        if live.minutes:
            first, last = live.minutes.popleft()
            live.watch_from, live.watch_to = max(first, live.arrival_ts), _minute(first) + MINUTE_NS
            # A bar that opened before the order arrived may have reached the stop before it, too.
            live.trigger_at_end = live.order.type is OrderType.STOP and last >= live.arrival_ts
            if live.first_miss < first:
                live.taking = False

    def _day_bars(self, instrument: Instrument, day: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
        """Open time, low and high of each bar, and when the market opened that day."""
        loaded_day, *columns = self._bars.get(instrument.symbol, (None,))
        if loaded_day != day:
            bars = self.stream.bars(instrument, day, day + DAY_NS, self.bar_interval)
            columns = [bars[name].to_numpy() for name in ("open_ts", "low", "high")]
            columns.append(_session_opens(self.stream, columns[0], day, day + DAY_NS))
            self._bars[instrument.symbol] = (day, *columns)
        return tuple(columns)

    def _try_to_fill(self, live: _Live, ts: int) -> None:
        order, feed = live.order, self._feeds[live.symbol]
        if feed.book is None:
            return
        if order.type is OrderType.STOP and not live.triggered:
            if not _reaches_stop(order, feed.book):
                return
            live.triggered = True
            self._watch_as_market(live, ts)
        if live.is_market:
            self._take(live, ts, feed)
        elif not live.taking:
            self._fill_waiting(live, ts, feed)
        elif feed.from_trades:
            self._take_from_trade(live, ts, feed)
        else:
            self._take(live, ts, feed)
            live.taking = False

    def _take(self, live: _Live, ts: int, feed: _Feed) -> None:
        """Trade with the book from the best price on, up to any limit."""
        order = live.order
        levels = feed.levels(order.side)
        for price, shown in levels.tolist():
            if order.limit_price is not None and not _within(order, price):
                break
            left = feed.left(order.side, price, shown)
            if left:
                feed.take(order.side, price, self._fill(live, ts, price, left, maker=False, label=feed.window.label))
            if live.order.id not in self._live:
                return
        if feed.window.label is FillLabel.QUOTE and len(levels):
            self._fill_beyond_quote(live, ts, feed.window, float(levels[0, 0]))

    def _fill_beyond_quote(self, live: _Live, ts: int, window: BookWindow, quote: float) -> None:
        """Estimate the price of whatever is larger than the quoted size."""
        order, sigma, volume = live.order, window.daily_sigma, window.daily_volume
        if not sigma or not volume:
            return
        direction = 1 if order.side is Side.BUY else -1
        size = min(order.remaining, MAX_IMPACT_SHARE * volume)
        if order.limit_price is not None:
            room = max(0.0, direction * (order.limit_price / quote - 1) / sigma)
            size = min(size, room**2 * volume)
        size = to_step(size, order.instrument.size_step)
        if size:
            price = quote * (1 + direction * sigma * math.sqrt(size / volume))
            self._fill(live, ts, price, size, maker=False, label=FillLabel.ESTIMATED)
        if live.is_market and order.id in self._live:
            self._finish(live, OrderState.CANCELLED, "over 1% of daily volume")

    def _take_from_trade(self, live: _Live, ts: int, feed: _Feed) -> None:
        """A new limit order without a book: trades show whether it can trade at once or has to wait."""
        order = live.order
        if len(feed.levels(order.side)):
            live.taking = _within(order, float(feed.levels(order.side)[0, 0]))
            if live.taking:
                self._take(live, ts, feed)
        else:
            live.taking = _past(order, feed.trade_price)

    def _fill_waiting(self, live: _Live, ts: int, feed: _Feed) -> None:
        order = live.order
        if feed.from_trades:
            levels = feed.book.asks if len(feed.book.asks) else feed.book.bids
            offers = levels.tolist() if _past(order, feed.trade_price) else []
        else:
            levels = feed.levels(order.side)
            offers = levels[_within(order, levels[:, 0])].tolist() if len(levels) and _within(order, levels[0, 0]) else []
        offers = [(price, feed.left(order.side, price, shown)) for price, shown in offers]
        size = add(0.0, *(left for _, left in offers))
        if not size:
            return
        filled = self._fill(live, ts, order.limit_price, size, maker=True, label=feed.window.label)
        for price, left in offers:
            part = min(left, filled)
            feed.take(order.side, price, part)
            filled = add(filled, -part)

    def _fill(self, live: _Live, ts: int, price: float, shown: float, maker: bool, label: FillLabel) -> float:
        """Fill as much as the size shown and the cash allow. Returns the size filled."""
        order = live.order
        wanted = self.portfolio.fit(order, to_step(min(shown, order.remaining), order.instrument.size_step))
        size = self._affordable(order, wanted, price, ts, maker)
        if size:
            fill = Fill(order.id, ts, price, size, self.fees.fee(order, size, price, ts, maker), maker, label)
            self.portfolio.apply_fill(order, fill)
            order.add_fill(fill)
            order.state = OrderState.PARTIALLY_FILLED
            self._fills.append(fill)
        if not order.remaining:
            self._finish(live, OrderState.FILLED)
        elif size < wanted:
            self._finish(live, OrderState.CANCELLED, "not enough cash")
        elif not self.portfolio.fit(order, order.remaining):
            self._finish(live, OrderState.CANCELLED, "size below the minimum")
        return size

    def _affordable(self, order: Order, size: float, price: float, ts: int, maker: bool) -> float:
        """The largest part of size that free cash can pay for, fee included."""

        def fits(size: float) -> bool:
            return not size or size <= self.portfolio.max_size(order, price, self.fees.fee(order, size, price, ts, maker) / size)

        def steps(count: int) -> float:
            return self.portfolio.fit(order, to_step(count * order.instrument.size_step, order.instrument.size_step))

        if fits(size):
            return size
        # Search, because a minimum commission makes the fee per share depend on the size.
        low, high = 0, round(size / order.instrument.size_step)
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if fits(steps(middle)) else (low, middle)
        return steps(low)

    def _finish(self, live: _Live, state: OrderState, reason: str | None = None) -> None:
        live.order.state, live.order.reason = state, reason
        del self._live[live.order.id]
        self.portfolio.release(live.order)


@dataclass(eq=False)
class _Live:
    """An open order, and the time it next needs the book: from watch_from until watch_to."""

    order: Order
    arrival_ts: int
    watch_from: int | None = None  # None until a waiting order has a minute worth checking
    watch_to: int = 0
    watching: bool = False
    taking: bool = True  # still trading with what the book shows, not yet waiting at its limit
    triggered: bool = False
    trigger_at_end: bool = False
    cut_by_close: bool = False
    cancel_ts: int | None = None
    minutes: deque[tuple[int, int]] = field(default_factory=deque)  # first and last bar that reached the price
    searched_to: int = 0
    first_miss: float = math.inf  # the first bar that stayed away from the price

    @property
    def symbol(self) -> str:
        return self.order.instrument.symbol

    @property
    def is_market(self) -> bool:
        return self.triggered or self.order.type is OrderType.MARKET

    def look_again(self, ts: int) -> None:
        """Start over from ts, because the order's prices changed."""
        self.watching = False
        if self.is_market:
            self.watch_from = None if self.watch_from is None else max(self.watch_from, ts)
        elif self.order.state is not OrderState.PENDING:
            self.watch_from, self.searched_to = None, ts
            self.minutes.clear()


class _Feed:
    """One instrument's order book as time moves forward, and what our orders have taken from it."""

    def __init__(self, stream: DataStream, instrument: Instrument) -> None:
        self.stream = stream
        self.instrument = instrument
        self.window: BookWindow | None = None
        self.book: BookSnapshot | None = None  # None while the book is unknown, or between two trades
        self.taken: dict[Side, dict[float, float]] = {side: {} for side in Side}  # by the side of the order that took it
        self._snapshots: Iterator[BookSnapshot] = iter(())
        self._next: BookSnapshot | None = None

    @property
    def from_trades(self) -> bool:
        return self.window.label is FillLabel.ESTIMATED

    @property
    def next_ts(self) -> int:
        return self._next.ts if self._next else self.window.end_ts

    @property
    def trade_price(self) -> float:
        return float((self.book.asks if len(self.book.asks) else self.book.bids)[0, 0])

    def move(self, ts: int) -> bool:
        """Bring the book up to ts, and say whether anything changed. Trades come one per call."""
        changed = self._open_window(_minute(ts))
        if self.from_trades:
            while self._next and self._next.ts < ts:
                self._apply_next()
            self.book = None
            if self._next and self._next.ts == ts:
                self._apply_next()
                return True
            return False
        while self._next and self._next.ts <= ts:
            self._apply_next()
            changed = True
        return changed

    def _open_window(self, minute: int) -> bool:
        if self.window and self.window.start_ts == minute:
            return False
        if self.window:
            self._follow_taken(minute)
        self._load(minute)
        return True

    def _load(self, minute: int) -> None:
        self.window = self.stream.book_window(self.instrument, minute, minute + MINUTE_NS)
        self.book = None
        self._snapshots = self.window.snapshots()
        self._next = next(self._snapshots, None)
        if self.from_trades or self._next is None:
            self._forget_taken()

    def _follow_taken(self, minute: int) -> None:
        """Read on up to minute, until every level we took from has disappeared."""
        if self.from_trades or minute - self.window.end_ts > MAX_SKIPPED_NS:
            self._forget_taken()
        while any(self.taken.values()):
            if self._next:
                self._apply_next()
            elif self.window.end_ts == minute:
                return
            elif self.stream.next_open_ts(self.window.end_ts) != self.window.end_ts:
                self._forget_taken()
            else:
                self._load(self.window.end_ts)

    def _apply_next(self) -> None:
        book, self._next = self._next, next(self._snapshots, None)
        self.book = book if len(book.bids) or len(book.asks) else None
        if self.from_trades or self.book is None:
            self._forget_taken()
            return
        for side, prices in self.taken.items():
            shown = self.levels(side)[:, 0]
            for price in [price for price in prices if price not in shown]:
                del prices[price]

    def _forget_taken(self) -> None:
        for prices in self.taken.values():
            prices.clear()

    def levels(self, side: Side) -> np.ndarray:
        """What an order on this side can trade with, best price first."""
        return self.book.asks if side is Side.BUY else self.book.bids

    def left(self, side: Side, price: float, shown: float) -> float:
        return max(0.0, add(shown, -self.taken[side].get(price, 0.0)))

    def take(self, side: Side, price: float, size: float) -> None:
        self.taken[side][price] = add(self.taken[side].get(price, 0.0), size)


def candidate_minutes(order: Order, stream: DataStream, from_ts: int, to_ts: int) -> list[int]:
    """The minutes where a limit or stop order that arrives at from_ts may need the book."""
    start, end = _minute(from_ts), _minute(to_ts - 1) + MINUTE_NS
    bars = stream.bars(order.instrument, start, end, "1m")
    minutes = set(bars["open_ts"][_reached(order, bars["low"].to_numpy(), bars["high"].to_numpy())].tolist())
    if order.type is OrderType.LIMIT:
        minutes.update([start, *_session_opens(stream, bars["open_ts"].to_numpy(), start, end)])
    return sorted(minutes)


def _session_opens(stream: DataStream, bar_opens: np.ndarray, start_ts: int, end_ts: int) -> list[int]:
    """When the market opened after having been closed. Only a minute without a bar can be closed."""
    opens, open_ts = [], 0
    for minute in np.setdiff1d(np.arange(start_ts, end_ts, MINUTE_NS), bar_opens).tolist():
        if minute >= open_ts:
            open_ts = stream.next_open_ts(minute)
            if minute < open_ts < end_ts:
                opens.append(open_ts)
    return opens


def _minute(ts):
    return ts // MINUTE_NS * MINUTE_NS


def _reached(order: Order, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Which bars came to the order's price, with some margin for limits because the book can move without a trade."""
    price = order.reference_price
    comes_down = (order.side is Side.BUY) == (order.type is OrderType.LIMIT)
    edge = low if comes_down else high
    margin = np.maximum(LIMIT_MARGIN_TICKS * order.instrument.tick_size, LIMIT_MARGIN * edge) if order.type is OrderType.LIMIT else 0.0
    return edge - margin <= price if comes_down else edge + margin >= price


def _within(order: Order, price):
    """At the limit or better."""
    return price <= order.limit_price if order.side is Side.BUY else price >= order.limit_price


def _past(order: Order, price: float) -> bool:
    """Better than the limit, not just at it."""
    return price < order.limit_price if order.side is Side.BUY else price > order.limit_price


def _reaches_stop(order: Order, book: BookSnapshot) -> bool:
    if order.side is Side.SELL:
        return len(book.bids) > 0 and book.bids[0, 0] <= order.stop_price
    return len(book.asks) > 0 and book.asks[0, 0] >= order.stop_price
