from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from backtester.data.base import MINUTE_NS, BookWindow, DataStream, Instrument, PositionEvent, WindowRequest
from backtester.fees import FeeModel
from backtester.fills import FillSimulator, Simulator
from backtester.orders import Order, OrderState, OrderType, Side
from backtester.portfolio import Portfolio, Position
from backtester.scan import ScanSimulator
from backtester.settings import Settings
from backtester.strategy import Context, Strategy

if TYPE_CHECKING:
    from backtester.cli import RunOptions

SEED = 0
FINISHED = (OrderState.FILLED, OrderState.CANCELLED, OrderState.REJECTED)
PRICES = ["open", "high", "low", "close"]


class RunError(RuntimeError):
    pass


class StrategyError(RuntimeError):
    """The strategy's own error is the cause."""


@dataclass
class RunResult:
    options: RunOptions
    orders: list[Order]
    equity: pd.Series  # one value per bar close, indexed by its nanosecond
    positions: dict[str, Position]  # still open at the end
    last_prices: dict[str, float]
    closed_pnl: dict[str, float]  # profit of each order or payout that closed a position
    events: list[PositionEvent]  # splits, dividends and payouts that hit a position
    periods_per_year: int
    notes: list[str]  # shown under "Run notes" in the report


class Engine:
    def __init__(
        self,
        new_strategy: Callable[[], Strategy],
        stream: DataStream,
        settings: Settings,
        options: RunOptions,
        progress: Callable[[str, float], None] = lambda stage, share: None,
    ) -> None:
        self.new_strategy = new_strategy
        self.stream = stream
        self.settings = settings
        self.options = options
        self._progress = progress
        self._bars: dict[str, pd.DataFrame] = {}
        self._instruments: dict[str, Instrument] = {}
        self._events: list[PositionEvent] = []
        self._used: set[tuple[str, int]] = set()  # symbol and minute of each book window the final run opened

    def run(self) -> RunResult:
        requests = self.scan()
        self._prefetch(requests)
        result = self.final_run()
        predicted = {
            (request.instrument.symbol, minute) for request in requests for minute in range(request.start_ts, request.end_ts, MINUTE_NS)
        }
        result.notes.insert(
            0,
            f"The scan predicted {len(predicted):,} one-minute order book windows. "
            f"The final run used {len(self._used):,}, and {len(self._used - predicted):,} of those weren't predicted.",
        )
        return result

    def scan(self) -> list[WindowRequest]:
        self._load()
        portfolio, fees = Portfolio(self.options.cash), FeeModel(self.settings)
        simulator = ScanSimulator(self.stream, portfolio, fees, self.options.latency_ms, self._bars)
        self._play(Pass(self._instruments, self._bars, portfolio, simulator), "Scan")
        return simulator.requests

    def final_run(self) -> RunResult:
        self._load()
        self._used = set()
        portfolio, fees = Portfolio(self.options.cash), FeeModel(self.settings)
        bar_interval = "1s" if self.options.interval == "1s" else "1m"
        simulator = FillSimulator(_WatchedStream(self.stream, self._used), portfolio, fees, self.options.latency_ms, bar_interval)
        run = Pass(self._instruments, self._bars, portfolio, simulator)
        self._play(run, "Final run")
        return RunResult(
            options=self.options,
            orders=run.orders,
            equity=pd.Series(run.equity, name="equity", dtype="float64"),
            positions=portfolio.positions,
            last_prices=run.prices,
            closed_pnl=portfolio.closed_pnl,
            events=run.events_hit,
            periods_per_year=self.stream.periods_per_year,
            notes=list(dict.fromkeys([*run.notes, *self.stream.notes])),
        )

    def _load(self) -> None:
        if self._bars:
            return
        start_ts, end_ts, bars = self.options.start_ts, self.options.end_ts, {}
        for symbol in self.options.symbols:
            instrument = self.stream.instrument(symbol)
            try:
                bars[symbol] = self.stream.bars(instrument, start_ts, end_ts, self.options.interval)
            except ValueError as error:
                raise RunError(str(error)) from error
            if bars[symbol].empty:
                raise RunError(f"No {self.options.interval} bars for {symbol} between --start and --end. Choose other dates or another symbol.")
            self._instruments[symbol] = instrument
            self._events += self.stream.position_events(instrument, start_ts, end_ts)
        self._events.sort(key=lambda event: event.ts)
        self._bars = bars

    def _prefetch(self, requests: list[WindowRequest]) -> None:
        size = max(32, math.ceil(len(requests) / 20))
        for first in range(0, len(requests), size):
            self._progress("Order books", first / len(requests))
            self.stream.prefetch(requests[first : first + size])
        self._progress("Order books", 1)

    def _play(self, run: Pass, stage: str) -> None:
        random.seed(SEED)
        np.random.seed(SEED)
        run.play(self.new_strategy(), self._events, self.options.end_ts, lambda share: self._progress(stage, share))


class Pass:
    """One trip through the bars, with its own account, orders and view of past prices."""

    def __init__(self, instruments: dict[str, Instrument], bars: dict[str, pd.DataFrame], portfolio: Portfolio, simulator: Simulator) -> None:
        self.instruments = instruments
        self.portfolio = portfolio
        self.simulator = simulator
        self.histories = {symbol: History(frame) for symbol, frame in bars.items()}
        self.prices: dict[str, float] = {}
        self.now = 0
        self.orders: list[Order] = []
        self.finished: list[Order] = []
        self.equity: dict[int, float] = {}
        self.events_hit: list[PositionEvent] = []
        self.notes: list[str] = []
        self._open: list[Order] = []
        self._buy_backs: set[int] = set()

    def play(self, strategy: Strategy, events: Iterable[PositionEvent], end_ts: int, progress: Callable[[float], None]) -> None:
        context = Context(self)
        waiting = list(reversed(list(events)))
        steps = np.unique(np.concatenate([history.close_ts for history in self.histories.values()])).tolist()
        for count, ts in enumerate(steps):
            if count % 1000 == 0:
                progress(count / len(steps))
            self._move_to(ts, waiting)
            for symbol, history in self.histories.items():
                if history.show(ts):
                    self.prices[symbol] = history.price
            # A bar that closes at the moment of an event still has the price from before it.
            while waiting and waiting[-1].ts == ts:
                self._apply(waiting.pop())
            self.equity[ts] = self.portfolio.equity(self.prices)
            self._buy_back_doubled_shorts()
            self.finished = [order for order in self._open if order.state in FINISHED]
            self._open = self.open_orders()
            try:
                strategy.on_bar(context)
            except Exception as error:
                raise StrategyError(f"The strategy failed at the bar that closed at {_utc(ts)}.") from error
        fills, hits = sum(len(order.fills) for order in self.orders), len(self.events_hit)
        self._move_to(end_ts, waiting)
        if sum(len(order.fills) for order in self.orders) > fills or len(self.events_hit) > hits:
            self.equity[end_ts] = self.portfolio.equity(self.prices)
        self.simulator.cancel_all(end_ts, "run ended")
        progress(1)

    def open_orders(self) -> list[Order]:
        return [order for order in self._open if order.state not in FINISHED]

    def place(self, symbol: str, side: Side, size: float, limit: float | None = None, stop: float | None = None) -> Order:
        if limit is not None and stop is not None:
            raise ValueError("Use limit or stop, not both.")
        for name, value in (("size", size), ("limit", limit), ("stop", stop)):
            if value is not None and not 0 < value < math.inf:
                raise ValueError(f"{name} must be a number above 0, not {value!r}.")
        if symbol not in self.prices:
            raise ValueError(f"{symbol} has no price yet.")
        order = Order(
            id=len(self.orders) + 1,
            instrument=self.instruments[symbol],
            side=side,
            type=OrderType.LIMIT if limit is not None else OrderType.STOP if stop is not None else OrderType.MARKET,
            size=float(size),
            detected_ts=self.now,
            signal_price=self.prices[symbol],
            limit_price=None if limit is None else float(limit),
            stop_price=None if stop is None else float(stop),
        )
        self.orders.append(order)
        self._open.append(order)
        self.simulator.submit(order)
        return order

    def _move_to(self, ts: int, waiting: list[PositionEvent]) -> None:
        """Fill orders up to ts, with splits, dividends and payouts applied on the way."""
        while waiting and waiting[-1].ts < ts:
            event = waiting.pop()
            self.simulator.advance(event.ts)
            self._apply(event)
        self.simulator.advance(ts)
        self.now = ts

    def _apply(self, event: PositionEvent) -> None:
        symbol, price = event.instrument.symbol, self.prices.get(event.instrument.symbol)
        if symbol in self.portfolio.positions:
            self.events_hit.append(event)
        self.simulator.apply_event(event, price if price is not None else math.nan)
        if price is None or event.kind == "settlement":
            return
        history = self.histories[symbol]
        if event.kind == "split":
            history.adjust(1 / event.value, event.value)
        else:
            history.adjust(1 - event.value / price, 1)
        self.prices[symbol] = history.price

    def _buy_back_doubled_shorts(self) -> None:
        """Twice the entry price uses up the cash locked behind a short."""
        for symbol, position in list(self.portfolio.positions.items()):
            if position.size >= 0 or self.prices[symbol] < 2 * position.avg_price:
                continue
            buys = [order for order in self.open_orders() if order.instrument.symbol == symbol and order.side is Side.BUY]
            if any(order.id in self._buy_backs for order in buys):
                continue
            # They hold a claim on the short, which the buy-back needs.
            self.simulator.cancel_all(self.now, "short bought back", buys)
            order = self.place(symbol, Side.BUY, -position.size)
            self._buy_backs.add(order.id)
            self.notes.append(f"The {symbol} short was bought back at {_utc(self.now)}, because the price had doubled since entry.")


class History:
    """One symbol's bars: which ones have closed, and their prices as they looked at the time."""

    def __init__(self, bars: pd.DataFrame) -> None:
        self.close_ts = bars["close_ts"].to_numpy()
        self.price = math.nan
        self._bars = bars
        self._closes = bars["close"].to_numpy()
        self._shown = 0

    def show(self, ts: int) -> bool:
        """Reveal every bar that closed by ts, and say whether there was a new one."""
        before = self._shown
        while self._shown < len(self.close_ts) and self.close_ts[self._shown] <= ts:
            self._shown += 1
        if self._shown > before:
            self.price = float(self._closes[self._shown - 1])
        return self._shown > before

    def last(self, count: int) -> pd.DataFrame:
        return self._bars.iloc[max(0, self._shown - count) : self._shown]

    def adjust(self, price_factor: float, size_factor: float) -> None:
        """Restate closed bars after a split or dividend. Later bars already trade at the new price."""
        bars = self._bars.copy()
        closed = bars.index[: self._shown]
        bars.loc[closed, PRICES] *= price_factor
        bars.loc[closed, "volume"] *= size_factor
        self._bars = bars
        self.price *= price_factor


class _WatchedStream:
    """Passes everything on, and records which order book windows were opened."""

    def __init__(self, stream: DataStream, used: set[tuple[str, int]]) -> None:
        self._stream = stream
        self._used = used

    def __getattr__(self, name: str):
        return getattr(self._stream, name)

    def book_window(self, instrument: Instrument, start_ts: int, end_ts: int) -> BookWindow:
        self._used.add((instrument.symbol, start_ts))
        return self._stream.book_window(instrument, start_ts, end_ts)


def _utc(ts: int) -> str:
    return f"{pd.Timestamp(ts):%Y-%m-%d %H:%M:%S} UTC"
