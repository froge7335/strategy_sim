from __future__ import annotations

import importlib.util
import inspect
import sys
from abc import ABC, abstractmethod
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from backtester.orders import Order, Side

if TYPE_CHECKING:
    from backtester.engine import Pass

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class Strategy(ABC):
    @abstractmethod
    def on_bar(self, ctx: Context) -> None: ...


class Context:
    """What a strategy can see and do at a bar's close."""

    def __init__(self, run: Pass) -> None:
        self._run = run
        self.symbols = list(run.instruments)

    @property
    def now(self) -> datetime:
        """UTC, the close time of the newest bar."""
        return EPOCH + timedelta(microseconds=self._run.now // 1000)

    @property
    def cash(self) -> float:
        """Cash free to spend right now."""
        return max(0.0, self._run.portfolio.available_cash())

    @property
    def equity(self) -> float:
        """Cash plus positions at the latest prices."""
        return self._run.portfolio.equity(self._run.prices)

    def bars(self, symbol: str, count: int) -> pd.DataFrame:
        """The last `count` closed bars, newest last."""
        return self._run.histories[symbol].last(count)

    def price(self, symbol: str) -> float:
        """The latest close, or nan before the first bar."""
        return self._run.histories[symbol].price

    def position(self, symbol: str) -> float:
        """Negative means short."""
        position = self._run.portfolio.positions.get(symbol)
        return position.size if position else 0.0

    def buy(self, symbol: str, size: float, limit: float | None = None, stop: float | None = None) -> Order:
        return self._run.place(symbol, Side.BUY, size, limit, stop)

    def sell(self, symbol: str, size: float, limit: float | None = None, stop: float | None = None) -> Order:
        """Open sell orders claim the shares you hold. Selling more than what's left unclaimed opens a short.

        So keep one exit order per position. To replace it, cancel it and wait until it's gone from open_orders.
        """
        return self._run.place(symbol, Side.SELL, size, limit, stop)

    def cancel(self, order: Order) -> None:
        """Takes effect after the order delay, so the order can still fill before then."""
        self._run.simulator.cancel(order, self._run.now)

    def open_orders(self, symbol: str | None = None) -> list[Order]:
        return [order for order in self._run.open_orders() if symbol in (None, order.instrument.symbol)]

    def finished_orders(self) -> list[Order]:
        """Orders filled, cancelled or rejected since the last on_bar."""
        return list(self._run.finished)


class StrategyFileError(ValueError):
    pass


def load_strategy(path: Path, source: bytes | None = None) -> type[Strategy]:
    """Run the file from the top. Give its source to leave out any edits made since."""
    spec = importlib.util.spec_from_file_location(f"strategy_file_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        exec(spec.loader.source_to_code(path.read_bytes() if source is None else source, str(path)), vars(module))
    except Exception as error:
        raise StrategyFileError(f"{path} couldn't be loaded: {type(error).__name__}: {error}") from error
    found = [
        item
        for item in vars(module).values()
        if inspect.isclass(item) and issubclass(item, Strategy) and item.__module__ == spec.name and not inspect.isabstract(item)
    ]
    if len(found) != 1:
        names = f"has {len(found)}: {', '.join(item.__name__ for item in found)}" if found else "has none"
        raise StrategyFileError(f"{path} must contain exactly one Strategy class with an on_bar method, but it {names}.")
    required = [
        parameter.name
        for parameter in inspect.signature(found[0]).parameters.values()
        if parameter.default is parameter.empty and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
    ]
    if required:
        raise StrategyFileError(f"{path}: {found[0].__name__} must work without arguments, but it needs {', '.join(required)}. Use class attributes.")
    return found[0]
