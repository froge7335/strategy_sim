from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

import numpy as np
import pandas as pd

SECOND_NS = 1_000_000_000
MINUTE_NS = 60 * SECOND_NS
HOUR_NS = 60 * MINUTE_NS
DAY_NS = 24 * HOUR_NS
INTERVAL_NS = {
    "1s": SECOND_NS,
    "1m": MINUTE_NS,
    "5m": 5 * MINUTE_NS,
    "15m": 15 * MINUTE_NS,
    "1h": HOUR_NS,
    "1d": DAY_NS,
}

BAR_DTYPES = {
    "open_ts": "int64",
    "close_ts": "int64",
    "open": "float64",
    "high": "float64",
    "low": "float64",
    "close": "float64",
    "volume": "float64",
}
TRADE_DTYPES = {"ts": "int64", "price": "float64", "size": "float64", "buyer_took": "bool"}


class FillLabel(StrEnum):
    BOOK = "book"  # filled from a full order book
    QUOTE = "quote"  # filled within the best bid or ask size
    ESTIMATED = "estimated"  # price impact model, or past trades


@dataclass(frozen=True)
class Instrument:
    symbol: str  # as typed after --symbols
    source: str  # "crypto", "stocks" or "polymarket"
    venue_id: str  # the source's own ID, e.g. a Polymarket token ID
    tick_size: float  # smallest price step
    size_step: float  # smallest size step
    min_size: float
    shortable: bool
    min_value: float = 0.0  # smallest order value in dollars
    extra_delay_ms: int = 0  # Polymarket's own order delay
    fee_rate: float | None = None  # Polymarket's rate for this market


@dataclass(frozen=True)
class BookSnapshot:
    ts: int
    bids: np.ndarray  # rows of (price, size), best first
    asks: np.ndarray


@dataclass(frozen=True)
class BookWindow:
    instrument: Instrument
    start_ts: int
    end_ts: int
    label: FillLabel  # best label a fill from this window can get
    daily_sigma: float | None  # stocks only, for the price impact model
    daily_volume: float | None  # stocks only
    replay: Callable[[], Iterator[BookSnapshot]] = field(repr=False, compare=False)

    def snapshots(self) -> Iterator[BookSnapshot]:
        """An empty snapshot means the book is unknown until the next one."""
        return self.replay()


@dataclass(frozen=True)
class WindowRequest:
    instrument: Instrument
    start_ts: int
    end_ts: int


@dataclass(frozen=True)
class PositionEvent:
    instrument: Instrument
    ts: int
    kind: str  # "split", "dividend" or "settlement"
    value: float  # new shares per old share, cash per share, or payout per share


class DataStream(Protocol):
    name: str
    min_interval: str  # "1s" for crypto, "1m" for stocks and Polymarket
    periods_per_year: int  # 365 for crypto and Polymarket, 252 for stocks
    notes: list[str]  # shown under "Run notes" in the report

    def instrument(self, symbol: str) -> Instrument: ...

    def bars(self, instrument: Instrument, start_ts: int, end_ts: int, interval: str) -> pd.DataFrame: ...

    def book_window(self, instrument: Instrument, start_ts: int, end_ts: int) -> BookWindow: ...

    def prefetch(self, requests: list[WindowRequest]) -> None: ...

    def position_events(self, instrument: Instrument, start_ts: int, end_ts: int) -> list[PositionEvent]: ...

    def daily_closes(self, symbol: str, start_ts: int, end_ts: int) -> pd.Series: ...

    def next_open_ts(self, ts: int) -> int: ...


def empty_frame(dtypes: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in dtypes.items()})


def aggregate_bars(bars: pd.DataFrame, interval: str, origin_ts: int = 0) -> pd.DataFrame:
    """Combine short bars into longer ones that line up with origin_ts."""
    if bars.empty:
        return bars
    step = INTERVAL_NS[interval]
    open_ts = (bars["open_ts"] - origin_ts) // step * step + origin_ts
    grouped = bars.groupby(open_ts.rename("bucket"), sort=True).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")
    )
    grouped.insert(0, "open_ts", grouped.index)
    grouped.insert(1, "close_ts", grouped.index + step)
    return grouped.reset_index(drop=True).astype(BAR_DTYPES)


def trade_window(instrument: Instrument, start_ts: int, end_ts: int, trades: pd.DataFrame) -> BookWindow:
    """Stand in for a missing book: each trade shows its own price and size on the side that was taken."""
    inside = trades[(trades["ts"] >= start_ts) & (trades["ts"] < end_ts)]
    nothing = np.empty((0, 2))

    def replay() -> Iterator[BookSnapshot]:
        for ts, price, size, buyer_took in inside[list(TRADE_DTYPES)].itertuples(index=False, name=None):
            level = np.array([[price, size]])
            yield BookSnapshot(ts, nothing, level) if buyer_took else BookSnapshot(ts, level, nothing)

    return BookWindow(instrument, start_ts, end_ts, FillLabel.ESTIMATED, None, None, replay)
