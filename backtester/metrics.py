from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import exchange_calendars
import numpy as np
import pandas as pd

from backtester.data import open_stream
from backtester.data.base import DAY_NS, INTERVAL_NS, FillLabel
from backtester.orders import Order, OrderState, Side

if TYPE_CHECKING:
    from backtester.engine import RunResult
    from backtester.settings import Settings

# Below this, a spread between returns is only rounding.
NO_SPREAD = 1e-12


@dataclass(frozen=True)
class Benchmark:
    name: str
    closes: pd.Series  # one value per trading day, indexed by the nanosecond it closed
    periods_per_year: int


@dataclass(frozen=True)
class Metrics:  # None is shown as "n/a"
    total_return: float
    annualized_return: float | None
    volatility: float | None
    sharpe: float | None
    sortino: float | None
    max_drawdown: float
    alpha: float | None
    beta: float | None
    win_rate: float | None
    profit_factor: float | None
    total_fees: float
    avg_slippage_bps: float | None
    fill_rate: float | None
    estimated_share: float | None


def load_benchmark(name: str, settings: Settings, start_ts: int, end_ts: int) -> Benchmark | None:
    if name == "none":
        return None
    source, symbol = name.split(":", 1)
    stream = open_stream(source, settings)
    return Benchmark(symbol.upper(), stream.daily_closes(symbol, start_ts, end_ts), stream.periods_per_year)


def compute_metrics(result: RunResult, benchmark: Benchmark | None) -> Metrics:
    cash, final = result.options.cash, float(result.equity.iloc[-1])
    returns = daily_returns(result)
    alpha, beta = _alpha_and_beta(result, benchmark)
    accepted = [order for order in result.orders if order.state is not OrderState.REJECTED]
    fills = [(order, fill) for order in accepted for fill in order.fills]
    traded = sum(fill.size * fill.price for _, fill in fills)
    ordered = sum(order.size * order.signal_price for order in accepted)
    profits = [profit for profit in result.closed_pnl.values() if profit > 0]
    losses = [-profit for profit in result.closed_pnl.values() if profit < 0]
    return Metrics(
        total_return=final / cash - 1,
        annualized_return=_annualized_return(result, final / cash) if len(returns) > 1 else None,
        volatility=_spread(returns) * math.sqrt(result.periods_per_year) if len(returns) > 1 else None,
        sharpe=_per_year(returns, _spread(returns), result.periods_per_year) if len(returns) > 1 else None,
        sortino=_per_year(returns, math.sqrt(np.mean(np.minimum(returns, 0) ** 2)), result.periods_per_year) if len(returns) > 1 else None,
        max_drawdown=_max_drawdown(np.append(cash, result.equity.to_numpy())),
        alpha=alpha,
        beta=beta,
        win_rate=len(profits) / len(result.closed_pnl) if result.closed_pnl else None,
        profit_factor=sum(profits) / sum(losses) if losses else None,
        total_fees=sum(fill.fee for _, fill in fills),
        avg_slippage_bps=sum(slippage_bps(order, fill.price) * fill.size * fill.price for order, fill in fills) / traded if traded else None,
        fill_rate=sum(order.filled * order.signal_price for order in accepted) / ordered if ordered else None,
        estimated_share=sum(fill.size * fill.price for _, fill in fills if fill.label is FillLabel.ESTIMATED) / traded if traded else None,
    )


def daily_returns(result: RunResult) -> np.ndarray:
    """One return per day: every UTC day for crypto and Polymarket, every New York session for stocks."""
    returns = _returns(np.append(result.options.cash, _equity_at(result, _day_ends(result))))
    return returns[~np.isnan(returns)]


def slippage_bps(order: Order, price: float) -> float:
    """How much worse than the signal price this was. Negative means it was better."""
    direction = 1 if order.side is Side.BUY else -1
    return direction * (price / order.signal_price - 1) * 10_000


def _day_ends(result: RunResult) -> np.ndarray:
    start_ts, end_ts = result.options.start_ts, result.options.end_ts
    if result.options.data == "stocks":
        closes = exchange_calendars.get_calendar("XNYS").closes.to_numpy(dtype="datetime64[ns]").astype("int64")
        ends = closes[(closes > start_ts) & (closes <= end_ts)]
    else:
        ends = np.append(np.arange((start_ts // DAY_NS + 1) * DAY_NS, end_ts, DAY_NS), end_ts)
    # Whatever still happens after the last close belongs to the last day.
    ends[-1:] = end_ts
    return ends


def _equity_at(result: RunResult, times: np.ndarray) -> np.ndarray:
    """The account's value at each time, which is the starting cash until the first bar closes."""
    position = np.searchsorted(result.equity.index.to_numpy(dtype="int64"), times, side="right")
    return np.append(result.options.cash, result.equity.to_numpy())[position]


def _returns(values: np.ndarray) -> np.ndarray:
    """Each value's change from the one before, or nan once there was nothing left to lose."""
    before, after = values[:-1], values[1:]
    return np.divide(after, before, out=np.full(len(before), np.nan), where=before > 0) - 1


def _alpha_and_beta(result: RunResult, benchmark: Benchmark | None) -> tuple[float | None, float | None]:
    """Compares changes between the benchmark's own closes, so a closed market is never set against an open one."""
    if benchmark is None:
        return None, None
    times = benchmark.closes.index.to_numpy(dtype="int64")
    if result.options.data != "stocks":
        # A long bar can still be open when the benchmark closes.
        step = INTERVAL_NS[result.options.interval]
        times = -(-times // step) * step
    ours = _returns(_equity_at(result, times))
    theirs = _returns(benchmark.closes.to_numpy(dtype="float64"))[~np.isnan(ours)]
    ours = ours[~np.isnan(ours)]
    if len(ours) < 2 or _spread(theirs) < NO_SPREAD:
        return None, None
    beta = float(np.cov(ours, theirs)[0, 1] / np.var(theirs, ddof=1))
    return float((ours.mean() - beta * theirs.mean()) * benchmark.periods_per_year), beta


def _annualized_return(result: RunResult, growth: float) -> float | None:
    if result.equity.min() <= 0:
        return -1.0
    days = (result.options.end_ts - result.options.start_ts) / DAY_NS
    try:
        return growth ** (365.25 / days) - 1
    except OverflowError:
        return None


def _spread(returns: np.ndarray) -> float:
    return float(np.std(returns, ddof=1))


def _per_year(returns: np.ndarray, risk: float, periods: int) -> float | None:
    return float(returns.mean() / risk * math.sqrt(periods)) if risk > NO_SPREAD else None


def _max_drawdown(values: np.ndarray) -> float:
    return float((values / np.maximum.accumulate(values)).min() - 1)
