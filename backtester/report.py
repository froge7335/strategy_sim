from __future__ import annotations

import json
import math
from collections.abc import Iterable
from fractions import Fraction
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

from backtester.data.base import DAY_NS, FillLabel, Instrument, PositionEvent
from backtester.metrics import Benchmark, Metrics, daily_returns, slippage_bps
from backtester.orders import OrderState

if TYPE_CHECKING:
    from backtester.engine import RunResult

CHART_POINTS = 2000
FEW_DAYS = 30
MOST_TICKS, FEWEST_TICKS, EVEN_TICKS = 15, 8, 12
SHORT_STEPS = "1min 2min 5min 10min 15min 30min 1h 2h 3h 4h 6h 12h 1D 2D 3D 4D 5D 7D 14D 21D".split()
LONG_STEPS = "MS 2MS 3MS 6MS YS 2YS 5YS 10YS".split()
LEAST_EXACT_FIRST = (FillLabel.ESTIMATED, FillLabel.QUOTE, FillLabel.BOOK)

Cell = str | tuple[str, str]  # text, or text and its CSS class


def write_report(result: RunResult, metrics: Metrics, benchmark: Benchmark | None, path: Path) -> Path:
    path.write_text(_page(result, metrics, benchmark), encoding="utf-8")
    return path


def axis_ticks(start_ts: int, end_ts: int, zone: str = "UTC") -> list[int]:
    """Between 8 and 15 times, on the smallest round step that allows it."""
    start, end = (pd.Timestamp(ts, tz=zone).tz_localize(None) for ts in (start_ts, end_ts))
    for step in [step for step in SHORT_STEPS if (end - start) / pd.Timedelta(step) <= MOST_TICKS] + LONG_STEPS:
        times = pd.date_range(start.normalize(), end, freq=step, unit="ns")
        times = times.tz_localize(zone, ambiguous=np.ones(len(times), dtype=bool), nonexistent="shift_forward").asi8
        times = times[(times >= start_ts) & (times <= end_ts)]
        if len(times) <= MOST_TICKS:
            break
    if len(times) < FEWEST_TICKS:
        times = np.linspace(start_ts, end_ts, EVEN_TICKS).astype("int64")
    return times.tolist()


def _page(result: RunResult, metrics: Metrics, benchmark: Benchmark | None) -> str:
    options = result.options
    zone, clock = ("America/New_York", "New York") if options.data == "stocks" else ("UTC", "UTC")
    name = options.strategy_path.stem
    facts = {
        "Strategy": str(options.strategy_path),
        "Source": options.data,
        "Symbols": ", ".join(options.symbols),
        "Dates": f"{_day(options.start_ts, zone)} to {_day(options.end_ts - 1, zone)}",
        "Starting cash": _money(options.cash),
        "Final equity": _money(result.equity.iloc[-1]),
    }
    lines = _lines(result, benchmark)
    body = [
        f"<h1>{escape(name)}</h1><dl class='facts'>{''.join(f'<div><dt>{fact}</dt><dd>{escape(value)}</dd></div>' for fact, value in facts.items())}</dl>",
        f"<h2>Metrics</h2>{_tiles(metrics, benchmark)}{_short_run_warning(result)}",
        f"<h2>Equity</h2>{_legend(lines, options.cash)}<div id='chart' role='img' aria-label='Account value over time'></div>",
        f"<h2>Trade log</h2>{_estimates(result, metrics)}{_trade_log(result, zone, clock)}",
        f"<h2>Orders that didn't fill completely</h2>{_unfilled(result, zone, clock)}",
        f"<h2>Open positions</h2>{_positions(result)}",
        f"<h2>Splits, dividends and payouts</h2>{_events(result, zone, clock)}",
        f"<h2>Run notes</h2>{_notes(result, benchmark)}",
    ]
    ticks = axis_ticks(options.start_ts, options.end_ts, zone)
    chart = {
        "lines": [{"name": escape(name), "x": _local(line.index, zone), "y": line.round(2).tolist()} for name, line in lines],
        "range": _local([options.start_ts, options.end_ts], zone),
        "ticks": _local(ticks, zone),
        "labels": _tick_labels(ticks, zone),
    }
    return PAGE.format(
        title=escape(f"{name} backtest"),
        style=STYLE,
        body="\n".join(f"<section>{section}</section>" for section in body),
        # Without a "<", nothing in the data can end the script element early.
        chart=json.dumps(chart).replace("<", "\\u003c"),
        plotly=get_plotlyjs(),
        script=SCRIPT,
    )


# Metrics


def _tiles(metrics: Metrics, benchmark: Benchmark | None) -> str:
    against = f" against {benchmark.name}" if benchmark else ""
    tiles = {
        "Total return": _percent(metrics.total_return, signed=True),
        "Annualized return": _percent(metrics.annualized_return, signed=True),
        "Volatility": _percent(metrics.volatility),
        "Sharpe ratio": _ratio(metrics.sharpe),
        "Sortino ratio": _ratio(metrics.sortino),
        "Max drawdown": _percent(metrics.max_drawdown),
        f"Alpha{against}": _percent(metrics.alpha, signed=True),
        f"Beta{against}": _ratio(metrics.beta),
        "Win rate": _percent(metrics.win_rate),
        "Profit factor": _ratio(metrics.profit_factor),
        "Total fees": _money(metrics.total_fees),
        "Average slippage": "n/a" if metrics.avg_slippage_bps is None else f"{metrics.avg_slippage_bps:z,.2f} bps",
        "Fill rate": _percent(metrics.fill_rate),
        "Estimated fills": _percent(metrics.estimated_share),
    }
    return f"<dl class='tiles'>{''.join(f'<div><dt>{escape(label)}</dt><dd>{value}</dd></div>' for label, value in tiles.items())}</dl>"


def _short_run_warning(result: RunResult) -> str:
    days = len(daily_returns(result))
    if days >= FEW_DAYS:
        return ""
    return (
        f"<p class='warning'>This run has only {_count(days, 'daily return')}. Annualized return, volatility, Sharpe, Sortino, "
        f"alpha and beta aren't reliable with fewer than {FEW_DAYS}.</p>"
    )


# Chart


def _lines(result: RunResult, benchmark: Benchmark | None) -> list[tuple[str, pd.Series]]:
    """The account, and the same cash in the benchmark from its first close on."""
    lines = [(result.options.strategy_path.stem, result.equity)]
    if benchmark and len(benchmark.closes):
        lines.append((benchmark.name, benchmark.closes / benchmark.closes.iloc[0] * result.options.cash))
    start = pd.Series({result.options.start_ts: result.options.cash})
    values = [pd.concat([start, line[line.index > result.options.start_ts]]) for _, line in lines]
    # Every line gets a value at the same times, so hovering compares them exactly.
    times = np.unique(np.concatenate([_thin(line).index for line in values]))
    return [(name, line.reindex(times, method="ffill")) for (name, _), line in zip(lines, values)]


def _thin(values: pd.Series) -> pd.Series:
    """About 2,000 points, with the high and low of every stretch."""
    if len(values) <= CHART_POINTS:
        return values
    stretches = values.reset_index(drop=True).groupby(np.arange(len(values)) * (CHART_POINTS // 2) // len(values))
    return values.iloc[np.unique([0, *stretches.idxmin(), *stretches.idxmax(), len(values) - 1])]


def _legend(lines: list[tuple[str, pd.Series]], cash: float) -> str:
    items = [
        f"<li><span class='key line-{number}'></span>{escape(name)} <b>{_money(line.iloc[-1])}</b> {_percent(line.iloc[-1] / cash - 1, signed=True)}</li>"
        for number, (name, line) in enumerate(lines, start=1)
    ]
    return f"<ul class='legend'>{''.join(items)}</ul>"


def _tick_labels(ticks: list[int], zone: str) -> list[str]:
    span = ticks[-1] - ticks[0]
    times = [pd.Timestamp(ts, tz=zone) for ts in ticks]
    if span > 300 * DAY_NS:
        return [f"{time:%b %Y}" for time in times]
    if span <= DAY_NS + DAY_NS // 24:
        return [f"{time:%H:%M}" for time in times]
    exact = any(time != time.normalize() for time in times) and span < 12 * DAY_NS
    return [f"{time:%b} {time.day}{time:, %H:%M}" if exact else f"{time:%b} {time.day}" for time in times]


# Tables


def _trade_log(result: RunResult, zone: str, clock: str) -> str:
    rows = []
    for order in result.orders:
        if not order.fills:
            continue
        price = sum(fill.price * fill.size for fill in order.fills) / sum(fill.size for fill in order.fills)
        label = next(label for label in LEAST_EXACT_FIRST if any(fill.label is label for fill in order.fills))
        rows.append(
            [
                _time(order.detected_ts, zone),
                _time(order.fills[-1].ts, zone),
                order.instrument.symbol,
                order.side.capitalize(),
                (_size(order.filled), "number"),
                (_price(price, order.instrument), "number"),
                (f"${sum(fill.fee for fill in order.fills):,.4f}", "number"),
                (f"{slippage_bps(order, price):z,.2f}", "number"),
                (str(label), "estimated" if label is FillLabel.ESTIMATED else ""),
            ]
        )
    headers = [f"Detected ({clock})", f"Filled ({clock})", "Symbol", "Side", "Size", "Price", "Fee", "Slippage (bps)", "Fill"]
    return _table(headers, rows, "No order was filled.")


def _estimates(result: RunResult, metrics: Metrics) -> str:
    traded = [order for order in result.orders if order.fills]
    if not traded:
        return ""
    estimated = sum(any(fill.label is FillLabel.ESTIMATED for fill in order.fills) for order in traded)
    if estimated:
        verb = "was" if estimated == 1 else "were"
        summary = (
            f"<p class='warning'>{estimated:,} of {_count(len(traded), 'filled order')} {verb} filled at least partly at an <b>estimated</b> price, "
            f"not from recorded orders or quotes. That's {_percent(metrics.estimated_share)} of the traded value.</p>"
        )
    else:
        summary = "<p>No fill was estimated. Every one comes from recorded orders or quotes.</p>"
    return (
        f"{summary}<p class='hint'>Fill shows the least exact source in each order: <b>book</b> is a full order book, <b>quote</b> is the best bid or ask, and "
        "<b>estimated</b> is a price impact formula or past trades. Positive slippage means the fill was worse than the price that caused the order. "
        "100 bps is 1%.</p>"
    )


def _unfilled(result: RunResult, zone: str, clock: str) -> str:
    rows = [
        [
            _time(order.detected_ts, zone),
            order.instrument.symbol,
            order.side.capitalize(),
            order.type.capitalize(),
            (_size(order.size), "number"),
            (_size(order.filled), "number"),
            order.state.capitalize(),
            reason[:1].upper() + reason[1:],
        ]
        for order in result.orders
        if order.state is not OrderState.FILLED
        for reason in [order.reason or ""]
    ]
    return _table([f"Detected ({clock})", "Symbol", "Side", "Type", "Size", "Filled", "State", "Reason"], rows, "Every order filled completely.")


def _positions(result: RunResult) -> str:
    rows = []
    instruments = {order.instrument.symbol: order.instrument for order in result.orders}
    for symbol, position in result.positions.items():
        price = result.last_prices[symbol]
        profit = position.size * (price - position.avg_price) - position.entry_fees
        entry, last = (_price(value, instruments.get(symbol)) for value in (position.avg_price, price))
        cells = [_size(position.size), entry, last, _money(position.size * price), _money(profit)]
        rows.append([symbol, *((cell, "number") for cell in cells)])
    return _table(["Symbol", "Size", "Average entry", "Last price", "Value", "Profit after entry fees"], rows, "Nothing was still open at the end.")


def _events(result: RunResult, zone: str, clock: str) -> str:
    rows = [[_time(event.ts, zone), event.instrument.symbol, _event(event)] for event in result.events]
    return _table([f"Time ({clock})", "Symbol", "Event"], rows, "None happened to a position you held.")


def _event(event: PositionEvent) -> str:
    if event.kind == "split":
        # A reverse split is a small fraction, which only stays exact the other way up.
        more, fewer = Fraction(max(event.value, 1 / event.value)).limit_denominator(1000).as_integer_ratio()
        return f"{more}-for-{fewer} split" if event.value >= 1 else f"{fewer}-for-{more} split"
    if event.kind == "dividend":
        return f"Dividend of ${event.value:g} a share"
    return f"Paid out ${event.value:g} a share"


def _table(headers: list[str], rows: Iterable[list[Cell]], empty: str) -> str:
    rows = list(rows)
    if not rows:
        return f"<p>{escape(empty)}</p>"
    styles = [cell[1] if isinstance(cell, tuple) else "" for cell in rows[0]]
    head = "".join(f"<th{' class=number' if style == 'number' else ''}>{escape(header)}</th>" for header, style in zip(headers, styles))
    lines = [f"<tr>{''.join(_cell(cell) for cell in row)}</tr>" for row in rows]
    return f"<div class='scroll' tabindex='0'><table><thead><tr>{head}</tr></thead><tbody>{''.join(lines)}</tbody></table></div>"


def _cell(cell: Cell) -> str:
    text, style = cell if isinstance(cell, tuple) else (cell, "")
    return f"<td class={style}>{escape(text)}</td>" if style else f"<td>{escape(text)}</td>"


# Notes


def _notes(result: RunResult, benchmark: Benchmark | None) -> str:
    options = result.options
    notes = [f"Options: {options.interval} bars, {options.latency_ms:,} ms order delay, benchmark {options.benchmark}.", *result.notes]
    if benchmark and not len(benchmark.closes):
        notes.append(f"{benchmark.name} had no closing price during this run, so there's nothing to compare with.")
    return f"<ul>{''.join(f'<li>{escape(note)}</li>' for note in notes)}</ul>"


# Text


def _money(value: float) -> str:
    return f"{'-' if round(value, 2) < 0 else ''}${abs(value):,.2f}"


def _percent(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    if value > 10_000:
        return "over 1,000,000%"
    return f"{value:{'+' if signed else ''}z,.2%}"


def _ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:z,.2f}"


def _size(value: float) -> str:
    return f"{value:,.9f}".rstrip("0").rstrip(".")


def _price(value: float, instrument: Instrument | None = None) -> str:
    """To the instrument's price step, with up to two more digits because it can be an average."""
    places = max(2, math.ceil(-math.log10(instrument.tick_size))) if instrument else 2
    text = f"{value:,.{places + 2}f}"
    return text[:-2] if text.endswith("00") else text.removesuffix("0")


def _count(number: int, thing: str) -> str:
    return f"{number:,} {thing}{'' if number == 1 else 's'}"


def _day(ts: int, zone: str) -> str:
    return f"{pd.Timestamp(ts, tz=zone):%Y-%m-%d}"


def _time(ts: int, zone: str) -> str:
    return f"{pd.Timestamp(ts, tz=zone).tz_localize(None).isoformat(sep=' ', timespec='milliseconds')}"


def _local(times: Iterable[int], zone: str) -> list[str]:
    """Clock times as Plotly reads them, which has no time zones of its own."""
    times = pd.DatetimeIndex(np.asarray(times, dtype="datetime64[ns]"), tz="UTC").tz_convert(zone).tz_localize(None)
    return np.datetime_as_string(times.to_numpy(), unit="ms").tolist()


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{style}</style>
</head>
<body>
<main>
{body}
</main>
<script type="application/json" id="chart-data">{chart}</script>
<script>{plotly}</script>
<script>{script}</script>
</body>
</html>
"""

STYLE = """
:root {
  color-scheme: light dark;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --muted: #666666; --rule: #e7e7e7; --axis: #c2c2c2;
  --line-1: #257de0; --line-2: #666666; --mark: #fbb315; --mark-fill: #fff6dd;
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --muted: #9c9c9c; --rule: #303030; --axis: #474747;
    --line-1: #338ced; --line-2: #9c9c9c; --mark-fill: #33290f;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1240px; margin: 0 auto; padding: 24px 16px 64px; }
section { background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; padding: 20px; margin-bottom: 16px; }
h1 { margin: 0 0 12px; font-size: 26px; overflow-wrap: anywhere; }
h2 { margin: 0 0 12px; font-size: 18px; }
p { margin: 0 0 12px; max-width: 90ch; }
section > :last-child { margin-bottom: 0; }
dl, dd, ul { margin: 0; }
dt, .hint { color: var(--muted); font-size: 13px; }
dd { overflow-wrap: anywhere; }
.facts { display: flex; flex-wrap: wrap; gap: 12px 32px; }
.tiles { display: grid; grid-template-columns: repeat(7, 1fr); gap: 20px 16px; }
.tiles dd { font-size: 20px; font-weight: 600; }
.warning { background: var(--mark-fill); border-left: 3px solid var(--mark); padding: 8px 12px; }
.tiles + .warning { margin: 20px 0 0; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 24px; padding: 0; list-style: none; }
.key { display: inline-block; width: 18px; height: 3px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }
.line-1 { background: var(--line-1); }
.line-2 { background: var(--line-2); }
#chart { height: 420px; }
.scroll { max-height: 560px; overflow: auto; border: 1px solid var(--rule); border-radius: 6px; }
table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { padding: 6px 12px; text-align: left; white-space: nowrap; border-bottom: 1px solid var(--rule); }
th { position: sticky; top: -1px; background: var(--surface); color: var(--muted); font-weight: 600; }
tr:last-child td { border-bottom: 0; }
.number { text-align: right; }
.estimated { background: var(--mark-fill); box-shadow: inset 3px 0 var(--mark); }
section ul:not(.legend) { padding-left: 20px; }
li { overflow-wrap: anywhere; }
@media (max-width: 1000px) { .tiles { grid-template-columns: repeat(4, 1fr); } }
@media (max-width: 600px) { section { padding: 16px; } .tiles { grid-template-columns: repeat(2, 1fr); } #chart { height: 360px; } }
"""

SCRIPT = """
const data = JSON.parse(document.getElementById('chart-data').textContent);
const chart = document.getElementById('chart');
const ticks = {tickmode: 'array', tickvals: data.ticks, ticktext: data.labels};
const color = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function draw() {
  const lines = data.lines.map((line, number) => ({
    x: line.x, y: line.y, name: line.name, type: 'scatter', mode: 'lines',
    line: {color: color(`--line-${number + 1}`), width: 2, shape: 'hv'}, hovertemplate: '%{y:$,.2f}',
  }));
  const axis = {gridcolor: color('--rule'), linecolor: color('--axis'), zeroline: false};
  Plotly.react(chart, lines, {
    xaxis: {...axis, ...ticks, type: 'date', range: [...data.range], showgrid: false, showline: true, automargin: true, hoverformat: '%Y-%m-%d %H:%M:%S'},
    yaxis: {...axis, tickprefix: '$', tickformat: ',.2~f', automargin: true},
    showlegend: false, hovermode: 'x unified', hoverdistance: -1,
    margin: {l: 16, r: 44, t: 32, b: 32},
    modebar: {bgcolor: 'rgba(0,0,0,0)', color: color('--muted'), activecolor: color('--ink')},
    font: {family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12, color: color('--muted')},
    hoverlabel: {bgcolor: color('--surface'), bordercolor: color('--axis'), font: {color: color('--ink')}},
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    // Plotly's share button would upload the results to its website.
  }, {responsive: true, displaylogo: false, showSendToCloud: false, plotlyServerURL: '', modeBarButtonsToRemove: ['select2d', 'lasso2d']});
}

draw();
// The fixed dates only suit the whole run, so Plotly picks its own while zoomed in.
chart.on('plotly_relayout', () => {
  const whole = data.range.every((end, number) => Math.abs(new Date(end) - new Date(chart.layout.xaxis.range[number])) < 1000);
  const mode = whole ? 'array' : 'auto';
  if (chart.layout.xaxis.tickmode !== mode) Plotly.relayout(chart, {'xaxis.tickmode': mode});
});
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
"""
