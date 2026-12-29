"""Candlestick viewer for the bars the backtester gets from each data source.

uv run python -m backtester.viewer crypto:BTCUSDT crypto:ETHUSDT --start 2026-12-10 --end 2026-12-12 --interval 15m
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

from backtester.data import open_stream
from backtester.data.base import INTERVAL_NS
from backtester.data.cache import DownloadError
from backtester.settings import Settings

SOURCES = ("crypto", "stocks", "polymarket")


def load(name: str, settings: Settings, start_ts: int, end_ts: int, interval: str) -> dict:
    source, _, symbol = name.partition(":")
    if source not in SOURCES or not symbol:
        raise ValueError(f"{name!r} should look like crypto:BTCUSDT, stocks:AAPL or polymarket:slug:YES.")
    if interval == "1s" and source != "crypto":
        raise ValueError("1s bars are for crypto only.")
    stream = open_stream(source, settings)
    bars = stream.bars(stream.instrument(symbol), start_ts, end_ts, interval)
    if bars.empty:
        raise ValueError(f"No bars for {name} in this range.")
    for note in stream.notes:
        print(note)
    times = np.datetime_as_string(bars["open_ts"].to_numpy().astype("datetime64[ns]"), unit="s")
    bad = (bars["low"] > bars[["open", "close"]].min(axis=1)) | (bars["high"] < bars[["open", "close"]].max(axis=1))
    return {
        "name": name,
        "time": [t.replace("T", " ") for t in times],
        **{column: bars[column].tolist() for column in ("open", "high", "low", "close", "volume")},
        "gaps": int((bars["open_ts"].diff() > INTERVAL_NS[interval]).sum()),
        "bad": int(bad.sum()),
    }


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Market data viewer</title>
<style>
body { margin: 0 auto; max-width: 1400px; padding: 16px; font: 14px system-ui, sans-serif; background: #fff; color: #17202a; }
.pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
select { font: inherit; padding: 4px; }
.chart { height: 420px; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid #ddd; padding: 6px 12px; text-align: right; }
</style></head><body>
<h1>Market data viewer</h1>
<p>Times are UTC. Click a candle to compare the values at that time.</p>
<div class="pair">
  <div><select id="a" aria-label="Left data"></select><p id="ia"></p><div id="ca" class="chart"></div></div>
  <div><select id="b" aria-label="Right data"></select><p id="ib"></p><div id="cb" class="chart"></div></div>
</div>
<h2>Values at one time</h2><p id="when">Click a candle above.</p><table id="values"></table>
<h2>Closing prices together</h2><p id="corr"></p><div id="both" class="chart"></div>
<script>__PLOTLY__</script>
<script>
const data = __DATA__;
const el = id => document.getElementById(id);
let picked = null;

function row(cells, tag) {
  const tr = el('values').insertRow();
  for (const text of cells) {
    const cell = document.createElement(tag || 'td');
    cell.textContent = text;
    tr.appendChild(cell);
  }
}

function compare() {
  if (!picked) return;
  el('when').textContent = picked;
  el('values').replaceChildren();
  row(['Data', 'Open', 'High', 'Low', 'Close', 'Volume'], 'th');
  for (const id of ['a', 'b']) {
    const d = data[el(id).value], i = d.time.indexOf(picked);
    row([d.name, ...['open', 'high', 'low', 'close', 'volume'].map(k => i < 0 ? 'no bar' : d[k][i])]);
  }
}

// Each side gets its own axis, so a 0 to 1 Polymarket price can sit next to a BTC price.
function together() {
  const [a, b] = ['a', 'b'].map(id => data[el(id).value]);
  const other = new Map(b.time.map((t, i) => [t, b.close[i]]));
  const shared = a.time.map((t, i) => [a.close[i], other.get(t)]).filter(pair => pair[1] !== undefined);
  const moves = shared.slice(1).map((pair, i) => [pair[0] - shared[i][0], pair[1] - shared[i][1]]);
  const mean = k => moves.reduce((sum, m) => sum + m[k], 0) / moves.length;
  const x = mean(0), y = mean(1);
  const total = f => moves.reduce((sum, m) => sum + f(m[0] - x, m[1] - y), 0);
  const r = total((p, q) => p * q) / Math.sqrt(total(p => p * p) * total((p, q) => q * q));
  el('corr').textContent = Number.isFinite(r)
    ? `Correlation of price changes: ${r.toFixed(2)}, from ${moves.length} changes between shared times.`
    : 'Not enough shared, changing bars to work out a correlation.';
  Plotly.react('both', [a, b].map((d, i) => ({x: d.time, y: d.close, name: d.name, mode: 'lines', yaxis: i ? 'y2' : 'y'})),
    {margin: {l: 60, r: 60, t: 10, b: 40}, xaxis: {type: 'date'}, yaxis: {title: {text: a.name}},
     yaxis2: {title: {text: b.name}, overlaying: 'y', side: 'right', showgrid: false},
     hovermode: 'x unified', showlegend: true, legend: {orientation: 'h'}}, {responsive: true});
}

function draw(id) {
  const d = data[el(id).value], chart = el('c' + id);
  el('i' + id).textContent = `${d.time.length} bars, ${d.time[0]} to ${d.time.at(-1)}. ` +
    `Gaps: ${d.gaps}. Bars with impossible high or low: ${d.bad}.`;
  Plotly.react(chart, [{type: 'candlestick', x: d.time, open: d.open, high: d.high, low: d.low, close: d.close, name: d.name}],
    {margin: {l: 60, r: 10, t: 10, b: 40}, xaxis: {type: 'date', rangeslider: {visible: false}}}, {responsive: true});
  compare();
}

for (const id of ['a', 'b']) {
  data.forEach((d, i) => el(id).add(new Option(d.name, i)));
  el(id).value = id === 'b' && data.length > 1 ? 1 : 0;
  el(id).onchange = () => { draw(id); together(); };
  draw(id);
  el('c' + id).on('plotly_click', event => {
    picked = data[el(id).value].time[event.points[0].pointNumber];
    compare();
  });
}

together();
</script></body></html>
"""


def write_page(data: list[dict], path: Path) -> None:
    # Without a "<", nothing in the data can end the script element early.
    text = json.dumps(data).replace("<", "\\u003c")
    path.write_text(PAGE.replace("__DATA__", text).replace("__PLOTLY__", get_plotlyjs()), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="View and compare bars as candlestick charts.")
    parser.add_argument("data", nargs="+", help="source:symbol, such as crypto:BTCUSDT")
    parser.add_argument("--start", required=True, help="first day, as YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="the day after the last day")
    parser.add_argument("--interval", default="15m", choices=list(INTERVAL_NS))
    parser.add_argument("--out", type=Path, default=Path("data_view.html"))
    args = parser.parse_args()
    try:
        start_ts, end_ts = (pd.Timestamp(day, tz="UTC").value for day in (args.start, args.end))
        if end_ts <= start_ts:
            raise ValueError("--end must be after --start.")
        settings = Settings.load()
        data = [load(name, settings, start_ts, end_ts, args.interval) for name in args.data]
    except (ValueError, DownloadError) as error:
        print(error, file=sys.stderr)
        return 1
    write_page(data, args.out)
    print(f"Saved {args.out}")
    webbrowser.open(args.out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())