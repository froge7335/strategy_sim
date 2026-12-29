"""Polymarket BTC 15-minute Up/Down odds next to BTC prices and the Chainlink 60-second TWAP. Times are UTC.

uv run python -m backtester.btc15m --start "2026-12-27 12:00" --hours 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from pathlib import Path

import pandas as pd
from plotly.offline import get_plotlyjs

from backtester.data.base import MINUTE_NS, SECOND_NS
from backtester.data.cache import Downloader, DownloadError
from backtester.data.crypto import CryptoStream
from backtester.data.polymarket import PolymarketStream

EVENTS_URL = "https://gamma-api.polymarket.com/events"
WINDOW_NS = 15 * MINUTE_NS
TWAP_FROM = pd.Timestamp("2026-08-07", tz="UTC").value  # before this, markets didn't settle on the TWAP


def official_twap(api: Downloader, slug: str) -> tuple[float | None, float | None]:
    """The Chainlink 60-second TWAP at the window's start and end, as Polymarket published it."""
    response = api.get(EVENTS_URL, {"slug": slug})
    events = response.json() if response else []
    details = (events[0].get("eventMetadata") if events else None) or {}
    start, end = details.get("priceToBeat"), details.get("finalPrice")
    return (None if start is None else float(start)), (None if end is None else float(end))


def load_window(start: int, api: Downloader, poly: PolymarketStream, minutes: pd.DataFrame, average: pd.Series) -> dict:
    slug = f"btc-updown-15m-{start // SECOND_NS}"
    end = start + WINDOW_NS
    target, final = official_twap(api, slug)
    try:
        odds = poly.bars(poly.instrument(f"{slug}:Up"), start, end, "1m").set_index("close_ts")["close"].to_dict()
    except ValueError as error:
        print(f"{slug}: {error}")
        odds = {}
    rows = []
    for ts in range(start + MINUTE_NS, end + 1, MINUTE_NS):
        bar = minutes.loc[ts] if ts in minutes.index else None
        twap = average.get(ts)
        rows.append({
            "time": f"{pd.Timestamp(ts):%Y-%m-%d %H:%M}",
            "open_time": f"{pd.Timestamp(ts - MINUTE_NS):%Y-%m-%d %H:%M}",
            "odds": odds.get(ts),
            **{name: None if bar is None else float(bar[name]) for name in ("open", "high", "low", "close")},
            "estimate": None if twap is None or pd.isna(twap) else round(float(twap), 2),
        })
    result = None if target is None or final is None else ("Up" if final >= target else "Down")
    return {"name": f"{pd.Timestamp(start):%Y-%m-%d %H:%M}", "target": target, "final": final, "result": result, "rows": rows}


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BTC 15-minute markets</title>
<style>
body { margin: 0 auto; max-width: 1400px; padding: 16px; font: 14px system-ui, sans-serif; background: #fff; color: #17202a; }
.pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
.chart { height: 420px; }
select { font: inherit; padding: 4px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; width: 100%; }
th, td { border-bottom: 1px solid #ddd; padding: 6px 12px; text-align: right; }
</style></head><body>
<h1>BTC 15-minute Up/Down markets</h1>
<p>Window starting (UTC): <select id="pick"></select></p>
<p id="summary"></p>
<div class="pair"><div id="odds" class="chart"></div><div id="price" class="chart"></div></div>
<div class="scroll"><table id="table"></table></div>
<p>The Binance 60-second average is an estimate made from BTC/USDT. It is not Chainlink's BTC/USD TWAP,
which is only shown at the window's start and end.</p>
<script>__PLOTLY__</script>
<script>
const data = __DATA__;
const pick = document.getElementById('pick'), table = document.getElementById('table');
const show = (v, places = 2) => v === null ? 'n/a' : v.toFixed(places);

function row(cells, tag) {
  const tr = table.insertRow();
  for (const text of cells) {
    const cell = document.createElement(tag || 'td');
    cell.textContent = text;
    tr.appendChild(cell);
  }
}

function draw() {
  const w = data[pick.value], rows = w.rows, x = rows.map(r => r.time);
  const start = rows[0].open_time, end = x.at(-1);
  document.getElementById('summary').textContent =
    `Chainlink TWAP at start (price to beat): ${show(w.target)}. At end: ${show(w.final)}. Result: ${w.result || 'not published'}.`;
  const layout = {margin: {l: 60, r: 10, t: 40, b: 40}, legend: {orientation: 'h'}, showlegend: true};
  Plotly.react('odds', [{x, y: rows.map(r => r.odds), name: 'Up price', mode: 'lines+markers'}],
    {...layout, title: {text: 'Polymarket odds of Up'}, xaxis: {type: 'date', range: [start, end]}, yaxis: {range: [0, 1]}}, {responsive: true});
  Plotly.react('price', [
    {type: 'candlestick', x: rows.map(r => r.open_time), open: rows.map(r => r.open), high: rows.map(r => r.high),
     low: rows.map(r => r.low), close: rows.map(r => r.close), name: 'Binance BTC/USDT'},
    {x, y: rows.map(r => r.estimate), name: 'Binance 60s average', mode: 'lines'},
    {x: [start, end], y: [w.target, w.final], name: 'Chainlink 60s TWAP', mode: 'markers', marker: {size: 12, symbol: 'diamond'}}],
    {...layout, title: {text: 'BTC price'}, xaxis: {type: 'date', rangeslider: {visible: false}},
     shapes: w.target === null ? [] : [{type: 'line', xref: 'paper', x0: 0, x1: 1, y0: w.target, y1: w.target, line: {dash: 'dot', width: 1}}]},
    {responsive: true});
  table.replaceChildren();
  row(['Time', 'Up price', 'Binance close', 'Binance 60s average', 'Average minus price to beat'], 'th');
  for (const r of rows) {
    const gap = r.estimate === null || w.target === null ? null : r.estimate - w.target;
    row([r.time.slice(11), show(r.odds, 3), show(r.close), show(r.estimate), show(gap)]);
  }
}

data.forEach((w, i) => pick.add(new Option(w.name, i)));
pick.onchange = draw;
draw();
</script></body></html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare BTC 15-minute market odds with BTC prices.")
    parser.add_argument("--start", required=True, help='UTC, such as "2026-12-27 12:00"')
    parser.add_argument("--hours", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("btc15m.html"))
    args = parser.parse_args()
    try:
        first = pd.Timestamp(args.start, tz="UTC").value // WINDOW_NS * WINDOW_NS
        last = first + args.hours * 4 * WINDOW_NS
        if args.hours < 1 or first < TWAP_FROM or last > time.time_ns() - 10 * MINUTE_NS:
            raise ValueError("Use at least 1 hour, on or after 2026-08-07, ending at least 10 minutes ago.")
        api, poly, crypto = Downloader(per_minute=300), PolymarketStream(), CryptoStream()
        btc = crypto.instrument("BTCUSDT")
        print("Loading BTC prices...")
        minutes = crypto.bars(btc, first, last, "1m").set_index("close_ts")
        seconds = crypto.bars(btc, first - MINUTE_NS, last, "1s").set_index("close_ts")["close"]
        # A second without a trade keeps the price before it.
        grid = seconds.reindex(range(first - MINUTE_NS + SECOND_NS, last + 1, SECOND_NS)).ffill()
        average = grid.rolling(60).mean()
        data = []
        for start in range(first, last, WINDOW_NS):
            print(f"Window {len(data) + 1} of {args.hours * 4}...")
            data.append(load_window(start, api, poly, minutes, average))
    except (ValueError, DownloadError) as error:
        print(error, file=sys.stderr)
        return 1
    # Without a "<", nothing in the data can end the script element early.
    text = json.dumps(data).replace("<", "\\u003c")
    args.out.write_text(PAGE.replace("__DATA__", text).replace("__PLOTLY__", get_plotlyjs()), encoding="utf-8")
    print(f"Saved {args.out}")
    webbrowser.open(args.out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())