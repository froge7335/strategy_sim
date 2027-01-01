"""Write BTC 15-minute market history to Excel. Times are UTC.

uv run --with openpyxl python -m backtester.export --start 2026-10-15 --end 2026-10-16

Legacy Class
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font

from backtester.btc15m import TWAP_FROM, WINDOW_NS, load_window, official_twap
from backtester.data.base import DAY_NS, MINUTE_NS, SECOND_NS, FillLabel
from backtester.data.cache import Cache, Downloader, DownloadError
from backtester.data.crypto import CryptoStream
from backtester.data.polymarket import FREE_NS, PMXT_HOURS, PolymarketStream

BOLD, PLAIN = Font(name="Arial", bold=True), Font(name="Arial")


def add_row(sheet, values: list, formats: dict[int, str] | None = None, font: Font = PLAIN) -> None:
    sheet.append(values)
    for number, cell in enumerate(sheet[sheet.max_row], start=1):
        cell.font = font
        if formats and number in formats:
            cell.number_format = formats[number]


def new_sheet(book: Workbook, title: str, headers: list[str]):
    sheet = book.create_sheet(title)
    add_row(sheet, headers, font=BOLD)
    sheet.freeze_panes = "B2"
    for column in "ABCDEFGHIJ":
        sheet.column_dimensions[column].width = 22
    return sheet


def day_of_twaps(day: int, first: int, last: int, api: Downloader, cache: Cache) -> pd.DataFrame:
    """One day's windows. A whole past day is saved, so an interrupted export carries on from there."""
    key = f"btc15m/twap/{pd.Timestamp(day):%Y-%m-%d}"
    saved = cache.read(key)
    if saved is None:
        starts = [ts for ts in range(day, day + DAY_NS, WINDOW_NS) if first <= ts < last]
        rows = [(ts, *official_twap(api, f"btc-updown-15m-{ts // SECOND_NS}")) for ts in starts]
        saved = pd.DataFrame(rows, columns=["ts", "start", "end"]).astype({"start": "float64", "end": "float64"})
        # Recent values may still be on their way, so only older complete days are kept.
        if len(starts) == 96 and day + 2 * DAY_NS < time.time_ns():
            cache.write(key, saved)
    return saved[(saved["ts"] >= first) & (saved["ts"] < last)]


def book_rows(poly: PolymarketStream, start: int, step: int) -> list[list]:
    """Best bid and ask of the Up outcome every `step` nanoseconds. Empty if no order book is free for this window."""
    if not (start in range(PMXT_HOURS.start, PMXT_HOURS.stop) or start >= time.time_ns() - FREE_NS):
        return []
    slug = f"btc-updown-15m-{start // SECOND_NS}"
    try:
        window = poly.book_window(poly.instrument(f"{slug}:Up"), start, start + WINDOW_NS)
    except ValueError as error:
        print(f"{slug}: {error}")
        return []
    # Without a recorded book the backtester falls back to past trades, which aren't bids and asks.
    if window.label is not FillLabel.BOOK:
        return []
    snapshots = window.snapshots()
    book, coming, rows = None, next(snapshots, None), []
    for ts in range(start, start + WINDOW_NS, step):
        while coming is not None and coming.ts <= ts:
            book, coming = coming, next(snapshots, None)
        if book is None:
            continue
        bid, bid_size = book.bids[0].tolist() if len(book.bids) else (None, None)
        ask, ask_size = book.asks[0].tolist() if len(book.asks) else (None, None)
        rows.append([pd.Timestamp(ts).to_pydatetime(), bid, bid_size, ask, ask_size])
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Export BTC 15-minute market history to Excel.")
    parser.add_argument("--start", default="2026-08-07", help="first day, as YYYY-MM-DD")
    parser.add_argument("--end", help="the day after the last day (default: up to now)")
    parser.add_argument("--minutes", action="store_true", help="also add odds and BTC prices for every minute (slow)")
    parser.add_argument("--book", type=int, metavar="SECONDS", help="also add best bid and ask every this many seconds, where free")
    parser.add_argument("--out", type=Path, default=Path("btc15m_export.xlsx"))
    args = parser.parse_args()
    try:
        first = max(TWAP_FROM, pd.Timestamp(args.start, tz="UTC").value)
        newest = (time.time_ns() - 10 * MINUTE_NS) // WINDOW_NS * WINDOW_NS
        last = min(newest, pd.Timestamp(args.end, tz="UTC").value) if args.end else newest
        if last <= first:
            raise ValueError("There are no finished windows between --start and --end.")
        if args.book is not None and args.book < 1:
            raise ValueError("--book must be 1 second or more.")
        api, cache = Downloader(per_minute=300), Cache()
        book = Workbook()
        book.remove(book.active)
        windows = new_sheet(book, "Windows", ["Window start (UTC)", "TWAP at start", "TWAP at end", "Change", "Result"])
        if args.minutes or args.book:
            poly = PolymarketStream()
        if args.book:
            books = new_sheet(book, "Order book", ["Time (UTC)", "Best bid (Up)", "Bid size", "Best ask (Up)", "Ask size"])
        if args.minutes:
            crypto = CryptoStream()
            btc = crypto.instrument("BTCUSDT")
            detail = new_sheet(book, "Minutes", ["Time (UTC)", "Up price", "BTC open", "BTC high", "BTC low", "BTC close",
                                                 "Binance 60s average (estimate)"])
        for day in range(first // DAY_NS * DAY_NS, last, DAY_NS):
            print(f"{pd.Timestamp(day):%Y-%m-%d}", flush=True)
            twaps = day_of_twaps(day, first, last, api, cache)
            for ts, start, end in twaps.itertuples(index=False):
                n = windows.max_row + 1
                add_row(windows, [pd.Timestamp(ts).to_pydatetime(), None if pd.isna(start) else start, None if pd.isna(end) else end,
                                  f'=IF(COUNT(B{n}:C{n})=2,C{n}-B{n},"n/a")',
                                  f'=IF(COUNT(B{n}:C{n})=2,IF(C{n}>=B{n},"Up","Down"),"n/a")'],
                        {1: "yyyy-mm-dd hh:mm", 2: "#,##0.00", 3: "#,##0.00", 4: "#,##0.00"})
            if args.minutes:
                from_ts, to_ts = max(first, day), min(last, day + DAY_NS)
                minutes = crypto.bars(btc, from_ts, to_ts, "1m").set_index("close_ts")
                seconds = crypto.bars(btc, from_ts - MINUTE_NS, to_ts, "1s").set_index("close_ts")["close"]
                average = seconds.reindex(range(from_ts - MINUTE_NS + SECOND_NS, to_ts + 1, SECOND_NS)).ffill().rolling(60).mean()
                for ts in twaps["ts"].tolist():
                    for row in load_window(ts, api, poly, minutes, average)["rows"]:
                        add_row(detail, [pd.Timestamp(row["time"]).to_pydatetime(),
                                         *(row[name] for name in ("odds", "open", "high", "low", "close", "estimate"))],
                                {1: "yyyy-mm-dd hh:mm", 2: "0.000", **{c: "#,##0.00" for c in range(3, 8)}})
            if args.book:
                for ts in twaps["ts"].tolist():
                    for row in book_rows(poly, ts, args.book * SECOND_NS):
                        if books.max_row >= 1_048_576:
                            raise ValueError("Too many order book rows for one Excel sheet. Use fewer days or a larger --book.")
                        add_row(books, row, {1: "yyyy-mm-dd hh:mm:ss", 2: "0.000", 3: "#,##0.00", 4: "0.000", 5: "#,##0.00"})
        notes = new_sheet(book, "Notes", ["About this data"])
        for text in ("TWAP values: Chainlink BTC/USD 60-second average, as published by Polymarket (gamma-api.polymarket.com).",
                     "Blank TWAP cells mean Polymarket returned no value.",
                     "BTC prices and the 60-second average come from Binance BTC/USDT. The average is an estimate, not Chainlink's."):
            add_row(notes, [text])
        notes.column_dimensions["A"].width = 110
        book.save(args.out)
    except PermissionError:
        print(f"Can't save {args.out}. Close it in Excel and run this again.", file=sys.stderr)
        return 1
    except (ValueError, DownloadError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())