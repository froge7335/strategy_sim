"""Append tick data for the Polymarket BTC 15-minute markets to a CSV file. Times are UTC.

uv run python -m backtester.export_tick --start "2026-12-28 23:00" --end "2026-12-29 00:00"

Each row is one moment when the Up order book or the Binance BTC/USDT price changed, with the latest value of both.
The time ranges already saved are listed in a second CSV (<out>_saved.csv), and are never downloaded or written again.
New rows go at the end of the file, so sort by time_utc if you fill in an earlier range later.
Stopping is safe: unfinished rows are deleted, and <out>_saved.csv records where the run broke off (status "stopped").
If the program is killed outright, the next run does that tidying first.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from backtester.btc15m import TWAP_FROM, WINDOW_NS, official_twap
from backtester.data.base import DAY_NS, MINUTE_NS, SECOND_NS, FillLabel
from backtester.data.cache import Downloader, DownloadError
from backtester.data.crypto import CryptoStream
from backtester.data.polymarket import PolymarketStream

TWAP_NS = 60 * SECOND_NS
INDEX_COLUMNS = ["start_utc", "end_utc", "rows", "file_bytes", "status"]

Range = tuple[int, int]  # start included, end not, in nanoseconds


def columns(levels: int) -> list[str]:
    book = [f"{side}_{kind}_{n}" for n in range(1, levels + 1) for side in ("bid", "ask") for kind in ("price", "size")]
    return ["time_utc", "window_start_utc", "event", *book,
            "btc_price", "btc_size", "btc_twap_60s_estimate", "chainlink_twap_start", "chainlink_twap_end"]


def missing_ranges(start: int, end: int, saved: list[Range]) -> list[Range]:
    """The parts of start to end that no saved range covers."""
    gaps = []
    for saved_start, saved_end in sorted(saved):
        if saved_end <= start or saved_start >= end:
            continue
        if saved_start > start:
            gaps.append((start, saved_start))
        start = saved_end
    if start < end:
        gaps.append((start, end))
    return gaps


def split_by_window(start: int, end: int) -> list[Range]:
    parts = []
    while start < end:
        stop = min(end, (start // WINDOW_NS + 1) * WINDOW_NS)
        parts.append((start, stop))
        start = stop
    return parts


@contextmanager
def finish_first():
    """Hold back Ctrl+C until a write is complete."""
    pressed = []
    previous = signal.signal(signal.SIGINT, lambda *_: pressed.append(True))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if pressed:
            raise KeyboardInterrupt


def lock_file(path: Path):
    """Allow one export at a time. The system lets go of the lock however the program ends."""
    file = path.open("a+b")
    try:
        file.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        file.close()
        raise ValueError(f"Another export is using {path.stem}. Wait for it to finish.") from None
    return file


class Store:
    """The data file and the list of what's in it. A part counts as saved only once the list says so."""

    def __init__(self, path: Path, levels: int) -> None:
        self.path = path
        self.index_path = path.with_name(f"{path.stem}_saved.csv")
        self.header = (",".join(columns(levels)) + "\n").encode()
        if not self.index_path.exists():
            if path.exists() and path.read_bytes()[: len(self.header) + 1] not in (b"", self.header):
                raise ValueError(f"{path} exists but {self.index_path} doesn't, so I can't tell what's in it. Use another --out.")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.header)
            self.index = pd.DataFrame(columns=INDEX_COLUMNS)
            self._save_index()
        else:
            self.index = pd.read_csv(self.index_path)
            # Lists written by the earlier version have no status.
            if "status" not in self.index:
                self.index["status"] = "saved"
            self._check()
            # A run that was killed never got to record that it stopped.
            self.end_run(stopped=True)

    def _expected_size(self) -> int:
        return int(self.index["file_bytes"].max()) if len(self.index) else len(self.header)

    def _check(self) -> None:
        if not self.path.exists():
            raise ValueError(f"{self.path} is missing. To start over, also delete {self.index_path}.")
        with self.path.open("rb") as file:
            if file.readline() != self.header:
                raise ValueError(f"{self.path} has different columns. Use the same --levels as before, or another --out.")
        if self.path.stat().st_size < self._expected_size():
            raise ValueError(f"{self.path} is shorter than {self.index_path} says. It was changed by something else.")
        self.trim()

    def trim(self) -> None:
        """Delete anything after the last recorded part."""
        extra = self.path.stat().st_size - self._expected_size()
        if extra > 0:
            os.truncate(self.path, self._expected_size())
            print(f"Deleted {extra:,} bytes of unfinished rows.")

    def saved(self) -> list[Range]:
        done = self.index[self.index["status"] == "saved"]
        return [(pd.Timestamp(a).value, pd.Timestamp(b).value) for a, b in zip(done["start_utc"], done["end_utc"])]

    def working_on(self, start: int, end: int) -> None:
        """Note how far the run has got, in case it never gets to say."""
        self.index = self.index[self.index["status"] != "running"].reset_index(drop=True)
        self._add(start, end, 0, "running")

    def end_run(self, stopped: bool) -> int | None:
        """Turn the running note into a break-off point, or remove it. Returns the break-off point."""
        running = self.index[self.index["status"] == "running"]
        if running.empty:
            return None
        start, end = (pd.Timestamp(running[name].iloc[0]).value for name in ("start_utc", "end_utc"))
        self.index = self.index[self.index["status"] != "running"].reset_index(drop=True)
        left = missing_ranges(start, end, self.saved())
        if stopped and left:
            self._add(left[0][0], end, 0, "stopped")
            return left[0][0]
        self._save_index()
        return None

    def _add(self, start: int, end: int, rows: int, status: str) -> None:
        size = self.path.stat().st_size if status == "saved" else self._expected_size()
        self.index.loc[len(self.index)] = [pd.Timestamp(start).isoformat(), pd.Timestamp(end).isoformat(), rows, size, status]
        self._save_index()

    def append(self, rows: pd.DataFrame, start: int, end: int) -> None:
        with self.path.open("ab") as file:
            file.write(rows.to_csv(index=False, header=False, lineterminator="\n", float_format="%.12g").encode())
            file.flush()
            os.fsync(file.fileno())
        self._add(start, end, len(rows), "saved")

    def _save_index(self) -> None:
        temporary = self.index_path.with_suffix(".tmp")
        with temporary.open("w", newline="") as file:
            self.index.to_csv(file, index=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, self.index_path)


def book_ticks(poly: PolymarketStream, slug: str, start: int, end: int, levels: int) -> pd.DataFrame | None:
    """Each change to the best `levels` prices of the Up book, indexed by time. None without a recorded book."""
    window = poly.book_window(poly.instrument(f"{slug}:Up"), start, end)
    # Without a recorded book the backtester falls back to past trades, which aren't bids and asks.
    if window.label is not FillLabel.BOOK:
        return None
    times, rows, previous = [], [], None
    for book in window.snapshots():
        row = np.full(levels * 4, np.nan)
        for offset, side in ((0, book.bids[:levels]), (2, book.asks[:levels])):
            for n, level in enumerate(side):
                row[n * 4 + offset : n * 4 + offset + 2] = level
        if previous is not None and np.array_equal(row, previous, equal_nan=True):
            continue
        # The first book is the one already standing at the start.
        times.append(max(book.ts, start))
        rows.append(row)
        previous = row
    names = columns(levels)[3 : 3 + levels * 4]
    frame = pd.DataFrame(rows, index=pd.Index(times, dtype="int64"), columns=names)
    return frame[~frame.index.duplicated(keep="last")]


def btc_trades(crypto: CryptoStream, start: int, end: int) -> pd.DataFrame:
    """Binance trades, one row per millisecond: the last price and the total size. Starts early enough for the TWAP."""
    first = (start - TWAP_NS - MINUTE_NS) // MINUTE_NS * MINUTE_NS
    trades = pd.concat([crypto._trade_minute("BTCUSDT", minute) for minute in range(first, end, MINUTE_NS)], ignore_index=True)
    trades = trades[trades["ts"] < end]
    return trades.groupby("ts", sort=True).agg(price=("price", "last"), size=("size", "sum"))


def twap(trade_ts: np.ndarray, prices: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Time-weighted average of the last trade price over the 60 seconds before each time."""
    if not len(trade_ts):
        return np.full(len(times), np.nan)
    area = np.concatenate(([0.0], np.cumsum(prices[:-1] * (np.diff(trade_ts) / SECOND_NS))))

    def area_to(moments: np.ndarray) -> np.ndarray:
        last = np.maximum(np.searchsorted(trade_ts, moments, side="right") - 1, 0)
        return area[last] + prices[last] * ((moments - trade_ts[last]) / SECOND_NS)

    average = (area_to(times) - area_to(times - TWAP_NS)) / (TWAP_NS / SECOND_NS)
    return np.where(times - TWAP_NS >= trade_ts[0], average, np.nan)


def build_rows(book: pd.DataFrame, trades: pd.DataFrame, start: int, end: int, official: tuple, levels: int) -> pd.DataFrame:
    trade_ts = trades.index.to_numpy(dtype="int64")
    inside = trade_ts[(trade_ts >= start) & (trade_ts < end)]
    times = np.union1d(book.index.to_numpy(dtype="int64"), inside)
    rows = book.reindex(times, method="ffill")
    price = trades["price"].reindex(times, method="ffill")
    in_book, in_trades = np.isin(times, book.index), np.isin(times, inside)
    rows["time_utc"] = np.datetime_as_string(times.astype("datetime64[ns]"), unit="ms")
    rows["window_start_utc"] = f"{pd.Timestamp(start // WINDOW_NS * WINDOW_NS):%Y-%m-%dT%H:%M}"
    rows["event"] = np.select([in_book & in_trades, in_book], ["both", "book"], "trade")
    rows["btc_price"] = price.to_numpy()
    rows["btc_size"] = trades["size"].reindex(times).to_numpy()
    rows["btc_twap_60s_estimate"] = np.round(twap(trade_ts, trades["price"].to_numpy(), times), 2)
    # The end value wasn't known until the window closed. Don't use it as a signal inside the window.
    rows["chainlink_twap_start"], rows["chainlink_twap_end"] = (np.nan if value is None else value for value in official)
    return rows[columns(levels)]


def merge(ranges: list[Range]) -> list[Range]:
    """Join ranges that touch, so the summary stays short."""
    joined: list[Range] = []
    for start, end in sorted(ranges):
        if joined and start <= joined[-1][1]:
            joined[-1] = joined[-1][0], max(end, joined[-1][1])
        else:
            joined.append((start, end))
    return joined


class Report:
    """What happened in one run, shown at the end however the run ends."""

    def __init__(self, start: int, end: int) -> None:
        self.start, self.end = start, end
        self.saved: list[Range] = []
        self.overlap: list[Range] = []
        self.skipped: dict[str, list[Range]] = {}  # by reason
        self.rows = 0
        self.break_off: int | None = None

    def show(self, path: Path, error: str | None) -> bool:
        """Print the summary, and say whether the run failed."""
        handled = self.saved + self.overlap + [part for parts in self.skipped.values() for part in parts]
        left = missing_ranges(self.start, self.end, handled)
        failed = not self.saved and bool(error or left or self.skipped)
        if failed:
            status = "FAILED: no new data was saved."
        elif error or left or self.skipped:
            status = "PARTLY SUCCESSFUL: some data was saved, but not all of it."
        elif self.saved:
            status = "SUCCESS: all the new data was saved."
        else:
            status = "SUCCESS: nothing to do, all of this was already saved."
        print(f"\n=== {status}")
        if error:
            print(f"Problem: {error}")
        print(f"File: {path}")
        print(f"Requested (UTC): {_span(self.start, self.end)}")
        if self.break_off is not None:
            print(f"Broke off at (UTC): {pd.Timestamp(self.break_off):%Y-%m-%d %H:%M:%S}, recorded in {path.stem}_saved.csv")
        sections = [(f"Saved now, {self.rows:,} rows", self.saved), ("Overlapped, already saved so trimmed", self.overlap)]
        sections += [(f"Not saved, {reason}", parts) for reason, parts in self.skipped.items()]
        sections.append(("Not reached before the run stopped", left))
        for title, ranges in sections:
            if ranges:
                print(f"{title}:")
                for part in merge(ranges):
                    print(f"  {_span(*part)}")
        return failed


def _span(start: int, end: int) -> str:
    return f"{pd.Timestamp(start):%Y-%m-%d %H:%M:%S} to {pd.Timestamp(end):%Y-%m-%d %H:%M:%S}"


def export(store: Store, levels: int, report: Report) -> None:
    start, end = report.start, report.end
    gaps = missing_ranges(start, end, store.saved())
    report.overlap = missing_ranges(start, end, gaps)
    if not gaps:
        return
    api, poly, crypto = Downloader(per_minute=300), PolymarketStream(), CryptoStream()
    parts = [part for gap in gaps for part in split_by_window(*gap)]
    for number, (a, b) in enumerate(parts, start=1):
        window_start = a // WINDOW_NS * WINDOW_NS
        slug = f"btc-updown-15m-{window_start // SECOND_NS}"
        with finish_first():
            store.working_on(a, report.end)
        label = f"[{number}/{len(parts)}] {pd.Timestamp(a):%Y-%m-%d %H:%M:%S}"
        try:
            book = book_ticks(poly, slug, a, b, levels)
        except ValueError as error:
            print(f"{label}: {error}")
            book = None
        if book is None or book.empty:
            print(f"{label}: no recorded order book, not saved")
            report.skipped.setdefault("no recorded order book", []).append((a, b))
            continue
        official = official_twap(api, slug) if window_start >= TWAP_FROM else (None, None)
        # A recent value may still be on its way, so leave the window for a later run.
        if window_start >= TWAP_FROM and None in official and window_start + 2 * DAY_NS > time.time_ns():
            print(f"{label}: Chainlink TWAP not published yet, not saved")
            report.skipped.setdefault("Chainlink TWAP not published yet", []).append((a, b))
            continue
        rows = build_rows(book, btc_trades(crypto, a, b), a, b, official, levels)
        with finish_first():
            store.append(rows, a, b)
            report.rows += len(rows)
            report.saved.append((a, b))
        print(f"{label}: {len(rows):,} rows", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Append BTC 15-minute order book, BTC and TWAP ticks to a CSV.")
    parser.add_argument("--start", required=True, help='UTC, such as "2026-12-29" or "2026-12-29 12:00"')
    parser.add_argument("--end", help="UTC, not included (default: 10 minutes ago)")
    parser.add_argument("--levels", type=int, default=5, help="order book levels on each side (default: 5)")
    parser.add_argument("--out", type=Path, default=Path("btc15m_ticks.csv"))
    args = parser.parse_args(argv)
    lock = store = report = error_text = None
    try:
        newest = (time.time_ns() - 10 * MINUTE_NS) // SECOND_NS * SECOND_NS
        start = pd.Timestamp(args.start, tz="UTC").value
        end = min(newest, pd.Timestamp(args.end, tz="UTC").value) if args.end else newest
        if end <= start:
            raise ValueError("--end must be after --start, and --start at least 10 minutes ago.")
        if args.levels < 1:
            raise ValueError("--levels must be 1 or more.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        lock = lock_file(args.out.with_name(f"{args.out.name}.lock"))
        report = Report(start, end)
        store = Store(args.out, args.levels)
        export(store, args.levels, report)
    except KeyboardInterrupt:
        error_text = "Stopped by you. Finished parts are saved, and the next run carries on from the break-off point."
    except PermissionError as error:
        error_text = f"Can't write {error.filename}. Close it in any other program and run this again."
    except (ValueError, DownloadError) as error:
        error_text = str(error)
    except Exception as error:
        traceback.print_exc()
        error_text = f"Unexpected error: {type(error).__name__}: {error}"
    # A second Ctrl+C must not cut the tidying short.
    ignored = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        if store is not None:
            store.trim()
            report.break_off = store.end_run(stopped=error_text is not None)
    except OSError as error:
        error_text = f"{error_text or ''} Tidying up failed ({error}). The next run will do it.".strip()
    finally:
        signal.signal(signal.SIGINT, ignored)
        if lock is not None:
            lock.close()
    if report is None:
        print(f"\n=== FAILED: nothing was run.\nProblem: {error_text}")
        return 1
    failed = report.show(args.out, error_text)
    return 1 if failed or error_text else 0


if __name__ == "__main__":
    sys.exit(main())