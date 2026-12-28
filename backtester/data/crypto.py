from __future__ import annotations

import io
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import zstandard

from backtester.data.base import (
    BAR_DTYPES,
    DAY_NS,
    HOUR_NS,
    INTERVAL_NS,
    MINUTE_NS,
    SECOND_NS,
    TRADE_DTYPES,
    BookSnapshot,
    BookWindow,
    DataStream,
    FillLabel,
    Instrument,
    PositionEvent,
    WindowRequest,
    aggregate_bars,
    empty_frame,
    trade_window,
)
from backtester.data.cache import Cache, Downloader, DownloadError

BINANCE_URL = "https://data-api.binance.vision/api/v3"
BOOKS_URL = "https://api.cryptohftdata.com/v1/download"
MS_NS = 1_000_000

# Everything is counted in dollars, so a pair has to be priced in them or in a stablecoin that follows them.
DOLLARS = {"USD", "USDT", "USDC", "FDUSD", "USD1", "RLUSD", "USDS", "U", "TUSD", "BUSD", "USDP", "PAX", "DAI"}

BOOK_LEVELS = 1000
HOURS_BACK = 6
# How long the updates must run without a gap before they show the book by themselves.
WARM_UP_NS = HOUR_NS
# With this many, busy pairs like BTC need no more than that. Quiet pairs keep going back, which finds more of their book.
ENOUGH_CHANGES = 1_000_000
# A file ending earlier than this may have been cut short. Only the next file can tell.
SILENT_TAIL_NS = 5 * SECOND_NS
# A book file still missing after this long will never appear, so its absence is saved too.
LATE_FILE_NS = 7 * DAY_NS

REBUILT_NOTE = (
    "Some order book files, mostly from before August 23, 2026, have no full snapshot. Those books were rebuilt from at least "
    "an hour of changes and may miss orders that hadn't changed in that time. Best prices aren't affected, but larger orders in "
    "thinly traded coins can look more expensive than they were, or not fill completely."
)

BID, ASK, UNKNOWN = 0, 1, 2
BOOK_DTYPES = {
    "ts": "int64",
    "first_id": "int64",
    "final_id": "int64",
    "snapshot": "bool",
    "side": "int8",  # UNKNOWN in a snapshot marks a gap: the book can't be trusted any more
    "price": "float64",
    "size": "float64",
}


class CryptoStream(DataStream):
    name = "crypto"
    min_interval = "1s"
    periods_per_year = 365

    def __init__(self, cache: Cache | None = None, transport: httpx.BaseTransport | None = None) -> None:
        self.notes: list[str] = []
        self._cache = cache or Cache()
        self._binance = Downloader(per_minute=1200, transport=transport)
        self._books = Downloader(per_minute=60, transport=transport)
        self._instruments: dict[str, Instrument] = {}
        self._recent_hours: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._parse_lock = threading.Lock()

    def instrument(self, symbol: str) -> Instrument:
        if symbol not in self._instruments:
            self._instruments[symbol] = self._load_instrument(symbol)
        return self._instruments[symbol]

    def _load_instrument(self, symbol: str) -> Instrument:
        try:
            details = self._binance_json("exchangeInfo", symbol=symbol.upper())["symbols"][0]
        except DownloadError as error:
            if error.status == 400:
                raise ValueError(f"Unknown symbol {symbol!r} for --data crypto. Use a Binance spot pair such as BTCUSDT.") from error
            raise
        if details["quoteAsset"] not in DOLLARS:
            raise ValueError(f"{symbol} is priced in {details['quoteAsset']}, not in dollars. Use a pair priced in a US dollar stablecoin, such as BTCUSDT.")
        rules = {rule["filterType"]: rule for rule in details["filters"]}
        return Instrument(
            symbol=symbol,
            source=self.name,
            venue_id=details["symbol"],
            tick_size=float(rules["PRICE_FILTER"]["tickSize"]),
            size_step=float(rules["LOT_SIZE"]["stepSize"]),
            min_size=float(rules["LOT_SIZE"]["minQty"]),
            shortable=True,
            min_value=float(rules["NOTIONAL"]["minNotional"]),
        )

    def bars(self, instrument: Instrument, start_ts: int, end_ts: int, interval: str) -> pd.DataFrame:
        if interval not in ("1s", "1m"):
            step = INTERVAL_NS[interval]
            minutes = self.bars(instrument, start_ts // step * step, end_ts, "1m")
            bars = aggregate_bars(minutes, interval)
        else:
            days = range(start_ts // DAY_NS * DAY_NS, end_ts, DAY_NS)
            with ThreadPoolExecutor(8) as pool:
                parts = list(pool.map(lambda day: self._bar_day(instrument.venue_id, day, interval), days))
            bars = pd.concat([part for part in parts if len(part)] or [empty_frame(BAR_DTYPES)], ignore_index=True)
        bars = bars[(bars["open_ts"] >= start_ts) & (bars["close_ts"] <= end_ts)].reset_index(drop=True)
        if bars.empty:
            first = self._klines(instrument.venue_id, 0, None, "1m", limit=1)["open_ts"].iloc[0]
            if end_ts <= first or start_ts >= time.time_ns():
                raise ValueError(f"No {instrument.symbol} bars in this range. Binance has them from {pd.Timestamp(first):%Y-%m-%d} until now.")
        return bars

    def _bar_day(self, symbol: str, day: int, interval: str) -> pd.DataFrame:
        key = f"crypto/bars/{symbol}/{interval}/{_date(day)}"
        bars = self._cache.read(key)
        if bars is None:
            now = time.time_ns()
            step = INTERVAL_NS[interval]
            parts, start = [], day
            while start < min(day + DAY_NS, now):
                part = self._klines(symbol, start, day + DAY_NS, interval)
                parts.append(part)
                if len(part) < 1000:
                    break
                start = int(part["open_ts"].iloc[-1]) + step
            bars = pd.concat([part for part in parts if len(part)] or [empty_frame(BAR_DTYPES)], ignore_index=True)
            # Binance reports a flat bar when nothing traded, and the newest bar is still changing.
            bars = bars[(bars["volume"] > 0) & (bars["close_ts"] <= now)].reset_index(drop=True)
            if day + DAY_NS + MINUTE_NS <= now:
                self._cache.write(key, bars)
        return bars

    def _klines(self, symbol: str, start_ts: int, end_ts: int | None, interval: str, limit: int = 1000) -> pd.DataFrame:
        query = {"symbol": symbol, "interval": interval, "startTime": start_ts // MS_NS, "limit": limit}
        if end_ts is not None:
            query["endTime"] = end_ts // MS_NS - 1
        rows = self._binance_json("klines", **query)
        if not rows:
            return empty_frame(BAR_DTYPES)
        bars = pd.DataFrame([row[:6] for row in rows], columns=["open_ts", "open", "high", "low", "close", "volume"])
        bars["open_ts"] *= MS_NS
        bars.insert(1, "close_ts", bars["open_ts"] + INTERVAL_NS[interval])
        return bars.astype(BAR_DTYPES)

    def book_window(self, instrument: Instrument, start_ts: int, end_ts: int) -> BookWindow:
        window = self._window_from_book(instrument, start_ts, end_ts)
        if window is not None:
            return window
        minutes = range(start_ts // MINUTE_NS * MINUTE_NS, end_ts, MINUTE_NS)
        trades = pd.concat([self._trade_minute(instrument.venue_id, minute) for minute in minutes], ignore_index=True)
        return trade_window(instrument, start_ts, end_ts, trades)

    def _window_from_book(self, instrument: Instrument, start_ts: int, end_ts: int) -> BookWindow | None:
        rows = self._rows_for(instrument.venue_id, start_ts, end_ts)
        if rows is None:
            return None
        starts = _message_starts(rows)
        times = rows["ts"][starts]
        first, last = np.searchsorted(times, [start_ts + 1, end_ts])
        times[first - 1] = start_ts
        known, rebuilt = _known(rows, starts, times)
        first_row, last_row = np.append(starts, len(rows["ts"]))[[first, last]]
        bids, asks = _book_at(rows, int(first_row))
        updates = {name: column[first_row:last_row] for name, column in rows.items()}
        ladder = _Ladder(int(rows["ts"][first_row - 1]), bids, asks, updates, known[first:last])
        for book in ladder.replay():
            if len(book.bids) and len(book.asks) and book.bids[0, 0] >= book.asks[0, 0]:
                return None
        if rebuilt[first - 1 : last].any() and REBUILT_NOTE not in self.notes:
            self.notes.append(REBUILT_NOTE)
        return BookWindow(instrument, start_ts, end_ts, FillLabel.BOOK, None, None, ladder.replay)

    def _rows_for(self, symbol: str, start_ts: int, end_ts: int) -> dict[str, np.ndarray] | None:
        """Join the hours a window needs, going back until the book is known at start_ts."""
        span = _hours(start_ts, end_ts)
        hours = [self._book_hour(symbol, hour) for hour in span]
        ended = hours[-1]["ts"][-1]
        if ended < end_ts and ended < span.stop - SILENT_TAIL_NS and not _is_gap(hours[-1])[-1]:
            hours.append(self._book_hour(symbol, span.stop))
        for back in range(HOURS_BACK + 1):
            if back:
                hours.insert(0, self._book_hour(symbol, span.start - back * HOUR_NS))
            rows = _join(hours)
            starts = _message_starts(rows)
            before = starts[: np.searchsorted(rows["ts"][starts], start_ts, side="right")]
            known = len(before) and _known(rows, before, np.full(len(before), start_ts))[0][-1]
            # Hours before a snapshot or a gap can't add anything.
            if rows["snapshot"][before].any() or (known and len(rows["ts"]) >= ENOUGH_CHANGES):
                break
        return rows if known else None

    def _book_hour(self, symbol: str, hour: int) -> dict[str, np.ndarray]:
        key = _book_key(symbol, hour)
        if key not in self._recent_hours:
            data = self._load_book_hour(symbol, hour)
            self._recent_hours[key] = {name: data[name].to_numpy() for name in BOOK_DTYPES}
            while len(self._recent_hours) > 3:
                self._recent_hours.popitem(last=False)
        self._recent_hours.move_to_end(key)
        return self._recent_hours[key]

    def _load_book_hour(self, symbol: str, hour: int) -> pd.DataFrame:
        key = _book_key(symbol, hour)
        data = self._cache.read(key)
        if data is None:
            at = pd.Timestamp(hour)
            response = self._books.get(BOOKS_URL, {"file": f"binance_spot/{at:%Y-%m-%d/%H}/{symbol}_orderbook.parquet"})
            if response is None:
                data = pd.DataFrame(_unknown_from(hour)).astype(BOOK_DTYPES)
            else:
                # One at a time: unpacking an hour takes a lot of memory for a moment.
                with self._parse_lock:
                    data = pd.DataFrame(_parse_book_hour(response.content, hour)).astype(BOOK_DTYPES)
            if response is not None or hour + HOUR_NS + LATE_FILE_NS <= time.time_ns():
                self._cache.write(key, data)
        return data

    def _trade_minute(self, symbol: str, minute: int) -> pd.DataFrame:
        at = pd.Timestamp(minute)
        key = f"crypto/trades/{symbol}/{at:%Y-%m-%d/%H-%M}"
        trades = self._cache.read(key)
        if trades is None:
            query = {"symbol": symbol, "limit": 1000}
            end_ms = (minute + MINUTE_NS) // MS_NS
            rows = page = self._binance_json("aggTrades", startTime=minute // MS_NS, endTime=end_ms - 1, **query)
            while len(page) == 1000:
                page = [row for row in self._binance_json("aggTrades", fromId=page[-1]["a"] + 1, **query) if row["T"] < end_ms]
                rows = rows + page
            trades = pd.DataFrame(
                {
                    "ts": [row["T"] * MS_NS for row in rows],
                    "price": [float(row["p"]) for row in rows],
                    "size": [float(row["q"]) for row in rows],
                    "buyer_took": [not row["m"] for row in rows],
                }
            ).astype(TRADE_DTYPES)
            if minute + 2 * MINUTE_NS <= time.time_ns():
                self._cache.write(key, trades)
        return trades

    def prefetch(self, requests: list[WindowRequest]) -> None:
        windows = [(request.instrument.venue_id, request.start_ts, request.end_ts) for request in requests]
        hours = {(symbol, hour) for symbol, start_ts, end_ts in windows for hour in _hours(start_ts, end_ts)}
        # What each file needs from earlier hours if it doesn't open with a snapshot.
        earlier: dict[tuple[str, int], set[tuple[str, int]]] = defaultdict(set)
        for symbol, start_ts, _ in windows:
            first_hour = _hours(start_ts, start_ts + 1)[0]
            earlier[symbol, first_hour] |= {(symbol, hour) for hour in _hours(start_ts - WARM_UP_NS - MINUTE_NS, first_hour)} - hours
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(self._save_book_hour, sorted(hours)))
            needed = pool.map(self._warm_up_hours, *zip(*earlier.items()))
            list(pool.map(self._save_book_hour, sorted(set().union(*needed))))

    def _warm_up_hours(self, item: tuple[str, int], earlier: set[tuple[str, int]]) -> set[tuple[str, int]]:
        missing = {other for other in earlier if not self._cache.exists(_book_key(*other))}
        if not missing or self._load_book_hour(*item)["snapshot"].iloc[0]:
            return set()
        return missing

    def _save_book_hour(self, item: tuple[str, int]) -> None:
        if not self._cache.exists(_book_key(*item)):
            self._load_book_hour(*item)

    def position_events(self, instrument: Instrument, start_ts: int, end_ts: int) -> list[PositionEvent]:
        return []

    def daily_closes(self, symbol: str, start_ts: int, end_ts: int) -> pd.Series:
        """Closing prices, indexed by the nanosecond each day ends."""
        bars = self.bars(self.instrument(symbol), start_ts, end_ts, "1d")
        return pd.Series(bars["close"].to_numpy(), index=bars["close_ts"].to_numpy(), name="close")

    def next_open_ts(self, ts: int) -> int:
        return ts

    def _binance_json(self, path: str, **query: str | int) -> list | dict:
        response = self._binance.get(f"{BINANCE_URL}/{path}", query)
        if response is None:
            raise DownloadError(f"{BINANCE_URL}/{path}", "Binance no longer has this address.", 404)
        return response.json()


def _date(ts: int) -> str:
    return f"{pd.Timestamp(ts):%Y-%m-%d}"


def _hours(start_ts: int, end_ts: int) -> range:
    """The start of every hour from start_ts up to end_ts."""
    return range(start_ts // HOUR_NS * HOUR_NS, -(-end_ts // HOUR_NS) * HOUR_NS, HOUR_NS)


def _book_key(symbol: str, hour: int) -> str:
    return f"crypto/book_updates/{symbol}/{pd.Timestamp(hour):%Y-%m-%dT%H}"


def _unknown_from(ts: int) -> dict[str, np.ndarray]:
    row = {"ts": ts, "first_id": -1, "final_id": -1, "snapshot": True, "side": UNKNOWN, "price": 0.0, "size": 0.0}
    return {name: np.array([row[name]], dtype=dtype) for name, dtype in BOOK_DTYPES.items()}


def _parse_book_hour(content: bytes, hour: int) -> dict[str, np.ndarray]:
    if content[:4] != b"PAR1":
        content = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(content)).read()
    file = pq.ParquetFile(io.BytesIO(content), read_dictionary=["event_type", "side"])
    if not file.metadata.num_rows:
        return _unknown_from(hour)
    # Part by part, because prices and sizes arrive as text that needs far more memory than numbers.
    parts = [_parse_rows(file, group) for group in range(file.num_row_groups)]
    rows = {name: np.concatenate([part[name] for part in parts]) for name in BOOK_DTYPES}
    # Snapshot rows can carry the collector's clock, so keep time from running backwards.
    rows["ts"] = np.maximum.accumulate(rows["ts"])
    return _mark_gaps(rows)


def _parse_rows(file: pq.ParquetFile, group: int) -> dict[str, np.ndarray]:
    columns = ["event_time", "event_type", "first_update_id", "final_update_id", "side", "price", "quantity"]
    table = file.read_row_group(group, columns=columns)
    return {
        "ts": table["event_time"].to_numpy() * MS_NS,
        "first_id": pc.fill_null(table["first_update_id"], -1).to_numpy(),
        "final_id": table["final_update_id"].to_numpy(),
        "snapshot": _code(table["event_type"], {"update": 0}, other=1).astype(bool),
        "side": _code(table["side"], {"bid": BID, "ask": ASK}, other=UNKNOWN),
        "price": pc.cast(table["price"], pa.float64()).to_numpy(),
        "size": pc.cast(table["quantity"], pa.float64()).to_numpy(),
    }


def _code(column: pa.ChunkedArray, codes: dict[str, int], other: int) -> np.ndarray:
    parts = []
    for chunk in column.chunks:
        lookup = np.array([codes.get(value, other) for value in chunk.dictionary.to_pylist()], dtype="int8")
        parts.append(lookup[chunk.indices.to_numpy()])
    return np.concatenate(parts)


def _is_gap(rows: dict[str, np.ndarray]) -> np.ndarray:
    return rows["snapshot"] & (rows["side"] == UNKNOWN)


def _message_starts(rows: dict[str, np.ndarray]) -> np.ndarray:
    final_id, snapshot = rows["final_id"], rows["snapshot"]
    changed = (final_id[1:] != final_id[:-1]) | (snapshot[1:] != snapshot[:-1])
    return np.flatnonzero(np.concatenate(([len(final_id) > 0], changed)))


def _join(hours: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if len(hours) == 1:
        return hours[0]
    rows = {name: np.concatenate([hour[name] for hour in hours]) for name in BOOK_DTYPES}
    # If a file is missing, nothing after the last change before it is certain.
    missing = np.flatnonzero(_is_gap(rows)[1:]) + 1
    rows["ts"][missing] = np.minimum(rows["ts"][missing], rows["ts"][missing - 1] + 1)
    rows["ts"] = np.maximum.accumulate(rows["ts"])
    return _mark_gaps(rows)


def _mark_gaps(rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Mark the book as unknown wherever updates are missing, and drop updates that a snapshot already includes."""
    starts = _message_starts(rows)
    first_id, final_id, snapshot = (rows[name][starts] for name in ("first_id", "final_id", "snapshot"))
    unknown = _is_gap(rows)[starts]
    latest_snapshot = np.maximum.accumulate(np.where(snapshot, np.arange(len(starts)), 0))
    included = ~snapshot & snapshot[latest_snapshot] & (final_id <= final_id[latest_snapshot])

    kept = np.flatnonzero(~included)
    before, now = kept[:-1], kept[1:]
    next_id = final_id[before] + 1
    follows = np.where(
        snapshot[now],
        final_id[now] < next_id,
        np.where(snapshot[before], first_id[now] <= next_id, first_id[now] == next_id) | unknown[before],
    )
    if len(kept) == len(starts) and follows.all():
        return rows

    lengths = np.diff(np.append(starts, len(rows["ts"])))
    rows = {name: column[np.repeat(~included, lengths)] for name, column in rows.items()}
    positions = np.cumsum(lengths[kept])[:-1][~follows]
    marks = [_unknown_from(int(rows["ts"][position - 1]) + 1) for position in positions]
    if not marks:
        return rows
    return {name: np.insert(column, positions, np.concatenate([mark[name] for mark in marks])) for name, column in rows.items()}


def _known(rows: dict[str, np.ndarray], starts: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Whether the book after each message is known at the given time, and whether that rests on updates alone.

    It's known after a snapshot, or once updates have run for WARM_UP_NS without a gap.
    """
    snapshot = rows["snapshot"][starts]
    unknown = _is_gap(rows)[starts]
    reset = np.maximum.accumulate(np.where(snapshot, np.arange(len(starts)), -1))
    from_snapshot = (reset >= 0) & ~unknown[reset]
    first_update = np.minimum(reset + 1, len(starts) - 1)
    rebuilt = ~from_snapshot & ~unknown & (times - rows["ts"][starts][first_update] >= WARM_UP_NS)
    return from_snapshot | rebuilt, rebuilt


def _levels(rows: dict[str, np.ndarray], part: slice, side: int) -> np.ndarray:
    """The (price, size) levels left on one side after applying rows in order, best first."""
    chosen = rows["side"][part] == side
    levels = pd.DataFrame({"price": rows["price"][part][chosen], "size": rows["size"][part][chosen]})
    levels = levels.drop_duplicates("price", keep="last").to_numpy()
    levels = levels[levels[:, 1] > 0]
    order = np.argsort(levels[:, 0])
    return levels[order[::-1] if side == BID else order]


def _book_at(rows: dict[str, np.ndarray], position: int) -> tuple[np.ndarray, np.ndarray]:
    """The book after the first `position` rows, counting from the last snapshot or gap."""
    starts = _message_starts({name: rows[name][:position] for name in ("final_id", "snapshot")})
    resets = starts[rows["snapshot"][starts]]
    part = slice(int(resets[-1]) if len(resets) else 0, position)
    return _levels(rows, part, BID), _levels(rows, part, ASK)


class _Ladder:
    """Every price seen during a window, best first, so replaying an update only has to overwrite sizes."""

    def __init__(self, seed_ts: int, bids: np.ndarray, asks: np.ndarray, updates: dict[str, np.ndarray], known: np.ndarray) -> None:
        side, price = updates["side"], updates["price"]
        bid_prices = np.unique(np.concatenate((bids[:, 0], price[side == BID])))[::-1]
        ask_prices = np.unique(np.concatenate((asks[:, 0], price[side == ASK])))
        self.prices = np.concatenate((bid_prices, ask_prices))
        self.split = len(bid_prices)
        # One spare slot, for rows that carry no price.
        self.start_sizes = np.zeros(len(self.prices) + 1)
        self.start_sizes[self._rows(bids[:, 0], BID)] = bids[:, 1]
        self.start_sizes[self._rows(asks[:, 0], ASK)] = asks[:, 1]
        self.at = np.where(side == BID, self._rows(price, BID), self._rows(price, ASK))
        self.at[side == UNKNOWN] = len(self.prices)
        self.new_sizes = updates["size"].copy()
        self.starts = _message_starts(updates)
        self.stops = np.append(self.starts[1:], len(side))
        self.times = np.concatenate(([seed_ts], updates["ts"][self.starts]))
        self.resets = updates["snapshot"][self.starts]
        # After a gap, one empty book is shown. Updates keep counting out of sight until the book is known again.
        self.shown = known | np.append(True, known)[:-1]
        # Levels no update touches stay for the whole window, so nothing past the first BOOK_LEVELS of them can show.
        steady = self.start_sizes > 0
        steady[self.at] = False
        bid_rows, ask_rows = np.flatnonzero(steady[: self.split]), np.flatnonzero(steady[self.split : -1])
        whole = bool(self.resets.any())
        self.bid_end = self.split if whole or len(bid_rows) < BOOK_LEVELS else int(bid_rows[BOOK_LEVELS - 1]) + 1
        self.ask_end = len(self.prices) if whole or len(ask_rows) < BOOK_LEVELS else self.split + int(ask_rows[BOOK_LEVELS - 1]) + 1

    def _rows(self, prices: np.ndarray, side: int) -> np.ndarray:
        if side == BID:
            return np.searchsorted(-self.prices[: self.split], -prices)
        return np.searchsorted(self.prices[self.split :], prices) + self.split

    def replay(self) -> Iterator[BookSnapshot]:
        sizes = self.start_sizes.copy()
        yield self._snapshot(0, sizes)
        for message, (start, stop) in enumerate(zip(self.starts, self.stops)):
            if self.resets[message]:
                sizes[:] = 0
            sizes[self.at[start:stop]] = self.new_sizes[start:stop]
            if self.shown[message]:
                yield self._snapshot(message + 1, sizes)

    def _snapshot(self, step: int, sizes: np.ndarray) -> BookSnapshot:
        bids = np.flatnonzero(sizes[: self.bid_end] > 0)[:BOOK_LEVELS]
        asks = np.flatnonzero(sizes[self.split : self.ask_end] > 0)[:BOOK_LEVELS] + self.split
        return BookSnapshot(
            int(self.times[step]),
            np.column_stack((self.prices[bids], sizes[bids])),
            np.column_stack((self.prices[asks], sizes[asks])),
        )
