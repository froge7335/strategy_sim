from __future__ import annotations

import io
import json
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import NamedTuple

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from backtester.data.base import (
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

MARKET_URL = "https://gamma-api.polymarket.com/markets/slug"
TRADING_URL = "https://clob.polymarket.com/clob-markets"
DATA_URL = "https://data-api.polymarket.com/v2"
FILES_URL = "https://dl.pendulumflow.com"

# Hours covered by the two free order book archives.
PMXT_HOURS = range(pd.Timestamp("2026-04-13T19").value, pd.Timestamp("2026-08-10T00").value, HOUR_NS)
# Events reached the older archive up to 5 minutes late, most of all on May 22 and 23, so the next hour's file can have them.
PMXT_LATE_NS = 5 * MINUTE_NS
FREE_NS = 7 * DAY_NS

# How long an order waits in the crypto up-or-down markets, from the exchange's changelog.
SHORT_DELAYS_MS = [("2026-12-18T16:00", 100), ("2026-09-04T14:00", 150), ("2026-08-17T11:00", 50), ("2000-01-01", 250)]

SIZE_STEP = 0.01
BOOK_LEVELS = 1000
HOURS_BACK = 6
# A trade carries the whole second its block was stamped with. That was up to 12 seconds after the match in June 2026 and up
# to 0.6 seconds before it in December, so one second is added to keep a bar from showing a trade early.
STAMP_NS = SECOND_NS
BLOCK_LAG_NS = 15 * SECOND_NS
# How long a trade can take to be listed. In December 2026 it was up to 11 seconds after its stamp.
LISTED_NS = 30 * SECOND_NS
TRADE_PAGE = 1000
# Enough of a file's end to hold its whole index, which is read first.
TAIL_BYTES = 256 * 1024

# Prices never have more than 4 decimals, so each has its own slot.
SLOTS = 10_000
BID, ASK, FULL_BOOK, UNKNOWN = 0, 1, 2, 3
BOOK_DTYPES = {
    "ts": "int64",
    "side": "int8",  # FULL_BOOK clears the book before its levels follow. UNKNOWN means the file is missing
    "price": "float64",
    "size": "float64",
    "best_bid": "float64",  # as stated by the exchange with each change. 1 and 0 where it says nothing
    "best_ask": "float64",
}
BOOK_COLUMNS = ["event_type", "timestamp", "market", "asset_id", "bids", "asks", "price", "size", "side", "best_bid", "best_ask"]


@dataclass(frozen=True)
class _Market:
    instrument: Instrument
    condition: str
    outcome: int  # 0 or 1
    closed_ts: int | None
    payout: float | None


class _Rows(NamedTuple):
    ts: np.ndarray
    side: np.ndarray
    slot: np.ndarray
    size: np.ndarray
    best_bid: np.ndarray
    best_ask: np.ndarray

    def part(self, rows: slice | np.ndarray) -> _Rows:
        return _Rows(*(column[rows] for column in self))


class PolymarketStream(DataStream):
    name = "polymarket"
    min_interval = "1m"
    periods_per_year = 365

    def __init__(self, cache: Cache | None = None, transport: httpx.BaseTransport | None = None) -> None:
        self.notes: list[str] = []
        self._cache = cache or Cache()
        self._api = Downloader(per_minute=600, transport=transport)
        self._files = Downloader(per_minute=240, burst=40, transport=transport)
        self._markets: dict[str, _Market] = {}
        self._minutes: dict[str, tuple[int, pd.DataFrame, pd.DataFrame]] = {}  # the earliest time asked for, trades and their bars
        self._trades: dict[str, tuple[int, int, pd.DataFrame]] = {}  # with the times they're complete from and up to
        self._book_hour = lru_cache(maxsize=8)(self._load_book_hour)
        self._hour_locks: dict[str, threading.Lock] = {}

    def instrument(self, symbol: str) -> Instrument:
        if symbol not in self._markets:
            self._markets[symbol] = self._load_market(symbol)
        return self._markets[symbol].instrument

    def _load_market(self, symbol: str) -> _Market:
        slug, _, wanted = symbol.partition(":")
        response = self._api.get(f"{MARKET_URL}/{slug.lower()}") if slug and wanted else None
        if response is None:
            raise ValueError(f"Unknown symbol {symbol!r} for --data polymarket. Use <market slug>:YES, with the slug from the market's web address.")
        details = response.json()
        outcomes = json.loads(details["outcomes"])
        matches = [index for index, name in enumerate(outcomes) if name.casefold() == wanted.casefold()]
        if not matches:
            raise ValueError(f"{slug} has no outcome {wanted!r}. Use {' or '.join(f'{slug}:{name}' for name in outcomes)}.")
        if not details.get("clobTokenIds"):
            raise ValueError(f"{slug} never had an order book, so it can't be backtested.")
        outcome, fees = matches[0], details.get("feeSchedule") if details.get("feesEnabled") else None
        if fees and fees["exponent"] != 1:
            raise ValueError(f"{slug} used an older fee formula that isn't supported. Choose a market that opened after March 2026.")

        closed_ts = payout = None
        if details["closed"] and details.get("closedTime"):
            payouts = [float(value) for value in json.loads(details["outcomePrices"])]
            closed_ts = pd.Timestamp(details["closedTime"]).value
            if sum(payouts) == 1:
                payout = payouts[outcome]
            else:
                self.notes.append(f"Polymarket doesn't say what {symbol} paid out, so a position held to the end keeps its last price.")
        elif details["closed"]:
            self.notes.append(f"Polymarket doesn't say when {symbol} closed, so no payout was applied. A position held to the end keeps its last price.")
        rate = float(fees["rate"]) if fees else 0.0
        if closed_ts and rate:
            self.notes.append(
                f"{symbol} uses the fee rate Polymarket shows for it today, {rate:g}. Rates changed during 2026, so it may have been "
                "different at the time. POLYMARKET_TAKER_FEE_RATE in .env replaces it."
            )
        instrument = Instrument(
            symbol=symbol,
            source=self.name,
            venue_id=json.loads(details["clobTokenIds"])[outcome],
            tick_size=float(details["orderPriceMinTickSize"]),
            size_step=SIZE_STEP,
            min_size=float(details["orderMinSize"]),
            shortable=False,
            extra_delay_ms=self._delay_ms(details, closed_ts),
            fee_rate=rate,
        )
        return _Market(instrument, details["conditionId"], outcome, closed_ts, payout)

    def _delay_ms(self, details: dict, closed_ts: int | None) -> int:
        if details.get("secondsDelay"):
            return 1000 * details["secondsDelay"]
        response = self._api.get(f"{TRADING_URL}/{details['conditionId']}")
        if response is None or not response.json().get("itode"):
            return 0
        # These markets last a day at most, so one delay fits the whole run.
        ts = closed_ts or time.time_ns()
        return next(delay for since, delay in SHORT_DELAYS_MS if ts >= pd.Timestamp(since).value)

    def bars(self, instrument: Instrument, start_ts: int, end_ts: int, interval: str) -> pd.DataFrame:
        step = INTERVAL_NS[interval]
        first_ts = start_ts // step * step
        minutes = self._minute_bars(instrument, first_ts, end_ts)
        bars = aggregate_bars(minutes[(minutes["open_ts"] >= first_ts) & (minutes["close_ts"] <= end_ts)], interval)
        bars = bars[(bars["open_ts"] >= start_ts) & (bars["close_ts"] <= end_ts)].reset_index(drop=True)
        if bars.empty:
            closed_ts, asked_from = self._markets[instrument.symbol].closed_ts, self._minutes[instrument.symbol][0]
            # A run that started before the close can still ask about later days, for orders that wait.
            if closed_ts and asked_from >= closed_ts:
                raise ValueError(f"No {instrument.symbol} bars in this range. The market closed on {pd.Timestamp(closed_ts):%Y-%m-%d at %H:%M} UTC.")
            if minutes.empty or end_ts <= minutes["open_ts"].iloc[0]:
                raise ValueError(f"No {instrument.symbol} bars in this range. It hadn't traded yet.")
        return bars

    def _minute_bars(self, instrument: Instrument, start_ts: int, end_ts: int) -> pd.DataFrame:
        trades = self._trades_since(instrument, start_ts, end_ts)
        asked_from, source, bars = self._minutes.get(instrument.symbol, (start_ts, None, None))
        if source is not trades:
            prices = {name: trades["price"] for name in ("open", "high", "low", "close")}
            bars = aggregate_bars(pd.DataFrame({"open_ts": trades["ts"], "close_ts": trades["ts"], **prices, "volume": trades["size"]}), "1m")
        self._minutes[instrument.symbol] = (min(asked_from, start_ts), trades, bars)
        return bars

    def _trades_since(self, instrument: Instrument, start_ts: int, end_ts: int) -> pd.DataFrame:
        """This outcome's trades, including those made in the other outcome. Holds at least those from start_ts to end_ts."""
        market = self._markets[instrument.symbol]
        needed_to = min(end_ts, market.closed_ts or end_ts)
        loaded_from, loaded_to, trades = self._trades.get(instrument.symbol, (start_ts, 0, None))
        if start_ts < loaded_from or needed_to > loaded_to:
            key = f"polymarket/trades/{market.condition}"
            trades = self._cache.read(key)
            if trades is not None:
                loaded_from, loaded_to = 0, market.closed_ts
            else:
                loaded_from = 0 if market.closed_ts else min(loaded_from, start_ts - DAY_NS)
                wait = needed_to + LISTED_NS - time.time_ns()
                if 0 < wait <= LISTED_NS:
                    time.sleep(wait / SECOND_NS)
                loaded_to = time.time_ns() - LISTED_NS
                trades = self._page_back(market, loaded_from)
                if market.closed_ts and market.closed_ts + HOUR_NS <= time.time_ns():
                    self._cache.write(key, trades)
            if market.closed_ts:
                trades = trades[trades["ts"] < market.closed_ts]
            if market.outcome == 1:
                trades = trades.assign(price=(1 - trades["price"]).round(4), buyer_took=~trades["buyer_took"])
            self._trades[instrument.symbol] = (loaded_from, loaded_to, trades)
        return trades

    def _page_back(self, market: _Market, start_ts: int) -> pd.DataFrame:
        """The market's trades from the newest back to start_ts, all as trades in its first outcome."""
        rows: list[tuple] = []
        # The server repeats its answer to the same request for 5 minutes, so each one gets a number of its own.
        query = {"condition": market.condition, "limit": TRADE_PAGE, "_": time.time_ns()}
        while True:
            page = self._data("trades", query)
            rows += [(row["timestamp"], row["price"], row["size"], row["side"] == "BUY", row["outcome_index"]) for row in page["data"]]
            if not page["pagination"]["has_more"] or rows[-1][0] * SECOND_NS < start_ts:
                break
            query["cursor"] = page["pagination"]["next_cursor"]
            if len(rows) % (20 * TRADE_PAGE) == 0:
                print(f"{market.instrument.symbol}: {len(rows):,} trades read, back to {pd.Timestamp(rows[-1][0], unit='s'):%Y-%m-%d %H:%M} UTC", flush=True)
        trades = pd.DataFrame(rows[::-1], columns=["ts", "price", "size", "buyer_took", "outcome"])
        trades = trades.astype({"price": "float64", "buyer_took": "bool"})
        other = trades["outcome"] == 1
        trades["ts"] = trades["ts"] * SECOND_NS + STAMP_NS
        # A trade that crossed several price levels reports their average, with rounding noise.
        trades["price"] = trades["price"].where(~other, 1 - trades["price"]).round(4)
        trades["buyer_took"] ^= other
        return trades[list(TRADE_DTYPES)].astype(TRADE_DTYPES)

    def book_window(self, instrument: Instrument, start_ts: int, end_ts: int) -> BookWindow:
        closed_ts = self._markets[instrument.symbol].closed_ts or end_ts
        window = self._window_from_book(instrument, start_ts, end_ts, min(end_ts, closed_ts)) if start_ts < closed_ts else None
        return window or trade_window(instrument, start_ts, end_ts, self._trades_since(instrument, start_ts, end_ts))

    def _window_from_book(self, instrument: Instrument, start_ts: int, end_ts: int, last_ts: int) -> BookWindow | None:
        rows = self._rows_for(instrument, start_ts, last_ts)
        if rows is None:
            return None
        if PMXT_HOURS.start <= start_ts < PMXT_HOURS.stop and self._missed_a_trade(instrument, rows.ts, start_ts, last_ts):
            return None
        replay = partial(_replay, rows, start_ts, last_ts)
        for book in replay():
            if len(book.bids) and len(book.asks) and book.bids[0, 0] >= book.asks[0, 0]:
                return None
        return BookWindow(instrument, start_ts, end_ts, FillLabel.BOOK, None, None, replay)

    def _rows_for(self, instrument: Instrument, start_ts: int, end_ts: int) -> _Rows | None:
        """Book rows from the last full book at or before start_ts, or None if the book isn't known."""
        span = _book_hours(start_ts, end_ts)
        hours = [self._book_hour(instrument, hour) for hour in span]
        for back in range(HOURS_BACK + 1):
            if back:
                hours.insert(0, self._book_hour(instrument, span.start - back * HOUR_NS))
            rows = _join(hours)
            known_from = np.flatnonzero((rows.side >= FULL_BOOK) & (rows.ts <= start_ts))
            if len(known_from):
                rows = rows.part(slice(known_from[-1], np.searchsorted(rows.ts, end_ts)))
                return None if (rows.side == UNKNOWN).any() else rows
        return None

    def _missed_a_trade(self, instrument: Instrument, book_ts: np.ndarray, start_ts: int, end_ts: int) -> bool:
        """Whether the market traded while the archive shows no change, so the archive must have lost it for a while."""
        trades = self._trades_since(instrument, start_ts - HOURS_BACK * HOUR_NS, end_ts)["ts"].to_numpy()
        trades = trades[(trades > book_ts[0]) & (trades < end_ts)]
        latest = book_ts[np.searchsorted(book_ts, trades, side="right") - 1]
        return bool((trades - latest > BLOCK_LAG_NS).any())

    def _load_book_hour(self, instrument: Instrument, hour: int) -> _Rows:
        key = f"polymarket/book_hours/{instrument.venue_id}/{pd.Timestamp(hour):%Y-%m-%dT%H}"
        # Prefetching asks for the same hour from several threads.
        with self._hour_locks.setdefault(key, threading.Lock()):
            rows = self._cache.read(key)
            if rows is None:
                market = self._markets[instrument.symbol]
                if hour in PMXT_HOURS:
                    rows = self._pmxt_hour(market, hour)
                elif hour >= time.time_ns() - FREE_NS:
                    rows = self._pendulumflow_hour(market, hour)
                found = rows is not None
                if not found:
                    rows = pd.DataFrame([(hour, UNKNOWN, 0, 0, 1, 0)], columns=list(BOOK_DTYPES)).astype(BOOK_DTYPES)
                # The older archive is finished, so a file it doesn't have will never appear.
                if found or hour in PMXT_HOURS:
                    self._cache.write(key, rows)
        slots = {name: (rows[name] * SLOTS).round().astype("int64").to_numpy() for name in ("price", "best_bid", "best_ask")}
        return _Rows(rows["ts"].to_numpy(), rows["side"].to_numpy(), slots["price"], rows["size"].to_numpy(), slots["best_bid"], slots["best_ask"])

    def _pmxt_hour(self, market: _Market, hour: int) -> pd.DataFrame | None:
        file = self._open(f"pmxt/v2/polymarket_orderbook_{pd.Timestamp(hour):%Y-%m-%dT%H}.parquet")
        if file is None:
            return None
        token = market.instrument.venue_id
        table = _find(file, BOOK_COLUMNS, market=market.condition.encode())
        table = table.filter(pc.equal(table["asset_id"], token))
        for name in ("bids", "asks"):
            levels = [json.loads(text) if text else None for text in table[name].to_pylist()]
            table = table.set_column(table.schema.get_field_index(name), name, pa.array(levels, pa.list_(pa.list_(pa.string()))))
        return _book_rows(table, token)

    def _pendulumflow_hour(self, market: _Market, hour: int) -> pd.DataFrame | None:
        folder, name = f"v3.1/{pd.Timestamp(hour):%Y-%m-%d/%H}", f"{pd.Timestamp(hour):%Y-%m-%dT%H}"
        manifest = self._file(f"{folder}/{name}.manifest.json")
        if manifest is None:
            return None
        index = self._open(f"{folder}/{name}.x_market_index.{manifest.json()['generation'][:8]}.parquet")
        opening = self._open(f"{folder}/{name}.opening_state.parquet")
        if index is None or opening is None:
            return None
        condition, token = bytes.fromhex(market.condition[2:]), int(market.instrument.venue_id).to_bytes(32, "big")
        state = _find(opening, ["market", "asset_id", "bids", "asks"], market=condition)
        state = state.filter(pc.equal(state["asset_id"], token)).drop_null()
        times = pa.array([hour] * len(state), pa.timestamp("ns", tz="UTC"))
        tables = [state.append_column("event_type", pa.array(["book"] * len(state))).append_column("timestamp", times)]
        for entry in _find(index, ["market", "sub_tag", "files"], market=condition).to_pylist():
            for path in entry["files"]:
                file = self._open(f"{folder}/{path}")
                if file is None:
                    return None
                # Most markets have no sub_tag, and then it can't narrow the search.
                tag = {"sub_tag": entry["sub_tag"].encode()} if entry["sub_tag"] else {}
                table = _find(file, [*BOOK_COLUMNS, "mirror_dropped"], market=condition, **tag)
                # Most changes are listed under one outcome only, with a mark that the other one changed too.
                tables.append(table.filter(pc.or_(pc.equal(table["asset_id"], token), table["mirror_dropped"])))
        return _book_rows(pa.concat_tables(tables, promote_options="permissive"), token)

    def _open(self, path: str) -> pq.ParquetFile | None:
        tail = self._file(path, first=-TAIL_BYTES)
        return None if tail is None else pq.ParquetFile(_RemoteFile(partial(self._file, path), tail), pre_buffer=True)

    def _file(self, path: str, first: int | None = None, last: int | None = None) -> httpx.Response | None:
        """A file or part of one, or None if it's missing or no longer free."""
        headers = None if first is None else {"Range": f"bytes={first}" if last is None else f"bytes={first}-{last}"}
        try:
            return self._files.get(f"{FILES_URL}/{path}", headers=headers)
        except DownloadError as error:
            if error.status == 403 and not path.startswith("pmxt/"):  # that archive is always free
                return None
            raise

    def prefetch(self, requests: list[WindowRequest]) -> None:
        hours: set[tuple[Instrument, int]] = set()
        starts: dict[tuple[Instrument, int], int] = {}  # the first moment needed in each hour
        for request in requests:
            instrument, closed_ts = request.instrument, self._markets[request.instrument.symbol].closed_ts
            end_ts = min(request.end_ts, closed_ts or request.end_ts)
            if request.start_ts < end_ts:
                hours |= {(instrument, hour) for hour in _book_hours(request.start_ts, end_ts)}
            for hour in _hours(request.start_ts, end_ts):
                start_ts = max(hour, request.start_ts)
                starts[instrument, hour] = min(start_ts, starts.get((instrument, hour), start_ts))
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda item: self._load_book_hour(*item), sorted(hours, key=lambda item: item[1])))
            # Some of them need earlier hours too.
            list(pool.map(lambda item: self._rows_for(item[0], starts[item], starts[item] + 1), starts))

    def position_events(self, instrument: Instrument, start_ts: int, end_ts: int) -> list[PositionEvent]:
        market = self._markets[instrument.symbol]
        if market.payout is None or not start_ts <= market.closed_ts < end_ts:
            return []
        return [PositionEvent(instrument, market.closed_ts, "settlement", market.payout)]

    def daily_closes(self, symbol: str, start_ts: int, end_ts: int) -> pd.Series:
        """Closing prices, indexed by the nanosecond each day ends."""
        bars = self.bars(self.instrument(symbol), start_ts, end_ts, "1d")
        return pd.Series(bars["close"].to_numpy(), index=bars["close_ts"].to_numpy(), name="close")

    def next_open_ts(self, ts: int) -> int:
        """Always open. After a market's close its order books are empty, so nothing fills there."""
        return ts

    def _data(self, path: str, query: dict) -> dict:
        response = self._api.get(f"{DATA_URL}/{path}", query)
        if response is None:
            raise DownloadError(f"{DATA_URL}/{path}", "Polymarket no longer has this address.", 404)
        return response.json()


class _RemoteFile(io.RawIOBase):
    """Lets the Parquet reader download only the parts of a file it needs."""

    def __init__(self, get, tail: httpx.Response) -> None:
        self._get = get
        self._tail = tail.content
        self._size = int(tail.headers["content-range"].rpartition("/")[2])
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._position = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}[whence]
        return self._position

    def read(self, size: int = -1) -> bytes:
        first, tail_start = self._position, self._size - len(self._tail)
        self._position = self._size if size < 0 else min(first + size, self._size)
        if first >= tail_start:
            return self._tail[first - tail_start : self._position - tail_start]
        return self._get(first, self._position - 1).content


def _hours(start_ts: int, end_ts: int) -> range:
    """The start of every hour from start_ts up to end_ts."""
    return range(start_ts // HOUR_NS * HOUR_NS, -(-end_ts // HOUR_NS) * HOUR_NS, HOUR_NS)


def _book_hours(start_ts: int, end_ts: int) -> range:
    """The hours whose files can hold what happened in this time."""
    return _hours(start_ts, end_ts + (PMXT_LATE_NS if start_ts < PMXT_HOURS.stop else 0))


def _find(file: pq.ParquetFile, columns: list[str], **wanted: bytes) -> pa.Table:
    """The rows of one market, reading only the parts of the file that can hold it."""
    groups = [number for number in range(file.num_row_groups) if _may_hold(file.metadata.row_group(number), wanted)]
    # In small steps, because these files hold every market.
    batches = [
        batch.filter(pc.equal(batch["market"].cast(pa.binary()), wanted["market"])) for batch in file.iter_batches(50_000, groups, columns)
    ]
    table = pa.Table.from_batches(batches) if batches else file.schema_arrow.empty_table().select(columns)
    for number, field in enumerate(table.schema):
        if pa.types.is_dictionary(field.type):
            table = table.set_column(number, field.name, table[field.name].cast(field.type.value_type))
    return table


def _may_hold(group: pq.RowGroupMetaData, wanted: dict[str, bytes]) -> bool:
    for number in range(group.num_columns):
        column = group.column(number)
        value = wanted.get(column.path_in_schema)
        if value is not None and column.statistics and column.statistics.has_min_max:
            low, high = (edge.encode() if isinstance(edge, str) else edge for edge in (column.statistics.min, column.statistics.max))
            if not low <= value <= high:
                return False
    return True


def _book_rows(table: pa.Table, token: str | bytes) -> pd.DataFrame:
    """Turn events into rows: a full book becomes a FULL_BOOK row and its levels, a change becomes a level's new size.

    Events of the other outcome are turned around: a bid at p there is an ask at 1 - p here.
    """
    table = table.append_column("mirrored", pc.not_equal(table["asset_id"], token))
    books, changes = (table.filter(pc.equal(table["event_type"], kind)).combine_chunks() for kind in ("book", "price_change"))
    numbers = np.arange(len(books))
    zeros, ones = np.zeros(len(books)), np.ones(len(books))
    parts = [(numbers, _times(books), np.full(len(books), FULL_BOOK), zeros, zeros, ones, zeros, _column(books["mirrored"]))]
    for name, side in (("bids", BID), ("asks", ASK)):
        lists = books[name].combine_chunks()
        number, levels = pc.list_parent_indices(lists).to_numpy(), pc.list_flatten(lists)
        price, size = (_column(_part(levels, position).cast(pa.float64())) for position in (0, 1))
        parts.append((number, _times(books)[number], np.full(len(number), side), price, size, ones[number], zeros[number], _column(books["mirrored"])[number]))
    # In each millisecond the full book goes first. Changes that it already includes only repeat it.
    after = np.full(len(changes), len(books))
    side = np.where(_column(changes["side"]) == "BUY", BID, ASK)
    values = [_column(changes[name].cast(pa.float64())) for name in ("price", "size", "best_bid", "best_ask")]
    parts.append((after, _times(changes), side, *values, _column(changes["mirrored"])))

    number, ts, side, price, size, best_bid, best_ask, mirrored = (np.concatenate(columns) for columns in zip(*parts))
    turned = mirrored.astype(bool) & (side != FULL_BOOK)
    columns = {
        "ts": ts,
        "side": np.where(turned, 1 - side, side),
        "price": np.where(turned, 1 - price, price).round(4),
        "size": size,
        "best_bid": np.where(turned, 1 - best_ask, best_bid).round(4),
        "best_ask": np.where(turned, 1 - best_bid, best_ask).round(4),
    }
    return pd.DataFrame(columns).fillna({"best_bid": 1, "best_ask": 0}).iloc[np.lexsort((number, ts))].astype(BOOK_DTYPES).reset_index(drop=True)


def _column(values: pa.ChunkedArray | pa.Array) -> np.ndarray:
    return values.to_numpy() if isinstance(values, pa.ChunkedArray) else values.to_numpy(zero_copy_only=False)


def _times(table: pa.Table) -> np.ndarray:
    return _column(table["timestamp"].cast(pa.timestamp("ns", tz="UTC")).cast(pa.int64()))


def _part(levels: pa.Array, position: int) -> pa.Array:
    """All prices (0) or sizes (1) of a list of levels."""
    return levels.field(position) if pa.types.is_struct(levels.type) else pc.list_element(levels, position)


def _join(hours: list[_Rows]) -> _Rows:
    if len(hours) == 1:
        return hours[0]
    rows = _Rows(*(np.concatenate(columns) for columns in zip(*hours)))
    # A file holds what arrived in its hour, so it can open with events from just before.
    return rows.part(np.argsort(rows.ts, kind="stable"))


def _replay(rows: _Rows, start_ts: int, end_ts: int) -> Iterator[BookSnapshot]:
    """The book at start_ts, then after each millisecond that changed it."""
    sizes = np.zeros((2, SLOTS + 1))
    first, last = np.searchsorted(rows.ts, [start_ts + 1, end_ts])
    stops = np.flatnonzero(np.diff(rows.ts[first:last], append=end_ts)) + first + 1
    position = 0
    for stop in (first, *stops.tolist()):
        changed = rows.part(slice(position, stop))
        full = np.flatnonzero(changed.side == FULL_BOOK)
        if len(full):
            sizes[:] = 0
            changed = changed.part(slice(full[-1] + 1, None))
        if len(changed.ts):
            # Levels better than the stated best prices are gone, even where the archive missed their removal.
            lowest_bid = np.minimum.accumulate(changed.best_bid[::-1])[::-1]
            highest_ask = np.maximum.accumulate(changed.best_ask[::-1])[::-1]
            sizes[BID, lowest_bid[0] + 1 :] = 0
            sizes[ASK, : highest_ask[0]] = 0
            gone = np.where(changed.side == BID, changed.slot > lowest_bid, changed.slot < highest_ask)
            sizes[changed.side, changed.slot] = np.where(gone, 0, changed.size)
        bids, asks = np.flatnonzero(sizes[BID])[: -BOOK_LEVELS - 1 : -1], np.flatnonzero(sizes[ASK])[:BOOK_LEVELS]
        yield BookSnapshot(
            int(rows.ts[stop - 1]),
            np.column_stack((bids / SLOTS, sizes[BID, bids])),
            np.column_stack((asks / SLOTS, sizes[ASK, asks])),
        )
        position = stop
