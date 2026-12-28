from __future__ import annotations

import functools
import math
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from typing import NamedTuple

import exchange_calendars
import httpx
import numpy as np
import pandas as pd

from backtester.data.base import (
    BAR_DTYPES,
    HOUR_NS,
    MINUTE_NS,
    SECOND_NS,
    BookSnapshot,
    BookWindow,
    DataStream,
    FillLabel,
    Instrument,
    PositionEvent,
    WindowRequest,
    aggregate_bars,
    empty_frame,
)
from backtester.data.cache import Cache, Downloader, DownloadError
from backtester.settings import Settings

ALPACA_URL = "https://data.alpaca.markets"
FIRST_DAY = "2016-01-01"
PAGE_ROWS = 10_000
# Ten sessions of minutes, early and late trading included, fit on one page, so one day costs as much as ten.
SESSIONS_PER_LOAD = {"1m": 10, "1d": 50}
# The free plan holds back the newest 15 minutes.
DELAY_NS = 16 * MINUTE_NS
# Late trades and corrections still change a session's bars for a while after the close.
SETTLED_NS = 8 * HOUR_NS

# Quote sizes were in round lots before this day.
SHARES_FROM_TS = pd.Timestamp("2025-11-03", tz="America/New_York").value
# Lots that weren't 100 shares, and since when. Every smaller trade is flagged as an odd lot, which gives the size away.
SMALL_LOTS = {
    "BAC.PRL": (10, FIRST_DAY),
    "BH": (10, FIRST_DAY),
    "BH.A": (10, FIRST_DAY),
    "BRK.A": (1, FIRST_DAY),
    "MKL": (10, "2017-08-10"),
    "NVR": (10, FIRST_DAY),
    "SEB": (1, FIRST_DAY),
}
# Quotes stop during a trading halt, which lasts at least 5 minutes. Quiet stocks also go that long without a new
# quote, but theirs still stands, so only a stock with BUSY_QUOTES in the BUSY_NS before counts as halted.
HALT_NS = 4 * MINUTE_NS
BUSY_NS = 5 * MINUTE_NS
BUSY_QUOTES = 1000
LOOK_ASIDE_NS = 5 * SECOND_NS
IMPACT_SESSIONS = 20
# Splits at least this large, either way, must show in the price. Smaller ones could hide in an ordinary day's move.
CHECKED_SPLIT = 1.5

# A dividend or split worked out from adjusted prices is only used if it's known at least this well.
WORKED_OUT_WITHIN = 0.02
SMALLEST_DIVIDEND = 0.005
# Alpaca lists only a few of the renames from before this day.
RENAMES_FROM = "2020-01-01"

QUOTE_DTYPES = {"ts": "int64", "bid": "float64", "bid_size": "float64", "ask": "float64", "ask_size": "float64"}
ACTION_DTYPES = {"ts": "int64", "kind": "str", "value": "float64"}


class _Event(NamedTuple):
    ts: int  # when the first session from the ex-date on opens
    kind: str
    value: float
    day: str  # the ex-date
    paid: str
    cusip: str


class StockStream(DataStream):
    name = "stocks"
    min_interval = "1m"
    periods_per_year = 252

    def __init__(self, settings: Settings, cache: Cache | None = None, transport: httpx.BaseTransport | None = None) -> None:
        self.notes: list[str] = []
        self._cache = cache or Cache()
        keys = {"APCA-API-KEY-ID": settings.alpaca_api_key, "APCA-API-SECRET-KEY": settings.alpaca_api_secret}
        self._alpaca = Downloader(per_minute=200, transport=transport, headers=keys)
        sessions = exchange_calendars.get_calendar("XNYS").schedule.loc[FIRST_DAY:]
        self._days = [f"{day:%Y-%m-%d}" for day in sessions.index]
        self._opens = sessions["open"].to_numpy(dtype="datetime64[ns]").astype("int64")
        self._closes = sessions["close"].to_numpy(dtype="datetime64[ns]").astype("int64")
        self._first_day: dict[str, str] = {}
        self._actions: dict[str, pd.DataFrame] = {}
        self._impact: dict[tuple[str, int], tuple[float | None, float | None]] = {}

    def instrument(self, symbol: str) -> Instrument:
        ticker = symbol.upper()
        if ticker not in self._first_day:
            try:
                rows = self._rows("bars", ticker, f"{FIRST_DAY}T00:00:00Z", limit=1, timeframe="1Day")
            except DownloadError as error:
                if error.status != 400:
                    raise
                rows = []
            if not rows:
                raise ValueError(f"Unknown symbol {symbol!r} for --data stocks. Use a US ticker such as AAPL.")
            self._first_day[ticker] = rows[0]["t"][:10]
        return Instrument(
            symbol=symbol,
            source=self.name,
            venue_id=ticker,
            tick_size=0.01,
            size_step=0.000000001,
            min_size=0.0,
            shortable=True,
            min_value=1.0,
        )

    def bars(self, instrument: Instrument, start_ts: int, end_ts: int, interval: str) -> pd.DataFrame:
        ticker = instrument.venue_id
        newest_ts = time.time_ns() - DELAY_NS
        if self.next_open_ts(newest_ts) < min(end_ts, time.time_ns()):
            self.notes.append("Alpaca's free plan holds back the newest 15 minutes, so stock data stops there.")
        end_ts = min(end_ts, newest_ts)
        sessions = range(int(np.searchsorted(self._closes, start_ts, side="right")), int(np.searchsorted(self._opens, end_ts)))
        if interval == "1d":
            bars = self._session_bars(ticker, [session for session in sessions if self._closes[session] <= end_ts], "1d")
        else:
            bars = self._session_bars(ticker, sessions, "1m")
            if interval != "1m":
                bars = [aggregate_bars(minutes, interval, int(self._opens[session])) for session, minutes in zip(sessions, bars)]
                # The last bar of a session ends at the close, even if that cuts it short.
                bars = [part.assign(close_ts=part["close_ts"].clip(upper=self._closes[session])) for session, part in zip(sessions, bars)]
        bars = _join(bars, BAR_DTYPES)
        bars = bars[(bars["open_ts"] >= start_ts) & (bars["close_ts"] <= end_ts)].reset_index(drop=True)
        first_day = self._first_day.get(ticker)
        if bars.empty and first_day and end_ts <= self._open_on(first_day):
            raise ValueError(f"No {instrument.symbol} bars in this range. Alpaca has them from {first_day}.")
        return bars

    def _session_bars(self, ticker: str, sessions: range | list[int], interval: str) -> list[pd.DataFrame]:
        """Regular-hours bars, one table per session."""
        found = {session: self._cache.read(self._bars_key(ticker, interval, session)) for session in sessions}
        size = SESSIONS_PER_LOAD[interval]
        blocks = sorted({session // size for session, bars in found.items() if bars is None})
        newest = self._session_at(time.time_ns() - DELAY_NS)
        groups = [range(block * size, min(block * size + size, newest + 1)) for block in blocks]
        with ThreadPoolExecutor(8) as pool:
            for loaded in pool.map(lambda group: self._load_bars(ticker, group, interval), groups):
                found |= loaded
        return [found[session] for session in sessions]

    def _load_bars(self, ticker: str, sessions: range, interval: str) -> dict[int, pd.DataFrame]:
        first, last = sessions[0], sessions[-1]
        if interval == "1d":
            rows = self._rows("bars", ticker, self._days[first], self._days[last], timeframe="1Day")
        else:
            end_ts = min(int(self._closes[last]), time.time_ns() - DELAY_NS)
            rows = self._rows("bars", ticker, _utc(int(self._opens[first])), _utc(end_ts - 1), timeframe="1Min")
        bars = pd.DataFrame({"open_ts": _nanoseconds(rows)} | {name: [row[name[0]] for row in rows] for name in list(BAR_DTYPES)[2:]})
        if interval == "1d":
            of_session = np.array([self._days.index(row["t"][:10], first) for row in rows], dtype="int64")
            bars["open_ts"] = self._opens[of_session]
            bars.insert(1, "close_ts", self._closes[of_session])
        else:
            of_session = np.searchsorted(self._opens, bars["open_ts"], side="right") - 1
            bars.insert(1, "close_ts", bars["open_ts"] + MINUTE_NS)
        bars = bars.astype(BAR_DTYPES)
        regular = bars["open_ts"] < self._closes[of_session]
        loaded = {}
        for session in sessions:
            loaded[session] = bars[regular & (of_session == session)].reset_index(drop=True)
            if self._closes[session] + SETTLED_NS <= time.time_ns():
                self._cache.write(self._bars_key(ticker, interval, session), loaded[session])
        return loaded

    def _bars_key(self, ticker: str, interval: str, session: int) -> str:
        return f"stocks/bars/{ticker}/{interval}/{self._days[session]}"

    def book_window(self, instrument: Instrument, start_ts: int, end_ts: int) -> BookWindow:
        ticker, session = instrument.venue_id, self._session_at(start_ts)
        minutes = range(start_ts // MINUTE_NS * MINUTE_NS, min(end_ts, int(self._closes[session])), MINUTE_NS)
        parts = []
        for minute in minutes:
            quotes = self._cache.read(_quotes_key(ticker, minute))
            parts.append(self._load_quotes(ticker, minute, minute + MINUTE_NS)[minute] if quotes is None else quotes)
        # Each minute starts with the quote that was already standing, which the minute before has too.
        quotes = _join(parts, QUOTE_DTYPES).drop_duplicates()
        first, last = np.searchsorted(quotes["ts"], [start_ts + 1, end_ts])
        quotes = quotes.iloc[max(0, first - 1) : last]
        sigma, volume = self._impact_inputs(ticker, session)
        return BookWindow(instrument, start_ts, end_ts, FillLabel.QUOTE, sigma, volume, lambda: _snapshots(quotes))

    def _load_quotes(self, ticker: str, first: int, last: int) -> dict[int, pd.DataFrame]:
        """Quotes for the minutes from first to last, which must be in one session."""
        session = self._session_at(first)
        open_ts, close_ts = int(self._opens[session]), int(self._closes[session])
        # Looking a little to each side usually answers what was standing before and whether quotes went on after.
        look_from, look_to = max(open_ts, first - LOOK_ASIDE_NS), min(close_ts, last + LOOK_ASIDE_NS)
        quotes = _usable(ticker, self._rows("quotes", ticker, _utc(look_from), _utc(look_to - 1)))
        if look_from > open_ts and not (quotes["ts"] <= first).any():
            before = _usable(ticker, self._rows("quotes", ticker, _utc(open_ts), _utc(look_from - 1), limit=200, sort="desc"))
            quotes = pd.concat([before.sort_values("ts", kind="stable").tail(1), quotes], ignore_index=True)
        quotes = self._mark_halts(ticker, quotes, look_to, close_ts)
        changed = (quotes[list(QUOTE_DTYPES)[1:]] != quotes[list(QUOTE_DTYPES)[1:]].shift()).any(axis=1)
        quotes = quotes[changed].reset_index(drop=True)
        loaded = {}
        for minute in range(first, last, MINUTE_NS):
            begin = np.searchsorted(quotes["ts"], minute, side="right")
            stop = np.searchsorted(quotes["ts"], minute + MINUTE_NS)
            loaded[minute] = quotes.iloc[max(0, begin - 1) : stop].reset_index(drop=True)
            self._cache.write(_quotes_key(ticker, minute), loaded[minute])
        return loaded

    def _mark_halts(self, ticker: str, quotes: pd.DataFrame, seen_to: int, close_ts: int) -> pd.DataFrame:
        """Add an empty quote where trading was halted, because the last one before it no longer stands."""
        if quotes.empty:
            return quotes
        ts = quotes["ts"].to_numpy()
        ends = np.append(ts[1:], seen_to)
        silent_to = min(int(ts[-1]) + HALT_NS, close_ts)
        if seen_to < silent_to and seen_to - ts[-1] >= LOOK_ASIDE_NS:
            if not self._rows("quotes", ticker, _utc(seen_to), _utc(silent_to - 1), limit=1):
                ends[-1] = silent_to
        halts = []
        for stopped in ts[ends - ts >= HALT_NS].tolist():
            if len(self._rows("quotes", ticker, _utc(stopped - BUSY_NS), _utc(stopped), limit=BUSY_QUOTES)) == BUSY_QUOTES:
                halts.append(stopped + 1)
        empty = pd.DataFrame({"ts": halts} | {name: 0.0 for name in list(QUOTE_DTYPES)[1:]}).astype(QUOTE_DTYPES)
        return pd.concat([quotes, empty]).sort_values("ts", kind="stable", ignore_index=True) if halts else quotes

    def _impact_inputs(self, ticker: str, session: int) -> tuple[float | None, float | None]:
        """Daily volatility and volume over the sessions before this one, in this session's shares."""
        if (ticker, session) not in self._impact:
            days = _join(self._session_bars(ticker, _impact_sessions(session), "1d"), BAR_DTYPES)
            sigma = volume = None
            if len(days) == IMPACT_SESSIONS + 1:
                opens, open_ts = days["open_ts"].to_numpy(), int(self._opens[session])
                closes, volumes = days["close"].to_numpy(copy=True), days["volume"].to_numpy(copy=True)
                for ts, kind, value in self._saved_actions(ticker, open_ts).itertuples(index=False):
                    if not opens[0] < ts <= open_ts:
                        continue
                    if kind == "split":
                        closes[opens < ts] /= value
                        volumes[opens < ts] *= value
                    elif kind == "dividend":
                        closes[opens < ts] *= 1 - value / closes[opens < ts][-1]
                sigma = float(np.std(closes[1:] / closes[:-1] - 1, ddof=1))
                volume = float(volumes[1:].mean())
            self._impact[ticker, session] = sigma, volume
        return self._impact[ticker, session]

    def prefetch(self, requests: list[WindowRequest]) -> None:
        minutes: dict[tuple[str, int], set[int]] = {}
        for request in requests:
            for minute in range(request.start_ts // MINUTE_NS * MINUTE_NS, request.end_ts, MINUTE_NS):
                session = self._session_at(minute)
                if minute < self._closes[session] and not self._cache.exists(_quotes_key(request.instrument.venue_id, minute)):
                    minutes.setdefault((request.instrument.venue_id, session), set()).add(minute)
        blocks = [
            (ticker, run[first], run[first : first + 10][-1] + MINUTE_NS)
            for (ticker, _), wanted in minutes.items()
            for run in _runs(sorted(wanted), MINUTE_NS)
            for first in range(0, len(run), 10)
        ]
        with ThreadPoolExecutor(8) as pool:
            for _ in pool.map(lambda block: self._load_quotes(*block), blocks):
                pass
        for ticker in {ticker for ticker, _ in minutes}:
            days = {day for name, session in minutes if name == ticker for day in _impact_sessions(session)}
            self._session_bars(ticker, sorted(days), "1d")

    def position_events(self, instrument: Instrument, start_ts: int, end_ts: int) -> list[PositionEvent]:
        events = []
        for ts, kind, value in self._saved_actions(instrument.venue_id, end_ts).itertuples(index=False):
            if not start_ts <= ts < end_ts:
                continue
            if kind in ("split", "dividend"):
                events.append(PositionEvent(instrument, ts, kind, value))
            elif kind == "false split":
                self.notes.append(
                    f"Alpaca lists a {_ratio(value)} split for {instrument.symbol} on {self._days[self._session_at(ts)]}, "
                    "but the price didn't move by that much, so it was ignored."
                )
            elif kind == "worked out":
                self.notes.append(
                    f"Alpaca doesn't list some older splits and dividends of {instrument.symbol}, probably because it had another ticker then. "
                    "They were worked out from Alpaca's adjusted prices."
                )
            elif kind == "unsure":
                self.notes.append(
                    f"{instrument.symbol} may have had a split or dividend on {self._days[self._session_at(ts)]} that isn't counted, "
                    "because Alpaca's events and adjusted prices don't agree."
                )
            else:
                note = f"{instrument.symbol} had a {kind} on {self._days[self._session_at(ts)]}, which isn't modelled. Its results from then on aren't reliable."
                self.notes.append(note)
        return events

    def _saved_actions(self, ticker: str, until_ts: int) -> pd.DataFrame:
        """Splits, dividends and other company events since 2016, known at least up to until_ts."""

        def complete(actions: pd.DataFrame | None) -> bool:
            return actions is not None and actions["ts"][actions["kind"] == "checked"].iloc[0] >= until_ts

        key = f"stocks/company_events/{ticker}"
        if not complete(self._actions.get(ticker)):
            actions = self._cache.read(key)
            if not complete(actions):
                actions = self._load_actions(ticker)
                self._cache.write(key, actions)
            self._actions[ticker] = self._mark_false_splits(ticker, actions)
        actions = self._actions[ticker]
        return actions[actions["kind"] != "checked"]

    def _mark_false_splits(self, ticker: str, actions: pd.DataFrame) -> pd.DataFrame:
        """Alpaca lists a few splits that never happened. The price then stays nearer to unchanged than to the split."""
        kinds = actions["kind"].tolist()
        for row, (ts, kind, value) in enumerate(actions.itertuples(index=False)):
            session = self._session_at(ts)
            if kind != "split" or max(value, 1 / value) < CHECKED_SPLIT or not 0 < session <= self._session_at(time.time_ns() - DELAY_NS):
                continue
            before, after = self._session_bars(ticker, [session - 1, session], "1d")
            if len(before) and len(after):
                move = after["open"].iloc[0] / before["close"].iloc[0]
                if abs(math.log(move)) < abs(math.log(move * value)):
                    kinds[row] = "false split"
        return actions.assign(kind=kinds)

    def _load_actions(self, ticker: str) -> pd.DataFrame:
        implied = self._implied_events(ticker)
        rows, listed, oldest = self._listed_events(ticker, implied)
        worked_out = set()
        for (kind, ts), (low, high) in implied.items():
            value = (low + high) / 2
            if (kind, ts) in listed or (kind == "dividend" and value < SMALLEST_DIVIDEND):
                continue
            if high - low > 2 * WORKED_OUT_WITHIN * value:
                rows.add((ts, "unsure", 0.0))
            else:
                worked_out.add((ts, kind, next(short for digits in range(16) if low <= (short := round(value, digits)) <= high)))
        if worked_out:
            # Until then the company had a ticker that Alpaca doesn't tell, and its oldest known one may have been someone else's.
            last_ts = min(max(ts for ts, _, _ in worked_out), self._open_on(RENAMES_FROM))
            others = {event[:3] for event in oldest if event.ts < last_ts and event.kind in ("split", "dividend") and not _fits(event, implied)}
            rows = rows - others | worked_out
            rows |= {(ts, "unsure", 0.0) for ts, _, _ in others} | {(ts, "worked out", 0.0) for ts, _, _ in worked_out}
        rows.add((time.time_ns(), "checked", 0.0))
        return pd.DataFrame(sorted(rows), columns=list(ACTION_DTYPES)).astype(ACTION_DTYPES)

    def _listed_events(self, ticker: str, implied: dict[tuple[str, int], tuple[float, float]]) -> tuple[set[tuple], set[tuple], list[_Event]]:
        """The company's events, every kind and time listed under any of its tickers, and the events under its oldest one."""

        @functools.cache
        def listing(name: str) -> tuple[list[_Event], list[dict]]:
            actions = self._corporate_actions(name)
            renames = [row for row in actions.pop("name_changes", []) if row["new_symbol"] == name != row["old_symbol"]]
            return _once([_Event(self._open_on(day), *event, day, paid, cusip) for *event, day, paid, cusip in _company_events(name, actions)]), renames

        def last_rename(name: str, until: str) -> dict:
            renames = [row for row in listing(name)[1] if row["process_date"] < until]
            return max(renames, key=lambda row: row["process_date"], default={"process_date": "", "old_symbol": None})

        def fitting(events: list[_Event]) -> int:
            return sum(_fits(event, implied) for event in events)

        rows, listed, name, until = set(), set(), ticker, "9999"
        while name:
            events, rename = listing(name)[0], last_rename(name, until)
            older, since = rename["old_symbol"], rename["process_date"]
            listed |= {(event.kind, event.ts) for event in events}
            current = [event for event in events if since <= event.day <= until]
            if name != ticker and any(event.kind == "dividend" for event in current) and not fitting(current):
                rows |= {(event.ts, "unsure", 0.0) for event in current}
                current = []
            if older:
                # A renamed company's older events are under its older ticker, except a few that moved to the new one.
                before = last_rename(older, since)["process_date"]
                theirs = [event for event in listing(older)[0] if before <= event.day <= since]
                cusips = {rename["old_cusip"], rename["new_cusip"], *(event.cusip for event in theirs)} - {""}
                early = [event for event in events if event.day < since]
                moved = [event for event in early if event.cusip in cusips or event.paid >= since]
                strangers = [event for event in early if event.day >= before and event not in moved]
                if fitting(strangers) > fitting(theirs):
                    # The prices from before the rename are those of whoever had the new ticker then.
                    older = name
                else:
                    known = {(event.kind, event.ts) for event in theirs}
                    current += [event for event in moved if (event.kind, event.ts) not in known]
            rows |= {event[:3] for event in current}
            name, until = older, since
        return rows, listed, current

    def _implied_events(self, ticker: str) -> dict[tuple[str, int], tuple[float, float]]:
        """The splits and dividends behind Alpaca's adjusted daily prices, each with the lowest and highest value that fits."""
        last_day = self._days[np.searchsorted(self._closes, time.time_ns() - SETTLED_NS, side="right") - 1]
        prices = {}
        for adjustment in ("raw", "split", "dividend"):
            rows = self._rows("bars", ticker, FIRST_DAY, last_day, timeframe="1Day", adjustment=adjustment)
            prices[adjustment] = pd.DataFrame({row["t"][:10]: [row[name] for name in "ohlc"] for row in rows}, index=list("ohlc")).T
        implied = {}
        for kind in ("split", "dividend"):
            raw, adjusted = prices["raw"].align(prices[kind], join="inner", axis=0)
            days, raw, adjusted = raw.index, raw.to_numpy(), adjusted.to_numpy()
            # Adjusted prices are rounded, so each one only gives a range for the adjustment. It stays the same between events.
            rounding = 0.51 * np.select([adjusted < 1, adjusted < 10], [0.0001, 0.001], 0.01)
            lows, highs = ((adjusted - rounding) / raw).max(axis=1), ((adjusted + rounding) / raw).min(axis=1)
            periods: list[list] = []
            for row, (low, high) in enumerate(zip(lows, highs)):
                if periods and max(low, periods[-1][1]) <= min(high, periods[-1][2]):
                    periods[-1][1:] = max(low, periods[-1][1]), min(high, periods[-1][2])
                else:
                    periods.append([row, low, high])
            for (_, low, high), (row, next_low, next_high) in zip(periods, periods[1:]):
                if kind == "split":
                    values = next_low / high, next_high / low
                else:
                    # Alpaca takes the dividend as a share of the close before it.
                    values = raw[row - 1, 3] * (1 - high / next_low), raw[row - 1, 3] * (1 - low / next_high)
                implied[kind, self._open_on(days[row])] = values
        return implied

    def _corporate_actions(self, name: str) -> dict[str, list[dict]]:
        # Alpaca searches by payment date, which can be months after the ex-date.
        end = f"{pd.Timestamp(time.time_ns()) + pd.Timedelta(days=365):%Y-%m-%d}"
        query = {"symbols": name, "start": FIRST_DAY, "end": end, "limit": 1000}
        actions: dict[str, list[dict]] = {}
        while True:
            page = self._json("v1/corporate-actions", query)
            for kind, rows in page["corporate_actions"].items():
                actions.setdefault(kind, []).extend(rows)
            if not page["next_page_token"]:
                return actions
            query["page_token"] = page["next_page_token"]

    def daily_closes(self, symbol: str, start_ts: int, end_ts: int) -> pd.Series:
        """Closing prices with dividends reinvested, indexed by the nanosecond each session ends."""
        ticker = self.instrument(symbol).venue_id
        end_ts = min(end_ts, time.time_ns() - DELAY_NS)
        first, last = np.searchsorted(self._opens, start_ts), np.searchsorted(self._closes, end_ts, side="right")
        if first >= last:
            return pd.Series(dtype="float64", name="close")
        rows = self._rows("bars", ticker, self._days[first], self._days[last - 1], timeframe="1Day", adjustment="all")
        ends = [int(self._closes[self._days.index(row["t"][:10])]) for row in rows]
        return pd.Series([float(row["c"]) for row in rows], index=ends, name="close", dtype="float64")

    def next_open_ts(self, ts: int) -> int:
        """ts itself during a session, or else when the next one opens."""
        return max(ts, int(self._opens[np.searchsorted(self._closes, ts, side="right")]))

    def _session_at(self, ts: int) -> int:
        """The newest session that had opened by ts."""
        return int(np.searchsorted(self._opens, ts, side="right")) - 1

    def _open_on(self, day: str) -> int:
        """When the first session on or after a date opens."""
        return int(self._opens[np.searchsorted(self._days, day)])

    def _rows(self, what: str, ticker: str, start: str, end: str | None = None, limit: int | None = None, **query: str) -> list[dict]:
        """Everything Alpaca has for one symbol between two times, or only the first `limit` rows."""
        query |= {"symbols": ticker, "start": start, "feed": "sip", "limit": limit or PAGE_ROWS}
        if end:
            query["end"] = end
        rows = []
        while True:
            page = self._json(f"v2/stocks/{what}", query)
            rows += (page[what] or {}).get(ticker, [])
            if limit or not page["next_page_token"]:
                return rows
            query["page_token"] = page["next_page_token"]

    def _json(self, path: str, query: dict) -> dict:
        url = f"{ALPACA_URL}/{path}"
        try:
            response = self._alpaca.get(url, query)
        except DownloadError as error:
            if error.status in (401, 403):
                raise DownloadError(url, "Alpaca refused the request. Check ALPACA_API_KEY and ALPACA_API_SECRET in .env.", error.status) from error
            raise
        if response is None:
            raise DownloadError(url, "Alpaca no longer has this address.", 404)
        return response.json()


def _impact_sessions(session: int) -> range:
    """The sessions before this one that its price impact estimate uses."""
    return range(max(0, session - IMPACT_SESSIONS - 1), session)


def _ratio(value: float) -> str:
    # A reverse split is a small fraction, which only stays exact the other way up.
    more, fewer = Fraction(max(value, 1 / value)).limit_denominator(1000).as_integer_ratio()
    return f"{more}-for-{fewer}" if value >= 1 else f"{fewer}-for-{more}"


def _company_events(name: str, actions: dict[str, list[dict]]) -> Iterator[tuple[str, float, str, str, str]]:
    """Each event as its kind, value, date, payment date and CUSIP, which identifies the security."""
    for group, rows in actions.items():
        for row in rows:
            paid, cusip = row["process_date"], row.get("cusip") or row.get("old_cusip") or ""
            if group in ("forward_splits", "reverse_splits"):
                yield "split", row["new_rate"] / row["old_rate"], row["ex_date"], paid, cusip
            elif group == "stock_dividends":
                yield "split", row["rate"], row["ex_date"], paid, cusip
            elif group == "cash_dividends":
                yield "dividend", row["rate"], row["ex_date"], paid, cusip
            elif name in (row.get("symbol"), row.get("source_symbol"), row.get("acquiree_symbol"), row.get("old_symbol")):
                if _with_itself(row):
                    continue
                day = row.get("ex_date") or row.get("effective_date") or paid
                yield group.removesuffix("s").replace("_", " "), 0.0, day, paid, cusip


def _with_itself(row: dict) -> bool:
    """Alpaca lists some mergers and spin-offs of a company with itself, share for share. They change nothing."""
    sides = ("acquiree", "acquirer") if "acquiree_cusip" in row else ("source", "new")
    old, new = ((row.get(f"{side}_cusip"), row.get(f"{side}_rate")) for side in sides)
    return None not in old and old == new


def _once(events: list[_Event]) -> list[_Event]:
    """Around a change of CUSIP, Alpaca can list one dividend under both. Keep the older one's."""
    order: dict[str, int] = {}
    for event in sorted(events):
        order.setdefault(event.cusip, len(order))
    return [
        event
        for event in events
        if not any(other[:2] == event[:2] and other.cusip and event.cusip and order[other.cusip] < order[event.cusip] for other in events)
    ]


def _fits(event: _Event, implied: dict[tuple[str, int], tuple[float, float]]) -> bool:
    low, high = implied.get((event.kind, event.ts), (math.inf, -math.inf))
    return 0.99 * low <= event.value <= 1.01 * high


def _usable(ticker: str, rows: list[dict]) -> pd.DataFrame:
    """Skip quotes that have only one side, or a bid above the ask."""
    quotes = pd.DataFrame(
        {
            "ts": _nanoseconds(rows),
            "bid": [row["bp"] for row in rows],
            "bid_size": [row["bs"] for row in rows],
            "ask": [row["ap"] for row in rows],
            "ask_size": [row["as"] for row in rows],
        }
    ).astype(QUOTE_DTYPES)
    lot, since = SMALL_LOTS.get(ticker, (100, FIRST_DAY))
    small = quotes["ts"] >= pd.Timestamp(since, tz="America/New_York").value
    lots = quotes["ts"] < SHARES_FROM_TS
    quotes.loc[lots & small, ["bid_size", "ask_size"]] *= lot
    quotes.loc[lots & ~small, ["bid_size", "ask_size"]] *= 100
    return quotes[(quotes[list(QUOTE_DTYPES)[1:]] > 0).all(axis=1) & (quotes["bid"] <= quotes["ask"])].reset_index(drop=True)


def _snapshots(quotes: pd.DataFrame) -> Iterator[BookSnapshot]:
    nothing = np.empty((0, 2))
    for ts, bid, bid_size, ask, ask_size in quotes.itertuples(index=False, name=None):
        if bid:
            yield BookSnapshot(ts, np.array([[bid, bid_size]]), np.array([[ask, ask_size]]))
        else:
            yield BookSnapshot(ts, nothing, nothing)


def _quotes_key(ticker: str, minute: int) -> str:
    return f"stocks/best_quotes/{ticker}/{pd.Timestamp(minute):%Y-%m-%d/%H-%M}"


def _nanoseconds(rows: list[dict]) -> np.ndarray:
    return np.array([row["t"].removesuffix("Z") for row in rows], dtype="datetime64[ns]").astype("int64")


def _utc(ts: int) -> str:
    return f"{np.datetime64(ts, 'ns')}Z"


def _runs(values: list[int], step: int) -> list[list[int]]:
    """Split sorted values wherever they're more than one step apart."""
    cuts = np.flatnonzero(np.diff(values) != step) + 1
    return [part.tolist() for part in np.split(np.array(values, dtype="int64"), cuts) if len(part)]


def _join(parts: list[pd.DataFrame], dtypes: dict[str, str]) -> pd.DataFrame:
    return pd.concat([part for part in parts if len(part)] or [empty_frame(dtypes)], ignore_index=True)
