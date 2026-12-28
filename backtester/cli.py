from __future__ import annotations

import argparse
import math
import sys
import traceback
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import pandas as pd

from backtester.data import open_stream
from backtester.data.base import DAY_NS, DataStream
from backtester.data.cache import DownloadError
from backtester.engine import Engine, RunError, RunResult, StrategyError
from backtester.metrics import compute_metrics, load_benchmark
from backtester.report import write_report
from backtester.settings import Settings, SettingsError
from backtester.strategy import StrategyFileError, load_strategy

SOURCES = ("crypto", "stocks", "polymarket")
INTERVALS = ("1s", "1m", "5m", "15m", "1h", "1d")


class OptionError(ValueError):
    pass


@dataclass(frozen=True)
class RunOptions:
    strategy_path: Path
    data: str
    symbols: list[str]
    start_ts: int
    end_ts: int
    cash: float
    interval: str = "1m"
    latency_ms: int = 100
    benchmark: str = "stocks:SPY"
    out: Path | None = None  # None means default_out(...)


def main(argv: list[str] | None = None) -> int:
    # A console that can't show some character must not stop the run.
    sys.stdout.reconfigure(errors="backslashreplace")
    options = parse_options(argv)
    try:
        settings = Settings.load()
        _check_keys(options, settings)
        stream = open_stream(options.data, settings)
        reserved = options.out is None
        options = replace(options, out=options.out or default_out(options.strategy_path, date.today()))
        _check_can_save(options.out)
    except (OptionError, SettingsError) as error:
        return _stop(error, 2)
    try:
        return _run(options, settings, stream)
    finally:
        if reserved and not options.out.stat().st_size:
            options.out.unlink()


def _run(options: RunOptions, settings: Settings, stream: DataStream) -> int:
    try:
        path, source = options.strategy_path, options.strategy_path.read_bytes()
        load_strategy(path, source)
        for symbol in options.symbols:
            try:
                stream.instrument(symbol)
            except ValueError as error:
                return _stop(f"--symbols: {error}", 2)
        try:
            benchmark = load_benchmark(options.benchmark, settings, options.start_ts, options.end_ts)
        except ValueError as error:
            return _stop(f"--benchmark: {error}", 2)
        # Loading the file for each pass keeps the scan from changing the final run.
        result = Engine(lambda: load_strategy(path, source)(), stream, settings, options, _show_progress).run()
    except (StrategyError, StrategyFileError) as error:
        if error.__cause__:
            traceback.print_exception(error.__cause__)
        return _stop(error, 1)
    except (RunError, DownloadError) as error:
        return _stop(error, 1)
    result.notes.insert(0, _fees_used(options, settings))
    report = write_report(result, compute_metrics(result, benchmark), benchmark, options.out)
    print(_summary(result))
    print(f"Report: {report}")
    return 0


def parse_options(argv: list[str] | None) -> RunOptions:
    parser = argparse.ArgumentParser(prog="backtest", description="Backtest a strategy with fills from real order books.", allow_abbrev=False)
    parser.add_argument("strategy_path", metavar="strategy", type=_strategy_path, help="path to your strategy file")
    parser.add_argument("--data", required=True, choices=SOURCES, help="where prices and order books come from")
    parser.add_argument("--symbols", required=True, nargs="+", help="one or more, separated by spaces")
    parser.add_argument("--start", required=True, type=_date, help="first day, as YYYY-MM-DD")
    parser.add_argument("--end", required=True, type=_date, help="the day after the last day, as YYYY-MM-DD")
    parser.add_argument("--cash", required=True, type=_cash, help="starting cash in US dollars")
    parser.add_argument("--interval", default="1m", choices=INTERVALS, help="bar length (default: 1m). 1s is for crypto only")
    parser.add_argument("--latency-ms", default=100, type=_latency, help="delay between signal and arrival (default: 100)")
    parser.add_argument("--benchmark", default="stocks:SPY", type=_benchmark, help="source:symbol from stocks or crypto, or none (default: stocks:SPY)")
    parser.add_argument("--out", type=Path, help="where to save the report (default: report_<YYYY_MM_DD>_<strategy file name>.html)")
    given = parser.parse_args(argv)

    if given.interval == "1s" and given.data != "crypto":
        parser.error(f"argument --interval: 1s isn't available for --data {given.data}. The shortest is 1m.")
    zone = "America/New_York" if given.data == "stocks" else "UTC"
    start_ts, end_ts = (pd.Timestamp(day, tz=zone).value for day in (given.start, given.end))
    if end_ts <= start_ts:
        parser.error("argument --end: must be after --start. The end day itself isn't included.")
    now = pd.Timestamp.now(zone)
    if end_ts > now.value:
        parser.error(f"argument --end: {given.end} is in the future. The latest you can use is {now:%Y-%m-%d}.")
    symbols: dict[str, str] = {}
    for symbol in given.symbols:
        symbols.setdefault(symbol.casefold(), symbol)
    return RunOptions(
        strategy_path=given.strategy_path,
        data=given.data,
        symbols=list(symbols.values()),
        start_ts=start_ts,
        end_ts=end_ts,
        cash=given.cash,
        interval=given.interval,
        latency_ms=given.latency_ms,
        benchmark=given.benchmark,
        out=given.out,
    )


def default_out(strategy_path: Path, today: date) -> Path:
    """Takes the name with an empty file, so a run started at the same time gets another one."""
    name = f"report_{today:%Y_%m_%d}_{strategy_path.stem}"
    path, number = Path(f"{name}.html"), 1
    while True:
        try:
            path.open("x").close()
            return path
        except FileExistsError:
            number += 1
            path = Path(f"{name}_{number}.html")
        except OSError as error:
            raise OptionError(f"can't save to {path} ({error.strerror}). Give a file in another folder with --out.") from error


def _strategy_path(text: str) -> Path:
    path = Path(text)
    if path.suffix != ".py" or not path.is_file():
        raise argparse.ArgumentTypeError(f"{text} isn't a Python file that exists. Give the path to your strategy, such as strategies/sma_cross.py.")
    return path


def _date(text: str) -> date:
    try:
        day = date.fromisoformat(text)
    except ValueError:
        day = None
    if day is None or text != day.isoformat():
        raise argparse.ArgumentTypeError(f"{text!r} isn't a date. Write it as YYYY-MM-DD, such as 2026-11-01.")
    return day


def _cash(text: str) -> float:
    cash = _number(text)
    if not 0 < cash < math.inf:
        raise argparse.ArgumentTypeError(f"{text!r} isn't an amount above 0. Write it as a plain number, such as 10000.")
    return cash


def _latency(text: str) -> int:
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"{text!r} isn't a whole number of milliseconds. Use 0 or more, such as 100.")
    return int(text)


def _benchmark(text: str) -> str:
    source, _, symbol = text.partition(":")
    if text != "none" and (source not in ("stocks", "crypto") or not symbol):
        raise argparse.ArgumentTypeError(f"{text!r} isn't a benchmark. Use stocks:SPY, crypto:BTCUSDT, another symbol from either, or none.")
    return text


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return math.nan


def _check_keys(options: RunOptions, settings: Settings) -> None:
    for name in ("alpaca_api_key", "alpaca_api_secret"):
        if getattr(settings, name):
            continue
        if options.data == "stocks":
            raise OptionError(f"{name.upper()} is empty in .env. --data stocks needs it, so add your key.")
        if options.benchmark.startswith("stocks:"):
            raise OptionError(f"{name.upper()} is empty in .env. Add your key, or use --benchmark crypto:BTCUSDT or --benchmark none.")


def _check_can_save(path: Path) -> None:
    existed = path.exists()
    try:
        path.open("ab").close()
    except OSError as error:
        raise OptionError(f"--out: can't save to {path} ({error.strerror}). Choose another file or folder.") from error
    if not existed:
        path.unlink()


def _fees_used(options: RunOptions, settings: Settings) -> str:
    if options.data == "crypto":
        return f"Fees: {settings.crypto_maker_fee_pct:g}% maker and {settings.crypto_taker_fee_pct:g}% taker."
    if options.data == "stocks":
        per_share, least = settings.stock_commission_per_share, settings.stock_commission_min_per_order
        commission = f"broker commission of ${per_share:g} a share, at least ${least:g} an order" if per_share or least else "no broker commission"
        return f"Fees: {commission}, plus US regulatory fees by trade date."
    rate = settings.polymarket_taker_fee_rate
    return f"Fees: {'the taker rate of each market' if rate is None else f'a taker rate of {rate:g}'}. Makers pay nothing."


def _show_progress(stage: str, share: float) -> None:
    if sys.stdout.isatty():
        print(f"\r{stage}: {share:4.0%}", end="\n" if share == 1 else "", flush=True)
    elif share in (0, 1):
        print(f"{stage}: {'done' if share else 'started'}", flush=True)


def _summary(result: RunResult) -> str:
    options, final = result.options, float(result.equity.iloc[-1])
    days = round((options.end_ts - options.start_ts) / DAY_NS)
    traded = [order for order in result.orders if order.fills]
    fees = sum(fill.fee for order in traded for fill in order.fills)
    lines = [
        "",
        f"{options.strategy_path.stem} on {' '.join(options.symbols)}, {days} day{'' if days == 1 else 's'} of {options.interval} bars",
        f"Final equity   ${final:,.2f} from ${options.cash:,.2f} ({final / options.cash - 1:+.2%})",
        f"Orders filled  {len(traded):,} of {len(result.orders):,}",
        f"Fees           ${fees:,.2f}",
    ]
    lines += [f"Still open     {position.size:g} {symbol} at {result.last_prices[symbol]:g}" for symbol, position in result.positions.items()]
    return "\n".join([*lines, *result.notes, ""])


def _stop(message: object, code: int) -> int:
    print(message, file=sys.stderr)
    return code
