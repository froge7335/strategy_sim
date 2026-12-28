# Strategy backtester

Backtests a Python strategy on stocks, crypto or Polymarket. It scans price bars to find your trades quickly, then downloads order book data only around those moments to work out when each order would fill, at what price, and with what fees.

## Features

- **Three data sources:** Binance spot pairs, US stocks (Alpaca) and Polymarket markets, all free.
- **Realistic fills:** order delay, slippage, partial fills and fees. Every fill is marked `book`, `quote` or `estimated`.
- **Order types:** market, limit and stop orders, short selling, and several symbols at once.
- **One HTML report:** performance chart against a benchmark, full trade log, and metrics such as alpha, beta, Sharpe and drawdown. It works offline.
- **Local cache:** downloaded data is saved in `.cache/` and reused.

## Setup

1. Install [uv](https://docs.astral.sh/uv/), then run `uv sync` in this folder.
2. For stocks, or to compare with SPY (the default benchmark), create a free [Alpaca](https://alpaca.markets) key and put it in a file named `.env`:

```
ALPACA_API_KEY=your_key
ALPACA_API_SECRET=your_secret
```

## Use

```
uv run backtest strategies/sma_cross.py --data crypto --symbols BTCUSDT --start 2026-12-10 --end 2026-12-12 --cash 10000 --benchmark crypto:BTCUSDT
uv run backtest strategies/mean_reversion.py --data stocks --symbols AAPL MSFT --start 2026-12-21 --end 2026-12-24 --cash 10000
uv run backtest strategies/poly_threshold.py --data polymarket --symbols fifwc-eng-hrv-2026-06-17-eng:YES --start 2026-06-17 --end 2026-06-18 --cash 10000
```

`--end` is the day after the last day. A Polymarket symbol is the slug from the market's web address plus the outcome.

| Option | Default |
|---|---|
| `--interval` | `1m` (also `5m`, `15m`, `1h`, `1d`, and `1s` for crypto) |
| `--latency-ms` | `100` |
| `--benchmark` | `stocks:SPY` (or `crypto:BTCUSDT`, `none`) |
| `--out` | `report_<YYYY_MM_DD>_<strategy>.html` |

## Customize

**Strategies:** add a file to `strategies/` with one `Strategy` class. Its `on_bar` runs at the close of every bar. Git ignores the files you add there.

```python
from backtester import Context, Strategy


class BuyDips(Strategy):
    drop = 0.01

    def on_bar(self, ctx: Context) -> None:
        for symbol in ctx.symbols:
            high = ctx.bars(symbol, 60)["close"].max()
            price, held = ctx.price(symbol), ctx.position(symbol)
            if ctx.open_orders(symbol):
                continue
            if held == 0 and price < high * (1 - self.drop):
                ctx.buy(symbol, 0.5 * ctx.equity / price)
            elif held > 0 and price >= high:
                ctx.sell(symbol, held)
```

`buy` and `sell` also take `limit=` and `stop=` prices. `ctx` has `cash`, `now`, `cancel` and `finished_orders` too.

**Fees:** add any of these to `.env`. The values shown are the defaults.

```
CRYPTO_MAKER_FEE_PCT=0.10
CRYPTO_TAKER_FEE_PCT=0.10
STOCK_COMMISSION_PER_SHARE=0
STOCK_COMMISSION_MIN_PER_ORDER=0
POLYMARKET_TAKER_FEE_RATE=auto
```

## Limitations

- **Not for tick-level strategies.** Signals come at bar closes: 1 second at best for crypto, 1 minute for the rest.
- **Stocks have no order book depth,** only the best bid and ask. The price of larger orders is partly estimated.
- **Polymarket books are patchy.** They cover April 13 to August 9, 2026 and roughly 2 to 7 days ago. Other fills are estimated from past trades.
- **Crypto books from before about August 23, 2026 are rebuilt from changes,** so large orders in small coins are less reliable.
- **No margin or borrowing costs.** Shorts are fully backed by cash.
- **Some stock events are missing.** Mergers and spin-offs aren't modelled, and most spin-offs before 2019 give no warning.
- **Frequent trading means large downloads:** up to several GB for a month of BTC.
- **The free data is for personal, non-commercial use.** CryptoHFTData and PendulumFlow restrict sharing it.
