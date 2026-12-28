from backtester import Context, Strategy


class SmaCross(Strategy):
    """Holds while the fast average is above the slow one."""

    fast, slow = 20, 50

    def on_bar(self, ctx: Context) -> None:
        for symbol in ctx.symbols:
            closes = ctx.bars(symbol, self.slow)["close"]
            if len(closes) < self.slow or ctx.open_orders(symbol):
                continue
            rising = closes.tail(self.fast).mean() > closes.mean()
            held = ctx.position(symbol)
            if rising and held == 0:
                budget = 0.95 * ctx.equity / len(ctx.symbols)
                ctx.buy(symbol, budget / ctx.price(symbol))
            elif not rising and held > 0:
                ctx.sell(symbol, held)
