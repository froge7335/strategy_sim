from backtester import Context, Strategy


class PolyThreshold(Strategy):
    """Buys an outcome when its price rises above one level, and holds it to the payout unless it falls below another."""

    entry, exit = 0.60, 0.50
    share = 0.20  # of equity in each outcome

    def on_bar(self, ctx: Context) -> None:
        for symbol in ctx.symbols:
            closes = ctx.bars(symbol, 2)["close"].tolist()
            if len(closes) < 2 or ctx.open_orders(symbol):
                continue
            before, price = closes
            held = ctx.position(symbol)
            if held == 0 and before <= self.entry < price:
                ctx.buy(symbol, self.share * ctx.equity / price)
            elif held > 0 and price < self.exit:
                ctx.sell(symbol, held)
