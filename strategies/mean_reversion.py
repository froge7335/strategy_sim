from backtester import Context, Strategy


class MeanReversion(Strategy):
    """Trades against moves far from the average, long or short, and exits at the average."""

    window = 60
    entry = 2.0  # standard deviations from the average
    stop = 0.02  # loss from the entry price

    def __init__(self) -> None:
        self.entry_price = {}

    def on_bar(self, ctx: Context) -> None:
        for symbol in ctx.symbols:
            closes = ctx.bars(symbol, self.window)["close"]
            if len(closes) == self.window:
                self.trade(ctx, symbol, closes.mean(), closes.std())

    def trade(self, ctx: Context, symbol: str, average: float, spread: float) -> None:
        price, held, orders = ctx.price(symbol), ctx.position(symbol), ctx.open_orders(symbol)
        if held == 0:
            far = abs(price - average) > self.entry * spread
            if orders and not far:
                self.cancel(ctx, orders)
            elif far and not orders:
                self.entry_price[symbol] = price
                size = 0.95 * ctx.equity / len(ctx.symbols) / price
                order = ctx.buy if price < average else ctx.sell
                order(symbol, size, limit=price)
            return

        exit_order = ctx.sell if held > 0 else ctx.buy
        back = price >= average if held > 0 else price <= average
        entries = [order for order in orders if order.limit_price is not None]
        if entries:
            self.cancel(ctx, entries)  # what's left of a partly filled entry
        elif back and orders:
            self.cancel(ctx, orders)  # the stop has to be gone before another order can sell the same position
        elif back:
            exit_order(symbol, abs(held))
        elif not orders:
            loss = -self.stop if held > 0 else self.stop
            exit_order(symbol, abs(held), stop=self.entry_price[symbol] * (1 + loss))

    def cancel(self, ctx: Context, orders: list) -> None:
        for order in orders:
            ctx.cancel(order)
