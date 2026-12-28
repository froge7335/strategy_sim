from __future__ import annotations

from bisect import bisect_right

import pandas as pd

from backtester.orders import Order, Side
from backtester.settings import Settings

# US regulatory fees. Each applies from the New York trade date shown until the next one.
# SEC Section 31, dollars per $1 million sold. Source: FINRA Information Notices of 1/20/16, 6/9/17, 5/7/18, 4/3/19,
# 2/3/20, 2/16/21, 4/21/22, 2/14/23, 5/1/24, 4/24/25 and 3/17/26.
SEC_RATES = [
    ("2016-01-01", 18.40),
    ("2016-02-16", 21.80),
    ("2017-07-04", 23.10),
    ("2018-05-22", 13.00),
    ("2019-04-16", 20.70),
    ("2020-02-18", 22.10),
    ("2021-02-25", 5.10),
    ("2022-05-14", 22.90),
    ("2023-02-27", 8.00),
    ("2024-05-22", 27.80),
    ("2025-05-14", 0.00),
    ("2026-04-04", 20.60),
]
# FINRA Trading Activity Fee, dollars per share sold and the most per order.
# Source: SR-FINRA-2012-023, 2020-032 and 2024-019, and 2026-021 for the pause in late 2026.
TAF_RATES = [
    ("2012-07-01", (0.000119, 5.95)),
    ("2022-01-01", (0.000130, 6.49)),
    ("2023-01-01", (0.000145, 7.27)),
    ("2024-01-01", (0.000166, 8.30)),
    ("2026-01-01", (0.000195, 9.79)),
    ("2026-10-01", (0.0, 0.0)),
    ("2027-01-01", (0.000195, 9.79)),
]
# Consolidated Audit Trail, dollars per share bought or sold: the current CAT Fee plus any Historical Assessment.
# Source: CAT Fee Alerts 2024-1 to 2026-4 on catnmsplan.com. The 2027 rate is still a proposal.
CAT_RATES = [
    ("2016-01-01", 0.0),
    ("2024-09-01", 0.000035),
    ("2024-10-01", 0.000048),
    ("2025-01-01", 0.000035),
    ("2025-07-01", 0.000022),
    ("2025-12-01", 0.0),
    ("2026-05-01", 0.000003),
    ("2027-01-01", 0.000031),
]


class FeeModel:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def fee(self, order: Order, size: float, price: float, ts: int, maker: bool) -> float:
        """The fee this fill adds, given what the order has already filled."""
        source = order.instrument.source
        if source == "crypto":
            percent = self.settings.crypto_maker_fee_pct if maker else self.settings.crypto_taker_fee_pct
            return size * price * percent / 100
        if source == "stocks":
            commission = self._commission(order.filled + size) - self._commission(order.filled)
            return commission + _regulatory(order, size, price, ts)
        return 0.0 if maker else round(size * self._polymarket_rate(order) * price * (1 - price), 5)

    def _commission(self, shares: float) -> float:
        """The broker's charge for a whole order of this many shares."""
        if not shares:
            return 0.0
        return max(shares * self.settings.stock_commission_per_share, self.settings.stock_commission_min_per_order)

    def _polymarket_rate(self, order: Order) -> float:
        rate = self.settings.polymarket_taker_fee_rate
        if rate is None:
            rate = order.instrument.fee_rate
        if rate is None:
            raise ValueError(f"No fee rate for {order.instrument.symbol}. Set POLYMARKET_TAKER_FEE_RATE in .env.")
        return rate


def _regulatory(order: Order, size: float, price: float, ts: int) -> float:
    day = f"{pd.Timestamp(ts, tz='America/New_York'):%Y-%m-%d}"
    fee = size * _rate(CAT_RATES, day)
    if order.side is Side.SELL:
        per_share, most = _rate(TAF_RATES, day)
        activity = min((order.filled + size) * per_share, most) - min(order.filled * per_share, most)
        fee += size * price * _rate(SEC_RATES, day) / 1_000_000 + activity
    return fee


def _rate(rates: list, day: str):
    return rates[max(0, bisect_right(rates, day, key=lambda row: row[0]) - 1)][1]
