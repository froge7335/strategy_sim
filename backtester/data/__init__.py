from __future__ import annotations

from typing import TYPE_CHECKING

from backtester.data.base import DataStream
from backtester.data.crypto import CryptoStream
from backtester.data.polymarket import PolymarketStream
from backtester.data.stocks import StockStream

if TYPE_CHECKING:
    from backtester.settings import Settings


def open_stream(source: str, settings: Settings) -> DataStream:
    if source == "crypto":
        return CryptoStream()
    if source == "stocks":
        return StockStream(settings)
    if source == "polymarket":
        return PolymarketStream()
    raise ValueError(f"Unknown data source {source!r}. Use crypto, stocks or polymarket.")
