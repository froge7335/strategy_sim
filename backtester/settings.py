from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, fields
from pathlib import Path

from dotenv import dotenv_values


class SettingsError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    alpaca_api_key: str = field(default="", repr=False)
    alpaca_api_secret: str = field(default="", repr=False)
    crypto_maker_fee_pct: float = 0.10
    crypto_taker_fee_pct: float = 0.10
    stock_commission_per_share: float = 0.0
    stock_commission_min_per_order: float = 0.0
    polymarket_taker_fee_rate: float | None = None  # None means "auto"

    @classmethod
    def load(cls, path: Path = Path(".env")) -> Settings:
        written = dotenv_values(path, interpolate=False)
        values = {}
        for setting in fields(cls):
            name = setting.name.upper()
            if name not in written:
                continue
            text = (written[name] or "").strip()
            if setting.name.startswith("alpaca"):
                if not re.fullmatch("[!-~]*", text):
                    raise SettingsError(f"{name} in .env must be one line without spaces or special characters.")
                values[setting.name] = text
            elif setting.name == "polymarket_taker_fee_rate" and text.lower() == "auto":
                values[setting.name] = None
            else:
                values[setting.name] = _fee(name, text)
        return cls(**values)


def _fee(name: str, text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 <= value < math.inf:
        # The value isn't shown, in case a key was pasted on the wrong line.
        choices = 'a number that isn\'t negative, or "auto"' if name == "POLYMARKET_TAKER_FEE_RATE" else "a number that isn't negative"
        raise SettingsError(f"{name} in .env must be {choices}.")
    return value
