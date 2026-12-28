"""The last step before a broker, and where this library stops."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.market import Market


def order_ticket(target: pd.Series, market: Market, capital: float, holdings: pd.Series | None = None,
                 min_value: float = 500.0, lot: float = 1.0) -> pd.DataFrame:
    """Trades that move ``holdings`` (in units) to the target weights at the latest prices.

    Contract multipliers and margin are not modelled. For futures, convert ``value`` with your own contract specs.
    """
    if not np.isfinite(capital) or capital <= 0:
        raise ValueError("capital must be positive")
    price = market.prices.ffill().iloc[-1]
    target = target.reindex(price.index).fillna(0.0)
    if stale := [a for a in price.index[market.prices.iloc[-1].isna()] if target[a]]:
        raise ValueError(f"no current price for {stale}; refusing to size those orders")
    held = pd.Series(0.0, price.index) if holdings is None else holdings.reindex(price.index).fillna(0.0)
    want = np.sign(target) * np.floor(target.abs() * capital / price / lot) * lot
    units = want - held
    out = pd.DataFrame({"side": np.where(units > 0, "BUY", "SELL"), "units": units.abs(), "price": price,
                        "value": units.abs() * price, "target_weight": target})
    exits = (want == 0) & (held != 0)
    out = out[(units != 0) & ((out["value"] >= min_value) | exits)]
    out.index.name = "asset"
    return out.sort_values("value", ascending=False)
