"""Does the strategy know the future? Hide the future and see whether the past changes."""
from __future__ import annotations

import numpy as np

from ..data.market import Market
from ..strategies.base import Strategy


def lookahead_violations(s: Strategy, market: Market, cuts: int = 4, seed: int = 0, tol: float = 1e-9) -> list[str]:
    """Recompute the weights on histories that end earlier. Every row they share must be identical.

    This catches centred windows, full-sample normalisation, back-filling and off-by-one shifts. It cannot catch a data
    panel that was dated wrongly before it got here.
    """
    full = s.weights(market)
    n = len(market)
    rng = np.random.default_rng(seed)
    found = []
    for end in sorted(rng.integers(n // 2, n - 1, cuts)):
        date = market.dates[end]
        part = s.weights(market.until(date))
        a, b = part.to_numpy(), full.loc[:date].to_numpy()
        same = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol)
        if not same.all():
            row = np.flatnonzero(~same.all(axis=1))
            found.append(f"history ending {date.date()}: {len(row)} rows differ, first on {part.index[row[0]].date()}")
    return found
