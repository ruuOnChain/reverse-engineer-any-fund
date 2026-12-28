"""What trading costs. Defaults are round numbers for a careful institutional trader. Replace them with yours."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..data.market import BARS_PER_YEAR, Market

HALF_SPREAD_BPS = {"stock": 4.0, "equity": 1.0, "bond": 1.0, "commodity": 2.5, "fx": 1.0, "vol": 10.0, "crypto": 5.0}


@dataclass(frozen=True)
class Costs:
    """half_spread_bps  paid on every trade, by asset class, commissions included
    impact            square-root law: impact * daily_vol * sqrt(trade / daily volume). Needs a ``volume`` panel
    borrow_bps        annual fee on short positions in funded assets
    funding_bps       annual spread over cash on borrowed money
    capital           fund size in account currency. It matters only through impact
    """

    half_spread_bps: dict[str, float] = field(default_factory=lambda: dict(HALF_SPREAD_BPS))
    impact: float = 0.7
    borrow_bps: float = 50.0
    funding_bps: float = 60.0
    capital: float = 10e6

    def times(self, k: float) -> Costs:
        """All costs multiplied by k. Impact scales too; capital does not."""
        return replace(
            self,
            half_spread_bps={c: v * k for c, v in self.half_spread_bps.items()},
            impact=self.impact * k,
            borrow_bps=self.borrow_bps * k,
            funding_bps=self.funding_bps * k,
        )

    def spread_vector(self, market: Market) -> np.ndarray:
        missing = set(market.assets["cls"]) - set(self.half_spread_bps)
        if missing:
            raise KeyError(f"no half spread for asset class {sorted(missing)}")
        return market.assets["cls"].map(self.half_spread_bps).to_numpy(float) / 1e4

    def impact_matrix(self, market: Market) -> np.ndarray:
        """Cost per unit traded = matrix * sqrt(weight traded). Uses only volume and volatility known beforehand."""
        return self.impact * np.sqrt(self.capital) * market.illiquidity


FREE = Costs({c: 0.0 for c in HALF_SPREAD_BPS}, 0.0, 0.0, 0.0)
PER_DAY = 1 / BARS_PER_YEAR
