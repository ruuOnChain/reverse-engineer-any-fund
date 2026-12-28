"""Fund fees, forward and backward."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fees:
    """management   annual, charged every period on net asset value
    performance  share of new profit above the high-water mark, accrued every period and paid at year end
    """

    management: float = 0.02
    performance: float = 0.20

    def __post_init__(self):
        if not 0 <= self.management < 1 or not 0 <= self.performance < 1:
            raise ValueError("fees are fractions: 2 and 20 is Fees(0.02, 0.20)")

    def charge(self, gross: pd.Series) -> pd.Series:
        """Net returns an investor who was there from the start would see."""
        out, before, high, net = [], 1.0, 1.0, 1.0
        for r, year_end, keep in self._walk(gross):
            before = before * (1 + r) * keep
            now = before - self.performance * max(0.0, before - high)
            out.append(now / net - 1)
            net = now
            if year_end:
                before, high = net, max(high, net)
        return pd.Series(out, gross.index, name=gross.name)

    def undo(self, net_returns: pd.Series) -> pd.Series:
        """Gross returns that would have produced these net returns under the same terms."""
        out, before, high, net = [], 1.0, 1.0, 1.0
        p = self.performance
        for r, year_end, keep in self._walk(net_returns):
            now = net * (1 + r)
            accrued = (now - p * high) / (1 - p) if now > high else now
            out.append(accrued / (before * keep) - 1)
            before, net = accrued, now
            if year_end:
                before, high = net, max(high, net)
        return pd.Series(out, net_returns.index, name=net_returns.name)

    def _walk(self, r: pd.Series):
        from .stats import periods_per_year

        keep = 1 - self.management / periods_per_year(r.index)
        years = np.asarray(r.index.year)
        ends = np.r_[years[1:] != years[:-1], True]
        return zip(r.to_numpy(float), ends, np.full(len(r), keep))
