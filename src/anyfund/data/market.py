"""The one data structure everything else reads."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
import pandas as pd

BARS_PER_YEAR = 252
ASSET_CLASSES = ("stock", "equity", "bond", "commodity", "fx", "vol", "crypto")
# Panels with a meaning the built-in strategies understand. Any other name is allowed and passed through.
KNOWN_FIELDS = {
    "volume": "traded value per day, in the account currency",
    "carry": "expected annual return if prices do not move, e.g. roll yield, rate differential, bond carry",
    "book_to_price": "book equity / market equity, dated when it became public",
    "profitability": "gross profits / assets, dated when it became public",
    "surprise": "standardised earnings surprise on the announcement day, NaN on every other day",
}


@dataclass(frozen=True)
class Market:
    """Daily prices for a set of assets, plus whatever else you know about them.

    prices  dates x assets. Total-return prices for things you pay for, back-adjusted excess-return prices for futures.
    assets  one row per asset. Columns: ``cls`` (see ASSET_CLASSES), ``sector``, ``funded`` (False for futures/forwards).
    fields  optional panels shaped like prices. **Index them by the date the value became known**, not the period
            it describes. The library cannot detect a violation of this rule. It is your job.
    rf      daily risk-free return.
    """

    prices: pd.DataFrame
    assets: pd.DataFrame
    fields: dict[str, pd.DataFrame] = field(default_factory=dict)
    rf: pd.Series | None = None
    name: str = "market"

    def __post_init__(self) -> None:
        p = self.prices
        if not isinstance(p.index, pd.DatetimeIndex):
            raise TypeError("prices must have a DatetimeIndex")
        if not p.index.is_monotonic_increasing or p.index.has_duplicates:
            raise ValueError("price dates must be unique and increasing")
        if p.columns.has_duplicates:
            raise ValueError("asset names must be unique")
        if (p <= 0).to_numpy().any():
            raise ValueError("prices must be positive; shift back-adjusted futures or build a return index first")
        a = self.assets.reindex(p.columns).copy()
        if "cls" not in a:
            raise ValueError("assets needs a 'cls' column")
        unknown = set(a["cls"].dropna()) - set(ASSET_CLASSES)
        if unknown or a["cls"].isna().any():
            raise ValueError(f"every asset needs a class from {ASSET_CLASSES}; problem: {sorted(unknown) or 'missing'}")
        if "sector" not in a:
            a["sector"] = a["cls"]
        a["sector"] = a["sector"].fillna(a["cls"])
        if "funded" not in a:
            a["funded"] = a["cls"].isin(["stock", "crypto"])
        a["funded"] = a["funded"].astype(bool)
        rf = pd.Series(0.0, index=p.index) if self.rf is None else self.rf.reindex(p.index).ffill().fillna(0.0)
        object.__setattr__(self, "assets", a)
        object.__setattr__(self, "rf", rf.astype(float))
        object.__setattr__(
            self, "fields", {k: v.reindex(index=p.index, columns=p.columns) for k, v in self.fields.items()}
        )

    @cached_property
    def returns(self) -> pd.DataFrame:
        """Simple returns. A missing price gives a missing return, never a silent zero."""
        return self.prices.pct_change(fill_method=None)

    @cached_property
    def excess(self) -> pd.DataFrame:
        """Returns over cash: funded assets pay the risk-free rate, futures already did."""
        rf = self.rf.to_numpy()[:, None] * self.assets["funded"].to_numpy()[None, :]
        return self.returns - rf

    @cached_property
    def illiquidity(self) -> np.ndarray:
        """Daily volatility over the square root of daily traded value, known the day before. Zero without volume."""
        if "volume" not in self:
            return np.zeros(self.prices.shape)
        vol = self.returns.rolling(63, min_periods=20).std()
        adv = self.fields["volume"].rolling(21, min_periods=5).median()
        return (vol / np.sqrt(adv.where(adv > 0))).shift(1).fillna(0.0).to_numpy()

    def __getitem__(self, name: str) -> pd.DataFrame:
        if name not in self.fields:
            hint = f" ({KNOWN_FIELDS[name]})" if name in KNOWN_FIELDS else ""
            raise KeyError(f"this market has no '{name}' panel{hint}. It has: {sorted(self.fields) or 'none'}")
        return self.fields[name]

    def __contains__(self, name: str) -> bool:
        return name in self.fields

    def __len__(self) -> int:
        return len(self.prices)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.prices.index

    def of(self, *classes: str) -> Market:
        """Only the assets of these classes."""
        keep = self.assets.index[self.assets["cls"].isin(classes)]
        return self.only(keep)

    def only(self, assets) -> Market:
        keep = list(assets)
        return replace(
            self,
            prices=self.prices[keep],
            assets=self.assets.loc[keep],
            fields={k: v[keep] for k, v in self.fields.items()},
        )

    def until(self, date) -> Market:
        """The market as it looked at the close of ``date``. The look-ahead audit is built on this."""
        return self._slice(slice(None, date))

    def since(self, date) -> Market:
        return self._slice(slice(date, None))

    def _slice(self, s: slice) -> Market:
        return replace(
            self,
            prices=self.prices.loc[s],
            fields={k: v.loc[s] for k, v in self.fields.items()},
            rf=self.rf.loc[s],
        )

    def __repr__(self) -> str:
        if not len(self.prices):
            return f"Market({self.name!r}, empty)"
        counts = ", ".join(f"{n} {c}" for c, n in self.assets["cls"].value_counts().items())
        return f"Market({self.name!r}, {self.dates[0].date()}..{self.dates[-1].date()}, {counts})"


def compound(returns: pd.DataFrame | pd.Series, freq: str = "M"):
    """Compound returns to calendar months ('M'), weeks ('W') or quarters ('Q'), labelled by period.

    Periods are used instead of month-end stamps, so a fund that reports on the 30th lines up with a market
    that closed on the 28th.
    """
    key = returns.index if isinstance(returns.index, pd.PeriodIndex) else returns.index.to_period(freq)
    grown = np.log1p(returns.clip(lower=-0.9999)).groupby(key).sum(min_count=1)
    return np.expm1(grown)
