"""Turn target weights into a track record.

Timing, stated once. Weights in row t may use everything known at the close of t. With ``delay=1`` they are filled at
the close of t+1 and earn from t+2 on. ``delay=0`` fills at the close they were computed on, which is only honest if
you can compute and trade in the closing auction. A row of NaN means 'do nothing': positions drift with prices.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import pandas as pd

from .. import stats
from ..data.market import Market, compound
from .costs import PER_DAY, Costs


@dataclass(frozen=True)
class Result:
    """returns   net of costs, including interest on cash
    ledger    one column per source of profit or cost, in fractions of NAV
    held      weights at each close, after trading
    """

    name: str
    returns: pd.Series
    ledger: pd.DataFrame
    held: pd.DataFrame
    turnover: pd.Series
    rf: pd.Series

    @cached_property
    def excess(self) -> pd.Series:
        return (self.returns - self.rf).rename(self.name)

    @cached_property
    def gross(self) -> pd.Series:
        """Excess return before trading costs and fees."""
        return self.ledger["positions"].rename(self.name)

    def monthly(self) -> pd.Series:
        return compound(self.returns).rename(self.name)

    def summary(self) -> pd.Series:
        live = self.live()
        out = stats.summary(self.excess.loc[live:])
        out["gross_sharpe"] = stats.sharpe(self.gross.loc[live:])
        out["turnover_per_year"] = self.turnover.loc[live:].mean() * 252
        out["cost_per_year"] = -self.ledger[["spread", "impact", "borrow", "funding"]].loc[live:].sum(axis=1).mean() * 252
        out["gross_leverage"] = self.held.abs().sum(axis=1).loc[live:].mean()
        out["net_leverage"] = self.held.sum(axis=1).loc[live:].mean()
        return out

    def live(self) -> pd.Timestamp:
        """First day with a position. Statistics start here, so that warm-up days do not dilute them."""
        on = self.held.abs().sum(axis=1) > 0
        return on.idxmax() if on.any() else self.held.index[0]


def backtest(
    weights: pd.DataFrame,
    market: Market,
    costs: Costs | None = None,
    delay: int = 1,
    band: float = 0.0,
    name: str = "portfolio",
) -> Result:
    """Simulate a weights panel.

    band  skip trades smaller than this fraction of NAV. Exits always trade.
    """
    if delay < 0:
        raise ValueError("a negative delay trades on the future")
    costs = costs or Costs()
    extra = set(weights.columns) - set(market.prices.columns)
    if extra:
        raise KeyError(f"weights for assets that are not in the market: {sorted(extra)[:5]}")
    if not weights.index.isin(market.dates).all():
        raise ValueError("weights have dates that are not in the market")
    target = weights.reindex(index=market.dates, columns=market.prices.columns)
    active = target.notna().any(axis=1).to_numpy()
    target = np.where(active[:, None], target.fillna(0.0), np.nan)
    if np.isinf(target).any():
        raise ValueError("infinite weights")

    price = market.prices.to_numpy()
    tradable = np.isfinite(price)
    # A gap in prices is bridged: the return across the gap lands on the day the price comes back.
    known = market.prices.ffill().to_numpy()
    with np.errstate(invalid="ignore"):
        ret = np.vstack([np.zeros(known.shape[1]), known[1:] / known[:-1] - 1])
    ret = np.nan_to_num(ret)
    last = np.where(tradable.any(0), len(price) - 1 - tradable[::-1].argmax(0), -1)
    funded = market.assets["funded"].to_numpy()
    rf = market.rf.to_numpy()
    spread = costs.spread_vector(market)
    impact = costs.impact_matrix(market)
    borrow, funding = costs.borrow_bps / 1e4 * PER_DAY, costs.funding_bps / 1e4 * PER_DAY

    n, k = ret.shape
    w = np.zeros(k)
    held, ledger, turnover = np.zeros((n, k)), np.zeros((n, 6)), np.zeros(n)
    for t in range(n):
        own = w[funded]
        pnl = w @ ret[t] - own.sum() * rf[t]
        lend = -borrow * -own[own < 0].sum()
        fund = -funding * max(0.0, own[own > 0].sum() - 1.0)
        nav = 1 + pnl + rf[t] + lend + fund
        if nav <= 0:
            raise ArithmeticError(f"'{name}' lost everything on {market.dates[t].date()}; reduce its leverage")
        w = w * (1 + ret[t]) / nav
        gone = (last < t) & (w != 0)
        w[gone] = 0.0  # delisted: settled at the last price we saw
        s = t - delay
        if s >= 0 and active[s]:
            trade = np.where(tradable[t], target[s] - w, 0.0)
            if band:
                trade[(np.abs(trade) < band) & (target[s] != 0)] = 0.0
            size = np.abs(trade)
            ledger[t, 2] = -(size @ spread)
            ledger[t, 3] = -(size**1.5 @ impact[t])
            turnover[t] = size.sum()
            w = (w + trade) / (1 + ledger[t, 2] + ledger[t, 3])  # costs shrink the fund, not the positions
        ledger[t, 0], ledger[t, 1], ledger[t, 4], ledger[t, 5] = pnl, rf[t], lend, fund
        held[t] = w
    cols = ["positions", "cash", "spread", "impact", "borrow", "funding"]
    book = pd.DataFrame(ledger, index=market.dates, columns=cols)
    return Result(
        name,
        book.sum(axis=1).rename(name),
        book,
        pd.DataFrame(held, index=market.dates, columns=market.prices.columns),
        pd.Series(turnover, index=market.dates, name=name),
        market.rf,
    )


def capacity(weights: pd.DataFrame, market: Market, sizes=(1e6, 1e7, 1e8, 1e9, 1e10), costs: Costs | None = None,
             **kwargs) -> pd.DataFrame:
    """The same strategy at different fund sizes. Shows where market impact eats the edge."""
    if "volume" not in market:
        raise KeyError("capacity needs a 'volume' panel")
    costs = costs or Costs()
    rows = {}
    for size in sizes:
        s = backtest(weights, market, replace(costs, capital=size), **kwargs).summary()
        rows[size] = s[["sharpe", "annual_return", "cost_per_year"]]
    out = pd.DataFrame(rows).T
    out["profit_per_year"] = out["annual_return"] * out.index
    out.index.name = "capital"
    return out
