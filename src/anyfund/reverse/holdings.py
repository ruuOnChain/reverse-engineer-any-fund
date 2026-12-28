"""Read a manager's habits from disclosed positions, such as a series of 13F filings.

Know what is missing. A 13F shows long US-listed positions at quarter end, up to 45 days late. It shows no shorts, no
cash, no futures, no foreign shares and nothing traded within the quarter. For a long-term stock picker that is most of
the story. For a market-neutral or fast fund it is close to none of it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import stats
from ..backtest import Costs, Result, backtest
from ..data.market import Market, compound
from ..strategies.base import rolling_beta


@dataclass(frozen=True)
class HoldingsReport:
    """shape       per filing: number of names, effective number, top-10 share, turnover, share found in the market
    tilts       per trait: average position-weighted score against the universe, with a t-statistic
    habits      per trait: what the manager buys (+) and sells (-) between filings, with a t-statistic
    copycat     a portfolio that buys each filing once it is public
    timing      return of buys minus sells in the quarter after the report date
    """

    shape: pd.DataFrame
    tilts: pd.DataFrame
    habits: pd.DataFrame
    copycat: Result
    timing: stats.Test
    lag_days: int

    def text(self) -> str:
        s = self.shape.mean()
        out = [
            f"{len(self.shape)} filings, {s['names']:.0f} names, equal to {s['effective_names']:.0f} equal positions. "
            f"Top ten hold {s['top_10']:.0%}. {s['turnover']:.0%} of the book changes per filing.",
            f"{s['coverage']:.0%} of the filed value was found in your market.",
        ]
        for label, table in (("Owns", self.tilts), ("Buys", self.habits)):
            strong = table[table["t"].abs() >= 2.5].sort_values("t", key=np.abs, ascending=False)
            for trait, row in strong.iterrows():
                out.append(f"{label} {'high' if row['mean'] > 0 else 'low'} {trait} (t={row['t']:.1f}).")
        c = self.copycat.summary()
        out.append(f"Copying each filing {self.lag_days} days late: Sharpe {c['sharpe']:.2f} after costs.")
        out.append(f"Buys beat sells by {self.timing.mean:.2%} in the next quarter (t={self.timing.t:.1f}).")
        return "\n".join(f"- {x}" for x in out)


def traits(market: Market) -> dict[str, pd.DataFrame]:
    """What can be known about a stock at each date from this market. Each is a cross-sectional z-score."""
    p = market.prices
    raw = {
        "beta": rolling_beta(market),
        "volatility": market.excess.rolling(126, min_periods=60).std(),
        "past-year return": p.shift(21) / p.shift(252) - 1,
        "past-month return": p / p.shift(21) - 1,
    }
    if "volume" in market:
        raw["trading volume"] = np.log(market["volume"].rolling(63, min_periods=20).mean())
    for name, label in (("book_to_price", "book-to-price"), ("profitability", "profitability")):
        if name in market:
            raw[label] = market[name]
    return {k: v.clip(v.quantile(0.02, axis=1), v.quantile(0.98, axis=1), axis=0)
            .pipe(lambda d: d.sub(d.mean(axis=1), axis=0).div(d.std(axis=1).replace(0, np.nan), axis=0))
            for k, v in raw.items()}


def analyse_holdings(weights: pd.DataFrame, market: Market, lag_days: int = 45, costs: Costs | None = None,
                     cls: str = "stock") -> HoldingsReport:
    """weights: report dates x assets, as made by ``holdings_panel``. Needs at least 4 filings."""
    m = market.of(cls)
    known = weights.reindex(columns=m.prices.columns).fillna(0.0)
    weights = weights.sort_index()
    known = known.loc[weights.index]
    inside = (weights.index >= m.dates[0]) & (weights.index <= m.dates[-1])
    weights, known = weights[inside], known[inside]
    if len(weights) < 4:
        raise ValueError(f"only {len(weights)} filings overlap the market; at least 4 are needed")
    coverage = known.sum(axis=1)
    if coverage.median() < 0.3:
        raise ValueError(f"only {coverage.median():.0%} of the filed value maps to your market; check the ticker map")
    book = known.div(coverage.where(coverage > 0), axis=0).fillna(0.0)

    at = m.dates[m.dates.searchsorted(book.index, side="right") - 1]
    price = m.prices.ffill().loc[at].set_axis(book.index)
    growth = (price / price.shift(1)).fillna(1.0)
    drifted = (book.shift(1) * growth).pipe(lambda d: d.div(d.sum(axis=1), axis=0))
    trades = (book - drifted).iloc[1:]

    sorted_w = np.sort(weights.to_numpy(), axis=1)[:, ::-1]
    shape = pd.DataFrame(
        {
            "names": (weights > 0).sum(axis=1),
            "effective_names": 1 / (weights.div(weights.sum(axis=1), axis=0) ** 2).sum(axis=1),
            "top_10": sorted_w[:, :10].sum(1) / weights.sum(axis=1),
            "turnover": trades.abs().sum(axis=1).reindex(book.index) / 2,
            "coverage": coverage,
        }
    )
    score = {k: v.loc[at].set_axis(book.index).fillna(0.0) for k, v in traits(m).items()}
    tilts = _tests({k: (book * z).sum(axis=1) for k, z in score.items()})
    habits = _tests(_habit_coefficients(trades, {k: z.loc[trades.index] for k, z in score.items()}))

    ahead = (price.shift(-1) / price - 1).loc[trades.index]
    buys, sells = trades.clip(lower=0), -trades.clip(upper=0)
    spread = (buys * ahead).sum(axis=1) / buys.sum(axis=1) - (sells * ahead).sum(axis=1) / sells.sum(axis=1)

    public = pd.DataFrame(np.nan, m.dates, m.prices.columns)
    for date, row in book.iterrows():
        i = m.dates.searchsorted(date + pd.Timedelta(days=lag_days))
        if i < len(m.dates):
            public.iloc[i] = row.to_numpy()
    return HoldingsReport(shape, tilts, habits, backtest(public, m, costs, name="copycat"),
                          stats.mean_test(spread.iloc[:-1].dropna()), lag_days)


def _habit_coefficients(trades: pd.DataFrame, score: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
    """Fama and MacBeth (1973): explain each quarter's trades with traits known at the time, then test the averages."""
    names = list(score)
    rows = {}
    for date, t in trades.iterrows():
        x = np.column_stack([np.ones(len(t)), *[score[k].loc[date] for k in names]])
        sd = t.std()
        if sd > 0:
            rows[date] = np.linalg.lstsq(x, t.to_numpy() / sd, rcond=None)[0][1:]
    table = pd.DataFrame(rows, index=names).T
    return {k: table[k] for k in names}


def _tests(series: dict[str, pd.Series]) -> pd.DataFrame:
    rows = {}
    for k, s in series.items():
        x = s.dropna().to_numpy()
        se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 2 else np.nan
        # Tilts persist from filing to filing, so correct the error for overlap when there is enough data to do it.
        t = stats.mean_test(x).t if len(x) >= 8 else x.mean() / se
        rows[k] = {"mean": x.mean(), "t": t}
    return pd.DataFrame(rows).T


def return_gap(reported: pd.Series, weights: pd.DataFrame, market: Market, cls: str = "stock") -> stats.Test:
    """Kacperczyk, Sialm and Zheng (2008): the fund's return minus the return of its disclosed book.

    Positive: the unseen part (trading inside the quarter, shorts, other assets) adds value. Pass returns before fees.
    """
    m = market.of(cls)
    target = pd.DataFrame(np.nan, m.dates, m.prices.columns)
    known = weights.reindex(columns=m.prices.columns).fillna(0.0)
    for date, row in known.iterrows():
        i = m.dates.searchsorted(date, side="right") - 1
        if i >= 0 and row.sum() > 0:
            target.iloc[i] = (row / row.sum()).to_numpy()
    from ..backtest import FREE

    book = backtest(target, m, FREE, delay=0, name="disclosed")
    disclosed = compound(book.returns.loc[book.live() :])
    fund = reported if isinstance(reported.index, pd.PeriodIndex) else compound(reported)
    gap = (fund - disclosed).dropna()
    return stats.mean_test(gap)
