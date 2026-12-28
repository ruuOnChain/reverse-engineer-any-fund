"""An explanation that cannot predict is a story. The clone is the explanation, forced to trade forward."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import stats
from ..backtest import Costs, Result, backtest
from ..data.market import Market
from ..portfolio.fund import Blueprint, Sleeve, combine
from ..stats import block_indices
from .decompose import Problem, search
from .hygiene import estimate_smoothing
from .vocabulary import Vocabulary


@dataclass(frozen=True)
class Clone:
    """weights   exposure to each word, per period, using only fund returns published before that period
    returns   what the clone earned over cash, after trading costs
    target    what the fund earned over cash in the same periods, as reported
    shown     the clone smoothed like the fund, so the two can be compared fairly
    """

    weights: pd.DataFrame
    returns: pd.Series
    target: pd.Series
    shown: pd.Series

    @property
    def tracking_r2(self) -> float:
        """Share of the fund's variance the clone reproduced in months it had not seen. Can be negative."""
        gap = self.target - self.shown
        return float(1 - gap.var() / self.target.var())

    @property
    def correlation(self) -> float:
        a, b = self.target, self.shown
        return float(a.corr(b)) if a.std() > 0 and b.std() > 0 else 0.0

    def excess_over_clone(self) -> stats.Test:
        """What the fund delivered that the clone did not: mean per period, t, one-sided p."""
        return stats.mean_test(self.target - self.returns)

    def latest(self) -> pd.Series:
        w = self.weights.iloc[-1]
        return w[w != 0].sort_values(key=np.abs, ascending=False)

    def book(self, vocabulary: Vocabulary, market: Market) -> pd.DataFrame:
        """Daily positions of the clone, netted across words."""
        used = [w for w in self.weights if (self.weights[w] != 0).any()]
        missing = [w for w in used if w not in vocabulary.books]
        if missing:
            raise ValueError(f"no positions are known for {missing}; build the vocabulary from a market")
        if not used:
            return pd.DataFrame(0.0, market.dates, market.prices.columns)
        period = market.dates.to_period(self.weights.index.freqstr)
        daily = self.weights[used].reindex(period).set_axis(market.dates).fillna(0.0)
        return combine({w: vocabulary.books[w] for w in used}, daily)

    def trade(self, vocabulary: Vocabulary, market: Market, costs: Costs | None = None) -> Result:
        """Run the netted clone through the simulator, with costs on what actually has to be traded."""
        return backtest(self.book(vocabulary, market), market, costs, band=0.0005, name="clone")

    def blueprint(self, name: str = "Clone") -> Blueprint:
        """The latest recipe as a file you can edit, share and run."""
        latest = self.latest()
        if latest.empty:
            raise ValueError("the clone holds only cash; there is no recipe to write down")
        return Blueprint(name, tuple(Sleeve(w, float(v)) for w, v in latest.items()), allocator="fixed", target_vol=None,
                         max_gross=20.0, description="Written by reverse-engineer-any-fund. A hypothesis, not a fact.")


def walk_forward_clone(y: pd.Series, vocabulary: Vocabulary, window: int = 60, minimum: int = 36, refit: int = 3,
                       lag: int = 1, max_words: int = 8, votes: int = 25) -> Clone | None:
    """Re-learn the recipe every few periods from the past only, and hold it until the next lesson.

    ``lag`` is how many periods late the fund reports. With monthly data and lag=1, January is traded on returns up to
    November, because the December number is not out yet when January starts.

    ``votes``: the recipe is learned on this many resampled versions of the window and averaged, because a single search
    has to pick one of several look-alikes. On 240 blind-test funds this raised tracking R2 in every tier, by 0.01 to 0.05.
    It also changes weights more often, so set ``votes=1`` if trading is expensive for you.
    """
    x = vocabulary.returns[vocabulary.tradable]
    y, x = y.align(x, join="inner", axis=0)
    n = len(y)
    if n < minimum + lag + 12:
        return None
    xv, yv = x.to_numpy(float), y.to_numpy(float)
    sign = np.array([w in vocabulary.signed for w in x])
    w = np.zeros((n, x.shape[1]))
    shown = np.zeros(n)
    first = minimum + lag
    for t in range(first, n, refit):
        end = t - lag
        rows = slice(max(0, end - window), end)
        smooth = estimate_smoothing(yv[:end])  # reporting habits outlast recipes, so use all of the past
        sx = smooth.apply(xv[: min(t + refit, n)])
        a, b = sx[rows], yv[rows]
        beta = _learn(b, a, sign, max_words)
        if votes > 1 and beta.any():
            draws = block_indices(len(b), 4, votes, np.random.default_rng(t))
            beta = np.mean([_learn(b[i], a[i], sign, max_words) for i in draws], axis=0)
            beta[np.abs(beta) < 0.1 * np.abs(beta).max()] = 0.0
        ahead = slice(t, min(t + refit, n))
        w[ahead] = beta
        shown[ahead] = sx[ahead] @ beta
    keep = slice(first, None)
    return Clone(
        pd.DataFrame(w, y.index, x.columns).iloc[keep],
        pd.Series((w * xv).sum(1), y.index, name="clone").iloc[keep],
        y.iloc[keep].rename("fund"),
        pd.Series(shown, y.index, name="clone").iloc[keep],
    )


def _learn(y: np.ndarray, x: np.ndarray, sign: np.ndarray, max_words: int) -> np.ndarray:
    p = Problem.of(y, x, sign)
    pick, _ = search(p, max_words)
    beta = np.zeros(x.shape[1])
    if pick:
        beta[pick] = np.linalg.solve(p.gram[np.ix_(pick, pick)], p.xy[pick])
    return beta
