"""Statistics with honest standard errors. Everything here takes plain returns and assumes they are over cash."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats as sps

from .data.market import BARS_PER_YEAR


def periods_per_year(index: pd.Index) -> int:
    """252, 52, 12 or 4, read from the index."""
    if isinstance(index, pd.PeriodIndex):
        step = index.freqstr[0]
        return {"D": 252, "B": 252, "W": 52, "M": 12, "Q": 4, "A": 1, "Y": 1}[step]
    if len(index) < 3:
        raise ValueError("need at least 3 dates to infer the frequency")
    gap = float(np.median(np.diff(index.values).astype("timedelta64[h]").astype(float))) / 24
    for limit, n in ((4, BARS_PER_YEAR), (10, 52), (45, 12), (120, 4)):
        if gap <= limit:
            return n
    return 1


def sharpe(r, periods: int = BARS_PER_YEAR) -> float:
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    s = r.std(ddof=1) if len(r) > 2 else 0.0
    return float(r.mean() / s * np.sqrt(periods)) if s > 1e-12 else 0.0


def drawdown(r: pd.Series) -> pd.Series:
    """Depth below the previous peak, counting the starting value as a peak."""
    nav = (1 + r.fillna(0)).cumprod()
    return nav / nav.cummax().clip(lower=1.0) - 1


def summary(r: pd.Series, periods: int | None = None) -> pd.Series:
    r = r.dropna()
    periods = periods or periods_per_year(r.index)
    ann = r.mean() * periods
    vol = r.std() * np.sqrt(periods)
    dd = drawdown(r)
    under = (dd < 0).astype(int)
    spell = under.groupby((under == 0).cumsum()).sum().max()
    return pd.Series(
        {
            "annual_return": ann,
            "annual_vol": vol,
            "sharpe": sharpe(r, periods),
            "t_stat": mean_test(r).t,
            "max_drawdown": dd.min(),
            "longest_drawdown_years": spell / periods,
            "skew": sps.skew(r) if vol > 0 else 0.0,
            "excess_kurtosis": sps.kurtosis(r) if vol > 0 else 0.0,
            "worst_period": r.min(),
            "hit_rate": (r > 0).mean(),
        }
    )


class Fit(NamedTuple):
    beta: np.ndarray
    se: np.ndarray
    t: np.ndarray
    resid: np.ndarray
    r2: float


class Test(NamedTuple):
    mean: float
    t: float
    p: float


def newey_west_lags(n: int) -> int:
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def ols(y: np.ndarray, x: np.ndarray, lags: int | None = None) -> Fit:
    """Least squares with Newey-West standard errors. ``x`` must already contain a constant if you want one."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    n, k = x.shape
    if n <= k:
        raise ValueError(f"{n} observations cannot identify {k} coefficients")
    inv = np.linalg.pinv(x.T @ x)
    beta = inv @ (x.T @ y)
    u = y - x @ beta
    lags = newey_west_lags(n) if lags is None else lags
    g = x * u[:, None]
    s = g.T @ g
    for j in range(1, min(lags, n - 1) + 1):
        c = g[j:].T @ g[:-j]
        s += (1 - j / (lags + 1)) * (c + c.T)
    cov = inv @ s @ inv * n / (n - k)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    t = np.divide(beta, se, out=np.zeros(k), where=se > 1e-15)
    tss = ((y - y.mean()) ** 2).sum()
    return Fit(beta, se, t, u, float(1 - (u @ u) / tss) if tss > 0 else 0.0)


def mean_test(r) -> Test:
    """Is the mean different from zero? Newey-West, one-sided p-value for 'greater than zero'."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if len(r) < 8 or r.std() < 1e-14:
        return Test(float(r.mean()) if len(r) else 0.0, 0.0, 1.0)
    f = ols(r, np.ones((len(r), 1)))
    return Test(float(f.beta[0]), float(f.t[0]), float(sps.t.sf(f.t[0], len(r) - 1)))


def block_indices(n: int, block: float, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Stationary bootstrap (Politis and Romano, 1994): reps x n row numbers in blocks of random length."""
    new = rng.random((reps, n)) < 1 / max(block, 1)
    new[:, 0] = True
    starts = rng.integers(0, n, (reps, n))
    pos = np.arange(n)
    anchor = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    return (np.take_along_axis(starts, anchor, 1) + pos - anchor) % n


def ljung_box(r, lags: int) -> tuple[float, float]:
    """Statistic and p-value for 'no serial correlation up to this lag'."""
    x = np.asarray(r, float)
    x = x - x.mean()
    n = len(x)
    rho = np.array([(x[k:] @ x[:-k]) / (x @ x) for k in range(1, lags + 1)])
    q = n * (n + 2) * float(np.sum(rho**2 / (n - np.arange(1, lags + 1))))
    return q, float(sps.chi2.sf(q, lags))
