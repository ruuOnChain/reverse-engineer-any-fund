from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.market import Market
from .base import strategy


@strategy("relative value", "stock", every="D", min_assets=10)
def pairs_trading(m: Market, formation=252, max_pairs=12, enter=1.5, leave=0.25, stop=4.0, min_t=3.3) -> pd.DataFrame:
    """Pairs that revert.

    Idea: Two stocks with the same business share a price. When they part without news, they meet again.
    Rules: Twice a year, test every pair inside a sector for a mean-reverting spread over the past year (Dickey-Fuller).
        Keep the strongest, each stock in at most two pairs. Trade when the spread is 1.5 deviations wide, close when it
        returns, and give up for the season at 4.
    Who pays: Traders who push one of the two and do not look at the other.
    Fails when: The pair parts for a real reason, such as a merger, a lawsuit or a new product.
    Sources: Gatev, Goetzmann and Rouwenhorst (2006); Engle and Granger (1987).
    """
    log_p = np.log(m.prices.ffill()).to_numpy()
    n, k = log_p.shape
    sector = m.assets["sector"].to_numpy()
    ia, ib = np.triu_indices(k, 1)
    same = sector[ia] == sector[ib]
    ia, ib = ia[same], ib[same]
    season = m.dates.year * 2 + (m.dates.month > 6)
    starts = np.flatnonzero(np.r_[True, season[1:] != season[:-1]])
    out = np.full((n, k), np.nan)
    for i, t0 in enumerate(starts):
        t1 = starts[i + 1] if i + 1 < len(starts) else n
        if t0 < formation:
            continue
        past = log_p[t0 + 1 - formation : t0 + 1]
        good = np.isfinite(past).all(axis=0)
        a, b = ia[good[ia] & good[ib]], ib[good[ia] & good[ib]]
        out[t0:t1] = 0.0
        if not len(a):
            continue
        spread = past[:, a] - past[:, b]
        centre, width = spread.mean(0), spread.std(0) + 1e-12
        strength = _dickey_fuller(spread)
        used = np.zeros(k, int)
        for j in np.argsort(strength):
            if strength[j] > -min_t or max_pairs <= 0:
                break
            if used[a[j]] >= 2 or used[b[j]] >= 2:
                continue
            used[a[j]] += 1
            used[b[j]] += 1
            z = (log_p[t0:t1, a[j]] - log_p[t0:t1, b[j]] - centre[j]) / width[j]
            pos = _pair_position(z, enter, leave, stop)
            out[t0:t1, a[j]] += pos
            out[t0:t1, b[j]] -= pos
            if (used.sum() // 2) >= max_pairs:
                break
    return pd.DataFrame(out, m.dates, m.prices.columns)


def _dickey_fuller(x: np.ndarray) -> np.ndarray:
    """t-statistic of mean reversion for each column. More negative means a stronger pull back."""
    lag, d = x[:-1] - x[:-1].mean(0), np.diff(x, axis=0)
    d = d - d.mean(0)
    sxx = (lag**2).sum(0) + 1e-18
    b = (lag * d).sum(0) / sxx
    s2 = ((d - b * lag) ** 2).sum(0) / (len(d) - 2)
    return b / np.sqrt(s2 / sxx)


def _pair_position(z: np.ndarray, enter: float, leave: float, stop: float) -> np.ndarray:
    pos, out, dead = 0.0, np.zeros(len(z)), False
    for t, v in enumerate(z):
        if dead or not np.isfinite(v):
            pos = 0.0
        elif abs(v) > stop:
            pos, dead = 0.0, True
        elif pos == 0 and abs(v) > enter:
            pos = -np.sign(v)
        elif pos != 0 and v * -pos < leave:
            pos = 0.0
        out[t] = pos
    return out


@strategy("relative value", "stock", every="D", min_assets=30)
def pca_residuals(m: Market, window=252, factors=8, fit=60, enter=1.25, leave=0.5) -> pd.DataFrame:
    """Statistical arbitrage on principal-component residuals.

    Idea: Strip out everything stocks have in common. What is left is mostly pressure from impatient orders, and fades.
    Rules: Each month extract eigenportfolios from the past year's correlations. Each day regress 60 days of each stock's
        returns on them, model the summed residual as mean reverting, and trade its distance from equilibrium. Only trade
        if it reverts fast enough. Hedge every position with the eigenportfolios.
    Who pays: Investors who demand liquidity in single stocks.
    Fails when: Many funds hold the same book and all leave at once, as in August 2007.
    Sources: Avellaneda and Lee (2010); Khandani and Lo (2007), What Happened to the Quants?
    """
    r = m.excess.fillna(0.0).to_numpy()
    seen = m.prices.notna().rolling(window, min_periods=window).sum().eq(window).to_numpy()
    n, k = r.shape
    month = m.dates.to_period("M").asi8
    out, state, eig = np.full((n, k), np.nan), np.zeros(k), None
    x_time = np.arange(fit, dtype=float)
    for t in range(window, n):
        if eig is None or month[t] != month[t - 1]:
            past = r[t + 1 - window : t + 1]
            sd = past.std(0)
            use = np.flatnonzero(seen[t] & (sd > 1e-9))
            eig = np.zeros((k, factors))
            if len(use) > 2 * factors:
                _, vec = np.linalg.eigh(np.corrcoef(past[:, use].T))
                eig[use] = vec[:, -factors:] / sd[use, None]
                eig /= np.abs(eig).sum(0)
        y = r[t + 1 - fit : t + 1]
        f = np.column_stack([np.ones(len(x_time)), y @ eig])
        coef = np.linalg.lstsq(f, y, rcond=None)[0]
        path = np.cumsum(y - f @ coef, axis=0)
        lag, now = path[:-1], path[1:]
        lm, nm = lag.mean(0), now.mean(0)
        slope = ((lag - lm) * (now - nm)).sum(0) / (((lag - lm) ** 2).sum(0) + 1e-18)
        level = nm - slope * lm
        ok = (slope > 0) & (slope < np.exp(-2 / fit)) & seen[t]
        with np.errstate(all="ignore"):
            noise = (now - level - slope * lag).std(0)
            score = np.where(ok, (path[-1] - level / (1 - slope)) / (noise / np.sqrt(1 - slope**2)), 0.0)
        score = np.nan_to_num(score)
        state = np.where(np.abs(score) > enter, -np.sign(score), np.where(state * -score < leave, 0.0, state))
        state = np.where(ok, state, 0.0)
        risk = state / (y.std(0) + 1e-9)
        out[t] = risk - eig @ (coef[1:] @ risk)
    return pd.DataFrame(out, m.dates, m.prices.columns)
