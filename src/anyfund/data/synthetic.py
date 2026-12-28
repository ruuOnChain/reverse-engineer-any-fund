"""A market whose secrets are known.

Real data cannot tell you whether an inference engine is right, because nobody outside the fund knows the answer.
This market can. Every effect a strategy claims to harvest is planted here on purpose, and ``strength`` turns all of
them off. A strategy that earns money at ``strength=0`` has a bug. **Profit in this market is not evidence of profit in
yours.** It only shows that the code finds the effect it was written to find.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .market import BARS_PER_YEAR, Market

SECTORS = ("tech", "health", "energy", "finance", "consumer", "industry")
MACRO = {
    # name: class, annual idiosyncratic vol, loadings on (growth, rates, dollar, commodity)
    "EQ_US": ("equity", 0.05, (1.00, 0.0, 0.0, 0.0)),
    "EQ_EU": ("equity", 0.09, (1.05, 0.0, -0.2, 0.0)),
    "EQ_JP": ("equity", 0.12, (0.90, -0.1, 0.4, 0.0)),
    "EQ_EM": ("equity", 0.12, (1.10, 0.1, -0.5, 0.2)),
    "BD_US": ("bond", 0.02, (0.0, 1.0, 0.0, 0.0)),
    "BD_DE": ("bond", 0.03, (0.0, 0.8, 0.0, 0.0)),
    "BD_UK": ("bond", 0.04, (0.0, 0.9, 0.0, 0.0)),
    "BD_JP": ("bond", 0.02, (0.0, 0.4, 0.0, 0.0)),
    "CM_OIL": ("commodity", 0.24, (0.35, 0.0, -0.3, 1.2)),
    "CM_GAS": ("commodity", 0.38, (0.0, 0.0, 0.0, 0.8)),
    "CM_GOLD": ("commodity", 0.12, (-0.1, 0.5, -0.8, 0.3)),
    "CM_COPPER": ("commodity", 0.15, (0.4, 0.0, -0.4, 0.8)),
    "CM_CORN": ("commodity", 0.22, (0.0, 0.0, -0.2, 0.6)),
    "CM_SOY": ("commodity", 0.19, (0.0, 0.0, -0.2, 0.6)),
    "FX_EUR": ("fx", 0.05, (0.0, 0.0, -1.0, 0.0)),
    "FX_JPY": ("fx", 0.07, (-0.15, 0.4, -0.7, 0.0)),
    "FX_AUD": ("fx", 0.07, (0.2, 0.0, -1.0, 0.2)),
    "FX_GBP": ("fx", 0.06, (0.05, 0.0, -0.9, 0.0)),
}


def _ar(rng: np.random.Generator, n: int, k: int, half_life: float) -> np.ndarray:
    """k independent AR(1) paths with unit variance, started in their stationary distribution."""
    phi = 0.5 ** (1 / half_life)
    e = rng.standard_normal((n, k)) * np.sqrt(1 - phi**2)
    e[0] = rng.standard_normal(k)
    out = np.empty_like(e)
    out[0] = e[0]
    for t in range(1, n):
        out[t] = phi * out[t - 1] + e[t]
    return out


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-12)


def synthetic_market(
    years: float = 12, stocks: int = 60, seed: int = 0, strength: float = 1.0, end: str | None = None
) -> Market:
    """Stocks, index futures, bonds, commodities, currencies and a volatility future.

    Planted when ``strength`` > 0: asset-class premia, trends, carry, value, quality, stock and sector momentum, low beta,
    short-term reversal, twin convergence, earnings drift, a variance premium and a turn-of-month flow. Volatility
    clusters, crises arrive in regimes and shocks are fat-tailed at any strength.

    ``end`` is the last day, today by default. The shocks depend on the seed only, but month ends move with the calendar.
    To repeat a result exactly on another day, pass the same ``end`` as well as the same ``seed``.
    """
    rng = np.random.default_rng(seed)
    day = 1 / BARS_PER_YEAR
    n = int(round(years * BARS_PER_YEAR))
    dates = pd.bdate_range(end=pd.Timestamp(end) if end else pd.Timestamp.today().normalize(), periods=n)

    # Regimes: calm most of the time, stress in clusters.
    stress = np.zeros(n, dtype=bool)
    u = rng.random(n)
    for t in range(1, n):
        stress[t] = u[t] > 1 / 90 if stress[t - 1] else u[t] < 1 / 550

    def shocks(k: int) -> np.ndarray:
        return rng.standard_t(6, size=(n, k)) / np.sqrt(6 / 4)

    # Common factors: growth, rates, dollar, commodity.
    raw = shocks(4)
    link = np.where(stress, -0.5, -0.15)
    raw[:, 1] = link * raw[:, 0] + np.sqrt(1 - link**2) * raw[:, 1]
    calm_vol, stress_vol = np.array([0.12, 0.055, 0.06, 0.12]), np.array([0.30, 0.09, 0.10, 0.22])
    vol = np.where(stress[:, None], stress_vol, calm_vol)
    premium = np.where(stress[:, None], [-0.25, 0.06, 0.03, -0.12], [0.105, 0.022, 0.0, 0.015])
    month = dates.month.to_numpy()
    first_days = np.zeros(n, dtype=bool)
    turn = np.flatnonzero(np.r_[False, month[1:] != month[:-1]])
    for t in turn:
        first_days[t : t + 3] = True
    drift = premium * day
    drift[:, 0] += np.where(first_days, 0.0011, 0.0)
    factor = raw * vol * np.sqrt(day) + strength * drift

    # Macro assets.
    names = list(MACRO)
    own_vol = np.array([MACRO[a][1] for a in names])
    load = np.array([MACRO[a][2] for a in names])
    total_vol = np.sqrt(own_vol**2 + (load**2 @ (calm_vol**2)))
    trend = _ar(rng, n, len(names), 130)
    carry = 0.35 * total_vol * _ar(rng, n, len(names), 300)
    macro = factor @ load.T + shocks(len(names)) * own_vol * np.sqrt(day)
    macro += strength * day * (0.65 * total_vol * trend + 0.55 * carry)

    # Volatility future: jumps when growth falls, bleeds the rest of the time.
    bleed = np.where(stress, 0.25, -0.55)
    vol_ret = -3.6 * raw[:, 0] * vol[:, 0] * np.sqrt(day) + shocks(1)[:, 0] * 0.25 * np.sqrt(day) + strength * bleed * day
    vol_carry = np.where(stress, 0.25, -0.45) + 0.15 * _ar(rng, n, 1, 10)[:, 0]

    rf = (0.02 + 0.01 * _ar(rng, n, 1, 500)[:, 0]).clip(0) * day
    stock, bp, quality, surprise, sector = _stocks(rng, n, stocks, factor[:, 0], stress, strength, shocks)
    stock += rf[:, None]

    ids = [f"S{i:03d}_{SECTORS[s][:3].upper()}" for i, s in enumerate(sector)]
    columns = [*ids, *names, "VOL_FUT"]
    ret = np.clip(np.column_stack([stock, macro, vol_ret]), -0.6, 1.5)
    prices = 100 * np.cumprod(1 + ret, axis=0)
    assets = pd.DataFrame(
        {
            "cls": ["stock"] * stocks + [MACRO[a][0] for a in names] + ["vol"],
            "sector": [SECTORS[s] for s in sector] + [MACRO[a][0] for a in names] + ["vol"],
            "funded": [True] * stocks + [False] * (len(names) + 1),
        },
        index=columns,
    )

    def panel(values: np.ndarray, cols: list[str]) -> pd.DataFrame:
        return pd.DataFrame(values, index=dates, columns=cols).reindex(columns=columns)

    size = np.r_[np.exp(rng.normal(np.log(4e8), 0.9, stocks)), np.full(len(names), 5e9), 1e9]
    volume = size * np.exp(0.35 * rng.standard_normal((n, len(columns))) + 0.4 * stress[:, None])
    fields = {
        "volume": panel(volume, columns),
        "carry": panel(np.column_stack([carry, vol_carry]), [*names, "VOL_FUT"]),
        "book_to_price": panel(bp, ids),
        "profitability": panel(quality, ids),
        "surprise": panel(surprise, ids),
    }
    label = "synthetic" if strength else "synthetic (no effects)"
    return Market(pd.DataFrame(prices, index=dates, columns=columns), assets, fields, pd.Series(rf, dates), label)


def _stocks(rng, n, k, growth, stress, strength, shocks):
    day = 1 / BARS_PER_YEAR
    sector = np.arange(k) % len(SECTORS)
    beta = np.clip(rng.normal(1.0, 0.35, k), 0.3, 1.9)
    v = _ar(rng, n, k, 500)
    q = _ar(rng, n, k, 900)
    hidden = _ar(rng, n, k, 110)
    # Twins: the last stocks are the same business as the first ones, listed twice.
    twins = k // 5 // len(SECTORS) * len(SECTORS)
    a, b = np.arange(twins), np.arange(k - twins, k)
    sector[b], beta[b] = sector[a], beta[a]
    v[:, b], q[:, b], hidden[:, b] = v[:, a], q[:, a], hidden[:, a]
    sector_ret = shocks(len(SECTORS)) * 0.09 * np.sqrt(day)
    sector_ret += strength * 0.075 * _ar(rng, n, len(SECTORS), 130) * day
    # Styles are priced *and* risky: each has its own shocks, so its return stream can be told apart.
    style = shocks(4) * np.array([0.045, 0.030, 0.050, 0.035]) * np.sqrt(day)
    own = shocks(k) * rng.uniform(0.16, 0.30, k) * np.sqrt(day)

    # Temporary price pressure: a mean-reverting component that adds noise today and gives it back over days.
    phi = 0.5 ** (1 / 5)
    push = shocks(k) * 0.0085 * strength
    pressure = np.zeros((n, k))
    for t in range(1, n):
        pressure[t] = phi * pressure[t - 1] + push[t]
    reversal = np.diff(pressure, axis=0, prepend=pressure[:1])
    # With effects off the gap between twins is a random walk, so there is nothing to converge.
    own[:, b] = own[:, a]
    gap = 0.045 * _ar(rng, n, twins, 12) if strength else np.cumsum(shocks(twins) * 0.012, axis=0)
    reversal[:, b] = reversal[:, a] + np.diff(gap, axis=0, prepend=gap[:1])

    surprise = np.full((n, k), np.nan)
    event = np.zeros((n, k))
    offset = rng.integers(0, 63, k)
    twin_of = dict(zip(b, a))
    for i in range(k):
        for t in range(offset[twin_of.get(i, i)], n, 63):
            s = surprise[t, twin_of[i]] if i in twin_of else rng.standard_normal()
            surprise[t, i] = s
            event[t, i] += 0.018 * s
            event[t + 1 : t + 41, i] += strength * 0.00025 * s

    out = np.empty((n, k))
    log_price = np.zeros((n + 1, k))
    mom = np.zeros(k)
    mkt = growth
    for t in range(n):
        if t % 21 == 0 and t > 252:
            mom = _z(log_price[t - 21] - log_price[t - 252])
        zv, zq = _z(v[t]), _z(q[t])
        expected = (0.040 * zv + 0.028 * zq + 0.070 * _z(hidden[t]) + 0.030 * mom - 0.10 * (beta - 1)) * day
        out[t] = (
            beta * mkt[t]
            + sector_ret[t, sector]
            + zv * style[t, 0] + zq * style[t, 1] + mom * style[t, 2] + (beta - 1) * style[t, 3]
            + own[t] * (1.5 if stress[t] else 1.0)
            + reversal[t] + event[t]
            + strength * expected
        )
        log_price[t + 1] = log_price[t] + np.log1p(np.clip(out[t], -0.6, 1.5))
    return out, np.exp(-0.6 + 0.5 * v), 0.3 + 0.12 * q, surprise, sector
