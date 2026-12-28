from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.market import Market
from .base import balance_classes, strategy, vol

FUTURES = ("equity", "bond", "commodity", "fx")


@strategy("trend", FUTURES, every="W", min_assets=4)
def time_series_momentum(m: Market, lookbacks=(21, 63, 252)) -> pd.DataFrame:
    """Time-series momentum.

    Idea: Assets that have risen keep rising for a while, because information spreads slowly and hedgers are in no hurry.
    Rules: For each lookback, compare the return with its usual size and squash it to -1..1. Average the lookbacks, size
        by inverse volatility, and give each asset class equal risk. Rebalance weekly.
    Who pays: Hedgers who need to trade whatever the trend, and investors who sell winners too early.
    Fails when: Markets reverse sharply or drift sideways. Losses come in long, dull stretches, not in one day.
    Sources: Moskowitz, Ooi and Pedersen (2012), Time Series Momentum.
    """
    log_p = np.log(m.prices)
    v = vol(m)
    parts = [np.tanh(log_p.diff(n) / (v * np.sqrt(n / 252))) for n in lookbacks]
    return balance_classes(m, sum(parts) / len(parts) / v)


@strategy("trend", FUTURES, every="D", min_assets=4)
def channel_breakout(m: Market, windows=(55, 120, 200)) -> pd.DataFrame:
    """Channel breakout.

    Idea: A new high says that everyone who bought in this window is in profit, so there is little supply above.
    Rules: Go long at a new high of the window and short at a new low. Leave when price crosses the opposite end of a
        channel half as long. Average the windows, size by inverse volatility, balance asset classes.
    Who pays: Traders who fade extremes and hedgers who must act at them.
    Fails when: Ranges are wide and false breakouts are common.
    Sources: Donchian's channel rules; Hurst, Ooi and Pedersen (2017), A Century of Evidence on Trend-Following.
    """
    p = m.prices.ffill()
    total = np.zeros(p.shape)
    for n in windows:
        x = p.to_numpy()
        hi, lo = p.rolling(n).max().to_numpy(), p.rolling(n).min().to_numpy()
        out_hi, out_lo = p.rolling(n // 2).max().to_numpy(), p.rolling(n // 2).min().to_numpy()
        state = np.zeros(p.shape[1])
        for t in range(len(x)):
            state = np.where((state > 0) & (x[t] <= out_lo[t]), 0.0, state)
            state = np.where((state < 0) & (x[t] >= out_hi[t]), 0.0, state)
            state = np.where(x[t] >= hi[t], 1.0, np.where(x[t] <= lo[t], -1.0, state))
            total[t] += state
    signal = pd.DataFrame(total / len(windows), p.index, p.columns)
    return balance_classes(m, signal / vol(m))


@strategy("trend", FUTURES, every="W", min_assets=4)
def ewma_crossover(m: Market, fast=(8, 16, 32), ratio=3) -> pd.DataFrame:
    """Moving-average crossover with a fading response.

    Idea: The same slow diffusion as time-series momentum, but very strong trends are treated as crowded, not as better.
    Rules: Take the gap between a fast and a slow exponential average, normalise it, and pass it through x*exp(-x^2/4),
        which grows, peaks and then fades. Average the speeds, size by inverse volatility, balance asset classes.
    Who pays: The same hedgers and early sellers as in other trend strategies.
    Fails when: Trends are short, or one runs far longer than usual and the fading response leaves early.
    Sources: Baz, Granger, Harvey, Le Roux and Rattray (2015), Dissecting Investment Strategies.
    """
    p = m.prices.ffill()
    total = 0
    for f in fast:
        gap = p.ewm(halflife=f, min_periods=63).mean() - p.ewm(halflife=f * ratio, min_periods=63).mean()
        y = gap / p.diff().rolling(63).std()
        z = y / y.rolling(252, min_periods=126).std()
        total = total + z * np.exp(-(z**2) / 4) / 0.89
    return balance_classes(m, total / len(fast) / vol(m))
