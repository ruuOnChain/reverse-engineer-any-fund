from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.market import BARS_PER_YEAR, Market
from .base import balance_classes, schedule, strategy, vol


@strategy("carry", ("equity", "bond", "commodity", "fx"), needs=("carry",), min_assets=6)
def carry_ranked(m: Market) -> pd.DataFrame:
    """Carry across assets, neutral within each class.

    Idea: Own what pays you to wait and sell what charges you, inside each asset class.
    Rules: Divide carry by volatility. Within each class go long above-average and short below-average assets, sized by
        inverse volatility. Balance classes.
    Who pays: Hedgers and borrowers who accept a worse price for certainty.
    Fails when: Risk appetite collapses and crowded carry positions unwind together.
    Sources: Koijen, Moskowitz, Pedersen and Vrugt (2018), Carry.
    """
    v = vol(m)
    ratio = (m["carry"] / v).rolling(5, min_periods=1).mean()
    centred = ratio - ratio.T.groupby(m.assets["cls"]).transform("mean").T
    return balance_classes(m, centred / v)


@strategy("carry", ("equity", "bond", "commodity", "fx"), needs=("carry",), min_assets=4)
def carry_directional(m: Market) -> pd.DataFrame:
    """Carry as a timing signal.

    Idea: When an asset pays more to hold than it usually does, holding it is usually worth it.
    Rules: Long assets with positive carry and short those with negative carry, in proportion to carry over volatility.
        Size by inverse volatility and balance classes. The book can be net long or short.
    Who pays: The same hedgers as in ranked carry, plus investors afraid of the recent past.
    Fails when: High carry is a correct warning, for example before a devaluation.
    Sources: Koijen, Moskowitz, Pedersen and Vrugt (2018), Carry.
    """
    v = vol(m)
    return balance_classes(m, np.tanh(3 * (m["carry"] / v).rolling(5, min_periods=1).mean()) / v)


@strategy("volatility", "vol", needs=("carry",), every="D", max_gross=1.0, min_assets=1)
def short_volatility(m: Market) -> pd.DataFrame:
    """Sell volatility while it is expensive to hold.

    Idea: Insurance costs more than the average damage. Volatility futures usually fall toward spot as they expire.
    Rules: Short the volatility future while its carry is negative (contango). Stand aside when it turns positive.
    Who pays: Buyers of protection, who are happy to lose a little most of the time.
    Fails when: Volatility jumps before the signal turns. Losses are rare, sudden and larger than years of small gains.
        The volatility target cannot protect you from an overnight jump.
    Sources: Carr and Wu (2009), Variance Risk Premiums; Simon and Campasano (2014), The VIX Futures Basis.
    """
    c = m["carry"].rolling(3, min_periods=1).mean()
    return -(c < 0).astype(float)[c.notna().any(axis=1)]


@strategy("volatility", "equity", every="W", target_vol=None, min_assets=1)
def volatility_managed_equity(m: Market, target=0.15, cap=2.0) -> pd.DataFrame:
    """Hold more equity when it is calm.

    Idea: Volatility is predictable and returns barely compensate for it, so risk is better taken in calm markets.
    Rules: Equal-weight the equity indices and scale the basket by target variance over last month's variance, capped.
    Who pays: Investors who hold a constant position and accept whatever risk it brings.
    Fails when: The market jumps out of a calm period, or rebounds fast while volatility is still high.
    Sources: Moreira and Muir (2017), Volatility-Managed Portfolios; Cederburg et al. (2020) for the case against.
    """
    basket = m.excess.mean(axis=1)
    var = basket.rolling(21).var() * BARS_PER_YEAR
    size = (target**2 / var).clip(upper=cap)
    return pd.DataFrame(np.outer(size, np.full(m.prices.shape[1], 1 / m.prices.shape[1])), m.dates, m.prices.columns)


@strategy("allocation", ("equity", "bond", "commodity"), min_assets=3)
def risk_parity(m: Market, window=252) -> pd.DataFrame:
    """Risk parity across stocks, bonds and commodities.

    Idea: A 60/40 portfolio is almost entirely an equity bet. Balance the risk and use modest leverage instead.
    Rules: Build one basket per class with inverse volatility. Weight the baskets so that each contributes the same
        risk, using a shrunk covariance matrix. Scale to the volatility target.
    Who pays: Nobody in particular. It collects several risk premia at once and relies on them not failing together.
    Fails when: Stocks and bonds fall together, as in 2022, or funding gets expensive.
    Sources: Maillard, Roncalli and Teiletche (2010); Asness, Frazzini and Pedersen (2012).
    """
    from ..portfolio.construct import risk_budget, shrunk_covariance

    inside = 1 / vol(m)
    inside = inside.div(inside.T.groupby(m.assets["cls"]).transform("sum").T)
    classes = sorted(m.assets["cls"].unique())
    r = m.excess
    out = pd.DataFrame(np.nan, m.dates, r.columns)
    for t in np.flatnonzero(schedule(m.dates, "M")):
        if t < window:
            continue
        w = inside.iloc[t].fillna(0.0)
        past = r.iloc[t + 1 - window : t + 1].fillna(0.0)
        baskets = np.column_stack([past.loc[:, m.assets["cls"] == c] @ w[m.assets["cls"] == c] for c in classes])
        share = pd.Series(risk_budget(shrunk_covariance(baskets)), classes)
        out.iloc[t] = w * m.assets["cls"].map(share)
    return out


@strategy("allocation", ("equity", "bond"), target_vol=None, min_assets=3)
def dual_momentum(m: Market, lookback=252, hold=2) -> pd.DataFrame:
    """Dual momentum: the strongest equity markets, or bonds.

    Idea: Relative momentum picks the market and absolute momentum decides whether to be in equities at all.
    Rules: Each month hold the strongest equity indices by 12-month return. Replace any whose own return is negative with
        an equal-weight bond basket.
    Who pays: Investors who rebalance into falling markets.
    Fails when: A crash is quick and the rebound is quicker. It sells low and buys back high.
    Sources: Antonacci (2014), Dual Momentum Investing.
    """
    past = m.prices / m.prices.shift(lookback) - 1
    eq, bd = (m.assets.index[m.assets["cls"] == c] for c in ("equity", "bond"))
    hold = min(hold, len(eq))
    pick = (past[eq].rank(axis=1, ascending=False) <= hold) & (past[eq] > 0)
    out = pd.DataFrame(0.0, m.dates, m.prices.columns)
    out[eq] = pick / hold
    if len(bd):
        out[bd] = np.outer(1 - pick.sum(axis=1) / hold, np.full(len(bd), 1 / len(bd)))
    return out[past[eq].notna().any(axis=1)]


@strategy("seasonal", "equity", every="D", target_vol=None, min_assets=1)
def turn_of_month(m: Market, first=1, last=3, delay=1) -> pd.DataFrame:
    """Own equities around the turn of the month.

    Idea: Salaries and pension contributions arrive at month end and are invested in the first days of the month.
    Rules: Hold an equal-weight equity basket from the first to the third trading day of each month. Hold cash otherwise.
        The calendar is known in advance, so orders are placed early enough to be filled in time.
    Who pays: Nobody loses on purpose. Scheduled buyers do not care about the exact price.
    Fails when: Flows are anticipated and move earlier, or trading costs are not tiny. 24 trades a year add up.
    Sources: Ariel (1987); McConnell and Xu (2008), Equity Returns at the Turn of the Month.
    """
    ahead = (m.dates + pd.offsets.BDay(1 + delay)).to_period("M")
    month_open = ahead.to_timestamp()
    target = (m.dates + pd.offsets.BDay(1 + delay)).values.astype("datetime64[D]")
    number = np.busday_count(month_open.values.astype("datetime64[D]"), target) + 1
    on = (number >= first) & (number <= last)
    return pd.DataFrame(np.outer(on / m.prices.shape[1], np.ones(m.prices.shape[1])), m.dates, m.prices.columns)
