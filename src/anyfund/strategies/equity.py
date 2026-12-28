from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.market import Market
from .base import rank_book, rolling_beta, strategy


@strategy("momentum", "stock", min_assets=20)
def stock_momentum(m: Market, lookback=252, skip=21) -> pd.DataFrame:
    """Cross-sectional stock momentum.

    Idea: Last year's relative winners keep beating last year's losers for some months.
    Rules: Rank stocks by the return from 12 months ago to 1 month ago. Long high ranks, short low ranks, monthly.
    Who pays: Investors who underreact to news, and those who hold losers to avoid admitting a loss.
    Fails when: The market rebounds from a crash. The shorts are the most beaten-down stocks and they fly.
    Sources: Jegadeesh and Titman (1993); Daniel and Moskowitz (2016), Momentum Crashes.
    """
    return rank_book(m.prices.shift(skip) / m.prices.shift(lookback) - 1)


@strategy("momentum", "stock", min_assets=20)
def residual_momentum(m: Market, lookback=252, skip=21) -> pd.DataFrame:
    """Residual momentum.

    Idea: Momentum in what is specific to a company, without the bet on whatever the market did last year.
    Rules: Remove beta times the market from each stock's return, sum it from 12 months to 1 month ago, divide by its
        volatility, and rank.
    Who pays: Investors slow to digest company news.
    Fails when: Company news reverses quickly, or factor exposures other than market beta dominate.
    Sources: Blitz, Huij and Martens (2011), Residual Momentum.
    """
    r = m.excess
    mkt = r.mean(axis=1)
    resid = r - rolling_beta(m, lookback).shift(1).mul(mkt, axis=0)
    n = lookback - skip
    return rank_book((resid.rolling(n, min_periods=n // 2).sum() / resid.rolling(n, min_periods=n // 2).std()).shift(skip))


@strategy("momentum", "stock", min_assets=20)
def sector_momentum(m: Market, lookback=126) -> pd.DataFrame:
    """Sector momentum.

    Idea: Industry news reaches the leaders first and their neighbours later.
    Rules: Average the stocks of each sector, rank sectors by six-month return, long the best and short the worst.
    Who pays: Specialists who rotate slowly between industries.
    Fails when: Leadership changes hands fast, or there are only a few sectors, so one name decides the result.
    Sources: Moskowitz and Grinblatt (1999), Do Industries Explain Momentum?
    """
    past = m.prices / m.prices.shift(lookback) - 1
    by_sector = past.T.groupby(m.assets["sector"]).transform("mean").T
    book = by_sector.sub(by_sector.mean(axis=1), axis=0)
    return book.div(book.abs().sum(axis=1).replace(0, np.nan) / 2, axis=0)


@strategy("value", "stock", needs=("book_to_price",), min_assets=20)
def value(m: Market) -> pd.DataFrame:
    """Value within sectors.

    Idea: Cheap companies beat expensive ones, as payment for distress risk or for the discomfort of owning them.
    Rules: Rank book-to-price inside each sector. Long cheap, short expensive, monthly.
    Who pays: Investors who overpay for exciting growth.
    Fails when: Growth leads for years, or book value misses what matters, such as software and brands.
    Sources: Fama and French (1992, 1993); Asness, Moskowitz and Pedersen (2013), Value and Momentum Everywhere.
    """
    return rank_book(m["book_to_price"].where(m.prices.notna()), m.assets["sector"])


@strategy("quality", "stock", needs=("profitability",), min_assets=20)
def quality(m: Market) -> pd.DataFrame:
    """Profitability within sectors.

    Idea: Profitable companies earn more than their price implies.
    Rules: Rank gross profits to assets inside each sector. Long profitable, short unprofitable, monthly.
    Who pays: Buyers of lottery-like, unprofitable stocks.
    Fails when: Speculation runs hot and unprofitable stocks lead.
    Sources: Novy-Marx (2013), The Other Side of Value.
    """
    return rank_book(m["profitability"].where(m.prices.notna()), m.assets["sector"])


@strategy("low risk", "stock", min_assets=20)
def low_beta(m: Market, window=252) -> pd.DataFrame:
    """Betting against beta.

    Idea: Investors who cannot borrow buy risky stocks instead, so those are overpriced for their risk.
    Rules: Rank by beta, shrunk toward one. Long low-beta stocks and short high-beta stocks, each side scaled to a beta
        of one, so the book is long in money and neutral in beta.
    Who pays: Investors with leverage limits.
    Fails when: Funding dries up, or a junk rally lifts high-beta stocks.
    Sources: Frazzini and Pedersen (2014), Betting Against Beta.
    """
    beta = 0.6 * rolling_beta(m, window) + 0.4
    book = rank_book(-beta)
    long, short = book.clip(lower=0), book.clip(upper=0)
    return long.div((long * beta).sum(axis=1), axis=0) + short.div(-(short * beta).sum(axis=1), axis=0)


@strategy("low risk", "stock", every="M", target_vol=None, min_assets=20)
def minimum_variance(m: Market, window=252, cap=0.05) -> pd.DataFrame:
    """Minimum-variance stocks, long only.

    Idea: The least risky portfolio of stocks has historically earned about as much as the market, with less pain.
    Rules: Estimate a shrunk covariance matrix on the past year. Find long-only weights with the least variance and no
        position above the cap.
    Who pays: The same constrained investors who overpay for high beta.
    Fails when: Rates rise quickly or defensive stocks are crowded. It lags badly in strong bull markets.
    Sources: Clarke, de Silva and Thorley (2006); Ledoit and Wolf (2004).
    """
    from ..portfolio.construct import minimum_variance as solve
    from ..portfolio.construct import shrunk_covariance
    from .base import schedule

    r = m.excess
    out = pd.DataFrame(np.nan, m.dates, r.columns)
    for t in np.flatnonzero(schedule(m.dates, "M")):
        if t >= window:
            past = r.iloc[t + 1 - window : t + 1].dropna(axis=1, thresh=window // 2).fillna(0.0)
            if past.shape[1] * cap >= 1:
                w = solve(shrunk_covariance(past.to_numpy()), cap)
                out.iloc[t, r.columns.get_indexer(past.columns)] = w
    return out


@strategy("reversal", "stock", every="D", min_assets=20)
def short_term_reversal(m: Market, lookback=5, smooth=5) -> pd.DataFrame:
    """Short-term reversal, neutral to sector and market.

    Idea: Someone in a hurry pushes a price too far. Whoever takes the other side is paid as it comes back.
    Rules: Sum the past week of returns after removing beta and the sector average. Long what fell, short what rose,
        within sectors, averaged over a few days to trade less.
    Who pays: Investors who need immediate execution.
    Fails when: The move was news and not pressure, or your costs are higher than theirs. This one lives or dies on costs.
    Sources: Lehmann (1990); Jegadeesh (1990); Nagel (2012), Evaporating Liquidity.
    """
    r = m.excess
    resid = r - rolling_beta(m).shift(1).mul(r.mean(axis=1), axis=0)
    resid = resid - resid.T.groupby(m.assets["sector"]).transform("mean").T
    score = -resid.rolling(lookback).sum() / resid.rolling(63).std()
    return rank_book(score, m.assets["sector"]).rolling(smooth).mean()


@strategy("event", "stock", needs=("surprise",), every="D", min_assets=20)
def earnings_drift(m: Market, hold=40) -> pd.DataFrame:
    """Post-earnings announcement drift.

    Idea: Prices react to an earnings surprise on the day, but not fully. The rest arrives over weeks.
    Rules: After each announcement hold a position proportional to the surprise for 40 days. Hedge the net exposure
        across all stocks.
    Who pays: Investors who do not read the announcement until later.
    Fails when: Surprises are measured late or already traded by faster money. The effect has shrunk in large stocks.
    Sources: Ball and Brown (1968); Bernard and Thomas (1989).
    """
    s = m["surprise"].clip(-3, 3).fillna(0.0).rolling(hold, min_periods=1).sum()
    s = s.where(m.prices.notna())
    return s.sub(s.mean(axis=1), axis=0)
