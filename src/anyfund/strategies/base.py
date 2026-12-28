"""How a strategy is written, described and found.

A strategy is one function from a Market to raw weights, plus a docstring that must answer five questions. The framework
adds the schedule, the volatility target and the leverage cap, so strategies stay comparable with each other.
"""
from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from importlib import metadata

import numpy as np
import pandas as pd

from ..backtest import Result, backtest
from ..data.market import BARS_PER_YEAR, Market

FAMILIES = ("trend", "momentum", "value", "quality", "low risk", "reversal", "relative value", "carry", "volatility",
            "event", "allocation", "seasonal")
SECTIONS = ("Idea", "Rules", "Who pays", "Fails when", "Sources")


class NotApplicable(ValueError):
    """The market lacks the assets or panels this strategy needs."""


@dataclass(frozen=True)
class Strategy:
    name: str
    family: str
    signal: Callable[..., pd.DataFrame]
    universe: tuple[str, ...]
    needs: tuple[str, ...] = ()
    every: str = "M"
    target_vol: float | None = 0.10
    max_gross: float = 6.0
    min_assets: int = 2
    params: dict = field(default_factory=dict)
    title: str = ""
    card: dict[str, str] = field(default_factory=dict)

    def applies_to(self, market: Market) -> str | None:
        """None if it can run here, otherwise the reason it cannot."""
        count = int(market.assets["cls"].isin(self.universe).sum())
        if count < self.min_assets:
            return f"needs at least {self.min_assets} assets of class {'/'.join(self.universe)}, found {count}"
        missing = [f for f in self.needs if f not in market]
        return f"needs panel(s): {', '.join(missing)}" if missing else None

    def weights(self, market: Market, **params) -> pd.DataFrame:
        """Target weights over all assets of the market. NaN rows mean 'hold'."""
        if reason := self.applies_to(market):
            raise NotApplicable(f"{self.name} {reason}")
        unknown = set(params) - set(self.params)
        if unknown:
            raise TypeError(f"{self.name} has no parameter {sorted(unknown)}; it has {sorted(self.params)}")
        m = market.of(*self.universe)
        raw = self.signal(m, **{**self.params, **params}).reindex(m.dates)
        raw = raw[schedule(m.dates, self.every)].replace([np.inf, -np.inf], np.nan)
        raw = raw[raw.notna().any(axis=1)].fillna(0.0)
        decided = raw.index
        raw = raw.reindex(m.dates)
        if self.target_vol:
            raw = scale_to_vol(raw, m.excess, self.target_vol, self.max_gross)
        return raw.loc[decided].reindex(columns=market.prices.columns).fillna(0.0).reindex(market.dates)

    def backtest(self, market: Market, costs=None, delay: int = 1, params: dict | None = None, **kwargs) -> Result:
        return backtest(self.weights(market, **(params or {})), market, costs, delay, name=self.name, **kwargs)

    def but(self, name: str | None = None, **params) -> Strategy:
        """The same strategy with other parameters."""
        return replace(self, name=name or self.name, params={**self.params, **params})


_REGISTRY: dict[str, Strategy] = {}


def strategy(family: str, universe, needs=(), every="M", target_vol: float | None = 0.10, max_gross=6.0, min_assets=2):
    """Register a function as a strategy. Keyword arguments of the function become its parameters."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family '{family}'; pick one of {FAMILIES}")
    if every not in ("D", "W", "M"):
        raise ValueError("every must be D, W or M")

    def add(fn: Callable[..., pd.DataFrame]) -> Strategy:
        title, card = _read_card(fn)
        params = {
            k: p.default for k, p in inspect.signature(fn).parameters.items() if p.default is not inspect.Parameter.empty
        }
        s = Strategy(fn.__name__, family, fn, (universe,) if isinstance(universe, str) else tuple(universe),
                     tuple(needs), every, target_vol, max_gross, min_assets, params, title, card)
        if s.name in _REGISTRY:
            raise ValueError(f"a strategy named '{s.name}' already exists")
        _REGISTRY[s.name] = s
        return s

    return add


def _read_card(fn) -> tuple[str, dict[str, str]]:
    doc = inspect.getdoc(fn) or ""
    title, _, body = doc.partition("\n")
    parts = re.split(rf"^({'|'.join(SECTIONS)}):", body, flags=re.M)
    card = {parts[i]: " ".join(parts[i + 1].split()) for i in range(1, len(parts) - 1, 2)}
    missing = [s for s in SECTIONS if not card.get(s)]
    if missing or not title.strip():
        raise ValueError(f"{fn.__name__}: the docstring needs a title and these sections: {', '.join(missing)}")
    return title.strip().rstrip("."), card


def library() -> dict[str, Strategy]:
    """Every registered strategy, including those from installed plugins (entry point 'anyfund.strategies')."""
    _load_plugins()
    return dict(sorted(_REGISTRY.items(), key=lambda kv: (FAMILIES.index(kv[1].family), kv[0])))


def get(name: str) -> Strategy:
    found = library()
    if name not in found:
        raise KeyError(f"no strategy '{name}'. Available: {', '.join(found)}")
    return found[name]


_plugins_loaded = False


def _load_plugins() -> None:
    global _plugins_loaded
    if not _plugins_loaded:
        _plugins_loaded = True
        for ep in metadata.entry_points(group="anyfund.strategies"):
            ep.load()


# ---- tools for writing signals ------------------------------------------------------------------------------------


def schedule(dates: pd.DatetimeIndex, every: str) -> np.ndarray:
    """True on the first bar of each period. 'Last bar' would need to know that tomorrow is a new month."""
    if every == "D":
        return np.ones(len(dates), dtype=bool)
    p = dates.to_period(every).asi8
    return np.r_[True, p[1:] != p[:-1]]


def scale_to_vol(raw: pd.DataFrame, returns: pd.DataFrame, target: float, max_gross: float, window: int = 126,
                 half_life: int = 42) -> pd.DataFrame:
    """Scale each row so that *today's* positions, held over the recent past, would have had the target volatility."""
    w = raw.to_numpy()
    r = np.nan_to_num(returns.to_numpy())
    decay = 0.5 ** (np.arange(window)[::-1] / half_life)
    out = np.full_like(w, np.nan)
    for t in np.flatnonzero(~np.isnan(w).any(axis=1)):
        gross = np.abs(w[t]).sum()
        if t < 40 or gross == 0:
            out[t] = 0.0
            continue
        past = r[max(0, t + 1 - window) : t + 1] @ w[t]
        d = decay[-len(past) :]
        vol = np.sqrt((d @ past**2) / d.sum() * BARS_PER_YEAR)
        out[t] = w[t] * min(target / vol if vol > 1e-9 else np.inf, max_gross / gross)
    return pd.DataFrame(out, index=raw.index, columns=raw.columns)


def vol(m: Market, window: int = 63) -> pd.DataFrame:
    """Annual volatility with a floor, so that a sleepy asset cannot take over the portfolio."""
    v = m.excess.rolling(window, min_periods=window // 2).std() * np.sqrt(BARS_PER_YEAR)
    return v.clip(lower=v.median(axis=1) * 0.2, axis=0)


def balance_classes(m: Market, signal: pd.DataFrame) -> pd.DataFrame:
    """Give every asset class the same say, however many assets it has."""
    count = m.assets["cls"].map(m.assets["cls"].value_counts())
    return signal.div(count, axis=1)


def rank_book(score: pd.DataFrame, groups: pd.Series | None = None) -> pd.DataFrame:
    """Dollar-neutral weights, linear in rank, with 1 unit long and 1 unit short. Optionally neutral within groups."""
    if groups is not None:
        ranks = score.T.groupby(groups).rank(pct=True).T
        centred = ranks - ranks.T.groupby(groups).transform("mean").T
    else:
        ranks = score.rank(axis=1)
        centred = ranks.sub(ranks.mean(axis=1), axis=0)
    half = centred.abs().sum(axis=1) / 2
    return centred.div(half.where(half > 0), axis=0)


def rolling_beta(m: Market, window: int = 252) -> pd.DataFrame:
    """Beta of each asset to the equal-weighted average of all of them."""
    r = m.excess
    mkt = r.mean(axis=1)
    min_periods = window // 2
    cov = r.rolling(window, min_periods=min_periods).cov(mkt)
    return cov.div(mkt.rolling(window, min_periods=min_periods).var(), axis=0)
