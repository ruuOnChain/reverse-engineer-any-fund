"""A fund is a recipe: ingredients, a way to weigh them, and limits. Recipes are plain TOML files you can share."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import Costs, Result, backtest
from ..data.market import Market
from ..fees import Fees
from ..stats import drawdown
from ..strategies.base import NotApplicable, get, scale_to_vol, schedule
from .construct import hierarchical_risk_parity, mean_variance, risk_budget, shrunk_covariance

ALLOCATORS = ("fixed", "risk budget", "hierarchical", "mean variance")
SHIPPED = Path(__file__).parent.parent / "blueprints"


@dataclass(frozen=True)
class Sleeve:
    """One ingredient. ``use`` names a strategy, or a passive basket such as 'basket:equity'.

    share is a risk budget for the 'risk budget' allocator, and a plain multiplier for 'fixed'.
    """

    use: str
    share: float = 1.0
    params: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return self.use

    def weights(self, market: Market) -> pd.DataFrame:
        if self.use.startswith("basket:"):
            return basket(market, self.use.partition(":")[2])
        return get(self.use).weights(market, **self.params)


def basket(market: Market, cls: str) -> pd.DataFrame:
    """Equal weights in every asset of a class, reset monthly."""
    if cls not in set(market.assets["cls"]):
        raise NotApplicable(f"basket:{cls} needs assets of class {cls}")
    members = (market.assets["cls"] == cls).to_numpy()
    first = schedule(market.dates, "M")
    there = market.prices.notna().to_numpy() & members
    w = there / np.maximum(there.sum(1), 1)[:, None]
    return pd.DataFrame(w, market.dates, market.prices.columns)[first].reindex(market.dates)


@dataclass(frozen=True)
class Blueprint:
    name: str
    sleeves: tuple[Sleeve, ...]
    description: str = ""
    allocator: str = "risk budget"
    target_vol: float | None = 0.10
    max_gross: float = 8.0
    drawdown_limit: float | None = None
    fees: Fees | None = None
    window: int = 252

    def __post_init__(self):
        if self.allocator not in ALLOCATORS:
            raise ValueError(f"unknown allocator '{self.allocator}'; pick one of {ALLOCATORS}")
        if not self.sleeves:
            raise ValueError("a fund needs at least one sleeve")
        names = [s.label for s in self.sleeves]
        if len(set(names)) < len(names):
            raise ValueError("each strategy may appear once per blueprint")

    def run(self, market: Market, costs: Costs | None = None, delay: int = 1) -> FundRun:
        books = {s.label: s.weights(market) for s in self.sleeves}
        tracks = pd.DataFrame({k: backtest(w, market, costs, delay, name=k).excess for k, w in books.items()})
        mult = self._multipliers(tracks, books)
        target = combine(books, mult)
        if self.target_vol:
            scaled = scale_to_vol(target, market.excess, self.target_vol, self.max_gross)
            target = scaled
        if self.drawdown_limit:
            # The brake watches a shadow fund that never brakes. Watching itself, it could never step off the brake.
            shadow = backtest(target, market, costs, delay).returns
            target = target.mul(self._brake(drawdown(shadow)), axis=0)
        result = backtest(target, market, costs, delay, band=0.0005, name=self.name)
        net = self.fees.charge(result.monthly()) if self.fees else result.monthly()
        return FundRun(self, result, tracks, mult, target, net.rename(self.name))

    def _multipliers(self, tracks: pd.DataFrame, books: dict) -> pd.DataFrame:
        dates = tracks.index
        share = np.array([s.share for s in self.sleeves], float)
        out = pd.DataFrame(np.nan, dates, tracks.columns)
        if self.allocator == "fixed":
            out.iloc[0] = share
            return out.ffill()
        x = tracks.to_numpy()
        active = np.column_stack([books[c].abs().sum(axis=1).gt(0).cummax().to_numpy() for c in tracks])
        for t in np.flatnonzero(schedule(dates, "M")):
            if t < 63:
                continue
            past = x[max(0, t + 1 - self.window) : t + 1]
            on = active[max(0, t - 62)] & (past.std(0) > 1e-9)
            row = np.zeros(len(share))
            if on.any():
                cov = shrunk_covariance(past[:, on]) * 252
                if self.allocator == "risk budget":
                    w = risk_budget(cov, share[on])
                elif self.allocator == "hierarchical":
                    w = hierarchical_risk_parity(cov)
                else:
                    w = mean_variance(past[:, on].mean(0) * 252, cov)
                row[on] = w
            out.iloc[t] = row
        return out.ffill().fillna(0.0)

    def _brake(self, dd: pd.Series) -> pd.Series:
        """Full size until half the limit is used, then a straight line down to a quarter of full size."""
        used = (-dd / self.drawdown_limit).clip(0, 1)
        return (1 - 1.5 * (used - 0.5).clip(lower=0)).clip(lower=0.25)

    # ---- files ----

    @staticmethod
    def load(source: str | os.PathLike) -> Blueprint:
        """A TOML file, or the name of a blueprint that ships with the package."""
        path = Path(source)
        if not path.suffix:
            path = SHIPPED / f"{path.name}.toml"
        if not path.exists():
            raise FileNotFoundError(f"no blueprint '{source}'. Shipped: {', '.join(Blueprint.shipped())}")
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        sleeves = tuple(Sleeve(**s) for s in raw.pop("sleeve", []))
        fees = raw.pop("fees", None)
        allowed = {"name", "description", "allocator", "target_vol", "max_gross", "drawdown_limit", "window"}
        if unknown := set(raw) - allowed:
            raise ValueError(f"{path.name}: unknown keys {sorted(unknown)}")
        if raw.get("target_vol") == 0:
            raw["target_vol"] = None
        return Blueprint(sleeves=sleeves, fees=Fees(**fees) if fees else None, **raw)

    @staticmethod
    def shipped() -> list[str]:
        return sorted(p.stem for p in SHIPPED.glob("*.toml"))

    def to_toml(self) -> str:
        def text(v) -> str:
            if isinstance(v, str):
                return '"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'
            if isinstance(v, (tuple, list)):
                return "[" + ", ".join(text(x) for x in v) + "]"
            return repr(round(float(v), 6)) if isinstance(v, (float, np.floating)) else str(v).lower()

        lines = [f"name = {text(self.name)}", f"description = {text(self.description)}"]
        lines += [f"allocator = {text(self.allocator)}", f"target_vol = {text(float(self.target_vol or 0))}"]
        lines += [f"max_gross = {text(float(self.max_gross))}"]
        if self.drawdown_limit:
            lines += [f"drawdown_limit = {text(self.drawdown_limit)}"]
        lines += [f"window = {self.window}"]
        if self.fees:
            lines += ["", "[fees]", f"management = {text(self.fees.management)}",
                      f"performance = {text(self.fees.performance)}"]
        for s in self.sleeves:
            lines += ["", "[[sleeve]]", f"use = {text(s.use)}", f"share = {text(float(s.share))}"]
            if s.params:
                lines += ["params = { " + ", ".join(f"{k} = {text(v)}" for k, v in s.params.items()) + " }"]
        return "\n".join(lines) + "\n"

    def but(self, **changes) -> Blueprint:
        return replace(self, **changes)


@dataclass(frozen=True)
class FundRun:
    """result      the simulated fund before fees
    sleeves     each ingredient on its own, excess of cash
    net         monthly returns after fees, as an investor sees them
    """

    blueprint: Blueprint
    result: Result
    sleeves: pd.DataFrame
    multipliers: pd.DataFrame
    target: pd.DataFrame
    net: pd.Series


def combine(books: dict[str, pd.DataFrame], multipliers: pd.DataFrame) -> pd.DataFrame:
    """Net several books into one. Offsetting trades cancel, which is the main cost advantage of a multi-strategy fund."""
    total, moves = 0.0, False
    for name, w in books.items():
        moves = moves | w.notna().any(axis=1)
        total = total + w.ffill().fillna(0.0).mul(multipliers[name].fillna(0.0), axis=0)
    moves = moves | multipliers.diff().abs().sum(axis=1).gt(0)
    return total[moves].reindex(total.index)
