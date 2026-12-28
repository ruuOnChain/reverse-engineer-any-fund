"""Eight ways for a strategy to fail, and a lab where the right answer is known."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from .. import stats
from ..backtest import Costs, backtest
from ..data.market import Market
from ..data.synthetic import synthetic_market
from ..portfolio.fund import basket
from ..strategies.base import Strategy, get
from .lookahead import lookahead_violations
from .overfit import deflated_sharpe


class Gate(NamedTuple):
    name: str
    passed: bool
    detail: str


class Verdict(NamedTuple):
    strategy: str
    gates: list[Gate]

    @property
    def passed(self) -> int:
        return sum(g.passed for g in self.gates)

    def text(self) -> str:
        lines = [f"{self.strategy}: {self.passed} of {len(self.gates)} gates passed"]
        return "\n".join(lines + [f"  {'pass' if g.passed else 'FAIL'}  {g.name:<24} {g.detail}" for g in self.gates])


def neighbours(s: Strategy, step: float = 0.25) -> list[Strategy]:
    """The strategy with each numeric parameter moved up and down by a quarter."""
    out = []
    for k, v in s.params.items():
        for m in (1 - step, 1 + step):
            if isinstance(v, bool) or v is None:
                continue
            if isinstance(v, tuple):
                new = tuple(type(x)(round(x * m)) if isinstance(x, int) else x * m for x in v)
            elif isinstance(v, int):
                new = round(v * m)
                if new == v or new < 1:
                    continue
            else:
                new = v * m
            out.append(s.but(f"{s.name}[{k}={new}]", **{k: new}))
    return out


def gauntlet(s: Strategy | str, market: Market, trials: int = 1, costs: Costs | None = None) -> Verdict:
    """Test one strategy on one market.

    trials  how many ideas you tried before this one, parameters included. Be honest: it is the only input nobody else can
            check. The neighbours tested here are added to it.
    """
    s = get(s) if isinstance(s, str) else s
    costs = costs or Costs()
    w = s.weights(market)
    base = backtest(w, market, costs, name=s.name)
    r = base.excess.loc[base.live() :]
    sr = stats.sharpe(r)
    gates = []

    leaks = lookahead_violations(s, market, cuts=3)
    gates.append(Gate("no look-ahead", not leaks, leaks[0] if leaks else "past weights do not depend on the future"))
    t = stats.mean_test(r)
    gates.append(Gate("earns after costs", t.mean > 0,
                      f"{t.mean * 252:.1%} a year over cash, Sharpe {sr:.2f}, t={t.t:.1f}"))

    near = []
    for v in neighbours(s):
        try:
            near.append(v.backtest(market, costs).excess.loc[r.index[0] :])
        except (ValueError, np.linalg.LinAlgError):
            continue
    ns = np.array([stats.sharpe(x) for x in near])
    count = trials + len(near)
    d = deflated_sharpe(r, count)
    gates.append(Gate("beats the search", d > 0.95, f"{d:.0%} likely to be real after {count} configurations"))

    double = stats.sharpe(backtest(w, market, costs.times(2)).excess.loc[r.index[0] :])
    gates.append(Gate("survives double costs", double > 0, f"Sharpe {double:.2f}"))
    late = stats.sharpe(backtest(w, market, costs, delay=2).excess.loc[r.index[0] :])
    gates.append(Gate("survives a late fill", late > 0.5 * max(sr, 0) and late > 0, f"Sharpe {late:.2f} one day later"))
    quarters = [stats.sharpe(x) for x in np.array_split(r.to_numpy(), 4)]
    gates.append(Gate("not one lucky stretch", sum(q > 0 for q in quarters) >= 3,
                      "Sharpe by quarter of history: " + ", ".join(f"{q:.1f}" for q in quarters)))
    if len(ns):
        ok = bool((ns > 0).mean() >= 0.75 and np.median(ns) > 0.5 * sr)
        detail = f"{(ns > 0).sum()} of {len(ns)} neighbours earn, median Sharpe {np.median(ns):.2f}"
    else:
        ok, detail = True, "no parameters to disturb"
    gates.append(Gate("robust parameters", ok, detail))
    passive = pd.DataFrame({c: backtest(basket(market, c), market, costs).excess for c in set(market.assets["cls"])
                            if c != "vol"}).loc[r.index[0] :]
    fit = stats.ols(r.to_numpy(), np.column_stack([np.ones(len(r)), passive.to_numpy()]))
    gates.append(Gate("more than market beta", fit.t[0] > 2,
                      f"alpha {fit.beta[0] * 252:.1%} a year (t={fit.t[0]:.1f}), R2 to passive baskets {fit.r2:.0%}"))
    return Verdict(s.name, gates)


class LabResult(NamedTuple):
    """Average Sharpe ratios with the effect planted and with every effect removed."""

    strategy: str
    planted: float
    planted_gross: float
    placebo_gross: float
    seeds: int
    placebo_error: float

    @property
    def honest(self) -> bool:
        """Earns when the effect exists, and nothing (within 2.5 standard errors) when it does not."""
        return self.planted_gross > 0.1 and abs(self.placebo_gross) < 2.5 * self.placebo_error


def lab(names: list[str], seeds: int = 8, years: float = 12, end: str | None = None) -> list[LabResult]:
    """Run strategies in synthetic markets with and without the effects they claim to harvest.

    A strategy that earns in the placebo market has a bug or a leak. One that does not earn in the planted market does not
    do what its card says. Passing says nothing about whether the effect exists in real markets.
    """
    rows = {n: [] for n in names}
    for seed in range(seeds):
        on, off = (synthetic_market(years=years, seed=seed, strength=x, end=end) for x in (1.0, 0.0))
        for n in names:
            a, b = get(n).backtest(on).summary(), get(n).backtest(off).summary()
            rows[n].append((a.sharpe, a.gross_sharpe, b.gross_sharpe))
    out = []
    for n, r in rows.items():
        m = np.mean(r, axis=0)
        out.append(LabResult(n, m[0], m[1], m[2], seeds, float(1 / np.sqrt(years * seeds))))
    return out
