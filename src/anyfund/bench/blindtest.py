"""The exam. Build funds whose recipe we know, hide it, investigate, and grade the answer.

Most replication tools are shown on a fund that happened to work. This one is graded on hundreds it did not choose,
including funds that cannot be solved. The tiers get harder on purpose, and the results are published as they come out.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np
import pandas as pd

from ..backtest import backtest
from ..data.market import Market, compound
from ..data.synthetic import synthetic_market
from ..fees import Fees
from ..reverse.investigate import Dossier, investigate
from ..reverse.vocabulary import Vocabulary, build_vocabulary
from ..strategies.base import get

TIERS = {
    "textbook": "The fund uses strategies exactly as the library writes them. Fees are known. No noise.",
    "realistic": "Different parameters than the library, 30% of variance is private noise, 2 and 20 charged and not told.",
    "smoothed": "Realistic, and the manager reports 60% of a month now, 25% next month and 15% the month after.",
    "switcher": "Realistic noise, and halfway through its life the fund changes to a different recipe.",
    "unknown": "The main ingredient has been removed from the vocabulary. The right answer is 'I do not know'.",
    "noise": "Pure luck with a Sharpe ratio near 1. There is nothing to find.",
}
# What a rival would have coded for the same idea.
RIVAL = {
    "time_series_momentum": {"lookbacks": (42, 126, 189)},
    "channel_breakout": {"windows": (40, 90, 250)},
    "ewma_crossover": {"fast": (12, 24, 48), "ratio": 4},
    "stock_momentum": {"lookback": 189},
    "residual_momentum": {"lookback": 189},
    "sector_momentum": {"lookback": 189},
    "low_beta": {"window": 126},
    "minimum_variance": {"window": 189, "cap": 0.08},
    "short_term_reversal": {"lookback": 8, "smooth": 3},
    "earnings_drift": {"hold": 25},
    "pairs_trading": {"formation": 200, "enter": 2.0, "max_pairs": 8},
    "pca_residuals": {"factors": 5, "fit": 45},
    "volatility_managed_equity": {"target": 0.12},
    "risk_parity": {"window": 126},
    "dual_momentum": {"lookback": 189, "hold": 1},
    "turn_of_month": {"last": 4},
}
# Families whose returns are not a disguised version of another family, so hiding one leaves a real gap.
HIDEABLE = ("value", "quality", "reversal", "relative value", "event", "carry", "seasonal")


@dataclass
class Case:
    tier: str
    seed: int
    returns: pd.Series
    recipe: dict[str, float]
    fees: Fees | None = None
    hidden: list[str] = field(default_factory=list)
    switch: object = None
    ceiling: float = 1.0
    second: dict[str, float] = field(default_factory=dict)


def make_case(tier: str, market: Market, vocabulary: Vocabulary, rng: np.random.Generator, seed: int) -> Case:
    """A fund whose returns are positions run through the simulator, not a sum of the vocabulary's own columns."""
    cash = compound(market.rf)
    index = vocabulary.returns.index
    vol = rng.uniform(0.06, 0.15)
    if tier == "noise":
        x = rng.standard_t(5, len(index)) / np.sqrt(5 / 3)
        x = (x - x.mean()) / x.std() + rng.uniform(0.7, 1.4) / np.sqrt(12)
        return Case(tier, seed, pd.Series(x * vol / np.sqrt(12), index) + cash.loc[index], {}, ceiling=0.0)

    names = [w for w in vocabulary.books if not w.startswith("basket:")]
    passive = [w for w in vocabulary.books if w in ("basket:stock", "basket:equity", "basket:bond")]
    hidden: list[str] = []
    if tier == "unknown":
        family = rng.choice(HIDEABLE)
        hidden = [w for w in names if vocabulary.family[w] == family]
        first = _draw(rng, hidden, [], 1)
    else:
        first = _draw(rng, names, passive, int(rng.integers(1, 5)))
    rival = tier != "textbook"
    y = _run(first, market, rival)
    switch, second = None, {}
    if tier == "switcher":
        others = [n for n in names if vocabulary.family[n] not in {vocabulary.family[w] for w in first}]
        second = _draw(rng, others, [], int(rng.integers(1, 4)))
        live = y.index.intersection(index)
        switch = live[len(live) // 2]
        after = _run(second, market, rival)
        y = pd.concat([y[y.index < switch], after[after.index >= switch]])
    y = y.reindex(index).dropna()
    ceiling = 1.0
    if tier != "textbook":
        noise = rng.standard_t(6, len(y)) / np.sqrt(1.5)
        y = y + noise * y.std() * np.sqrt(0.3 / 0.7)
        ceiling = 0.7
    y = y * vol / (y.std() * np.sqrt(12))
    if tier == "smoothed":
        v = y.to_numpy()
        y = pd.Series(0.6 * v + 0.25 * np.r_[v[0], v[:-1]] + 0.15 * np.r_[v[0], v[0], v[:-2]], y.index)
    gross = y + cash.reindex(y.index)
    known = Fees(0.02, 0.2) if tier == "textbook" else None
    return Case(tier, seed, Fees(0.02, 0.2).charge(gross), first, known, hidden, switch, ceiling, second)


def _draw(rng, names: list[str], passive: list[str], k: int) -> dict[str, float]:
    pick = list(rng.choice(names, min(k, len(names)), replace=False))
    if passive and rng.random() < 0.3:
        pick.append(str(rng.choice(passive)))
    share = rng.dirichlet(np.full(len(pick), 4.0))
    return {str(w): float(s) for w, s in zip(pick, share)}


def _run(recipe: dict[str, float], market: Market, rival: bool) -> pd.Series:
    """One netted book, with the rival's parameters if asked. Shares are shares of risk at equal volatility."""
    from ..portfolio.fund import basket

    total, moves = 0.0, False
    for word, share in recipe.items():
        if word.startswith("basket:"):
            w = basket(market, word.partition(":")[2])
        else:
            w = get(word).weights(market, **(RIVAL.get(word, {}) if rival else {}))
        track = backtest(w, market).excess
        size = 0.10 / max(track.std() * np.sqrt(252), 1e-9)
        moves = moves | w.notna().any(axis=1)
        total = total + w.ffill().fillna(0.0) * share * size
    return compound(backtest(total[moves], market, name="mock").excess)


@dataclass(frozen=True)
class Grade:
    tier: str
    seed: int
    verdict: str
    correct: bool
    recall: float
    precision: float
    tracking: float
    ceiling: float
    said_changed: bool
    truth: str
    answer: str


def grade(case: Case, d: Dossier, family: dict[str, str]) -> Grade:
    """Families are graded, not words: telling 12-month from 9-month momentum apart is not what matters."""
    parts = [p for p in ((d.before, d.after) if d.change else (d.recipe,)) if p and p.placebo_p <= 0.05]
    said = {i.family for p in parts for i in p.ingredients}
    truth = {family[w] for w in {**case.recipe, **case.second} if w not in case.hidden}
    recall = len(said & truth) / len(truth) if truth else np.nan
    precision = len(said & truth) / len(said) if said else np.nan
    changed = d.change is not None
    found = d.verdict in ("REPLICABLE", "PARTLY REPLICABLE")
    if case.tier in ("unknown", "noise"):
        correct = not found
    elif case.tier == "switcher":
        correct = d.change is not None and abs(d.change.date.ordinal - case.switch.ordinal) <= 12
    else:
        correct = found and recall >= 0.5
    return Grade(case.tier, case.seed, d.verdict, bool(correct), recall, precision,
                 d.clone.tracking_r2 if d.clone else np.nan, case.ceiling, changed,
                 " + ".join(f"{w} {s:.0%}" for w, s in case.recipe.items()) or "luck",
                 " + ".join(dict.fromkeys(i.word for p in parts for i in p.ingredients)) or "nothing")


def exam(seed: int, per_tier: int = 4, tiers=tuple(TIERS), years: float = 12, end: str | None = None) -> list[Grade]:
    """One market, ``per_tier`` funds in every tier."""
    market = synthetic_market(years=years, seed=1000 + seed, end=end)
    full = build_vocabulary(market)
    out = []
    for t, tier in enumerate(tiers):
        rng = np.random.default_rng([seed, list(TIERS).index(tier), 7])
        for k in range(per_tier):
            case = make_case(tier, market, full, rng, seed)
            d = investigate(case.returns, market, full.without(case.hidden), fees=case.fees, reps=200, seed=k + 10 * t)
            out.append(grade(case, d, full.family))
    return out


def blind_test(seeds: int = 12, per_tier: int = 4, workers: int = 1, first_seed: int = 0,
               end: str | None = None) -> pd.DataFrame:
    """All grades, one row per fund. Seeds are independent, so they can run in parallel."""
    todo = range(first_seed, first_seed + seeds)
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(partial(exam, per_tier=per_tier, end=end), todo))
    else:
        parts = [exam(s, per_tier, end=end) for s in todo]
    return pd.DataFrame([g for p in parts for g in p])


def scoreboard(grades: pd.DataFrame) -> pd.DataFrame:
    g = grades.groupby("tier", sort=False)
    return pd.DataFrame(
        {
            "funds": g.size(),
            "correct": g["correct"].mean(),
            "families found": g["recall"].mean(),
            "families right": g["precision"].mean(),
            "clone tracking (median)": g["tracking"].median(),
            "best possible": g["ceiling"].mean(),
            "says it changed": g["said_changed"].mean(),
        }
    )
