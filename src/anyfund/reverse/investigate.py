"""The whole investigation in one call."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from .. import stats
from ..data.market import Market, compound
from ..fees import Fees
from ..portfolio.fund import Blueprint
from .clone import Clone, walk_forward_clone
from .decompose import Break, Decomposition, Drift, decompose, drifting_exposures, find_break
from .hygiene import Flag, Smoothing, estimate_smoothing, red_flags
from .vocabulary import Vocabulary, build_vocabulary

VERDICTS = {
    "REPLICABLE": "A clone built only from past data reproduces most of this fund's monthly swings.",
    "PARTLY REPLICABLE": "The clone captures part of the fund. The rest is something this vocabulary does not contain.",
    "UNSTABLE": "The explanation fits the past but fails on months it has not seen. Do not trade it.",
    "UNEXPLAINED": "No combination of known ingredients does better than it would on scrambled data.",
    "TOO SHORT": "There are not enough months to separate an explanation from a coincidence.",
}
MIN_PERIODS = 36


@dataclass(frozen=True)
class Dossier:
    name: str
    reported: pd.Series
    excess: pd.Series
    verdict: str
    recipe: Decomposition | None
    smoothing: Smoothing
    drift: Drift | None
    change: Break | None
    clone: Clone | None
    flags: list[Flag]
    behaviour: pd.Series
    vocabulary: Vocabulary
    fees: Fees | None = None
    before: Decomposition | None = None
    after: Decomposition | None = None

    @cached_property
    def track(self) -> pd.Series:
        return stats.summary(self.excess)

    def blueprint(self) -> Blueprint:
        if self.clone is None:
            raise ValueError("the history is too short to build a clone")
        return self.clone.blueprint(f"Clone of {self.name}")

    def positions(self, market: Market) -> pd.Series:
        """What the clone would hold at the last close, as fractions of capital."""
        if self.clone is None:
            raise ValueError("the history is too short to build a clone")
        held = self.clone.trade(self.vocabulary, market).held.iloc[-1]
        return held[held.abs() > 5e-4].sort_values(key=np.abs, ascending=False)

    @cached_property
    def findings(self) -> list[str]:
        """The case in plain sentences. Each one states its evidence."""
        out = [VERDICTS[self.verdict]]
        r = self.recipe
        if r is None:
            return out
        if r.ingredients and r.placebo_p <= 0.05:
            luck = (f"Scrambled returns reach {r.placebo_r2:.0%} or more only 5% of the time" if r.placebo_r2 >= 0.005 else
                    "In scrambled returns the same search almost always finds nothing")
            out.append(f"Known ingredients explain {r.r2:.0%} of the monthly variance. {luck} (p={r.placebo_p:.3f}).")
            for i in r.ingredients:
                line = f"{i.word}: weight {i.weight:+.2f} (t={i.t:.1f}), {i.risk_share:.0%} of the variance. "
                line += f"Chosen in {i.seen_in:.0%} of resampled histories, its family in {i.family_seen_in:.0%}."
                if i.stand_ins:
                    line += f" Hard to tell apart from {', '.join(i.stand_ins[:3])}."
                out.append(line)
        elif r.ingredients:
            out.append(f"The best explanation reaches {r.r2:.0%}, but scrambled returns do as well "
                       f"{r.placebo_p:.0%} of the time. Treat it as noise.")
        if self.smoothing.detected:
            out.append(f"Returns are smoothed: only {self.smoothing.theta[0]:.0%} of a month's result shows up in that "
                       f"month. True volatility is about {self.smoothing.vol_understated_by:.0%} higher than reported.")
        if self.change:
            out.append(f"The recipe changed abruptly around {self.change.date} (p={self.change.p_value:.3f}). Two separate "
                       f"recipes explain {self.change.gain:.0%} more of the variance than one.")
            for label, part in (("Before", self.before), ("Since then", self.after)):
                if part and part.ingredients and part.placebo_p <= 0.05:
                    mix = ", ".join(f"{i.word} {i.weight:+.2f}" for i in part.ingredients)
                    out.append(f"{label}: {mix} ({part.r2:.0%} explained).")
        if self.drift and self.drift.material:
            move = (self.drift.paths.iloc[-1] - self.drift.paths.iloc[0]).abs().idxmax()
            a, b = self.drift.paths[move].iloc[[0, -1]]
            out.append(f"Exposures drift (p={self.drift.p_value:.3f}). The largest move is {move}, {a:+.2f} to {b:+.2f}.")
        if self.clone:
            c, extra = self.clone, self.clone.excess_over_clone()
            years = len(c.target) / r.periods
            out.append(f"Out of sample ({years:.1f} years) the clone reproduces {c.tracking_r2:.0%} of the variance, "
                       f"correlation {c.correlation:.2f}.")
            gap = extra.mean * r.periods
            line = f"The fund {'beat' if gap >= 0 else 'lagged'} its clone by {abs(gap):.1%} a year (t={extra.t:.1f})"
            if extra.t > 2:
                out.append(line + ". That part is skill, luck, cheaper trading, or an ingredient we do not know.")
            elif extra.t < -2:
                fees = "" if self.fees else " Fees are a likely reason."
                out.append(line + f". The ingredients were cheaper to own than the fund.{fees}")
            else:
                out.append(line + ", which is not distinguishable from zero.")
        for f in self.flags:
            if f.raised:
                out.append(f"Question to ask: {f.name}. {f.detail}")
        return out

    def text(self) -> str:
        bar = "=" * 78
        lines = [bar, f"  {self.name}   {self.reported.index[0]} to {self.reported.index[-1]}   {self.verdict}", bar]
        t = self.track
        lines.append(f"  over cash: {t.annual_return:.1%} a year, vol {t.annual_vol:.1%}, Sharpe {t.sharpe:.2f} "
                     f"(t={t.t_stat:.1f}), worst drawdown {t.max_drawdown:.0%}")
        lines.append("")
        import textwrap

        for f in self.findings:
            lines += textwrap.wrap(f, 76, initial_indent="  - ", subsequent_indent="    ")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        r, c = self.recipe, self.clone
        return {
            "name": self.name,
            "verdict": self.verdict,
            "period": [str(self.reported.index[0]), str(self.reported.index[-1])],
            "track": {k: float(v) for k, v in self.track.items()},
            "recipe": [i._asdict() for i in r.ingredients] if r else [],
            "r2": r.r2 if r else None,
            "placebo_p": r.placebo_p if r else None,
            "alpha": {"annual": r.alpha, "t": r.alpha_t} if r else None,
            "smoothing": self.smoothing.theta.tolist(),
            "changed": str(self.change.date) if self.change else None,
            "before": [i._asdict() for i in self.before.ingredients] if self.before else [],
            "after": [i._asdict() for i in self.after.ingredients] if self.after else [],
            "drift_p": self.drift.p_value if self.drift else None,
            "clone": {"tracking_r2": c.tracking_r2, "correlation": c.correlation,
                      "weights": {k: float(v) for k, v in c.latest().items()}} if c else None,
            "flags": {f.name: f.detail for f in self.flags if f.raised},
            "behaviour": {k: float(v) for k, v in self.behaviour.items()},
            "findings": self.findings,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def html(self) -> str:
        from ..report.dossier import render

        return render(self)

    def __str__(self) -> str:
        return self.text()


def investigate(
    fund: pd.Series,
    market: Market | None = None,
    vocabulary: Vocabulary | None = None,
    *,
    name: str | None = None,
    fees: Fees | None = None,
    rf: pd.Series | None = None,
    over_cash: bool = False,
    window: int = 60,
    reps: int = 300,
    seed: int = 0,
) -> Dossier:
    """What does this fund do?

    fund        net returns, monthly or finer, as fractions
    market      prices to build the vocabulary from; or pass a ready ``vocabulary``
    fees        if known, returns are grossed up first, because performance fees bend the return profile
    rf          cash return, needed only when there is no market. ``over_cash=True`` says it is already deducted
    """
    if vocabulary is None:
        if market is None:
            raise TypeError("pass a market or a vocabulary")
        vocabulary = build_vocabulary(market)
    freq = vocabulary.returns.index.freqstr[0]
    reported = fund.dropna()
    if not isinstance(reported.index, pd.PeriodIndex) or reported.index.freqstr[0] != freq:
        reported = compound(reported, freq)
    if fees:
        reported = fees.undo(reported)
    if over_cash:
        cash = pd.Series(0.0, reported.index)
    elif rf is not None or market is not None:
        source = rf if rf is not None else market.rf
        cash = compound(source, freq) if not isinstance(source.index, pd.PeriodIndex) else source
    else:
        raise TypeError("without a market, pass rf, or over_cash=True if cash is already deducted")
    shared = reported.index.intersection(vocabulary.returns.index).intersection(cash.index)
    reported = reported.loc[shared]
    y = (reported - cash.loc[shared]).rename("fund")
    x = vocabulary.returns.loc[shared]
    label = name or str(fund.name or "fund")
    if len(y) < 12:
        raise ValueError(f"the fund and the vocabulary share only {len(y)} periods; at least 12 are needed")
    if y.std() < 1e-9:
        raise ValueError("this fund never moves; there is nothing to explain")

    smoothing = estimate_smoothing(y)
    if len(y) < MIN_PERIODS:
        return Dossier(label, reported, y, "TOO SHORT", None, smoothing, None, None, None, red_flags(reported),
                       _behaviour(y, vocabulary), vocabulary, fees)

    periods = stats.periods_per_year(y.index)
    sx = smoothing.apply(x)
    recipe = decompose(y, sx, vocabulary.family, vocabulary.signed, periods, reps=reps, seed=seed,
                       stand_ins=vocabulary.stand_ins)
    drift = change = before = after = None
    if recipe.ingredients and recipe.placebo_p <= 0.05:
        drift = drifting_exposures(y, sx[recipe.words])
        change = find_break(y, sx[recipe.words], block=4 if smoothing.detected else 1, seed=seed)
        if change:
            # One recipe for two different funds is an average of neither, so read each half on its own.
            halves = [
                decompose(y[side], sx[side], vocabulary.family, vocabulary.signed, periods, reps=reps, seed=seed,
                          stand_ins=vocabulary.stand_ins)
                if side.sum() >= 24 else None
                for side in (y.index < change.date, y.index >= change.date)
            ]
            before, after = halves
    clone = walk_forward_clone(y, vocabulary, window=window)
    return Dossier(label, reported, y, _verdict(recipe, clone), recipe, smoothing, drift, change, clone,
                   red_flags(reported, recipe.r2), _behaviour(y, vocabulary), vocabulary, fees, before, after)


def _verdict(recipe: Decomposition, clone: Clone | None) -> str:
    if not recipe.ingredients or recipe.placebo_p > 0.05:
        return "UNEXPLAINED"
    if clone is None:
        return "TOO SHORT"
    if clone.tracking_r2 >= 0.5:
        return "REPLICABLE"
    return "PARTLY REPLICABLE" if clone.tracking_r2 >= 0.15 else "UNSTABLE"


def _behaviour(y: pd.Series, v: Vocabulary) -> pd.Series:
    """How the fund acts when equities rise, fall and crash. Descriptive, no model."""
    word = next((w for w in ("basket:equity", "basket:stock") if w in v.words), None)
    if word is None:
        return pd.Series(dtype=float)
    m = v.returns[word].reindex(y.index)
    up, down = m > 0, m <= 0
    crash = m <= m.quantile(0.1)
    zm = (m - m.mean()) / m.std()
    bend = stats.ols(y.to_numpy(), np.column_stack([np.ones(len(y)), zm, zm**2]))
    return pd.Series(
        {
            "equity_correlation": y.corr(m),
            "up_capture": y[up].mean() / m[up].mean() if up.any() else np.nan,
            "down_capture": y[down].mean() / m[down].mean() if down.any() else np.nan,
            "mean_in_worst_equity_months": y[crash].mean(),
            "convexity_t": bend.t[2],
        }
    )
