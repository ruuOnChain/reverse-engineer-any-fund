"""Before explaining a return series, ask whether it can be believed."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.optimize import minimize
from scipy.signal import lfilter

from ..stats import ljung_box, periods_per_year, sharpe


class Smoothing(NamedTuple):
    """theta: how much of this period's true return shows up now, one and two periods later. Sums to one."""

    theta: np.ndarray
    p_value: float
    detected: bool

    def apply(self, x):
        """Smooth a clean series the way the fund smooths its own. Early rows use the weights that exist."""
        if not self.detected:
            return x
        a = np.asarray(x, float)
        out = self.theta[0] * a
        for k in (1, 2):
            lagged = np.concatenate([np.repeat(a[:1], k, axis=0), a[:-k]])
            out = out + self.theta[k] * lagged
        if isinstance(x, pd.DataFrame):
            return pd.DataFrame(out, x.index, x.columns)
        return pd.Series(out, x.index, name=x.name) if isinstance(x, pd.Series) else out

    @property
    def vol_understated_by(self) -> float:
        """True volatility divided by reported volatility, minus one."""
        return float(1 / np.sqrt((self.theta**2).sum()) - 1) if self.detected else 0.0


def estimate_smoothing(r, level: float = 0.01) -> Smoothing:
    """Getmansky, Lo and Makarov (2004): illiquid or managed prices make returns leak into later months.

    Fitted by conditional maximum likelihood as an MA(2). It is only switched on if serial correlation is
    positive and clearly significant, because de-smoothing a clean series would invent risk that is not there.
    """
    none = np.array([1.0, 0.0, 0.0])
    x = np.asarray(r, float)
    n = len(x)
    if n < 36 or x.std() < 1e-12:
        return Smoothing(none, 1.0, False)
    _, p = ljung_box(x, 3)
    z = (x - x.mean()) / x.std()
    lag1 = float(z[1:] @ z[:-1] / n)
    if p > level or lag1 <= 0:
        return Smoothing(none, p, False)

    def loss(b):
        """Conditional Gaussian likelihood of an MA(2): undo the filter, then look at what is left."""
        e = lfilter([1.0], [1.0, b[0], b[1]], z)
        return n * np.log(e @ e / n)

    fit = minimize(loss, [max(lag1, 0.05), 0.05], method="L-BFGS-B", bounds=[(0, 1), (0, 1)])
    theta = np.array([1.0, *fit.x])
    theta = theta / theta.sum()
    return Smoothing(theta, p, bool(theta[0] < 0.97))


class Flag(NamedTuple):
    name: str
    raised: bool
    detail: str


def red_flags(r: pd.Series, best_r2: float | None = None) -> list[Flag]:
    """Patterns that deserve a question to the manager. **None of them proves wrongdoing**, and honest funds raise some.

    ``r`` are reported returns. ``best_r2`` is how much of them any known ingredient explains.
    """
    x = r.dropna()
    n, periods = len(x), periods_per_year(x.index)
    v = x.to_numpy()
    sr = sharpe(v, periods)
    flags = []

    _, p = ljung_box(v, 3) if n >= 24 else (0, 1.0)
    rho = float(np.corrcoef(v[1:], v[:-1])[0, 1]) if n > 3 and v.std() > 0 else 0.0
    flags.append(Flag("smooth returns", p < 0.01 and rho > 0,
                      f"lag-1 autocorrelation {rho:+.2f} (p={p:.3f}). Typical of illiquid assets or stale marks."))

    # Bollen and Pool (2009): honest returns do not avoid the zone just below zero.
    width = 0.5 * v.std() if v.std() > 0 else 1.0
    below, above = int(((v >= -width) & (v < 0)).sum()), int(((v >= 0) & (v < width)).sum())
    mu, sd = v.mean(), v.std() + 1e-12
    zero = sps.norm.cdf(-mu / sd)
    lo, hi = sps.norm.cdf((-width - mu) / sd), sps.norm.cdf((width - mu) / sd)
    expected = (zero - lo) / max(hi - lo, 1e-12)
    p_kink = float(sps.binom.cdf(below, below + above, expected)) if below + above >= 20 else 1.0
    flags.append(Flag("few small losses", p_kink < 0.01,
                      f"{below} small losses against {above} small gains (p={p_kink:.3f})."))

    flags.append(Flag("Sharpe ratio hard to believe", sr > 3 and n >= 24,
                      f"Sharpe {sr:.1f}." + (" Possible at high turnover and small size, rare otherwise." if sr > 3 else "")))

    repeats = 1 - len(np.unique(np.round(v, 4))) / n
    grid = v.std() / 1e-4  # how many basis points one deviation spans
    chance = 1 - _expected_unique(n, grid) / n
    flags.append(Flag("repeated numbers", repeats > chance + 4 * np.sqrt(chance * (1 - chance) / n + 1e-6) + 0.02,
                      f"{repeats:.0%} of returns repeat to the basis point; {chance:.0%} would by chance."))

    if periods == 12 and n >= 60:
        dec = x.index.month == 12
        gap = v[dec].mean() - v[~dec].mean()
        t = gap / np.sqrt(v[dec].var(ddof=1) / dec.sum() + v[~dec].var(ddof=1) / (~dec).sum() + 1e-18)
        flags.append(Flag("strong Decembers", t > 2.6 and dec.sum() >= 5,
                          f"December beats other months by {gap:.2%} (t={t:.1f}). Performance fees are paid then."))
    if best_r2 is not None:
        odd = sr > 2 and best_r2 < 0.1 and n >= 36
        flags.append(Flag("high Sharpe, no known source", odd, f"Sharpe {sr:.1f} and {best_r2:.0%} explained."
                          + (" Rare skill, or numbers worth auditing." if odd else "")))
    return flags


def _expected_unique(n: int, spread: float) -> float:
    """Expected number of distinct values among n normal draws rounded to a grid with ``spread`` steps per deviation."""
    k = np.arange(-int(6 * spread) - 1, int(6 * spread) + 2)
    p = sps.norm.pdf(k / spread) / spread
    return float((1 - (1 - np.clip(p, 0, 1)) ** n).sum())
