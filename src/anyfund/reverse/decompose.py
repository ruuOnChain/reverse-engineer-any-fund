"""From a return stream to a sentence: which words, how much of each, how sure, and did it change."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..stats import Fit, block_indices, ols


@dataclass(frozen=True)
class Problem:
    """Sufficient statistics of a regression, so that hundreds of searches cost almost nothing."""

    gram: np.ndarray
    xy: np.ndarray
    yy: float
    n: int
    positive: np.ndarray

    @staticmethod
    def of(y: np.ndarray, x: np.ndarray, positive: np.ndarray) -> Problem:
        yc, xc = y - y.mean(), x - x.mean(0)
        return Problem(xc.T @ xc, xc.T @ yc, float(yc @ yc), len(y), positive)


def search(p: Problem, max_words: int = 8, caution: float = 0.5) -> tuple[list[int], float]:
    """Forward selection with the extended BIC (Chen and Chen, 2008), which charges for the size of the vocabulary.

    Returns the chosen columns and R2. Words with a sign restriction leave again if their coefficient turns negative.
    """
    k = len(p.xy)
    price = np.log(p.n) + 2 * caution * np.log(max(k, 2))
    chosen: list[int] = []
    banned: set[int] = set()
    rss, best = p.yy, p.n * np.log(max(p.yy, 1e-300) / p.n)
    diag = np.diag(p.gram)
    max_words = min(max_words, k, max(1, p.n // 8))
    while len(chosen) < max_words:
        if chosen:
            solve = np.linalg.solve(p.gram[np.ix_(chosen, chosen)], np.column_stack([p.xy[chosen], p.gram[chosen]]))
            left = p.xy - p.gram[:, chosen] @ solve[:, 0]
            room = diag - np.einsum("ij,ji->i", p.gram[:, chosen], solve[:, 1:])
        else:
            left, room = p.xy.copy(), diag.copy()
        ok = room > 0.03 * diag
        ok[chosen] = False
        ok[list(banned)] = False
        ok &= ~(p.positive & (left <= 0))
        if not ok.any():
            break
        gain = np.where(ok, left**2 / np.where(ok, room, 1.0), -np.inf)
        j = int(np.argmax(gain))
        trial = [*chosen, j]
        beta = np.linalg.solve(p.gram[np.ix_(trial, trial)], p.xy[trial])
        wrong = [c for c, b in zip(trial, beta) if p.positive[c] and b <= 0]
        if wrong:
            if j in wrong:
                banned.add(j)
                continue
            trial = [c for c in trial if c not in wrong]
            banned.update(wrong)
            beta = np.linalg.solve(p.gram[np.ix_(trial, trial)], p.xy[trial])
        new_rss = max(p.yy - float(beta @ p.xy[trial]), 1e-300)
        score = p.n * np.log(new_rss / p.n) + price * len(trial)
        if score >= best:
            break
        chosen, rss, best = trial, new_rss, score
    return chosen, (1 - rss / p.yy if p.yy > 0 else 0.0)


class Ingredient(NamedTuple):
    word: str
    family: str
    weight: float
    t: float
    risk_share: float
    annual_return: float
    seen_in: float
    family_seen_in: float
    stand_ins: list[str]


@dataclass(frozen=True)
class Decomposition:
    ingredients: list[Ingredient]
    alpha: float
    alpha_t: float
    r2: float
    placebo_r2: float
    placebo_p: float
    residual: pd.Series
    periods: int

    @property
    def words(self) -> list[str]:
        return [i.word for i in self.ingredients]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.ingredients).set_index("word") if self.ingredients else pd.DataFrame(
            columns=Ingredient._fields).set_index("word")


def decompose(y: pd.Series, x: pd.DataFrame, family: dict[str, str], positive=frozenset(), periods: int = 12,
              max_words: int = 8, reps: int = 300, block: float = 4, seed: int = 0, stand_ins=None) -> Decomposition:
    """Explain y with a few columns of x, and measure how much of that explanation is luck.

    Two separate questions are asked. *Placebo*: scramble the fund's months, keep the vocabulary, search again. How
    good does the best explanation of nonsense look? *Stability*: resample history. Is the same word chosen again?
    """
    rng = np.random.default_rng(seed)
    words = list(x.columns)
    yv, xv = y.to_numpy(float), x.to_numpy(float)
    sign = np.array([w in positive for w in words])
    chosen, r2 = search(Problem.of(yv, xv, sign), max_words)

    n = len(yv)
    rows = block_indices(n, block, reps, rng)
    fake = np.array([search(Problem.of(yv[i], xv, sign), max_words)[1] for i in rows])
    placebo_p = float((1 + (fake >= r2 - 1e-12).sum()) / (reps + 1)) if chosen else 1.0

    seen, fam_seen = dict.fromkeys(words, 0), dict.fromkeys(set(family.values()), 0)
    for i in block_indices(n, block, reps, rng):
        pick, _ = search(Problem.of(yv[i], xv[i], sign), max_words)
        for j in pick:
            seen[words[j]] += 1
        for f in {family[words[j]] for j in pick}:
            fam_seen[f] += 1

    design = np.column_stack([np.ones(n), xv[:, chosen]])
    fit: Fit = ols(yv, design)
    share = shapley_r2(yv, xv[:, chosen])
    order = np.argsort(-share)
    items = [
        Ingredient(
            w := words[chosen[j]], family[w], float(fit.beta[j + 1]), float(fit.t[j + 1]), float(share[j]),
            float(fit.beta[j + 1] * xv[:, chosen[j]].mean() * periods), seen[w] / reps, fam_seen[family[w]] / reps,
            stand_ins(w) if stand_ins else [],
        )
        for j in order
    ]
    return Decomposition(items, float(fit.beta[0] * periods), float(fit.t[0]), r2, float(np.quantile(fake, 0.95)),
                         placebo_p, pd.Series(fit.resid + fit.beta[0], y.index, name="unexplained"), periods)


def shapley_r2(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Fair split of R2 between correlated regressors: the average gain over every order of adding them."""
    k = x.shape[1]
    if k == 0:
        return np.zeros(0)
    if k > 12:
        raise ValueError("too many regressors for an exact split")
    yc, xc = y - y.mean(), x - x.mean(0)
    g, c, tss = xc.T @ xc, xc.T @ yc, yc @ yc
    value = {(): 0.0}
    for size in range(1, k + 1):
        for s in combinations(range(k), size):
            i = list(s)
            value[s] = float(c[i] @ np.linalg.lstsq(g[np.ix_(i, i)], c[i], rcond=None)[0] / tss)
    from math import factorial

    out = np.zeros(k)
    for s, v in value.items():
        for j in set(range(k)) - set(s):
            weight = factorial(len(s)) * factorial(k - len(s) - 1) / factorial(k)
            out[j] += weight * (value[tuple(sorted((*s, j)))] - v)
    return out


class Drift(NamedTuple):
    """paths: exposures through time. p_value: could constant exposures have produced this?"""

    paths: pd.DataFrame
    p_value: float
    speed: float

    @property
    def material(self) -> bool:
        """Significant and large enough to matter: some exposure moved by a quarter of its average size or more."""
        if self.p_value >= 0.05 or self.paths.empty:
            return False
        span = self.paths.max() - self.paths.min()
        return bool((span > 0.25 * self.paths.abs().mean().max()).any())


def drifting_exposures(y: pd.Series, x: pd.DataFrame) -> Drift:
    """Exposures as slow random walks, estimated with a Kalman filter and smoother.

    One number, the signal-to-noise ratio, controls how fast they may move. It is chosen by maximum likelihood, and zero
    is allowed, so stable funds come back as straight lines instead of wiggles.
    """
    yv = y.to_numpy(float)
    sd = x.std().to_numpy() + 1e-12
    h = np.column_stack([np.ones(len(yv)), x.to_numpy(float) / sd])
    n, k = h.shape
    scale = yv.std() + 1e-12
    z = yv / scale

    def run(q: float, keep: bool = False):
        step = np.diag([0.0] + [q] * (k - 1))
        b, p = np.zeros(k), np.eye(k) * 100.0
        ssq = logdet = 0.0
        store = []
        for t in range(n):
            pp = p + step
            f = h[t] @ pp @ h[t] + 1.0
            e = z[t] - h[t] @ b
            g = pp @ h[t] / f
            if keep:
                store.append((b, pp))
            b = b + g * e
            p = pp - np.outer(g, h[t] @ pp)
            if keep:
                store[-1] += (b, p)
            if t >= k:
                ssq += e * e / f
                logdet += np.log(f)
        m = n - k
        return -0.5 * (m * np.log(ssq / m) + logdet), store

    grid = np.r_[0.0, np.geomspace(1e-5, 0.3, 14)]
    like = np.array([run(q)[0] for q in grid])
    best = int(np.argmax(like))
    lr = 2 * (like[best] - like[0])
    p_value = float(0.5 * sps.chi2.sf(lr, 1)) if best else 1.0
    q = grid[best] if p_value < 0.05 else 0.0
    _, store = run(q, True)
    out = np.empty((n, k))
    out[-1] = store[-1][2]
    for t in range(n - 2, -1, -1):
        _, _, bf, pf = store[t]
        ahead_b, ahead_p = store[t + 1][0], store[t + 1][1]
        out[t] = bf + pf @ np.linalg.solve(ahead_p, out[t + 1] - ahead_b)
    paths = pd.DataFrame(out[:, 1:] * scale / sd, y.index, x.columns)
    return Drift(paths, p_value, float(q))


class Break(NamedTuple):
    """gain: share of variance that two recipes explain and one does not."""

    date: object
    p_value: float
    gain: float


def find_break(y: pd.Series, x: pd.DataFrame, trim: float = 0.2, reps: int = 300, block: int = 1,
               seed: int = 0) -> Break | None:
    """The single most likely date at which the recipe changed abruptly, or None.

    Largest Chow statistic over all candidate dates. The critical value comes from a wild bootstrap, because trying every
    date and keeping the best would otherwise look significant far too often. ``block`` > 1 keeps neighbouring errors
    together, which is needed when returns are smoothed.
    """
    n = len(y)
    h = np.column_stack([np.ones(n), x.to_numpy(float) / (x.std().to_numpy() + 1e-12)])
    k = h.shape[1]
    lo = max(int(trim * n), 2 * k + 2)
    if n - 2 * lo < 5:
        return None
    cuts = np.arange(lo, n - lo)
    left = np.cumsum(h[:, :, None] * h[:, None, :], axis=0)
    total = left[-1]
    inv_l, inv_r = np.linalg.pinv(left[cuts - 1]), np.linalg.pinv(total - left[cuts - 1])
    inv = np.linalg.pinv(total)

    def sup(ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each row of ys, the largest F over all cuts and where it is."""
        c = np.cumsum(ys[:, :, None] * h[None], axis=1)
        cl, ct = c[:, cuts - 1], c[:, -1]
        fit_all = np.einsum("ri,ij,rj->r", ct, inv, ct)
        fit_l = np.einsum("rci,cij,rcj->rc", cl, inv_l, cl)
        cr = ct[:, None] - cl
        fit_r = np.einsum("rci,cij,rcj->rc", cr, inv_r, cr)
        yy = (ys**2).sum(1)
        rss = yy[:, None] - fit_l - fit_r
        f = (fit_l + fit_r - fit_all[:, None]) / k / (rss / (n - 2 * k))
        return f.max(1), f.argmax(1)

    yv = y.to_numpy(float)
    stat, at = sup(yv[None])
    fitted = h @ (inv @ (h.T @ yv))
    u = yv - fitted
    rng = np.random.default_rng(seed)
    flips = np.repeat(rng.choice([-1.0, 1.0], (reps, n // block + 1)), block, axis=1)[:, :n]
    null, _ = sup(fitted + flips * u)
    p = float((1 + (null >= stat[0]).sum()) / (reps + 1))
    cut = cuts[at[0]]
    split = [ys - g @ np.linalg.lstsq(g, ys, rcond=None)[0] for ys, g in ((yv[:cut], h[:cut]), (yv[cut:], h[cut:]))]
    gain = float((u @ u - sum(e @ e for e in split)) / ((yv - yv.mean()) ** 2).sum())
    return Break(y.index[cut], p, gain) if p < 0.05 and gain >= 0.03 else None
