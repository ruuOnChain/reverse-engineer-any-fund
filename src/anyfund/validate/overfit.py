"""How much of a good backtest is the reward for trying many bad ones?"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..stats import block_indices

EULER = 0.5772156649015329


def probabilistic_sharpe(r, benchmark: float = 0.0) -> float:
    """Probability that the true Sharpe ratio beats ``benchmark`` (per period, not annual), allowing for fat tails.

    Bailey and Lopez de Prado (2012).
    """
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if len(r) < 10 or r.std() < 1e-14:
        return 0.0
    s = r.mean() / r.std(ddof=1)
    g3, g4 = sps.skew(r), sps.kurtosis(r, fisher=False)
    var = max(1 - g3 * s + (g4 - 1) / 4 * s**2, 1e-12)
    return float(sps.norm.cdf((s - benchmark) * np.sqrt((len(r) - 1) / var)))


def expected_best_sharpe(trials: int, spread: float) -> float:
    """The Sharpe ratio the best of ``trials`` worthless strategies is expected to show. ``spread`` is their std."""
    if trials < 2:
        return 0.0
    z = sps.norm.ppf
    return float(spread * ((1 - EULER) * z(1 - 1 / trials) + EULER * z(1 - 1 / (trials * np.e))))


def deflated_sharpe(r, trials: int, spread: float | None = None) -> float:
    """Probability that skill exists after paying for the search. Bailey and Lopez de Prado (2014).

    ``spread`` is the standard deviation of per-period Sharpe ratios over everything you tried. If you did not keep them,
    the sampling error of a worthless strategy is used, which is the least you should assume.
    """
    n = np.isfinite(np.asarray(r, float)).sum()
    return probabilistic_sharpe(r, expected_best_sharpe(trials, spread if spread else 1 / np.sqrt(max(n - 1, 1))))


def minimum_track_record(r, benchmark: float = 0.0, confidence: float = 0.95) -> float:
    """Periods needed before the Sharpe ratio is distinguishable from ``benchmark``. Infinite if it is not above it."""
    r = np.asarray(r, float)
    s = r.mean() / r.std(ddof=1)
    if s <= benchmark:
        return float("inf")
    g3, g4 = sps.skew(r), sps.kurtosis(r, fisher=False)
    return float(1 + (1 - g3 * s + (g4 - 1) / 4 * s**2) * (sps.norm.ppf(confidence) / (s - benchmark)) ** 2)


def overfitting_probability(trials: pd.DataFrame, blocks: int = 10) -> float:
    """Probability that the in-sample winner lands in the bottom half out of sample.

    Bailey, Borwein, Lopez de Prado and Zhu (2017). ``trials`` has one column of returns per configuration. All ways of
    splitting history into two halves of ``blocks`` pieces are tried.
    """
    x = trials.dropna().to_numpy()
    n, k = x.shape
    if k < 2 or blocks % 2 or n < blocks * 5:
        raise ValueError("needs at least 2 configurations, an even number of blocks and 5 periods per block")
    size = n // blocks
    parts = x[: size * blocks].reshape(blocks, size, k)
    s1, s2 = parts.sum(1), (parts**2).sum(1)
    half = size * blocks // 2

    def sr(i):
        mean = s1[i].sum(0) / half
        return mean / np.sqrt(np.maximum(s2[i].sum(0) / half - mean**2, 1e-18))

    bad = 0.0
    splits = list(combinations(range(blocks), blocks // 2))
    for s in splits:
        rest = [b for b in range(blocks) if b not in s]
        out = sr(rest)
        rank = sps.rankdata(out)[np.argmax(sr(list(s)))] / (k + 1)
        bad += rank <= 0.5
    return bad / len(splits)


def best_beats_luck(trials: pd.DataFrame, reps: int = 1000, block: float = 10, seed: int = 0) -> float:
    """p-value for 'the best of these has no edge'. Hansen (2005), the studentised test for superior predictive ability.

    Hopeless configurations do not weaken the result, which is the improvement over White's (2000) reality check.
    """
    x = trials.dropna().to_numpy()
    n, _ = x.shape
    mean = x.mean(0)
    idx = block_indices(n, block, reps, np.random.default_rng(seed))
    boot = np.stack([x[i].mean(0) for i in idx])
    sd = np.sqrt(((boot - mean) ** 2).mean(0)) * np.sqrt(n) + 1e-15
    stat = max(0.0, float((np.sqrt(n) * mean / sd).max()))
    centre = np.where(np.sqrt(n) * mean / sd >= -np.sqrt(2 * np.log(np.log(n))), mean, 0.0)
    null = np.maximum((np.sqrt(n) * (boot - centre) / sd).max(1), 0.0)
    return float((1 + (null >= stat).sum()) / (reps + 1))
