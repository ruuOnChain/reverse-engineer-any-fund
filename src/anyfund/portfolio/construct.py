"""Covariance estimation and portfolio construction. Small problems, solved exactly, with no solver dependency."""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def shrunk_covariance(x: np.ndarray) -> np.ndarray:
    """Ledoit and Wolf (2004): pull the sample covariance toward a scaled identity by the amount that minimises error."""
    x = np.asarray(x, float)
    x = x - x.mean(0)
    n, p = x.shape
    s = x.T @ x / n
    mu = np.trace(s) / p
    d2 = ((s - mu * np.eye(p)) ** 2).sum()
    b2 = min(d2, ((x**2).T @ (x**2) / n - s**2).sum() / n)
    a = b2 / d2 if d2 > 0 else 1.0
    return a * mu * np.eye(p) + (1 - a) * s


def risk_budget(cov: np.ndarray, budget: np.ndarray | None = None, tol: float = 1e-10) -> np.ndarray:
    """Long-only weights whose shares of portfolio risk equal the budget (equal by default).

    Cyclical coordinate descent on Spinu's convex problem, so the answer is unique.
    """
    n = len(cov)
    b = np.full(n, 1 / n) if budget is None else np.asarray(budget, float) / np.sum(budget)
    if (b <= 0).any():
        raise ValueError("risk budgets must be positive")
    x = np.sqrt(b / np.diag(cov))
    for _ in range(2000):
        old = x.copy()
        for i in range(n):
            c = cov[i] @ x - cov[i, i] * x[i]
            x[i] = (-c + np.sqrt(c * c + 4 * cov[i, i] * b[i])) / (2 * cov[i, i])
        if np.abs(x - old).max() < tol * np.abs(x).max():
            break
    return x / x.sum()


def risk_shares(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Share of variance contributed by each position. Sums to one."""
    m = w * (cov @ w)
    return m / m.sum()


def minimum_variance(cov: np.ndarray, cap: float = 1.0, steps: int = 400) -> np.ndarray:
    """Long-only, fully invested, no weight above ``cap``. Accelerated projected gradient."""
    n = len(cov)
    if cap * n < 1 - 1e-12:
        raise ValueError(f"a cap of {cap} cannot be fully invested in {n} assets")
    step = 1 / np.linalg.eigvalsh(cov)[-1]
    w = y = np.full(n, 1 / n)
    k = 1.0
    for _ in range(steps):
        new = project_to_simplex(y - step * (cov @ y), cap)
        k2 = (1 + np.sqrt(1 + 4 * k * k)) / 2
        y = new + (k - 1) / k2 * (new - w)
        if np.abs(new - w).max() < 1e-7:
            return new
        w, k = new, k2
    return w


def project_to_simplex(v: np.ndarray, cap: float = 1.0) -> np.ndarray:
    """Closest point with 0 <= w <= cap and sum 1. The sum is piecewise linear in the shift, so solve it exactly."""
    knots = np.sort(np.concatenate([v, v - cap]))[::-1]
    total = np.clip(v - knots[:, None], 0, cap).sum(1)
    return np.clip(v - np.interp(1.0, total, knots), 0, cap)


def hierarchical_risk_parity(cov: np.ndarray) -> np.ndarray:
    """Lopez de Prado (2016): cluster by correlation, then split risk down the tree. Never inverts the matrix."""
    n = len(cov)
    if n == 1:
        return np.ones(1)
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sd, sd), -1, 1)
    dist = np.sqrt((1 - corr) / 2)
    np.fill_diagonal(dist, 0)
    order = leaves_list(linkage(squareform(dist, checks=False), "single"))
    w = np.ones(n)

    def cluster_var(idx):
        iv = 1 / np.diag(cov)[idx]
        iv = iv / iv.sum()
        return iv @ cov[np.ix_(idx, idx)] @ iv

    stack = [order]
    while stack:
        c = stack.pop()
        if len(c) < 2:
            continue
        a, b = c[: len(c) // 2], c[len(c) // 2 :]
        va, vb = cluster_var(a), cluster_var(b)
        w[a] *= vb / (va + vb)
        w[b] *= va / (va + vb)
        stack += [a, b]
    return w / w.sum()


def mean_variance(mean: np.ndarray, cov: np.ndarray, shrink: float = 0.5) -> np.ndarray:
    """Tangency weights with expected returns shrunk toward 'every asset has the same Sharpe ratio', floored at zero.

    Raw sample means are too noisy to optimise on. ``shrink=1`` ignores them, ``shrink=0`` trusts them fully.
    """
    sd = np.sqrt(np.diag(cov))
    sr = mean / sd
    w = np.clip(np.linalg.solve(cov, ((1 - shrink) * sr + shrink * max(sr.mean(), 1e-6)) * sd), 0, None)
    return w / w.sum() if w.sum() > 0 else (1 / sd) / (1 / sd).sum()
