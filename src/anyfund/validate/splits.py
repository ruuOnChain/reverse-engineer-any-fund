"""Cross-validation for strategies that learn. Ordinary k-fold leaks, because neighbouring days share information."""
from __future__ import annotations

from collections.abc import Iterator
from itertools import combinations

import numpy as np


def purged_folds(n: int, folds: int = 5, horizon: int = 1, embargo: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(train, test) row numbers. Lopez de Prado (2018).

    horizon  how many rows ahead a label looks. Training rows whose label overlaps the test block are removed
    embargo  extra rows removed after each test block, for features with memory
    """
    yield from combinatorial_folds(n, folds, 1, horizon, embargo)


def combinatorial_folds(n: int, folds: int = 6, held_out: int = 2, horizon: int = 1,
                        embargo: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Every way to hold out ``held_out`` of ``folds`` blocks. Gives many test paths instead of a single lucky one."""
    if not 1 <= held_out < folds or folds > n:
        raise ValueError("need 1 <= held_out < folds <= n")
    edges = np.linspace(0, n, folds + 1).astype(int)
    for pick in combinations(range(folds), held_out):
        test = np.zeros(n, bool)
        barred = np.zeros(n, bool)
        for i in pick:
            a, b = edges[i], edges[i + 1]
            test[a:b] = True
            barred[max(0, a - horizon) : min(n, b + horizon + embargo)] = True
        yield np.flatnonzero(~barred & ~test), np.flatnonzero(test)
