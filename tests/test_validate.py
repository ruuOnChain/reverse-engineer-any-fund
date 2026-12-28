import numpy as np
import pandas as pd
import pytest

from anyfund import gauntlet, stats
from anyfund.validate import (
    best_beats_luck,
    combinatorial_folds,
    deflated_sharpe,
    expected_best_sharpe,
    minimum_track_record,
    overfitting_probability,
    probabilistic_sharpe,
    purged_folds,
)

RNG = np.random.default_rng(0)


def test_deflated_sharpe_rejects_the_best_of_many():
    wins = {"plain": 0, "deflated": 0}
    for _ in range(100):
        x = RNG.normal(size=(500, 50)) / 100
        best = x[:, np.argmax(x.mean(0) / x.std(0))]
        wins["plain"] += probabilistic_sharpe(best) > 0.95
        wins["deflated"] += deflated_sharpe(best, 50) > 0.95
    assert wins["plain"] > 80 and wins["deflated"] < 15


def test_expected_best_matches_simulation():
    best = RNG.normal(size=(4000, 100)).max(1).mean()
    assert expected_best_sharpe(100, 1.0) == pytest.approx(best, rel=0.03)


def test_minimum_track_record_is_consistent():
    r = RNG.normal(0.001, 0.01, 2000)
    n = int(minimum_track_record(r))
    s = r.mean() / r.std(ddof=1)
    z = s * np.sqrt(n - 1)
    assert z == pytest.approx(1.645, rel=0.1)
    assert minimum_track_record(-np.abs(r)) == float("inf")


def test_overfitting_probability():
    noise = pd.DataFrame(RNG.normal(size=(1000, 20)))
    p = np.mean([overfitting_probability(pd.DataFrame(RNG.normal(size=(500, 20)))) for _ in range(20)])
    assert 0.35 < p < 0.65
    noise[3] += 0.3
    assert overfitting_probability(noise) < 0.05


def test_best_beats_luck():
    p = np.array([best_beats_luck(pd.DataFrame(RNG.normal(size=(300, 15))), reps=200, block=2) for _ in range(60)])
    assert (p < 0.05).mean() < 0.15
    x = pd.DataFrame(RNG.normal(size=(300, 15)))
    x[0] += 0.4
    assert best_beats_luck(x) < 0.01


def test_purged_folds_do_not_touch():
    for train, test in purged_folds(100, 5, horizon=3, embargo=2):
        gap = np.abs(train[:, None] - test[None]).min()
        assert gap > 3 and len(test) == 20
    assert len(list(combinatorial_folds(120, 6, 2))) == 15


def test_newey_west_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    x = np.column_stack([np.ones(200), RNG.normal(size=(200, 2))])
    y = x @ [0.1, 1, -1] + np.convolve(RNG.normal(size=202), [1, 0.6, 0.3], "valid")
    ours = stats.ols(y, x, lags=4)
    ref = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": True})
    assert np.allclose(ours.beta, ref.params) and np.allclose(ours.se, ref.bse)


def test_block_bootstrap_keeps_blocks():
    i = stats.block_indices(1000, 10, 20, np.random.default_rng(0))
    follow = ((np.diff(i, axis=1) % 1000) == 1).mean()
    assert follow == pytest.approx(0.9, abs=0.02) and i.min() >= 0 and i.max() < 1000


def test_summary():
    r = pd.Series([0.1, -0.5, 0.2, 0.1] * 10, pd.period_range("2020-01", periods=40, freq="M"))
    s = stats.summary(r)
    assert s.max_drawdown < -0.5 and s.hit_rate == 0.75 and s.annual_return == pytest.approx(-0.3)


def test_gauntlet(market):
    v = gauntlet("time_series_momentum", market)
    assert len(v.gates) == 8 and v.gates[0].passed and "gates passed" in v.text()
    assert not {g.name: g for g in gauntlet("value", market, trials=10_000).gates}["beats the search"].passed
