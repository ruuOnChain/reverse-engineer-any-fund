import numpy as np
import pandas as pd
import pytest

from anyfund import Blueprint, Sleeve, order_ticket
from anyfund.portfolio import (
    hierarchical_risk_parity,
    mean_variance,
    minimum_variance,
    risk_budget,
    risk_shares,
    shrunk_covariance,
)


@pytest.fixture
def cov():
    a = np.random.default_rng(0).normal(size=(300, 8)) * np.linspace(0.5, 2, 8)
    a[:, 1] += a[:, 0]
    return np.cov(a.T)


def test_risk_budget(cov):
    assert np.allclose(risk_shares(risk_budget(cov), cov), 1 / 8, atol=1e-6)
    b = np.arange(1, 9) / 36
    assert np.allclose(risk_shares(risk_budget(cov, b), cov), b, atol=1e-6)


def test_minimum_variance_is_optimal(cov):
    from scipy.optimize import minimize

    for cap in (1.0, 0.2):
        w = minimum_variance(cov, cap)
        assert w.sum() == pytest.approx(1) and w.min() >= 0 and w.max() <= cap + 1e-9
        ref = minimize(lambda x: x @ cov @ x, np.full(8, 1 / 8), bounds=[(0, cap)] * 8,
                       constraints={"type": "eq", "fun": lambda x: x.sum() - 1}, tol=1e-12)
        assert w @ cov @ w <= ref.fun * 1.0005


def test_other_allocators(cov):
    for w in (hierarchical_risk_parity(cov), mean_variance(np.full(8, 0.1), cov)):
        assert w.sum() == pytest.approx(1) and (w >= 0).all()


def test_shrinkage_matches_scikit_learn():
    ledoit = pytest.importorskip("sklearn.covariance").ledoit_wolf
    x = np.random.default_rng(1).normal(size=(80, 20)) @ np.diag(np.linspace(1, 3, 20))
    assert np.allclose(shrunk_covariance(x), ledoit(x)[0])


@pytest.mark.parametrize("name", Blueprint.shipped())
def test_blueprints_run_and_round_trip(name, market, tmp_path):
    plan = Blueprint.load(name)
    f = tmp_path / "x.toml"
    f.write_text(plan.to_toml())
    assert Blueprint.load(f) == plan
    run = plan.run(market)
    assert run.net.notna().all() and run.result.held.abs().sum(axis=1).max() < plan.max_gross * 1.2


def test_allocation_is_causal(market):
    plan = Blueprint("t", (Sleeve("time_series_momentum"), Sleeve("value"), Sleeve("basket:bond")), drawdown_limit=0.1)
    cut = market.dates[1500]
    a, b = plan.run(market).target.loc[:cut], plan.run(market.until(cut)).target
    assert np.allclose(a, b, equal_nan=True)


@pytest.mark.parametrize("allocator", ["fixed", "hierarchical", "mean variance"])
def test_allocators_run(allocator, market):
    plan = Blueprint("t", (Sleeve("quality"), Sleeve("value")), allocator=allocator)
    assert plan.run(market).result.summary().annual_vol > 0.03


def test_bad_blueprints(tmp_path):
    with pytest.raises(ValueError, match="allocator"):
        Blueprint("x", (Sleeve("value"),), allocator="magic")
    f = tmp_path / "x.toml"
    f.write_text('name = "x"\nleverge = 3\n[[sleeve]]\nuse = "value"\n')
    with pytest.raises(ValueError, match="leverge"):
        Blueprint.load(f)


def test_orders(market):
    target = pd.Series({"EQ_US": 0.5, "BD_US": -0.25})
    t = order_ticket(target, market, 1e6)
    price = market.prices.iloc[-1]
    assert t.loc["EQ_US", "side"] == "BUY" and t.loc["BD_US", "side"] == "SELL"
    assert t.loc["EQ_US", "units"] == np.floor(5e5 / price["EQ_US"])
    out = order_ticket(pd.Series(dtype=float), market, 1e6, pd.Series({"EQ_US": 1.0}))
    assert out.loc["EQ_US"].side == "SELL", "small exits are never skipped"
    with pytest.raises(ValueError, match="capital"):
        order_ticket(target, market, 0)
    from dataclasses import replace

    p = market.prices.copy()
    p.iloc[-1, p.columns.get_loc("EQ_US")] = np.nan
    with pytest.raises(ValueError, match="no current price"):
        order_ticket(target, replace(market, prices=p), 1e6)
