"""Every strategy in the library, including contributed ones, goes through these checks."""
import numpy as np
import pandas as pd
import pytest

from anyfund import library
from anyfund.data import synthetic_market
from anyfund.strategies import NotApplicable, Strategy, strategy
from anyfund.strategies.base import FAMILIES, rank_book, schedule
from anyfund.validate import lab, lookahead_violations

LIB = library()


@pytest.mark.parametrize("name", LIB)
def test_no_lookahead(name, market):
    assert lookahead_violations(LIB[name], market, cuts=2, seed=len(name)) == []


@pytest.mark.parametrize("name", LIB)
def test_weights_are_sane(name, market):
    s = LIB[name]
    w = s.weights(market)
    assert w.shape == market.prices.shape and w.index.equals(market.dates)
    decided = w.dropna(how="all")
    assert not decided.isna().any().any(), "a decision covers every asset"
    assert decided.abs().sum(axis=1).max() <= s.max_gross * 1.01
    assert decided.abs().sum(axis=1).gt(0).mean() > 0.1
    foreign = market.assets.index[~market.assets["cls"].isin(s.universe)]
    assert (decided[foreign] == 0).all().all()
    r = s.backtest(market).excess
    if s.target_vol:
        assert 0.4 * s.target_vol < r.iloc[300:].std() * np.sqrt(252) < 1.8 * s.target_vol


@pytest.mark.parametrize("name", LIB)
def test_card_is_complete(name):
    s = LIB[name]
    assert s.family in FAMILIES and s.title
    assert all(len(v) > 15 for k, v in s.card.items() if k != "Sources"), s.card


@pytest.mark.parametrize("name", LIB)
def test_survives_gaps_and_newcomers(name, market):
    p = market.prices.copy()
    p.iloc[:900, 0] = np.nan
    p.iloc[1500:, 7] = np.nan
    p.iloc[1000:1010, 3] = np.nan
    from dataclasses import replace

    w = LIB[name].weights(replace(market, prices=p)).dropna(how="all")
    assert np.isfinite(w.to_numpy()).all()


def test_the_audit_catches_a_cheater(market):
    def cheat(m):
        return m.returns.shift(-1)

    s = Strategy("cheat", "trend", cheat, ("equity",), every="D", target_vol=None)
    assert lookahead_violations(s, market)
    full_sample = Strategy("subtle", "trend", lambda m: m.prices / m.prices.mean() - 1, ("equity",), target_vol=None)
    assert lookahead_violations(full_sample, market)


def test_every_family_has_a_strategy():
    assert {s.family for s in LIB.values()} == set(FAMILIES)


def test_a_docstring_is_required():
    with pytest.raises(ValueError, match="Who pays"):

        @strategy("trend", "equity")
        def silent(m):
            """Title.

            Idea: x
            """


def test_missing_data_is_explained(market):
    with pytest.raises(NotApplicable, match="at least"):
        LIB["value"].weights(market.of("bond"))
    from dataclasses import replace

    with pytest.raises(NotApplicable, match="book_to_price"):
        LIB["value"].weights(replace(market, fields={}))
    with pytest.raises(TypeError, match="no parameter"):
        LIB["value"].weights(market, lookbak=3)


def test_schedule_never_uses_the_last_bar():
    d = pd.bdate_range("2024-01-30", periods=5)
    assert schedule(d, "M").tolist() == [True, False, True, False, False]


def test_rank_book_is_neutral():
    s = pd.DataFrame(np.random.default_rng(0).normal(size=(3, 12)))
    g = pd.Series(["a"] * 6 + ["b"] * 6)
    w = rank_book(s, g)
    assert np.allclose(w.sum(axis=1), 0) and np.allclose(w.abs().sum(axis=1), 2)
    assert np.allclose(w.iloc[:, :6].sum(axis=1), 0)


def test_effects_pay_only_where_they_were_planted():
    results = lab(["time_series_momentum", "value", "short_term_reversal", "carry_ranked"], seeds=3, years=10, end="2026-12-29")
    assert all(r.honest for r in results), results


def test_placebo_market_has_no_drift():
    m = synthetic_market(years=30, stocks=30, seed=1, strength=0, end="2026-12-29")
    t = m.excess.mean() / m.excess.std() * np.sqrt(len(m))
    assert abs(t.drop("VOL_FUT").mean()) < 1 and t.abs().max() < 4
