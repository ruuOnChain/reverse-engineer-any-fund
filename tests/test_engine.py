import numpy as np
import pandas as pd
import pytest

from anyfund.backtest import FREE, Costs, backtest, capacity
from anyfund.data import Market

DAYS = pd.bdate_range("2024-01-01", periods=6)


def tiny(prices, cls="equity", rf=0.0, **kw):
    p = pd.DataFrame(prices, index=DAYS[: len(next(iter(prices.values())))])
    return Market(p, pd.DataFrame({"cls": cls}, index=p.columns), rf=pd.Series(rf, p.index), **kw)


def test_a_signal_is_filled_one_day_later_and_earns_the_day_after():
    m = tiny({"A": [100, 110, 121, 133.1, 146.41, 146.41]})
    w = pd.DataFrame({"A": [1.0]}, index=DAYS[:1])
    assert backtest(w, m, FREE, delay=1).returns.round(10).tolist() == [0, 0, 0.1, 0.1, 0.1, 0]
    assert backtest(w, m, FREE, delay=0).returns.round(10).tolist() == [0, 0.1, 0.1, 0.1, 0.1, 0]
    with pytest.raises(ValueError, match="future"):
        backtest(w, m, delay=-1)


def test_positions_drift_until_the_next_decision():
    m = tiny({"A": [100, 100, 200, 200, 200, 200], "B": [100.0] * 6})
    w = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=DAYS[:1])
    held = backtest(w, m, FREE).held
    assert held.iloc[2].tolist() == pytest.approx([1.0 / 1.5, 0.5 / 1.5])


def test_cash_interest_borrow_and_funding():
    flat = {"A": [100.0] * 6, "B": [100.0] * 6}
    m = tiny(flat, cls="stock", rf=0.001)
    costs = Costs({"stock": 0.0}, impact=0, borrow_bps=252, funding_bps=504)
    w = pd.DataFrame({"A": [2.0], "B": [-1.0]}, index=DAYS[:1])
    last = backtest(w, m, costs).ledger.iloc[-1]
    # Long 200 funded, short 100 funded: net 100 invested, so no cash is left to earn interest.
    assert last["positions"] == pytest.approx(-0.001, abs=1e-5)
    assert last["borrow"] == pytest.approx(-0.0001, rel=0.01)
    assert last["funding"] == pytest.approx(-0.0002, rel=0.02)
    futures = backtest(pd.DataFrame({"A": [1.0]}, index=DAYS[:1]), tiny(flat, rf=0.001), FREE)
    assert futures.returns.iloc[-1] == pytest.approx(0.001)
    assert futures.excess.iloc[-1] == pytest.approx(0, abs=1e-12)


def test_spread_is_charged_on_what_is_traded():
    m = tiny({"A": [100.0] * 6})
    w = pd.DataFrame({"A": [1.0, -1.0]}, index=DAYS[[0, 2]])
    r = backtest(w, m, Costs({"equity": 10.0}, 0, 0, 0))
    assert r.turnover.round(3).tolist() == [0, 1, 0, 2.001, 0, 0]
    assert r.ledger["spread"].sum() == pytest.approx(-0.003, rel=0.01)


def test_missing_prices_and_delisting():
    m = tiny({"A": [100, 100, np.nan, 120, 120, 120], "B": [100, 100, 100, 50, np.nan, np.nan]})
    w = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=DAYS[:1])
    r = backtest(w, m, FREE)
    assert r.returns.iloc[2] == 0
    assert r.returns.iloc[3] == pytest.approx(0.5 * 0.2 - 0.5 * 0.5)
    assert r.held["B"].iloc[-1] == 0
    assert backtest(w, m, FREE, delay=2).held["A"].iloc[2] == 0, "cannot trade without a price"


def test_ruin_is_an_error_and_not_a_number():
    m = tiny({"A": [100, 100, 40, 40, 40, 40]})
    with pytest.raises(ArithmeticError, match="lost everything"):
        backtest(pd.DataFrame({"A": [2.0]}, index=DAYS[:1]), m)


def test_ledger_adds_up_and_costs_only_hurt(market):
    w = pd.DataFrame(1 / 36, market.dates[::21], market.of("stock").prices.columns)
    r = backtest(w, market)
    assert np.allclose(r.ledger.sum(axis=1), r.returns)
    assert (r.ledger[["spread", "impact", "borrow", "funding"]] <= 1e-15).all().all()
    assert backtest(w, market, Costs().times(3)).returns.sum() < r.returns.sum()


def test_capacity_shrinks_with_size(market):
    from anyfund import get

    t = capacity(get("short_term_reversal").weights(market), market, sizes=(1e6, 1e8))
    assert t["sharpe"].iloc[0] > t["sharpe"].iloc[1]


def test_unknown_assets_are_refused(market):
    with pytest.raises(KeyError, match="not in the market"):
        backtest(pd.DataFrame({"NOPE": [1.0]}, index=market.dates[:1]), market)
