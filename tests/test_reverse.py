import numpy as np
import pandas as pd
import pytest

from anyfund import Blueprint, Fees, Vocabulary, investigate
from anyfund.reverse import decompose, drifting_exposures, estimate_smoothing, find_break, red_flags, walk_forward_clone
from anyfund.reverse.decompose import Problem, search, shapley_r2

MONTHS = pd.period_range("2010-01", periods=144, freq="M")


def words(k=12, n=144, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.004, 0.03, (n, k)), MONTHS[:n], [f"w{i}" for i in range(k)])


def noise(scale, seed=1, n=144):
    return np.random.default_rng(seed).normal(0, scale, n)


def test_search_finds_the_words_and_nothing_else():
    x = words()
    y = 0.6 * x["w2"] + 0.4 * x["w7"] + noise(0.008)
    found, r2 = search(Problem.of(y.to_numpy(), x.to_numpy(), np.zeros(12, bool)))
    assert set(found) == {2, 7} and r2 > 0.8


def test_search_respects_signs():
    x = words()
    y = -0.8 * x["w2"] + noise(0.005)
    found, _ = search(Problem.of(y.to_numpy(), x.to_numpy(), np.ones(12, bool)))
    assert 2 not in found


def test_placebo_p_values_are_honest():
    x, family = words(), {f"w{i}": "f" for i in range(12)}
    p = [decompose(pd.Series(noise(0.03, s), MONTHS), x, family, reps=60).placebo_p for s in range(60)]
    assert np.mean(np.array(p) <= 0.05) <= 0.13


def test_shapley_shares_add_up():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 4))
    x[:, 1] += 0.8 * x[:, 0]
    y = x @ [1, 0.5, 0, -0.3] + rng.normal(size=200)
    d = np.column_stack([np.ones(200), x])
    e = y - d @ np.linalg.lstsq(d, y, rcond=None)[0]
    assert shapley_r2(y, x).sum() == pytest.approx(1 - e.var() / y.var())


def test_smoothing_is_measured_and_not_invented():
    rng = np.random.default_rng(0)
    theta = np.array([0.55, 0.30, 0.15])
    clean = rng.normal(0.01, 0.03, 402)
    seen = theta[0] * clean[2:] + theta[1] * clean[1:-1] + theta[2] * clean[:-2]
    s = estimate_smoothing(seen)
    assert s.detected and np.allclose(s.theta, theta, atol=0.08)
    assert s.vol_understated_by == pytest.approx(1 / np.sqrt((theta**2).sum()) - 1, abs=0.15)
    assert sum(estimate_smoothing(rng.normal(size=144)).detected for _ in range(100)) <= 4


def test_break_and_drift():
    x = words(3)
    beta = np.where(np.arange(144) < 80, 1.0, 0.0)
    y = pd.Series(beta * x["w0"] + (1 - beta) * x["w1"] + noise(0.006), MONTHS)
    b = find_break(y, x[["w0", "w1"]])
    assert b is not None and abs((b.date - MONTHS[80]).n) <= 4 and b.gain > 0.2
    steady = pd.Series(x["w0"] + noise(0.02), MONTHS)
    alarms = [find_break(pd.Series(x["w0"] + noise(0.02, s), MONTHS), x[["w0"]], reps=100) for s in range(30)]
    assert sum(a is not None for a in alarms) <= 5
    assert not drifting_exposures(steady, x[["w0"]]).material
    slow = pd.Series(np.linspace(0, 1.5, 144) * x["w0"] + noise(0.006), MONTHS)
    d = drifting_exposures(slow, x[["w0"]])
    assert d.material and np.corrcoef(d.paths["w0"], np.arange(144))[0, 1] > 0.95


def test_the_clone_never_sees_the_future():
    x = words(6)
    v = Vocabulary.from_returns(x)
    y = 0.7 * x["w1"] + noise(0.01)
    a = walk_forward_clone(y, v)
    y2 = y.copy()
    y2.iloc[100:] = noise(0.2, 9)[:44]
    b = walk_forward_clone(y2, v)
    # Rows 0..99 are equal, results are published one month late, and refits happen every 3 months.
    same = a.weights.index[a.weights.index <= MONTHS[100]]
    assert a.weights.loc[same].equals(b.weights.loc[same])
    assert not a.weights.equals(b.weights)
    assert a.tracking_r2 > 0.6


def test_blueprint_is_recovered(long_market, vocabulary):
    plan = Blueprint.load("managed_futures")
    d = investigate(plan.run(long_market).net, long_market, vocabulary, fees=plan.fees, reps=100)
    assert d.verdict == "REPLICABLE"
    assert {i.family for i in d.recipe.ingredients} >= {"trend"}
    again = d.blueprint()
    assert {s.use for s in again.sleeves} & {"time_series_momentum", "channel_breakout", "ewma_crossover"}
    traded = d.clone.trade(vocabulary, long_market).monthly()
    assert traded.reindex(d.clone.target.index).corr(d.clone.target) > 0.9
    assert len(d.positions(long_market)) > 3
    page = d.html()
    assert "<svg" in page and "http" not in page
    assert d.to_dict()["verdict"] in d.text()


def test_luck_is_called_luck(long_market, vocabulary):
    n = len(vocabulary.returns)
    said = []
    for s in range(12):
        r = pd.Series(noise(0.02, s, n) + 0.01, vocabulary.returns.index)
        said.append(investigate(r, long_market, vocabulary, reps=60).verdict)
    assert sum(v in ("REPLICABLE", "PARTLY REPLICABLE") for v in said) <= 1


def test_short_histories_get_no_story(long_market, vocabulary):
    r = pd.Series(noise(0.02, 1, 144), MONTHS).reindex(vocabulary.returns.index[:24]).fillna(0.01)
    r = r + noise(0.01, 3, 24)
    d = investigate(r, long_market, vocabulary)
    assert d.verdict == "TOO SHORT" and d.recipe is None and "coincidence" in d.text() and d.html()
    with pytest.raises(ValueError, match="too short"):
        d.blueprint()
    with pytest.raises(ValueError, match="at least 12"):
        investigate(r.iloc[:5], long_market, vocabulary)


def test_plain_factor_returns_are_enough():
    x = words(5)
    d = investigate(0.9 * x["w3"] + noise(0.004), vocabulary=Vocabulary.from_returns(x), over_cash=True, name="F")
    assert d.verdict == "REPLICABLE" and d.recipe.words == ["w3"]
    with pytest.raises(TypeError, match="rf"):
        investigate(x["w3"], vocabulary=Vocabulary.from_returns(x))


def test_red_flags():
    names = {f.name for f in red_flags(pd.Series(noise(0.02) + 0.005, MONTHS)) if f.raised}
    assert names == set()
    too_good = pd.Series(np.abs(noise(0.004)) + 0.004, MONTHS)
    raised = {f.name for f in red_flags(too_good, best_r2=0.02) if f.raised}
    assert {"Sharpe ratio hard to believe", "high Sharpe, no known source"} <= raised
    typed = pd.Series(np.random.default_rng(0).choice([0.01, 0.012, -0.005, 0.02], 144), MONTHS)
    assert "repeated numbers" in {f.name for f in red_flags(typed) if f.raised}


def test_vocabulary_editing(vocabulary):
    less = vocabulary.without(["value"])
    assert "value" not in less.words and len(less.words) == len(vocabulary.words) - 1
    assert "value" in less.join(vocabulary.only(["value"])).words
    with pytest.raises(ValueError, match="both"):
        vocabulary.join(vocabulary)


def test_fees_undo_what_fees_charge():
    gross = pd.Series(noise(0.04, 4) + 0.008, MONTHS)
    f = Fees(0.02, 0.2)
    net = f.charge(gross)
    assert np.allclose(f.undo(net), gross, atol=1e-12)
    assert net.sum() < gross.sum()
    flat = Fees(0.0, 0.2).charge(pd.Series([0.1, -0.05, 0.02], pd.period_range("2020-01", periods=3, freq="M")))
    assert (1 + flat).prod() == pytest.approx(1 + 0.8 * (1.1 * 0.95 * 1.02 - 1))
