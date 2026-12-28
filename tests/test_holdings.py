import numpy as np
import pytest

from anyfund import analyse_holdings, holdings_panel, read_13f, return_gap

XML = """<?xml version="1.0"?>
<informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
{rows}</informationTable>"""
ROW = """<infoTable><nameOfIssuer>{name}</nameOfIssuer><titleOfClass>COM</titleOfClass><cusip>{cusip}</cusip>
<value>{value}</value><shrsOrPrnAmt><sshPrnamt>{shares}</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
{extra}</infoTable>"""


def test_read_13f(tmp_path):
    rows = ROW.format(name="ALPHA", cusip="000000001", value=600, shares=10, extra="")
    rows += ROW.format(name="ALPHA", cusip="000000001", value=200, shares=5, extra="")
    rows += ROW.format(name="BETA", cusip="000000002", value=200, shares=5, extra="")
    rows += ROW.format(name="BETA", cusip="000000002", value=999, shares=5, extra="<putCall>Put</putCall>")
    f = tmp_path / "2024-03-31.xml"
    f.write_text(XML.format(rows=rows))
    t = read_13f(f)
    assert len(t) == 3 and t.loc[t["cusip"] == "000000001", "value"].item() == 800
    panel = holdings_panel({"2024-03-31": t}, {"000000001": "A"})
    assert panel.iloc[0].to_dict() == {"000000002": 0.2, "A": 0.8}
    f.write_text("<!DOCTYPE x [<!ENTITY a 'b'>]><x/>")
    with pytest.raises(ValueError, match="DTD"):
        read_13f(f)


@pytest.fixture(scope="module")
def value_manager(long_market):
    """Owns the 15 cheapest stocks at each quarter end."""
    m = long_market.of("stock")
    ends = m.dates[np.r_[m.dates.quarter[1:] != m.dates.quarter[:-1], True]]
    cheap = m["book_to_price"].loc[ends].rank(axis=1, ascending=False, method="first") <= 15
    return (cheap / 15.0).iloc[4:]


def test_habits_of_a_value_manager(value_manager, long_market):
    r = analyse_holdings(value_manager, long_market)
    assert r.tilts["t"].idxmax() == "book-to-price" and r.tilts.loc["book-to-price", "mean"] > 0.5
    assert r.habits["t"].idxmax() == "book-to-price"
    assert r.shape["names"].eq(15).all() and r.shape["effective_names"].iloc[0] == pytest.approx(15)
    assert "Owns high book-to-price" in r.text()


def test_copycat_waits_for_publication(value_manager, long_market):
    r = analyse_holdings(value_manager, long_market, lag_days=45)
    first = r.copycat.held.abs().sum(axis=1).gt(0).idxmax()
    assert (first - value_manager.index[0]).days >= 45


def test_return_gap_is_zero_for_a_fund_that_only_holds_its_book(value_manager, long_market):
    from anyfund.backtest import FREE, backtest

    run = backtest(value_manager, long_market, FREE, delay=0)
    gap = return_gap(run.returns.loc[run.live() :], value_manager, long_market)
    assert abs(gap.mean) < 1e-4
    assert return_gap(run.returns.loc[run.live() :] + 0.0005, value_manager, long_market).t > 5


def test_bad_maps_are_refused(value_manager, long_market):
    with pytest.raises(ValueError, match="ticker map"):
        analyse_holdings(value_manager.add_prefix("X"), long_market)
