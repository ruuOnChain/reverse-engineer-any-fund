import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import anyfund
from anyfund import Market, open_market, read_factor_file, read_returns, register_source, synthetic_market
from anyfund.data import compound, save_market


def test_the_package_never_touches_the_network():
    """Bring your own data is a promise. This test keeps it."""
    bad = re.compile(r"^\s*(import|from)\s+(requests|urllib|http|socket|aiohttp|httpx|websocket|yfinance|ftplib|ccxt)", re.M)
    root = Path(anyfund.__file__).parent
    for f in root.rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert not bad.search(text), f"{f} imports a network library"
        text = text.replace("http://www.w3.org/2000/svg", "")  # an XML namespace, not an address
        assert not re.search(r"api[_-]?key|https?://", text, re.I), f"{f} mentions a key or a URL"


def test_market_validation():
    days = pd.bdate_range("2024-01-01", periods=3)
    p = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, days)
    with pytest.raises(ValueError, match="class"):
        Market(p, pd.DataFrame({"cls": ["shares"]}, index=["A"]))
    with pytest.raises(ValueError, match="positive"):
        Market(-p, pd.DataFrame({"cls": ["equity"]}, index=["A"]))
    with pytest.raises(ValueError, match="increasing"):
        Market(p[::-1], pd.DataFrame({"cls": ["equity"]}, index=["A"]))
    with pytest.raises(KeyError, match="roll yield"):
        Market(p, pd.DataFrame({"cls": ["equity"]}, index=["A"]))["carry"]


def test_folder_round_trip(tmp_path):
    m = synthetic_market(years=1, stocks=12, seed=1)
    save_market(m, tmp_path / "d")
    back = open_market(f"folder:{tmp_path / 'd'}")
    assert np.allclose(back.prices, m.prices) and set(back.fields) == set(m.fields)
    assert back.assets["funded"].equals(m.assets["funded"]) and np.allclose(back.rf, m.rf)
    (tmp_path / "d" / "prices.csv").unlink()
    with pytest.raises(FileNotFoundError, match="prices.csv"):
        open_market(f"folder:{tmp_path / 'd'}")


def test_custom_source(market):
    @register_source("mine")
    class Mine:
        def load(self):
            return market

    assert open_market("mine") is market
    with pytest.raises(KeyError, match="unknown source"):
        open_market("bloomberg")


def test_read_returns_layouts():
    long = read_returns(io.StringIO("date,ret\n2024-01-31,1.5%\n2024-02-29,(0.5%)\n"))
    assert long.tolist() == [0.015, -0.005]
    head = "Year,Jan,Feb,Mar,Apr,May,Jun,Jul,Aug,Sep,Oct,Nov,Dec,YTD\n"
    sheet = read_returns(io.StringIO(head + "2024,1.0,2.0,,,,,,,,,,,3.0\n2023,-1,0.5,1,1,1,1,1,1,1,1,1,1,9\n"), percent=True)
    assert len(sheet) == 14 and sheet[pd.Period("2024-02")] == 0.02 and sheet.index.is_monotonic_increasing
    with pytest.raises(ValueError, match="percent=True"):
        read_returns(io.StringIO("date,ret\n2024-01-31,1.5\n2024-02-29,-0.5\n"))
    with pytest.raises(ValueError, match="consistent"):
        read_returns(io.StringIO("date,ret\n2024-01-31,1.5%\n2024-02-29,-0.5\n"))
    with pytest.raises(ValueError, match="duplicate"):
        read_returns(io.StringIO("date,ret\n2024-01-31,1.5%\n2024-01-31,0.5%\n"))


def test_factor_file(tmp_path):
    f = tmp_path / "ff.csv"
    f.write_text("Made up for this test\n\n,Mkt-RF,SMB,RF\n202401,  1.00, -0.50, 0.40\n202402, -99.99, 0.25, 0.40\n\n"
                 " Annual\n,Mkt-RF,SMB,RF\n2024, 9, 9, 9\n")
    t = read_factor_file(f)
    assert t.shape == (2, 3) and t.loc[pd.Period("2024-01"), "SMB"] == -0.005 and np.isnan(t.iloc[1, 0])


def test_compound_lines_up_calendars():
    r = pd.Series([0.1, 0.1, -0.5], pd.to_datetime(["2024-01-05", "2024-01-30", "2024-02-28"]))
    assert compound(r).round(6).tolist() == [0.21, -0.5]


def test_synthetic_market_is_reproducible():
    a, b = synthetic_market(years=2, seed=4), synthetic_market(years=2, seed=4)
    assert a.prices.equals(b.prices) and not a.prices.equals(synthetic_market(years=2, seed=5).prices)


def test_synthetic_market_ends_today_unless_told_otherwise():
    today = pd.Timestamp.today().normalize()
    assert 0 <= (today - synthetic_market(years=1, stocks=12).dates[-1]).days <= 3, "weekends roll back to Friday"
    assert open_market("synthetic:years=1,stocks=12,end=2020-06-30").dates[-1] == pd.Timestamp("2020-06-30")
