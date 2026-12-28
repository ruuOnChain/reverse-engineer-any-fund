"""Connect any data. A source is a class with a load() method that returns a Market."""
import sqlite3

import pandas as pd

from anyfund import Market, open_market, register_source, synthetic_market


@register_source("sqlite")
class Sqlite:
    """Used here with an in-memory database that we fill ourselves. Yours is already filled."""

    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        demo = synthetic_market(years=3, stocks=24, seed=1)
        demo.prices.to_sql("prices", self.db, index_label="date")
        demo["volume"].to_sql("volume", self.db, index_label="date")
        demo.assets.to_sql("assets", self.db, index_label="asset")

    def load(self) -> Market:
        def panel(table):
            return pd.read_sql(f"select * from {table}", self.db, index_col="date", parse_dates=["date"])

        assets = pd.read_sql("select * from assets", self.db, index_col="asset")
        return Market(panel("prices"), assets, {"volume": panel("volume")}, name="my warehouse")


market = open_market("sqlite")
print(market)

from anyfund import library  # noqa: E402

for name, s in library().items():
    print(f"  {name:<28}{s.applies_to(market) or 'ready'}")
