"""Read a manager's habits from quarterly filings.

Here the manager is made up: it owns the 20 most profitable stocks, and rebalances every quarter. The analysis does not know that.
With real filings, build the table with holdings_panel({date: read_13f(file), ...}, cusip_to_asset).
"""
import numpy as np

from anyfund import analyse_holdings, synthetic_market

market = synthetic_market(seed=7)
stocks = market.of("stock")
quarter_ends = stocks.dates[np.r_[stocks.dates.quarter[1:] != stocks.dates.quarter[:-1], True]]
best = stocks["profitability"].loc[quarter_ends].rank(axis=1, ascending=False, method="first") <= 20

report = analyse_holdings(best / 20.0, market, lag_days=45)
print(report.text())
print("\nWhat it owns, against the universe:\n", report.tilts.round(2).to_string())
print("\nWhat it buys and sells:\n", report.habits.round(2).to_string())
