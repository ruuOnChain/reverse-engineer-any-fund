"""Write a strategy, then try to break it."""
import pandas as pd

from anyfund import Market, gauntlet, strategy, synthetic_market
from anyfund.strategies.base import rank_book


@strategy("reversal", "stock", every="W", min_assets=20)
def weekly_loser(m: Market, lookback=10) -> pd.DataFrame:
    """Buy the losers of the last two weeks.

    Idea: Falls without news tend to be reversed.
    Rules: Rank stocks by their ten-day return. Long the losers, short the winners, weekly.
    Who pays: Sellers in a hurry.
    Fails when: The fall was news.
    Sources: Lehmann (1990).
    """
    return rank_book(-(m.prices / m.prices.shift(lookback) - 1))


print(gauntlet(weekly_loser, synthetic_market(seed=1), trials=5).text())
print("\nThe synthetic market has reversal in it, so a pass here is a test of the code. Run it on your data next.")
