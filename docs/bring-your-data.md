# Bring your own data

The package contains no vendor, no key and no network code, and [a test](../tests/test_data.py) fails if anyone adds some. You decide where data comes from and who gets paid
for it. There are three ways in.

## 1. A folder of CSV files

```bash
anyfund export example_data            # writes a synthetic market, so you can see the layout
anyfund investigate fund.csv --source folder:my_data
```

| File | Needed | Content |
|---|:-:|---|
| `prices.csv` | yes | `date`, then one column per asset. Total return for stocks and funds, back-adjusted excess return for futures. |
| `assets.csv` | yes | `asset, cls`, optionally `sector` and `funded`. Classes: stock, equity (indices), bond, commodity, fx, vol, crypto. |
| `rf.csv` | no | `date, rf`, the daily risk-free return. Zero if missing. |
| `volume.csv` | no | Traded value per day. Without it, market impact is ignored. |
| `carry.csv` | no | Expected annual return if prices stand still: roll yield, rate differential, bond carry. |
| `book_to_price.csv`, `profitability.csv` | no | Fundamentals, dated **when they became public**. |
| `surprise.csv` | no | Standardised earnings surprise on the announcement day, empty on every other day. |

Strategies that need a missing panel are skipped, and `vocabulary.skipped` says why. Parquet files work as well if `pyarrow` is installed.

## 2. A source of your own

Anything with a `load()` method that returns a `Market`:

```python
from anyfund import Market, register_source

@register_source("warehouse")
class Warehouse:
    def __init__(self, table="prices"):
        self.table = table

    def load(self) -> Market:
        prices, assets = my_database.read(self.table), my_database.read("assets")
        return Market(prices, assets, fields={"volume": my_database.read("volume")})
```

```bash
anyfund --load warehouse.py investigate fund.csv --source warehouse:prices_v2
```

To share it, publish a package with an entry point in the group `anyfund.sources`. Strategies use `anyfund.strategies`. Vendor code stays in your package, never in this one.

## 3. Only factor returns

No prices at all? Save a factor file in the common `YYYYMM, factor, factor, RF` layout, as used by the Kenneth French data library:

```bash
anyfund investigate fund.csv --factors factors.csv
```

You get an explanation and a clone track record, but no positions, because nobody knows what the factors hold.

## Fund returns

`date,return` rows, or the year-by-month table from a fund letter. Write `1.25%`, or bare numbers with `--percent`. The reader refuses to guess: 1.25 could be 125%.

## Filings

Save the *information table* XML of each 13F as `2024-03-31.xml`, named by report date, and make a CSV that maps CUSIPs to your asset names:

```bash
anyfund holdings filings/ --tickers map.csv --source folder:my_data
```

Values are used as filed, and only as weights, so the change from thousands to dollars in 2023 does not matter.

## Mistakes that cost the most

1. **Fundamentals dated by fiscal period.** December's book value is not known in December. Date it by publication.
2. **No delisted stocks.** The survivors all did well. That is why they survived.
3. **Unadjusted futures.** A roll gap is not a return. Back-adjust, or chain the returns.
4. **Price indices instead of total return.** Leaves out dividends, and blames the strategy.
5. **Mixed closing times.** Tokyo closes before New York opens. The default one-day delay between signal and fill covers most of this.

6. **Half a month.** If prices stop on the 12th, that month cannot be compared with the fund's full month. End prices at a month end.

The library checks for unsorted dates, duplicates, non-positive prices and unknown classes. It cannot detect any of the six above.
