# Write a strategy

One function and one docstring. When it is merged, people can trade it, and the engine can recognise it in funds.

```bash
anyfund new customer_momentum --family momentum
```

```python
@strategy("momentum", "stock", every="M", min_assets=20)
def customer_momentum(m: Market, lookback=21) -> pd.DataFrame:
    """Momentum from customers to suppliers.

    Idea: News about a customer reaches its suppliers' share prices with a delay.
    Rules: ...
    Who pays: Investors who follow one company and not its supply chain.
    Fails when: ...
    Sources: Cohen and Frazzini (2008), Economic Links and Predictable Returns.
    """
    ...
    return rank_book(score)
```

All five sections are required. If you cannot say **who pays**, you may have found noise.

## What you return

A table of dates × assets with *relative* weights. The framework takes care of the rest:

| Option | Meaning |
|---|---|
| `every` | `"D"`, `"W"` or `"M"`: which rows are used. Weekly and monthly use the first bar of the period, because the last one is only known afterwards. |
| `target_vol` | Scales positions to this volatility using past data. `None` for strategies that size themselves. |
| `max_gross` | Limit on the sum of absolute weights. |
| `needs` | Panels that must exist, e.g. `("carry",)`. |
| NaN rows | "No decision." Positions are held and drift. |

Row *t* may use everything known at the close of day *t*. Do not shift for the trading delay, because the simulator does that.

Helpers in `anyfund.strategies.base`: `rank_book`, `vol`, `rolling_beta`, `balance_classes`.

## Check it

```bash
anyfund test customer_momentum --source folder:my_data --trials 20
pytest tests/test_strategies.py -k customer_momentum
```

The eight gates: no look-ahead · earns after costs · beats the search · survives double costs · survives a late fill · not one lucky stretch · robust parameters ·
more than market beta. `--trials` is the number of ideas you tried before this one. Only you know it, so be honest.

The test suite finds your strategy and checks it for look-ahead, broken weights, gaps in the data and a complete card.

## Plant the effect

`anyfund lab` runs a strategy in a synthetic market that contains its effect, and in one without any. If yours uses an effect that the market does not have yet, add it to
[synthetic.py](../src/anyfund/data/synthetic.py), multiplied by `strength`. This is the strongest evidence that the *code* does what the card says. It is no evidence about
real markets, and we do not claim that it is.

## What gets merged

A good card, passing tests, a credible reason to exist, and a stream that is not a copy of an existing one (correlation below about 0.9). A profitable backtest is **not**
required, and a poor result on real data is worth reporting. The engine has to recognise losing strategies too.
