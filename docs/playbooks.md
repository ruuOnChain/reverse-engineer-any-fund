# Playbooks: how each kind of fund gives itself away

Start here before you run anything. Knowing what a fund *could* be tells you which data to collect and which answer to distrust.
"Signature" is what tends to show up in returns. Each has exceptions.

| Type | Signature in returns | Start from |
|---|---|---|
| [Managed futures](#managed-futures) | Positive skew, gains in long equity declines, many small losses | `managed_futures` |
| [Long/short equity](#longshort-equity) | Equity beta of 0.3 to 0.7, plus style tilts | `long_biased_equity`, holdings |
| [Equity market neutral](#equity-market-neutral) | Near-zero beta, low volatility, sudden losses shared with rivals | `equity_market_neutral` |
| [Statistical arbitrage](#statistical-arbitrage) | High Sharpe, small capacity, thrives in volatile markets | `statistical_arbitrage` |
| [Global macro](#global-macro) | Changing exposures across asset classes | `global_macro` |
| [Risk parity](#risk-parity) | Bond and commodity beta together, suffers when all fall | `risk_parity` |
| [Volatility selling](#volatility-selling-and-disguised-insurance) | Smooth gains, rare crashes, negative skew | `volatility_seller` |
| [Event driven](#event-driven-and-credit) | Smoothed returns, insurance-like losses in crises | tail word, smoothing |
| [Multi-strategy](#multi-strategy) | Low volatility, little of everything, hard to explain | `multi_strategy` |

## Managed futures

**What they do.** Follow trends in 50 to 200 futures markets, sized by volatility. Many add carry and shorter-term signals.
**Data to collect.** Continuous futures or liquid proxies in all four classes. Four equity indices alone will not do.
**What to look at.** Which speed: compare weights on `time_series_momentum`, `channel_breakout` and `ewma_crossover`. They are close relatives, so trust the family
and not the word.
**What fools you.** A slow trend follower that is long bonds for a decade looks like a bond fund. Check whether exposure flips sign in the clone chart.

## Long/short equity

**What they do.** Pick stocks, usually net long. Much of the return is market and style.
**Data to collect.** A stock universe with sectors and, if possible, book-to-price and profitability. 13F filings if the fund files them.
**What to look at.** `anyfund holdings`. Trades reveal more than positions. Compare the return gap: the short book and trading live there.
**What fools you.** Concentration. With 10 positions, most variance is specific to companies, and a verdict of *partly replicable* is the correct one.

## Equity market neutral

**What they do.** Hold hundreds of longs and shorts on slow factors such as value, quality and momentum, with market and sector risk removed.
**Data to collect.** A broad universe, point-in-time fundamentals and delisted stocks. Survivorship bias hits this type hardest.
**What to look at.** Do several style words appear with similar weights? Are the losses clustered in days when similar funds lose too?
**What fools you.** `residual_momentum` and `stock_momentum` are near twins. So are many definitions of value.

## Statistical arbitrage

**What they do.** Provide liquidity in stocks for days. Thousands of small bets, heavy turnover.
**Data to collect.** Daily prices and volume for a few hundred liquid stocks, and *your own* cost estimates.
**What to look at.** `anyfund capacity`. A fund that is much larger than the curve allows is doing something else, or something faster.
**What fools you.** Costs. The clone pays yours, the fund pays its own, and the difference looks like alpha.

## Global macro

**What they do.** Systematic funds mix trend, carry and value across asset classes. Discretionary funds take a few large views.
**Data to collect.** All asset classes, plus a carry panel: roll yields, rate differentials, bond carry.
**What to look at.** The break and drift findings. For discretionary funds the recipe keeps changing, and *unstable* is an honest verdict.
**What fools you.** A single trade can dominate a decade of returns. Remove the best three months and investigate again.

## Risk parity

**What they do.** Balance risk across stocks, bonds and commodities, with leverage on bonds.
**Data to collect.** One liquid index per asset class is enough.
**What to look at.** This is the type for which the clone works best. If it tracks at 80%, compare the fee with the cost of doing it yourself.
**What fools you.** An overlay of trend following that only acts in crises.

## Volatility selling and disguised insurance

**What they do.** Sell options or volatility futures, or run a strategy that behaves as if they did.
**Data to collect.** A volatility future or an index that tracks one, with its carry.
**What to look at.** A negative *curvature t* under behaviour, weight on `shape:short_equity_put` or `short_volatility`, and a high Sharpe ratio with negative skew.
**What fools you.** A calm sample. Without a crisis in the history, the insurance has never been claimed, and nothing here can show you the size of the bill.

## Event driven and credit

**What they do.** Merger arbitrage, distressed debt, credit. Often illiquid.
**Data to collect.** Equity indices, credit and small-cap baskets if you have them. The library has no merger or credit strategy yet:
[contributions wanted](../CONTRIBUTING.md#most-wanted).
**What to look at.** The smoothing estimate comes first. If only 60% of a month shows up on time, the true volatility is about half as high again as reported.
**What fools you.** Smoothed returns look like skill. Reported Sharpe ratios of illiquid funds should not be compared with those of futures funds.

## Multi-strategy

**What they do.** Dozens of independent teams under strict risk limits, one netted book, costs passed on to investors.
**Data to collect.** Everything above.
**What to look at.** How much remains unexplained. A true multi-manager platform spreads risk so widely that every known ingredient is small.
**What fools you.** `anyfund demo multi_strategy` explains most of a synthetic nine-sleeve fund. A real platform runs far more sleeves, most of which are not in any library.

## What will not work

**High-frequency trading and market making.** Positions last seconds, and capacity is tiny. Monthly returns show a steep line and nothing else. Expect *unexplained*, and
treat any other answer with suspicion.

**Venture, private equity, real estate.** Returns are appraisals. You would be reverse engineering the appraiser.

## A working order

1. Decide which types are possible from public documents. Write it down *before* you run the engine.
2. Collect prices for that type and at least two rivals. A vocabulary with only trend words will find a trend follower everywhere.
3. `anyfund investigate`, with fees if you know them.
4. Read the doubts before the ingredients: placebo, stand-ins, smoothing, flags.
5. Look at the clone's unseen months. If it fails there, the story is over.
6. Write it up as a [case file](../cases/README.md), including what you expected in step 1.
