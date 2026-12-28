# How it works

You give a return series, or a set of filings. You get a hypothesis about what the fund does, the evidence for it, and a clone that has to
prove it on months it has not seen. This page explains each step, the choice behind it, and what can go wrong.

```
returns ─► clean ─► search ─► question ─► trade forward ─► dossier ─► blueprint
           fees      which      placebo      clone, one      verdict    a recipe
           smoothing words?     stability    month late      + doubts   you can run
                        ▲
prices ─► strategies ───┘
          the vocabulary
```

## 1. The vocabulary

An explanation needs words. Published factor lists give you a few dozen that somebody else built, on their universe, usually without costs.
Here the words are the [strategies in the library](strategies.md), run on *your* market with *your* costs, plus passive baskets.
`build_vocabulary(market)` does that.

This choice has three consequences:

- **Every word can be traded.** "0.4 of time-series momentum" is a set of positions, so an explanation can be turned into a portfolio.
- **Every contributed strategy improves the engine.** Merge a new idea and the next investigation can recognise it.
- **Strategies may only have positive weights.** A fund rarely pays to run a known strategy backwards. Baskets can have either sign.

There is one word that nobody can trade: `shape:short_equity_put`, the payoff of selling insurance against equity falls. Funds that collect small
gains and suffer rare large losses look like it (Mitchell and Pulvino, 2001; Agarwal and Naik, 2004). It can explain, but it is never used in a clone.

If you have no prices, any table of factor returns works: `Vocabulary.from_returns(table)`.

## 2. Cleaning

**Fees.** A 20% performance fee cuts gains and not losses, which bends the return profile and hides exposure. If you know the terms, `Fees(0.02, 0.20)`
rebuilds the gross returns month by month, with a high-water mark that resets at year end. The inversion is exact under those terms.

**Smoothing.** Illiquid positions and slow marks make a month's result leak into the next two (Getmansky, Lo and Makarov, 2004). Volatility looks
lower and the Sharpe ratio higher than they are. We estimate the leak as a moving average, only when serial correlation is clearly present, and then
smooth *the explanations* in the same way. The usual alternative, inverting the fund's returns, amplifies noise.

**Red flags.** Six checks for patterns such as too few small losses (Bollen and Pool, 2009) or strong Decembers (Agarwal, Daniel and Naik, 2011).
A flag is a question for the manager. Honest funds raise some of them too.

## 3. The search

Forward selection adds the word that explains the most, and stops when the extended BIC (Chen and Chen, 2008) says that the next word is not worth it.
That criterion charges for the size of the vocabulary, so a library of 200 strategies has to clear a higher bar than one of 20. At most eight words.

Similar words compete. If a fund runs 9-month momentum and the library has 12-month momentum, the engine finds the second. The dossier therefore lists
**stand-ins**: words with a correlation above 0.7, which this much data cannot separate.

## 4. Two ways to doubt it

**Placebo.** Search enough ideas and something will fit. So the fund's months are scrambled in blocks 300 times, and the whole search runs again on each
scrambled version. If nonsense reaches the same R² more than 5% of the time, the verdict is *unexplained*, however good the story sounds.

**Stability.** The history is resampled 300 times, keeping fund and vocabulary together. The dossier reports how often each word, and its family, is
chosen again. A word at 45% whose family is at 100% means: this is trend following, but do not bet on which kind.

## 5. Did it change?

Two different questions:

- **An abrupt change.** The largest Chow statistic over all dates, with a critical value from a wild bootstrap, since picking the best date
  would otherwise look significant far too often. When a change is found, both halves are investigated separately.
- **A slow drift.** Exposures follow random walks in a Kalman filter. One number controls how fast they may move, and maximum likelihood may set it
  to zero. Stable funds come back as flat lines.

## 6. The clone

This is the step most replication work leaves out. The recipe is learned again every three months from the last five years, from returns that were
already published, and then held. January is traded on returns up to November, since December's number is not out yet. Trading costs are paid.

**Tracking R²** is the share of the fund's variance that the clone reproduced in those unseen months. It can be negative. The verdict follows from it:

| Verdict | Rule |
|---|---|
| Replicable | passes the placebo, tracking R² of at least 50% |
| Partly replicable | passes the placebo, 15% to 50% |
| Unstable | passes the placebo, below 15%. It fits the past only |
| Unexplained | does not pass the placebo |
| Too short | under 36 months, or not enough left to test the clone |

The thresholds are conventions. The numbers behind them are always printed.

**What the clone does not deliver** is `fund minus clone`, with a Newey-West t-statistic. It may be skill. It may also be luck, cheaper execution, or a
strategy that the library does not have. Returns alone cannot tell these apart, and the dossier says so.

## 7. From explanation to portfolio

`dossier.blueprint()` writes the recipe as a small TOML file. `anyfund run` backtests it, `anyfund capacity` shows how large it can get, and
`anyfund orders` lists the trades for your account size. The library stops there. It never connects to a broker.

## Holdings

If the fund files a 13F, `anyfund holdings` reads its habits from positions instead of returns:

- **Tilts.** What does it own, compared with the universe?
- **Habits.** What does it *buy and sell*? Each quarter's trades are regressed on traits known at the time, and the averages are tested (Fama and MacBeth, 1973).
  Tilts can be accidents of price moves. Trades are decisions.
- **Copycat.** What if you bought every filing on the day it became public?
- **Return gap.** The fund's return minus that of its disclosed book (Kacperczyk, Sialm and Zheng, 2008).

A 13F shows long US-listed positions, up to 45 days late. No shorts, cash, futures or foreign shares, and nothing that was bought and sold within the quarter.

## The backtester

- Weights decided at the close of day *t* are filled at the close of *t+1* and earn from *t+2*. `delay=0` exists, but you have to ask for it.
- Positions drift between decisions. Turnover is measured against drifted weights.
- Costs: half spread by asset class, square-root impact from your volume data, borrow on shorts, funding on leverage. Defaults are round numbers. Set your own.
- Each strategy is scaled to a volatility target using only the past, so that weights can be compared.
- The look-ahead audit removes the future, recomputes, and fails if any past weight changes. It runs on every strategy in the test suite.

It is a daily, close-to-close simulator. It does not model intraday trading, order books, margin calls, taxes, contract rolls or option chains.

## What this cannot do

- **See what leaves no trace.** Monthly returns cannot identify a high-frequency or market-making strategy. They look like unexplained skill.
- **Prove intent.** Two different processes can produce the same returns. A dossier is the simplest explanation in our vocabulary, not a confession.
- **Rescue bad data.** Fund databases suffer from backfill and survivorship bias. If your prices leave out delisted stocks, so does your vocabulary.
- **Promise profit.** A clone inherits the fund's future losses along with its past gains.

## References

Agarwal and Naik (2004), Risks and Portfolio Decisions Involving Hedge Funds · Agarwal, Daniel and Naik (2011), Do Hedge Funds Manage Their
Reported Returns? · Bailey and López de Prado (2014), The Deflated Sharpe Ratio · Bailey, Borwein, López de Prado and Zhu (2017), The Probability of
Backtest Overfitting · Bollen and Pool (2009), Do Hedge Fund Managers Misreport Returns? · Chen and Chen (2008), Extended Bayesian Information
Criteria · Fama and MacBeth (1973), Risk, Return, and Equilibrium · Frazzini, Kabiller and Pedersen (2018), Buffett's Alpha · Fung and Hsieh (2001,
2004), on trend followers and hedge fund benchmarks · Getmansky, Lo and Makarov (2004), Serial Correlation and Illiquidity in Hedge Fund Returns ·
Hansen (2005), A Test for Superior Predictive Ability · Hasanhodzic and Lo (2007), Can Hedge-Fund Returns Be Replicated? · Kacperczyk, Sialm and
Zheng (2008), Unobserved Actions of Mutual Funds · Ledoit and Wolf (2004), on covariance shrinkage · Mitchell and Pulvino (2001), Characteristics of
Risk and Return in Risk Arbitrage · Politis and Romano (1994), The Stationary Bootstrap · Sharpe (1992), Asset Allocation: Management Style and
Performance Measurement

Sources for each strategy are on [its card](strategies.md).
