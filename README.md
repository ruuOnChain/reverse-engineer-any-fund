<div align="center">

# Reverse Engineer Any Fund

### Give it a fund's monthly returns. Get back what the fund probably does, how sure we are, and a clone you can run.

Every explanation has to beat a placebo, survive resampling, and then trade forward on months it has never seen.<br>
If the evidence is not there, the answer is "I don't know".

[![CI](https://github.com/ruuOnChain/reverse-engineer-any-fund/actions/workflows/ci.yml/badge.svg)](https://github.com/ruuOnChain/reverse-engineer-any-fund/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11+-14161A?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-14161A)](LICENSE)
[![API keys](https://img.shields.io/badge/API_keys-none-257DE0)](docs/bring-your-data.md)
[![Follow on X](https://img.shields.io/badge/follow-@RuuOnChain-14161A?logo=x&logoColor=white)](https://x.com/RuuOnChain)

**[How it works](docs/how-it-works.md)** · **[Blind test](docs/blind-test.md)** · **[Fund playbooks](docs/playbooks.md)** · **[Strategies](docs/strategies.md)** · **[Bring your data](docs/bring-your-data.md)** · **[Contribute](CONTRIBUTING.md)**

</div>

## See it work

```bash
git clone https://github.com/ruuOnChain/reverse-engineer-any-fund.git && cd reverse-engineer-any-fund
pip install -e .
anyfund demo multi_strategy --html report.html
```

This builds a made-up fund with nine hidden strategies, passes only its monthly net returns to the engine, and compares the answer with the truth. No data and no keys needed.

![The top of a dossier: verdict, key figures and the ingredients that explain the fund](docs/assets/dossier.png)

The clone then has to trade forward, on months that it has not seen:

![A fund and its clone, growth over cash](docs/assets/clone.svg)

<details>
<summary><b>The same dossier as text, with the truth at the end</b></summary>

<!-- demo -->
```text
==============================================================================
  Multi-strategy   2016-08 to 2026-12   REPLICABLE
==============================================================================
  over cash: 16.3% a year, vol 6.7%, Sharpe 2.41 (t=7.0), worst drawdown -7%

  - A clone built only from past data reproduces most of this fund's monthly
    swings.
  - Known ingredients explain 90% of the monthly variance. Scrambled returns
    reach 7% or more only 5% of the time (p=0.003).
  - time_series_momentum: weight +0.25 (t=10.0), 17% of the variance. Chosen
    in 75% of resampled histories, its family in 94%. Hard to tell apart
    from channel_breakout, ewma_crossover.
  - value: weight +0.21 (t=12.5), 16% of the variance. Chosen in 99% of
    resampled histories, its family in 99%.
  - carry_ranked: weight +0.21 (t=13.3), 13% of the variance. Chosen in 82%
    of resampled histories, its family in 97%. Hard to tell apart from
    carry_directional.
  - pca_residuals: weight +0.20 (t=11.1), 13% of the variance. Chosen in 99%
    of resampled histories, its family in 100%.
  - stock_momentum: weight +0.20 (t=10.2), 11% of the variance. Chosen in
    71% of resampled histories, its family in 78%. Hard to tell apart from
    residual_momentum.
  - quality: weight +0.22 (t=9.2), 9% of the variance. Chosen in 95% of
    resampled histories, its family in 95%.
  - earnings_drift: weight +0.22 (t=8.0), 7% of the variance. Chosen in 87%
    of resampled histories, its family in 87%.
  - pairs_trading: weight +0.21 (t=11.2), 5% of the variance. Chosen in 90%
    of resampled histories, its family in 100%.
  - Exposures drift (p=0.048). The largest move is earnings_drift, +0.20 to
    +0.27.
  - Out of sample (7.3 years) the clone reproduces 79% of the variance,
    correlation 0.91.
  - The fund beat its clone by 5.8% a year (t=3.9). That part is skill,
    luck, cheaper trading, or an ingredient we do not know.

  The truth: time_series_momentum, carry_ranked, value, quality, stock_momentum, pca_residuals, pairs_trading, earnings_drift, short_volatility
```
<!-- /demo -->

Synthetic markets run up to today, so your numbers will differ a little from this saved run.

</details>

## We grade ourselves

Anyone can claim to have reverse engineered a famous fund, because the fund will never confirm or deny it. So we test the engine on funds whose recipe is known and hidden,
including funds that *cannot* be solved.

<!-- scoreboard -->
960 funds, in markets that were never used to tune the engine:

| The hidden fund | The engine should | It does |
|---|---|--:|
| Library strategies, no noise, fees known | find a clone, and name at least half of its strategy families | **100%** |
| Different parameters, 30% noise, hidden 2 and 20 fees | find a clone, and name at least half of its strategy families | **94%** |
| The same, and the manager smooths the returns | find a clone, and name at least half of its strategy families | **89%** |
| Changes to another recipe halfway | date the change to within a year | **74%** |
| Uses a strategy that the engine has never seen | not claim a clone | **98%** |
| Pure luck with a good Sharpe ratio | not claim a clone | **100%** |

Margin of error: up to ±7 points.
<!-- /scoreboard -->

[All results, including the mistakes](docs/blind-test.md). The mock funds and their market are synthetic, so expect lower scores on real funds.

## Try it on a real fund

You bring the data. Fund returns come from a fact sheet, and prices from wherever you already get them.

```bash
anyfund investigate fund.csv --source folder:my_data --fees 2,20 --html dossier.html --blueprint clone.toml
anyfund run clone.toml --source folder:my_data        # backtest the recipe
anyfund capacity clone.toml --source folder:my_data   # how much money can it hold?
anyfund orders clone.toml --source folder:my_data --capital 1000000
```

No prices? A plain factor file is enough: `anyfund investigate fund.csv --factors factors.csv`.
Does the fund file a 13F? `anyfund holdings filings/ --tickers map.csv` reads what the manager tends to buy and sell.

From Python:

```python
from anyfund import investigate, open_market, read_returns

dossier = investigate(read_returns("fund.csv"), open_market("folder:my_data"))
print(dossier)                      # verdict, ingredients, doubts
dossier.clone.tracking_r2           # share of variance reproduced in unseen months
dossier.positions(market)           # what the clone would hold today
```

## The idea

The library contains 21 strategies that funds actually use. Each one runs on *your* market with *your* costs and becomes a return stream. Together they are a **vocabulary**, and the engine
looks for the shortest sentence that describes the fund.

```mermaid
flowchart LR
    P[Your prices] --> S[21 strategies] --> V[Vocabulary]
    F[Fund returns] --> C[Undo fees,<br>measure smoothing] --> E[Search]
    V --> E
    E --> D{Better than<br>a placebo?}
    D -- no --> U[Unexplained]
    D -- yes --> W[Clone trades<br>unseen months]
    W --> O[Dossier] --> B[Blueprint<br>you can run]
```

So an explanation is always something you can trade. And **each strategy somebody contributes lets everyone recognise one more kind of fund.**

| Step | Question | Method |
|---|---|---|
| Clean | Can the returns be believed? | fee inversion, smoothing estimate, six red flags |
| Search | Which ingredients, and how much of each? | forward selection that charges for vocabulary size |
| Placebo | Would scrambled returns fit as well? | the whole search, repeated 300 times on nonsense |
| Stability | Would another history give the same answer? | block bootstrap, for each strategy and family |
| Change | Is it still the same fund? | structural break test, Kalman exposures |
| Clone | Does it work on months it has not seen? | walk-forward, one month reporting lag, after costs |

## What is inside

- **Investigation engine** with a verdict, evidence and doubts, as text, JSON or a one-file HTML dossier.
- **[21 strategies in 12 families](docs/strategies.md):** trend, momentum, value, quality, low risk, reversal, pairs and statistical arbitrage, carry, volatility, events, allocation and
  seasonality. Every card says who pays you and when it fails.
- **[8 fund blueprints](src/anyfund/blueprints):** managed futures, market neutral, statistical arbitrage, global macro, risk parity, multi-strategy and more. Small TOML files that you can edit and share.
- **[Playbooks](docs/playbooks.md):** how each type of fund gives itself away, what to collect, and what will fool you.
- **13F reader:** tilts, trading habits, a copycat portfolio that waits for publication, and the return gap.
- **Backtester** with delayed fills, drifting positions, spread, market impact, borrow, funding, capacity curves and fees with a high-water mark.
- **Validation:** eight gates, look-ahead audit, deflated Sharpe ratio, probability of overfitting, test for superior predictive ability, purged cross-validation.

## Truly open

The package makes no network calls, asks for no keys and names no vendor. [A test](tests/test_data.py) fails if anyone changes that. Data sources and strategies plug in from the outside:

```python
@register_source("mine")
class Mine:
    def load(self) -> Market:
        return Market(prices, assets, fields={"volume": volume})
```

It never sends an order either. It writes a list, and you decide.

## Will I make money with this?

Nobody can promise that, and you should close any repository that does. What we know:

- **The code does what the cards say.** In synthetic markets, the strategies earn when their effect is planted and not when it is removed. [See the lab results](docs/strategies.md).
- **We have not tested them on real prices in this repository,** because we ship no data. `anyfund test <strategy> --source folder:my_data` runs eight gates on yours.
- Published effects tend to shrink after publication (McLean and Pontiff, 2016), and costs decide the rest.
- A clone copies the fund's risks as well as its returns.

## Help us build it

The fastest way to improve this project is to **[fool the engine](CONTRIBUTING.md#fool-the-engine)**: build a fund that gets a confident wrong answer, and send it in. You can also
[add a strategy](docs/write-a-strategy.md), or publish the first [case file](cases/README.md) on a real fund.

Questions, results or a fund you want explained? Open an issue, or find me on X: **[@RuuOnChain](https://x.com/RuuOnChain)**.

Looking for more strategies? See the sister project [101 Quant Strategies](https://github.com/ruuOnChain/101-Quant-Strategies).

## Disclaimer

**For education and research only. This is not financial advice.** I am not a licensed financial advisor, and nothing here is a recommendation to buy or sell.

A dossier is a statistical hypothesis based on returns or public filings. It is not a statement of fact about any fund or manager, and this project is not affiliated with any fund. Backtests and
simulations are not live results. Trading can cost you everything you invest, and leverage, short selling and volatility strategies can cost you more. Your decisions are your own.

[MIT License](LICENSE) · Created by [RuuOnChain](https://x.com/RuuOnChain)
