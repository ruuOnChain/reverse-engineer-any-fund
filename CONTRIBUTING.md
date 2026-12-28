# Contributing

The engine explains funds with the strategies it knows, so **every strategy that is added makes every investigation better**. You do not need to be a professional. You need an
idea that you can state clearly, and a willingness to publish the result when it is bad.

```bash
git clone https://github.com/ruuOnChain/reverse-engineer-any-fund.git && cd reverse-engineer-any-fund
pip install -e ".[dev]"
pytest -n auto
```

## Five ways to help

| | Time | Start |
|---|---|---|
| **Fool the engine** | an hour | [below](#fool-the-engine) |
| **Write a case file** about a real fund | an evening | [cases/README.md](cases/README.md) |
| **Add a strategy** | an evening | [docs/write-a-strategy.md](docs/write-a-strategy.md) |
| **Report results on real data** | minutes | run `anyfund test <strategy> --source ...` and open an issue with the output |
| **Improve the engine** | a weekend | [below](#improve-the-engine) |

## Fool the engine

Build a fund whose recipe you know, and make the engine give a wrong and confident answer. Send it as an issue. Good ones become a new tier or a new case in the
[blind test](docs/blind-test.md), with your name on it. This is the most useful thing that you can do here, because it is the only way to find out what we do not know.

Ideas: a fund that triples its size and has to slow down. Two managers whose trades cancel. A stop-loss that hides the strategy after a bad year. A hedge that is only on in
summer. A strategy that copies another one with a two-month delay.

## Improve the engine

Run the blind test before and after, on the same seeds:

```bash
anyfund blindtest --seeds 12 --workers 6
```

Seeds 0 to 31 are for development. Seeds from 100 on produce the published table. Do not tune on them, or the table stops meaning anything. If your change is accepted, a maintainer
repeats the published run.

Open problems, roughly in order of value:

1. **Switchers.** Recipe changes are dated well, but the clone needs years to recover. Can it react to a detected change?
2. **Small sleeves.** Ingredients under 15% of risk are often missed.
3. **Daily returns.** Many public funds report daily. The engine compounds to months and throws information away.
4. **Returns and holdings together.** Today these are two separate reports. A 13F should inform the search.
5. **Peer groups.** Twenty similar funds investigated at once should teach more than twenty investigated alone.

## Most wanted

Strategies that real funds run and the library cannot recognise yet: merger arbitrage · credit and capital-structure trades · convertible arbitrage · index rebalancing · yield-curve
relative value · commodity calendar spreads · dispersion · tail hedging · crypto basis and funding · cross-asset value.

## Rules of the house

- **No vendors, no keys, no network calls.** Data and brokers belong to the user. Adapters live in your own package and plug in through [entry points](docs/bring-your-data.md#2-a-source-of-your-own).
- **No promises.** Never describe a strategy as profitable. Say what it earned, where, when and after which costs.
- **No accusations.** Real funds and real people are described, never judged.
- **Original code.** Ideas come from papers and are credited. Code is written for this repository, or comes under a compatible license that you name.
- **Three dependencies:** numpy, pandas, scipy. A fourth one needs a very good reason.
- **Explain numbers.** If a threshold is a convention, the comment says so.

Questions are welcome as issues. Everyone here follows the [code of conduct](CODE_OF_CONDUCT.md).
