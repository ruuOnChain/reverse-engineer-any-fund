"""The words an explanation may use.

Every strategy in the library is run on your market and becomes a return stream. Together with passive baskets these
streams are the vocabulary. A fund is then described as a sentence in it. This has two consequences. Each strategy
someone contributes makes every future investigation sharper. And a fund that uses a word we do not know should come
back as 'unexplained', which the blind test checks.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..backtest import Costs, backtest
from ..data.market import Market, compound
from ..portfolio.fund import basket
from ..strategies.base import Strategy, library

BETA_NAMES = {"stock": "equity beta", "equity": "equity beta", "bond": "bond beta", "commodity": "commodity beta",
              "fx": "currency beta", "crypto": "crypto beta"}


@dataclass(frozen=True)
class Vocabulary:
    """returns   periods x words, over cash and after trading costs
    family    word -> family
    signed    words that may only have a positive weight. A fund rarely pays to run a strategy backwards
    books     word -> daily weights, for words that can be traded. Empty if built from returns alone
    skipped   word -> why it could not be used on this market
    """

    returns: pd.DataFrame
    family: dict[str, str]
    signed: frozenset[str] = frozenset()
    books: dict[str, pd.DataFrame] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    synthetic_words: frozenset[str] = frozenset()

    @property
    def words(self) -> list[str]:
        return list(self.returns.columns)

    @property
    def tradable(self) -> list[str]:
        return [w for w in self.words if w not in self.synthetic_words]

    def only(self, words) -> Vocabulary:
        keep = [w for w in self.words if w in set(words)]
        return Vocabulary(self.returns[keep], {w: self.family[w] for w in keep}, self.signed & set(keep),
                          {w: b for w, b in self.books.items() if w in keep}, self.skipped,
                          self.synthetic_words & set(keep))

    def without(self, words) -> Vocabulary:
        return self.only(set(self.words) - set(words))

    def stand_ins(self, word: str, level: float = 0.7) -> list[str]:
        """Words so similar that data of this length cannot reliably tell them apart."""
        c = self.returns.corr()[word].drop(word)
        return list(c[c.abs() >= level].sort_values(key=np.abs, ascending=False).index)

    @staticmethod
    def from_returns(returns: pd.DataFrame, family: dict[str, str] | None = None, signed=()) -> Vocabulary:
        """Use factor returns you already have, for example a published factor file. They must be over cash."""
        return Vocabulary(returns.astype(float), {c: (family or {}).get(c, str(c)) for c in returns}, frozenset(signed))

    def join(self, other: Vocabulary) -> Vocabulary:
        """Both vocabularies, on the dates they share."""
        clash = set(self.words) & set(other.words)
        if clash:
            raise ValueError(f"both vocabularies define {sorted(clash)}")
        return Vocabulary(self.returns.join(other.returns, how="inner"), {**self.family, **other.family},
                          self.signed | other.signed, {**self.books, **other.books}, {**self.skipped, **other.skipped},
                          self.synthetic_words | other.synthetic_words)


def build_vocabulary(market: Market, strategies: list[Strategy] | None = None, costs: Costs | None = None,
                     freq: str = "M", tails: bool = True) -> Vocabulary:
    """Run the library on a market. This is the slow step, so build it once and reuse it for many funds."""
    streams, family, books, skipped = {}, {}, {}, {}
    signed = set()

    def add(word: str, kind: str, w: pd.DataFrame) -> None:
        run = backtest(w, market, costs, name=word)
        x = compound(run.excess, freq)
        start = run.live()
        streams[word] = x[x.index > start.to_period(freq)]
        family[word], books[word] = kind, w

    present = set(market.assets["cls"])
    for cls, kind in BETA_NAMES.items():
        if cls in present:
            add(f"basket:{cls}", kind, basket(market, cls))
    for s in strategies if strategies is not None else library().values():
        if reason := s.applies_to(market):
            skipped[s.name] = reason
            continue
        w = s.weights(market)
        if not w.abs().sum(axis=1).gt(0).any():
            skipped[s.name] = "never took a position (history too short?)"
            continue
        add(s.name, s.family, w)
        signed.add(s.name)

    invented = set()
    eq = streams.get("basket:equity", streams.get("basket:stock"))
    if tails and eq is not None:
        # Selling insurance against equity falls of more than 0.75 deviations. Not a price anyone quotes: a shape.
        cut = 0.75 * eq.std()
        streams["shape:short_equity_put"] = np.minimum(eq + cut, 0.0)
        family["shape:short_equity_put"] = "tail risk"
        invented.add("shape:short_equity_put")
    table = pd.DataFrame(streams)
    # A word that starts late would shorten the sample for all others, so it is dropped instead.
    late = [w for w in table if table[w].first_valid_index() > table.index[min(len(table) - 1, 24)]]
    for w in late:
        skipped[w] = "starts too late to be compared with the rest"
    table = table.drop(columns=late).dropna()
    keep = set(table)
    return Vocabulary(table, {w: f for w, f in family.items() if w in keep}, frozenset(signed & keep),
                      {w: b for w, b in books.items() if w in keep}, skipped, frozenset(invented & keep))
