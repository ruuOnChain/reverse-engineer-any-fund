"""Reverse engineer any fund: returns or holdings in, a tested hypothesis and a runnable clone out."""
from ._version import __version__
from .backtest import Costs, backtest, capacity
from .data import (
    Market,
    holdings_panel,
    open_market,
    read_13f,
    read_factor_file,
    read_returns,
    register_source,
    synthetic_market,
)
from .fees import Fees
from .portfolio.fund import Blueprint, Sleeve
from .portfolio.orders import order_ticket
from .reverse import Dossier, Vocabulary, analyse_holdings, build_vocabulary, investigate, return_gap
from .strategies import get, library, strategy
from .validate import gauntlet, lab

__all__ = [
    "Blueprint", "Costs", "Dossier", "Fees", "Market", "Sleeve", "Vocabulary", "__version__", "analyse_holdings", "backtest",
    "build_vocabulary", "capacity", "gauntlet", "get", "holdings_panel", "investigate", "lab", "library", "open_market",
    "order_ticket", "read_13f", "read_factor_file", "read_returns", "register_source", "return_gap", "strategy",
    "synthetic_market",
]
