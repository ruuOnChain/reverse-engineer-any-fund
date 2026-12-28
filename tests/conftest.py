import pytest

from anyfund import build_vocabulary, synthetic_market

END = "2026-12-29"  # the default is today, and a test must not depend on the day it runs


@pytest.fixture(scope="session")
def market():
    return synthetic_market(years=8, stocks=36, seed=5, end=END)


@pytest.fixture(scope="session")
def long_market():
    return synthetic_market(years=12, seed=2, end=END)


@pytest.fixture(scope="session")
def vocabulary(long_market):
    return build_vocabulary(long_market)
