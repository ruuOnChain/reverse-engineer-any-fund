import pytest

from anyfund import build_vocabulary, synthetic_market


@pytest.fixture(scope="session")
def market():
    return synthetic_market(years=8, stocks=36, seed=5)


@pytest.fixture(scope="session")
def long_market():
    return synthetic_market(years=12, seed=2)


@pytest.fixture(scope="session")
def vocabulary(long_market):
    return build_vocabulary(long_market)
