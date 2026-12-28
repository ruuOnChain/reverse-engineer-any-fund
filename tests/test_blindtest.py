"""A small exam. The floors are well below the published scores; falling through one means the engine got worse."""
import pytest

from anyfund.bench import TIERS, exam, scoreboard


@pytest.fixture(scope="module")
def board():
    import pandas as pd

    return scoreboard(pd.DataFrame(exam(seed=500, per_tier=5, end="2026-12-29")))


def test_every_tier_is_graded(board):
    assert list(board.index) == list(TIERS) and (board["funds"] == 5).all()


def test_floors(board):
    assert board.loc["textbook", "correct"] == 1 and board.loc["textbook", "clone tracking (median)"] > 0.95
    assert board.loc["realistic", "clone tracking (median)"] > 0.35
    assert board.loc[["unknown", "noise"], "correct"].min() >= 0.6
