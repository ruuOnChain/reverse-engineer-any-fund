"""The generated pages must come out the same on every machine, or the check in CI means nothing."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

BUILD = Path(__file__).parent.parent / "docs" / "build.py"


@pytest.fixture(scope="module")
def build():
    spec = importlib.util.spec_from_file_location("docs_build", BUILD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pages_do_not_depend_on_row_order(build, tmp_path, monkeypatch):
    """pandas versions group rows in different orders. Shuffling the results stands in for that."""
    before = build.pages()
    for name in ("blindtest.csv", "lab.csv"):
        table = pd.read_csv(build.RESULTS / name)
        table.sample(frac=1, random_state=3).to_csv(tmp_path / name, index=False)
    for name in ("example_clone.csv", "example.txt", "switcher_dates.csv"):
        (tmp_path / name).write_bytes((build.RESULTS / name).read_bytes())
    monkeypatch.setattr(build, "RESULTS", tmp_path)
    after = build.pages()
    changed = [p.name for p in before if before[p] != after[p]]
    assert changed == []


def test_committed_pages_are_current(build):
    stale = [p.name for p, text in build.pages().items() if p.read_text(encoding="utf-8") != text]
    assert stale == [], "run: python docs/build.py"
