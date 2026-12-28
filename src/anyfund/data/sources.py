"""Where data comes from. The library ships no vendor, no key and no network call.

A source is any object with ``load() -> Market``. Register it and every command accepts it by name.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd

from .market import KNOWN_FIELDS, Market


@runtime_checkable
class Source(Protocol):
    def load(self) -> Market: ...


_SOURCES: dict[str, Callable[..., Source]] = {}


def register_source(name: str):
    """Class or factory decorator. ``--source name:argument`` calls it with the argument."""

    def add(factory):
        _SOURCES[name] = factory
        return factory

    return add


def sources() -> list[str]:
    _load_plugins()
    return sorted(_SOURCES)


def open_market(spec: str | Market | Source = "synthetic") -> Market:
    """'synthetic', 'synthetic:seed=3,strength=0', 'folder:my_data', a Source or a Market."""
    if isinstance(spec, Market):
        return spec
    if not isinstance(spec, str):
        return spec.load()
    _load_plugins()
    name, _, arg = spec.partition(":")
    if name not in _SOURCES:
        raise KeyError(f"unknown source '{name}'. Available: {', '.join(sorted(_SOURCES))}")
    return (_SOURCES[name](arg) if arg else _SOURCES[name]()).load()


_plugins_loaded = False


def _load_plugins() -> None:
    """Installed packages can add sources through the 'anyfund.sources' entry point."""
    global _plugins_loaded
    if _plugins_loaded:
        return
    _plugins_loaded = True
    for ep in metadata.entry_points(group="anyfund.sources"):
        _SOURCES.setdefault(ep.name, ep.load())


def read_table(path: str | os.PathLike) -> pd.DataFrame:
    """A CSV or Parquet file whose first column is a date."""
    path = Path(path)
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path, index_col=0)
    frame.index = pd.to_datetime(frame.index)
    return frame.sort_index()


@register_source("folder")
class Folder:
    """A folder of plain files. Only two are required.

    prices.csv   date, then one column per asset
    assets.csv   asset, cls, and optionally sector and funded
    rf.csv       date, daily risk-free return (optional)
    <field>.csv  any other panel, shaped like prices (optional): volume.csv, carry.csv, book_to_price.csv ...
    """

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)

    def load(self) -> Market:
        if not self.path.is_dir():
            raise FileNotFoundError(f"{self.path} is not a folder")
        files = {f.stem: f for f in sorted(self.path.iterdir()) if f.suffix in (".csv", ".parquet")}
        missing = {"prices", "assets"} - set(files)
        if missing:
            raise FileNotFoundError(f"{self.path} needs {' and '.join(sorted(m + '.csv' for m in missing))}")
        assets = pd.read_csv(files.pop("assets"), index_col=0)
        prices = read_table(files.pop("prices"))
        rf = read_table(files.pop("rf")).iloc[:, 0] if "rf" in files else None
        fields = {k: read_table(v) for k, v in files.items() if k in KNOWN_FIELDS or _is_panel(v, prices)}
        return Market(prices, assets, fields, rf, name=self.path.name)


def _is_panel(path: Path, prices: pd.DataFrame) -> bool:
    if path.suffix == ".parquet":
        return True
    header = pd.read_csv(path, nrows=0).columns[1:]
    return len(header) > 0 and set(header) <= set(prices.columns)


def save_market(market: Market, path: str | os.PathLike) -> Path:
    """Write a market in the layout that ``folder:`` reads."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    market.prices.to_csv(path / "prices.csv", index_label="date")
    market.assets.to_csv(path / "assets.csv", index_label="asset")
    market.rf.rename("rf").to_csv(path / "rf.csv", index_label="date")
    for k, v in market.fields.items():
        v.to_csv(path / f"{k}.csv", index_label="date")
    return path


@register_source("synthetic")
class Synthetic:
    """'synthetic' or 'synthetic:seed=3,years=15,strength=0,end=2026-12-29'. Ends today unless told otherwise."""

    def __init__(self, arg: str = "", **kwargs):
        for pair in filter(None, arg.split(",")):
            key, _, value = pair.partition("=")
            key = key.strip()
            kwargs[key] = value.strip() if key == "end" else float(value) if "." in value else int(value)
        self.kwargs = kwargs

    def load(self) -> Market:
        from .synthetic import synthetic_market

        return synthetic_market(**self.kwargs)
