"""Read what funds publish: return tables, factor files and 13F holdings. All from local files."""
from __future__ import annotations

import io
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


def read_returns(path: str | os.PathLike | io.StringIO, percent: bool | None = None) -> pd.Series:
    """Fund returns as a monthly (or finer) series.

    Two layouts are understood:

    * long: a date column and a return column
    * tear sheet: a year column followed by Jan .. Dec, as printed in fund letters

    Values such as ``1.25%`` are percentages. Bare numbers are read as fractions unless ``percent=True``. If bare
    numbers look like percentages the function refuses to guess and asks you to say which.
    """
    raw = pd.read_csv(path, dtype=str, comment="#", skip_blank_lines=True)
    names = [str(c).strip().lower()[:3] for c in raw.columns]
    if sum(n in _MONTHS for n in names) >= 12:
        rows = {}
        for _, row in raw.iterrows():
            year = int(float(row.iloc[0]))
            for n, value in zip(names[1:], row.iloc[1:]):
                if n in _MONTHS and isinstance(value, str) and value.strip():
                    rows[pd.Period(year=year, month=_MONTHS[n], freq="M")] = value
        text = pd.Series(rows, dtype=object).sort_index()
    else:
        if raw.shape[1] < 2:
            raise ValueError("expected a date column and a return column")
        text = pd.Series(raw.iloc[:, 1].to_numpy(), index=pd.to_datetime(raw.iloc[:, 0])).sort_index()
        text = text.dropna()
    text = text.astype(str).str.strip().str.replace("\u2212", "-", regex=False)
    signed = text.str.contains("%", regex=False)
    # Accountants write negative numbers in brackets.
    plain = text.str.replace("%", "", regex=False).str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    value = pd.to_numeric(plain, errors="raise")
    if signed.any() and not signed.all():
        raise ValueError("some values have a % sign and some do not; make the file consistent")
    if percent is None:
        percent = bool(signed.all())
        if not percent and value.abs().median() > 0.2:
            raise ValueError("these numbers look like percentages; pass percent=True (or percent=False if they are not)")
    out = value / 100 if percent else value
    if (out <= -1).any():
        raise ValueError("a return of -100% or worse is not a return series")
    if out.index.has_duplicates:
        raise ValueError("duplicate dates in the return file")
    return out.astype(float).rename("fund")


def read_factor_file(path: str | os.PathLike) -> pd.DataFrame:
    """A factor file in the layout used by the Kenneth French data library, monthly or daily, as fractions.

    Download the file yourself; only the first table is read. Missing codes (-99.99, -999) become NaN.
    """
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    row = re.compile(r"^\s*(\d{6}|\d{8})\s*,")
    start = next((i for i, line in enumerate(lines) if row.match(line)), None)
    if start is None:
        raise ValueError("no data rows of the form YYYYMM, ... found")
    header = next(lines[i] for i in range(start - 1, -1, -1) if "," in lines[i])
    body = []
    width = len(row.match(lines[start]).group(1))
    for line in lines[start:]:
        found = row.match(line)
        if not found or len(found.group(1)) != width:
            break
        body.append(line)
    frame = pd.read_csv(io.StringIO("\n".join([header, *body])), index_col=0)
    frame.columns = [c.strip() for c in frame.columns]
    stamps = frame.index.astype(str)
    frame.index = pd.PeriodIndex(stamps, freq="M") if width == 6 else pd.to_datetime(stamps, format="%Y%m%d")
    frame = frame.astype(float)
    return frame.mask(frame.isin([-99.99, -999.0, -999.99])) / 100


def read_13f(path: str | os.PathLike) -> pd.DataFrame:
    """The information table of a US SEC Form 13F-HR, as an XML file you saved.

    Returns one row per CUSIP and put/call flag with ``name, cusip, put_call, value, shares``. Values are returned as
    filed. Filings before January 2023 report thousands of dollars, later ones report dollars.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError("refusing an XML file with a DTD; genuine information tables have none")
    root = ET.fromstring(text.lstrip("\ufeff \n\r\t"))
    rows = []
    for node in root.iter():
        if _tag(node) != "infoTable":
            continue
        flat = {_tag(x): (x.text or "").strip() for x in node.iter()}
        rows.append(
            {
                "name": flat.get("nameOfIssuer", ""),
                "cusip": flat.get("cusip", "").upper(),
                "put_call": flat.get("putCall", "").lower(),
                "value": float(flat.get("value", "nan").replace(",", "")),
                "shares": float(flat.get("sshPrnamt", "nan").replace(",", "")),
            }
        )
    if not rows:
        raise ValueError("no infoTable entries found; is this the information table and not the cover page?")
    frame = pd.DataFrame(rows)
    return (
        frame.groupby(["cusip", "put_call"], as_index=False)
        .agg(name=("name", "first"), value=("value", "sum"), shares=("shares", "sum"))
        .sort_values("value", ascending=False, ignore_index=True)[["name", "cusip", "put_call", "value", "shares"]]
    )


def _tag(node: ET.Element) -> str:
    return node.tag.rsplit("}", 1)[-1] if isinstance(node.tag, str) else ""


def holdings_panel(filings: dict, tickers: dict[str, str] | None = None) -> pd.DataFrame:
    """Several filings into one weights panel: {report_date: read_13f(...)} -> dates x assets, rows sum to 1.

    Options are dropped, because a 13F reports the value of the underlying and not of the option.
    ``tickers`` maps CUSIPs to the asset names in your market; CUSIPs that are not in it keep their code.
    """
    rows = {}
    for date, table in filings.items():
        stock = table[table["put_call"] == ""] if "put_call" in table else table
        key = stock["cusip"].map(lambda c: (tickers or {}).get(c, c))
        rows[pd.Timestamp(date)] = stock.groupby(key.to_numpy())["value"].sum()
    panel = pd.DataFrame(rows).T.sort_index().fillna(0.0)
    total = panel.sum(axis=1)
    if (total <= 0).any():
        raise ValueError("a filing has no stock positions")
    return panel.div(total, axis=0).replace(-np.inf, np.nan)
