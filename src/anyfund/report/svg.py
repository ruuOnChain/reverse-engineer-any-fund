"""Small SVG charts with no plotting dependency. Colours come from CSS variables, so a page can switch theme."""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd

LIGHT = {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e8e8e8", "s1": "#257de0", "s2": "#f47230",
         "s3": "#00b894", "rest": "#c9c9c9"}
DARK = {"surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#303030", "s1": "#338ced", "s2": "#e76624",
        "s3": "#00a888", "rest": "#555555"}


def css_vars(theme: dict[str, str]) -> str:
    return "".join(f"--{k}:{v};" for k, v in theme.items())


def ticks(lo: float, hi: float, n: int = 5) -> np.ndarray:
    if hi - lo < 1e-12:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return np.arange(np.ceil(lo / step - 1e-9), np.floor(hi / step + 1e-9) + 1) * step


def lines(data: pd.DataFrame, fmt: str = "{:.0%}", width: int = 760, height: int = 300, label: str = "",
          bands: float | None = None) -> str:
    """One to three series over time, named at their right end. Carries the data for a hover crosshair."""
    x0, x1, y0, y1 = 56, width - 118, 14, height - 28
    v = data.to_numpy(float)
    lo, hi = min(0.0, np.nanmin(v)), max(0.0, np.nanmax(v))
    pad = 0.05 * (hi - lo or 1)
    lo, hi = lo - (pad if lo < 0 else 0), hi + pad
    n = len(data)

    def px(i):
        return x0 + (x1 - x0) * i / max(n - 1, 1)

    def py(a):
        return y1 - (y1 - y0) * (a - lo) / (hi - lo)

    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label)}" '
           f'data-x0="{x0}" data-x1="{x1}" data-n="{n}">']
    for t in ticks(lo, hi):
        out.append(f'<line x1="{x0}" x2="{x1}" y1="{py(t):.1f}" y2="{py(t):.1f}" stroke="var(--grid)"/>'
                   f'<text x="{x0 - 8}" y="{py(t) + 4:.1f}" text-anchor="end" class="tick">{fmt.format(t + 0.0)}</text>')
    years = [str(p)[:4] for p in data.index]
    starts = [i for i in range(1, n) if years[i] != years[i - 1]]
    for i in starts[:: max(1, len(starts) // 7)]:
        out.append(f'<text x="{px(i):.1f}" y="{height - 8}" text-anchor="middle" class="tick">{years[i]}</text>')
    ends = np.array([py(v[-1, j]) for j in range(v.shape[1])])
    order, last = np.argsort(ends), -99.0
    spots = ends.copy()
    for j in order:
        spots[j] = max(ends[j], last + 16)
        last = spots[j]
    for j, name in enumerate(data.columns):
        d = "M" + "L".join(f"{px(i):.1f},{py(a):.1f}" for i, a in enumerate(v[:, j]) if np.isfinite(a))
        out.append(f'<path d="{d}" fill="none" stroke="var(--s{j + 1})" stroke-width="2" stroke-linejoin="round"/>')
        if abs(spots[j] - ends[j]) > 3:
            out.append(f'<path d="M{x1 + 3},{ends[j]:.1f}L{x1 + 10},{spots[j]:.1f}" stroke="var(--s{j + 1})" fill="none"/>')
        out.append(f'<circle cx="{x1}" cy="{ends[j]:.1f}" r="4" fill="var(--s{j + 1})" stroke="var(--surface)" '
                   f'stroke-width="2"/><text x="{x1 + 13}" y="{spots[j] + 4:.1f}" class="name">{escape(str(name))} '
                   f"{fmt.format(v[-1, j])}</text>")
    out.append(f'<line class="cross" y1="{y0}" y2="{y1}" stroke="var(--muted)" visibility="hidden"/>')
    tips = ["|".join([str(i), *[f"{c}: {fmt.format(a)}" for c, a in zip(data.columns, row)]])
            for i, row in zip(data.index, v)]
    out.append(f'<desc>{escape(chr(10).join(tips))}</desc></svg>')
    return "".join(out)


def bars(rows: list[tuple[str, float, str]], fmt: str = "{:.0%}", width: int = 760, left: int = 210, top: float | None = None,
         mark: dict[str, float] | None = None, mark_name: str = "", label: str = "") -> str:
    """Horizontal bars: (name, value, colour variable). ``mark`` draws a reference tick per row."""
    row, x1 = 32, width - 64
    height = row * len(rows) + 10 + (24 if mark else 0)
    hi = top or max([v for _, v, _ in rows] + [1e-9])
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label)}">']
    out.append(f'<line x1="{left}" x2="{left}" y1="4" y2="{row * len(rows) + 6}" stroke="var(--muted)"/>')
    for i, (name, v, colour) in enumerate(rows):
        y, w = 5 + i * row + 6, max(0.0, (x1 - left) * v / hi)
        r = min(4, w)
        out.append(f'<g><title>{escape(name)}: {fmt.format(v)}</title>'
                   f'<text x="{left - 10}" y="{y + 14}" text-anchor="end" class="name">{escape(name)}</text>'
                   f'<path d="M{left},{y}h{w - r:.1f}q{r},0 {r},{r}v{20 - 2 * r}q0,{r} {-r},{r}h{-(w - r):.1f}z" '
                   f'fill="var(--{colour})"/>')
        shift = 0.0
        if mark and name in mark:
            m = left + (x1 - left) * mark[name] / hi
            out.append(f'<line x1="{m:.1f}" x2="{m:.1f}" y1="{y - 3}" y2="{y + 23}" stroke="var(--ink)" stroke-width="2"/>')
            shift = 10 if 0 <= m - left - w < 44 else 0
            if shift:
                shift = m - left - w + 4
        out.append(f'<text x="{left + w + 8 + shift:.1f}" y="{y + 14}" class="name">{fmt.format(v)}</text></g>')
    if mark:
        y = height - 8
        out.append(f'<line x1="{left}" x2="{left}" y1="{y - 12}" y2="{y + 2}" stroke="var(--ink)" stroke-width="2"/>'
                   f'<text x="{left + 8}" y="{y}" class="tick">{escape(mark_name)}</text>')
    return "".join(out) + "</svg>"


def standalone(svg: str, title: str = "", subtitle: str = "") -> str:
    """A file that looks right on its own, for example in a README: fixed light colours and its own background."""
    head = svg.index(">") + 1
    box = svg[svg.index('viewBox="') + 9 :].split('"')[0].split()
    w, h = float(box[2]), float(box[3])
    lift = 62 if title else 12
    style = ("text{font:13px -apple-system,'Segoe UI',Helvetica,Arial,sans-serif;fill:#191919}"
             ".tick{fill:#666666;font-size:12px}.t{font-size:17px;font-weight:600}.s{fill:#666666}")
    body = svg[head:]
    if "<desc>" in body:
        body = body[: body.index("<desc>")] + "</svg>"
    for k, v in LIGHT.items():
        body = body.replace(f"var(--{k})", v)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w + 32:.0f} {h + lift + 16:.0f}" role="img" '
            f'aria-label="{escape(title)}"><style>{style}</style>'
            f'<rect width="100%" height="100%" rx="10" fill="{LIGHT["surface"]}"/>'
            f'<text x="20" y="30" class="t">{escape(title)}</text><text x="20" y="50" class="s">{escape(subtitle)}</text>'
            f'<g transform="translate(16,{lift})">{body[:-6]}</g></svg>\n')
