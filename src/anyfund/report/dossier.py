"""The dossier as one HTML file. No server, no script from elsewhere, nothing to install."""
from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

import pandas as pd

from .svg import DARK, LIGHT, bars, css_vars, lines

if TYPE_CHECKING:
    from ..reverse.investigate import Dossier

STYLE = f"""
:root{{{css_vars(LIGHT)}color-scheme:light}}
@media (prefers-color-scheme:dark){{:root{{{css_vars(DARK)}color-scheme:dark}}}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--surface);color:var(--ink);font:15px/1.55 -apple-system,"Segoe UI",Helvetica,Arial,sans-serif}}
main{{max-width:860px;margin:0 auto;padding:40px 20px 72px}}
h1{{font-size:28px;line-height:1.2;margin:0 0 4px}} h2{{font-size:18px;margin:40px 0 4px}}
p{{margin:4px 0 14px;max-width:70ch}} .muted{{color:var(--muted)}}
.verdict{{font-size:19px;margin:18px 0 0;max-width:60ch}} .verdict b{{display:block;font-size:14px}}
dl{{display:flex;flex-wrap:wrap;gap:16px 34px;margin:22px 0 0}} dt{{color:var(--muted);font-size:13px}}
dd{{margin:0;font-size:22px;font-weight:600}}
svg.chart{{width:100%;height:auto;display:block;overflow:visible}} svg text{{font-size:13px;fill:var(--ink)}}
svg .tick{{fill:var(--muted);font-size:12px}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:14px}}
th{{text-align:right;color:var(--muted);font-weight:500}} 
td{{text-align:right;font-variant-numeric:tabular-nums}} th,td{{padding:7px 10px;border-bottom:1px solid var(--grid)}}
:is(th,td):is(:first-child,.l){{text-align:left}}
li{{margin:5px 0;max-width:75ch}}
#tip{{position:fixed;pointer-events:none;background:var(--ink);color:var(--surface);padding:6px 10px;border-radius:6px;
font-size:13px;white-space:pre;display:none;z-index:9}}
"""
SCRIPT = """
const tip=document.getElementById('tip');
document.querySelectorAll('svg.chart[data-n]').forEach(s=>{
 const rows=s.querySelector('desc').textContent.split('\\n'),c=s.querySelector('.cross');
 const a=+s.dataset.x0,b=+s.dataset.x1,n=+s.dataset.n;
 s.addEventListener('pointermove',e=>{const r=s.getBoundingClientRect(),x=(e.clientX-r.left)*s.viewBox.baseVal.width/r.width;
  const i=Math.max(0,Math.min(n-1,Math.round((x-a)/(b-a)*(n-1)))),p=a+(b-a)*i/(n-1);
  c.setAttribute('x1',p);c.setAttribute('x2',p);c.setAttribute('visibility','visible');
  tip.textContent=rows[i].split('|').join('\\n');tip.style.display='block';
  const w=tip.offsetWidth;tip.style.left=Math.min(e.clientX+14,innerWidth-w-8)+'px';tip.style.top=(e.clientY+14)+'px'});
 s.addEventListener('pointerleave',()=>{c.setAttribute('visibility','hidden');tip.style.display='none'})});
"""


def render(d: Dossier) -> str:
    t, r, c = d.track, d.recipe, d.clone
    tiles = [("Return over cash", f"{t.annual_return:.1%}"), ("Volatility", f"{t.annual_vol:.1%}"),
             ("Sharpe ratio", f"{t.sharpe:.2f}"), ("Worst drawdown", f"{t.max_drawdown:.0%}")]
    if r:
        tiles.append(("Variance explained", f"{r.r2:.0%}"))
    if c:
        tiles.append(("Clone tracks, unseen months", f"{max(c.tracking_r2, 0):.0%}"))
    parts = [
        f"<h1>{escape(d.name)}</h1><p class='muted'>{d.reported.index[0]} to {d.reported.index[-1]}, "
        f"{len(d.reported)} periods</p>",
        f"<p class='verdict'><b>{escape(d.verdict.capitalize())}</b>{escape(d.findings[0])}</p>",
        "<dl>" + "".join(f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>" for k, v in tiles) + "</dl>",
    ]
    if r and r.ingredients:
        note = (f"Scrambled returns reach {r.placebo_r2:.0%} in total one time in twenty." if r.placebo_r2 >= 0.005 else
                "In scrambled returns the same search almost always finds nothing.")
        if r.placebo_p > 0.05:
            note = f"Not solid: scrambled returns do as well {r.placebo_p:.0%} of the time."
        parts.append("<h2>What explains the swings</h2>")
        parts.append(f"<p class='muted'>Share of monthly variance. {note}</p>")
        rows = [(i.word, max(i.risk_share, 0.0), "s1") for i in r.ingredients]
        rows.append(("unexplained", max(1 - r.r2, 0.0), "rest"))
        parts.append(bars(rows, label="Share of variance by ingredient"))
        parts.append(_table(
            ["Ingredient", "Family", "Weight", "t", "Return a year", "Chosen again", "Easily confused with"],
            [[i.word, i.family, f"{i.weight:+.2f}", f"{i.t:.1f}", f"{i.annual_return:.1%}", f"{i.seen_in:.0%}",
              ", ".join(i.stand_ins[:2]) or "nothing"] for i in r.ingredients]
            + [["not explained by any ingredient", "", "", f"{r.alpha_t:.1f}", f"{r.alpha:.1%}", "", ""]]))
    if c:
        both = pd.DataFrame({"fund": c.target, "clone": c.returns})
        parts.append("<h2>The clone, trading forward</h2><p class='muted'>Growth over cash. The clone uses only returns "
                     "published before each month, and pays trading costs.</p>")
        parts.append(lines((1 + both).cumprod() - 1, label="Cumulative return over cash, fund and clone"))
        used = c.weights.abs().mean().sort_values(ascending=False)
        used = [w for w in used.index[:3] if used[w] > 0.01]
        if used:
            parts.append("<h2>What the clone held</h2><p class='muted'>Exposure to its largest ingredients, as learned "
                         "at each date.</p>")
            parts.append(lines(c.weights[used], fmt="{:.2f}", height=240, label="Clone exposures over time"))
    listed = {i.word for i in r.ingredients} if r else set()
    told = [f for f in d.findings[1:] if f.split(":")[0] not in listed]
    parts.append("<h2>Findings</h2><ul>" + "".join(f"<li>{escape(f)}</li>" for f in told) + "</ul>")
    parts.append("<h2>Checks on the numbers</h2><p class='muted'>A raised flag is a question for the manager. It is not an "
                 "accusation.</p>")
    parts.append(_table(["Check", "Result", "Detail"],
                        [[f.name, "ask" if f.raised else "fine", f.detail] for f in d.flags]))
    if len(d.behaviour):
        b = d.behaviour
        parts.append("<h2>Behaviour against equities</h2>")
        parts.append(_table(["Measure", "Value"], [
            ["Correlation", f"{b.equity_correlation:.2f}"],
            ["Share of equity gains captured", f"{b.up_capture:.0%}"],
            ["Share of equity losses captured", f"{b.down_capture:.0%}"],
            ["Average in the worst tenth of equity months", f"{b.mean_in_worst_equity_months:.1%}"],
            ["Curvature t (negative: sells insurance)", f"{b.convexity_t:.1f}"]]))
    parts.append("<p class='muted' style='margin-top:40px'>Made with reverse-engineer-any-fund. A statistical hypothesis built "
                 "from returns. It is not a statement of what the manager does, and not investment advice.</p>")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{escape(d.name)}: dossier</title><style>{STYLE}</style>"
            f"</head><body><main>{''.join(parts)}</main><div id='tip'></div><script>{SCRIPT}</script></body></html>")


WORDS = {"Family", "Easily confused with", "Result", "Detail"}


def _table(head: list[str], rows: list[list[str]]) -> str:
    side = [" class='l'" if x in WORDS else "" for x in head]
    h = "".join(f"<th{c}>{escape(x)}</th>" for x, c in zip(head, side))
    b = "".join("<tr>" + "".join(f"<td{c}>{escape(str(x))}</td>" for x, c in zip(r, side)) + "</tr>" for r in rows)
    return f"<div class='scroll'><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>"
