"""Rebuild the generated documentation, so that no number in this repository is typed by hand.

    python docs/build.py --exam    run the blind test again (about 5 minutes on 6 cores)
    python docs/build.py --lab     run every strategy with and without its planted effect (about 1 minute on 6 cores)
    python docs/build.py           write the pages and charts from the saved results
    python docs/build.py --check   fail if a page is out of date (used in CI)
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from anyfund import library
from anyfund.bench import TIERS, blind_test, scoreboard
from anyfund.report.svg import bars, lines, standalone
from anyfund.validate import lab

HERE = Path(__file__).parent
RESULTS = HERE / "results"
AS_OF = "2026-12-29"  # synthetic markets end today by default. Published results are pinned so that they can be repeated
EXAM = {"seeds": 40, "per_tier": 4, "first_seed": 100, "end": AS_OF}  # seeds 0 to 31 were used during development
LAB_SEEDS = 12


def _lab(name: str) -> list:
    return lab([name], LAB_SEEDS, end=AS_OF)


def pages() -> dict[Path, str]:
    grades = in_order(pd.read_csv(RESULTS / "blindtest.csv"))
    labs = pd.read_csv(RESULTS / "lab.csv").set_index("strategy")
    clone = pd.read_csv(RESULTS / "example_clone.csv", index_col=0)
    board = scoreboard(grades)
    demo = (RESULTS / "example.txt").read_text(encoding="utf-8")
    return {
        HERE.parent / "README.md": readme(grades, board, demo),
        HERE / "blind-test.md": blind_page(grades, board),
        HERE / "strategies.md": strategy_page(labs),
        HERE / "assets" / "blind-test.svg": standalone(
            bars([(t, board.loc[t, "correct"], "s1") for t in board.index], left=100, top=1.0),
            "How often the engine gives the right answer",
            f"{len(grades)} funds with a hidden recipe, in markets never used to tune the engine"),
        HERE / "assets" / "clone.svg": standalone(
            lines((1 + clone).cumprod() - 1),
            "A fund and the clone built from its monthly returns",
            "Synthetic example. Growth over cash. The clone sees returns one month late and pays trading costs"),
    }


def readme(g: pd.DataFrame, board: pd.DataFrame, demo: str) -> str:
    text = (HERE.parent / "README.md").read_text(encoding="utf-8")
    say = {
        "textbook": "Library strategies, no noise, fees known",
        "realistic": "Different parameters, 30% noise, hidden 2 and 20 fees",
        "smoothed": "The same, and the manager smooths the returns",
        "switcher": "Changes to another recipe halfway",
        "unknown": "Uses a strategy that the engine has never seen",
        "noise": "Pure luck with a good Sharpe ratio",
    }
    goal = {"switcher": "date the change to within a year", "unknown": "not claim a clone", "noise": "not claim a clone"}
    rows = "\n".join(f"| {say[t]} | {goal.get(t, 'find a clone, and name at least half of its strategy families')} | **{board.loc[t, 'correct']:.0%}** |" for t in board.index)
    worst = max(int(margin(g, t)[1:]) for t in board.index)
    score = (f"{len(g)} funds, in markets that were never used to tune the engine:\n\n"
             f"| The hidden fund | The engine should | It does |\n|---|---|--:|\n{rows}\n\nMargin of error: up to ±{worst} points.")
    for name, block in (("scoreboard", score), ("demo", f"```text\n{demo.strip()}\n```")):
        a, b = f"<!-- {name} -->", f"<!-- /{name} -->"
        text = text[: text.index(a) + len(a)] + f"\n{block}\n" + text[text.index(b) :]
    return text


def in_order(g: pd.DataFrame) -> pd.DataFrame:
    """Tiers in their official order. pandas versions disagree about the order of groups, and a page must not."""
    rank = g["tier"].map({t: i for i, t in enumerate(TIERS)})
    return g.assign(rank=rank).sort_values(["rank", "seed", "truth", "answer"], ignore_index=True).drop(columns="rank")


def blind_page(g: pd.DataFrame, board: pd.DataFrame) -> str:
    def pct(x) -> str:
        return "n/a" if pd.isna(x) else f"{x + 0.0:.0%}".replace("-0%", "0%")

    rows = "\n".join(
        f"| {t} | {TIERS[t]} | {pct(r['correct'])} | {margin(g, t)} | {pct(r['families found'])} | "
        f"{'n/a' if t in ('unknown', 'noise') else pct(r['families right'])} | {pct(r['clone tracking (median)'])} | "
        f"{pct(r['best possible'])} |" for t, r in board.iterrows())
    order = ["REPLICABLE", "PARTLY REPLICABLE", "UNSTABLE", "UNEXPLAINED"]
    vrows = "\n".join(f"| {t} | " + " | ".join(pct((g.loc[g["tier"] == t, "verdict"] == c).mean()) for c in order) + " |"
                      for t in board.index)
    changed = board["says it changed"]
    dates = pd.read_csv(RESULTS / "switcher_dates.csv")["correct"]

    def wrong(t: str) -> int:
        return int((~g.loc[g["tier"] == t, "correct"].astype(bool)).sum())

    missed = g[(g["tier"] == "realistic") & ~g["correct"].astype(bool)].head(8)
    mrows = "\n".join(f"| {r.truth} | {r.answer} | {r.verdict.lower()} |" for r in missed.itertuples())
    return f"""<!-- Generated by docs/build.py. Do not edit by hand. -->
# The blind test

Nobody can check a claim like "we reverse engineered fund X", because the fund will not confirm it. So the engine is graded on funds
that we built ourselves. Each has a known recipe. The engine receives monthly net returns, and nothing else.

{len(g)} funds, {len(g) // len(board)} per tier. {g['seed'].nunique()} markets with data up to {AS_OF}, none of which was used while the engine was developed.

![Share of right answers by tier](assets/blind-test.svg)

| Tier | What makes it hard | Right answer | Margin | Families found | Families right | Clone tracking | Best possible |
|---|---|--:|--:|--:|--:|--:|--:|
{rows}

**Right answer** depends on the tier. For the first three: the fund is called replicable or partly replicable, and at least half of
its strategy families are named. For *switcher*: the change is dated to within a year. For *unknown* and *noise*: the engine does
**not** claim to have replicated the fund.
**Margin** is the 95% margin of error, allowing for funds that share a market. A margin of 0 means no mistake in this sample, not that
mistakes are impossible.
**Families found** is the share of true families that were named. **Families right** is the share of named families that are true.
**Clone tracking** is the median share of monthly variance that the clone reproduced in months it had not seen. **Best possible** is
the share that is not private noise.

## What it says when it is wrong

| Tier | {' | '.join(c.capitalize() for c in order)} |
|---|{'--:|' * len(order)}
{vrows}

A clone claim about pure luck, or about a fund whose main ingredient is missing from the vocabulary, is the most harmful mistake.
It happened in {wrong('noise')} and {wrong('unknown')} of {len(g) // len(board)} funds.

The engine says that the recipe changed for {pct(changed['switcher'])} of the funds that did change. For *realistic* funds, which did
not, it says so in {pct(changed['realistic'])}, and for *smoothed* funds in {pct(changed['smoothed'])}.
A reported change is a reason to look closer, not a fact.

The *switcher* score is the least stable one. With the same funds and four different end dates, it ranged from {pct(dates.min())} to
{pct(dates.max())}, with an average of {pct(dates.mean())}. The table above shows the run that ends on {AS_OF}, whatever it says.

## How small an ingredient can it find?

Share of ingredients whose family was named, in the *realistic* and *smoothed* tiers:

| Size of the ingredient, as a share of the fund | Found | Cases |
|---|--:|--:|
{sizes(g)}

If a dossier does not mention something, that only means that it is not a large part of the fund.

## Some misses in the realistic tier

| Truth | Answer | Verdict |
|---|---|---|
{mrows}

## What this test does not show

- **The mock funds are built from ideas in the library.** The *realistic* tier uses different parameters and the *unknown* tier removes
  the idea, but no synthetic fund is as strange as a real one. Expect lower scores on real funds.
- **The market is synthetic.** Its styles are cleaner and more stable than real ones.
- **Weights are not graded,** only families, tracking and verdicts.

Every grade is in [results/blindtest.csv](results/blindtest.csv). Run it yourself with `anyfund blindtest`, or repeat the published run
with `python docs/build.py --exam`. If you can build a fund that fools the engine, [please send it](../CONTRIBUTING.md#fool-the-engine).
"""


def margin(g: pd.DataFrame, tier: str) -> str:
    """Funds in one market are not independent, so the error comes from the spread between markets."""
    by_market = g[g["tier"] == tier].groupby("seed")["correct"].mean()
    return f"±{1.96 * by_market.std() / len(by_market) ** 0.5 * 100:.0f}"


def sizes(g: pd.DataFrame) -> str:
    family = {n: s.family for n, s in library().items()}
    family |= {"basket:stock": "equity beta", "basket:equity": "equity beta", "basket:bond": "bond beta"}
    found = []
    for r in g[g["tier"].isin(["realistic", "smoothed"])].itertuples():
        said = {family.get(w, w) for w in r.answer.split(" + ")}
        found += [(int(share), family[w] in said) for w, share in re.findall(r"(\S+) (\d+)%", r.truth)]
    d = pd.DataFrame(found, columns=["share", "found"])
    out = []
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 50), (50, 100)):
        x = d[(d["share"] > lo) & (d["share"] <= hi)]["found"]
        out.append(f"| {f'up to {hi}%' if lo == 0 else f'{lo}% to {hi}%'} | {x.mean():.0%} | {len(x)} |")
    return "\n".join(out)


def strategy_page(labs: pd.DataFrame) -> str:
    out = [f"""<!-- Generated by docs/build.py. Do not edit by hand. -->
# The strategy library

{len(library())} strategies in {labs['family'].nunique()} families. They have two jobs. You can trade them, alone or in a
[blueprint](../src/anyfund/blueprints), and they are the vocabulary that the engine uses to describe a fund.

**Lab results.** Each strategy runs in {LAB_SEEDS} synthetic markets that contain its effect and in {LAB_SEEDS} that contain none. *Planted*
is the average Sharpe ratio before costs when the effect exists, *net* is the same after costs, and *placebo* is the result without any
effect. A placebo far from zero would reveal a bug. We chose the size of the planted effects, so *planted* and *net* are not estimates of
anything. **These numbers check the code. They do not say that the effect exists today, or
that you can earn it.** To find that out, run `anyfund test <name> --source folder:my_data`.

| Strategy | Family | Planted | Net | Placebo | Honest |
|---|---|--:|--:|--:|:-:|"""]
    for n, s in library().items():
        r = labs.loc[n]
        out.append(f"| [{n}](#{n}) | {s.family} | {r['planted_gross']:.2f} | {r['planted']:.2f} | {r['placebo_gross']:.2f} | "
                   f"{'yes' if r['honest'] else 'no'} |")
    error = labs["placebo_error"].iloc[0]
    out.append(f"\nThe standard error of each placebo number is about {error:.2f}. *Honest* means that the strategy earns with the effect "
               "and stays within 2.5 standard errors of zero without it.\n")
    timing = {"D": "daily", "W": "weekly", "M": "monthly"}
    for n, s in library().items():
        out.append(f"## {n}\n\n**{s.title}.** {s.family.capitalize()}, checked {timing[s.every]}. Trades {', '.join(s.universe)}. "
                   f"Needs {', '.join(('prices', *s.needs))}.\n")
        out += [f"- **{k}:** {v}" for k, v in s.card.items()]
        if s.params:
            out.append("- **Parameters:** " + ", ".join(f"`{k}={v}`" for k, v in s.params.items()))
        out.append("")
    return "\n".join(out)


def example() -> None:
    from anyfund import Blueprint, investigate, synthetic_market

    market = synthetic_market(seed=1, end=AS_OF)
    plan = Blueprint.load("multi_strategy")
    d = investigate(plan.run(market).net, market, name=plan.name)
    truth = ", ".join(s.use for s in plan.sleeves)
    (RESULTS / "example.txt").write_text(f"{d.text()}\n\n  The truth: {truth}\n", encoding="utf-8")
    pd.DataFrame({"fund": d.clone.target, "clone": d.clone.returns}).round(6).to_csv(RESULTS / "example_clone.csv")


def main() -> int:
    p = argparse.ArgumentParser()
    for flag in ("exam", "lab", "check"):
        p.add_argument(f"--{flag}", action="store_true")
    a = p.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if a.exam:
        blind_test(workers=6, **EXAM).round(4).to_csv(RESULTS / "blindtest.csv", index=False)
        example()
    if a.lab:
        with ProcessPoolExecutor(6) as pool:
            rows = [r for part in pool.map(_lab, library()) for r in part]
        table = pd.DataFrame(rows)
        table["honest"] = [r.honest for r in rows]
        table["family"] = [library()[n].family for n in table["strategy"]]
        table.round(4).to_csv(RESULTS / "lab.csv", index=False)
    stale = []
    for path, text in pages().items():
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        if old != text:
            stale.append(path.name)
            if a.check:
                diff = difflib.unified_diff(old.splitlines(), text.splitlines(), f"committed {path.name}", "rebuilt", lineterm="", n=0)
                print("\n".join(line[:200] for line in list(diff)[:20]), file=sys.stderr)
            if not a.check:
                path.parent.mkdir(exist_ok=True)
                path.write_text(text, encoding="utf-8")
    if a.check and stale:
        print(f"out of date: {', '.join(stale)}. Run: python docs/build.py", file=sys.stderr)
        return 1
    print("up to date" if a.check else f"wrote {', '.join(stale) or 'nothing new'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
