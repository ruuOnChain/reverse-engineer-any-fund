"""The command line. Every command also exists as a Python function, and does nothing the function does not."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .data import open_market, read_13f, read_factor_file, read_returns, save_market, sources
from .data.fund_files import holdings_panel
from .fees import Fees
from .portfolio.fund import Blueprint, Sleeve
from .strategies import FAMILIES, get, library

TEMPLATE = '''from __future__ import annotations

import pandas as pd

from anyfund.data.market import Market
from anyfund.strategies.base import rank_book, strategy


@strategy("{family}", "stock", every="M", min_assets=20)
def {name}(m: Market, lookback=126) -> pd.DataFrame:
    """One line that names the idea.

    Idea: Why should this work? One or two sentences.
    Rules: What is bought and sold, and when, precisely enough to code it again.
    Who pays: Who is on the other side, and why do they accept it?
    Fails when: The conditions under which it loses.
    Sources: Paper or book, or "original".
    """
    return rank_book(m.prices / m.prices.shift(lookback) - 1)
'''


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        for path in args.load or []:
            _load(path)
        args.run(args)
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as e:
        message = e.args[0] if isinstance(e, KeyError) and e.args else e
        print(f"anyfund: {message}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="anyfund", description="Reverse engineer any fund.")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--load", action="append", metavar="FILE.py", help="run a Python file first, to add strategies or sources")
    sub = p.add_subparsers(required=True, metavar="command")

    def command(name: str, fn, text: str, source: bool = False):
        c = sub.add_parser(name, help=text, description=text)
        c.set_defaults(run=fn)
        if source:
            c.add_argument("--source", default="synthetic", help="where prices come from, e.g. folder:my_data")
        return c

    c = command("demo", demo, "investigate a made-up fund and compare the answer with the truth")
    c.add_argument("fund", nargs="?", default="managed_futures", help="a shipped blueprint")
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--html", metavar="FILE")

    c = command("investigate", run_investigate, "explain a fund from its returns", source=True)
    c.add_argument("returns", help="CSV: date,return or a year-by-month table")
    c.add_argument("--name")
    c.add_argument("--percent", action="store_true", default=None, help="the numbers are percentages")
    c.add_argument("--fees", metavar="M,P", help="undo fees first, e.g. 2,20")
    c.add_argument("--factors", metavar="FILE", help="use a factor file (YYYYMM, ...) instead of prices")
    for kind in ("html", "json", "blueprint"):
        c.add_argument(f"--{kind}", metavar="FILE")

    c = command("holdings", run_holdings, "read a manager's habits from 13F information tables", source=True)
    c.add_argument("folder", help="XML files named by report date: 2024-03-31.xml ...")
    c.add_argument("--tickers", required=True, help="CSV with two columns: cusip, asset name in your market")
    c.add_argument("--lag", type=int, default=45, help="days until a filing is public")

    command("list", show_list, "the strategy library")
    c = command("show", show_one, "one strategy: idea, rules, who pays, how it fails")
    c.add_argument("name")
    c = command("test", run_gauntlet, "put one strategy through eight gates", source=True)
    c.add_argument("name")
    c.add_argument("--trials", type=int, default=1, help="how many ideas you tried before this one")
    c = command("lab", run_lab, "planted effect against placebo")
    c.add_argument("names", nargs="+")
    c.add_argument("--seeds", type=int, default=6)
    c = command("new", new_strategy, "write a strategy template")
    c.add_argument("name")
    c.add_argument("--family", default="momentum", choices=FAMILIES)

    c = command("run", run_blueprint, "backtest a blueprint (a file, or a shipped name)", source=True)
    c.add_argument("blueprint")
    c.add_argument("--returns", metavar="FILE", help="save monthly net returns as CSV")
    c = command("blueprints", lambda a: print("\n".join(
        f"{n:<24}{Blueprint.load(n).description}" for n in Blueprint.shipped())), "the shipped blueprints")
    c = command("capacity", run_capacity, "how much money a blueprint can hold", source=True)
    c.add_argument("blueprint")
    c = command("orders", run_orders, "orders that move your account to a blueprint. Nothing is sent anywhere", source=True)
    c.add_argument("blueprint")
    c.add_argument("--capital", type=float, required=True)
    c.add_argument("--holdings", metavar="FILE", help="CSV: asset, units")

    command("sources", lambda a: print("\n".join(sources())), "registered data sources")
    c = command("export", export, "write a market as plain CSV files, to see the expected layout", source=True)
    c.add_argument("folder")
    c = command("blindtest", run_blindtest, "grade the engine on funds with a known recipe")
    c.add_argument("--seeds", type=int, default=6)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--csv", metavar="FILE")
    return p


def _load(path: str) -> None:
    spec = importlib.util.spec_from_file_location(f"anyfund_user_{Path(path).stem}", path)
    if spec is None or not Path(path).is_file():
        raise FileNotFoundError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def _write(path: str, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    print(f"wrote {path}")


def demo(a) -> None:
    from .reverse import investigate

    plan = Blueprint.load(a.fund)
    market = open_market(f"synthetic:seed={a.seed}")
    print("A made-up fund in a made-up market. The engine sees monthly net returns and nothing else.\n")
    d = investigate(plan.run(market).net, market, name=plan.name)
    print(d.text())
    print("\n  The truth: " + ", ".join(f"{s.use} ({s.share:g})" for s in plan.sleeves))
    if a.html:
        _write(a.html, d.html())


def run_investigate(a) -> None:
    from .reverse import Vocabulary, investigate

    fund = read_returns(a.returns, a.percent)
    options = {"name": a.name or Path(a.returns).stem, "fees": _fees(a.fees) if a.fees else None}
    if a.factors:
        table = read_factor_file(a.factors)
        cash = next((c for c in table if c.upper() == "RF"), None)
        if cash is None:
            raise ValueError("the factor file has no RF column, so returns over cash cannot be computed")
        rf = table.pop(cash).dropna()
        d = investigate(fund, vocabulary=Vocabulary.from_returns(_monthly(table.dropna())), rf=_monthly(rf), **options)
    else:
        d = investigate(fund, open_market(a.source), **options)
    print(d.text())
    if a.html:
        _write(a.html, d.html())
    if a.json:
        _write(a.json, d.to_json())
    if a.blueprint:
        _write(a.blueprint, d.blueprint().to_toml())


def _monthly(x):
    from .data import compound

    return x if isinstance(x.index, pd.PeriodIndex) else compound(x)


def _fees(text: str) -> Fees:
    parts = [float(x) / 100 for x in text.split(",")]
    if len(parts) != 2:
        raise ValueError("write fees as management,performance in percent, e.g. 2,20")
    return Fees(*parts)


def run_holdings(a) -> None:
    from .reverse import analyse_holdings

    files = sorted(Path(a.folder).glob("*.xml"))
    if not files:
        raise FileNotFoundError(f"no .xml files in {a.folder}")
    table = pd.read_csv(a.tickers, dtype=str)
    tickers = dict(zip(table.iloc[:, 0].str.upper(), table.iloc[:, 1]))
    panel = holdings_panel({pd.Timestamp(f.stem): read_13f(f) for f in files}, tickers)
    print(analyse_holdings(panel, open_market(a.source), a.lag).text())


def show_list(a) -> None:
    family = None
    for s in library().values():
        if s.family != family:
            family = s.family
            print(f"\n{family}")
        print(f"  {s.name:<28}{s.title}")


def show_one(a) -> None:
    import textwrap

    s = get(a.name)
    print(f"{s.title}  [{s.family}]\n")
    for k, v in s.card.items():
        print(textwrap.fill(f"{k}: {v}", 88, subsequent_indent="  "))
    print(f"\nTrades: {', '.join(s.universe)}. Checked: {dict(D='daily', W='weekly', M='monthly')[s.every]}. "
          f"Needs: {', '.join(('prices', *s.needs))}.")
    print(f"Parameters: {', '.join(f'{k}={v}' for k, v in s.params.items()) or 'none'}")


def run_gauntlet(a) -> None:
    from .validate import gauntlet

    print(gauntlet(a.name, open_market(a.source), a.trials).text())
    if a.source.startswith("synthetic"):
        print("\nThis is the synthetic market, where the effects were planted. Use --source for a result that means something.")


def run_lab(a) -> None:
    from .validate import lab

    print(f"{'':<28}{'planted':>9}{'net':>8}{'placebo':>9}")
    for r in lab([get(n).name for n in a.names], a.seeds):
        print(f"{r.strategy:<28}{r.planted_gross:>9.2f}{r.planted:>8.2f}{r.placebo_gross:>9.2f}  "
              f"{'ok' if r.honest else 'CHECK THIS'}")
    print("Sharpe ratios, before costs except 'net'.")


def new_strategy(a) -> None:
    if not a.name.isidentifier() or a.name != a.name.lower():
        raise ValueError("use a lower_case_name")
    if a.name in library():
        raise ValueError(f"'{a.name}' exists already")
    community = Path("src/anyfund/strategies/community")
    path = (community if community.is_dir() else Path()) / f"{a.name}.py"
    if path.exists():
        raise FileExistsError(f"{path} exists already")
    path.write_text(TEMPLATE.format(name=a.name, family=a.family), encoding="utf-8")
    load = "" if community.is_dir() else f"--load {path} "
    print(f"wrote {path}\nnext: anyfund {load}test {a.name}")


def _plan(name: str) -> Blueprint:
    """A blueprint, or a single strategy treated as a fund."""
    if not Path(name).suffix and name not in Blueprint.shipped() and name in library():
        return Blueprint(name, (Sleeve(name),), allocator="fixed", target_vol=None)
    return Blueprint.load(name)


def run_blueprint(a) -> None:
    plan = _plan(a.blueprint)
    run = plan.run(open_market(a.source))
    s = run.result.summary()
    print(f"{plan.name}: {plan.description}\n" if plan.description else plan.name)
    percent = {"annual_return", "annual_vol", "max_drawdown", "worst_period", "hit_rate", "cost_per_year"}
    for k, v in s.items():
        print(f"  {k.replace('_', ' '):<26}{f'{v:.1%}' if k in percent else f'{v:.2f}':>9}")
    print("\n  sleeve (alone, over cash)    Sharpe   average size")
    from .stats import sharpe

    for w in run.sleeves:
        print(f"  {w:<28}{sharpe(run.sleeves[w]):>7.2f}{run.multipliers[w].mean():>15.2f}")
    if a.source.startswith("synthetic"):
        print("\nSynthetic market: these numbers test the code. They are not a forecast.")
    if a.returns:
        _write(a.returns, run.net.to_frame("return").to_csv(index_label="date"))


def run_capacity(a) -> None:
    from .backtest import capacity

    market = open_market(a.source)
    table = capacity(_plan(a.blueprint).run(market).target, market, band=0.0005)
    print(f"{'capital':>14}{'Sharpe':>9}{'return':>9}{'costs':>9}{'profit a year':>16}")
    for size, r in table.iterrows():
        if r.annual_return <= 0:
            print(f"{size:>14,.0f}   loses money: trading costs exceed the edge")
            continue
        print(f"{size:>14,.0f}{r.sharpe:>9.2f}{r.annual_return:>9.1%}{r.cost_per_year:>9.1%}{r.profit_per_year:>16,.0f}")


def run_orders(a) -> None:
    from .portfolio.orders import order_ticket

    market = open_market(a.source)
    held = pd.read_csv(a.holdings, index_col=0).iloc[:, 0].astype(float) if a.holdings else None
    target = _plan(a.blueprint).run(market).target.ffill().iloc[-1]
    print(order_ticket(target, market, a.capital, held).to_csv(float_format="%.4f"), end="")


def export(a) -> None:
    print(f"wrote {save_market(open_market(a.source), a.folder)}")


def run_blindtest(a) -> None:
    from .bench import blind_test, scoreboard

    grades = blind_test(a.seeds, workers=a.workers)
    print(scoreboard(grades).round(2).to_string())
    if a.csv:
        _write(a.csv, grades.to_csv(index=False))


if __name__ == "__main__":
    sys.exit(main())
