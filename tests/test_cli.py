import pytest

from anyfund.cli import main


def run(capsys, *args):
    code = main([str(a) for a in args])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_browsing(capsys):
    assert "pairs_trading" in run(capsys, "list")[1]
    assert "Who pays" in run(capsys, "show", "value")[1]
    assert "multi_strategy" in run(capsys, "blueprints")[1]
    assert "folder" in run(capsys, "sources")[1]


def test_errors_are_sentences(capsys):
    code, _, err = run(capsys, "show", "nothing")
    assert code == 2 and "no strategy 'nothing'" in err and "Traceback" not in err


def test_full_loop(capsys, tmp_path):
    """Run a fund, investigate its returns, write the recipe, run the recipe."""
    source = "synthetic:seed=2,years=8,stocks=30,end=2026-12-29"
    assert run(capsys, "run", "global_macro", "--source", source, "--returns", tmp_path / "r.csv")[0] == 0
    code, out, _ = run(capsys, "investigate", tmp_path / "r.csv", "--source", source, "--fees", "2,20", "--html",
                       tmp_path / "d.html", "--json", tmp_path / "d.json", "--blueprint", tmp_path / "b.toml")
    assert code == 0 and "REPLICABLE" in out
    code, out, _ = run(capsys, "run", tmp_path / "b.toml", "--source", source)
    assert code == 0 and "sharpe" in out
    code, out, _ = run(capsys, "orders", "risk_parity", "--source", source, "--capital", 1e6)
    assert out.startswith("asset,side,units")


def test_factor_file_route(capsys, tmp_path):
    import numpy as np

    rng = np.random.default_rng(0)
    months = [f"{y}{m:02d}" for y in range(2012, 2022) for m in range(1, 13)]
    f = rng.normal(0.5, 4, (120, 3))
    fund = 0.6 * f[:, 0] + 0.5 * f[:, 2] + 0.1 + rng.normal(0, 0.5, 120)
    (tmp_path / "f.csv").write_text(",A,B,C,RF\n" + "".join(
        f"{d},{a:.4f},{b:.4f},{c:.4f},0.1\n" for d, (a, b, c) in zip(months, f)))
    (tmp_path / "r.csv").write_text("date,r\n" + "".join(f"{d[:4]}-{d[4:]}-28,{x:.4f}%\n" for d, x in zip(months, fund)))
    code, out, _ = run(capsys, "investigate", tmp_path / "r.csv", "--factors", tmp_path / "f.csv")
    assert code == 0 and "REPLICABLE" in out and "  - A: weight +0.6" in out


def test_new_strategy_template_works(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert run(capsys, "new", "my_test_idea")[0] == 0
    code, out, _ = run(capsys, "--load", "my_test_idea.py", "show", "my_test_idea")
    assert code == 0 and "Fails when" in out
    from anyfund.strategies.base import _REGISTRY

    del _REGISTRY["my_test_idea"]
    assert run(capsys, "new", "Bad-Name")[0] == 2


def test_version():
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
