"""Explain a fund from its monthly returns. Replace the first block with your own data."""
from pathlib import Path

from anyfund import Blueprint, Fees, build_vocabulary, investigate, synthetic_market

# A synthetic market and a fund that trades in it. With real data, use:
#   market = open_market("folder:my_data")
#   returns = read_returns("fund.csv")
market = synthetic_market(seed=3)
returns = Blueprint.load("global_macro").run(market).net

vocabulary = build_vocabulary(market)  # the slow step: keep it, and use it for many funds
dossier = investigate(returns, market, vocabulary, name="Mystery fund", fees=Fees(0.02, 0.20))
print(dossier)

print("\nWhat the clone would hold today, as a share of capital:")
print(dossier.positions(market).head(8).round(3).to_string())

out = Path("reports")
out.mkdir(exist_ok=True)
(out / "mystery_fund.html").write_text(dossier.html(), encoding="utf-8")
(out / "mystery_fund.toml").write_text(dossier.blueprint().to_toml(), encoding="utf-8")
print("\nWrote reports/mystery_fund.html and reports/mystery_fund.toml")
