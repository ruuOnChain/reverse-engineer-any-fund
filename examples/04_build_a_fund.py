"""Design a fund, test it, and see how large it can get."""
from anyfund import Blueprint, Sleeve, capacity, order_ticket, synthetic_market

market = synthetic_market(seed=4)
fund = Blueprint(
    name="Trend and value",
    sleeves=(Sleeve("time_series_momentum", share=2), Sleeve("value"), Sleeve("quality")),
    allocator="risk budget",
    target_vol=0.10,
    drawdown_limit=0.15,
)
run = fund.run(market)
print(run.result.summary().round(2).to_string())

print("\nCapacity:")
print(capacity(run.target, market, sizes=(1e7, 1e8, 1e9), band=0.0005).round(3).to_string())

print("\nOrders for a new account of 2 million:")
print(order_ticket(run.target.ffill().iloc[-1], market, 2e6).head(8).round(3).to_string())

print("\nThe same fund as a file:\n")
print(fund.to_toml())
