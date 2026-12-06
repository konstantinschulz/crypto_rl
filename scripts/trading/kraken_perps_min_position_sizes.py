import requests

r = requests.get("https://futures.kraken.com/derivatives/api/v3/instruments").json()
rows = []
for i in r["instruments"]:
    if (
        i.get("type") == "flexible_futures"
        and i["symbol"].startswith("PF_")
        and i.get("tradeable")
    ):
        p = i["contractValueTradePrecision"]
        rows.append((i["symbol"], 10**-p, i["tickSize"]))

for sym, min_qty, tick in sorted(rows):
    print(f"{sym:15} min qty: {min_qty:<12g} tick: {tick}")
