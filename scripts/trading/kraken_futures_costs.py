"""Kraken Futures trading costs: perpetuals, order books, fees, size steps.

The spot strategy paid 0.80% taker; Kraken's perpetuals list 0.02% maker /
0.05% taker at the entry tier. Whether a futures strategy works at all
depends on the full cost of a small order, so each run of this script takes
a snapshot of every perpetual (PF_<coin>USD) of the model's coins:

- the order book (public, no key): spread, and the average fill of a market
  order of --sizes-eur (default €5, €10, €100, €1000) walked through the
  book, as slippage from the mid in basis points (half spread included)
- 24h volume and open interest in USD, the current funding rate
- the contract's size step (contractValueTradePrecision; contracts are one
  coin), i.e. the smallest order and position increment, in EUR
- the fee schedule the instrument lists. Caveat: Kraken also has "Consumer"
  schedules at 0.25% maker and taker; which one an account pays is set per
  account (see the Futures fee page or the private /feeschedules/volumes)

Results are appended to data/kraken_futures/snapshots.csv. Spreads and depth
vary by time of day, so take several snapshots (e.g. hourly for a day);
`--summary` prints per-coin medians over all of them.

Usage:
    .conda/bin/python scripts/trading/kraken_futures_costs.py            # one snapshot
    .conda/bin/python scripts/trading/kraken_futures_costs.py --summary
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

repo_root = Path(__file__).resolve().parents[2]
# scripts/, so the sibling folders import as packages
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trading import kraken_costs

FUTURES_URL = "https://futures.kraken.com/derivatives/api/v3"
OUT_DIR = repo_root / "data" / "kraken_futures"
SNAPSHOTS_PATH = OUT_DIR / "snapshots.csv"
SIZES_EUR = [5, 10, 100, 1000]
# Kraken Futures names some bases differently from the spot dataset
FUTURES_BASE_ALIASES = {"XBT": "BTC"}


def _get(session: requests.Session, endpoint: str, **params) -> dict:
    for attempt in range(5):
        try:
            response = session.get(
                f"{FUTURES_URL}/{endpoint}", params=params, timeout=30
            )
            payload = response.json()
            if payload.get("result") == "success":
                return payload
        except (requests.RequestException, ValueError):
            pass
        time.sleep(1 + 2 * attempt)
    raise RuntimeError(f"{endpoint} {params}: failed after retries")


def eur_usd(session: requests.Session) -> float:
    """USD per EUR from Kraken spot's last EURUSD trade."""
    result = kraken_costs._get(session, "Ticker", pair="EURUSD")
    return float(next(iter(result.values()))["c"][0])


def perpetuals(session: requests.Session, spot_symbols: list[str]) -> pd.DataFrame:
    """Tradeable PF_ perpetuals of the given spot symbols (BTCUSDT style)."""
    schedules = {
        s["uid"]: (s["name"], s["tiers"][0])
        for s in _get(session, "feeschedules")["feeSchedules"]
    }
    rows = []
    for i in _get(session, "instruments")["instruments"]:
        name = i["symbol"]
        if not (name.startswith("PF_") and name.endswith("USD") and i.get("tradeable")):
            continue
        base = name[3:-3]
        symbol = f"{FUTURES_BASE_ALIASES.get(base, base)}USDT"
        if symbol not in spot_symbols:
            continue
        # Kraken dropped feeScheduleUid from instruments around 2026-12-11; the
        # fee columns are informational (the paper trader uses its own TAKER_FEE)
        schedule, tier = schedules.get(i.get("feeScheduleUid"), ("unknown", {}))
        rows.append(
            {
                "symbol": symbol,
                "futures_symbol": name,
                "size_step": 10.0 ** -i["contractValueTradePrecision"],
                "initial_margin": i["marginLevels"][0]["initialMargin"],
                "maintenance_margin": i["marginLevels"][0]["maintenanceMargin"],
                "fee_schedule": schedule,
                "maker_fee": tier.get("makerFee", np.nan) / 100,
                "taker_fee": tier.get("takerFee", np.nan) / 100,
            }
        )
    return pd.DataFrame(rows).sort_values("symbol").reset_index(drop=True)


def market_order_slippage_bp(levels: list, mid: float, notional_usd: float) -> float:
    """Average fill vs mid (bp) of a market order of ``notional_usd`` walking
    ``levels`` (price, size), best first; NaN if the book is too thin."""
    remaining, cost, filled = notional_usd, 0.0, 0.0
    for price, size in levels:
        take = min(size, remaining / price)
        cost += take * price
        filled += take
        remaining -= take * price
        if remaining <= 1e-9:
            return 1e4 * abs(cost / filled / mid - 1)
    return np.nan


def snapshot(
    session: requests.Session, perps: pd.DataFrame, usd_per_eur: float, sizes_eur
) -> pd.DataFrame:
    tickers = {t["symbol"]: t for t in _get(session, "tickers")["tickers"]}
    taken_at = pd.Timestamp.now(tz="UTC").floor("s")
    rows = []
    for perp in perps.itertuples():
        book = _get(session, "orderbook", symbol=perp.futures_symbol)["orderBook"]
        bids = sorted(book["bids"], key=lambda level: -level[0])
        asks = sorted(book["asks"], key=lambda level: level[0])
        if not bids or not asks:
            continue
        bid, ask = bids[0][0], asks[0][0]
        mid = (bid + ask) / 2
        ticker = tickers.get(perp.futures_symbol, {})
        row = {
            "taken_at": taken_at,
            "symbol": perp.symbol,
            "mid_usd": mid,
            "spread_bp": 1e4 * (ask - bid) / mid,
            "volume_24h_usd": ticker.get("volumeQuote", np.nan),
            "open_interest_usd": ticker.get("openInterest", np.nan) * mid,
            # Kraken's relative funding rate is per hour
            "funding_per_hour": ticker.get("relativeFundingRate", np.nan),
            "size_step_eur": perp.size_step * mid / usd_per_eur,
        }
        for size in sizes_eur:
            notional = size * usd_per_eur
            buy = market_order_slippage_bp(asks, mid, notional)
            sell = market_order_slippage_bp(bids, mid, notional)
            row[f"slippage_bp_{size}eur"] = np.nanmean([buy, sell])
        rows.append(row)
        time.sleep(0.2)
    return pd.DataFrame(rows)


def summary() -> pd.DataFrame:
    snaps = pd.read_csv(SNAPSHOTS_PATH)
    perps = pd.read_csv(OUT_DIR / "perpetuals.csv")
    medians = snaps.drop(columns="taken_at").groupby("symbol").median()
    medians["snapshots"] = snaps.groupby("symbol").size()
    table = perps.set_index("symbol")[["taker_fee", "fee_schedule"]].join(medians)
    return table.sort_values("volume_24h_usd", ascending=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--summary", action="store_true", help="Print medians and exit")
    parser.add_argument("--sizes-eur", nargs="+", type=float, default=SIZES_EUR)
    args = parser.parse_args()
    if args.summary:
        table = summary()
        columns = [
            "volume_24h_usd",
            "spread_bp",
            *[c for c in table.columns if c.startswith("slippage_bp")],
            "size_step_eur",
            "funding_per_hour",
            "snapshots",
        ]
        with pd.option_context("display.width", 200):
            print(table[columns].to_string(float_format=lambda v: f"{v:.3g}"))
        return

    from trading.live_data import dataset_symbols

    session = requests.Session()
    spot_symbols = sorted(dataset_symbols())
    perps = perpetuals(session, spot_symbols)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    perps.to_csv(OUT_DIR / "perpetuals.csv", index=False)
    usd_per_eur = eur_usd(session)
    snap = snapshot(session, perps, usd_per_eur, [int(s) for s in args.sizes_eur])
    snap["usd_per_eur"] = usd_per_eur
    snap.to_csv(
        SNAPSHOTS_PATH, mode="a", header=not SNAPSHOTS_PATH.exists(), index=False
    )
    print(
        f"{len(perps)} of {len(spot_symbols)} coins have a perpetual; snapshot of "
        f"{len(snap)} order books appended to {SNAPSHOTS_PATH} (EUR/USD {usd_per_eur:.4f}); "
        f"fee schedules: {perps.fee_schedule.value_counts().to_dict()}"
    )


if __name__ == "__main__":
    main()
