"""Paper trading of a long-short perpetual-futures book on Kraken Futures.

Candidate A from scripts/signal_research/breakeven.py and robustness.py
(2026-12-06). Its rules were fixed before this paper test started:

- signal: a ridge model's prediction of each coin's 7-day return over the
  basket, from the same 69 features as the spot strategy (coin panel +
  Binance futures features). Raw prediction at the daily decision time
  (01:27 UTC), no smoothing
- universe: model coins with a Kraken PF_ perpetual, fresh data, and a size
  step worth ≤ €1 (coarse-step coins such as BTC and ETH can't be sized in a
  €100 book)
- book: once a week, long the top 20% and short the bottom 20%, at most 10
  coins per side; a held coin stays while it ranks in its side's top 40%
  (breakeven.side_weights). Half the equity per side, i.e. 1× gross
  leverage, dollar-neutral at each rebalance

No orders are sent. Fills are simulated as market orders walking Kraken
Futures' live order book, plus the 0.05% taker fee; quantities are rounded
to the contract's size step. Funding is charged hourly from Kraken's funding
history (longs pay a positive rate). Everything is accounted in USD, the
perps' quote currency; the start capital is converted from EUR once.

Judging (fixed in advance, see RESEARCH.md): after 3 months (~13
rebalances) by the net USD return; refit only then. On the research data
(all seen) the book made +0.32/yr net (t 3.3), the €100 version +0.30/yr,
i.e. about +7% ± 9% per 3 months. The weekly rank IC is logged for
information: the backtest's was ≈ 0, its edge sits in the extreme coins.

Files under data/perp_paper/: model.npz, state.json, equity.csv (one row
per daily step), trades.csv.

Usage:
    .conda/bin/python scripts/trading/perp_paper_trade.py fit     # desktop, ~9 GB RAM
    .conda/bin/python scripts/trading/perp_paper_trade.py init --capital-eur 100
    .conda/bin/python scripts/trading/perp_paper_trade.py step    # daily after 01:27 UTC
    .conda/bin/python scripts/trading/perp_paper_trade.py report
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# scripts/, so the sibling folders import as packages
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline import coin_panel
from signal_research import signal_probe
from signal_research.breakeven import side_weights
from signal_research.signal_walk_forward import standardization_stats, standardize

from trading import kraken_futures_costs, live_data

repo_root = Path(__file__).resolve().parents[2]
PERP_DIR = repo_root / "data" / "perp_paper"
MODEL_PATH = PERP_DIR / "model.npz"
STATE_PATH = PERP_DIR / "state.json"
EQUITY_PATH = PERP_DIR / "equity.csv"
TRADES_PATH = PERP_DIR / "trades.csv"
HISTORICAL_FUNDING_URL = (
    "https://futures.kraken.com/derivatives/api/v4/historicalfundingrates"
)

# Candidate A, frozen 2026-12-06
HORIZON_DAYS = 7
REBALANCE_DAYS = 7
TOP_FRACTION = 0.2
BAND_FRACTION = 0.4
MAX_PER_SIDE = 10
COARSE_STEP_EUR = 1.0
TAKER_FEE = 0.0005
# Refuse to trade on a broken data update (~50 coins qualify normally)
MIN_UNIVERSE = 30
# Ignore position changes worth less than this (USD): rounding dust
MIN_TRADE_USD = 0.5
# Daily decision time of the training grid's later years (see live_data
# GRID_OFFSET_MINUTES)
DECISION_TIME_OF_DAY = pd.Timedelta(hours=1, minutes=27)


# --- model ---------------------------------------------------------------


def fit() -> None:
    """Fit the ridge on all data through 2026-11-30, with the walk-forward's
    recipe (breakeven.walk_forward_ridge), and save it."""
    from data_pipeline import forward_data

    panel, _, _ = forward_data.combined_panel()
    derivatives = (panel.pop("derivatives"), list(panel["derivative_names"]))
    features, names = coin_panel.model_features(panel, derivatives)
    del derivatives
    horizon = HORIZON_DAYS * coin_panel.ROWS_PER_DAY
    forward_log = coin_panel.forward_log_returns(panel["close"], horizon)
    has_forward = panel["tradable"] & np.isfinite(forward_log)
    target = coin_panel.cross_sectional_demean(np.expm1(forward_log), has_forward)
    usable = panel["tradable"] & np.isfinite(target)

    stride = 4
    train = np.arange(0, len(target) - horizon, stride)
    mask = usable[train]
    x = features[train][mask]
    y = target[train][mask]
    del features
    low, high = np.percentile(y, [0.5, 99.5])
    y = np.clip(y, low, high)
    mean, std = standardization_stats(x)
    x = standardize(x, mean, std)
    gap = (horizon // stride + 1) * int(np.median(mask.sum(1)))
    weights = signal_probe.fit_ridge(x, y, gap)
    in_sample = np.corrcoef(signal_probe.ridge_predict(x, weights), y)[0, 1]

    PERP_DIR.mkdir(parents=True, exist_ok=True)
    trained_through = panel["decision_times"][train[-1] + horizon]
    np.savez(
        MODEL_PATH,
        weights=weights,
        mean=mean,
        std=std,
        feature_names=np.array(names),
        symbols=panel["symbols"],
        trained_through=trained_through,
    )
    print(
        f"Saved {MODEL_PATH}: {len(y)} training rows, targets through "
        f"{trained_through}, {len(names)} features, in-sample correlation "
        f"{in_sample:.3f}"
    )


def latest_prediction(panel: dict, model: dict) -> np.ndarray:
    """The model's prediction per coin at the panel's last row (NaN where the
    coin isn't tradable)."""
    last = len(panel["decision_times"]) - 1
    sliced = {
        k: (
            v[[last]]
            if k
            in ("close", "features", "lag_returns", "norm_vol", "tradable", "macro")
            else v
        )
        for k, v in panel.items()
        if k != "derivatives"
    }
    derivatives, derivative_names = panel["derivatives"]
    features, names = coin_panel.model_features(
        sliced, (derivatives[[last]], derivative_names)
    )
    assert names == list(model["feature_names"]), "features differ from the model's"
    x = standardize(features.reshape(-1, len(names)), model["mean"], model["std"])
    prediction = signal_probe.ridge_predict(x, model["weights"])
    return np.where(sliced["tradable"][0], prediction, np.nan)


# --- Kraken Futures market data -------------------------------------------


def market(session: requests.Session, symbols: list[str]) -> dict:
    """Perpetuals of ``symbols`` with their size steps and live quotes."""
    perps = kraken_futures_costs.perpetuals(session, symbols)
    tickers = {
        t["symbol"]: t for t in kraken_futures_costs._get(session, "tickers")["tickers"]
    }
    usd_per_eur = kraken_futures_costs.eur_usd(session)
    info = {}
    for perp in perps.itertuples():
        ticker = tickers.get(perp.futures_symbol)
        if not ticker or ticker.get("suspended") or not ticker.get("bid"):
            continue
        bid, ask = float(ticker["bid"]), float(ticker["ask"])
        mid = (bid + ask) / 2
        info[perp.symbol] = {
            "futures_symbol": perp.futures_symbol,
            "step": float(perp.size_step),
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "mark": float(ticker.get("markPrice", mid)),
            "step_eur": perp.size_step * mid / usd_per_eur,
        }
    return {"perps": info, "usd_per_eur": usd_per_eur}


def book_fill(session: requests.Session, futures_symbol: str, units: float) -> float:
    """Average price of a market order for ``units`` (positive buys, walking
    the asks; negative sells, walking the bids)."""
    book = kraken_futures_costs._get(session, "orderbook", symbol=futures_symbol)[
        "orderBook"
    ]
    if units > 0:
        levels = sorted(book["asks"], key=lambda level: level[0])
    else:
        levels = sorted(book["bids"], key=lambda level: -level[0])
    remaining, cost = abs(units), 0.0
    for price, size in levels:
        take = min(size, remaining)
        cost += take * price
        remaining -= take
        if remaining <= 1e-12:
            return cost / abs(units)
    raise RuntimeError(f"{futures_symbol}: book too thin for {units} units")


def funding_paid(
    session: requests.Session,
    futures_symbol: str,
    units: float,
    since: pd.Timestamp,
    until: pd.Timestamp,
) -> float:
    """USD paid by a position of ``units`` for the hourly fundings in
    (since, until]; negative means received. Kraken's fundingRate is USD per
    contract (one coin) per hour, paid by longs when positive."""
    for attempt in range(5):
        try:
            response = session.get(
                HISTORICAL_FUNDING_URL, params={"symbol": futures_symbol}, timeout=30
            )
            rates = response.json()["rates"]
            break
        except (requests.RequestException, ValueError, KeyError):
            if attempt == 4:
                raise
            time.sleep(1 + 2 * attempt)
    total = 0.0
    for rate in rates:
        at = pd.Timestamp(rate["timestamp"])
        if since < at <= until:
            total += float(rate["fundingRate"])
    return units * total


# --- state ---------------------------------------------------------------


def daily_decision_time(now: pd.Timestamp) -> pd.Timestamp:
    """The latest daily decision time (01:27 UTC) that has passed."""
    today = now.floor("D") + DECISION_TIME_OF_DAY
    return today if now >= today else today - pd.Timedelta(days=1)


def append_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        frame = pd.DataFrame(rows)
        frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def load_state() -> dict:
    with open(STATE_PATH) as f:
        return json.load(f)


def save_state(state: dict) -> None:
    tmp = STATE_PATH.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    tmp.replace(STATE_PATH)


def positions_value(state: dict, perps: dict) -> dict[str, float]:
    """Signed notional (USD) per position at mid, or at the last known price
    if the perp has no quote today."""
    return {
        s: u * (perps[s]["mid"] if s in perps else state["prices_usd"].get(s, 0.0))
        for s, u in state["units"].items()
    }


# --- rebalance -----------------------------------------------------------


def target_weights(
    state: dict, symbols: list[str], prediction: np.ndarray, eligible: np.ndarray, perps
) -> np.ndarray:
    """Signed weights per model coin (longs +0.5 in total, shorts −0.5)."""
    coins = np.where(eligible)[0]
    n_side = min(round(TOP_FRACTION * len(coins)), MAX_PER_SIDE)
    order = coins[np.argsort(-prediction[coins])]
    values = positions_value(state, perps)
    long_held = np.zeros(len(symbols))
    short_held = np.zeros(len(symbols))
    for j, s in enumerate(symbols):
        v = values.get(s, 0.0)
        if v > 0:
            long_held[j] = v
        elif v < 0:
            short_held[j] = -v
    if long_held.sum() > 0:
        long_held /= long_held.sum()
    if short_held.sum() > 0:
        short_held /= short_held.sum()
    longs = side_weights(order, long_held, n_side, True, BAND_FRACTION)
    shorts = side_weights(order[::-1], short_held, n_side, True, BAND_FRACTION)
    return 0.5 * longs - 0.5 * shorts


def rebalance(
    state: dict,
    session: requests.Session,
    symbols: list[str],
    weights: np.ndarray,
    perps: dict,
    equity_usd: float,
    now: pd.Timestamp,
) -> list[dict]:
    """Trade to the target weights at simulated market fills; sells first."""
    targets = {}
    for j, s in enumerate(symbols):
        if weights[j] != 0:
            step = perps[s]["step"]
            targets[s] = (
                np.round(weights[j] * equity_usd / perps[s]["mid"] / step) * step
            )
    orders = []
    for s in sorted(set(targets) | set(state["units"])):
        current = state["units"].get(s, 0.0)
        delta = targets.get(s, 0.0) - current
        if s not in perps:
            print(f"  {s}: no Kraken quote, position of {current} kept")
            continue
        if abs(delta) * perps[s]["mid"] < MIN_TRADE_USD and s in targets:
            continue
        if abs(delta) > 0:
            orders.append((s, delta))
    trades = []
    for s, delta in sorted(orders, key=lambda o: o[1] > 0):
        perp = perps[s]
        price = book_fill(session, perp["futures_symbol"], delta)
        notional = abs(delta) * price
        fee = TAKER_FEE * notional
        state["cash_usd"] -= delta * price + fee
        units = state["units"].get(s, 0.0) + delta
        if abs(units) < perp["step"] / 2:
            state["units"].pop(s, None)
        else:
            state["units"][s] = units
        trades.append(
            {
                "time": now.isoformat(),
                "symbol": s,
                "side": "buy" if delta > 0 else "sell",
                "units": abs(delta),
                "price_usd": price,
                "mid_usd": perp["mid"],
                "value_usd": notional,
                "fee_usd": fee,
                "slippage_usd": abs(price - perp["mid"]) * abs(delta),
                "position_after": units,
            }
        )
    return trades


def rank_ic(signal: dict, start_mid: dict, end_mid: dict) -> float:
    """Rank correlation of last rebalance's signal with the coins' returns
    since, over the coins quoted at both times."""
    common = [s for s in signal if s in start_mid and s in end_mid]
    if len(common) < 10:
        return np.nan
    predicted = pd.Series({s: signal[s] for s in common})
    realized = pd.Series({s: end_mid[s] / start_mid[s] - 1 for s in common})
    return float(predicted.rank().corr(realized.rank()))


# --- commands ------------------------------------------------------------


def init(capital_eur: float) -> None:
    if STATE_PATH.exists():
        raise SystemExit(f"{STATE_PATH} exists; delete it to start over")
    PERP_DIR.mkdir(parents=True, exist_ok=True)
    usd_per_eur = kraken_futures_costs.eur_usd(requests.Session())
    now = pd.Timestamp.now(tz="UTC")
    save_state(
        {
            "created": now.isoformat(),
            "capital_eur": capital_eur,
            "usd_per_eur_start": usd_per_eur,
            "capital_usd": capital_eur * usd_per_eur,
            "cash_usd": capital_eur * usd_per_eur,
            "units": {},
            "prices_usd": {},
            "fees_usd": 0.0,
            "funding_usd": 0.0,
            "last_rebalance": None,
            "last_step": None,
            "funded_through": now.isoformat(),
            "rebalance_signal": {},
            "rebalance_mids": {},
        }
    )
    print(
        f"Perp paper account with €{capital_eur:,.0f} (${capital_eur * usd_per_eur:,.2f}) "
        f"created in {STATE_PATH}"
    )


def step(force_rebalance: bool = False) -> None:
    now = pd.Timestamp.now(tz="UTC")
    decision_time = daily_decision_time(now)
    state = load_state()
    if state["last_step"] == decision_time.isoformat() and not force_rebalance:
        print(f"Already stepped for {decision_time}; nothing to do")
        return
    model = dict(np.load(MODEL_PATH, allow_pickle=True))
    symbols = [str(s) for s in model["symbols"]]
    session = requests.Session()

    # Funding since the last step, on the positions held over that time
    funded_through = pd.Timestamp(state["funded_through"])
    funding = 0.0
    for s, units in state["units"].items():
        futures_symbol = state.get("futures_symbols", {}).get(s)
        if futures_symbol:
            funding += funding_paid(session, futures_symbol, units, funded_through, now)
    state["cash_usd"] -= funding
    state["funding_usd"] += funding
    state["funded_through"] = now.isoformat()

    panel = live_data.live_panel(live_data.Client(), decision_time, symbols)
    prediction = latest_prediction(panel, model)
    quotes = market(session, symbols)
    perps = quotes["perps"]
    fresh = ~np.isin(symbols, panel["stale_symbols"])
    sizable = np.array(
        [s in perps and perps[s]["step_eur"] <= COARSE_STEP_EUR for s in symbols]
    )
    eligible = np.isfinite(prediction) & fresh & sizable
    if eligible.sum() < MIN_UNIVERSE:
        raise SystemExit(
            f"Only {eligible.sum()} eligible coins at {decision_time}; data update "
            "looks broken, not trading"
        )

    values = positions_value(state, perps)
    equity = state["cash_usd"] + sum(values.values())
    mids = {s: p["mid"] for s, p in perps.items()}
    trades, ic = [], np.nan
    due = state["last_rebalance"] is None or (
        decision_time - pd.Timestamp(state["last_rebalance"])
        >= pd.Timedelta(days=REBALANCE_DAYS) - pd.Timedelta(hours=1)
    )
    if due or force_rebalance:
        if state["rebalance_signal"]:
            ic = rank_ic(state["rebalance_signal"], state["rebalance_mids"], mids)
        weights = target_weights(state, symbols, prediction, eligible, perps)
        trades = rebalance(state, session, symbols, weights, perps, equity, now)
        append_csv(TRADES_PATH, trades)
        fees = sum(t["fee_usd"] for t in trades)
        state["fees_usd"] += fees
        state["last_rebalance"] = decision_time.isoformat()
        state["rebalance_signal"] = {
            s: float(prediction[j]) for j, s in enumerate(symbols) if eligible[j]
        }
        state["rebalance_mids"] = {s: mids[s] for s in state["rebalance_signal"]}
        # Kept positions without a quote keep their old futures symbol
        known = state.get("futures_symbols", {})
        state["futures_symbols"] = {
            s: perps[s]["futures_symbol"] if s in perps else known[s]
            for s in state["units"]
        }
        values = positions_value(state, perps)
        equity = state["cash_usd"] + sum(values.values())

    longs = sum(v for v in values.values() if v > 0)
    shorts = -sum(v for v in values.values() if v < 0)
    # What closing everything at the touch (plus fees) would leave
    liquidation = state["cash_usd"] + sum(
        u
        * (perps[s]["bid"] if u > 0 else perps[s]["ask"])
        * (1 - TAKER_FEE * np.sign(u))
        for s, u in state["units"].items()
        if s in perps
    )
    usd_per_eur = quotes["usd_per_eur"]
    append_csv(
        EQUITY_PATH,
        [
            {
                "time": now.isoformat(),
                "decision_time": decision_time.isoformat(),
                "equity_usd": equity,
                "liquidation_usd": liquidation,
                "equity_eur": equity / usd_per_eur,
                "usd_per_eur": usd_per_eur,
                "long_usd": longs,
                "short_usd": shorts,
                "n_long": sum(v > 0 for v in values.values()),
                "n_short": sum(v < 0 for v in values.values()),
                "funding_usd": funding,
                "fees_usd": sum(t["fee_usd"] for t in trades),
                "rebalanced": bool(trades) or due or force_rebalance,
                "trades": len(trades),
                "rank_ic": ic,
                "eligible_coins": int(eligible.sum()),
                "stale": ";".join(panel["stale_symbols"]),
                "positions": ";".join(
                    f"{s}:{v / equity:+.3f}"
                    for s, v in sorted(values.items(), key=lambda kv: -kv[1])
                ),
            }
        ],
    )
    state["last_step"] = decision_time.isoformat()
    state["prices_usd"] = {s: mids[s] for s in state["units"] if s in mids} | {
        s: p
        for s, p in state["prices_usd"].items()
        if s in state["units"] and s not in mids
    }
    save_state(state)

    pnl = equity / state["capital_usd"] - 1
    print(
        f"{decision_time:%Y-%m-%d %H:%M} UTC | equity ${equity:,.2f} ({pnl:+.2%}) | "
        f"long ${longs:,.2f} / short ${shorts:,.2f} | funding ${funding:+.4f} | "
        + (f"rebalanced: {len(trades)} trades" if trades else "no rebalance")
        + (f" | last week's rank IC {ic:+.3f}" if np.isfinite(ic) else "")
    )
    if panel["stale_symbols"]:
        print(f"  stale data (excluded today): {panel['stale_symbols']}")


def report() -> None:
    state = load_state()
    equity = pd.read_csv(EQUITY_PATH, parse_dates=["time"])
    trades = pd.read_csv(TRADES_PATH) if TRADES_PATH.exists() else pd.DataFrame()
    last = equity.iloc[-1]
    days = (equity["time"].iloc[-1] - pd.Timestamp(state["created"])).days
    print(
        f"Since {state['created'][:10]} ({days} days, {len(equity)} steps, "
        f"{int(equity['rebalanced'].sum())} rebalances):"
    )
    print(
        f"  equity ${last['equity_usd']:,.2f} "
        f"({last['equity_usd'] / state['capital_usd'] - 1:+.2%} in USD), "
        f"€{last['equity_eur']:,.2f}; liquidation ${last['liquidation_usd']:,.2f}"
    )
    print(
        f"  fees ${state['fees_usd']:,.2f}, funding paid ${state['funding_usd']:+,.2f}"
        + (
            f", slippage ${trades['slippage_usd'].sum():,.2f}, traded "
            f"${trades['value_usd'].sum():,.0f}"
            if len(trades)
            else ""
        )
    )
    ics = equity["rank_ic"].dropna()
    if len(ics):
        t = ics.mean() / ics.std() * np.sqrt(len(ics)) if len(ics) > 1 else np.nan
        print(
            f"  weekly rank IC: mean {ics.mean():+.3f} over {len(ics)} weeks (t {t:+.1f})"
        )
    print(f"  positions: {last['positions']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fit", help="Fit and save the frozen model")
    init_parser = commands.add_parser("init", help="Create the paper account")
    init_parser.add_argument("--capital-eur", type=float, default=100)
    step_parser = commands.add_parser("step", help="Daily update (and rebalance)")
    step_parser.add_argument(
        "--force-rebalance",
        action="store_true",
        help="Rebalance now even if the week is not over",
    )
    commands.add_parser("report", help="Performance since the start")
    args = parser.parse_args()
    if args.command == "fit":
        fit()
    elif args.command == "init":
        init(args.capital_eur)
    elif args.command == "step":
        step(args.force_rebalance)
    else:
        report()


if __name__ == "__main__":
    main()
