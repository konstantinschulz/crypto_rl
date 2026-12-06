"""Hedged Kraken strategy: the long spot book plus a short perpetual-futures leg.

The frozen long-only strategy (kraken_backtest.py --variant 2 7 0.5, with the
€100 small-account limits of paper trading) beats its basket by a little but
carries the full market: −52%/yr in the 2025 holdout, −20% in its first paper
month. Shorting perps against it takes the market out and leaves (roughly)
the excess return. This script tests three hedges, fixed on 2026-12-02 before
any result was seen:

- basket: short the equal-weight basket of the coins with a perp (the ideal
  hedge of the benchmark the signal was chosen against; 60+ short positions,
  impractical for €100 but the cleanest test)
- btc: short BTC only (one position, practical; leaves the alt-vs-BTC spread)
- bottom: short the bottom quarter by the same signal, with the same exit
  band and weight cap as the long side (doubles the use of the signal; the
  short side was never tested before)

Accounting, per € of capital, fixed in advance:

- the short is dollar-neutral to the invested long value, reset weekly
- it is margined at --leverage (default 3×): of €100, €75 buys spot and €25
  is collateral, which earns nothing; the long book runs with the €75
  account's limits (max value/€6 holdings, no orders below €5)
- perp costs: Kraken Futures taker fee (--perp-fee, 0.05%) plus half the
  coin's median Kraken spot spread, on the traded short notional
- funding: Binance USDⓈ-M history (data/binance_derivatives/), which shorts
  receive when positive and pay when negative; Kraken's funding differs but
  follows the same market. A coin counts as shortable from its first funding
  print. Perp returns are the spot returns (basis ignored).
- optimistic: the weekly re-split between spot and collateral is free, and
  intra-week liquidations are not simulated. The report counts the weeks in
  which the short leg's loss (daily closes) used up --margin-alarm of the
  collateral; those are the weeks a real account would have been liquidated
  or had to top up.

All of this data was seen before (the holdout is used up), so the numbers
are an honest check of the design, not unbiased evidence; forward data since
2026-02-01 and paper trading remain the real test.

--forward runs the same on the data after the dataset (2026-02 →, built by
scripts/data_pipeline/forward_data.py and scored by the frozen paper-trading model): data
no model or backtest has seen. --kraken-perps limits the shorts to the coins
with a perpetual on Kraken Futures (a list copied from Kraken's site; it is
today's list, applied to the past as well).

Usage:
    .conda/bin/python scripts/signal_research/hedge_backtest.py \
        --predictions data/predictions/preds_h7_full.npz
    .conda/bin/python scripts/signal_research/hedge_backtest.py --forward --leverage 2 \
        --kraken-perps docs/kraken_coins_with_perpetual_futures.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# scripts/, so the sibling folders import as packages
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline import coin_panel
from trading import kraken_costs

from signal_research.kraken_backtest import (
    banded_backtest,
    daily_zscore,
    ema,
    net_of_costs,
    select_weights,
)
from signal_research.spike_economics import EVALUATION_START

HALF_LIFE, REBALANCE_DAYS, TOP, EXIT, CAP = 2, 7, 0.25, 0.5, 1.5
CAPITAL_EUR, MIN_ORDER_EUR, MIN_POSITION_EUR, EUR_USD = 100.0, 5.0, 6.0, 1.11
PER_YEAR = 365 / REBALANCE_DAYS
HEDGES = ["basket", "btc", "bottom"]
FORWARD_START = "2026-02-01"
# The paper trader's daily decision (the training grid's 01:27 UTC row)
DECISION_TIME_OF_DAY = np.timedelta64(87, "m")


def kraken_perp_symbols(path: Path) -> set[str]:
    """Spot symbols (BTCUSDT) of the coins listed in a copy of Kraken
    Futures' market page: a ticker is the line before a "Perp" line."""
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    return {
        f"{lines[i - 1]}USDT"
        for i in range(1, len(lines))
        if lines[i] == "Perp" and lines[i - 1].isalnum()
    }


def period_funding(
    symbols: list[str], starts: np.ndarray, days: int, directory: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Funding summed over (t, t + days] per period and coin, and whether
    the coin had a perp at t (first funding print at or before t; for the
    forward data, whose files start late in 2025, any print before t)."""
    funding = pd.read_parquet(directory / "funding.parquet")
    funding["time"] = funding["time"].dt.tz_convert(None).astype("datetime64[ns]")
    ends = starts + np.timedelta64(days, "D")
    total = np.zeros((len(starts), len(symbols)))
    listed = np.zeros((len(starts), len(symbols)), dtype=bool)
    for j, symbol in enumerate(symbols):
        rows = funding[funding.symbol == symbol].sort_values("time")
        if rows.empty:
            continue
        times = rows["time"].to_numpy()
        cumulative = np.concatenate([[0.0], np.cumsum(rows["last_funding_rate"])])
        total[:, j] = (
            cumulative[np.searchsorted(times, ends, side="right")]
            - cumulative[np.searchsorted(times, starts, side="right")]
        )
        listed[:, j] = times[0] <= starts
    return total, listed


def summary(name: str, returns: np.ndarray, extra: str = "") -> str:
    wealth = np.cumsum(returns)
    drawdown = np.max(np.maximum.accumulate(np.concatenate([[0], wealth]))[1:] - wealth)
    vol = returns.std(ddof=1) * np.sqrt(PER_YEAR)
    mean = returns.mean() * PER_YEAR
    t = returns.mean() / (returns.std(ddof=1) + 1e-12) * np.sqrt(len(returns))
    return (
        f"{name:<22} {mean:+6.1%}/yr (t {t:+4.1f})  vol {vol:5.1%}  "
        f"total {np.expm1(wealth[-1]):+7.1%}  max drawdown {-np.expm1(-drawdown):5.1%}"
        + extra
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--predictions",
        default=None,
        help="7-day walk-forward npz (full panel); --forward defaults to the "
        "frozen model's forward predictions",
    )
    parser.add_argument(
        "--forward",
        action="store_true",
        help="The data after the dataset (scripts/data_pipeline/forward_data.py)",
    )
    parser.add_argument(
        "--start", default=None, help="First rebalance (forward: 2026-02-01)"
    )
    parser.add_argument(
        "--kraken-perps",
        type=Path,
        default=None,
        help="Short only coins in this copy of Kraken Futures' market list",
    )
    parser.add_argument("--leverage", type=float, default=3.0)
    parser.add_argument("--perp-fee", type=float, default=0.0005)
    parser.add_argument(
        "--margin-alarm",
        type=float,
        default=0.8,
        help="Share of the collateral lost intra-week that counts as liquidated",
    )
    args = parser.parse_args()
    long_share = args.leverage / (args.leverage + 1)

    if args.forward:
        from data_pipeline import forward_data

        panel = forward_data.load_forward_panel()
        predictions = args.predictions or forward_data.PREDICTIONS_PATH
        funding_dir = forward_data.DERIVATIVES_DIR
        start = np.datetime64(args.start or FORWARD_START, "m")
    else:
        if args.predictions is None:
            parser.error("--predictions is required without --forward")
        panel = coin_panel.load_panel(include_holdout=True)
        predictions = args.predictions
        funding_dir = coin_panel.DERIVATIVES_DIR
        start = np.datetime64(args.start or EVALUATION_START, "m")
    symbols = list(panel["symbols"])
    times = panel["decision_times"]
    costs = kraken_costs.load_costs().set_index("symbol")
    on_kraken = np.array([s in costs.index for s in symbols])
    half_spread = np.array([costs.spread_bp.get(s, np.nan) / 2e4 for s in symbols])
    perp_cost = args.perp_fee + np.nan_to_num(
        half_spread, nan=np.nanmedian(half_spread)
    )
    tradable = panel["tradable"] & on_kraken
    rows_per_day = coin_panel.ROWS_PER_DAY
    horizon = REBALANCE_DAYS * rows_per_day

    if args.forward:
        # From the panel's start, so the signal's EMA warms up before `start`
        day_rows = np.where(
            (times - times.astype("datetime64[D]")) == DECISION_TIME_OF_DAY
        )[0]
    else:
        first_row = int(np.searchsorted(times, EVALUATION_START))
        day_rows = np.arange(first_row, len(times), rows_per_day)
    close = pd.DataFrame(panel["close"].astype(np.float64)).ffill().to_numpy()
    holding = coin_panel.holding_returns(panel["close"], horizon)
    with np.load(predictions, allow_pickle=True) as f:
        assert list(f["symbols"]) == symbols and np.array_equal(
            f["decision_times"], times
        )
        zscores = daily_zscore(
            f["ridge"][day_rows].astype(np.float64), tradable[day_rows]
        )
    smoothed = ema(zscores, HALF_LIFE)
    steps = np.arange(
        np.searchsorted(times[day_rows], start), len(day_rows), REBALANCE_DAYS
    )
    steps = steps[day_rows[steps] + horizon < len(times)]
    rows = day_rows[steps]

    def long_book(capital: float) -> dict:
        result = banded_backtest(
            smoothed[steps],
            holding[rows],
            tradable[rows],
            TOP,
            EXIT,
            CAP,
            capital_eur=capital,
            min_order_eur=MIN_ORDER_EUR,
            min_position_eur=MIN_POSITION_EUR,
        )
        years = len(result["gross"]) / PER_YEAR
        net = net_of_costs(result, years, half_spread, capital, EUR_USD)
        result["net_log"] = result["basket"] + net["taker"]  # absolute, net
        result["excess_net"] = net["taker"]
        return result

    unhedged = long_book(CAPITAL_EUR)
    hedged_long = long_book(CAPITAL_EUR * long_share)
    assert np.array_equal(unhedged["active"], hedged_long["active"])
    active = hedged_long["active"]
    rows, signal = rows[active], smoothed[steps][active]
    period_times = times[rows]
    returns = np.nan_to_num(holding[rows])
    funding, listed = period_funding(symbols, period_times, REBALANCE_DAYS, funding_dir)
    shortable = tradable[rows] & listed & np.isfinite(holding[rows])
    if args.kraken_perps is not None:
        on_kraken_futures = np.isin(
            symbols, list(kraken_perp_symbols(args.kraken_perps))
        )
        print(
            f"Kraken Futures lists {on_kraken_futures.sum()} of the {len(symbols)} "
            f"coins: shorts limited to those; not listed: "
            f"{', '.join(s.removesuffix('USDT') for s, k in zip(symbols, on_kraken_futures) if not k)}"
        )
        shortable &= on_kraken_futures
    # Intra-week daily returns for the margin check: (periods, days, coins)
    daily_path = np.stack(
        [close[rows + k * rows_per_day] / close[rows] - 1 for k in range(1, 8)],
        axis=1,
    )
    daily_path = np.nan_to_num(daily_path)
    long_value = (
        CAPITAL_EUR
        * long_share
        * np.exp(np.concatenate([[0], np.cumsum(hedged_long["net_log"])[:-1]]))
    )
    btc = symbols.index("BTCUSDT")
    n_periods, n_coins = returns.shape
    print(
        f"{n_periods} weekly periods, {period_times[0]} → {period_times[-1]}; "
        f"leverage {args.leverage:.0f}× (long {long_share:.0%} of capital, "
        f"collateral {1 - long_share:.0%}); perp cost {args.perp_fee:.2%} + "
        f"half spread; median shortable coins {np.median(shortable.sum(1)):.0f}\n"
    )

    results = {"long only": unhedged["net_log"]}
    details = {}
    for hedge in HEDGES:
        shape = np.zeros((n_periods, n_coins))
        drifted_short = np.zeros(n_coins)
        for p in range(n_periods):
            if hedge == "basket":
                shape[p, shortable[p]] = 1.0 / shortable[p].sum()
            elif hedge == "btc":
                shape[p, btc] = 1.0
            else:
                coins = np.where(shortable[p] & np.isfinite(signal[p]))[0]
                weights = select_weights(
                    -signal[p],
                    coins,
                    drifted_short,
                    TOP,
                    EXIT,
                    CAP,
                    max_holdings=max(1, int(long_value[p] // MIN_POSITION_EUR)),
                )
                shape[p] = weights / weights.sum()
                grown = shape[p] * (1 + returns[p])
                drifted_short = grown / grown.sum()

        total = np.zeros(n_periods)
        funding_received = np.zeros(n_periods)
        alarms, worst = 0, 0.0
        previous = np.zeros(n_coins)
        for p in range(n_periods):
            invested = long_share * hedged_long["weights"][p].sum()
            short = invested * shape[p]
            cost = np.abs(short - previous) @ perp_cost
            long_simple = long_share * np.expm1(hedged_long["net_log"][p])
            short_pnl = -short @ returns[p] + short @ funding[p]
            simple = long_simple + short_pnl - cost
            total[p] = np.log1p(simple)
            funding_received[p] = short @ funding[p]
            # Short-leg loss on each day of the week vs the collateral
            loss = (daily_path[p] @ short).max() / (1 - long_share)
            worst = max(worst, loss)
            alarms += loss > args.margin_alarm
            previous = short * (1 + returns[p]) / (1 + simple)
        results[f"hedge: {hedge}"] = total
        details[hedge] = {
            "funding": funding_received,
            "alarms": alarms,
            "worst": worst,
        }

    everything = np.ones(n_periods, dtype=bool)
    if args.forward:
        subsets = [("All periods (forward data, never seen)", everything)]
    else:
        holdout = period_times >= np.datetime64(
            coin_panel.HOLDOUT_START.tz_convert(None)
        )
        subsets = [
            ("All periods", everything),
            ("Research period (before 2025-02-18)", ~holdout),
            ("Holdout year (2025-02-18 → 2026-01)", holdout),
        ]
    for label, mask in subsets:
        print(f"{label}, {mask.sum()} weeks; log returns per € of capital:")
        print("  " + summary("basket (free)", unhedged["basket"][mask]))
        for name, series in results.items():
            extra = ""
            if name.startswith("hedge"):
                info = details[name.split(": ")[1]]
                fund = info["funding"][mask].mean() * PER_YEAR
                extra = f"  funding {fund:+.1%}/yr"
                if mask is everything:
                    extra += (
                        f"  margin alarms {info['alarms']} "
                        f"(worst {info['worst']:.0%} of collateral)"
                    )
            print("  " + summary(name, series[mask], extra))
        print()

    unit = "M" if args.forward else "Y"
    years = period_times.astype(f"datetime64[{unit}]")
    names = ["basket (free)"] + list(results)
    series = {"basket (free)": unhedged["basket"], **results}
    print(
        f"By calendar {'month' if args.forward else 'year'} of the rebalance "
        "(total simple return):"
    )
    print(f"  {'period':<8}" + "".join(f"{n:>17}" for n in names))
    for year in np.unique(years):
        mask = years == year
        print(
            f"  {year!s:<8}"
            + "".join(f"{np.expm1(series[n][mask].sum()):>+17.1%}" for n in names)
        )
    print(
        f"\nReference: long-only net excess over the basket "
        f"{unhedged['excess_net'].mean() * PER_YEAR:+.1%}/yr; × {long_share:.0%} "
        f"(the capital share a hedged account keeps long) = "
        f"{unhedged['excess_net'].mean() * PER_YEAR * long_share:+.1%}/yr."
    )


if __name__ == "__main__":
    main()
