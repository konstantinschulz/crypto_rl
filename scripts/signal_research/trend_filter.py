"""Trend filter for the Kraken strategy: hold cash in a downtrend.

The strategy is long-only, so it carries the full crypto market risk: in the
holdout year it beat the basket and still lost ~40%. This tests the classic
trend rule on top of the frozen strategy (kraken_backtest.py --variant 2 7
0.5, small-account limits as paper trading): at each weekly rebalance,
compare BTC's daily close with its 200-day simple moving average; leave the
market (sell everything for EUR) below SMA × (1 − buffer), come back above
SMA × (1 + buffer). Coin selection is unchanged; the filter only switches the
whole book in or out, and each switch pays taker fee + half spread on the
whole portfolio.

The rule was fixed before seeing results (2026-11-03): BTC, 200 days, 2%
buffer. The other lengths and the basket as trigger are reported for
robustness only, not to pick a winner. All history was seen before (the
holdout is used up), and it holds about two bear markets, so the evidence is
thin by nature.

Two tests:
- passive: the equal-weight Kraken basket, weekly, from the first date the
  200-day average exists (2022-09) — no model, so it covers more of 2022
- strategy: the frozen strategy, walk-forward predictions from 2023-01-16

Usage:
    .conda/bin/python scripts/signal_research/trend_filter.py --predictions preds_h7_full.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np

# scripts/, so the sibling folders import as packages
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline import coin_panel
from trading import kraken_costs

from signal_research.kraken_backtest import (
    banded_backtest,
    daily_zscore,
    ema,
    net_of_costs,
)
from signal_research.spike_economics import EVALUATION_START

# The frozen variant and paper trading's small-account limits
HALF_LIFE, REBALANCE_DAYS, TOP, EXIT, CAP = 2, 7, 0.25, 0.5, 1.5
CAPITAL_EUR, MIN_ORDER_EUR, MIN_POSITION_EUR, EUR_USD = 100.0, 5.0, 6.0, 1.11
PRIMARY = ("BTC", 200)
LENGTHS = [100, 150, 200, 250]
BUFFER = 0.02
PER_YEAR = 365 / REBALANCE_DAYS


def in_market(trend_close: np.ndarray, length: int, buffer: float) -> np.ndarray:
    """In (True) or out per day, from daily closes up to and including that
    day; hysteresis around the SMA. In until the SMA exists."""
    state = np.ones(len(trend_close), dtype=bool)
    current = True
    for t in range(len(trend_close)):
        if t + 1 >= length:
            sma = np.nanmean(trend_close[t + 1 - length : t + 1])
            if current and trend_close[t] < sma * (1 - buffer):
                current = False
            elif not current and trend_close[t] > sma * (1 + buffer):
                current = True
        state[t] = current
    return state


def filtered(returns: np.ndarray, exposure: np.ndarray, switch_cost: float) -> dict:
    """Weekly log returns when out of the market earn 0; switches cost."""
    switches = np.diff(exposure.astype(int), prepend=1) != 0
    out = np.where(exposure, returns, 0.0) + np.where(
        switches, np.log1p(-switch_cost), 0.0
    )
    return {"returns": out, "switches": int(switches.sum())}


def summary(name: str, returns: np.ndarray, exposure=None, switches=None) -> str:
    wealth = np.cumsum(returns)
    drawdown = np.max(np.maximum.accumulate(np.concatenate([[0], wealth]))[1:] - wealth)
    years = len(returns) / PER_YEAR
    text = (
        f"{name:<28} {returns.mean() * PER_YEAR:+7.1%}/yr  "
        f"total {np.expm1(wealth[-1]):+7.1%}  max drawdown {-np.expm1(-drawdown):6.1%}"
    )
    if exposure is not None:
        text += f"  in market {exposure.mean():4.0%}  switches {switches} ({switches / years:.1f}/yr)"
    return text


def by_year(times: np.ndarray, series: dict) -> None:
    years = times.astype("datetime64[Y]")
    print(f"    {'year':<6}" + "".join(f"{k:>14}" for k in series))
    for year in np.unique(years):
        rows = years == year
        print(
            f"    {year!s:<6}"
            + "".join(f"{np.expm1(v[rows].sum()):>+14.1%}" for v in series.values())
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--predictions", required=True, help="7-day walk-forward npz (full panel)"
    )
    parser.add_argument("--buffer", type=float, default=BUFFER)
    args = parser.parse_args()

    panel = coin_panel.load_panel(include_holdout=True)
    symbols = list(panel["symbols"])
    times = panel["decision_times"]
    costs = kraken_costs.load_costs().set_index("symbol")
    on_kraken = np.array([s in costs.index for s in symbols])
    half_spread = np.array([costs.spread_bp.get(s, np.nan) / 2e4 for s in symbols])
    _, taker_fee = kraken_costs.fee_rates(0)  # a €100 account stays in the entry tier
    switch_cost = taker_fee + np.nanmedian(half_spread)
    tradable = panel["tradable"] & on_kraken

    # Daily rows at the paper trader's time of day (the backtest's day rows)
    first_row = int(np.searchsorted(times, EVALUATION_START))
    day_rows = np.arange(
        first_row % coin_panel.ROWS_PER_DAY, len(times), coin_panel.ROWS_PER_DAY
    )
    close = panel["close"].astype(np.float64)
    holding = coin_panel.holding_returns(
        close, REBALANCE_DAYS * coin_panel.ROWS_PER_DAY
    )

    # Trend series: BTC, and the equal-weight Kraken basket's index
    btc = close[day_rows, symbols.index("BTCUSDT")]
    daily = coin_panel.holding_returns(close, coin_panel.ROWS_PER_DAY)[day_rows]
    daily_basket = np.array(
        [
            np.mean(d[t & np.isfinite(d)]) if (t & np.isfinite(d)).any() else 0.0
            for d, t in zip(daily, tradable[day_rows])
        ]
    )
    basket_index = np.exp(np.concatenate([[0], np.cumsum(np.log1p(daily_basket))[:-1]]))
    trends = {"BTC": btc, "basket": basket_index}
    exposures = {
        (name, length): in_market(series, length, args.buffer)
        for name, series in trends.items()
        for length in LENGTHS
    }
    print(
        f"Switch cost {switch_cost:.2%} of the portfolio (taker {taker_fee:.2%} + median "
        f"half spread); buffer ±{args.buffer:.0%}; rule fixed in advance: "
        f"{PRIMARY[0]} {PRIMARY[1]}-day SMA\n"
    )

    # --- passive: the basket, weekly, from the first 200-day SMA ---------
    weeks = np.arange(PRIMARY[1], len(day_rows), REBALANCE_DAYS)
    weeks = weeks[
        day_rows[weeks] + REBALANCE_DAYS * coin_panel.ROWS_PER_DAY < len(times)
    ]
    basket_weekly = np.array(
        [
            np.log1p(np.nanmean(holding[day_rows[w]][tradable[day_rows[w]]]))
            for w in weeks
        ]
    )
    week_times = times[day_rows[weeks]]
    print(f"Passive basket, {week_times[0]} → {week_times[-1]} ({len(weeks)} weeks):")
    print("  " + summary("basket, always in", basket_weekly))
    passive = {}
    for (name, length), state in exposures.items():
        result = filtered(basket_weekly, state[weeks], switch_cost)
        passive[(name, length)] = result["returns"]
        mark = "  ← rule" if (name, length) == PRIMARY else ""
        print(
            "  "
            + summary(
                f"basket, {name} {length}d filter",
                result["returns"],
                state[weeks],
                result["switches"],
            )
            + mark
        )
    by_year(
        week_times,
        {
            "always in": basket_weekly,
            "BTC 200d": passive[PRIMARY],
            "basket 200d": passive[("basket", 200)],
        },
    )

    # --- the frozen strategy ----------------------------------------------
    with np.load(args.predictions, allow_pickle=True) as f:
        assert list(f["symbols"]) == symbols and np.array_equal(
            f["decision_times"], times
        )
        zscores = daily_zscore(
            f["ridge"][day_rows].astype(np.float64), tradable[day_rows]
        )
    smoothed = ema(zscores, HALF_LIFE)
    steps = np.arange(
        np.searchsorted(times[day_rows], EVALUATION_START),
        len(day_rows),
        REBALANCE_DAYS,
    )
    steps = steps[
        day_rows[steps] + REBALANCE_DAYS * coin_panel.ROWS_PER_DAY < len(times)
    ]
    rows = day_rows[steps]
    result = banded_backtest(
        smoothed[steps],
        holding[rows],
        tradable[rows],
        TOP,
        EXIT,
        CAP,
        capital_eur=CAPITAL_EUR,
        min_order_eur=MIN_ORDER_EUR,
        min_position_eur=MIN_POSITION_EUR,
    )
    years = len(result["gross"]) / PER_YEAR
    net = net_of_costs(result, years, half_spread, CAPITAL_EUR, EUR_USD)
    strategy = result["basket"] + net["taker"]  # absolute, net of taker costs
    active_steps = steps[result["active"]]
    strategy_times = times[day_rows[active_steps]]
    print(
        f"\nFrozen strategy (€{CAPITAL_EUR:.0f}, taker costs), {strategy_times[0]} → {strategy_times[-1]}:"
    )
    print("  " + summary("basket, always in", result["basket"]))
    print("  " + summary("strategy, always in", strategy))
    strategy_filtered = {}
    for (name, length), state in exposures.items():
        out = filtered(strategy, state[active_steps], switch_cost)
        strategy_filtered[(name, length)] = out["returns"]
        mark = "  ← rule" if (name, length) == PRIMARY else ""
        print(
            "  "
            + summary(
                f"strategy, {name} {length}d filter",
                out["returns"],
                state[active_steps],
                out["switches"],
            )
            + mark
        )
    by_year(
        strategy_times,
        {
            "basket": result["basket"],
            "strategy": strategy,
            "+ BTC 200d": strategy_filtered[PRIMARY],
            "+ basket 200d": strategy_filtered[("basket", 200)],
        },
    )


if __name__ == "__main__":
    main()
