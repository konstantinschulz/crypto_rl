"""Break-even of long-short perpetual books by horizon, under Kraken Futures costs.

Question (2026-12-06): with perps (0.02% maker / 0.05% taker on Kraken Pro,
plus the spread) and shorting allowed, does any signal at any horizon earn
more per trade than it costs? Leverage multiplies the net result but cannot
change its sign, so everything here is at 1×: half the capital long, half
short.

Fixed before running (2026-12-06):

- data: the full panel continued by the forward panel (2023-01-16 →
  2026-11-30; `forward_data.combined_panel`). All of it has been seen
  before, so this is for learning, not unbiased evidence.
- universe: coins tradable in the panel that have a Kraken perpetual today
  (data/kraken_futures/perpetuals.csv)
- horizons (holding period = rebalance interval): 1h, 4h, 1d, 3d, 7d
- signals, each with its direction fixed in advance:
  - ridge: walk-forward ridge (all 69 features, target = the horizon's
    forward simple return over the basket), refit every 90 days on all
    earlier data, purged by the horizon, as `paper_trade.fit`
  - reversal: −(log return over the past horizon)
  - funding: −funding_7d (crowded longs pay, and tend to lag)
  - open interest: −oi_change_1d
  - long/short: −long_short_ratio (retail long crowding)
- portfolio: long the top 20%, short the bottom 20% of the eligible coins,
  0.5 of capital per side. "plain" rebuilds both sides each period;
  "banded" keeps a holding while it ranks in the top (bottom) 40%; new
  coins share what the sold ones free, kept coins stay at their drifted
  weight, and each side is rescaled to 0.5
- returns: spot closes as the perp price (basis ignored), funding from
  Binance (longs pay it, shorts receive it)
- costs per unit traded: taker = 0.05% + the coin's median half spread from
  data/kraken_futures/snapshots.csv (€10 orders); maker = 0.02% and no
  spread (optimistic: every limit order fills at its price)

For each signal × horizon × portfolio the report gives the mean rank IC, the
gross return per year, turnover per year, the break-even cost (gross per
unit traded, in bp), net per year at taker and maker cost (funding
included), its t-stat over non-overlapping periods, and net taker by year.
50 combinations are tried, so a few look good by chance; judge by
consistency across years and horizons.

Usage:
    .conda/bin/python scripts/signal_research/breakeven.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# scripts/, so the sibling folders import as packages
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline import coin_panel, forward_data
from trading import kraken_futures_costs

from signal_research import signal_probe
from signal_research.signal_walk_forward import standardization_stats, standardize

START = np.datetime64("2023-01-16T00:00")
HORIZONS_ROWS = {"1h": 4, "4h": 16, "1d": 96, "3d": 288, "7d": 672}
TOP, BAND = 0.2, 0.4
REFIT_DAYS = 90
TRAIN_STRIDE = 4
TAKER_FEE, MAKER_FEE = 0.0005, 0.0002
SIGNALS = ["ridge", "reversal", "funding", "open_interest", "long_short"]


def walk_forward_ridge(
    features: np.ndarray,
    target: np.ndarray,
    usable: np.ndarray,
    horizon: int,
    first: int,
) -> np.ndarray:
    """Ridge predictions from row ``first`` on, refit every REFIT_DAYS."""
    n_times, n_coins, n_features = features.shape
    out = np.full((n_times, n_coins), np.nan)
    step = REFIT_DAYS * coin_panel.ROWS_PER_DAY
    for start in range(first, n_times, step):
        end = min(start + step, n_times)
        train = np.arange(0, start - horizon, TRAIN_STRIDE)
        mask = usable[train]
        x, y = features[train][mask], target[train][mask]
        low, high = np.percentile(y, [0.5, 99.5])
        y = np.clip(y, low, high)
        mean, std = standardization_stats(x)
        x = standardize(x, mean, std)
        gap = (horizon // TRAIN_STRIDE + 1) * int(np.median(mask.sum(1)))
        weights = signal_probe.fit_ridge(x, y, gap)
        del x
        rows = features[start:end].reshape(-1, n_features)
        out[start:end] = signal_probe.ridge_predict(
            standardize(rows, mean, std), weights
        ).reshape(-1, n_coins)
    return out


def period_funding(
    funding: pd.DataFrame, symbols: list[str], starts: np.ndarray, ends: np.ndarray
) -> np.ndarray:
    """Funding summed over (start, end] per period and coin (0 without data)."""
    funding = funding.copy()
    funding["time"] = funding["time"].dt.tz_convert(None).astype("datetime64[ns]")
    out = np.zeros((len(starts), len(symbols)))
    for j, symbol in enumerate(symbols):
        rows = funding[funding.symbol == symbol]
        if rows.empty:
            continue
        times = rows["time"].to_numpy()
        cumulative = np.concatenate([[0.0], np.cumsum(rows["last_funding_rate"])])
        out[:, j] = (
            cumulative[np.searchsorted(times, ends, side="right")]
            - cumulative[np.searchsorted(times, starts, side="right")]
        )
    return out


def side_weights(
    order: np.ndarray,
    held: np.ndarray,
    n_side: int,
    banded: bool,
    band_fraction: float = BAND,
) -> np.ndarray:
    """Weights (summing to 1) of one side: ``order`` lists eligible coins best
    first, ``held`` the side's drifted weights (summing to 1 or 0)."""
    weights = np.zeros_like(held)
    if banded and held.sum() > 0:
        band = order[: max(n_side, round(len(order) * band_fraction))]
        kept = [c for c in band if held[c] > 0][:n_side]
    else:
        kept = []
    new = [c for c in order if c not in kept][: n_side - len(kept)]
    weights[kept] = held[kept]
    kept_total = weights.sum()
    if new:
        # New coins take an equal share; kept ones keep their drift, scaled
        share = 1.0 / n_side
        weights[new] = share
        if kept:
            weights[kept] *= (1.0 - share * len(new)) / kept_total
    return weights / weights.sum()


def long_short(
    signal: np.ndarray,
    returns: np.ndarray,
    eligible: np.ndarray,
    funding: np.ndarray,
    cost_taker: np.ndarray,
    banded: bool,
    top: float = TOP,
    band: float = BAND,
    max_side: int | None = None,
) -> dict:
    """Per-period gross return, traded weight and costs of the 1× book.

    ``top`` and ``band`` are the entry and exit fractions per side;
    ``max_side`` caps the coins per side (a small account's limit).
    """
    n_periods, n_coins = signal.shape
    gross = np.zeros(n_periods)
    funding_pnl = np.zeros(n_periods)
    traded = np.zeros((n_periods, n_coins))
    long_held = np.zeros(n_coins)
    short_held = np.zeros(n_coins)
    previous = np.zeros(n_coins)  # signed weights after drift, per € of capital
    active = np.zeros(n_periods, dtype=bool)
    ic = np.full(n_periods, np.nan)
    contribution = np.zeros(n_coins)  # gross P&L per coin
    for p in range(n_periods):
        ok = eligible[p] & np.isfinite(signal[p]) & np.isfinite(returns[p])
        coins = np.where(ok)[0]
        n_side = round(top * len(coins))
        if max_side is not None:
            n_side = min(n_side, max_side)
        if n_side < 2:
            continue
        active[p] = True
        order = coins[np.argsort(-signal[p][coins])]
        longs = side_weights(order, long_held, n_side, banded, band)
        shorts = side_weights(order[::-1], short_held, n_side, banded, band)
        weights = 0.5 * longs - 0.5 * shorts
        traded[p] = np.abs(weights - previous)
        r = np.nan_to_num(returns[p])  # weights are 0 where it is missing
        gross[p] = weights @ r
        contribution += weights * r
        funding_pnl[p] = -weights @ funding[p]
        ic[p] = np.corrcoef(rank(signal[p][coins]), rank(r[coins]))[0, 1]
        # Drift to the period's end, as a share of the book's value
        grown_long = longs * (1 + r)
        grown_short = shorts * (1 + r)
        long_held = grown_long / grown_long.sum()
        short_held = grown_short / grown_short.sum()
        value = 1.0 + gross[p]
        previous = (0.5 * grown_long - 0.5 * grown_short) / value
    cost_t = traded @ cost_taker
    cost_m = traded.sum(1) * MAKER_FEE
    return {
        "active": active,
        "gross": gross[active],
        "funding": funding_pnl[active],
        "turnover": traded.sum(1)[active],
        "net_taker": (gross + funding_pnl - cost_t)[active],
        "net_maker": (gross + funding_pnl - cost_m)[active],
        "ic": ic[active],
        "contribution": contribution,
    }


def rank(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(values)).astype(np.float64)


def t_stat(x: np.ndarray) -> float:
    return float(x.mean() / (x.std(ddof=1) + 1e-12) * np.sqrt(len(x)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--horizons", nargs="+", default=list(HORIZONS_ROWS))
    parser.add_argument("--signals", nargs="+", default=SIGNALS, choices=SIGNALS)
    parser.add_argument("--out", default=None, help="Optional CSV of the table")
    args = parser.parse_args()

    panel, _, _ = forward_data.combined_panel()
    symbols = [str(s) for s in panel["symbols"]]
    times = panel["decision_times"]
    perps = pd.read_csv(kraken_futures_costs.OUT_DIR / "perpetuals.csv")
    snapshots = pd.read_csv(kraken_futures_costs.SNAPSHOTS_PATH)
    half_spread_bp = snapshots.groupby("symbol")["slippage_bp_10eur"].median()
    has_perp = np.isin(symbols, perps.symbol)
    cost_taker = (
        TAKER_FEE + np.array([half_spread_bp.get(s, np.nan) for s in symbols]) / 1e4
    )
    cost_taker = np.nan_to_num(cost_taker, nan=np.nanmax(cost_taker))
    tradable = panel["tradable"] & has_perp
    close = pd.DataFrame(panel["close"].astype(np.float64)).ffill().to_numpy()
    derivative_names = list(panel["derivative_names"])
    derivatives = panel.pop("derivatives")
    funding_table = forward_data.combined_funding()
    first = int(np.searchsorted(times, START))
    print(
        f"{has_perp.sum()} of {len(symbols)} coins have a Kraken perp; "
        f"{times[first]} → {times[-1]}; taker cost median "
        f"{1e4 * np.median(cost_taker[has_perp]):.1f} bp per unit traded "
        f"({len(snapshots.taken_at.unique())} order-book snapshots), maker "
        f"{1e4 * MAKER_FEE:.0f} bp\n",
        flush=True,
    )

    features = None
    if "ridge" in args.signals:
        features, _ = coin_panel.model_features(panel, (derivatives, derivative_names))

    rows = []
    for horizon_name in args.horizons:
        horizon = HORIZONS_ROWS[horizon_name]
        per_year = 365 * coin_panel.ROWS_PER_DAY / horizon
        decision_rows = np.arange(first, len(times) - horizon, horizon)
        returns = close[decision_rows + horizon] / close[decision_rows] - 1
        funding = period_funding(
            funding_table, symbols, times[decision_rows], times[decision_rows + horizon]
        )
        eligible = tradable[decision_rows]
        signals = {}
        if "ridge" in args.signals:
            forward_log = coin_panel.forward_log_returns(panel["close"], horizon)
            has_forward = panel["tradable"] & np.isfinite(forward_log)
            target = coin_panel.cross_sectional_demean(
                np.expm1(forward_log), has_forward
            )
            usable = panel["tradable"] & np.isfinite(target)
            predictions = walk_forward_ridge(features, target, usable, horizon, first)
            signals["ridge"] = predictions[decision_rows]
        if "reversal" in args.signals:
            past = np.full_like(close, np.nan)
            past[horizon:] = np.log(close[horizon:] / close[:-horizon])
            signals["reversal"] = -past[decision_rows]
        for name, column in (
            ("funding", "funding_7d"),
            ("open_interest", "oi_change_1d"),
            ("long_short", "long_short_ratio"),
        ):
            if name in args.signals:
                k = derivative_names.index(column)
                signals[name] = -derivatives[decision_rows, :, k].astype(np.float64)

        for name, signal in signals.items():
            for banded in (False, True):
                result = long_short(
                    signal, returns, eligible, funding, cost_taker, banded
                )
                period_times = times[decision_rows][result["active"]]
                years = period_times.astype("datetime64[Y]").astype(int) + 1970
                turnover = result["turnover"].sum() / (len(result["gross"]) / per_year)
                gross = result["gross"].mean() * per_year
                row = {
                    "horizon": horizon_name,
                    "signal": name,
                    "book": "banded" if banded else "plain",
                    "ic": np.nanmean(result["ic"]),
                    "gross/yr": gross,
                    "turnover/yr": turnover,
                    "breakeven_bp": 1e4 * gross / turnover,
                    "funding/yr": result["funding"].mean() * per_year,
                    "taker/yr": result["net_taker"].mean() * per_year,
                    "taker_t": t_stat(result["net_taker"]),
                    "maker/yr": result["net_maker"].mean() * per_year,
                    "maker_t": t_stat(result["net_maker"]),
                }
                for year in range(2023, 2027):
                    mask = years == year
                    row[f"taker_{year}"] = (
                        result["net_taker"][mask].mean() * per_year
                        if mask.any()
                        else np.nan
                    )
                rows.append(row)
                print(
                    f"{horizon_name:>3} {name:<14} {row['book']:<6} IC {row['ic']:+.3f} "
                    f"gross {gross:+.2f}/yr turnover {turnover:6.0f}/yr "
                    f"break-even {row['breakeven_bp']:+5.1f} bp | taker "
                    f"{row['taker/yr']:+.2f} (t {row['taker_t']:+.1f}) maker "
                    f"{row['maker/yr']:+.2f} (t {row['maker_t']:+.1f})",
                    flush=True,
                )

    table = pd.DataFrame(rows)
    if args.out:
        table.to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\nAll combinations, by net taker per year:")
        print(
            table.sort_values("taker/yr", ascending=False).to_string(
                index=False, float_format=lambda v: f"{v:+.2f}"
            )
        )


if __name__ == "__main__":
    main()
