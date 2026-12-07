"""Robustness of the best long-short perp books from breakeven.py.

breakeven.py (2026-12-06) tried 50 signal × horizon × book combinations on
2023-01 → 2026-11 under Kraken Futures costs. Three looked positive after
taker costs. This script checks whether they survive small changes, all
fixed before running (2026-12-06):

- candidates: A = 7d ridge, banded; B = 1d −long/short ratio, banded;
  C = 7d −funding, plain
- phase: every start of the rebalance cycle (7 weekdays for 7d; 6 times of
  day, 4h apart, for 1d)
- neighbours: top 10/20/30% per side × plain or an exit band at 30/40/50%
- costs ×2
- a €100 book at 1×: at most 10 coins per side (€5 positions, Kraken's
  sizes allow it) and no coin whose size step exceeds €1
- concentration: the 3 coins with the largest gross P&L, and the result
  without them
- placebo: 100 random AR(1) signals with the real signal's period-to-period
  persistence, through the same book; how often chance beats the real net

A candidate counts as robust only if it stays positive across phases and
neighbours, survives doubled costs and the €100 book, does not rest on 3
coins, and beats ≥95% of its placebos. All data was seen before.

Usage:
    .conda/bin/python scripts/signal_research/robustness.py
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

from signal_research.breakeven import (
    HORIZONS_ROWS,
    START,
    TAKER_FEE,
    long_short,
    period_funding,
    t_stat,
    walk_forward_ridge,
)

CANDIDATES = {
    "A 7d ridge banded": ("ridge", "7d", 0.4),
    "B 1d long/short banded": ("long_short", "1d", 0.4),
    "C 7d funding plain": ("funding", "7d", None),
}
PHASE_STEP_ROWS = {"7d": 96, "1d": 16}
TOPS, BANDS = [0.1, 0.2, 0.3], [None, 0.3, 0.4, 0.5]
SMALL_BOOK_SIDE, COARSE_STEP_EUR = 10, 1.0
N_PLACEBOS = 100


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--placebos", type=int, default=N_PLACEBOS)
    parser.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    args = parser.parse_args()

    panel, _, _ = forward_data.combined_panel()
    symbols = [str(s) for s in panel["symbols"]]
    times = panel["decision_times"]
    perps = pd.read_csv(kraken_futures_costs.OUT_DIR / "perpetuals.csv")
    snapshots = pd.read_csv(kraken_futures_costs.SNAPSHOTS_PATH)
    per_coin = snapshots.groupby("symbol")[["slippage_bp_10eur", "size_step_eur"]]
    per_coin = per_coin.median()
    has_perp = np.isin(symbols, perps.symbol)
    cost = TAKER_FEE + per_coin.slippage_bp_10eur.reindex(symbols).to_numpy() / 1e4
    cost = np.nan_to_num(cost, nan=np.nanmax(cost))
    coarse = (per_coin.size_step_eur.reindex(symbols) > COARSE_STEP_EUR).to_numpy()
    tradable = panel["tradable"] & has_perp
    close = pd.DataFrame(panel["close"].astype(np.float64)).ffill().to_numpy()
    derivative_names = list(panel["derivative_names"])
    derivatives = panel.pop("derivatives")
    funding_table = forward_data.combined_funding()
    first = int(np.searchsorted(times, START))
    print(
        f"{snapshots.taken_at.nunique()} order-book snapshots; coarse size steps "
        f"(> €{COARSE_STEP_EUR:.0f}): "
        f"{', '.join(s.removesuffix('USDT') for s, c in zip(symbols, coarse) if c)}\n",
        flush=True,
    )

    # Full-row signals, so every phase can sample them
    signals = {}
    for name in {CANDIDATES[c][0] for c in args.candidates}:
        if name == "ridge":
            features, _ = coin_panel.model_features(
                panel, (derivatives, derivative_names)
            )
            horizon = HORIZONS_ROWS["7d"]
            forward_log = coin_panel.forward_log_returns(panel["close"], horizon)
            has_forward = panel["tradable"] & np.isfinite(forward_log)
            target = coin_panel.cross_sectional_demean(
                np.expm1(forward_log), has_forward
            )
            usable = panel["tradable"] & np.isfinite(target)
            signals[name] = walk_forward_ridge(features, target, usable, horizon, first)
            del features
        else:
            column = {"long_short": "long_short_ratio", "funding": "funding_7d"}[name]
            k = derivative_names.index(column)
            signals[name] = -derivatives[:, :, k].astype(np.float64)

    def inputs(horizon_name: str, phase_rows: int):
        horizon = HORIZONS_ROWS[horizon_name]
        rows = np.arange(first + phase_rows, len(times) - horizon, horizon)
        returns = close[rows + horizon] / close[rows] - 1
        funding = period_funding(
            funding_table, symbols, times[rows], times[rows + horizon]
        )
        return rows, returns, funding

    cache = {}

    def run(
        signal_name,
        horizon_name,
        band,
        phase=0,
        top=0.2,
        cost_scale=1.0,
        max_side=None,
        exclude=None,
        signal_override=None,
    ):
        key = (horizon_name, phase)
        if key not in cache:
            cache[key] = inputs(horizon_name, phase)
        rows, returns, funding = cache[key]
        eligible = tradable[rows]
        if exclude is not None:
            eligible = eligible & ~exclude
        signal = (
            signals[signal_name][rows] if signal_override is None else signal_override
        )
        result = long_short(
            signal,
            returns,
            eligible,
            funding,
            cost * cost_scale,
            band is not None,
            top=top,
            band=band if band is not None else top,
            max_side=max_side,
        )
        per_year = 365 * coin_panel.ROWS_PER_DAY / HORIZONS_ROWS[horizon_name]
        result["per_year"] = per_year
        result["net"] = result["net_taker"].mean() * per_year
        result["t"] = t_stat(result["net_taker"])
        result["times"] = times[rows][result["active"]]
        return result

    rng = np.random.default_rng(0)
    for candidate in args.candidates:
        signal_name, horizon_name, band = CANDIDATES[candidate]
        print(f"=== {candidate}", flush=True)
        base = run(signal_name, horizon_name, band)
        years = base["times"].astype("datetime64[Y]").astype(int) + 1970
        by_year = "  ".join(
            f"{y}: {base['net_taker'][years == y].mean() * base['per_year']:+.2f}"
            for y in np.unique(years)
        )
        print(
            f"  baseline: net {base['net']:+.2f}/yr (t {base['t']:+.1f}), gross "
            f"{base['gross'].mean() * base['per_year']:+.2f}, turnover "
            f"{base['turnover'].sum() / (len(base['gross']) / base['per_year']):.0f}/yr"
            f" | {by_year}"
        )

        horizon = HORIZONS_ROWS[horizon_name]
        phases = range(0, horizon, PHASE_STEP_ROWS[horizon_name])
        phase_nets = [
            run(signal_name, horizon_name, band, phase=ph)["net"] for ph in phases
        ]
        print(
            f"  phases ({len(phase_nets)}): "
            + " ".join(f"{v:+.2f}" for v in phase_nets)
            + f" | min {min(phase_nets):+.2f}, median {np.median(phase_nets):+.2f}"
        )

        grid = []
        for top in TOPS:
            for b in BANDS:
                if b is not None and b <= top:
                    continue
                r = run(signal_name, horizon_name, b, top=top)
                grid.append((top, b, r["net"], r["t"]))
        print("  neighbours (top, band → net/yr, t):")
        for top, b, net, t in grid:
            label = "plain" if b is None else f"band {b:.1f}"
            print(f"    top {top:.1f} {label:<9} {net:+.2f} (t {t:+.1f})")
        positive = sum(net > 0 for _, _, net, _ in grid)
        print(f"    positive in {positive} of {len(grid)}")

        doubled = run(signal_name, horizon_name, band, cost_scale=2.0)
        small = run(
            signal_name, horizon_name, band, max_side=SMALL_BOOK_SIDE, exclude=coarse
        )
        print(
            f"  costs ×2: {doubled['net']:+.2f}/yr (t {doubled['t']:+.1f}) | €100 book "
            f"(≤{SMALL_BOOK_SIDE}/side, no coarse coins): {small['net']:+.2f}/yr "
            f"(t {small['t']:+.1f})"
        )

        contribution = pd.Series(base["contribution"], index=symbols)
        top3 = contribution.abs().sort_values(ascending=False).index[:3]
        total = contribution.sum()
        without = run(
            signal_name, horizon_name, band, exclude=np.isin(symbols, list(top3))
        )
        print(
            "  largest gross P&L: "
            + ", ".join(
                f"{s.removesuffix('USDT')} {contribution[s] / total:+.0%}" for s in top3
            )
            + f" of the total | without them: {without['net']:+.2f}/yr (t {without['t']:+.1f})"
        )

        if args.placebos:
            rows = cache[(horizon_name, 0)][0]
            real = signals[signal_name][rows]
            finite = np.isfinite(real[1:]) & np.isfinite(real[:-1])
            ranked = pd.DataFrame(real).rank(axis=1).to_numpy()
            rho = np.corrcoef(ranked[1:][finite], ranked[:-1][finite])[0, 1]
            nets = []
            for _ in range(args.placebos):
                noise = rng.standard_normal(real.shape)
                for i in range(1, len(noise)):
                    noise[i] = rho * noise[i - 1] + np.sqrt(1 - rho**2) * noise[i]
                noise[~np.isfinite(real)] = np.nan
                nets.append(
                    run(signal_name, horizon_name, band, signal_override=noise)["net"]
                )
            nets = np.array(nets)
            print(
                f"  placebo (rho {rho:.2f}, {len(nets)} runs): net mean {nets.mean():+.2f}, "
                f"sd {nets.std():.2f}, p95 {np.percentile(nets, 95):+.2f}; real beats "
                f"{np.mean(nets < base['net']):.0%}"
            )
        print(flush=True)


if __name__ == "__main__":
    main()
