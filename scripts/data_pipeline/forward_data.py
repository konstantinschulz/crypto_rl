"""Forward data after the dataset: coin panel and frozen-model predictions.

The 1-minute dataset and the derivatives archive end on 2026-01-31, and the
paper-trading model (data/paper/model.npz) was fit on all of it. Everything
after that is data no model or backtest has seen. This script rebuilds the
same inputs for --start → --end from Binance's public archive and scores
them with the frozen model:

1. `download`: spot 1-minute klines from data.binance.vision (monthly files,
   daily files for a month not yet published), verified against the
   archive's checksums, one parquet per coin in data/forward/klines/. The
   derivatives come from
   `download_binance_derivatives.py --output-dir data/forward/derivatives`.
2. `panel`: the coin panel over the whole range, built with the paper
   trader's code path (`live_data.panel_from_bars`: HTF columns computed over
   the downloaded bars, then `coin_panel.coin_features`). The parity check of
   live_data.py showed that 24 days of history reproduce the full panel's
   features, so --start should be a month or more before the first decision
   that matters.
3. `predict`: the frozen ridge's predictions for every decision time, saved
   in the format of `signal_walk_forward.py --save-predictions` (key
   "ridge"), so the backtests read them unchanged.

4. `refit`: a walk-forward ridge instead of the frozen one, refit every
   --refit-days on all data before each refit (the full panel through
   2026-01-31 plus the forward panel), exactly as `paper_trade.fit` fits:
   hourly rows, 7-day simple excess target trimmed at 0.5/99.5%, purged by
   the horizon. Fixed on 2026-12-03 before running: refits on 2026-02-01 and
   every 90 days after (the research walk-forward's interval); 30 days is a
   sensitivity check only. The first refit sees the frozen model's training
   data, so its predictions must equal `predict`'s until the second refit.
   Before 2026-02-01 the frozen predictions are copied (the signal's EMA
   only needs a few days of warm-up).

Usage:
    .conda/bin/python scripts/data_pipeline/forward_data.py download
    .conda/bin/python scripts/data_pipeline/forward_data.py panel
    .conda/bin/python scripts/data_pipeline/forward_data.py predict
    .conda/bin/python scripts/data_pipeline/forward_data.py refit --refit-days 90
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# scripts/, so the sibling folders import as packages
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trading import live_data

from data_pipeline import coin_panel
from data_pipeline.download_binance_derivatives import (
    KLINE_COLUMNS,
    download,
    file_date,
    list_archive,
    read_zip_csv,
    to_utc,
)

repo_root = Path(__file__).resolve().parents[2]
FORWARD_DIR = repo_root / "data" / "forward"
KLINES_DIR = FORWARD_DIR / "klines"
RAW_DIR = FORWARD_DIR / "raw"
DERIVATIVES_DIR = FORWARD_DIR / "derivatives"
PANEL_PATH = repo_root / "data" / "coin_panel_15m_forward.npz"
PREDICTIONS_PATH = repo_root / "data" / "predictions" / "preds_h7_forward.npz"
START, END = "2025-11-01", "2026-11-30"


def model_symbols() -> list[str]:
    with np.load(live_data.PAPER_MODEL_PATH) as f:
        return [str(s) for s in f["symbols"]]


def spot_keys(
    session: requests.Session, symbol: str, start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, str]:
    """Archive keys (→ ETag) covering [start, end]: monthly files, then daily
    files for the days no monthly file covers yet."""
    monthly = {
        key: etag
        for key, etag in list_archive(
            session, f"data/spot/monthly/klines/{symbol}/1m/"
        ).items()
        if start <= file_date(key, "monthly") + pd.offsets.MonthEnd(0)
        and file_date(key, "monthly") <= end
    }
    covered_until = max(
        (file_date(k, "monthly") + pd.offsets.MonthEnd(0) for k in monthly),
        default=start - pd.Timedelta(days=1),
    )
    keys = dict(monthly)
    if covered_until < end:
        daily = list_archive(session, f"data/spot/daily/klines/{symbol}/1m/")
        keys.update(
            {
                key: etag
                for key, etag in daily.items()
                if covered_until < file_date(key, "daily") <= end
            }
        )
    return keys


def download_spot(start: pd.Timestamp, end: pd.Timestamp, workers: int) -> None:
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))
    KLINES_DIR.mkdir(parents=True, exist_ok=True)
    for symbol in model_symbols():
        if (KLINES_DIR / f"{symbol}.parquet").exists():
            continue  # done in an earlier run; delete the file to refetch
        keys = spot_keys(session, symbol, start, end)
        if not keys:
            print(f"{symbol}: no spot files in range (delisted?)", flush=True)
            continue
        paths = {key: RAW_DIR / key for key in keys}
        with ThreadPoolExecutor(workers) as pool:
            futures = [
                pool.submit(download, session, key, etag, paths[key])
                for key, etag in keys.items()
            ]
            for future in futures:
                future.result()
        frames = []
        for key in sorted(keys):
            f = read_zip_csv(paths[key], KLINE_COLUMNS)
            f.index = to_utc(f["open_time"])
            frames.append(f[["open", "high", "low", "close", "volume"]])
        bars = pd.concat(frames).astype(np.float32)
        bars.index.name = "open_time_dt"
        bars = bars[~bars.index.duplicated()].sort_index()
        bars = bars[
            (bars.index >= start.tz_localize("UTC"))
            & (bars.index < (end + pd.Timedelta(days=1)).tz_localize("UTC"))
        ]
        bars.to_parquet(KLINES_DIR / f"{symbol}.parquet")
        print(
            f"{symbol}: {len(keys)} files, {len(bars)} bars, "
            f"{bars.index[0]:%Y-%m-%d} → {bars.index[-1]:%Y-%m-%d %H:%M}",
            flush=True,
        )


def build_panel(start: pd.Timestamp, end: pd.Timestamp) -> None:
    symbols = model_symbols()

    def load_bars(symbol):
        path = KLINES_DIR / f"{symbol}.parquet"
        if not path.exists():
            return None
        return live_data.with_htf(pd.read_parquet(path))

    decision_time = live_data.latest_decision_time(
        (end + pd.Timedelta(days=1) - pd.Timedelta(minutes=1)).tz_localize("UTC")
    )
    window_days = (decision_time - start.tz_localize("UTC")).days
    panel = live_data.panel_from_bars(
        load_bars, symbols, decision_time, DERIVATIVES_DIR, window_days
    )
    derivatives, derivative_names = panel.pop("derivatives")
    np.savez(
        PANEL_PATH,
        **panel,
        derivatives=derivatives,
        derivative_names=np.array(derivative_names),
    )
    print(
        f"Saved {PANEL_PATH}: {panel['close'].shape[0]} decision times "
        f"{panel['decision_times'][0]} → {panel['decision_times'][-1]}, "
        f"{panel['tradable'][-1].sum()} coins tradable at the end"
    )


def load_forward_panel() -> dict:
    with np.load(PANEL_PATH) as f:
        return {k: f[k] for k in f.files}


def predict() -> None:
    from signal_research import signal_probe
    from signal_research.signal_walk_forward import standardize

    panel = load_forward_panel()
    model = dict(np.load(live_data.PAPER_MODEL_PATH, allow_pickle=True))
    assert list(panel["symbols"]) == [str(s) for s in model["symbols"]]
    derivatives = (panel["derivatives"], [str(n) for n in panel["derivative_names"]])
    features, names = coin_panel.model_features(panel, derivatives)
    assert names == list(model["feature_names"]), "features differ from the model's"
    n_times, n_coins, _ = features.shape
    x = standardize(features.reshape(-1, len(names)), model["mean"], model["std"])
    ridge = signal_probe.ridge_predict(x, model["weights"]).reshape(n_times, n_coins)
    ridge = np.where(panel["tradable"], ridge, np.nan).astype(np.float32)
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        PREDICTIONS_PATH,
        symbols=panel["symbols"],
        decision_times=panel["decision_times"],
        ridge=ridge,
    )
    print(
        f"Saved {PREDICTIONS_PATH}: model trained through "
        f"{model['trained_through']}, {np.isfinite(ridge).sum(1).mean():.0f} "
        "coins with a prediction per time on average"
    )


def refit_predictions_path(refit_days: int) -> Path:
    return PREDICTIONS_PATH.with_name(f"preds_h7_forward_refit{refit_days}.npz")


def combined_panel() -> tuple[dict, dict, int]:
    """The full panel (2022 → 2026-01-31) continued by the forward panel.

    Returns the combined panel with its derivatives features under
    "derivatives" (array) and "derivative_names", the forward panel, and the
    forward row where the combined panel continues (the seam).
    """
    full = coin_panel.load_panel(include_holdout=True)
    full_derivatives, derivative_names = coin_panel.derivatives_features(full)
    forward = load_forward_panel()
    assert list(forward["symbols"]) == list(full["symbols"])
    assert [str(n) for n in forward["derivative_names"]] == derivative_names
    seam = int(np.searchsorted(forward["decision_times"], full["decision_times"][-1]))
    seam += forward["decision_times"][seam] == full["decision_times"][-1]
    step = np.diff(
        np.concatenate(
            [full["decision_times"][-1:], forward["decision_times"][seam : seam + 1]]
        )
    )[0]
    assert step == np.timedelta64(coin_panel.DECISION_MINUTES, "m"), step
    keys = ["decision_times", "close", "features", "lag_returns", "norm_vol"]
    keys += ["tradable", "macro"]
    panel = {k: np.concatenate([full[k], forward[k][seam:]]) for k in keys}
    for k in ("symbols", "feature_names", "lag_names", "macro_names"):
        panel[k] = full[k]
    panel["derivatives"] = np.concatenate(
        [full_derivatives, forward["derivatives"][seam:]]
    )
    panel["derivative_names"] = derivative_names
    return panel, forward, seam


def combined_funding() -> pd.DataFrame:
    """Binance funding settlements, the dataset's archive plus the forward one."""
    frames = [
        pd.read_parquet(directory / "funding.parquet")
        for directory in (coin_panel.DERIVATIVES_DIR, DERIVATIVES_DIR)
    ]
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(["symbol", "time"])
        .sort_values(["symbol", "time"])
        .reset_index(drop=True)
    )


def refit(refit_days: int, first_refit: str = "2026-02-01") -> None:
    """Walk-forward ridge over the forward period (see the module docstring)."""
    from signal_research import signal_probe
    from signal_research.signal_walk_forward import standardization_stats, standardize

    panel, forward, seam = combined_panel()
    derivatives = panel.pop("derivatives")
    derivative_names = panel.pop("derivative_names")
    features, names = coin_panel.model_features(panel, (derivatives, derivative_names))
    del derivatives
    n_times, n_coins, _ = features.shape

    horizon_rows = 7 * coin_panel.ROWS_PER_DAY  # paper_trade.HORIZON_DAYS
    stride = 4
    tradable = panel["tradable"]
    forward_log = coin_panel.forward_log_returns(panel["close"], horizon_rows)
    has_forward = tradable & np.isfinite(forward_log)
    target = coin_panel.cross_sectional_demean(np.expm1(forward_log), has_forward)
    usable = tradable & np.isfinite(target)

    # Combined row of each forward-panel row
    offset = len(panel["decision_times"]) - (len(forward["decision_times"]) - seam)
    combined_of_forward = np.arange(len(forward["decision_times"])) - seam + offset
    with np.load(PREDICTIONS_PATH) as f:
        frozen = f["ridge"].astype(np.float64)
    predictions = frozen.copy()
    starts = np.arange(
        int(np.searchsorted(panel["decision_times"], np.datetime64(first_refit))),
        n_times,
        refit_days * coin_panel.ROWS_PER_DAY,
    )
    for period_start in starts:
        period_end = min(period_start + refit_days * coin_panel.ROWS_PER_DAY, n_times)
        train_times = np.arange(0, period_start - horizon_rows, stride)
        train_mask = usable[train_times]
        x = features[train_times][train_mask]
        y = target[train_times][train_mask]
        low, high = np.percentile(y, [0.5, 99.5])
        y = np.clip(y, low, high)
        mean, std = standardization_stats(x)
        x = standardize(x, mean, std)
        coins_per_time = int(np.median(train_mask.sum(1)))
        weights = signal_probe.fit_ridge(
            x, y, (horizon_rows // stride + 1) * coins_per_time
        )
        del x
        period = features[period_start:period_end].reshape(-1, len(names))
        out = signal_probe.ridge_predict(standardize(period, mean, std), weights)
        rows = np.where(
            (combined_of_forward >= period_start) & (combined_of_forward < period_end)
        )[0]
        predictions[rows] = out.reshape(-1, n_coins)[
            combined_of_forward[rows] - period_start
        ]
        print(
            f"refit at {panel['decision_times'][period_start]}: {len(y)} training rows "
            f"through {panel['decision_times'][train_times[-1]]}, predicts to "
            f"{panel['decision_times'][period_end - 1]}",
            flush=True,
        )
        if period_start == starts[0]:
            same = np.isfinite(frozen[rows]) & forward["tradable"][rows]
            diff = np.abs(predictions[rows][same] - frozen[rows][same]).max()
            print(f"  first refit vs frozen model: max |difference| {diff:.2e}")

    predictions = np.where(forward["tradable"], predictions, np.nan)
    path = refit_predictions_path(refit_days)
    np.savez(
        path,
        symbols=forward["symbols"],
        decision_times=forward["decision_times"],
        ridge=predictions.astype(np.float32),
    )
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["download", "panel", "predict", "refit"])
    parser.add_argument("--refit-days", type=int, default=90)
    parser.add_argument("--start", default=START, help="First day (UTC)")
    parser.add_argument("--end", default=END, help="Last day (UTC)")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if args.command == "download":
        download_spot(start, end, args.workers)
    elif args.command == "panel":
        build_panel(start, end)
    elif args.command == "predict":
        predict()
    else:
        refit(args.refit_days)


if __name__ == "__main__":
    main()
