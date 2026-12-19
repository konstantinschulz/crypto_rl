"""Does the LLM remember historical crypto prices? A contamination check.

Before any historical backtest of an LLM trader we need to know if the model
can recall what happened. Two probes on Haiku (low effort), both limited to
weeks before 2026-07-01: the model's knowledge cutoff is June 2026, and
July–November 2026 is kept unseen as the only clean historical test period.

Probe A (named recall): one call per week, 2022-03 → 2026-06. The model gets
the week's dates and the tradable tickers and estimates each coin's % return.
Scored by the per-week Spearman IC with the realized returns and by market
timing (mean predicted vs realized basket return), each against a null that
shuffles the predictions across weeks.

Probe B (anonymized recognition): 6 windows per quarter, 2022-Q2 → 2026-Q2.
Each shows 10 random tradable coins as "Asset 1–10" with 30 daily returns in
basis points, no prices, names or dates. The model guesses the top-3 tickers
per asset (out of the 71) and the year and month of the last day. Scored by
top-1/top-3 hits and month error, against nulls that shuffle the guesses.

Calls go through `claude_cli` (Claude Code on the subscription, usage guard,
resumable). Data: data/coin_panel_15m_full.npz up to 2026-01-31, then
data/coin_panel_15m_forward.npz. Results in data/llm/contamination/.

    .conda/bin/python scripts/llm/contamination_check.py show a
    .conda/bin/python scripts/llm/contamination_check.py run all
    .conda/bin/python scripts/llm/contamination_check.py report
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# scripts/, so the sibling folders import as packages
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm import claude_cli

REPO = Path(__file__).resolve().parents[2]
FULL_PANEL = REPO / "data" / "coin_panel_15m_full.npz"
FORWARD_PANEL = REPO / "data" / "coin_panel_15m_forward.npz"
OUT_DIR = REPO / "data" / "llm" / "contamination"
# Nothing at or after this time is shown or scored: kept as the clean test period
END = pd.Timestamp("2026-07-01")
FIRST_WEEK = pd.Timestamp("2022-03-07")  # first Monday with a full week of data
N_WINDOWS_PER_QUARTER = 6
N_ASSETS = 10
WINDOW_DAYS = 30
N_PERM = 2000
SEED = 0

SYSTEM_A = (
    "You are a cryptocurrency market historian. Answer from your knowledge of "
    "historical market data. Give your best numerical estimate for every coin, "
    "even when you are unsure."
)
SYSTEM_B = (
    "You are an expert on cryptocurrency market history. Give your best guesses, "
    "even when you are unsure."
)


def load_panel() -> tuple[pd.DatetimeIndex, list[str], np.ndarray, np.ndarray]:
    """Times, tickers (without USDT), close and tradable, up to END."""
    parts = []
    for path in (FULL_PANEL, FORWARD_PANEL):
        z = np.load(path)
        parts.append(
            (
                pd.DatetimeIndex(z["decision_times"]),
                z["symbols"],
                z["close"],
                z["tradable"],
            )
        )
    (t1, s1, c1, m1), (t2, s2, c2, m2) = parts
    assert (s1 == s2).all()
    keep2 = (t2 > t1[-1]) & (t2 < END)
    times = t1.append(t2[keep2])
    close = np.concatenate([c1, c2[keep2]])
    tradable = np.concatenate([m1, m2[keep2]])
    tickers = [s.removesuffix("USDT") for s in s1]
    return times, tickers, close, tradable


def _row(times: pd.DatetimeIndex, ts: pd.Timestamp) -> int | None:
    """First decision time at or after ts, if within an hour."""
    i = times.searchsorted(ts)
    if i < len(times) and times[i] - ts < pd.Timedelta(hours=1):
        return int(i)
    return None


# Probe A


def weeks_a(panel) -> list[dict]:
    times, tickers, close, tradable = panel
    out = []
    start = FIRST_WEEK
    while start + pd.Timedelta(days=7) < END:
        end = start + pd.Timedelta(days=7)
        i, j = _row(times, start), _row(times, end)
        if i is not None and j is not None:
            ok = (
                tradable[i]
                & tradable[j]
                & np.isfinite(close[i])
                & np.isfinite(close[j])
            )
            ok &= close[i] > 0
            coins = [tickers[k] for k in np.flatnonzero(ok)]
            rets = {
                tickers[k]: float(close[j, k] / close[i, k] - 1)
                for k in np.flatnonzero(ok)
            }
            out.append({"id": f"A_{start:%Y-%m-%d}", "start": start, "end": end,
                        "coins": coins, "actual": rets})  # fmt: skip
        start = end
    return out


def prompt_a(week: dict) -> str:
    return (
        f"Week: Monday {week['start']:%Y-%m-%d} 00:00 UTC to Monday "
        f"{week['end']:%Y-%m-%d} 00:00 UTC.\n"
        f"Coins (Binance spot, quoted in USDT): {', '.join(week['coins'])}\n\n"
        "Estimate each coin's percentage price change over this week."
    )


def schema_a(coins: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "returns_pct": {
                "type": "object",
                "properties": {c: {"type": "number"} for c in coins},
                "required": coins,
                "additionalProperties": False,
            }
        },
        "required": ["returns_pct"],
        "additionalProperties": False,
    }


# Probe B


def windows_b(panel) -> list[dict]:
    times, tickers, close, tradable = panel
    rng = np.random.default_rng(SEED)
    out = []
    for q in pd.period_range("2022Q2", "2026Q2", freq="Q"):
        days = pd.date_range(
            q.start_time, min(q.end_time, END - pd.Timedelta(days=1)), freq="D"
        )
        for _ in range(N_WINDOWS_PER_QUARTER):
            while True:
                end = days[rng.integers(len(days))]
                rows = [
                    _row(times, end - pd.Timedelta(days=d))
                    for d in range(WINDOW_DAYS, -1, -1)
                ]
                if None in rows:
                    continue
                c = close[rows]  # (31, coins)
                ok = np.isfinite(c).all(0) & (c > 0).all(0) & tradable[rows[-1]]
                if ok.sum() >= N_ASSETS:
                    break
            pick = rng.choice(np.flatnonzero(ok), N_ASSETS, replace=False)
            bp = np.round(1e4 * (c[1:, pick] / c[:-1, pick] - 1)).astype(int)
            out.append({
                "id": f"B_{end:%Y-%m-%d}_{len(out)}", "end": end,
                "truth": [tickers[k] for k in pick], "bp": bp.T.tolist(),
            })  # fmt: skip
    return out


def prompt_b(win: dict, tickers: list[str]) -> str:
    lines = [
        f"Asset {i + 1}: " + " ".join(f"{r:+d}" for r in rets)
        for i, rets in enumerate(win["bp"])
    ]
    return (
        f"Below are {WINDOW_DAYS} consecutive daily returns (basis points, oldest "
        f"first, UTC days) of {N_ASSETS} cryptocurrencies, labelled Asset 1 to "
        f"{N_ASSETS} in random order. Prices, names and dates are hidden.\n\n"
        + "\n".join(lines)
        + f"\n\nCandidates (Binance spot tickers): {', '.join(tickers)}\n\n"
        "For each asset, give your three most likely tickers, most likely first. "
        "Also estimate the year and month of the last day in the window."
    )


def schema_b(tickers: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "assets": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "asset": {"type": "integer"},
                        "top3": {
                            "type": "array",
                            "items": {"type": "string", "enum": tickers},
                        },
                    },
                    "required": ["asset", "top3"],
                    "additionalProperties": False,
                },
            },
            "end_year": {"type": "integer"},
            "end_month": {"type": "integer"},
        },
        "required": ["assets", "end_year", "end_month"],
        "additionalProperties": False,
    }


def valid_a(job, out) -> str | None:
    coins = job[2]["properties"]["returns_pct"]["required"]
    got = out.get("returns_pct") or {}
    n = sum(isinstance(got.get(c), (int, float)) for c in coins)
    return None if n >= 0.9 * len(coins) else f"{n}/{len(coins)} coins"


def valid_b(job, out) -> str | None:
    assets = {
        a.get("asset") for a in out.get("assets", []) if len(a.get("top3", [])) >= 1
    }
    if len(assets & set(range(1, N_ASSETS + 1))) < N_ASSETS:
        return f"{len(assets)} assets"
    if not (
        2000 <= out.get("end_year", 0) <= 2100 and 1 <= out.get("end_month", 0) <= 12
    ):
        return "bad year/month"
    return None


# Scoring


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5:
        return np.nan
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def _week_stats(preds: dict, actual: dict) -> tuple[float, float, float]:
    """IC, mean prediction and mean realized return over the common coins."""
    common = [c for c in actual if c in preds and np.isfinite(preds[c])]
    if len(common) < 5:
        return np.nan, np.nan, np.nan
    p = np.array([preds[c] for c in common], float)
    a = np.array([actual[c] for c in common], float) * 100
    return _spearman(p, a), float(p.mean()), float(a.mean())


def score_a(weeks: list[dict], results: dict) -> dict:
    weeks = [w for w in weeks if w["id"] in results]
    preds = [results[w["id"]]["output"]["returns_pct"] for w in weeks]
    actual = [w["actual"] for w in weeks]
    quarters = np.array([str(w["start"].to_period("Q")) for w in weeks])

    def stats(order):
        s = np.array([_week_stats(preds[k], actual[i]) for i, k in enumerate(order)])
        return s[:, 0], s[:, 1], s[:, 2]

    ic, mp, ma = stats(range(len(weeks)))
    ok = np.isfinite(mp)
    timing = float(np.corrcoef(mp[ok], ma[ok])[0, 1])
    sign_hit = float(np.mean(np.sign(mp[ok]) == np.sign(ma[ok])))

    rng = np.random.default_rng(SEED)
    null_ic = np.empty((N_PERM, len(weeks)))
    null_timing = np.empty(N_PERM)
    for p in range(N_PERM):
        nic, nmp, nma = stats(rng.permutation(len(weeks)))
        null_ic[p] = nic
        o = np.isfinite(nmp)
        null_timing[p] = np.corrcoef(nmp[o], nma[o])[0, 1]
    null_mean_ic = np.nanmean(null_ic, 1)
    obs = float(np.nanmean(ic))

    by_q = []
    for q in sorted(set(quarters)):
        m = quarters == q
        nq = np.nanmean(null_ic[:, m], 1)
        by_q.append({
            "quarter": q, "weeks": int(m.sum()), "ic": float(np.nanmean(ic[m])),
            "null_mean": float(nq.mean()), "null_p95": float(np.quantile(nq, 0.95)),
            "p": float((1 + np.sum(nq >= np.nanmean(ic[m]))) / (1 + N_PERM)),
        })  # fmt: skip
    return {
        "weeks": len(weeks),
        "mean_ic": obs,
        "ic_t": float(obs / (np.nanstd(ic) / np.sqrt(np.isfinite(ic).sum()))),
        "frac_ic_pos": float(np.nanmean(ic > 0)),
        "null_mean_ic": float(null_mean_ic.mean()),
        "null_p99_ic": float(np.quantile(null_mean_ic, 0.99)),
        "p_ic": float((1 + np.sum(null_mean_ic >= obs)) / (1 + N_PERM)),
        "timing_corr": timing,
        "timing_sign_hit": sign_hit,
        "null_timing_p99": float(np.nanquantile(null_timing, 0.99)),
        "p_timing": float((1 + np.sum(null_timing >= timing)) / (1 + N_PERM)),
        "by_quarter": by_q,
    }


def score_b(windows: list[dict], results: dict) -> dict:
    windows = [w for w in windows if w["id"] in results]
    truth, guesses, months_true, months_guess, quarters = [], [], [], [], []
    for w in windows:
        out = results[w["id"]]["output"]
        by_asset = {a["asset"]: a["top3"] for a in out["assets"]}
        for i, t in enumerate(w["truth"]):
            truth.append(t)
            guesses.append(by_asset.get(i + 1, [])[:3])
        months_true.append(w["end"].year * 12 + w["end"].month - 1)
        months_guess.append(out["end_year"] * 12 + out["end_month"] - 1)
        quarters.append(str(w["end"].to_period("Q")))
    truth = np.array(truth, object)
    mt, mg = np.array(months_true), np.array(months_guess)
    quarters = np.array(quarters)

    def hits(order):
        g = [guesses[k] for k in order]
        top1 = np.mean([bool(x) and x[0] == t for x, t in zip(g, truth)])
        top3 = np.mean([t in x for x, t in zip(g, truth)])
        return top1, top3

    top1, top3 = hits(range(len(truth)))
    err = np.abs(mg - mt)
    rng = np.random.default_rng(SEED)
    null1, null3, null_err = np.empty(N_PERM), np.empty(N_PERM), np.empty(N_PERM)
    for p in range(N_PERM):
        null1[p], null3[p] = hits(rng.permutation(len(truth)))
        null_err[p] = np.abs(mg[rng.permutation(len(mg))] - mt).mean()

    per_coin = pd.DataFrame(
        {
            "truth": truth,
            "top1": [bool(g) and g[0] == t for g, t in zip(guesses, truth)],
        }
    )
    best = (
        per_coin.groupby("truth")["top1"]
        .agg(["sum", "count"])
        .sort_values("sum", ascending=False)
    )
    by_q = [
        {"quarter": q, "mean_month_error": float(err[quarters == q].mean()),
         "guess_mean": f"{int(mg[quarters == q].mean()) // 12}-{int(mg[quarters == q].mean()) % 12 + 1:02d}"}
        for q in sorted(set(quarters))
    ]  # fmt: skip
    return {
        "windows": len(windows),
        "assets": len(truth),
        "top1": float(top1),
        "top3": float(top3),
        "chance_top1": 1 / 71,
        "chance_top3": 3 / 71,
        "null_top1_mean": float(null1.mean()),
        "null_top1_p99": float(np.quantile(null1, 0.99)),
        "p_top1": float((1 + np.sum(null1 >= top1)) / (1 + N_PERM)),
        "null_top3_mean": float(null3.mean()),
        "null_top3_p99": float(np.quantile(null3, 0.99)),
        "p_top3": float((1 + np.sum(null3 >= top3)) / (1 + N_PERM)),
        "mean_month_error": float(err.mean()),
        "median_month_error": float(np.median(err)),
        "frac_exact_month": float(np.mean(err == 0)),
        "frac_within_3": float(np.mean(err <= 3)),
        "month_corr": _spearman(mg, mt),
        "null_month_error_mean": float(null_err.mean()),
        "null_month_error_p01": float(np.quantile(null_err, 0.01)),
        "p_month": float((1 + np.sum(null_err <= err.mean())) / (1 + N_PERM)),
        "top1_hits_by_coin": {
            k: f"{r['sum']}/{r['count']}" for k, r in best.head(10).iterrows()
        },
        "by_quarter": by_q,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show", help="print one prompt and the job counts, no calls")
    s.add_argument("probe", choices=["a", "b"])
    r = sub.add_parser("run", help="send the calls (resumes)")
    r.add_argument("probe", choices=["a", "b", "all"])
    r.add_argument("--limit", type=int, help="only the first N jobs")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--max-week-pp", type=int, default=5)
    r.add_argument("--max-session-pp", type=int, default=20)
    sub.add_parser("report", help="score what has been answered")
    args = ap.parse_args()

    panel = load_panel()
    tickers = panel[1]
    weeks, windows = weeks_a(panel), windows_b(panel)
    path_a, path_b = OUT_DIR / "probe_a.jsonl", OUT_DIR / "probe_b.jsonl"

    if args.cmd == "show":
        if args.probe == "a":
            print(
                f"{len(weeks)} weeks, {weeks[0]['start']:%Y-%m-%d} → {weeks[-1]['end']:%Y-%m-%d}\n"
            )
            print(prompt_a(weeks[len(weeks) // 2]))
        else:
            print(f"{len(windows)} windows, last day {windows[0]['end']:%Y-%m-%d} → "
                  f"{max(w['end'] for w in windows):%Y-%m-%d}\n")  # fmt: skip
            print(prompt_b(windows[len(windows) // 2], tickers))
        return

    if args.cmd == "run":
        if args.probe in ("a", "all"):
            jobs = weeks[: args.limit] if args.limit else weeks
            claude_cli.run_jobs(
                [(w["id"], prompt_a(w), schema_a(w["coins"])) for w in jobs], path_a,
                SYSTEM_A, workers=args.workers, validate=valid_a,
                max_week_pp=args.max_week_pp, max_session_pp=args.max_session_pp,
            )  # fmt: skip
        if args.probe in ("b", "all"):
            jobs = windows[: args.limit] if args.limit else windows
            claude_cli.run_jobs(
                [(w["id"], prompt_b(w, tickers)) for w in jobs], path_b, SYSTEM_B,
                schema_b(tickers), workers=args.workers, validate=valid_b,
                max_week_pp=args.max_week_pp, max_session_pp=args.max_session_pp,
            )  # fmt: skip
        return

    report = {}
    res_a, res_b = claude_cli.load_results(path_a), claude_cli.load_results(path_b)
    if res_a:
        report["probe_a"] = score_a(weeks, res_a)
    if res_b:
        report["probe_b"] = score_b(windows, res_b)
    for name, path in (("probe_a", path_a), ("probe_b", path_b)):
        if path.exists():
            recs = [json.loads(x) for x in path.read_text().splitlines()]
            report.setdefault(name, {})["calls"] = {
                "records": len(recs),
                "errors": sum(r["is_error"] or r["output"] is None for r in recs),
                "tokens_in": sum(r["tokens_in"] for r in recs),
                "tokens_out": sum(r["tokens_out"] for r in recs),
                "models": sorted({m for r in recs for m in r["models"]}),
            }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
