# Research status

Last updated: 2026-12-19. This file records what has been tried, what came
out, and what is still open. [`ROADMAP.md`](ROADMAP.md) covers the RL
pipeline's bugs and fixes, and [`HYPERPARAMETER_RATIONALE.md`](HYPERPARAMETER_RATIONALE.md)
its settings. Scripts are indexed in [`scripts/README.md`](scripts/README.md).

## Summary

- **No tradable edge has been found.** The RL agent never beat the
  equal-weight basket, even with zero fees. The one supervised signal that
  survived EU trading costs in research (a 7-day ridge on price and
  derivatives features, traded weekly on Kraken) weakened in the 2025
  holdout. It then failed on fresh data: from February to November 2026 it
  lost 41% against the basket's 27%.
- **Retraining doesn't revive it.** A walk-forward ridge refit every 90 or
  30 days ranks coins no better than the frozen model (rank IC −0.02).
- **Shorting removes market risk, not the lack of edge.** A short perpetual
  leg cut the 2025 drawdown from about 60% to 10–18%. On the fresh data,
  the hedged versions ended between −2% and −12%.
- **Perps change the cost picture.** Kraken Futures costs ~12 bp per unit
  traded (vs ~90 bp on spot). A weekly long-short version of the same ridge
  made +0.32/yr (t 3.3) on 2023-01 → 2026-11, robust to phase, settings,
  doubled costs and placebos, but on data already used, and ~0 in 2025.
- **Status:** the long-short perp book (A) is paper-traded on the VM from
  2026-12-07 as the out-of-sample test. The spot paper trader was stopped
  and removed on 2026-12-07. Nothing justifies real money yet.

## Timeline

| Date | Question | Result | Code |
| --- | --- | --- | --- |
| 2026-10-16 | Is the reference PPO run valid? | No: evals ran on training data, the observation leaked the rewarded bar, and the critic was linear. Fixed under ROADMAP P0 | `ROADMAP.md` |
| 2026-10-20 | Does reward shaping matter? | Every arm lost money, mostly to fees. `excess_log_return` halves turnover and became the default; the drawdown term changes behavior but didn't help | `scripts/rl/reward_ablation.py` |
| 2026-10-21 | Do simple rules have an edge? | 1h momentum and trend rules beat the basket before fees; after 0.1% fees every rule loses 17–49% in 28 days | `scripts/rl/reference_strategies.py` |
| 2026-10-22 | CPU or GPU for PPO? | GPU for single runs; 8 CPU workers for Optuna (2,262 vs 1,437 steps/s), ~7 GB RAM | `HYPERPARAMETER_RATIONALE.md` |
| 2026-10-26 | Is there any edge without fees? | Optuna's best trial mainly trades least. At zero fees returns ≈ exposure × basket, so alpha ≈ 0 (pooled t 0.8). The bottleneck is the signal, not the fees | `scripts/rl/run_zero_fee_val.sh` |
| 2026-10-26 | Feature bug | Float32 rolling sums corrupted macd, btc_corr_60m and vwap_dev before `FEATURE_VERSION` 3. Every earlier RL run saw corrupted features | `crypto_rl/env/feature_utils.py` |
| 2026-10-26 | Do the agent's features predict returns? | 1h reversal is real (IC 0.03–0.055) but turns over 20×/day. At 24h, the IC is mostly a static coin ranking. On 70 coins with a simple-return target: IC +0.011, no monetizable edge | `scripts/signal_research/signal_probe.py`, `signal_walk_forward.py` |
| 2026-10-27 | Do Binance derivatives features help? | Yes, at first: the decile spread rose to t 2.4 (funding, open interest, long/short ratios) | `scripts/data_pipeline/download_binance_derivatives.py` |
| 2026-10-27 | Which venue? | The user is in the EU. MEXC and Binance are unavailable, so Kraken was chosen (0.40/0.80% maker/taker at the entry tier, ~10 bp spread). The strategy has to trade far less | `scripts/trading/kraken_costs.py` |
| 2026-10-28 | Can a low-turnover version pay Kraken's costs? | Research period: 7d ridge, top 25%, weekly, exit band, +0.42/yr net excess (t 2.8). Fold-3 holdout, used once: +0.16/yr (t 0.8), while the long-only book lost ~40% | `scripts/signal_research/kraken_backtest.py` |
| 2026-10-28 | Paper trading | The frozen strategy runs daily. Live features match training bit for bit (except btc_corr, r 0.9999). A €100 account holds ≤16 coins | `scripts/trading/paper_trade.py` (removed 2026-12-07, in git history) |
| 2026-11-02 | Deployment | Oracle free VM in Frankfurt (1 GB RAM), €100 paper account from 2026-11-03, Telegram summaries | `scripts/trading/vm/setup.sh`, `notify.py` |
| 2026-11-03 | Can a trend filter avoid bear markets? | No: a 200-day BTC filter cut returns from +36% to +16%/yr with the same 68% drawdown; altcoins fell while BTC stayed above its average | `scripts/signal_research/trend_filter.py` |
| 2026-12-02 | Does shorting help? (backtest 2023-01 → 2026-01) | Short basket/bottom quarter: drawdown 10–18% instead of 68%; holdout year −3 to −6%. BTC as a hedge fails. 3× leverage nearly liquidates; 2× is safe | `scripts/signal_research/hedge_backtest.py` |
| 2026-12-03 | Does it hold on fresh data? (Feb–Nov 2026, never seen) | No: rank IC −0.02 (t −0.9); long-only −41% vs basket −27%; hedged −3 to −7% | `scripts/data_pipeline/forward_data.py`, `hedge_backtest.py --forward` |
| 2026-12-03 | Is the model just stale? | No: refitting every 90 or 30 days gives the same IC (−0.020 / −0.022) and −2 to −12% hedged | `forward_data.py refit` |
| 2026-12-06 | Kraken perps: which horizon clears costs? (long-short at 1×, 2023-01 → 2026-11, all seen data) | Taker cost ~12 bp per unit traded (0.05% + half spread; 61 coins have perps). 1h/4h: real IC (+0.05) but break-even 1–2 bp, so −2 to −17/yr. 3–7 days with an exit band: ridge 7d +0.32/yr (t 3.3), −long/short ratio +0.15–0.22/yr (t ~2), −funding +0.11–0.13/yr (t ~1). Nearly everything is flat or negative in 2025; 50 combinations tried | `scripts/trading/kraken_futures_costs.py`, `scripts/signal_research/breakeven.py` |
| 2026-12-06 | Are the best perp books robust? | A (7d ridge, banded): positive in all 7 weekday phases (+0.16…+0.38/yr) and all 11 neighbouring settings; costs ×2 +0.29 (t 3.0); €100 book +0.30 (t 2.8); without its top 3 coins +0.24 (t 2.5); beats 100/100 placebos. B (1d −long/short ratio, banded): positive everywhere but rests on 3 coins (without them t 1.1). C (7d −funding): fails (t ≤ 1.2, top-10% variants lose) | `scripts/signal_research/robustness.py` |
| 2026-12-06 | Paper-trade A on Kraken perps | Started: rules frozen below, model fit on everything through 2026-11-30 (in-sample r 0.059), €100 at 1× | `scripts/trading/perp_paper_trade.py` |
| 2026-12-19 | Does an LLM (Haiku 5.5) remember historical prices? | Yes, when shown tickers and dates: weekly rank IC +0.14 (t 9.9, null +0.04), and its basket-return guess correlates 0.69 with the real one; strongest in 2025-Q2 → 2026-Q1 (+0.20…+0.27), gone in 2026-Q2 (−0.01). Anonymized 30-day windows: it can't date them (error 20 months, = chance); coin identity slightly above chance (top-1 3.9% vs 1.4%), mostly BTC/BNB/DOGE | `scripts/llm/contamination_check.py` |
| 2026-12-07 | Focus on perps | Spot paper trader stopped and removed from the VM and the repo (code in git history; the VM keeps its account in `data/paper/`, copied up to 2026-12-02 to `data/paper_vm/`) | `scripts/trading/vm/setup.sh` |

## Results in detail

### The Kraken low-turnover strategy (frozen 2026-10-28)

- **Strategy:**
  - 7-day ridge on 69 features: the agent's per-coin indicators, lag returns and Binance derivatives, each raw and demeaned across coins
  - signal smoothed with an EMA (half-life 2 days)
  - buy the top 25% of the ~64 coins tradable in EUR on Kraken, keep a holding while it ranks in the top 50%, cap weights at 1.5× equal
  - rebalance weekly with taker orders
- **Model:** fit once on 2022-02 → 2026-01 (`data/paper/model.npz`).

| Period | Basket | Strategy (net) | Excess | Signal |
| --- | --- | --- | --- | --- |
| Research 2023-01 → 2025-02 (selection period) | +42%/yr log | +84%/yr | +0.42/yr (t 2.8) | IC positive |
| Holdout 2025-02 → 2026-01 (used once) | −77%/yr | −72%/yr | +0.16/yr (t 0.8) | rank IC −0.02 |
| Forward 2026-02 → 2026-11 (fresh) | −27% total | −41% total | −26%/yr | rank IC −0.02 (t −0.9) |
| Paper trading 2026-11-03 → 12-02 | −20.8% | −19.6% | +1.2% (one month, noise) | — |

The edge came almost entirely from 2023–24, the period where the strategy
was chosen.

### Hedging with short perpetual futures (2× leverage, shorts on Kraken-listed perps)

| Period | Long only | Short basket | Short BTC | Short bottom quarter |
| --- | --- | --- | --- | --- |
| 2023-01 → 2026-01 (3× lev.) | +36%/yr, max drawdown 68% | +24%/yr, drawdown 10% | +4%/yr, drawdown 48% | +46%/yr, drawdown 18% |
| Forward Feb–Nov 2026, frozen model | −41% | −7% | −6% | −3% |
| Forward, refit every 90 days | −37% | −12% | −9% | −8% |

- **Liquidation risk:** at 3×, three weeks used ≥80% of the collateral. At
  2× the worst week used 57–68%.
- **Kraken Futures:** lists 57 of the 71 coins, with minimum sizes of
  ≤ €5 (mostly ~€0.10); see `docs/kraken_coins_with_perpetual_futures.txt`.

### Long-short perp book A: paper test (frozen 2026-12-06)

- **Model:** 7-day ridge, same 69 features and recipe as the walk-forward,
  fit once on 2022-02 → 2026-11-30 (`data/perp_paper/model.npz`). No refit
  until the review.
- **Book:** coins with a Kraken PF_ perp, fresh data and a size step ≤ €1.
  Weekly: long the top 20%, short the bottom 20% of raw predictions (≤10 per
  side), keep a holding while it ranks in its side's top 40%. 0.5 × equity
  per side (1× gross).
- **Simulation:** market orders through the live order book, 0.05% taker,
  Kraken's hourly funding, accounted in USD.
- **Review after 3 months (~2027-03-07, ~13 rebalances):** the net USD
  return. The backtest made +0.32/yr with a weekly sd of ~2.6%, so 13 weeks
  should give about +7% ± 9%: even a real edge ends negative ~20% of the
  time, and only a loss beyond ~−10% clearly contradicts it. The weekly
  rank IC is logged for information only; the backtest's mean IC was −0.003
  (the edge sits in the extreme coins, not the whole ranking). Real money
  (€100, 1×) only after a positive review.

### LLM contamination check (2026-12-19)

Before any LLM-trader backtest: can Claude Haiku 5.5 (stated cutoff June
2026; called through `claude -p` at low effort) recall what happened?
Results in `data/llm/contamination/report.json`.

- **Named recall (probe A, 225 weeks, 2022-03 → 2026-06):** given the week's
  dates and tickers, its guessed weekly returns rank the coins with IC
  +0.14 (75% of weeks positive; shuffled-week null +0.04, p99 +0.07). Its
  average guess tracks the basket's actual move (correlation 0.69, sign
  right in 74% of weeks). By quarter the IC peaks at +0.20…+0.27 in
  2025-Q2 → 2026-Q1 and drops to −0.01 in 2026-Q2: the knowledge that
  matters ends around March 2026, before the stated cutoff.
- **Anonymized windows (probe B, 102 windows × 10 coins):** with 30 daily
  returns in bp and no prices, names or dates, the month guess is no better
  than chance (mean error 20.1 vs 20.5 months, p 0.32); it guesses 2025 for
  almost everything. Top-1 coin identity is 3.9% (null 1.4%), top-3 10.2%
  (null 4.5%), mostly from low volatility (BTC 7/16, BNB 5/20).
- **Consequences:** a backtest that shows tickers and dates before ~2026-04
  measures memory, not skill. Anonymized windows did not reveal their dates,
  so they are usable for developing an LLM trader, though not as proof.
  With tickers, April–November 2026 looks clean for Haiku. A larger model
  probably remembers more, so rerun probe A before switching models.
- **Cost:** ~320 calls (2.0M input, 0.7M output tokens) used about 3 points
  of the Pro plan's 5-hour limit and 1 point of the weekly limit.

### Earlier findings that still hold

- **Fees and turnover decide everything at short horizons.** A rule that
  trades daily needs a gross edge of ~0.5/yr per 0.1% of fees.
- **Rank IC can mislead.** A model can order the typical coin well while
  the means, which a portfolio earns, are flat. Always check decile *mean*
  excess returns.
- **One backtest's P&L moves by ±0.3/yr** with the rebalance's time of day,
  so judge by IC and decile means across many periods.
- **Market timing has shown no consistent signal**, from simple features or
  trend rules.

## Data and evaluation hygiene

Every period up to 2026-11-30 has now been used for decisions:

| Data | Used for |
| --- | --- |
| 2022-01 → 2025-02-18 | Research and model selection (fold 1–2 test slices unsealed 2026-10-26) |
| 2025-02-18 → 2026-01-31 | Fold-3 holdout, used once for the frozen strategy (2026-10-28) |
| 2026-02-01 → 2026-11-30 | Forward test of the frozen strategy, refits and hedges (2026-12-03) |
| 2022-03 → 2026-06 | LLM contamination check (2026-12-19): Haiku's named weekly-return guesses were scored there, so 2026-Q2 is no longer unseen for LLM work. July–November 2026 was left out on purpose: the only stretch no LLM test has looked at |

An unbiased check of a new idea needs data from 2026-12-01 on, or
forward/paper trading.

## Where things are

- **Datasets** (gitignored):
  - `binance_spot_1m_last4y_single_htf.parquet` (1-minute bars, 2022 → 2026-01)
  - `data/coin_panel_15m.npz` (cut at the holdout), `data/coin_panel_15m_full.npz`
  - `data/coin_panel_15m_forward.npz` (2025-11 → 2026-11)
  - `data/binance_derivatives/`, `data/forward/`
  - `data/predictions/`: walk-forward and forward predictions
- **Paper trading:**
  - perps: the VM's account in `data/perp_paper/` (copy with
    `scripts/trading/copy_from_vm.sh`), the desktop's test account in
    `data/perp_paper/`; operations in `scripts/trading/vm/README.md`
  - spot (retired): the frozen model and a local account in `data/paper/`,
    the VM's account up to 2026-12-02 in `data/paper_vm/`
- **RL runs:** `logs/`, the Optuna study `optuna.db`.

## Open options

1. **Review the perp paper book** around 2027-03-07 by its frozen rule.
2. **A new signal idea**, written down and frozen before testing, judged on
   data after 2026-11-30. Examples not tried yet: other data sources, other
   horizons or vol-scaled targets, maker execution.
3. **Passive exposure** (an equal-weight basket or BTC, small) if the goal is
   crypto exposure rather than an edge. This is an investment decision, not a
   research result.
