# Scripts

Command-line tools around the `crypto_rl` package, grouped by purpose. What
the research found so far, and what is still open, is in
[`../RESEARCH.md`](../RESEARCH.md). Every script's module docstring holds
its details and usage.

Run everything from the repository root with the project's environment:

```bash
.conda/bin/python scripts/<folder>/<script>.py --help
```

| Folder | Purpose |
| --- | --- |
| [`data_pipeline/`](data_pipeline) | Build the datasets: the 1-minute parquet's HTF columns, the 15-minute coin panel, Binance derivatives, and the forward data after the dataset |
| [`signal_research/`](signal_research) | Supervised cross-sectional signal research and the Kraken strategy backtests |
| [`trading/`](trading) | Paper trading on Kraken: the daily step, live Binance data, Kraken costs, Telegram notifications, the VM setup and its systemd units |
| [`rl/`](rl) | Experiment drivers for the PPO agent: Optuna, the reward ablation, the reference strategies |
| [`llm/`](llm) | LLM-driven trading experiments through Claude Code on the subscription |

## `data_pipeline/`

| Script | What it does |
| --- | --- |
| `preprocess_htf_indicators.py` | Adds the HTF columns (15m/1h EMA slopes, 24h regime) to the 1-minute parquet; see [`HTF_INDICATORS.md`](data_pipeline/HTF_INDICATORS.md) |
| `coin_panel.py` | 15-minute panel of all 71 coins (features, prices, tradable mask) from the parquet; the Binance derivatives features; `--include-holdout` builds the full panel |
| `download_binance_derivatives.py` | Binance USDⓈ-M metrics, funding and premium history from data.binance.vision (`--output-dir` for the forward data) |
| `forward_data.py` | Data after the dataset (2025-11 → 2026-11): `download` spot klines, build the `panel`, `predict` with the frozen paper model, `refit` a walk-forward ridge |

## `signal_research/`

| Script | What it does |
| --- | --- |
| `signal_probe.py` | Ridge/MLP probes from the agent's features to forward cross-sectional returns, per fold |
| `signal_walk_forward.py` | Monthly walk-forward of the cross-sectional signal on the coin panel (`--derivatives`, `--horizon-days`, `--save-predictions`) |
| `spike_economics.py` | Top-fraction backtest helpers and the model-free "spike" signals |
| `kraken_backtest.py` | Low-turnover portfolio constructions under Kraken costs (smoothing, weekly rebalance, exit band, weight cap, small-account limits); the frozen strategy's `select_weights` is shared with paper trading |
| `trend_filter.py` | 200-day trend filter on top of the frozen strategy (it failed) |
| `hedge_backtest.py` | The frozen strategy plus a short-perp leg (basket, BTC or bottom quarter); `--forward` runs it on the forward data, `--kraken-perps` limits shorts to Kraken's perps |
| `breakeven.py` | Long-short perp books at 1× for 5 signals × 5 horizons (1h → 7d), plain or with an exit band, under Kraken Futures costs: break-even cost per unit traded and net return |
| `robustness.py` | The best books from `breakeven.py` across rebalance phases, neighbouring settings, doubled costs, a €100 book, without their top coins, and against random placebo signals |

## `trading/`

Paper trading of the long-short perp book on Kraken Futures. The spot paper
trader (`paper_trade.py`, Oct–Dec 2026) was removed on 2026-12-07; it is in
git history.

| File | What it does |
| --- | --- |
| `perp_paper_trade.py` | The perp book (candidate A of `robustness.py`): `fit` the frozen model, `init` an account, run the daily `step`, print a `report`; data in `data/perp_paper/` |
| `live_data.py` | Binance REST data in the training format (spot klines, futures metrics, funding, premium) and the live coin panel; `--parity` checks it against the archives |
| `kraken_futures_costs.py` | Kraken Futures perpetuals (size steps, fee schedules) and order-book snapshots: spread, slippage of €5–1000 market orders, funding |
| `kraken_costs.py` | Kraken spot pairs, fee tiers and spreads; the cost model of the spot backtests (`kraken_backtest.py`, `hedge_backtest.py`, `trend_filter.py`) |
| `kraken_perps_min_position_sizes.py` | Minimum order sizes of Kraken Futures' perpetuals |
| `notify.py` | Telegram summary after each step and an alert when the step fails |
| `copy_from_vm.sh` | Copies the VM's `data/perp_paper` to `data/perp_paper_vm` (fill in the VM's address) |
| `systemd/` | User units: the daily step at 01:35 UTC and its failure alert |
| `vm/setup.sh` | Sets up (or, without arguments, updates) the trader on a 1 GB VM |
| `vm/README.md` | Operating it on the VM: install, update, list/pause/resume/remove timers, logs |

## `rl/`

| File | What it does |
| --- | --- |
| `run_large.sh` | The reference PPO run (`main.py` with the full settings) |
| `run_zero_fee_val.sh` | The zero-fee diagnostic run, scored on the validation slices |
| `optuna_search.py`, `run_optuna_workers.sh`, `prebuild_cache.py`, `reset_optuna.sh` | Optuna search over PPO hyperparameters with parallel CPU workers (build the caches first; `reset_optuna.sh` deletes the study and caches) |
| `reward_ablation.py`, `reference_strategies.py` | Reward ablation (ROADMAP P1-1) and rule-based reference strategies (P2-2); see [`EXPERIMENTS.md`](rl/EXPERIMENTS.md) |
| `print_profiling_results.py` | Prints a cProfile dump |
| `start_streamlit_server.sh` | Starts the training dashboard (`streamlit_dashboard.py`) |

## `llm/`

| File | What it does |
| --- | --- |
| `claude_cli.py` | Calls Claude through `claude -p` (the subscription, not the API: refuses to run with `ANTHROPIC_API_KEY` set), with answer validation, a resumable JSONL cache and a guard that stops when `/usage` rises too much |
| `contamination_check.py` | Does Haiku remember historical prices? Named weekly return recall (probe A) and recognition of anonymized windows (probe B), 2022-03 → 2026-06; July–November 2026 stays unseen |

## Imports between scripts

Each folder is a package. A script that needs code from another folder puts
`scripts/` on `sys.path` and imports by package:

```python
# scripts/, so the sibling folders import as packages
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline import coin_panel
from signal_research.kraken_backtest import select_weights
```

The scripts in `rl/` import only each other, by bare module name, since they
always run from their own folder. A script that needs the `crypto_rl`
package adds the repository root (`parents[2]`) to `sys.path` as well.
