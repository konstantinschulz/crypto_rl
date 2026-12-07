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

| File | What it does |
| --- | --- |
| `paper_trade.py` | `fit` the frozen model, `init` an account, run the daily `step`, print a `report` |
| `perp_paper_trade.py` | The same commands for the long-short perp book (candidate A of `robustness.py`) on Kraken Futures, in `data/perp_paper/` |
| `live_data.py` | Binance REST data in the training format (spot klines, futures metrics, funding, premium) and the live coin panel; `--parity` checks it against the archives |
| `kraken_costs.py` | Kraken pairs, fee tiers and a spread snapshot (run daily before the step) |
| `kraken_futures_costs.py` | Kraken Futures perpetuals (size steps, fee schedules) and order-book snapshots: spread, slippage of €5–1000 market orders, funding |
| `kraken_perps_min_position_sizes.py` | Minimum order sizes of Kraken Futures' perpetuals |
| `notify.py` | Telegram summary after each step and an alert when the step fails |
| `copy_from_vm.sh` | Copies the VM's `data/paper` and `data/perp_paper` to `data/paper_vm` and `data/perp_paper_vm` (fill in the VM's address) |
| `systemd/` | User units: the daily spot step at 01:35 UTC, the perp step at 01:45 UTC, and their failure alerts |
| `vm/setup.sh` | Sets up (or, without arguments, updates) the paper trader on a 1 GB VM |

**After moving the scripts (2026-12-03), the VM needs one update:** its
installed units still call `scripts/paper_trade.py`. After `git pull` on the
VM, run `scripts/trading/vm/setup.sh` without arguments once; it rewrites the
units for the new paths and keeps the data and the paper account.

## `rl/`

| File | What it does |
| --- | --- |
| `run_large.sh` | The reference PPO run (`main.py` with the full settings) |
| `run_zero_fee_val.sh` | The zero-fee diagnostic run, scored on the validation slices |
| `optuna_search.py`, `run_optuna_workers.sh`, `prebuild_cache.py`, `reset_optuna.sh` | Optuna search over PPO hyperparameters with parallel CPU workers (build the caches first; `reset_optuna.sh` deletes the study and caches) |
| `reward_ablation.py`, `reference_strategies.py` | Reward ablation (ROADMAP P1-1) and rule-based reference strategies (P2-2); see [`EXPERIMENTS.md`](rl/EXPERIMENTS.md) |
| `print_profiling_results.py` | Prints a cProfile dump |
| `start_streamlit_server.sh` | Starts the training dashboard (`streamlit_dashboard.py`) |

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
