import os
from dataclasses import asdict, dataclass


@dataclass
class RLConfig:
    algorithm: str = "PPO"
    base_run_dir: str = os.path.abspath("logs")
    batch_size: int = 128
    budget_initial: float = 100.0
    checkpoint: bool = True
    chunks_dir: str = os.path.join(base_run_dir, "chunks")
    clear_cache: bool = False
    # PPO defaults from ROADMAP P2-4: SB3's lr 3e-4 and clip 0.2, and a
    # constant ent_coef (initial == final). Set ent_coef_final lower for a
    # linear decay over the whole run.
    clip_range: float = 0.2
    # Walk-forward folds (ROADMAP P2-3). Each fold has its own train / val /
    # test slices; results are reported as mean ± spread across folds.
    cv_folds: int = 3
    dashboard: bool = True
    dashboard_freq: int = 500  # Fast: Write JSON state
    data_cache_dir: str = os.path.join(os.path.abspath("data"), "memmap_cache")
    data_seed: int | None = 42
    # One-minute bars per agent decision (ROADMAP P2-1). The observation still
    # uses 1-minute features; the book is held between decisions. Env and PPO
    # steps (timesteps, n_steps, eval_freq, gamma) count decisions, while
    # episode_length, eval_length and window_size stay in bars.
    decision_interval: int = 15
    # Torch device for PPO: "auto" (CUDA if available), "cuda" or "cpu".
    # CUDA is faster for one run, but CPU is faster with several concurrent
    # workers, which time-slice the GPU (HYPERPARAMETER_RATIONALE.md).
    device: str = "auto"
    disable_logging: bool = False
    # Optional reward shaping, off by default (ROADMAP P1-1)
    drawdown_penalty_coef: float = 0.0
    ent_coef_final: float = 0.01
    ent_coef_initial: float = 0.01
    # how long you want average trades to be held; 1 week of 1-minute data = 10,080 steps
    episode_length: int = 10080
    eval_freq: int | str = "auto"
    # Evaluate a fixed, deterministic 2-week slice; 14 days * 1440 minutes = 20,160 steps
    eval_length: int = 20160
    # MEXC spot taker fee (HYPERPARAMETER_RATIONALE.md)
    fee_rate: float = 0.0005
    # Split of the final report in non-trial runs: "test", or "val" for
    # diagnostics that must not use up the test slice (ROADMAP P0-4)
    final_eval_split: str = "test"
    # Per decision: at 15-minute decisions, 1 / (1 - 0.99) = 100 steps ≈ 25 h
    gamma: float = 0.99
    learning_rate: float = 3e-4
    logs_dir: str = os.path.abspath("logs")
    # Largest target weight per asset; the top bin of the action space
    max_asset_allocation: float = 0.25
    max_checkpoints: int = 5
    n_envs: int = 9
    n_rows: int = 18000000  # 40000 18000000
    n_steps: int = 512
    net_arch_dim: int = 256
    # λ in the model-selection objective: excess log return over the
    # equal-weight basket − λ·maxDD on validation (ROADMAP P2-3). Used for
    # checkpoint ranking, Optuna pruning and the Optuna objective.
    objective_drawdown_coef: float = 0.5
    optuna_dir: str = os.path.join(logs_dir, "optuna")
    parquet_path: str | None = "binance_spot_1m_last4y_single_htf.parquet"
    # No-trade band: an asset is only traded when its target weight differs
    # from its current weight by at least this much (ROADMAP P1-3)
    rebalance_band: float = 0.02
    # "excess_log_return": log(PV_t / PV_{t-1}) minus the equal-weight basket's
    # log return; fees are included in PV.
    # "log_return": the portfolio log return alone.
    # Default chosen by the 2026-10-20 ablation (scripts/rl/reward_ablation.py):
    # the excess variant roughly halved turnover and fees.
    reward_type: str = "excess_log_return"
    skip_multi_seed_eval: bool = True
    test_fraction: float = 0.1
    timesteps: int = 25000  # 3000
    train_chunks: int = 1
    # Optional reward shaping, off by default (ROADMAP P1-1)
    turnover_penalty: float = 0.0
    turnover_penalty_steps_threshold: int = 15
    # Fraction of the data used for validation (intermediate evals, checkpoint
    # ranking, Optuna objective). Carved from the end of what would otherwise be
    # the training slice, directly before each test slice.
    val_fraction: float = 0.05
    # Width of the target-weight bins: {0, w, 2w, ..., max_asset_allocation}
    weight_step: float = 0.05
    window_size: int = 120

    def to_dict(self):
        return asdict(self)
