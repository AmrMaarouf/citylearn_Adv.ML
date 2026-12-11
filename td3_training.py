# %% [markdown]
# # TD3 — Multi-Zone CityLearn (Amr)
# Run the cells in order (VS Code: "Run Cell" above each `# %%`), or run the
# whole file from the repo root:
#   python td3_training.py
#   python td3_training.py --quick-test
#   python td3_training.py --seed 43 --use-tuned
#
# Outputs (matching compare_algorithms.py and RL_RUN_GUIDE.md):
#   models/td3/<run_name>/    final_model.zip, best_model.zip, checkpoints/
#   td3_outputs/<run_name>/   KPI tables (CSV), learning curves (PNG), audit

# %% 1. Imports & config
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

import matplotlib
matplotlib.use("Agg")  # save figures to files without requiring a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.utils import set_random_seed

_REPO_ROOT = Path(__file__).resolve().parent
_MOSTAFA_DIR = _REPO_ROOT / "mostafa"
for _p in (_REPO_ROOT, _MOSTAFA_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from citylearn_env_factory import (
    CORE_KPI_MAP,
    EXPECTED_ZONES,
    GLOBAL_SEED,
    audit_sb3_checkpoint_determinism,
    evaluate_sb3_policy,
)
from reward_wrappers import DEFAULT_WEIGHTS, make_train_vec_env

# ---- editable defaults (aligned with sac_training.py & RL_RUN_GUIDE.md) ----
QUICK_TEST = False           # True = tiny ~5-8 min run to verify everything works
USE_GPU = False              # True = train actor/critic networks on CUDA GPU
USE_TUNED_PARAMS = False     # True = load best params from td3_tuning_outputs/best_td3_params.json

SEED = GLOBAL_SEED           # 42. For multi-seed results run again with 43, 44
REWARD_MODE = "cost_peak"    # "cost_peak" (recommended) or "default" — MUST match PPO/SAC!
REWARD_WEIGHTS = dict(DEFAULT_WEIGHTS)  # {"cost": 1.0, "peak": 1.0, "ramp": 1.0}

TOTAL_TIMESTEPS = 350_000    # transitions over all 4 zones (matches SAC budget)
EVAL_FREQ = 50_000           # full-year KPI evaluation every N transitions
EVAL_ZONES = list(EXPECTED_ZONES)
TRAIN_ZONES = list(EXPECTED_ZONES)

ACTION_NOISE_SIGMA = 0.10    # Gaussian exploration std across 25 normalized actions [-1, 1]
TD3_PARAMS: Dict[str, Any] = dict(
    learning_rate=3e-4,
    buffer_size=300_000,
    learning_starts=8_760,   # 1 full zone-year of random actions before updates
    batch_size=256,
    tau=0.005,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
    policy_delay=2,
    target_policy_noise=0.2,
    target_noise_clip=0.5,
    policy_kwargs=dict(net_arch=[256, 256]),
)
# -----------------------------------------------------------------------------

KPI_COLS = list(CORE_KPI_MAP.values())
TUNED_PARAMS_PATH = _REPO_ROOT / "td3_tuning_outputs" / "best_td3_params.json"


def resolve_baselines_csv(per_zone: bool = False) -> Path:
    """Locate Section 8 baseline CSVs in either repo root or mostafa/."""
    filename = "section8_per_zone_baselines.csv" if per_zone else "section8_mean_baselines.csv"
    candidates = [
        _REPO_ROOT / "section8_outputs" / filename,
        _MOSTAFA_DIR / "section8_outputs" / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not find {filename} in {candidates}.")


def kpi_summary(results_df: pd.DataFrame) -> Dict[str, float]:
    """Average the 8 official KPIs and raw cost/peak across evaluated zones."""
    row: Dict[str, float] = {}
    for col in KPI_COLS:
        row[col] = float(results_df[col].mean())
    row["Avg KPI Score"] = float(np.mean([row[c] for c in KPI_COLS]))
    row["raw_electricity_cost_usd"] = float(results_df["raw_electricity_cost_usd"].mean())
    row["raw_peak_demand_kw"] = float(results_df["raw_peak_demand_kw"].mean())
    return row


class KPIEvalCallback(BaseCallback):
    """Periodically run deterministic full-year evaluation and save the best checkpoint."""

    def __init__(
        self,
        eval_freq: int,
        zones: Sequence[str],
        seed: int,
        save_path: Path,
        log_csv: Path,
        policy_label: str = "TD3",
    ):
        super().__init__()
        self.eval_freq = int(eval_freq)
        self.zones = list(zones)
        self.seed = int(seed)
        self.save_path = Path(save_path)
        self.log_csv = Path(log_csv)
        self.policy_label = policy_label
        self.history = []
        self.best_score = float("inf")
        self.next_eval = int(eval_freq)
        self.start_time: Optional[float] = None

    def _on_training_start(self) -> None:
        self.start_time = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            while self.num_timesteps >= self.next_eval:
                self.next_eval += self.eval_freq
            self.run_eval()
        return True

    def run_eval(self) -> None:
        t0 = time.time()
        df = evaluate_sb3_policy(
            self.model,
            policy_name=self.policy_label,
            zones=self.zones,
            seed=self.seed,
        )
        row: Dict[str, Any] = {"timesteps": int(self.num_timesteps)}
        row.update(kpi_summary(df))
        elapsed_min = (t0 - self.start_time) / 60.0 if self.start_time is not None else 0.0
        row["train_minutes"] = elapsed_min
        self.history.append(row)
        pd.DataFrame(self.history).to_csv(self.log_csv, index=False)

        if row["Avg KPI Score"] < self.best_score:
            self.best_score = row["Avg KPI Score"]
            self.model.save(self.save_path / "best_model")
            tag = "  <- new best, saved"
        else:
            tag = ""
        print(
            f"[eval @ {self.num_timesteps:,}] cost={row['Electricity Cost']:.4f} "
            f"peak={row['All-Time Peak']:.4f} avg={row['Avg KPI Score']:.4f} "
            f"({time.time() - t0:.0f}s){tag}"
        )


def build_comparison_vs_baselines(
    per_zone_df: pd.DataFrame,
    eval_zones: Sequence[str],
) -> pd.DataFrame:
    """Compare macro-averaged agent KPIs against Section 8 baselines on matching zones."""
    zone_list = list(eval_zones)
    if set(zone_list) == set(EXPECTED_ZONES):
        baselines = pd.read_csv(resolve_baselines_csv(per_zone=False))
    else:
        raw_pz = pd.read_csv(resolve_baselines_csv(per_zone=True))
        raw_pz = raw_pz[raw_pz["Zone"].isin(zone_list)]
        rows_b = []
        for policy_name, grp in raw_pz.groupby("Policy", sort=False):
            b_row: Dict[str, Any] = {"Policy": policy_name}
            for col in KPI_COLS + ["raw_electricity_cost_usd", "raw_peak_demand_kw"]:
                b_row[col] = float(grp[col].mean())
            rows_b.append(b_row)
        baselines = pd.DataFrame(rows_b)

    rows = []
    for _, b in baselines.iterrows():
        row: Dict[str, Any] = {"Policy": b["Policy"]}
        for col in KPI_COLS:
            row[col] = float(b[col])
        row["Avg KPI Score"] = float(np.mean([row[c] for c in KPI_COLS]))
        row["Cost ($)"] = float(b["raw_electricity_cost_usd"])
        row["Peak (kW)"] = float(b["raw_peak_demand_kw"])
        rows.append(row)

    for policy_name, group in per_zone_df.groupby("Policy", sort=False):
        s = kpi_summary(group)
        row = {"Policy": policy_name}
        for col in KPI_COLS:
            row[col] = s[col]
        row["Avg KPI Score"] = s["Avg KPI Score"]
        row["Cost ($)"] = s["raw_electricity_cost_usd"]
        row["Peak (kW)"] = s["raw_peak_demand_kw"]
        rows.append(row)

    return pd.DataFrame(rows)


def save_training_plots(
    out_dir: Path,
    train_zones: Sequence[str],
    reward_mode: str,
    comparison: pd.DataFrame,
    algo_label: str = "TD3",
) -> None:
    """Save training reward, KPI learning curve, and KPI vs baselines PNGs."""
    # 1) Episode (= 1 zone-year) reward from Monitor logs
    fig, ax = plt.subplots(figsize=(8, 4))
    has_mon = False
    for zone in train_zones:
        log_file = out_dir / "monitor" / f"{zone}.monitor.csv"
        if log_file.is_file():
            mon = pd.read_csv(log_file, skiprows=1)
            if len(mon) > 0:
                ax.plot(range(1, len(mon) + 1), mon["r"], marker="o", label=zone)
                has_mon = True
    ax.set_xlabel("Training episode (1 year)")
    ax.set_ylabel(f"Episode reward ({reward_mode})")
    ax.set_title(f"{algo_label} training reward per zone")
    if has_mon:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_reward.png", dpi=150)
    plt.close(fig)

    # 2) Periodic full-year KPI learning curve
    hist_file = out_dir / "eval_history.csv"
    if hist_file.is_file():
        hist = pd.read_csv(hist_file)
        if len(hist) > 0:
            fig, ax = plt.subplots(figsize=(8, 4))
            for col in ["Electricity Cost", "All-Time Peak", "Ramping", "Avg KPI Score"]:
                if col in hist.columns:
                    ax.plot(hist["timesteps"], hist[col], marker="o", label=col)
            ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="No-Control")
            ax.set_xlabel("Training transitions")
            ax.set_ylabel("KPI (lower is better)")
            ax.set_title(f"{algo_label} KPIs during training")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / "kpi_learning_curve.png", dpi=150)
            plt.close(fig)

    # 3) Bar chart: baselines vs trained policy
    fig, ax = plt.subplots(figsize=(11, 4.5))
    n_pol = max(len(comparison), 1)
    width = 0.8 / n_pol
    x = np.arange(len(KPI_COLS))
    for i, (_, row) in enumerate(comparison.iterrows()):
        ax.bar(
            x + i * width - 0.4 + width / 2,
            [row[c] for c in KPI_COLS],
            width,
            label=row["Policy"],
        )
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(KPI_COLS, rotation=20, ha="right")
    ax.set_ylabel("KPI vs No-Control (lower is better)")
    ax.set_title(f"{algo_label} vs baselines")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "kpi_vs_baselines.png", dpi=150)
    plt.close(fig)


def load_tuned_td3_config(path: Path = TUNED_PARAMS_PATH) -> tuple[Dict[str, Any], float]:
    """Load winning hyperparameters exported by td3_tuning.py."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Tuned parameter file not found at {path}. Run `python td3_tuning.py` first."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    params = copy.deepcopy(TD3_PARAMS)
    if "td3_params" in data and isinstance(data["td3_params"], dict):
        params.update(data["td3_params"])
    sigma = float(data.get("action_noise_sigma", ACTION_NOISE_SIGMA))
    return params, sigma


def run_td3_experiment(
    *,
    run_name: str,
    model_dir: Path,
    out_dir: Path,
    train_zones: Sequence[str] = EXPECTED_ZONES,
    eval_zones: Sequence[str] = EXPECTED_ZONES,
    seed: int = GLOBAL_SEED,
    reward_mode: str = REWARD_MODE,
    reward_weights: Optional[Dict[str, float]] = None,
    total_timesteps: int = TOTAL_TIMESTEPS,
    eval_freq: int = EVAL_FREQ,
    td3_params: Optional[Dict[str, Any]] = None,
    action_noise_sigma: float = ACTION_NOISE_SIGMA,
    use_gpu: bool = USE_GPU,
    auto_gpu_gradient_steps: bool = False,
    save_checkpoints: bool = True,
    run_determinism_audit: bool = True,
    audit_zones: Sequence[str] = ("ZONE1",),
    algo_prefix: str = "td3",
) -> Dict[str, Any]:
    """Train, evaluate, plot, and audit a single TD3 experiment end-to-end."""
    weights = dict(DEFAULT_WEIGHTS if reward_weights is None else reward_weights)
    params = copy.deepcopy(TD3_PARAMS if td3_params is None else td3_params)
    train_zones = list(train_zones)
    eval_zones = list(eval_zones)

    device = "cpu"
    if use_gpu:
        if torch.cuda.is_available():
            device = "cuda"
            if auto_gpu_gradient_steps and params.get("gradient_steps", 1) == 1:
                params["gradient_steps"] = len(train_zones)
            print("GPU:", torch.cuda.get_device_name(0))
        else:
            print("USE_GPU=True but no CUDA GPU found -> training on CPU")

    model_dir = Path(model_dir)
    out_dir = Path(out_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "monitor").mkdir(parents=True, exist_ok=True)

    set_random_seed(int(seed))
    print("Run:", run_name)
    print("Train zones:", train_zones, "| Eval zones:", eval_zones)
    print("Models ->", model_dir, "| Outputs ->", out_dir)
    print("TD3 params:", params, "| action_noise_sigma:", action_noise_sigma, "| device:", device)

    train_env = make_train_vec_env(
        zones=train_zones,
        seed=int(seed),
        reward_mode=reward_mode,
        weights=weights,
        monitor_dir=str(out_dir / "monitor"),
    )

    n_actions = int(train_env.action_space.shape[-1])
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions, dtype=np.float32),
        sigma=float(action_noise_sigma) * np.ones(n_actions, dtype=np.float32),
    )

    model = TD3(
        "MlpPolicy",
        train_env,
        action_noise=action_noise,
        seed=int(seed),
        verbose=1,
        device=device,
        **params,
    )

    eval_cb = KPIEvalCallback(
        eval_freq=int(eval_freq),
        zones=eval_zones,
        seed=int(seed),
        save_path=model_dir,
        log_csv=out_dir / "eval_history.csv",
        policy_label="TD3",
    )
    callbacks = [eval_cb]
    if save_checkpoints:
        ckpt_cb = CheckpointCallback(
            save_freq=max(int(eval_freq) // train_env.num_envs, 1),
            save_path=str(model_dir / "checkpoints"),
            name_prefix=algo_prefix,
        )
        callbacks.append(ckpt_cb)

    t_start = time.time()
    try:
        model.learn(
            total_timesteps=int(total_timesteps),
            callback=CallbackList(callbacks),
            log_interval=1,
        )
    finally:
        train_env.close()
    train_minutes = (time.time() - t_start) / 60.0
    model.save(model_dir / "final_model")
    print(f"Training done in {train_minutes:.1f} min")

    run_config = {
        "run_name": run_name,
        "algorithm": "TD3",
        "seed": int(seed),
        "train_zones": train_zones,
        "eval_zones": eval_zones,
        "reward_mode": reward_mode,
        "reward_weights": weights,
        "total_timesteps": int(total_timesteps),
        "eval_freq": int(eval_freq),
        "action_noise_sigma": float(action_noise_sigma),
        "td3_params": {k: (v if isinstance(v, (int, float, str, bool, dict, list)) else str(v)) for k, v in params.items()},
        "device": device,
        "train_minutes": float(train_minutes),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    # Full-year deterministic evaluation (final + best)
    final_model = TD3.load(model_dir / "final_model", device="cpu")
    final_df = evaluate_sb3_policy(
        final_model, policy_name="TD3 (final)", zones=eval_zones, seed=int(seed)
    )

    best_path = model_dir / "best_model.zip"
    if best_path.is_file():
        best_model = TD3.load(best_path, device="cpu")
        best_df = evaluate_sb3_policy(
            best_model, policy_name="TD3 (best)", zones=eval_zones, seed=int(seed)
        )
        per_zone_df = pd.concat([final_df, best_df], ignore_index=True)
    else:
        per_zone_df = final_df

    per_zone_df.to_csv(out_dir / f"{algo_prefix}_per_zone_results.csv", index=False)

    show_cols = (
        ["Policy", "Zone", "Cum. Reward"]
        + KPI_COLS
        + ["raw_electricity_cost_usd", "raw_peak_demand_kw"]
    )
    print(per_zone_df[show_cols].to_string(index=False))

    comparison = build_comparison_vs_baselines(per_zone_df, eval_zones=eval_zones)
    comparison.to_csv(out_dir / f"{algo_prefix}_vs_baselines.csv", index=False)
    print("\nLower is better (No-Control = 1.0):")
    print(comparison.round(4).to_string(index=False))

    save_training_plots(
        out_dir=out_dir,
        train_zones=train_zones,
        reward_mode=reward_mode,
        comparison=comparison,
        algo_label="TD3",
    )
    print("Figures saved in", out_dir)

    det_df = None
    if run_determinism_audit:
        det_df = audit_sb3_checkpoint_determinism(
            str(model_dir / "final_model"),
            algo_cls=TD3,
            policy_name="TD3",
            zones=tuple(audit_zones),
            seed=int(seed),
            mode="summary",
        )
        det_df.to_csv(out_dir / f"{algo_prefix}_determinism_audit.csv", index=False)
        print(
            det_df[
                ["Zone", "Exact Same-Runtime Equality?", "Numerical Equality (atol/rtol)?"]
            ].to_string(index=False)
        )

    final_summary = kpi_summary(final_df)
    best_summary = kpi_summary(best_df) if best_path.is_file() else dict(final_summary)
    return {
        "run_config": run_config,
        "final_summary": final_summary,
        "best_summary": best_summary,
        "per_zone_df": per_zone_df,
        "comparison_df": comparison,
        "det_df": det_df,
    }


def _parse_cli_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate TD3 on multi-zone CityLearn.")
    parser.add_argument("--quick-test", action="store_true", help="Run tiny 12k-step verification.")
    parser.add_argument("--gpu", action="store_true", help="Enable CUDA GPU training if available.")
    parser.add_argument("--use-tuned", action="store_true", help="Load best params from td3_tuning.py.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (e.g., 42, 43, 44).")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total training timesteps.")
    parser.add_argument("--eval-freq", type=int, default=None, help="Override periodic KPI eval frequency.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning_rate.")
    parser.add_argument("--sigma", type=float, default=None, help="Override NormalActionNoise sigma.")
    parser.add_argument("--gradient-steps", type=int, default=None, help="Override gradient_steps.")
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = _parse_cli_args(argv)

    quick_test = QUICK_TEST or args.quick_test
    use_gpu = USE_GPU or args.gpu
    use_tuned = USE_TUNED_PARAMS or args.use_tuned
    seed = SEED if args.seed is None else int(args.seed)

    params = copy.deepcopy(TD3_PARAMS)
    sigma = float(ACTION_NOISE_SIGMA)
    if use_tuned:
        params, sigma = load_tuned_td3_config()
        print(f"Loaded tuned TD3 params from {TUNED_PARAMS_PATH}")

    if args.lr is not None:
        params["learning_rate"] = float(args.lr)
    if args.sigma is not None:
        sigma = float(args.sigma)
    if args.gradient_steps is not None:
        params["gradient_steps"] = int(args.gradient_steps)

    total_timesteps = TOTAL_TIMESTEPS if args.timesteps is None else int(args.timesteps)
    eval_freq = EVAL_FREQ if args.eval_freq is None else int(args.eval_freq)
    eval_zones = list(EVAL_ZONES)

    if quick_test:
        total_timesteps = 12_000 if args.timesteps is None else total_timesteps
        eval_freq = 6_000 if args.eval_freq is None else eval_freq
        eval_zones = ["ZONE1"]
        params["learning_starts"] = min(int(params["learning_starts"]), 1_000)

    gpu_tag = "_gpu" if (use_gpu and torch.cuda.is_available()) else ""
    qt_tag = "_quicktest" if quick_test else ""
    run_name = f"td3_{REWARD_MODE}_seed{seed}{gpu_tag}{qt_tag}"

    return run_td3_experiment(
        run_name=run_name,
        model_dir=_REPO_ROOT / "models" / "td3" / run_name,
        out_dir=_REPO_ROOT / "td3_outputs" / run_name,
        train_zones=TRAIN_ZONES,
        eval_zones=eval_zones,
        seed=seed,
        reward_mode=REWARD_MODE,
        reward_weights=REWARD_WEIGHTS,
        total_timesteps=total_timesteps,
        eval_freq=eval_freq,
        td3_params=params,
        action_noise_sigma=sigma,
        use_gpu=use_gpu,
        auto_gpu_gradient_steps=(not use_tuned and args.gradient_steps is None),
        save_checkpoints=True,
        run_determinism_audit=True,
        audit_zones=("ZONE1",),
        algo_prefix="td3",
    )


# %% 2. Run training & evaluation
if __name__ == "__main__":
    main()
