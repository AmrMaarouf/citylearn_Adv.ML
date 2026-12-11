# %% [markdown]
# # TD3 Hyperparameter Tuning — Held-Out Validation Zone (Amr)
# Runs a focused TD3 hyperparameter search while keeping results completely isolated
# from `td3_outputs/` (so `compare_algorithms.py` only aggregates final seed runs).
#
# Default validation design (prevents overfitting to the single annual dataset):
#   - Train on 3 zones:      ZONE1, ZONE2, ZONE3
#   - Validate on unseen:    ZONE4
#
# Usage (from repo root):
#   python td3_tuning.py --quick-test          # fast 2-trial sanity check
#   python td3_tuning.py                       # run all 8 trials (resumes if interrupted)
#   python td3_tuning.py --gpu                 # run on CUDA GPU
#   python td3_tuning.py --trials 0 1 2 3      # run specific trial indices
#
# Outputs:
#   td3_tuning_outputs/tuning_results_summary.csv
#   td3_tuning_outputs/best_td3_params.json
#   td3_tuning_outputs/tuning_comparison.png

# %% 1. Imports & search grid
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent
_MOSTAFA_DIR = _REPO_ROOT / "mostafa"
for _p in (_REPO_ROOT, _MOSTAFA_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from citylearn_env_factory import EXPECTED_ZONES, GLOBAL_SEED
from reward_wrappers import DEFAULT_WEIGHTS
from td3_training import (
    KPI_COLS,
    TD3_PARAMS,
    resolve_baselines_csv,
    run_td3_experiment,
)

# ---- editable defaults -------------------------------------------------------
QUICK_TEST = False
USE_GPU = False
SEED = GLOBAL_SEED
REWARD_MODE = "cost_peak"
REWARD_WEIGHTS = dict(DEFAULT_WEIGHTS)

VAL_SPLIT = "zone4"          # "zone4" (train ZONE1-3, val ZONE4) or "all4"
TOTAL_TIMESTEPS = 120_000    # per trial (~4.6 zone-years/zone on 3 train zones)
EVAL_FREQ = 40_000

TUNING_OUT_ROOT = _REPO_ROOT / "td3_tuning_outputs"
TUNING_MODEL_ROOT = _REPO_ROOT / "models" / "td3_tuning"

# Focused 8-trial grid covering TD3's highest-impact hyperparameters:
#   1) exploration noise std (action_noise_sigma)
#   2) actor/critic learning_rate
#   3) updates-to-data ratio (gradient_steps: 1 vs 1-per-transition=3)
#   4) network capacity + target policy smoothing (paper [400, 300] vs [256, 256])
TUNING_TRIALS: List[Dict[str, Any]] = [
    {
        "name": "t01_default_lr3e4_sig010_gs1",
        "learning_rate": 3e-4,
        "action_noise_sigma": 0.10,
        "gradient_steps": 1,
        "net_arch": [256, 256],
        "target_policy_noise": 0.2,
    },
    {
        "name": "t02_lownoise_lr3e4_sig005_gs1",
        "learning_rate": 3e-4,
        "action_noise_sigma": 0.05,
        "gradient_steps": 1,
        "net_arch": [256, 256],
        "target_policy_noise": 0.2,
    },
    {
        "name": "t03_highnoise_lr3e4_sig020_gs1",
        "learning_rate": 3e-4,
        "action_noise_sigma": 0.20,
        "gradient_steps": 1,
        "net_arch": [256, 256],
        "target_policy_noise": 0.2,
    },
    {
        "name": "t04_lowlr_lr1e4_sig010_gs1",
        "learning_rate": 1e-4,
        "action_noise_sigma": 0.10,
        "gradient_steps": 1,
        "net_arch": [256, 256],
        "target_policy_noise": 0.2,
    },
    {
        "name": "t05_lowlr_highnoise_lr1e4_sig020_gs1",
        "learning_rate": 1e-4,
        "action_noise_sigma": 0.20,
        "gradient_steps": 1,
        "net_arch": [256, 256],
        "target_policy_noise": 0.2,
    },
    {
        "name": "t06_utd_lr3e4_sig010_gs3",
        "learning_rate": 3e-4,
        "action_noise_sigma": 0.10,
        "gradient_steps": 3,
        "net_arch": [256, 256],
        "target_policy_noise": 0.2,
    },
    {
        "name": "t07_utd_lowlr_lr1e4_sig010_gs3",
        "learning_rate": 1e-4,
        "action_noise_sigma": 0.10,
        "gradient_steps": 3,
        "net_arch": [256, 256],
        "target_policy_noise": 0.2,
    },
    {
        "name": "t08_paper_net400_300_lr1e4_gs3",
        "learning_rate": 1e-4,
        "action_noise_sigma": 0.10,
        "gradient_steps": 3,
        "net_arch": [400, 300],
        "target_policy_noise": 0.1,
    },
]
# -----------------------------------------------------------------------------


def get_split_zones(val_split: str) -> tuple[List[str], List[str]]:
    """Return (train_zones, val_zones) for the requested validation split."""
    if val_split == "zone4":
        return ["ZONE1", "ZONE2", "ZONE3"], ["ZONE4"]
    if val_split == "all4":
        return list(EXPECTED_ZONES), list(EXPECTED_ZONES)
    raise ValueError(f"Unknown val_split={val_split!r}; expected 'zone4' or 'all4'.")


def get_validation_rbc_reference(val_zones: Sequence[str]) -> Dict[str, float]:
    """Compute BasicRBC reference metrics on the validation zone(s) from Section 8."""
    pz = pd.read_csv(resolve_baselines_csv(per_zone=True))
    sub = pz[(pz["Policy"] == "CityLearn BasicRBC") & (pz["Zone"].isin(list(val_zones)))]
    if sub.empty:
        raise ValueError(f"Could not find CityLearn BasicRBC rows for {val_zones}.")
    ref = {col: float(sub[col].mean()) for col in KPI_COLS}
    ref["Avg KPI Score"] = float(np.mean([ref[c] for c in KPI_COLS]))
    ref["raw_electricity_cost_usd"] = float(sub["raw_electricity_cost_usd"].mean())
    ref["raw_peak_demand_kw"] = float(sub["raw_peak_demand_kw"].mean())
    return ref


def build_trial_td3_params(trial: Dict[str, Any], learning_starts_cap: Optional[int] = None) -> Dict[str, Any]:
    """Construct full TD3 kwargs dict for a tuning trial."""
    params = copy.deepcopy(TD3_PARAMS)
    params["learning_rate"] = float(trial["learning_rate"])
    params["gradient_steps"] = int(trial["gradient_steps"])
    params["target_policy_noise"] = float(trial["target_policy_noise"])
    params["policy_kwargs"] = {"net_arch": list(trial["net_arch"])}
    if learning_starts_cap is not None:
        params["learning_starts"] = min(int(params["learning_starts"]), int(learning_starts_cap))
    return params


def summarize_and_export_best(
    records: List[Dict[str, Any]],
    rbc_ref: Dict[str, float],
    train_zones: Sequence[str],
    val_zones: Sequence[str],
    out_root: Path,
) -> pd.DataFrame:
    """Rank completed tuning trials, save summary CSV, winner JSON, and comparison plot."""
    df = pd.DataFrame(records).sort_values("Avg KPI Score", ascending=True).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    df.to_csv(out_root / "tuning_results_summary.csv", index=False)

    best_row = df.iloc[0].to_dict()
    matched_trial = next(t for t in TUNING_TRIALS if t["name"] == best_row["trial_name"])

    tuned_gs = int(matched_trial["gradient_steps"])
    # Preserve updates-per-transition ratio when scaling from 3-zone tuning to 4-zone training
    if len(train_zones) != len(EXPECTED_ZONES) and tuned_gs == len(train_zones):
        recommended_4zone_gs = len(EXPECTED_ZONES)
    else:
        recommended_4zone_gs = tuned_gs

    best_params = build_trial_td3_params(matched_trial)
    best_params["gradient_steps"] = recommended_4zone_gs

    best_payload = {
        "selected_trial": best_row["trial_name"],
        "selection_metric": "val_final_avg_kpi_score",
        "val_avg_kpi_score": float(best_row["Avg KPI Score"]),
        "rbc_val_avg_kpi_score": float(rbc_ref["Avg KPI Score"]),
        "beats_rbc_on_val": bool(best_row["Avg KPI Score"] < rbc_ref["Avg KPI Score"]),
        "train_zones_during_tuning": list(train_zones),
        "val_zones_during_tuning": list(val_zones),
        "tuned_gradient_steps": tuned_gs,
        "recommended_4zone_gradient_steps": recommended_4zone_gs,
        "action_noise_sigma": float(matched_trial["action_noise_sigma"]),
        "td3_params": best_params,
    }
    (out_root / "best_td3_params.json").write_text(
        json.dumps(best_payload, indent=2), encoding="utf-8"
    )

    # Bar plot comparing trials vs BasicRBC on key validation metrics
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metrics = ["Avg KPI Score", "Electricity Cost", "All-Time Peak"]
    names = df["trial_name"].tolist()
    y_pos = np.arange(len(names))

    for ax, metric in zip(axes, metrics):
        vals = df[metric].values
        ax.barh(y_pos, vals, color="tab:green", alpha=0.85)
        ax.axvline(1.0, color="gray", linestyle="--", linewidth=1, label="No-Control (1.0)")
        ax.axvline(
            rbc_ref[metric],
            color="tab:red",
            linestyle=":",
            linewidth=1.8,
            label=f"BasicRBC ({rbc_ref[metric]:.3f})",
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names if ax is axes[0] else [""] * len(names), fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(metric)
        ax.set_title(metric)
        ax.legend(fontsize=8)

    fig.suptitle(f"TD3 Tuning on Validation Zone(s): {','.join(val_zones)} (lower is better)")
    fig.tight_layout()
    fig.savefig(out_root / "tuning_comparison.png", dpi=150)
    plt.close(fig)

    return df


def _parse_cli_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hyperparameter tuning for TD3 on CityLearn.")
    parser.add_argument("--quick-test", action="store_true", help="Run 2 tiny trials to verify pipeline.")
    parser.add_argument("--gpu", action="store_true", help="Enable CUDA GPU training.")
    parser.add_argument("--seed", type=int, default=SEED, help="Tuning seed (default: 42).")
    parser.add_argument("--val-split", choices=("zone4", "all4"), default=VAL_SPLIT)
    parser.add_argument("--timesteps", type=int, default=None, help="Timesteps per tuning trial.")
    parser.add_argument("--eval-freq", type=int, default=None, help="Eval frequency per trial.")
    parser.add_argument(
        "--trials",
        type=int,
        nargs="+",
        default=None,
        help="0-based indices of TUNING_TRIALS to run (e.g. --trials 0 1 2).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-run already completed trials.")
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Optional[Sequence[str]] = None) -> pd.DataFrame:
    args = _parse_cli_args(argv)
    quick_test = QUICK_TEST or args.quick_test
    use_gpu = USE_GPU or args.gpu
    train_zones, val_zones = get_split_zones(args.val_split)

    total_timesteps = TOTAL_TIMESTEPS if args.timesteps is None else int(args.timesteps)
    eval_freq = EVAL_FREQ if args.eval_freq is None else int(args.eval_freq)
    learning_starts_cap = None

    trial_indices = list(range(len(TUNING_TRIALS))) if args.trials is None else list(args.trials)
    if quick_test:
        if args.trials is None:
            trial_indices = [0, 1]
        total_timesteps = 6_000 if args.timesteps is None else total_timesteps
        eval_freq = 3_000 if args.eval_freq is None else eval_freq
        learning_starts_cap = 1_000

    out_root = (TUNING_OUT_ROOT / "quicktest") if quick_test else TUNING_OUT_ROOT
    model_root = (TUNING_MODEL_ROOT / "quicktest") if quick_test else TUNING_MODEL_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)

    rbc_ref = get_validation_rbc_reference(val_zones)
    print(
        f"Validation reference BasicRBC on {val_zones}: "
        f"Avg KPI={rbc_ref['Avg KPI Score']:.4f}, "
        f"Cost={rbc_ref['Electricity Cost']:.4f}, "
        f"Peak={rbc_ref['All-Time Peak']:.4f}"
    )

    for idx in trial_indices:
        if idx < 0 or idx >= len(TUNING_TRIALS):
            raise IndexError(f"Trial index {idx} out of range 0..{len(TUNING_TRIALS) - 1}.")
        trial = TUNING_TRIALS[idx]
        t_name = trial["name"]
        trial_out_dir = out_root / t_name
        trial_model_dir = model_root / t_name
        summary_json = trial_out_dir / "trial_summary.json"

        if summary_json.is_file() and not args.overwrite:
            print(f"\n[skip] {t_name} already completed -> loading {summary_json}")
        else:
            print(f"\n=== Tuning Trial [{idx + 1}/{len(TUNING_TRIALS)}]: {t_name} ===")
            td3_params = build_trial_td3_params(trial, learning_starts_cap=learning_starts_cap)
            res = run_td3_experiment(
                run_name=f"tune_{t_name}_seed{args.seed}" + ("_quicktest" if quick_test else ""),
                model_dir=trial_model_dir,
                out_dir=trial_out_dir,
                train_zones=train_zones,
                eval_zones=val_zones,
                seed=int(args.seed),
                reward_mode=REWARD_MODE,
                reward_weights=REWARD_WEIGHTS,
                total_timesteps=total_timesteps,
                eval_freq=eval_freq,
                td3_params=td3_params,
                action_noise_sigma=float(trial["action_noise_sigma"]),
                use_gpu=use_gpu,
                auto_gpu_gradient_steps=False,
                save_checkpoints=False,
                run_determinism_audit=False,
                algo_prefix="td3_tune",
            )
            fin = res["final_summary"]
            best = res["best_summary"]
            rec = {
                "trial_name": t_name,
                "learning_rate": float(trial["learning_rate"]),
                "action_noise_sigma": float(trial["action_noise_sigma"]),
                "gradient_steps": int(trial["gradient_steps"]),
                "net_arch": str(trial["net_arch"]),
                "target_policy_noise": float(trial["target_policy_noise"]),
                "train_minutes": float(res["run_config"]["train_minutes"]),
                "best_ckpt_avg_kpi": float(best["Avg KPI Score"]),
                "delta_vs_rbc_avg_kpi": float(fin["Avg KPI Score"] - rbc_ref["Avg KPI Score"]),
                "delta_vs_rbc_cost": float(fin["Electricity Cost"] - rbc_ref["Electricity Cost"]),
                "delta_vs_rbc_peak": float(fin["All-Time Peak"] - rbc_ref["All-Time Peak"]),
                **fin,
            }
            summary_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")

        all_records = [
            json.loads((out_root / t["name"] / "trial_summary.json").read_text(encoding="utf-8"))
            for t in TUNING_TRIALS
            if (out_root / t["name"] / "trial_summary.json").is_file()
        ]
        summary_df = summarize_and_export_best(
            all_records, rbc_ref=rbc_ref, train_zones=train_zones, val_zones=val_zones, out_root=out_root
        )

    cols_to_show = [
        "Rank",
        "trial_name",
        "Avg KPI Score",
        "delta_vs_rbc_avg_kpi",
        "Electricity Cost",
        "All-Time Peak",
        "Ramping",
        "train_minutes",
    ]
    print("\n=== TD3 Tuning Summary (ranked by validation Avg KPI Score) ===")
    print(summary_df[cols_to_show].round(4).to_string(index=False))
    print(f"\nSaved best config -> {out_root / 'best_td3_params.json'}")
    if not quick_test:
        print("Next step: python td3_training.py --use-tuned --seed 42")
    return summary_df


# %% 2. Run tuning
if __name__ == "__main__":
    main()
