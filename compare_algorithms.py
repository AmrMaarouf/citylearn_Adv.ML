# %% [markdown]
# # Final comparison: PPO vs SAC vs TD3 vs baselines
# Run AFTER the training scripts. It reads every finished run from
#   ppo_outputs/<run>/ppo_per_zone_results.csv
#   sac_outputs/<run>/sac_per_zone_results.csv
#   td3_outputs/<run>/td3_per_zone_results.csv   (same format as the other two)
# and writes everything to comparison_outputs/.
# Quick-test runs (folder name ends with "_quicktest") are ignored.

# %% 1. Load results
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent
_MOSTAFA_DIR = _REPO_ROOT / "mostafa"
if _MOSTAFA_DIR.is_dir() and str(_MOSTAFA_DIR) not in sys.path:
    sys.path.insert(0, str(_MOSTAFA_DIR))

from citylearn_env_factory import CORE_KPI_MAP

KPI_COLS = list(CORE_KPI_MAP.values())
ALGOS = ["ppo", "sac", "td3"]
MODEL_VERSION = "final"      # "final" (main result) or "best"

OUT_DIR = Path("comparison_outputs")
OUT_DIR.mkdir(exist_ok=True)

per_seed_rows = []     # one row per (algorithm, seed): 4-zone average of each KPI
curves = {}            # algorithm -> list of eval_history tables (one per seed)
train_minutes = {}

ALGO_SEARCH_DIRS = {
    "ppo": [_REPO_ROOT / "ppo_outputs", _REPO_ROOT / "Mariam" / "ppo_outputs"],
    "sac": [_REPO_ROOT / "sac_outputs", _REPO_ROOT / "Ahmed" / "sac_outputs"],
    "td3": [_REPO_ROOT / "td3_outputs", _REPO_ROOT / "Amr" / "td3_outputs"],
}

for algo in ALGOS:
    candidate_dirs = [d for d in ALGO_SEARCH_DIRS.get(algo, [Path(f"{algo}_outputs")]) if d.is_dir()]
    if not candidate_dirs:
        print(f"{algo.upper()}: no {algo}_outputs/ folder yet, skipped")
        continue
    seen_runs = set()
    run_dirs = [
        run_dir
        for algo_dir in candidate_dirs
        for run_dir in sorted(algo_dir.iterdir())
        if run_dir.is_dir() and not run_dir.name.endswith("_quicktest")
    ]
    for run_dir in run_dirs:
        if run_dir.name in seen_runs:
            continue
        seen_runs.add(run_dir.name)
        res_file = run_dir / f"{algo}_per_zone_results.csv"
        if not res_file.is_file():
            print(f"{run_dir}: no results file (training not finished?), skipped")
            continue
        df = pd.read_csv(res_file)
        df = df[df["Policy"].str.contains(f"({MODEL_VERSION})", regex=False)]
        if len(df) != 4:
            print(f"{run_dir}: expected 4 zones, found {len(df)}, skipped")
            continue
        row = {"Algorithm": algo.upper(), "Run": run_dir.name, "Seed": int(df["Seed"].iloc[0])}
        for col in KPI_COLS:
            row[col] = df[col].mean()
        row["Avg KPI Score"] = np.mean([row[c] for c in KPI_COLS])
        row["Cost ($)"] = df["raw_electricity_cost_usd"].mean()
        row["Peak (kW)"] = df["raw_peak_demand_kw"].mean()
        per_seed_rows.append(row)

        hist_file = run_dir / "eval_history.csv"
        if hist_file.is_file():
            curves.setdefault(algo.upper(), []).append(pd.read_csv(hist_file))
        cfg_file = run_dir / "run_config.json"
        if cfg_file.is_file():
            cfg = pd.read_json(cfg_file, typ="series")
            train_minutes.setdefault(algo.upper(), []).append(float(cfg["train_minutes"]))
        print(f"loaded {run_dir}")

per_seed = pd.DataFrame(per_seed_rows)
per_seed.to_csv(OUT_DIR / "per_seed_results.csv", index=False)


# %% 2. Summary table: mean (and std over seeds) + baselines
_baseline_candidates = [
    _REPO_ROOT / "section8_outputs" / "section8_mean_baselines.csv",
    _MOSTAFA_DIR / "section8_outputs" / "section8_mean_baselines.csv",
]
_baseline_path = next((p for p in _baseline_candidates if p.is_file()), _baseline_candidates[0])
baselines = pd.read_csv(_baseline_path)
table_rows = []
for _, b in baselines.iterrows():
    row = {"Policy": b["Policy"], "Seeds": "-"}
    for col in KPI_COLS:
        row[col] = f"{b[col]:.4f}"
    row["Avg KPI Score"] = f"{np.mean([b[c] for c in KPI_COLS]):.4f}"
    row["Cost ($)"] = f"{b['raw_electricity_cost_usd']:,.0f}"
    row["Peak (kW)"] = f"{b['raw_peak_demand_kw']:.1f}"
    row["Train time (min)"] = "-"
    table_rows.append(row)

summary_numbers = []
for algo in ALGOS:
    part = per_seed[per_seed["Algorithm"] == algo.upper()] if len(per_seed) else per_seed
    if len(part) == 0:
        continue
    row = {"Policy": f"{algo.upper()} ({MODEL_VERSION})", "Seeds": len(part)}
    nums = {"Policy": algo.upper()}
    for col in KPI_COLS + ["Avg KPI Score", "Cost ($)", "Peak (kW)"]:
        mean = part[col].mean()
        std = part[col].std()
        nums[col] = mean
        if col == "Cost ($)":
            text = f"{mean:,.0f}"
            std_text = f"{std:,.0f}"
        elif col == "Peak (kW)":
            text = f"{mean:.1f}"
            std_text = f"{std:.1f}"
        else:
            text = f"{mean:.4f}"
            std_text = f"{std:.4f}"
        if len(part) > 1:
            text = text + " ± " + std_text
        row[col] = text
    mins = train_minutes.get(algo.upper(), [])
    row["Train time (min)"] = f"{np.mean(mins):.0f}" if mins else "-"
    table_rows.append(row)
    summary_numbers.append(nums)

summary = pd.DataFrame(table_rows)
summary.to_csv(OUT_DIR / "final_comparison_table.csv", index=False)
print("\nLower is better (No-Control = 1.0). ± = std over training seeds.")
print(summary.to_string(index=False))


# %% 3. Figure: KPI bars (baselines + algorithms)
bar_rows = []
for _, b in baselines.iterrows():
    bar_rows.append({"Policy": b["Policy"], **{c: b[c] for c in KPI_COLS}})
for nums in summary_numbers:
    bar_rows.append({"Policy": nums["Policy"], **{c: nums[c] for c in KPI_COLS}})

fig, ax = plt.subplots(figsize=(12, 4.5))
width = 0.8 / len(bar_rows)
x = np.arange(len(KPI_COLS))
for i, row in enumerate(bar_rows):
    ax.bar(x + i * width - 0.4 + width / 2, [row[c] for c in KPI_COLS], width, label=row["Policy"])
ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels(KPI_COLS, rotation=20, ha="right")
ax.set_ylabel("KPI vs No-Control (lower is better)")
ax.set_ylim(bottom=0.6)
ax.set_title(f"PPO vs SAC vs TD3 vs baselines (4-zone average, {MODEL_VERSION} models)")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.tight_layout()
fig.savefig(OUT_DIR / "kpi_bars_all.png", dpi=150)


# %% 4. Figure: learning curves (full-year KPIs during training)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["Electricity Cost", "All-Time Peak", "Avg KPI Score"]):
    for algo, hist_list in curves.items():
        for i, hist in enumerate(hist_list):
            label = algo if i == 0 else None
            ax.plot(hist["timesteps"], hist[col], marker="o", alpha=0.8, label=label,
                    color={"PPO": "tab:blue", "SAC": "tab:orange", "TD3": "tab:green"}.get(algo))
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_title(col)
    ax.set_xlabel("Training transitions")
    ax.legend()
axes[0].set_ylabel("KPI (lower is better)")
fig.suptitle("Learning curves (one line per seed)")
fig.tight_layout()
fig.savefig(OUT_DIR / "learning_curves_all.png", dpi=150)
print("\nSaved in", OUT_DIR)
