"""
PPO agent for the shared multi-zone CityLearn environment.

How to run (from anywhere):
    python Mariam/ppo_training.py

Everything this script produces goes inside the Mariam/ folder:
    Mariam/ppo_outputs/<run_name>/   tables (.csv) + figures (.png)
    Mariam/models/ppo/<run_name>/    trained models (.zip)
"""

import json
import os
import sys
import time

# ----------------------------------------------------------------------------
# Paths: this file lives in Mariam/, the env factory in mostafa/,
# the shared reward in the repo root and the CityLearn data in data/.
# ----------------------------------------------------------------------------
THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_FOLDER)
FACTORY_FOLDER = os.path.join(REPO_ROOT, "mostafa")
DATA_FOLDER = os.path.join(REPO_ROOT, "data")
BASELINES_CSV = os.path.join(FACTORY_FOLDER, "section8_outputs", "section8_mean_baselines.csv")

sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, FACTORY_FOLDER)
os.chdir(THIS_FOLDER)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.utils import set_random_seed

import citylearn_env_factory as factory
from reward_wrappers import DEFAULT_WEIGHTS, make_train_vec_env

# The factory looks for priced/ next to its own file, but the data now lives
# in data/priced/, so point it there (obs_bounds_config.json stays in mostafa/).
_original_get_priced_schemas = factory.get_priced_schemas


def _get_priced_schemas_from_data(project_root=None, verify_exists=False):
    return _original_get_priced_schemas(DATA_FOLDER, verify_exists)


factory.get_priced_schemas = _get_priced_schemas_from_data


# ============================================================================
# Settings
# ============================================================================
cfg = {
    "quick_test": False,        # True -> ~8 minute run, only to check the setup
    "seed": 42,                 # extra seeds for mean/std: 43, 44
    "reward_mode": "cost_peak", # must match the other algorithms
    "reward_weights": DEFAULT_WEIGHTS,
    "total_timesteps": 700_000, # transitions summed over the 4 zones
    "eval_every": 100_000,      # full-year KPI check during training
    "eval_zones": list(factory.EXPECTED_ZONES),
}

ppo_hparams = {
    "learning_rate": 3e-4,
    "n_steps": 2048,            # per zone -> 8192 samples per policy update
    "batch_size": 256,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    # smaller starting std (exp(-1) = 0.37) so the first actions are not
    # mostly saturated at full charge / full discharge
    "policy_kwargs": {"net_arch": {"pi": [256, 256], "vf": [256, 256]}, "log_std_init": -1.0},
}

if cfg["quick_test"]:
    cfg["total_timesteps"] = 16_384
    cfg["eval_every"] = 8_192
    cfg["eval_zones"] = ["ZONE1"]
    ppo_hparams["n_steps"] = 512

kpi_names = list(factory.CORE_KPI_MAP.values())

run_name = "ppo_" + cfg["reward_mode"] + "_seed" + str(cfg["seed"])
if cfg["quick_test"]:
    run_name = run_name + "_quicktest"

results_dir = os.path.join("ppo_outputs", run_name)
models_dir = os.path.join("models", "ppo", run_name)
os.makedirs(os.path.join(results_dir, "monitor"), exist_ok=True)
os.makedirs(models_dir, exist_ok=True)


# ============================================================================
# Helpers
# ============================================================================
def average_kpis(zone_table):
    """Mean of each official KPI over the zones in `zone_table` (+ overall score)."""
    summary = {}
    for name in kpi_names:
        summary[name] = float(zone_table[name].mean())
    total = 0.0
    for name in kpi_names:
        total += summary[name]
    summary["Avg KPI Score"] = total / len(kpi_names)
    summary["raw_electricity_cost_usd"] = float(zone_table["raw_electricity_cost_usd"].mean())
    summary["raw_peak_demand_kw"] = float(zone_table["raw_peak_demand_kw"].mean())
    return summary


class PeriodicKPICheck(BaseCallback):
    """Runs the official full-year evaluation every `every` transitions,
    stores the KPIs in eval_history.csv and keeps the best model."""

    def __init__(self, every, zones, seed, out_csv, best_path):
        super().__init__()
        self.every = every
        self.zones = zones
        self.seed = seed
        self.out_csv = out_csv
        self.best_path = best_path
        self.next_check = every
        self.records = []
        self.best = None
        self.t_begin = None

    def _on_training_start(self):
        self.t_begin = time.time()

    def _on_step(self):
        if self.num_timesteps < self.next_check:
            return True
        self.next_check = self.next_check + self.every

        started = time.time()
        table = factory.evaluate_sb3_policy(self.model, policy_name="PPO",
                                            zones=self.zones, seed=self.seed)
        record = {"timesteps": self.num_timesteps}
        record.update(average_kpis(table))
        record["train_minutes"] = (started - self.t_begin) / 60.0
        self.records.append(record)
        pd.DataFrame(self.records).to_csv(self.out_csv, index=False)

        message = "  check @ {:>9,d} steps | cost {:.4f} | peak {:.4f} | avg {:.4f} | {:.0f}s".format(
            self.num_timesteps, record["Electricity Cost"], record["All-Time Peak"],
            record["Avg KPI Score"], time.time() - started)
        if self.best is None or record["Avg KPI Score"] < self.best:
            self.best = record["Avg KPI Score"]
            self.model.save(self.best_path)
            message = message + "  (best so far)"
        print(message)
        return True


# ============================================================================
# 1) Train
# ============================================================================
def train():
    set_random_seed(cfg["seed"])
    env = make_train_vec_env(zones=list(factory.EXPECTED_ZONES), seed=cfg["seed"],
                             reward_mode=cfg["reward_mode"], weights=cfg["reward_weights"],
                             monitor_dir=os.path.join(results_dir, "monitor"))

    agent = PPO("MlpPolicy", env, seed=cfg["seed"], verbose=1, device="cpu", **ppo_hparams)

    kpi_check = PeriodicKPICheck(cfg["eval_every"], cfg["eval_zones"], cfg["seed"],
                                 os.path.join(results_dir, "eval_history.csv"),
                                 os.path.join(models_dir, "best_model"))
    checkpoints = CheckpointCallback(save_freq=max(cfg["eval_every"] // env.num_envs, 1),
                                     save_path=os.path.join(models_dir, "checkpoints"),
                                     name_prefix="ppo")

    t0 = time.time()
    try:
        agent.learn(total_timesteps=cfg["total_timesteps"],
                    callback=CallbackList([kpi_check, checkpoints]))
    finally:
        env.close()
    minutes = (time.time() - t0) / 60.0
    agent.save(os.path.join(models_dir, "final_model"))
    print("PPO training finished in {:.1f} minutes".format(minutes))

    run_info = {
        "run_name": run_name,
        "seed": cfg["seed"],
        "reward_mode": cfg["reward_mode"],
        "reward_weights": cfg["reward_weights"],
        "total_timesteps": cfg["total_timesteps"],
        "eval_freq": cfg["eval_every"],
        "eval_zones": cfg["eval_zones"],
        "ppo_params": {key: str(value) for key, value in ppo_hparams.items()},
        "train_minutes": minutes,
    }
    with open(os.path.join(results_dir, "run_config.json"), "w") as f:
        json.dump(run_info, f, indent=2)


# ============================================================================
# 2) Evaluate on the full year, all 4 zones, and compare with the baselines
# ============================================================================
def evaluate():
    tables = []
    for version in ["final", "best"]:
        path = os.path.join(models_dir, version + "_model.zip")
        if not os.path.isfile(path):
            continue
        agent = PPO.load(path, device="cpu")
        tables.append(factory.evaluate_sb3_policy(agent, policy_name="PPO (" + version + ")",
                                                  zones=list(factory.EXPECTED_ZONES),
                                                  seed=cfg["seed"]))
    zone_results = pd.concat(tables, ignore_index=True)
    zone_results.to_csv(os.path.join(results_dir, "ppo_per_zone_results.csv"), index=False)

    columns = ["Policy", "Zone", "Cum. Reward"] + kpi_names
    print(zone_results[columns].round(4).to_string(index=False))

    rows = []
    baselines = pd.read_csv(BASELINES_CSV)
    for _, base in baselines.iterrows():
        row = {"Policy": base["Policy"]}
        for name in kpi_names:
            row[name] = float(base[name])
        row["Avg KPI Score"] = float(np.mean([row[n] for n in kpi_names]))
        row["Cost ($)"] = float(base["raw_electricity_cost_usd"])
        row["Peak (kW)"] = float(base["raw_peak_demand_kw"])
        rows.append(row)

    for policy in zone_results["Policy"].unique():
        part = zone_results[zone_results["Policy"] == policy]
        avg = average_kpis(part)
        row = {"Policy": policy}
        for name in kpi_names:
            row[name] = avg[name]
        row["Avg KPI Score"] = avg["Avg KPI Score"]
        row["Cost ($)"] = avg["raw_electricity_cost_usd"]
        row["Peak (kW)"] = avg["raw_peak_demand_kw"]
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(results_dir, "ppo_vs_baselines.csv"), index=False)
    print("\nPPO vs baselines, 4-zone average (No-Control = 1.0, lower is better)")
    print(table.round(4).to_string(index=False))
    return table


# ============================================================================
# 3) Figures
# ============================================================================
def make_figures(table):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # left: KPIs measured during training
    history_file = os.path.join(results_dir, "eval_history.csv")
    if os.path.isfile(history_file):
        history = pd.read_csv(history_file)
        for name in ["Electricity Cost", "All-Time Peak", "Ramping", "Avg KPI Score"]:
            axes[0].plot(history["timesteps"] / 1000, history[name], marker="s", label=name)
    axes[0].axhline(1.0, color="black", linestyle=":", linewidth=1, label="No-Control")
    axes[0].set_xlabel("Training transitions (thousands)")
    axes[0].set_ylabel("KPI (lower is better)")
    axes[0].set_title("PPO: full-year KPIs while training")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    # right: yearly training reward per zone
    for zone in factory.EXPECTED_ZONES:
        monitor_file = os.path.join(results_dir, "monitor", zone + ".monitor.csv")
        if os.path.isfile(monitor_file):
            log = pd.read_csv(monitor_file, skiprows=1)
            if len(log) > 0:
                axes[1].plot(np.arange(1, len(log) + 1), log["r"], marker="o", label=zone)
    axes[1].set_xlabel("Episode (one simulated year)")
    axes[1].set_ylabel("Episode reward")
    axes[1].set_title("PPO: training reward per zone")
    axes[1].grid(alpha=0.3)
    if axes[1].lines:
        axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "ppo_training_curves.png"), dpi=150)

    # KPI comparison as a horizontal bar chart
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(kpi_names))
    height = 0.8 / len(table)
    for i in range(len(table)):
        values = [table.iloc[i][n] for n in kpi_names]
        ax.barh(y + i * height, values, height, label=table.iloc[i]["Policy"])
    ax.axvline(1.0, color="black", linestyle=":", linewidth=1)
    ax.set_yticks(y + 0.4 - height / 2)
    ax.set_yticklabels(kpi_names)
    ax.set_xlabel("KPI relative to No-Control (lower is better)")
    ax.set_title("PPO vs baselines (average of 4 zones)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "ppo_vs_baselines.png"), dpi=150)
    print("figures saved in", results_dir)


# ============================================================================
# 4) Determinism check of the saved model
# ============================================================================
def determinism_check():
    audit = factory.audit_sb3_checkpoint_determinism(
        os.path.join(models_dir, "final_model"), algo_cls=PPO, policy_name="PPO",
        zones=("ZONE1",), seed=cfg["seed"], mode="summary")
    audit.to_csv(os.path.join(results_dir, "ppo_determinism_audit.csv"), index=False)
    print(audit[["Zone", "Exact Same-Runtime Equality?", "Numerical Equality (atol/rtol)?"]])


if __name__ == "__main__":
    print("PPO run:", run_name)
    train()
    results_table = evaluate()
    make_figures(results_table)
    determinism_check()
