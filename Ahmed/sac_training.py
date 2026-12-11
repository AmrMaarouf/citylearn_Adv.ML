# %% [markdown]
# # SAC — Multi-Zone CityLearn (Ahmed)
# Run the cells in order (VS Code: "Run Cell" above each `# %%`), or run the
# whole file: `python sac_training.py`.
#
# Outputs:
#   models/sac/            final model, best model, checkpoints
#   sac_outputs/           KPI tables (CSV), learning curves (PNG)

# %% 1. Imports & config
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files (works without a screen)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.utils import set_random_seed

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent if _THIS_DIR.name == "Ahmed" else _THIS_DIR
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

# ---- change these if needed -------------------------------------------------
QUICK_TEST = False          # True = tiny run just to check everything works
USE_GPU = False             # True = train the networks on GPU (Colab GPU runtime)

SEED = GLOBAL_SEED          # 42. For multi-seed results run again with 43, 44
REWARD_MODE = "cost_peak"   # "cost_peak" (recommended) or "default" — SAME for PPO/TD3!
REWARD_WEIGHTS = DEFAULT_WEIGHTS   # {"cost": 1.0, "peak": 1.0, "ramp": 1.0}

TOTAL_TIMESTEPS = 350_000   # transitions over all 4 zones (~10 zone-years)
EVAL_FREQ = 50_000          # full-year KPI evaluation every N transitions
EVAL_ZONES = EXPECTED_ZONES # zones used for the periodic evaluation

SAC_PARAMS = dict(
    learning_rate=3e-4,
    buffer_size=300_000,
    learning_starts=8_760,   # random actions for the first 8,760 transitions
    batch_size=256,
    tau=0.005,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
    ent_coef="auto",
    policy_kwargs=dict(net_arch=[256, 256]),
)
# -----------------------------------------------------------------------------

DEVICE = "cpu"
if USE_GPU:
    if torch.cuda.is_available():
        DEVICE = "cuda"
        # The env runs on CPU either way; the GPU only speeds up network updates.
        # So on GPU we do 1 update per transition (4 per step of the 4 zones)
        # instead of 1 per step: more learning for about the same time.
        SAC_PARAMS["gradient_steps"] = 4
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("USE_GPU=True but no GPU found -> training on CPU")

if QUICK_TEST:
    TOTAL_TIMESTEPS = 12_000
    EVAL_FREQ = 6_000
    EVAL_ZONES = ["ZONE1"]
    SAC_PARAMS["learning_starts"] = 1_000

RUN_NAME = f"sac_{REWARD_MODE}_seed{SEED}" + ("_gpu" if DEVICE == "cuda" else "") + ("_quicktest" if QUICK_TEST else "")
MODEL_DIR = Path("models") / "sac" / RUN_NAME
OUT_DIR = Path("sac_outputs") / RUN_NAME
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "monitor").mkdir(exist_ok=True)

KPI_COLS = list(CORE_KPI_MAP.values())   # the 8 official KPIs

set_random_seed(SEED)
print("Run:", RUN_NAME)
print("Models ->", MODEL_DIR, "| Outputs ->", OUT_DIR)


# %% 2. Periodic full-year KPI evaluation callback
def kpi_summary(results_df):
    """Average the 8 KPIs over the evaluated zones + an overall score (mean of the 8)."""
    row = {}
    for col in KPI_COLS:
        row[col] = float(results_df[col].mean())
    row["Avg KPI Score"] = float(np.mean([row[c] for c in KPI_COLS]))
    row["raw_electricity_cost_usd"] = float(results_df["raw_electricity_cost_usd"].mean())
    row["raw_peak_demand_kw"] = float(results_df["raw_peak_demand_kw"].mean())
    return row


class KPIEvalCallback(BaseCallback):
    """Every `eval_freq` transitions: run evaluate_sb3_policy (full year, deterministic),
    log the 8 KPIs, and save the model with the best Avg KPI Score."""

    def __init__(self, eval_freq, zones, seed, save_path, log_csv):
        super().__init__()
        self.eval_freq = eval_freq
        self.zones = zones
        self.seed = seed
        self.save_path = Path(save_path)
        self.log_csv = Path(log_csv)
        self.history = []
        self.best_score = float("inf")
        self.next_eval = eval_freq
        self.start_time = None

    def _on_training_start(self):
        self.start_time = time.time()

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_freq
            self.run_eval()
        return True

    def run_eval(self):
        t0 = time.time()
        df = evaluate_sb3_policy(self.model, policy_name="SAC", zones=self.zones, seed=self.seed)
        row = {"timesteps": self.num_timesteps}
        row.update(kpi_summary(df))
        row["train_minutes"] = (t0 - self.start_time) / 60
        self.history.append(row)
        pd.DataFrame(self.history).to_csv(self.log_csv, index=False)

        if row["Avg KPI Score"] < self.best_score:
            self.best_score = row["Avg KPI Score"]
            self.model.save(self.save_path / "best_model")
            tag = "  <- new best, saved"
        else:
            tag = ""
        print(f"[eval @ {self.num_timesteps:,}] cost={row['Electricity Cost']:.4f} "
              f"peak={row['All-Time Peak']:.4f} avg={row['Avg KPI Score']:.4f} "
              f"({time.time() - t0:.0f}s){tag}")


# %% 3. Build env & model, train
train_env = make_train_vec_env(zones=EXPECTED_ZONES, seed=SEED, reward_mode=REWARD_MODE,
                               weights=REWARD_WEIGHTS, monitor_dir=str(OUT_DIR / "monitor"))

model = SAC("MlpPolicy", train_env, seed=SEED, verbose=1, device=DEVICE, **SAC_PARAMS)

eval_cb = KPIEvalCallback(EVAL_FREQ, EVAL_ZONES, SEED, MODEL_DIR, OUT_DIR / "eval_history.csv")
ckpt_cb = CheckpointCallback(save_freq=max(EVAL_FREQ // train_env.num_envs, 1),
                             save_path=str(MODEL_DIR / "checkpoints"), name_prefix="sac")

t_start = time.time()
try:
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=CallbackList([eval_cb, ckpt_cb]),
                log_interval=1)
finally:
    train_env.close()
train_minutes = (time.time() - t_start) / 60
model.save(MODEL_DIR / "final_model")
print(f"Training done in {train_minutes:.1f} min")

with open(OUT_DIR / "run_config.json", "w") as f:
    json.dump({
        "run_name": RUN_NAME, "seed": SEED, "reward_mode": REWARD_MODE,
        "reward_weights": REWARD_WEIGHTS, "total_timesteps": TOTAL_TIMESTEPS,
        "eval_freq": EVAL_FREQ, "eval_zones": list(EVAL_ZONES),
        "sac_params": {k: str(v) for k, v in SAC_PARAMS.items()},
        "device": DEVICE,
        "train_minutes": train_minutes,
    }, f, indent=2)


# %% 4. Final full-year evaluation on all 4 zones (final + best model)
final_model = SAC.load(MODEL_DIR / "final_model", device="cpu")
final_df = evaluate_sb3_policy(final_model, policy_name="SAC (final)", zones=EXPECTED_ZONES, seed=SEED)

best_path = MODEL_DIR / "best_model.zip"
if best_path.is_file():
    best_model = SAC.load(best_path, device="cpu")
    best_df = evaluate_sb3_policy(best_model, policy_name="SAC (best)", zones=EXPECTED_ZONES, seed=SEED)
    per_zone_df = pd.concat([final_df, best_df], ignore_index=True)
else:
    per_zone_df = final_df
per_zone_df.to_csv(OUT_DIR / "sac_per_zone_results.csv", index=False)

show_cols = ["Policy", "Zone", "Cum. Reward"] + KPI_COLS + ["raw_electricity_cost_usd", "raw_peak_demand_kw"]
print(per_zone_df[show_cols].to_string(index=False))


# %% 5. Comparison table vs baselines (macro average over 4 zones)
_baseline_candidates = [
    _REPO_ROOT / "section8_outputs" / "section8_mean_baselines.csv",
    _MOSTAFA_DIR / "section8_outputs" / "section8_mean_baselines.csv",
]
_baseline_path = next((p for p in _baseline_candidates if p.is_file()), _baseline_candidates[0])
baselines = pd.read_csv(_baseline_path)
rows = []
for _, b in baselines.iterrows():
    row = {"Policy": b["Policy"]}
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

comparison = pd.DataFrame(rows)
comparison.to_csv(OUT_DIR / "sac_vs_baselines.csv", index=False)
print("\nLower is better (No-Control = 1.0):")
print(comparison.round(4).to_string(index=False))


# %% 6. Plots: training reward, KPI learning curve, KPI bars vs baselines
# 6a. episode (= one zone-year) reward from the Monitor logs
fig, ax = plt.subplots(figsize=(8, 4))
for zone in EXPECTED_ZONES:
    log_file = OUT_DIR / "monitor" / f"{zone}.monitor.csv"
    if log_file.is_file():
        mon = pd.read_csv(log_file, skiprows=1)
        if len(mon) > 0:
            ax.plot(range(1, len(mon) + 1), mon["r"], marker="o", label=zone)
ax.set_xlabel("Training episode (1 year)")
ax.set_ylabel(f"Episode reward ({REWARD_MODE})")
ax.set_title("SAC training reward per zone")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "training_reward.png", dpi=150)

# 6b. KPI learning curve from the periodic evaluations
hist_file = OUT_DIR / "eval_history.csv"
if hist_file.is_file():
    hist = pd.read_csv(hist_file)
    fig, ax = plt.subplots(figsize=(8, 4))
    for col in ["Electricity Cost", "All-Time Peak", "Ramping", "Avg KPI Score"]:
        ax.plot(hist["timesteps"], hist[col], marker="o", label=col)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="No-Control")
    ax.set_xlabel("Training transitions")
    ax.set_ylabel("KPI (lower is better)")
    ax.set_title("SAC full-year KPIs during training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "kpi_learning_curve.png", dpi=150)

# 6c. KPI bars: baselines vs SAC
fig, ax = plt.subplots(figsize=(11, 4.5))
n_pol = len(comparison)
width = 0.8 / n_pol
x = np.arange(len(KPI_COLS))
for i, (_, row) in enumerate(comparison.iterrows()):
    ax.bar(x + i * width - 0.4 + width / 2, [row[c] for c in KPI_COLS], width, label=row["Policy"])
ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels(KPI_COLS, rotation=20, ha="right")
ax.set_ylabel("KPI vs No-Control (lower is better)")
ax.set_title("SAC vs baselines (4-zone average)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT_DIR / "kpi_vs_baselines.png", dpi=150)
print("Figures saved in", OUT_DIR)


# %% 7. Determinism audit of the saved model (required by the team workflow)
det_df = audit_sb3_checkpoint_determinism(
    str(MODEL_DIR / "final_model"), algo_cls=SAC, policy_name="SAC",
    zones=("ZONE1",), seed=SEED, mode="summary",
)
det_df.to_csv(OUT_DIR / "sac_determinism_audit.csv", index=False)
print(det_df[["Zone", "Exact Same-Runtime Equality?", "Numerical Equality (atol/rtol)?"]])
