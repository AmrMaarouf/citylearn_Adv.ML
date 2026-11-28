# CityLearn 3.6.0 — Preprocessing & RL Environment Team Handoff Guide

**Owner:** Preprocessing & Environment Pipeline — Branch: `mostafa_preprocessing`  
**Runtime Platform:** `Windows 11` | Python `3.12.8`  
**Architecture:** Option A — Multi-Zone Shared Training (`ZONE1`, `ZONE2`, `ZONE3`, `ZONE4`, `central_agent=True`)

---

## 1. Verified Environment Contract (Do Not Modify Without Team Consensus)

| Property | Specification |
| :--- | :--- |
| **Control Mode** | `central_agent=True` (single centralized district agent controlling 9 buildings per zone) |
| **Wrapper Order** | `CityLearnEnv` -> `SharedMultiZoneObservationWrapper` -> `NormalizedActionWrapper` -> `SB3CentralAgentWrapper` |
| **Observation Space** | `Box(-1.0, 1.0, shape=(89,), dtype=np.float32)` — 3 cyclical features (`month`, `day_type`, `hour` -> 6 `sin/cos`) + 83 globally scaled features from frozen `obs_bounds_config.json` |
| **Action Space** | `Box(-1.0, 1.0, shape=(25,), dtype=np.float32)` — affine-mapped internally per zone to exact physical bounds `[L_z, H_z]` (`midpoint + norm * half_range`) |
| **Action Safety** | Explicit `ValueError` on `NaN`/`±Inf`/boolean/non-real/wrong-shape actions; during training `NormalizedActionWrapper` clips finite OOB actions to `[-1.0, 1.0]`, while `evaluate_sb3_policy()` strictly rejects OOB actions with `ValueError` |
| **Episode Horizon** | `time_steps - 1` transitions (`8,759` steps on 8,760-step annual zones) |
| **Default Reward** | `IndependentSACReward` (negative district `net_electricity_consumption`; unmodified) |
| **Vectorization** | Synchronous 4-zone `DummyVecEnv` (`seed=42`, per-zone seeds `seed + idx`) |
| **Public Factory API** | 19 exported symbols in `citylearn_env_factory.__all__` (7 constants, 3 wrapper classes, 9 functions) |

---

## 2. Runtime Stack & Installation

Package versions captured from the active runtime during Section 9 packaging:

| Package | Runtime Version |
| :--- | :---: |
| `python` | `3.12.8` |
| `citylearn` | `3.6.0` |
| `stable-baselines3` | `2.9.0` |
| `gymnasium` | `1.3.0` |
| `torch` | `2.14.1` |
| `numpy` | `2.5.2` |
| `pandas` | `3.0.5` |

Install matching dependencies in a fresh virtual environment before training:

```bash
pip install citylearn==3.6.0 stable-baselines3==2.9.0 gymnasium==1.3.0
```

---

## 3. Required Project Folder Structure

`citylearn_env_factory.py` resolves `priced/` and `obs_bounds_config.json` relative to its own file location (or an explicit `project_root` argument):

```text
citylearn_Adv.ML/
├── citylearn_env_factory.py        # Standalone importable RL environment factory (19 exports)
├── obs_bounds_config.json          # Frozen 4-zone global observation bounds (Section 5)
├── TEAM_HANDOFF_GUIDE.md           # This integration guide
├── preprocessing.ipynb             # Sections 1-9 audit & packaging notebook
├── priced/
│   ├── zone1_priced/schema.json
│   ├── zone2_priced/schema.json
│   ├── zone3_priced/schema.json
│   └── zone4_priced/schema.json
├── section7_outputs/               # Section 7 verification artifacts
├── section8_outputs/               # Section 8 baseline benchmarks & provenance
└── section9_outputs/
    └── section9_handoff_summary.json
```

---

## 4. Importing the Standalone Factory

```python
from pathlib import Path
from stable_baselines3 import PPO, SAC, TD3
from citylearn_env_factory import (
    make_env,
    make_multi_zone_vec_env,
    evaluate_sb3_policy,
    audit_sb3_checkpoint_determinism,
    EXPECTED_ZONES,
    GLOBAL_SEED,
)
```

---

## 5. Creating a Single-Zone Environment (`make_env`)

```python
env = make_env("ZONE1", seed=GLOBAL_SEED)
try:
    obs, info = env.reset(seed=GLOBAL_SEED)
    print(obs.shape, obs.dtype, env.action_space.shape)  # (89,) float32 (25,)
finally:
    env.close()
```

---

## 6. Creating the 4-Zone Training `DummyVecEnv` (`make_multi_zone_vec_env`)

```python
train_env = make_multi_zone_vec_env(zones=EXPECTED_ZONES, seed=GLOBAL_SEED)
try:
    obs_batch = train_env.reset()
    print(obs_batch.shape)  # (4, 89)
finally:
    train_env.close()
```

---

## 7. Algorithm Training Examples (PPO, SAC, TD3)

> **Scope Notice:** Section 9 PPO / SAC / TD3 smoke tests verify **API and interface compatibility only** (construction, reset, deterministic action prediction, and vectorized stepping). Actual learning performance and convergence are **not** evaluated in Section 9.

### 7A. PPO Training Example

```python
Path("models").mkdir(parents=True, exist_ok=True)
train_env = make_multi_zone_vec_env(zones=EXPECTED_ZONES, seed=42)
try:
    ppo_model = PPO("MlpPolicy", train_env, seed=42, verbose=1)
    ppo_model.learn(total_timesteps=200_000)
    ppo_model.save("models/ppo_multizone_citylearn")
finally:
    train_env.close()
```

### 7B. SAC Training Example

```python
Path("models").mkdir(parents=True, exist_ok=True)
train_env = make_multi_zone_vec_env(zones=EXPECTED_ZONES, seed=42)
try:
    sac_model = SAC("MlpPolicy", train_env, seed=42, verbose=1)
    sac_model.learn(total_timesteps=200_000)
    sac_model.save("models/sac_multizone_citylearn")
finally:
    train_env.close()
```

### 7C. TD3 Training Example

```python
Path("models").mkdir(parents=True, exist_ok=True)
train_env = make_multi_zone_vec_env(zones=EXPECTED_ZONES, seed=42)
try:
    td3_model = TD3("MlpPolicy", train_env, seed=42, verbose=1)
    td3_model.learn(total_timesteps=200_000)
    td3_model.save("models/td3_multizone_citylearn")
finally:
    train_env.close()
```

---

## 8. Saving, Loading & Closing Environments Safely

Always wrap training and evaluation environments in `try ... finally: env.close()` so file handles and CityLearn state are released even if an exception occurs. Load saved checkpoints explicitly on your target device:

```python
loaded_ppo = PPO.load("models/ppo_multizone_citylearn", device="cpu")
loaded_sac = SAC.load("models/sac_multizone_citylearn", device="cpu")
loaded_td3 = TD3.load("models/td3_multizone_citylearn", device="cpu")
```

---

## 9. Standardized Full-Year Evaluation & Checkpoint Determinism Audit

### 9A. Full-Year Multi-Zone Evaluation (`evaluate_sb3_policy`)

```python
results_df = evaluate_sb3_policy(
    loaded_ppo,
    policy_name="PPO",
    zones=EXPECTED_ZONES,
    seed=42,
)
print(results_df[[
    "Policy", "Zone", "Steps", "Cum. Reward",
    "Electricity Cost", "Net Consumption", "Carbon Emissions",
    "All-Time Peak", "Daily Peak Avg", "Ramping",
    "1 - Daily LF", "1 - Monthly LF",
]])
```

### 9B. Repeated-Evaluation Checkpoint Determinism Audit

```python
# Default `mode="trajectory"` compares full obs, action, reward, and term/trunc trajectories
# plus all 8 official KPIs and supplemental raw metrics on the same runtime/device.
det_df = audit_sb3_checkpoint_determinism(
    "models/ppo_multizone_citylearn",
    algo_cls=PPO,
    policy_name="PPO",
    zones=("ZONE1",),
    seed=42,
    mode="trajectory",   # Use mode="summary" for lower memory aggregate-only check
)
print(det_df)
```

> **Determinism Caveat:** Passing `audit_sb3_checkpoint_determinism()` confirms repeated-run determinism within the same machine, Python/library versions, and device; it does **not** guarantee bit-identical reproducibility across different CPUs/GPUs, operating systems, or library versions.

---

## 10. Verified Section 8 Four-Zone Baseline Benchmarks (Seed=42, All 8 Official KPIs)

Compare all trained RL agents against these verified Section 8 four-zone macro-average baselines (stored in `section8_outputs/section8_mean_baselines.csv`; negative Δ% = lower / better):

| Policy | Macro Reward | Electricity Cost (Δ%) | Net Consumption (Δ%) | Carbon Emissions (Δ%) | All-Time Peak (Δ%) | Daily Peak Avg (Δ%) | Ramping (Δ%) | 1 - Daily LF (Δ%) | 1 - Monthly LF (Δ%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No-Control (Zero Action)** | `-1,350,876.9` | `1.0000 (+0.00%)` | `1.0000 (+0.00%)` | `1.0000 (+0.00%)` | `1.0000 (+0.00%)` | `1.0000 (+0.00%)` | `1.0000 (+0.00%)` | `1.0000 (+0.00%)` | `1.0000 (+0.00%)` |
| **CityLearn BasicRBC** | `-1,404,462.7` | **`0.8901 (-10.99%)`** | `1.0428 (+4.28%)` | `1.0234 (+2.34%)` | **`0.8130 (-18.70%)`** | `1.0680 (+6.80%)` | `1.2724 (+27.24%)` | `1.0892 (+8.92%)` | `0.9736 (-2.64%)` |
| **SB3 TariffAwareRBC (Heuristic)** | `-1,422,601.2` | `0.9539 (-4.61%)` | `1.0636 (+6.36%)` | `1.0468 (+4.68%)` | `0.9938 (-0.62%)` | `1.0587 (+5.87%)` | `1.3375 (+33.75%)` | `1.0475 (+4.75%)` | `0.9710 (-2.90%)` |

---

## 11. Critical Scientific Warnings & Statistical Scope

1. **Reward-Alignment Warning (Sections 4 & 8):**  
   The default schema reward (`IndependentSACReward`) penalizes net electricity consumption (kWh) and **does not directly optimize electricity cost ($)**. As proven in Section 8, `CityLearn BasicRBC` lowers electricity cost by **10.99%** and peak demand by **18.70%**, yet receives a *more negative* cumulative reward (`-1,404,462.7` vs. `-1,350,876.9`) due to storage round-trip losses (`+4.28%` net consumption). Confirm as a team whether to retain the default reward or design a documented cost/peak-aware reward wrapper during training.
2. **Do Not Compare Policies by Cumulative Reward Alone:**  
   Cumulative reward reflects one scalar training signal (`IndependentSACReward`), not a balanced score over all 8 district KPIs. Always report all 8 official CityLearn KPIs from `evaluate_sb3_policy()`.
3. **Spatial Variability vs. Multi-Seed Uncertainty:**  
   The `± Std` values in `section8_outputs/section8_mean_baselines.csv` represent **spatial standard deviation across `ZONE1-ZONE4` at a single seed (`seed=42`)**, NOT multi-seed statistical confidence intervals. For RL training comparison, evaluate trained algorithms across multiple training seeds if claiming statistical significance.

---

## 12. Common Troubleshooting Cases

| Issue | Likely Cause | Resolution |
| :--- | :--- | :--- |
| `FileNotFoundError: obs_bounds_config.json` | Script run from another directory or bounds file missing | Keep `obs_bounds_config.json` alongside `citylearn_env_factory.py` or pass `project_root=...` |
| `FileNotFoundError: Missing required priced CityLearn schema` | Missing `priced/zone*_priced/schema.json` folders | Ensure `priced/` directory is present at `project_root` |
| `ValueError: Normalized action contains NaN or Inf` | Unstable policy update / exploding gradients | Lower learning rate, enable gradient clipping, inspect actor outputs |
| `ValueError: action out of [-1, 1] bounds` during evaluation | Policy emitted OOB action passed to `evaluate_sb3_policy()` | Clip policy outputs or verify SB3 action-space clipping; `evaluate_sb3_policy()` enforces strict bounds |
| Unexpected observation drift | Wrapping `make_env()` inside `VecNormalize(norm_obs=True)` or CityLearn's `NormalizedObservationWrapper` | **Do not double-normalize** observations; they are already in `[-1, 1]` |
| `PermissionError` during `os.replace` on Windows | Target CSV/JSON file held open by Excel or another viewer | Close external viewers before re-running export scripts |
| `DummyVecEnv` episode ends mid-rollout | SB3 `DummyVecEnv` auto-resets completed sub-envs | Use `evaluate_sb3_policy()` (standalone envs) for clean full-year KPI evaluation |

---

## 13. Git Handoff Commands (`mostafa_preprocessing`)

```bash
git status
git add preprocessing.ipynb citylearn_env_factory.py obs_bounds_config.json TEAM_HANDOFF_GUIDE.md
git add section7_outputs/ section8_outputs/ section9_outputs/
git commit -m "Complete Section 9 hardening: standalone SB3 factory, frozen bounds, and team handoff"
git push -u origin mostafa_preprocessing
```
