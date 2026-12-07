# RL training — run guide (PPO / SAC / TD3)

## Files
| File | Owner | What it does |
| :--- | :--- | :--- |
| `reward_wrappers.py` | shared | Cost + peak + ramp reward and `make_train_vec_env()`. All 3 algorithms must use it with the same weights. |
| `ppo_training.py` | Mariam | PPO training + evaluation → `ppo_outputs/`, `models/ppo/` |
| `sac_training.py` | Ahmed | SAC training + evaluation → `sac_outputs/`, `models/sac/` |
| `td3_training.py` | Amr | Must save `td3_outputs/<run>/td3_per_zone_results.csv` (+ `eval_history.csv`, `run_config.json`) in the same format so the comparison picks it up. |
| `compare_algorithms.py` | shared | Final table + figures for the report → `comparison_outputs/` |

`citylearn_env_factory.py`, `obs_bounds_config.json` and `priced/` are unchanged.

## 0. Setup (once)
```bash
git clone https://github.com/AmrMaarouf/citylearn_Adv.ML.git
cd citylearn_Adv.ML
python -m venv .venv
# Windows:  .venv\Scripts\activate      Linux/Mac:  source .venv/bin/activate
pip install citylearn==3.6.0 stable-baselines3==2.9.0 gymnasium==1.3.0 matplotlib
```
Put the new `.py` files in the repo root (next to `citylearn_env_factory.py`).
Always run the scripts **from the repo root**.

## 1. Quick check (~8 min each)
In each training file set `QUICK_TEST = True`, then:
```bash
python ppo_training.py
python sac_training.py
```
It should end with a KPI table and `Exact Same-Runtime Equality? True`. Then set `QUICK_TEST = False`.

## 2. Full training (~1–1.5 h each on a laptop CPU)
```bash
python ppo_training.py     # 700k transitions, KPI eval every 100k
python sac_training.py     # 350k transitions, KPI eval every 50k
```
- Can run in two terminals at the same time if the PC has 4+ cores.
- The `[eval @ ...]` lines show the 8-KPI average during training; lower = better.

## 3. More seeds (recommended for the report)
Change `SEED = 43`, run again; then `SEED = 44`. Each seed gets its own folder.

## 4. Final comparison
```bash
python compare_algorithms.py
```
Outputs in `comparison_outputs/`:
- `final_comparison_table.csv` — 8 KPIs (mean ± std over seeds) for PPO/SAC/TD3 + baselines + training time
- `kpi_bars_all.png`, `learning_curves_all.png`
- `per_seed_results.csv`

Set `MODEL_VERSION = "best"` at the top to compare the best checkpoints instead of the final models.

## Outputs per training run
```
<algo>_outputs/<algo>_cost_peak_seed42/
    eval_history.csv, <algo>_per_zone_results.csv, <algo>_vs_baselines.csv
    training_reward.png, kpi_learning_curve.png, kpi_vs_baselines.png
    <algo>_determinism_audit.csv, run_config.json, monitor/
models/<algo>/<algo>_cost_peak_seed42/final_model.zip, best_model.zip
```

## If results are worse than BasicRBC
1. Train longer (`TOTAL_TIMESTEPS` ×2).
2. Raise the ramp weight: `REWARD_WEIGHTS = {"cost": 1.0, "peak": 1.0, "ramp": 3.0}` — change it in ALL scripts.
3. SAC only: `gradient_steps=4` (slower but learns faster per year of data).

## Reward
Formula, scales and the cost check are documented at the top of `reward_wrappers.py`.
`best_model` is selected on the same year used for evaluation (only one year of data exists), so report the **final** model as the main result.

## Git
```bash
git checkout -b <your_branch>        # first time only (Ahmed: git checkout Ahmed_SAC)
git add .
git commit -m "describe your change"
git pull origin main
git push origin <your_branch>
```
Models (`models/`) are small (~1–3 MB) and can be committed; checkpoints and quick-test folders are git-ignored.
