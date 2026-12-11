"""
Cost & peak aware reward for the shared CityLearn environment.

Why: the default IndependentSACReward only penalizes kWh imported, it never
sees the electricity price. So a model trained on it is not trained to lower
the Electricity Cost KPI we report. This wrapper replaces the reward only;
observations, actions and the env contract from citylearn_env_factory are
left untouched.

Reward at every hour t (all terms are >= 0, so the reward is <= 0):

    cost_t  = sum over buildings of max(net_kWh_b * price_t, 0)     ($)
    import_t = max(sum over buildings of net_kWh_b, 0)               (kWh)

    reward = -( W_COST * cost_t / COST_SCALE
              + W_PEAK * (import_t / LOAD_SCALE) ** 2
              + W_RAMP * |import_t - import_{t-1}| / LOAD_SCALE )

- The cost term uses the same definition as CityLearn's `cost_total` KPI
  (exported energy is not credited), checked: summing it over a No-Control
  year of ZONE1 gives 579,019.9 $ = the baseline table value.
- The squared import term punishes high hours much more than normal hours,
  which pushes the agent to flatten peaks (All-Time / Daily Peak KPIs).
- The ramp term discourages big jumps hour to hour (Ramping KPI).

Scales were chosen from a No-Control year so each term is around 0.1 - 1:
  cost per hour: mean 49-66 $, max ~400 $ -> COST_SCALE = 100
  district import: mean 130-175 kWh, max ~580 kWh -> LOAD_SCALE = 500

IMPORTANT for the team: PPO, SAC and TD3 must all be trained with the SAME
reward_mode and weights, otherwise the comparison is not fair.
"""

import sys
from pathlib import Path
from typing import List, Optional

import gymnasium as gym
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

_MOSTAFA_DIR = Path(__file__).resolve().parent / "mostafa"
if _MOSTAFA_DIR.is_dir() and str(_MOSTAFA_DIR) not in sys.path:
    sys.path.insert(0, str(_MOSTAFA_DIR))

from citylearn_env_factory import EXPECTED_ZONES, GLOBAL_SEED, make_env

COST_SCALE = 100.0
LOAD_SCALE = 500.0

DEFAULT_WEIGHTS = {"cost": 1.0, "peak": 1.0, "ramp": 1.0}


class CostPeakRewardWrapper(gym.Wrapper):
    """Replaces the env reward with the cost + peak + ramp reward above."""

    def __init__(self, env, weights: Optional[dict] = None):
        super().__init__(env)
        if weights is None:
            weights = DEFAULT_WEIGHTS
        self.w_cost = float(weights["cost"])
        self.w_peak = float(weights["peak"])
        self.w_ramp = float(weights["ramp"])
        self.prev_import = None

    def reset(self, **kwargs):
        self.prev_import = None
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, original_reward, terminated, truncated, info = self.env.step(action)

        city = self.env.unwrapped          # the raw CityLearnEnv
        t = city.time_step - 1             # index of the hour that just happened

        cost = 0.0
        net_load = 0.0
        for building in city.buildings:
            cost += max(float(building.net_electricity_consumption_cost[t]), 0.0)
            net_load += float(building.net_electricity_consumption[t])
        grid_import = max(net_load, 0.0)

        if self.prev_import is None:
            ramp = 0.0
        else:
            ramp = abs(grid_import - self.prev_import)
        self.prev_import = grid_import

        cost_term = cost / COST_SCALE
        peak_term = (grid_import / LOAD_SCALE) ** 2
        ramp_term = ramp / LOAD_SCALE
        reward = -(self.w_cost * cost_term + self.w_peak * peak_term + self.w_ramp * ramp_term)

        # keep the parts so they can be logged / plotted later
        info = dict(info)
        info["original_reward"] = original_reward
        info["cost_usd"] = cost
        info["grid_import_kwh"] = grid_import
        info["cost_term"] = cost_term
        info["peak_term"] = peak_term
        info["ramp_term"] = ramp_term
        return obs, float(reward), terminated, truncated, info


def make_reward_env(zone_name: str, seed: int = GLOBAL_SEED,
                    reward_mode: str = "cost_peak", weights: Optional[dict] = None):
    """One zone env (same as make_env) with the chosen reward.

    reward_mode:
      "default"   -> keep CityLearn's IndependentSACReward
      "cost_peak" -> CostPeakRewardWrapper
    """
    env = make_env(zone_name, seed=seed)
    if reward_mode == "cost_peak":
        env = CostPeakRewardWrapper(env, weights)
    elif reward_mode != "default":
        raise ValueError(f"Unknown reward_mode {reward_mode!r}; use 'default' or 'cost_peak'.")
    return env


def make_train_vec_env(zones: List[str] = EXPECTED_ZONES, seed: int = GLOBAL_SEED,
                       reward_mode: str = "cost_peak", weights: Optional[dict] = None,
                       monitor_dir: Optional[str] = None) -> DummyVecEnv:
    """4-zone DummyVecEnv like make_multi_zone_vec_env (zone i gets seed + i),
    plus the reward wrapper and a Monitor so SB3 logs yearly episode rewards."""

    def make_thunk(zone_name, zone_seed, idx):
        def _init():
            env = make_reward_env(zone_name, seed=zone_seed,
                                  reward_mode=reward_mode, weights=weights)
            log_file = None
            if monitor_dir is not None:
                log_file = f"{monitor_dir}/{zone_name}"
            return Monitor(env, filename=log_file,
                           info_keywords=())
        return _init

    thunks = []
    for idx, zone_name in enumerate(zones):
        thunks.append(make_thunk(zone_name, int(seed) + idx, idx))
    vec_env = DummyVecEnv(thunks)
    vec_env.seed(int(seed))
    return vec_env
