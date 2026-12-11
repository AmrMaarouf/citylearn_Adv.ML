"""
CityLearn 3.6.0 Multi-Zone Shared RL Environment Factory
Advanced Machine Learning Project — Preprocessing & Environment Interface

Verified Architectural Contract (Sections 4-9):
  - Training Strategy: Option A — Multi-Zone Shared Training across ZONE1-ZONE4
  - Control Mode:      central_agent=True (single centralized district agent)
  - Wrapper Stack:     CityLearnEnv -> SharedMultiZoneObservationWrapper
                       -> NormalizedActionWrapper -> SB3CentralAgentWrapper
  - Observation Space: Box(-1.0, 1.0, shape=(89,), dtype=float32)
                       (3 cyclical features -> 6 sin/cos + 83 globally scaled features)
  - Action Space:      Box(-1.0, 1.0, shape=(25,), dtype=float32)
                       (zone-specific affine mapping: midpoint + norm * half_range)
  - Episode Horizon:   time_steps - 1 transitions (8,759 on 8,760-step annual zones)
  - RL Compatibility:  Gymnasium & Stable-Baselines3 (PPO, SAC, TD3) with DummyVecEnv
  - Public API:        19 exported symbols in __all__ (7 constants, 3 wrappers, 9 functions)

Standalone Independence:
  This module has ZERO dependency on Jupyter notebooks, IPython, or notebook globals.
  It resolves `priced/zone*_priced/schema.json` and `obs_bounds_config.json` relative
  to its own file location (or an explicitly supplied `project_root`).
"""

from __future__ import annotations

import inspect
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from citylearn.citylearn import CityLearnEnv
from stable_baselines3.common.vec_env import DummyVecEnv

GLOBAL_SEED: int = 42
EXPECTED_ZONES: List[str] = ["ZONE1", "ZONE2", "ZONE3", "ZONE4"]
EXPECTED_RAW_OBS_DIM: int = 86
EXPECTED_OBS_DIM: int = 89
EXPECTED_ACTION_DIM: int = 25

CYCLICAL_PERIODS: Dict[str, float] = {
    "month": 12.0,
    "day_type": 7.0,
    "hour": 24.0,
}

# Documented numerical validation tolerances
SPAN_RTOL: float = 1e-6
SPAN_ATOL: float = 1e-9
BUILDING_SUM_RTOL: float = 1e-5
BUILDING_SUM_ATOL: float = 1e-4

STATUS_AVAILABLE: str = "AVAILABLE"
STATUS_UNAVAILABLE_TIMESTEP: str = "UNAVAILABLE_TIMESTEP_DURATION_MISSING"

CORE_KPI_MAP: Dict[str, str] = {
    "cost_total": "Electricity Cost",
    "electricity_consumption_total": "Net Consumption",
    "carbon_emissions_total": "Carbon Emissions",
    "all_time_peak_average": "All-Time Peak",
    "daily_peak_average": "Daily Peak Avg",
    "ramping_average": "Ramping",
    "daily_one_minus_load_factor_average": "1 - Daily LF",
    "monthly_one_minus_load_factor_average": "1 - Monthly LF",
}

REQUIRED_CORE_KPI_KEYS: Tuple[str, ...] = tuple(CORE_KPI_MAP.keys())

DEFAULT_PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Canonical 19 public API exports (7 constants, 3 wrapper classes, 9 functions)
__all__ = [
    "GLOBAL_SEED",
    "EXPECTED_ZONES",
    "EXPECTED_RAW_OBS_DIM",
    "EXPECTED_OBS_DIM",
    "EXPECTED_ACTION_DIM",
    "CYCLICAL_PERIODS",
    "CORE_KPI_MAP",
    "SharedMultiZoneObservationWrapper",
    "NormalizedActionWrapper",
    "SB3CentralAgentWrapper",
    "get_priced_schemas",
    "validate_bounds_config",
    "fit_global_obs_bounds",
    "load_obs_bounds_config",
    "make_env",
    "make_multi_zone_vec_env",
    "extract_district_kpis",
    "evaluate_sb3_policy",
    "audit_sb3_checkpoint_determinism",
]


def _resolve_priced_dir(root: Path, explicit_root: bool) -> Path:
    candidates = [root / "priced", root / "data" / "priced"]
    if not explicit_root:
        candidates.extend([root.parent / "data" / "priced", root.parent / "priced"])
    for cand in candidates:
        if (cand / "zone1_priced" / "schema.json").is_file() or cand.is_dir():
            return cand
    return candidates[0]


def get_priced_schemas(
    project_root: Optional[Path | str] = None,
    verify_exists: bool = False,
) -> Dict[str, Path]:
    """
    Return ordered mapping of ZONE1..ZONE4 -> priced schema.json paths.
    Resolves relative to this module's directory (or repo `data/priced`) unless
    `project_root` is provided. Never falls back silently to unrelated datasets.
    """
    explicit_root = project_root is not None
    root = Path(project_root).resolve() if explicit_root else DEFAULT_PROJECT_ROOT
    priced_dir = _resolve_priced_dir(root, explicit_root=explicit_root)
    schemas = {
        "ZONE1": (priced_dir / "zone1_priced" / "schema.json").resolve(),
        "ZONE2": (priced_dir / "zone2_priced" / "schema.json").resolve(),
        "ZONE3": (priced_dir / "zone3_priced" / "schema.json").resolve(),
        "ZONE4": (priced_dir / "zone4_priced" / "schema.json").resolve(),
    }
    if verify_exists:
        missing = [f"{z}: {p}" for z, p in schemas.items() if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing required priced CityLearn schema file(s): " + "; ".join(missing)
            )
    return schemas


def validate_bounds_config(bounds_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Strictly validates observation bounds and the 89-dim feature engineering contract
    before any environment is constructed.

    Note on CityLearn 3.6.0 `central_agent=True` naming:
      Per-building observation names (e.g., `indoor_dry_bulb_temperature`, `cooling_storage_soc`)
      repeat across Buildings 1-9 in `observation_names[0]` (86 positional features across
      29 distinct feature types). The 3 district-shared cyclical features (`month`, `day_type`,
      `hour`) and their 6 engineered sin/cos outputs MUST each appear exactly once.

    Tolerances:
      - `span` vs `(global_high - global_low)` checked via
        `np.allclose(..., rtol=SPAN_RTOL (1e-6), atol=SPAN_ATOL (1e-9))`.
    """
    if not isinstance(bounds_config, dict):
        raise TypeError(f"bounds_config must be a dict, got {type(bounds_config).__name__}.")

    required_keys = ("zones_fitted", "raw_obs_names", "global_low", "global_high", "span")
    missing_keys = [k for k in required_keys if k not in bounds_config]
    if missing_keys:
        raise ValueError(f"bounds_config missing required key(s): {missing_keys}")

    zones_fitted = list(bounds_config["zones_fitted"])
    if zones_fitted != EXPECTED_ZONES:
        raise ValueError(
            f"zones_fitted must match {EXPECTED_ZONES} in exact order, got {zones_fitted}."
        )

    raw_list = list(bounds_config["raw_obs_names"])
    if len(raw_list) != EXPECTED_RAW_OBS_DIM or not all(
        isinstance(n, str) and n.strip() != "" for n in raw_list
    ):
        raise ValueError(
            f"Expected {EXPECTED_RAW_OBS_DIM} non-empty raw observation names, got len={len(raw_list)}."
        )
    raw_names = [str(n) for n in raw_list]

    if "cyclical_periods" in bounds_config:
        cfg_cyc = bounds_config["cyclical_periods"]
        if not isinstance(cfg_cyc, dict) or set(cfg_cyc.keys()) != set(CYCLICAL_PERIODS.keys()):
            raise ValueError(
                f"cyclical_periods keys mismatch: expected {sorted(CYCLICAL_PERIODS.keys())}, "
                f"got {cfg_cyc!r}"
            )
        for k, exp_p in CYCLICAL_PERIODS.items():
            val_p = float(cfg_cyc[k])
            if not math.isfinite(val_p) or not math.isclose(val_p, exp_p, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"cyclical_periods[{k!r}] must equal {exp_p}, got {val_p!r}."
                )

    cyc_counts = {c: raw_names.count(c) for c in CYCLICAL_PERIODS}
    if any(cnt != 1 for cnt in cyc_counts.values()):
        raise ValueError(
            f"raw_obs_names must contain each cyclical feature {sorted(CYCLICAL_PERIODS.keys())} "
            f"exactly once; got counts={cyc_counts}."
        )

    engineered_names: List[str] = []
    for name in raw_names:
        if name in CYCLICAL_PERIODS:
            engineered_names.extend([f"{name}_sin", f"{name}_cos"])
        else:
            engineered_names.append(name)

    if len(engineered_names) != EXPECTED_OBS_DIM:
        raise ValueError(
            f"Engineered observation dimension must equal {EXPECTED_OBS_DIM}, "
            f"computed {len(engineered_names)}."
        )
    for cyc_name in CYCLICAL_PERIODS:
        for suf in ("sin", "cos"):
            eng_name = f"{cyc_name}_{suf}"
            if engineered_names.count(eng_name) != 1:
                raise ValueError(
                    f"Engineered cyclical feature `{eng_name}` must appear exactly once, "
                    f"found {engineered_names.count(eng_name)}."
                )

    if "output_obs_dim" in bounds_config and int(bounds_config["output_obs_dim"]) != EXPECTED_OBS_DIM:
        raise ValueError(
            f"output_obs_dim mismatch: expected {EXPECTED_OBS_DIM}, "
            f"got {bounds_config['output_obs_dim']!r}"
        )

    for key in ("global_low", "global_high", "span"):
        raw_arr = np.asarray(bounds_config[key])
        if raw_arr.ndim != 1:
            raise ValueError(f"`{key}` must be 1D, got shape {raw_arr.shape}.")
        if np.issubdtype(raw_arr.dtype, np.bool_):
            raise ValueError(f"`{key}` has invalid boolean dtype.")

    g_low = np.asarray(bounds_config["global_low"], dtype=np.float64)
    g_high = np.asarray(bounds_config["global_high"], dtype=np.float64)
    span = np.asarray(bounds_config["span"], dtype=np.float64)

    if not (g_low.shape == g_high.shape == span.shape == (len(raw_names),)):
        raise ValueError(
            f"Shape mismatch: global_low={g_low.shape}, global_high={g_high.shape}, "
            f"span={span.shape}, raw_obs_names={len(raw_names)}."
        )

    if not (np.isfinite(g_low).all() and np.isfinite(g_high).all() and np.isfinite(span).all()):
        raise ValueError("Bounds arrays contain NaN or Inf values.")

    if not bool((g_high >= g_low).all()):
        bad_idx = np.where(g_high < g_low)[0].tolist()
        raise ValueError(f"global_high < global_low at indices {bad_idx}.")

    if not bool((span >= 0.0).all()):
        bad_idx = np.where(span < 0.0)[0].tolist()
        raise ValueError(f"Negative span values at indices {bad_idx}.")

    expected_span = g_high - g_low
    if not bool(np.allclose(span, expected_span, rtol=SPAN_RTOL, atol=SPAN_ATOL)):
        max_diff = float(np.max(np.abs(span - expected_span)))
        raise ValueError(
            f"span is inconsistent with (global_high - global_low): max_abs_diff={max_diff:.3e} "
            f"(rtol={SPAN_RTOL}, atol={SPAN_ATOL})."
        )

    cyclical_declared_bounds = {}
    for cyc_name, period in CYCLICAL_PERIODS.items():
        idx = raw_names.index(cyc_name)
        cyclical_declared_bounds[cyc_name] = {
            "index": idx,
            "declared_low": float(g_low[idx]),
            "declared_high": float(g_high[idx]),
            "expected_1_to_period": [1.0, float(period)],
            "matches_1_to_period": bool(
                math.isclose(float(g_low[idx]), 1.0, abs_tol=1e-6)
                and math.isclose(float(g_high[idx]), float(period), abs_tol=1e-6)
            ),
        }

    return {
        "valid": True,
        "zones_match": True,
        "raw_obs_dim": len(raw_names),
        "unique_raw_obs_types": len(set(raw_names)),
        "engineered_obs_dim": len(engineered_names),
        "unique_engineered_obs_types": len(set(engineered_names)),
        "span_max_abs_diff": float(np.max(np.abs(span - expected_span))),
        "zero_span_count": int(np.sum(span <= 1e-12)),
        "cyclical_declared_bounds": cyclical_declared_bounds,
    }


def fit_global_obs_bounds(
    schema_dict: Optional[Dict[str, Path]] = None,
    seed: int = GLOBAL_SEED,
) -> Dict[str, Any]:
    """
    Aggregate declared CityLearn observation_space[0].low/high across all four zones.
    NOTE: Production training & evaluation should load the frozen `obs_bounds_config.json`
    via `load_obs_bounds_config()` rather than refitting.
    """
    schemas = schema_dict if schema_dict is not None else get_priced_schemas(verify_exists=True)
    if list(schemas.keys()) != EXPECTED_ZONES:
        raise ValueError(f"Expected zone keys {EXPECTED_ZONES}, got {list(schemas.keys())}.")

    lows, highs = [], []
    ref_names: Optional[List[str]] = None

    for z_name, s_path in schemas.items():
        s_file = Path(s_path)
        if not s_file.is_file():
            raise FileNotFoundError(f"Missing schema for {z_name}: {s_file}")
        env_tmp = CityLearnEnv(str(s_file), central_agent=True, random_seed=seed)
        try:
            obs_space = env_tmp.observation_space[0]
            obs_names = list(env_tmp.observation_names[0])
            if ref_names is None:
                ref_names = obs_names
            elif obs_names != ref_names:
                raise ValueError(f"Observation ordering mismatch in {z_name}.")
            lows.append(obs_space.low.astype(np.float64))
            highs.append(obs_space.high.astype(np.float64))
        finally:
            if hasattr(env_tmp, "close"):
                env_tmp.close()

    global_low = np.min(np.vstack(lows), axis=0)
    global_high = np.max(np.vstack(highs), axis=0)
    span = global_high - global_low

    cfg = {
        "bounds_source": "CityLearn Declared observation_space[0].low/high",
        "zones_fitted": list(schemas.keys()),
        "raw_obs_names": ref_names,
        "global_low": global_low,
        "global_high": global_high,
        "span": span,
        "cyclical_periods": dict(CYCLICAL_PERIODS),
        "output_obs_dim": EXPECTED_OBS_DIM,
    }
    validate_bounds_config(cfg)
    return cfg


def load_obs_bounds_config(
    config_path: Optional[Path | str] = None,
    project_root: Optional[Path | str] = None,
    allow_refit: bool = False,
) -> Dict[str, Any]:
    """
    Load frozen global observation bounds from `obs_bounds_config.json` and validate strictly.
    Raises FileNotFoundError if missing unless `allow_refit=True` is explicitly passed.
    """
    root = Path(project_root).resolve() if project_root is not None else DEFAULT_PROJECT_ROOT
    if config_path is not None:
        path = Path(config_path).resolve()
    else:
        path = root / "obs_bounds_config.json"
        if not path.is_file() and project_root is not None:
            alt_path = root / "mostafa" / "obs_bounds_config.json"
            if alt_path.is_file():
                path = alt_path
    if not path.is_file():
        if allow_refit:
            return fit_global_obs_bounds(
                get_priced_schemas(root, verify_exists=True), seed=GLOBAL_SEED
            )
        raise FileNotFoundError(
            f"Frozen observation bounds file not found: {path}. "
            "Run Section 9 packaging or pass `allow_refit=True` explicitly."
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    cfg = {
        "bounds_source": data.get("bounds_source", str(path.name)),
        "zones_fitted": list(data["zones_fitted"]),
        "raw_obs_names": list(data["raw_obs_names"]),
        "global_low": np.asarray(data["global_low"], dtype=np.float64),
        "global_high": np.asarray(data["global_high"], dtype=np.float64),
        "span": np.asarray(data["span"], dtype=np.float64),
        "cyclical_periods": data.get("cyclical_periods", dict(CYCLICAL_PERIODS)),
        "output_obs_dim": int(data.get("output_obs_dim", EXPECTED_OBS_DIM)),
    }
    validate_bounds_config(cfg)
    return cfg


def _normalize_info_dict(info_raw: Any) -> Dict[str, Any]:
    if isinstance(info_raw, dict):
        return info_raw
    if isinstance(info_raw, (list, tuple)):
        return {"entries": list(info_raw)}
    return {}


def _is_real_numeric_dtype(dtype: Any) -> bool:
    return bool(
        (np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.floating))
        and not np.issubdtype(dtype, np.bool_)
    )


def _coerce_strict_scalar_reward(reward_raw: Any) -> float:
    if isinstance(reward_raw, (bool, np.bool_)):
        raise ValueError(f"Boolean reward is invalid: {reward_raw!r}")
    arr = np.asarray(reward_raw)
    if arr.size != 1 or not _is_real_numeric_dtype(arr.dtype):
        raise ValueError(f"Expected 1-element real numeric reward, got {reward_raw!r} (dtype={arr.dtype})")
    val = float(arr.reshape(-1)[0])
    if not math.isfinite(val):
        raise ValueError(f"Non-finite reward returned: {val!r}")
    return val


def _coerce_strict_bool_flag(flag_raw: Any, flag_name: str) -> bool:
    if isinstance(flag_raw, (bool, np.bool_)):
        return bool(flag_raw)
    if isinstance(flag_raw, (list, tuple, np.ndarray)):
        arr = np.asarray(flag_raw)
        if arr.ndim <= 1 and arr.size == 1 and np.issubdtype(arr.dtype, np.bool_):
            return bool(arr.reshape(-1)[0])
    raise TypeError(
        f"Invalid `{flag_name}` flag returned by environment: "
        f"type={type(flag_raw).__name__}, value={flag_raw!r}"
    )


def _validate_zone_list(zones: Iterable[str], allow_subset: bool = True) -> List[str]:
    zone_list = list(zones)
    if len(zone_list) == 0:
        raise ValueError("`zones` must be a non-empty sequence of zone names.")
    if len(set(zone_list)) != len(zone_list):
        raise ValueError(f"Duplicate zone names are not allowed: {zone_list}")
    unknown = [z for z in zone_list if z not in EXPECTED_ZONES]
    if unknown:
        raise ValueError(f"Unknown zone name(s): {unknown}. Expected subset of {EXPECTED_ZONES}.")
    if not allow_subset and zone_list != EXPECTED_ZONES:
        raise ValueError(
            f"Full-project Option A training requires exact zone order {EXPECTED_ZONES}, "
            f"got {zone_list}. Pass `require_all_zones=False` to override intentionally."
        )
    return zone_list


class SharedMultiZoneObservationWrapper(gym.Wrapper):
    """
    Unified 89-dim [-1, 1] float32 observation wrapper shared across ZONE1-ZONE4.
    - Rejects invalid shapes, boolean/non-real dtypes, NaN, and Inf BEFORE clipping.
    - Preserves cyclical encoding for (month, day_type, hour) in their schema positions.
    - Preserves zero-span handling (mapping to 0.0 without division by zero) while
      still detecting and counting raw drift away from zero-span bounds as OOB.
    - Records lightweight O(1)-memory pre-clipping & cyclical-domain diagnostics.
    """

    def __init__(self, env: CityLearnEnv, bounds_config: Dict[str, Any]):
        super().__init__(env)
        validate_bounds_config(bounds_config)

        if not (isinstance(env.observation_names, list) and len(env.observation_names) == 1):
            raise ValueError(
                "SharedMultiZoneObservationWrapper requires central_agent=True "
                "with 1-element observation_names list."
            )

        self._raw_names = [str(n) for n in env.observation_names[0]]
        expected_raw_names = [str(n) for n in bounds_config["raw_obs_names"]]
        if self._raw_names != expected_raw_names:
            raise ValueError(
                "Environment observation names/ordering do not match frozen bounds_config!"
            )

        self._raw_dim = len(self._raw_names)
        self._global_low = np.asarray(bounds_config["global_low"], dtype=np.float64)
        self._span = np.asarray(bounds_config["span"], dtype=np.float64)

        self._engineered_names: List[str] = []
        cyc_raw, cyc_sin, cyc_cos, cyc_per, cyc_names = [], [], [], [], []
        cont_raw, cont_out = [], []

        out_pos = 0
        for i, name in enumerate(self._raw_names):
            if name in CYCLICAL_PERIODS:
                self._engineered_names.extend([f"{name}_sin", f"{name}_cos"])
                cyc_raw.append(i)
                cyc_sin.append(out_pos)
                cyc_cos.append(out_pos + 1)
                cyc_per.append(CYCLICAL_PERIODS[name])
                cyc_names.append(name)
                out_pos += 2
            else:
                self._engineered_names.append(name)
                cont_raw.append(i)
                cont_out.append(out_pos)
                out_pos += 1

        if out_pos != EXPECTED_OBS_DIM or len(self._engineered_names) != EXPECTED_OBS_DIM:
            raise ValueError(
                f"Engineered observation contract violated: dim={out_pos}, "
                f"names_len={len(self._engineered_names)}."
            )
        if len(cyc_names) != len(CYCLICAL_PERIODS) or set(cyc_names) != set(CYCLICAL_PERIODS.keys()):
            raise ValueError(
                f"Cyclical feature extraction mismatch: extracted {cyc_names}."
            )

        self._cyc_names = cyc_names
        self._cyc_raw_idx = np.asarray(cyc_raw, dtype=np.int64)
        self._cyc_out_sin = np.asarray(cyc_sin, dtype=np.int64)
        self._cyc_out_cos = np.asarray(cyc_cos, dtype=np.int64)
        self._cyc_periods = np.asarray(cyc_per, dtype=np.float64)

        self._cont_raw_idx = np.asarray(cont_raw, dtype=np.int64)
        self._cont_out_idx = np.asarray(cont_out, dtype=np.int64)
        self._cont_low = self._global_low[self._cont_raw_idx]
        self._cont_span = self._span[self._cont_raw_idx]
        self._cont_zero_mask = (self._cont_span <= 1e-12)
        self._cont_safe_span = np.where(self._cont_zero_mask, 1.0, self._cont_span)

        self._out_dim = out_pos
        self._shared_box = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self._out_dim,), dtype=np.float32
        )

        # Lightweight O(1)-memory diagnostics
        self.last_preclip_obs: Optional[np.ndarray] = None
        self.last_preclip_oob_count: int = 0
        self.total_preclip_oob_events: int = 0
        self.last_zero_span_drift_count: int = 0
        self.total_zero_span_drift_events: int = 0
        self._cyc_observed_values: Dict[str, set] = {n: set() for n in self._cyc_names}

    @property
    def observation_space(self):
        return [self._shared_box]

    @property
    def observation_names(self):
        return [list(self._engineered_names)]

    def get_cyclical_domain_audit(self) -> Dict[str, Dict[str, Any]]:
        """Report observed raw values for month, day_type, and hour against [1..period]."""
        audit = {}
        for name, period in zip(self._cyc_names, self._cyc_periods):
            vals = sorted(self._cyc_observed_values[name])
            expected_set = {float(v) for v in range(1, int(period) + 1)}
            in_domain = all(v in expected_set for v in vals) if vals else False
            audit[name] = {
                "period": float(period),
                "observed_unique": vals,
                "observed_count": len(vals),
                "within_1_to_period": bool(in_domain),
                "exact_1_to_period_coverage": bool(set(vals) == expected_set),
            }
        return audit

    def transform_single_obs(self, raw_obs_1d: np.ndarray) -> np.ndarray:
        raw_arr = np.asarray(raw_obs_1d)
        if raw_arr.ndim != 1 or raw_arr.shape[0] != self._raw_dim:
            raise ValueError(
                f"Raw observation shape mismatch: expected ({self._raw_dim},), got {raw_arr.shape}."
            )
        if not _is_real_numeric_dtype(raw_arr.dtype):
            raise ValueError(f"Raw observation has non-real/boolean dtype: {raw_arr.dtype}.")

        raw_f64 = raw_arr.astype(np.float64)
        if not np.isfinite(raw_f64).all():
            raise ValueError(
                "Raw observation contains NaN or Inf (rejected before clipping)."
            )

        preclip = np.empty(self._out_dim, dtype=np.float64)
        if self._cyc_raw_idx.size > 0:
            cyc_vals = raw_f64[self._cyc_raw_idx]
            for name, cval in zip(self._cyc_names, cyc_vals):
                if len(self._cyc_observed_values[name]) < 64:
                    self._cyc_observed_values[name].add(float(cval))
            angles = 2.0 * np.pi * ((cyc_vals - 1.0) / self._cyc_periods)
            preclip[self._cyc_out_sin] = np.sin(angles)
            preclip[self._cyc_out_cos] = np.cos(angles)

        cont_vals = raw_f64[self._cont_raw_idx]
        scaled = 2.0 * ((cont_vals - self._cont_low) / self._cont_safe_span) - 1.0
        scaled = np.where(self._cont_zero_mask, 0.0, scaled)
        preclip[self._cont_out_idx] = scaled

        if not np.isfinite(preclip).all():
            raise ValueError("Transformed observation contains NaN or Inf.")

        # Detect drift on zero-span features so zero-span mapping never hides bound violations
        zero_span_drift = int(
            np.sum(self._cont_zero_mask & (np.abs(cont_vals - self._cont_low) > 1e-12))
        )
        range_oob = int(np.sum((preclip < -1.0) | (preclip > 1.0)))
        oob_count = range_oob + zero_span_drift

        self.last_preclip_obs = preclip
        self.last_zero_span_drift_count = zero_span_drift
        self.total_zero_span_drift_events += zero_span_drift
        self.last_preclip_oob_count = oob_count
        self.total_preclip_oob_events += oob_count

        out = np.clip(preclip, -1.0, 1.0).astype(np.float32)
        if out.shape != (EXPECTED_OBS_DIM,) or not np.isfinite(out).all():
            raise ValueError("Final engineered observation failed shape/finiteness check.")
        if bool((out < -1.0).any() or (out > 1.0).any()):
            raise ValueError("Final engineered observation outside [-1.0, 1.0].")
        return out

    def _extract_single_raw_obs(self, obs_container: Any) -> Any:
        if not (isinstance(obs_container, (list, tuple)) and len(obs_container) == 1):
            raise ValueError(
                f"Expected central-agent observation container of len 1, got {type(obs_container).__name__}."
            )
        return obs_container[0]

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return [self.transform_single_obs(self._extract_single_raw_obs(obs))], info

    def step(self, actions):
        obs, reward, terminated, truncated, info = self.env.step(actions)
        return (
            [self.transform_single_obs(self._extract_single_raw_obs(obs))],
            reward,
            terminated,
            truncated,
            info,
        )


class NormalizedActionWrapper(gym.Wrapper):
    """
    Unified 25-dim [-1, 1] float32 action wrapper affine-mapped to zone physical bounds [L_z, H_z]:
      physical_action = midpoint + clipped_normalized_action * half_range
    - Explicitly rejects NaN, Inf, boolean/non-real dtypes, and wrong shapes.
    - Clips finite out-of-range normalized actions to [-1.0, 1.0].
    - Preserves zero-width dimension handling and original physical action dtype.
    """

    def __init__(self, env):
        super().__init__(env)
        if not (isinstance(env.action_space, list) and len(env.action_space) == 1):
            raise ValueError(
                f"Expected central-agent list action_space of len 1, got {type(env.action_space)}"
            )

        raw_space = env.action_space[0]
        self._raw_low = np.asarray(raw_space.low, dtype=np.float64)
        self._raw_high = np.asarray(raw_space.high, dtype=np.float64)
        self._raw_dtype = raw_space.dtype
        self._act_dim = int(raw_space.shape[0])

        if self._act_dim != EXPECTED_ACTION_DIM:
            raise ValueError(
                f"Expected action dim {EXPECTED_ACTION_DIM}, got {self._act_dim}."
            )
        if not (np.isfinite(self._raw_low).all() and np.isfinite(self._raw_high).all()):
            raise ValueError("Raw action space bounds contain non-finite values.")
        if not bool((self._raw_high >= self._raw_low).all()):
            raise ValueError("Raw action space has high < low.")

        self._midpoint = 0.5 * (self._raw_low + self._raw_high)
        self._half_range = 0.5 * (self._raw_high - self._raw_low)
        self._zero_width_mask = (self._half_range <= 1e-12)
        self._safe_half_range = np.where(self._zero_width_mask, 1.0, self._half_range)

        self._norm_action_box = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self._act_dim,), dtype=np.float32
        )
        self.last_normalized_action: Optional[np.ndarray] = None
        self.last_mapped_action: Optional[np.ndarray] = None
        self.total_clipped_action_events: int = 0

    @property
    def action_space(self):
        return [self._norm_action_box]

    @property
    def raw_action_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._raw_low.copy(), self._raw_high.copy()

    def map_action(self, norm_action_1d: np.ndarray) -> np.ndarray:
        raw_in = np.asarray(norm_action_1d)
        if not _is_real_numeric_dtype(raw_in.dtype):
            raise ValueError(f"Normalized action has invalid dtype: {raw_in.dtype}.")
        if raw_in.shape != (self._act_dim,):
            raise ValueError(f"Expected action shape ({self._act_dim},), got {raw_in.shape}.")

        arr = raw_in.astype(np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("Normalized action contains NaN or Inf (explicit rejection).")

        if bool((arr < -1.0).any() or (arr > 1.0).any()):
            self.total_clipped_action_events += 1

        clipped_norm = np.clip(arr, -1.0, 1.0)
        mapped_f64 = self._midpoint + clipped_norm * self._half_range
        mapped_f64 = np.clip(mapped_f64, self._raw_low, self._raw_high)
        if not np.isfinite(mapped_f64).all():
            raise ValueError("Mapped physical action is non-finite.")

        raw_low_cast = self._raw_low.astype(self._raw_dtype)
        raw_high_cast = self._raw_high.astype(self._raw_dtype)
        mapped = np.clip(mapped_f64.astype(self._raw_dtype), raw_low_cast, raw_high_cast).astype(
            self._raw_dtype
        )

        self.last_normalized_action = clipped_norm.astype(np.float32)
        self.last_mapped_action = mapped
        return mapped

    def unmap_action(self, raw_action_1d: np.ndarray) -> np.ndarray:
        raw_in = np.asarray(raw_action_1d)
        if not _is_real_numeric_dtype(raw_in.dtype):
            raise ValueError(f"Physical action has invalid dtype: {raw_in.dtype}.")
        if raw_in.shape != (self._act_dim,):
            raise ValueError(
                f"Expected physical action shape ({self._act_dim},), got {raw_in.shape}."
            )
        arr = raw_in.astype(np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("Physical action contains NaN or Inf.")
        norm = (arr - self._midpoint) / self._safe_half_range
        norm = np.where(self._zero_width_mask, 0.0, norm)
        return np.clip(norm, -1.0, 1.0).astype(np.float32)

    def step(self, actions):
        if not (isinstance(actions, (list, tuple)) and len(actions) == 1):
            raise ValueError(f"Expected [action] list of length 1, got {type(actions).__name__}.")
        return self.env.step([self.map_action(actions[0])])


class SB3CentralAgentWrapper(gym.Wrapper):
    """Flat Gymnasium / Stable-Baselines3 adapter for central_agent=True CityLearnEnv."""

    def __init__(self, env):
        super().__init__(env)
        if not (isinstance(env.observation_space, list) and len(env.observation_space) == 1):
            raise ValueError(
                "SB3CentralAgentWrapper requires central-agent list observation_space of len 1."
            )
        if not (isinstance(env.action_space, list) and len(env.action_space) == 1):
            raise ValueError(
                "SB3CentralAgentWrapper requires central-agent list action_space of len 1."
            )

        self._flat_obs_space = env.observation_space[0]
        self._flat_act_space = env.action_space[0]
        self.metadata = getattr(env, "metadata", {"render_modes": []})

        reset_sig = inspect.signature(self.env.unwrapped.reset)
        params = reset_sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        self._supports_seed = ("seed" in params) or has_var_kw
        self._supports_options = ("options" in params) or has_var_kw

    @property
    def observation_space(self):
        return self._flat_obs_space

    @property
    def action_space(self):
        return self._flat_act_space

    @property
    def observation_names_flat(self) -> List[str]:
        cur = self.env
        while cur is not None:
            names = getattr(cur, "observation_names", None)
            if names is not None:
                if isinstance(names, list) and names and isinstance(names[0], (list, tuple)):
                    return list(names[0])
                if isinstance(names, (list, tuple)):
                    return list(names)
            cur = getattr(cur, "env", None)
        raise AttributeError("Could not locate `observation_names` in wrapper chain.")

    @property
    def action_names_flat(self) -> List[str]:
        raw = self.env.unwrapped.action_names
        if isinstance(raw, list) and raw and isinstance(raw[0], (list, tuple)):
            return list(raw[0])
        return list(raw)

    def _validate_obs_out(self, obs_container: Any) -> np.ndarray:
        if not (isinstance(obs_container, (list, tuple)) and len(obs_container) == 1):
            raise ValueError(
                f"Expected 1-element central-agent obs container, got {type(obs_container).__name__}."
            )
        obs_1d = np.asarray(obs_container[0], dtype=np.float32)
        if obs_1d.shape != self._flat_obs_space.shape:
            raise ValueError(
                f"Observation shape mismatch: expected {self._flat_obs_space.shape}, got {obs_1d.shape}."
            )
        if not np.isfinite(obs_1d).all():
            raise ValueError("Returned observation contains NaN or Inf.")
        if not self._flat_obs_space.contains(obs_1d):
            raise ValueError("Returned observation falls outside observation_space.")
        return obs_1d

    def reset(self, *, seed=None, options=None):
        call_kwargs = {}
        if seed is not None and self._supports_seed:
            call_kwargs["seed"] = seed
        if options is not None and self._supports_options:
            call_kwargs["options"] = options
        obs_container, info = self.env.reset(**call_kwargs)
        obs_1d = self._validate_obs_out(obs_container)
        return obs_1d, _normalize_info_dict(info)

    def step(self, action):
        raw_in = np.asarray(action)
        if not _is_real_numeric_dtype(raw_in.dtype):
            raise ValueError(f"Action has invalid non-real/boolean dtype: {raw_in.dtype}.")
        if raw_in.shape != self._flat_act_space.shape:
            raise ValueError(
                f"Expected action shape {self._flat_act_space.shape}, got {raw_in.shape}."
            )
        arr_f64 = raw_in.astype(np.float64)
        if not np.isfinite(arr_f64).all():
            raise ValueError("Action contains NaN or Inf (explicit rejection).")

        # Prevent huge finite float64 inputs from overflowing to Inf on float32 cast,
        # while still letting NormalizedActionWrapper detect and clip OOB actions.
        act_1d = np.clip(arr_f64, -1e30, 1e30).astype(np.float32)

        obs_container, reward_raw, terminated, truncated, info = self.env.step([act_1d])
        obs_1d = self._validate_obs_out(obs_container)
        rew_scalar = _coerce_strict_scalar_reward(reward_raw)
        term_bool = _coerce_strict_bool_flag(terminated, "terminated")
        trunc_bool = _coerce_strict_bool_flag(truncated, "truncated")
        return obs_1d, rew_scalar, term_bool, trunc_bool, _normalize_info_dict(info)


def make_env(
    zone_name: str,
    seed: int = GLOBAL_SEED,
    bounds_config: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path | str] = None,
) -> SB3CentralAgentWrapper:
    """Create a single SB3-ready CityLearn zone environment (89-dim obs, 25-dim act in [-1, 1])."""
    schemas = get_priced_schemas(project_root, verify_exists=False)
    if zone_name not in schemas:
        raise KeyError(f"Unknown zone {zone_name!r}. Expected one of {list(schemas.keys())}.")
    schema_path = schemas[zone_name]
    if not schema_path.is_file():
        raise FileNotFoundError(
            f"Missing required priced CityLearn schema for {zone_name}: {schema_path}"
        )

    cfg = (
        bounds_config
        if bounds_config is not None
        else load_obs_bounds_config(project_root=project_root)
    )
    validate_bounds_config(cfg)

    env: Any = None
    try:
        env = CityLearnEnv(str(schema_path), central_agent=True, random_seed=seed)
        env = SharedMultiZoneObservationWrapper(env, cfg)
        env = NormalizedActionWrapper(env)
        env = SB3CentralAgentWrapper(env)
        return env
    except Exception:
        if env is not None and hasattr(env, "close"):
            try:
                env.close()
            except Exception as close_exc:
                warnings.warn(
                    f"Rollback close error in make_env({zone_name}): "
                    f"{type(close_exc).__name__}: {close_exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        raise


def _make_zone_env_thunk(
    zone_name: str,
    env_seed: int,
    cfg: Dict[str, Any],
    project_root: Optional[Path | str],
    created_tracker: List[Any],
):
    """Explicit closure factory preventing lambda late-binding bugs."""
    def _init():
        env = make_env(zone_name, seed=env_seed, bounds_config=cfg, project_root=project_root)
        created_tracker.append(env)
        return env
    return _init


def make_multi_zone_vec_env(
    zones: Iterable[str] = EXPECTED_ZONES,
    seed: int = GLOBAL_SEED,
    bounds_config: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path | str] = None,
    require_all_zones: bool = True,
) -> DummyVecEnv:
    """
    Create a synchronous DummyVecEnv for shared PPO / SAC / TD3 training.
    - Rejects empty, duplicate, or unknown zone lists.
    - Enforces all 4 expected zones when `require_all_zones=True` (Option A full training).
    - Guarantees deterministic per-zone seeds (`seed + idx`) and unique env instances.
    - Closes EVERY already-created sub-environment individually on mid-init or post-init
      failure, emitting RuntimeWarning if any rollback `.close()` raises.
    """
    zone_list = _validate_zone_list(zones, allow_subset=not require_all_zones)

    cfg = (
        bounds_config
        if bounds_config is not None
        else load_obs_bounds_config(project_root=project_root)
    )
    validate_bounds_config(cfg)

    schemas = get_priced_schemas(project_root, verify_exists=False)
    missing_schemas = [f"{z}: {schemas[z]}" for z in zone_list if not schemas[z].is_file()]
    if missing_schemas:
        raise FileNotFoundError(
            "Missing required priced CityLearn schema file(s): " + "; ".join(missing_schemas)
        )

    created_envs: List[Any] = []
    vec_env: Optional[DummyVecEnv] = None
    try:
        thunks = [
            _make_zone_env_thunk(z_name, int(seed) + idx, cfg, project_root, created_envs)
            for idx, z_name in enumerate(zone_list)
        ]
        vec_env = DummyVecEnv(thunks)
        if len({id(e) for e in vec_env.envs}) != len(zone_list):
            raise RuntimeError("DummyVecEnv sub-environment wrapper instances are not unique.")
        if len({id(e.unwrapped) for e in vec_env.envs}) != len(zone_list):
            raise RuntimeError("DummyVecEnv underlying CityLearnEnv instances are not unique.")
        vec_env.seed(int(seed))
        return vec_env
    except Exception:
        to_close: List[Any] = []
        seen_ids = set()
        candidates = (list(vec_env.envs) if vec_env is not None else []) + list(created_envs)
        for env_obj in candidates:
            if env_obj is not None and id(env_obj) not in seen_ids:
                seen_ids.add(id(env_obj))
                to_close.append(env_obj)
        for idx, env_obj in enumerate(to_close):
            try:
                if hasattr(env_obj, "close") and callable(env_obj.close):
                    env_obj.close()
            except Exception as close_exc:
                warnings.warn(
                    f"Rollback close error in make_multi_zone_vec_env[{idx}]: "
                    f"{type(close_exc).__name__}: {close_exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        raise


def _resolve_expected_transitions(raw_citylearn_env: Any, context: str) -> Tuple[int, int]:
    raw_ts = getattr(raw_citylearn_env, "time_steps", None)
    if raw_ts is None or isinstance(raw_ts, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{context}: `time_steps` must be an integer > 1, got {raw_ts!r}.")
    if isinstance(raw_ts, (int, np.integer)):
        declared = int(raw_ts)
    elif isinstance(raw_ts, (float, np.floating)):
        f_ts = float(raw_ts)
        if not math.isfinite(f_ts) or not f_ts.is_integer():
            raise ValueError(f"{context}: non-integral `time_steps`: {raw_ts!r}.")
        declared = int(f_ts)
    else:
        raise ValueError(f"{context}: unsupported `time_steps` type {type(raw_ts).__name__}.")
    if declared <= 1:
        raise ValueError(f"{context}: `time_steps` must be > 1, got {declared}.")
    return declared, declared - 1


def _resolve_timestep_hours(raw_citylearn_env: Any) -> Tuple[Optional[float], Optional[float], str]:
    raw_sec = getattr(raw_citylearn_env, "seconds_per_time_step", None)
    if raw_sec is None:
        return None, None, "seconds_per_time_step_missing_kw_withheld"
    if isinstance(raw_sec, (bool, np.bool_, str, bytes)) or not isinstance(
        raw_sec, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"Invalid `seconds_per_time_step`: {raw_sec!r}.")
    sec_val = float(raw_sec)
    if not math.isfinite(sec_val) or sec_val <= 0.0:
        raise ValueError(f"`seconds_per_time_step` must be finite and > 0, got {sec_val!r}.")
    return float(sec_val / 3600.0), sec_val, "verified_from_env_seconds_per_time_step"


def _resolve_district_series_with_audit(
    raw_citylearn_env: Any,
    attr_name: str,
    require_1d_building_crosscheck: bool,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    declared_ts, expected_len = _resolve_expected_transitions(raw_citylearn_env, attr_name)
    buildings = list(getattr(raw_citylearn_env, "buildings", []))
    n_buildings = len(buildings)

    raw_val = getattr(raw_citylearn_env, attr_name, None)
    if raw_val is None:
        raise ValueError(f"Missing required raw attribute `{attr_name}`.")
    arr = np.asarray(raw_val)
    if arr.size == 0 or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"`{attr_name}` is empty or boolean.")
    arr64 = arr.astype(np.float64)
    if not np.isfinite(arr64).all():
        raise ValueError(f"`{attr_name}` contains non-finite values.")

    if arr64.ndim == 1:
        if arr64.shape[0] != expected_len:
            raise ValueError(
                f"1D `{attr_name}` length {arr64.shape[0]} != expected_transitions {expected_len}."
            )
        series = arr64
        present = [getattr(b, attr_name, None) is not None for b in buildings]
        n_present = sum(present)
        if n_buildings > 0 and n_present == n_buildings:
            b_arrays = []
            for idx, b in enumerate(buildings):
                b64 = np.asarray(getattr(b, attr_name), dtype=np.float64)
                if b64.ndim != 1 or b64.shape[0] != expected_len or not np.isfinite(b64).all():
                    raise ValueError(f"Invalid building series `{attr_name}` on building {idx}.")
                b_arrays.append(b64)
            b_sum = np.sum(np.vstack(b_arrays), axis=0)
            max_diff = float(np.max(np.abs(series - b_sum)))
            if not np.allclose(series, b_sum, rtol=BUILDING_SUM_RTOL, atol=BUILDING_SUM_ATOL):
                raise ValueError(
                    f"1D `{attr_name}` failed building-sum cross-check (max_diff={max_diff:.3e})."
                )
            b_verified = True
            agg_status = "PRE_AGGREGATED_INDEPENDENTLY_VERIFIED"
            b_max_diff: Optional[float] = max_diff
        elif 0 < n_present < n_buildings:
            raise ValueError(
                f"Partial building coverage for `{attr_name}`: {n_present}/{n_buildings}."
            )
        else:
            if require_1d_building_crosscheck:
                raise ValueError(
                    f"Cannot independently cross-verify 1D `{attr_name}`: building attributes unavailable."
                )
            b_verified = False
            agg_status = "PRE_AGGREGATED_API_SEMANTICS_ONLY"
            b_max_diff = None
        orientation = "1D_district_pre_aggregated"

    elif arr64.ndim == 2:
        if n_buildings <= 0 or n_buildings == expected_len:
            raise ValueError(
                f"Ambiguous 2D `{attr_name}` shape {arr64.shape} (n_buildings={n_buildings}, T={expected_len})."
            )
        if arr64.shape != (n_buildings, expected_len):
            raise ValueError(
                f"Invalid 2D `{attr_name}` shape {arr64.shape}; expected ({n_buildings}, {expected_len})."
            )
        series = np.sum(arr64, axis=0)
        orientation = "2D_(n_buildings, expected_transitions)_sum_axis0"
        b_verified = False
        agg_status = "AGGREGATED_NOT_INDEPENDENTLY_VERIFIED"
        b_max_diff = None
    else:
        raise ValueError(f"Unsupported `{attr_name}` ndim={arr64.ndim}.")

    audit = {
        "attribute_name": attr_name,
        "original_shape": list(arr64.shape),
        "orientation": orientation,
        "declared_time_steps": declared_ts,
        "expected_transitions": expected_len,
        "series_length": int(series.size),
        "n_buildings": n_buildings,
        "building_sum_verified": b_verified,
        "building_sum_max_diff": b_max_diff,
        "aggregation_status": agg_status,
    }
    return series, audit


def extract_district_kpis(raw_citylearn_env: Any) -> Dict[str, Any]:
    """
    Extract official CityLearn district-level normalized KPIs (primary) and
    verified district-level supplemental raw metrics.
    - All 8 required KPIs in CORE_KPI_MAP must exist once and be strictly finite.
    - Optional non-required KPI rows with None/non-numeric/NaN values are mapped safely
      to `None` in `all_district_kpis` so JSON export with `allow_nan=False` never crashes.
    """
    kpi_df = raw_citylearn_env.evaluate()
    if not isinstance(kpi_df, pd.DataFrame) or kpi_df.empty:
        raise ValueError("CityLearn evaluate() returned an empty or non-DataFrame result.")
    if not {"cost_function", "value"}.issubset(kpi_df.columns):
        raise ValueError(f"evaluate() missing required columns. Found: {list(kpi_df.columns)}")

    dist_df = pd.DataFrame()
    row_source = None
    if "level" in kpi_df.columns:
        cand = kpi_df[kpi_df["level"].astype(str).str.strip().str.lower() == "district"].copy()
        if not cand.empty:
            dist_df = cand
            row_source = "level"
    if dist_df.empty and "name" in kpi_df.columns:
        mask = kpi_df["name"].astype(str).str.strip().str.lower() == "district"
        if "level" in kpi_df.columns:
            mask &= (kpi_df["level"].astype(str).str.strip().str.lower() != "building")
        cand = kpi_df[mask].copy()
        if not cand.empty:
            dist_df = cand
            row_source = "name_fallback"
    if dist_df.empty:
        raise ValueError("No district-level KPI rows found in evaluate() output.")

    seen_counts: Dict[str, int] = {}
    all_kpis: Dict[str, Optional[float]] = {}
    required_set = set(REQUIRED_CORE_KPI_KEYS)

    for _, row in dist_df.iterrows():
        key = str(row["cost_function"]).strip()
        seen_counts[key] = seen_counts.get(key, 0) + 1
        raw_v = row["value"]
        if key in required_set:
            if raw_v is None or isinstance(raw_v, (bool, np.bool_)):
                raise ValueError(f"Invalid required KPI value for {key!r}: {raw_v!r}")
            try:
                f_val = float(raw_v)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Non-numeric required KPI value for {key!r}: {raw_v!r}") from exc
            if not math.isfinite(f_val):
                raise ValueError(f"Non-finite required district KPI {key!r}: {f_val!r}")
            all_kpis[key] = f_val
        else:
            if raw_v is None or isinstance(raw_v, (bool, np.bool_)):
                all_kpis[key] = None
            else:
                try:
                    f_val = float(raw_v)
                    all_kpis[key] = f_val if math.isfinite(f_val) else None
                except (TypeError, ValueError):
                    all_kpis[key] = None

    dup_kpis = [k for k in REQUIRED_CORE_KPI_KEYS if seen_counts.get(k, 0) > 1]
    if dup_kpis:
        raise ValueError(f"Duplicate required district KPI rows detected: {dup_kpis}")
    missing_kpis = [k for k in REQUIRED_CORE_KPI_KEYS if seen_counts.get(k, 0) == 0]
    if missing_kpis:
        raise ValueError(f"Missing required district KPI(s): {missing_kpis}")

    elec, elec_audit = _resolve_district_series_with_audit(
        raw_citylearn_env, "net_electricity_consumption", require_1d_building_crosscheck=True
    )
    cost, cost_audit = _resolve_district_series_with_audit(
        raw_citylearn_env, "net_electricity_consumption_cost", require_1d_building_crosscheck=False
    )
    emis, emis_audit = _resolve_district_series_with_audit(
        raw_citylearn_env, "net_electricity_consumption_emission", require_1d_building_crosscheck=False
    )

    if not (elec.size == cost.size == emis.size):
        raise ValueError(
            f"Inconsistent raw series lengths: elec={elec.size}, cost={cost.size}, emis={emis.size}."
        )

    dt_hours, sec_per_step, ts_source = _resolve_timestep_hours(raw_citylearn_env)
    peak_energy_step = float(np.max(elec))
    if dt_hours is not None:
        peak_kw: Optional[float] = float(peak_energy_step / dt_hours)
        if not math.isfinite(peak_kw):
            raise ValueError("Computed peak_kw is non-finite.")
        peak_kw_status = STATUS_AVAILABLE
    else:
        peak_kw = None
        peak_kw_status = STATUS_UNAVAILABLE_TIMESTEP

    raw_totals: Dict[str, Optional[float]] = {
        "raw_net_consumption_kwh": float(np.sum(elec)),
        "raw_electricity_cost_usd": float(np.sum(cost)),
        "raw_carbon_emissions_kg": float(np.sum(emis)),
        "raw_peak_demand_kw": peak_kw,
        "raw_peak_net_energy_per_step_kwh": peak_energy_step,
        "raw_ramping_sum_kwh": float(np.sum(np.abs(np.diff(elec)))) if elec.size > 1 else 0.0,
    }
    for k, v in raw_totals.items():
        if v is not None and not math.isfinite(v):
            raise ValueError(f"Non-finite supplemental raw metric `{k}`: {v!r}")

    raw_availability = {
        "raw_net_consumption_kwh": STATUS_AVAILABLE,
        "raw_electricity_cost_usd": STATUS_AVAILABLE,
        "raw_carbon_emissions_kg": STATUS_AVAILABLE,
        "raw_peak_net_energy_per_step_kwh": STATUS_AVAILABLE,
        "raw_ramping_sum_kwh": STATUS_AVAILABLE,
        "raw_peak_demand_kw": peak_kw_status,
    }

    provenance_audit = {
        "district_kpi_row_source": row_source,
        "seconds_per_time_step": sec_per_step,
        "timestep_hours": dt_hours,
        "timestep_source": ts_source,
        "electricity_audit": elec_audit,
        "cost_audit": cost_audit,
        "emission_audit": emis_audit,
        "unit_assumptions": {
            "official_kpis": "Dimensionless ratios from CityLearn evaluate() (no-control = 1.0).",
            "raw_series_note": (
                "Units (kWh, USD, kg CO2e) follow CityLearn dataset/schema conventions and "
                "cannot be guaranteed solely from Python attribute names."
            ),
            "raw_peak_demand_kw": (
                "Signed max district net import average power = max(E_net)/dt_hours "
                "(not gross building demand peak; withheld as None if seconds_per_time_step is missing)."
            ),
        },
    }

    return {
        "district_kpis": {k: float(all_kpis[k]) for k in REQUIRED_CORE_KPI_KEYS},
        "all_district_kpis": all_kpis,
        "raw_totals": raw_totals,
        "raw_availability": raw_availability,
        "provenance_audit": provenance_audit,
    }


def _find_obs_wrapper_optional(env: Any) -> Optional[SharedMultiZoneObservationWrapper]:
    cur = env
    while cur is not None:
        if isinstance(cur, SharedMultiZoneObservationWrapper):
            return cur
        cur = getattr(cur, "env", None)
    return None


def _run_single_zone_episode(
    policy: Any,
    policy_name: str,
    zone_name: str,
    seed: int,
    cfg: Dict[str, Any],
    project_root: Optional[Path | str],
    capture_trajectory: bool = False,
) -> Dict[str, Any]:
    """Internal hardened full-year single-zone evaluation runner."""
    env = make_env(zone_name, seed=seed, bounds_config=cfg, project_root=project_root)
    try:
        _, expected_steps = _resolve_expected_transitions(env.unwrapped, f"eval_{zone_name}")
        obs_space = env.observation_space
        act_space = env.action_space

        t0 = time.perf_counter()
        obs, _ = env.reset(seed=seed)
        if not obs_space.contains(obs) or not np.isfinite(obs).all():
            raise ValueError(f"{zone_name}: invalid initial observation.")

        if hasattr(policy, "reset") and callable(policy.reset):
            try:
                policy.reset(env=env)
            except TypeError:
                policy.reset()

        obs_traj = [obs.copy()] if capture_trajectory else None
        act_traj = [] if capture_trajectory else None
        rew_traj = [] if capture_trajectory else None
        term_traj = [] if capture_trajectory else None
        trunc_traj = [] if capture_trajectory else None

        terminated, truncated = False, False
        steps, cum_reward = 0, 0.0

        while not (terminated or truncated):
            if steps >= expected_steps + 5:
                raise RuntimeError(f"{zone_name}: safety guard exceeded at step {steps}.")

            if hasattr(policy, "predict") and callable(policy.predict):
                out = policy.predict(obs, deterministic=True)
                action = out[0] if isinstance(out, tuple) else out
            elif hasattr(policy, "act") and callable(policy.act):
                action = policy.act(obs, env)
            elif callable(policy):
                action = policy(obs)
            else:
                raise TypeError(f"Unsupported policy type: {type(policy).__name__}.")

            raw_act = np.asarray(action)
            if not _is_real_numeric_dtype(raw_act.dtype) or raw_act.shape != act_space.shape:
                raise ValueError(f"{zone_name}: invalid action dtype/shape at step {steps}.")
            act_arr = raw_act.astype(np.float32)
            if not np.isfinite(act_arr).all():
                raise ValueError(f"{zone_name}: non-finite action at step {steps}.")
            if not act_space.contains(act_arr):
                raise ValueError(
                    f"{zone_name}: action out of [-1, 1] bounds at step {steps} "
                    f"(min={float(act_arr.min()):.4f}, max={float(act_arr.max()):.4f})."
                )

            obs, rew, terminated, truncated, _ = env.step(act_arr)
            if not isinstance(terminated, bool) or not isinstance(truncated, bool):
                raise TypeError(f"{zone_name}: non-boolean termination flags at step {steps}.")
            if not isinstance(rew, float) or not math.isfinite(rew):
                raise ValueError(f"{zone_name}: non-finite reward at step {steps}.")
            if not obs_space.contains(obs) or not np.isfinite(obs).all():
                raise ValueError(f"{zone_name}: invalid observation at step {steps}.")

            cum_reward += rew
            if not math.isfinite(cum_reward):
                raise ValueError(f"{zone_name}: cumulative reward overflowed at step {steps}.")

            if capture_trajectory:
                obs_traj.append(obs.copy())
                act_traj.append(act_arr.copy())
                rew_traj.append(rew)
                term_traj.append(terminated)
                trunc_traj.append(truncated)

            steps += 1

        elapsed = time.perf_counter() - t0
        final_ts = getattr(env.unwrapped, "time_step", None)
        ts_ok = True if final_ts is None else (int(final_ts) == expected_steps)
        complete = bool(steps == expected_steps and ts_ok and terminated and not truncated)
        if not complete:
            raise RuntimeError(
                f"{zone_name}: incomplete episode (steps={steps}/{expected_steps}, "
                f"final_time_step={final_ts}, terminated={terminated}, truncated={truncated})."
            )

        metrics = extract_district_kpis(env.unwrapped)
        obs_wrap = _find_obs_wrapper_optional(env)
        cyclical_audit = obs_wrap.get_cyclical_domain_audit() if obs_wrap is not None else None

        rec = {
            "Policy": policy_name,
            "Zone": zone_name,
            "Seed": int(seed),
            "Steps": steps,
            "Expected Steps": expected_steps,
            "Final Time Step": int(final_ts) if final_ts is not None else None,
            "Complete?": complete,
            "Cum. Reward": cum_reward,
            "raw_electricity_cost_usd": metrics["raw_totals"]["raw_electricity_cost_usd"],
            "raw_peak_demand_kw": metrics["raw_totals"]["raw_peak_demand_kw"],
            "raw_peak_kw_status": metrics["raw_availability"]["raw_peak_demand_kw"],
            "raw_net_consumption_kwh": metrics["raw_totals"]["raw_net_consumption_kwh"],
            "raw_carbon_emissions_kg": metrics["raw_totals"]["raw_carbon_emissions_kg"],
            "raw_ramping_sum_kwh": metrics["raw_totals"]["raw_ramping_sum_kwh"],
            "Runtime (s)": elapsed,
        }
        for k_raw, k_lbl in CORE_KPI_MAP.items():
            rec[k_lbl] = metrics["district_kpis"][k_raw]

        result: Dict[str, Any] = {
            "record": rec,
            "metrics": metrics,
            "cyclical_domain_audit": cyclical_audit,
        }
        if capture_trajectory:
            result["trajectory"] = {
                "obs": np.stack(obs_traj, axis=0),
                "actions": np.stack(act_traj, axis=0),
                "rewards": np.asarray(rew_traj, dtype=np.float64),
                "terminated": np.asarray(term_traj, dtype=bool),
                "truncated": np.asarray(trunc_traj, dtype=bool),
            }
        return result
    finally:
        env.close()


def evaluate_sb3_policy(
    policy: Any,
    policy_name: str,
    zones: Iterable[str] = EXPECTED_ZONES,
    seed: int = GLOBAL_SEED,
    bounds_config: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path | str] = None,
) -> pd.DataFrame:
    """
    Standardized deterministic full-year evaluation across ZONE1-ZONE4 (or specified unique zones).
    Note: Single-seed evaluation verifies deterministic zone performance and does NOT
    establish multi-seed statistical significance. Always inspect all 8 official KPIs
    rather than comparing policies by Cum. Reward alone.
    """
    zone_list = _validate_zone_list(zones, allow_subset=True)
    cfg = (
        bounds_config
        if bounds_config is not None
        else load_obs_bounds_config(project_root=project_root)
    )
    validate_bounds_config(cfg)

    records = [
        _run_single_zone_episode(
            policy=policy,
            policy_name=policy_name,
            zone_name=z_name,
            seed=int(seed),
            cfg=cfg,
            project_root=project_root,
            capture_trajectory=False,
        )["record"]
        for z_name in zone_list
    ]
    return pd.DataFrame(records)


def audit_sb3_checkpoint_determinism(
    model_or_path: Any,
    algo_cls: Any = None,
    policy_name: str = "SB3 Checkpoint",
    zones: Iterable[str] = ("ZONE1",),
    seed: int = GLOBAL_SEED,
    mode: str = "trajectory",
    atol: float = 1e-6,
    rtol: float = 1e-6,
    project_root: Optional[Path | str] = None,
) -> pd.DataFrame:
    """
    Repeated-evaluation determinism audit for a trained SB3 model or saved checkpoint.

    Modes:
      - `mode="trajectory"` (default): compares full observation, action, reward, and
        termination/truncation trajectories (including shape matching) plus all 8 official
        KPIs and supplemental raw metrics.
      - `mode="summary"`: lightweight mode comparing only final aggregate reward, KPIs, and raw metrics.

    Scientific Scope:
      - Distinguishes exact same-runtime equality (all diffs == 0.0) from tolerance-based
        numerical equality (`atol`, `rtol`).
      - Does NOT claim universal bit-level determinism across hardware, operating systems,
        library versions, or CPU/GPU devices, nor multi-seed statistical reproducibility.
    """
    if mode not in ("trajectory", "summary"):
        raise ValueError(f"Unsupported audit mode {mode!r}; expected 'trajectory' or 'summary'.")
    if not (math.isfinite(atol) and atol >= 0.0 and math.isfinite(rtol) and rtol >= 0.0):
        raise ValueError(f"atol and rtol must be finite and >= 0; got atol={atol}, rtol={rtol}.")

    zone_list = _validate_zone_list(zones, allow_subset=True)

    if isinstance(model_or_path, (str, Path)):
        ckpt_path = Path(model_or_path)
        zip_candidate = ckpt_path if ckpt_path.suffix == ".zip" else Path(f"{ckpt_path}.zip")
        if not (ckpt_path.is_file() or zip_candidate.is_file()):
            raise FileNotFoundError(
                f"Checkpoint file not found at {ckpt_path} (or {zip_candidate})."
            )
        if algo_cls is None or not callable(getattr(algo_cls, "load", None)):
            raise ValueError(
                "A valid SB3 algorithm class (e.g., PPO, SAC, TD3) with `.load()` is required "
                "when passing a checkpoint path."
            )
        model = algo_cls.load(str(ckpt_path), device="cpu")
    else:
        model = model_or_path

    cfg = load_obs_bounds_config(project_root=project_root)
    capture = (mode == "trajectory")
    rows = []

    for z_name in zone_list:
        res1 = _run_single_zone_episode(
            model, f"{policy_name}_Run1", z_name, int(seed), cfg, project_root, capture_trajectory=capture
        )
        res2 = _run_single_zone_episode(
            model, f"{policy_name}_Run2", z_name, int(seed), cfg, project_root, capture_trajectory=capture
        )
        r1, r2 = res1["record"], res2["record"]
        m1, m2 = res1["metrics"], res2["metrics"]

        rew1, rew2 = float(r1["Cum. Reward"]), float(r2["Cum. Reward"])
        rew_total_diff = abs(rew1 - rew2)
        rew_num_ok = math.isclose(rew1, rew2, rel_tol=rtol, abs_tol=atol)

        kpi_diff = max(
            abs(float(m1["district_kpis"][k]) - float(m2["district_kpis"][k]))
            for k in REQUIRED_CORE_KPI_KEYS
        )
        kpi_num_ok = all(
            math.isclose(
                float(m1["district_kpis"][k]),
                float(m2["district_kpis"][k]),
                rel_tol=rtol,
                abs_tol=atol,
            )
            for k in REQUIRED_CORE_KPI_KEYS
        )

        raw_avail_match = True
        raw_diffs: List[float] = []
        raw_num_ok = True
        for rk in m1["raw_totals"]:
            v1, v2 = m1["raw_totals"][rk], m2["raw_totals"][rk]
            if (v1 is None) != (v2 is None):
                raw_avail_match = False
                raw_num_ok = False
            elif v1 is not None and v2 is not None:
                f1, f2 = float(v1), float(v2)
                raw_diffs.append(abs(f1 - f2))
                if not math.isclose(f1, f2, rel_tol=rtol, abs_tol=atol):
                    raw_num_ok = False
        raw_diff: Optional[float] = (max(raw_diffs) if raw_diffs else 0.0) if raw_avail_match else None

        shapes_match: Optional[bool] = None
        obs_diff: Optional[float] = None
        act_diff: Optional[float] = None
        step_rew_diff: Optional[float] = None
        flags_match: Optional[bool] = None

        if capture:
            t1, t2 = res1["trajectory"], res2["trajectory"]
            shapes_match = all(
                t1[k].shape == t2[k].shape
                for k in ("obs", "actions", "rewards", "terminated", "truncated")
            )
            if shapes_match:
                obs_diff = float(np.max(np.abs(t1["obs"] - t2["obs"])))
                act_diff = float(np.max(np.abs(t1["actions"] - t2["actions"])))
                step_rew_diff = float(np.max(np.abs(t1["rewards"] - t2["rewards"])))
                flags_match = bool(
                    np.array_equal(t1["terminated"], t2["terminated"])
                    and np.array_equal(t1["truncated"], t2["truncated"])
                )
                traj_num_ok = bool(
                    flags_match
                    and np.allclose(t1["obs"], t2["obs"], rtol=rtol, atol=atol)
                    and np.allclose(t1["actions"], t2["actions"], rtol=rtol, atol=atol)
                    and np.allclose(t1["rewards"], t2["rewards"], rtol=rtol, atol=atol)
                )
                exact_eq = bool(
                    shapes_match
                    and raw_avail_match
                    and flags_match
                    and obs_diff == 0.0
                    and act_diff == 0.0
                    and step_rew_diff == 0.0
                    and rew_total_diff == 0.0
                    and kpi_diff == 0.0
                    and raw_diff == 0.0
                )
                num_eq = bool(
                    shapes_match and raw_avail_match and traj_num_ok
                    and rew_num_ok and kpi_num_ok and raw_num_ok
                )
            else:
                flags_match = False
                exact_eq = False
                num_eq = False
        else:
            exact_eq = bool(
                raw_avail_match and rew_total_diff == 0.0 and kpi_diff == 0.0 and raw_diff == 0.0
            )
            num_eq = bool(raw_avail_match and rew_num_ok and kpi_num_ok and raw_num_ok)

        rows.append({
            "Model": policy_name,
            "Zone": z_name,
            "Seed": int(seed),
            "Audit Mode": mode,
            "Traj Shapes Match?": shapes_match,
            "Max |Obs Traj Diff|": obs_diff,
            "Max |Act Traj Diff|": act_diff,
            "Max |Step Rew Diff|": step_rew_diff,
            "Flags Match?": flags_match,
            "Raw Availability Match?": raw_avail_match,
            "Cum Reward Diff": rew_total_diff,
            "Max |Core KPI Diff|": kpi_diff,
            "Max |Raw Metric Diff|": raw_diff,
            "Exact Same-Runtime Equality?": exact_eq,
            "Numerical Equality (atol/rtol)?": num_eq,
        })

    return pd.DataFrame(rows)
