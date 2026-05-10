"""
Prior mismatch sweep experiment.

Sweeps four mismatch levels (none, mild, moderate, severe) x three
local_residual_modes (off, slow_bias, lp_residual) to assess:
  1. How robust is the observer to wind/building model error?
  2. Which residual correction mode is best at each mismatch level?
  3. Does turbulence leak into hat_local under high mismatch?

Fixed: seed=42 (extend to multi-seed by setting SEEDS below).

Output:
  results/observer_mismatch/table_prior_mismatch_sweep.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from python_sim.config import build_config
from python_sim.simulation.simulator import run_simulation
from python_sim.analysis.metrics import compute_ablation_metrics
from python_sim.environment.buildings import build_scene

OUT_DIR = Path("results/observer_mismatch")
SEEDS   = [42]   # extend to [7, 13, 42, 99, 123] for multi-seed

# ---------------------------------------------------------------------------
# Mismatch level definitions
# ---------------------------------------------------------------------------

MISMATCH_LEVELS = {
    "none": dict(
        enable_prior_mismatch          = False,
    ),
    "mild": dict(
        enable_prior_mismatch          = True,
        prior_mean_wind_scale          = 0.95,
        prior_mean_wind_bias           = [0.0, 0.0, 0.0],
        prior_shear_ref_scale          = 0.95,
        prior_shear_ref_bias           = [0.0, 0.0, 0.0],
        prior_shear_gradient_scale     = 0.90,
        prior_shear_gradient_bias      = [0.0, 0.0, 0.0],
        prior_z_ref_bias               = 0.5,
        prior_building_flow_scale      = 0.85,
        prior_building_position_bias   = [0.5, -0.5, 0.0],
        prior_building_height_scale    = 0.95,
        prior_building_radius_scale    = 1.05,
        prior_building_swirl_scale     = 0.90,
        prior_building_updraft_scale   = 0.90,
    ),
    "moderate": dict(
        enable_prior_mismatch          = True,
        prior_mean_wind_scale          = 0.90,
        prior_mean_wind_bias           = [0.2, -0.1, 0.0],
        prior_shear_ref_scale          = 0.90,
        prior_shear_ref_bias           = [0.0, 0.0, 0.0],
        prior_shear_gradient_scale     = 0.80,
        prior_shear_gradient_bias      = [0.0, 0.0, 0.0],
        prior_z_ref_bias               = 1.0,
        prior_building_flow_scale      = 0.70,
        prior_building_position_bias   = [1.0, -1.0, 0.0],
        prior_building_height_scale    = 0.90,
        prior_building_radius_scale    = 1.10,
        prior_building_swirl_scale     = 0.70,
        prior_building_updraft_scale   = 0.70,
    ),
    "severe": dict(
        enable_prior_mismatch          = True,
        prior_mean_wind_scale          = 0.80,
        prior_mean_wind_bias           = [0.4, -0.2, 0.0],
        prior_shear_ref_scale          = 0.80,
        prior_shear_ref_bias           = [0.0, 0.0, 0.0],
        prior_shear_gradient_scale     = 0.60,
        prior_shear_gradient_bias      = [0.0, 0.0, 0.0],
        prior_z_ref_bias               = 2.0,
        prior_building_flow_scale      = 0.50,
        prior_building_position_bias   = [2.0, -2.0, 0.0],
        prior_building_height_scale    = 0.80,
        prior_building_radius_scale    = 1.25,
        prior_building_swirl_scale     = 0.50,
        prior_building_updraft_scale   = 0.50,
    ),
}

RESIDUAL_MODES = ["off", "slow_bias", "lp_residual"]


def _apply_mismatch(cfg, mismatch_dict: dict) -> None:
    pm = cfg.prior_mismatch
    for k, v in mismatch_dict.items():
        if hasattr(pm, k):
            setattr(pm, k, v)


def run_one(mismatch_level: str, residual_mode: str, seed: int) -> dict:
    cfg = build_config(seed=seed, n_agents=5)
    oc  = cfg.observer

    # Always use model-aided observer
    oc.common_observer_mode   = "model_aided"
    oc.local_observer_mode    = "model_aided_residual"
    oc.local_residual_mode    = residual_mode
    oc.enable_model_aided_local = True

    _apply_mismatch(cfg, MISMATCH_LEVELS[mismatch_level])

    buildings = build_scene()
    h_max = max(b.height for b in buildings)

    sim_out = OUT_DIR / f"runs/{mismatch_level}_{residual_mode}_s{seed}"
    log = run_simulation(cfg, sim_out / "data")

    m = compute_ablation_metrics(log, cfg.mission, h_max)
    m["prior_mismatch_level"] = mismatch_level
    m["local_residual_mode"]  = residual_mode
    m["seed"]                 = seed
    m.pop("group", None)
    return m


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    buildings = build_scene()
    h_max = max(b.height for b in buildings)

    combos = [
        (ml, rm, s)
        for ml in MISMATCH_LEVELS
        for rm in RESIDUAL_MODES
        for s in SEEDS
    ]
    total = len(combos)
    print(f"Prior Mismatch Sweep  ({total} combinations)\n{'='*60}")

    results = []
    for i, (ml, rm, seed) in enumerate(combos):
        t0 = time.time()
        print(f"  [{i+1:3d}/{total}] mismatch={ml:<9} residual={rm:<12} seed={seed}",
              end="  ", flush=True)
        try:
            r = run_one(ml, rm, seed)
            results.append(r)
            ms = "OK" if r["mission_success"] else "FAIL"
            print(f"{ms}  total={r['total_rmse']:.4f}  "
                  f"c_hat={r['common_hat_rmse']:.4f}  l_hat={r['local_hat_rmse']:.4f}  "
                  f"({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                "prior_mismatch_level": ml,
                "local_residual_mode":  rm,
                "seed":                 seed,
                "mission_success":      False,
                "error":                str(e),
            })

    df = pd.DataFrame(results)

    # Reorder key columns first
    key_cols = [
        "prior_mismatch_level", "local_residual_mode", "seed",
        "mission_success", "total_rmse",
        "common_prior_rmse", "common_hat_rmse", "common_improvement",
        "local_prior_rmse",  "local_hat_rmse",  "local_improvement",
        "local_residual_rmse", "turb_rmse", "rot_rmse",
        "pos_rmse_steady", "form_rmse_steady",
        "peak_thrust", "peak_torque",
        "common_corr", "local_corr", "turb_corr",
    ]
    available = [c for c in key_cols if c in df.columns]
    extra = [c for c in df.columns if c not in available]
    df = df[available + extra]

    csv_path = OUT_DIR / "table_prior_mismatch_sweep.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Results -> {csv_path}")

    # Print summary table
    print("\n" + "=" * 80)
    print(f"{'Mismatch':<12} {'ResMode':<15} {'total':>7} {'c_hat':>7} "
          f"{'l_hat':>7} {'turb':>7} {'MS'}")
    print("-" * 80)
    for _, row in df.iterrows():
        ms = "OK" if row.get("mission_success") else "FAIL"
        print(f"  {str(row.get('prior_mismatch_level','')):<10} "
              f"{str(row.get('local_residual_mode','')):<15} "
              f"{row.get('total_rmse', float('nan')):7.4f} "
              f"{row.get('common_hat_rmse', float('nan')):7.4f} "
              f"{row.get('local_hat_rmse', float('nan')):7.4f} "
              f"{row.get('turb_rmse', float('nan')):7.4f} "
              f"  {ms}")


if __name__ == "__main__":
    main()
