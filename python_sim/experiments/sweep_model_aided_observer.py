"""
Parameter sweep for the model-aided hierarchical observer (Scheme A).

Sweeps:
  omega_common_bias_lp : [0.15, 0.25, 0.35, 0.50]
  alpha_common_bias    : [0.3, 0.5, 0.8]
  omega_local_residual : [0.6, 0.8, 1.2, 1.6]

Fixed: seed=42, n_agents=5 (same as Exp2/3 main runs).

Output:
  results/observer_sweep/table_observer_sweep.csv
  results/observer_sweep/table_observer_sweep.txt

Selection criterion (printed at the end):
  1. mission_success == True
  2. dist_total_rmse <= legacy_total_rmse * 1.2  (don't sacrifice total)
  3. dist_common_rmse minimised
  4. dist_local_rmse  minimised
"""
from __future__ import annotations

import sys
import os
from pathlib import Path
import itertools
import time
import numpy as np
import pandas as pd

# Allow running as: python python_sim/experiments/sweep_model_aided_observer.py
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from python_sim.config import build_config
from python_sim.simulation.simulator import run_simulation
from python_sim.analysis.metrics import compute_summary, compute_mission_success
from python_sim.environment.buildings import build_scene

SEED = 42
OUT_DIR = Path("results/observer_sweep")

# Grid
OMEGA_BIAS_LP  = [0.15, 0.25, 0.35, 0.50]
ALPHA_BIAS     = [0.3,  0.5,  0.8]
OMEGA_LOCAL_R  = [0.6,  0.8,  1.2,  1.6]

# Reference: legacy observer RMSE (run once before sweep)
LEGACY_TOTAL_RMSE_REF = None   # filled after first run if not None


def run_one(omega_lp: float, alpha_b: float, omega_lr: float, seed: int = SEED) -> dict:
    cfg = build_config(seed=seed, n_agents=5)
    # Override observer parameters
    cfg.observer.omega_common_bias_lp = omega_lp
    cfg.observer.alpha_common_bias    = alpha_b
    cfg.observer.omega_local_residual = omega_lr
    cfg.observer.common_observer_mode = "model_aided"
    cfg.observer.local_observer_mode  = "model_aided_residual"

    sim_out = OUT_DIR / f"runs/lp{omega_lp:.2f}_ab{alpha_b:.1f}_lr{omega_lr:.2f}"
    log = run_simulation(cfg, sim_out / "data")

    m = compute_summary(log)
    buildings = build_scene()
    h_max = max(b.height for b in buildings)
    sc = compute_mission_success(log, cfg.mission, h_max)
    return {
        "omega_bias_lp":    omega_lp,
        "alpha_common_bias": alpha_b,
        "omega_local_residual": omega_lr,
        "total_rmse":        m["dist_total_rmse"],
        "common_model_rmse": m["dist_common_rmse"],
        "local_model_rmse":  m["dist_local_rmse"],
        "turb_rmse":         m["dist_turb_rmse"],
        "position_rmse":     m["steady_pos_rmse"],
        "formation_rmse":    m["steady_form_rmse"],
        "mission_success":   sc["overall_success"],
    }


def run_legacy(seed: int = SEED) -> float:
    """Run legacy observer to get baseline total RMSE."""
    cfg = build_config(seed=seed, n_agents=5)
    cfg.observer.common_observer_mode = "legacy_lp"
    cfg.observer.local_observer_mode  = "legacy_filter"
    sim_out = OUT_DIR / "runs/legacy"
    log = run_simulation(cfg, sim_out / "data")
    m = compute_summary(log)
    return m["dist_total_rmse"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Running legacy observer baseline ...")
    t0 = time.time()
    legacy_total = run_legacy()
    print(f"  Legacy total RMSE = {legacy_total:.4f} N  ({time.time()-t0:.1f} s)")
    tol = legacy_total * 1.2

    combos = list(itertools.product(OMEGA_BIAS_LP, ALPHA_BIAS, OMEGA_LOCAL_R))
    print(f"\nSweeping {len(combos)} parameter combinations (seed={SEED}) ...")
    print(f"  Reject if total_rmse > {tol:.4f} N (legacy * 1.2)")
    print()

    results = []
    for i, (lp, ab, lr) in enumerate(combos):
        t0 = time.time()
        r  = run_one(lp, ab, lr)
        elapsed = time.time() - t0
        ok_mission = "OK" if r["mission_success"] else "FAIL"
        ok_total   = "OK" if r["total_rmse"] <= tol else "WARN"
        print(
            f"  [{i+1:3d}/{len(combos)}] "
            f"lp={lp:.2f} ab={ab:.1f} lr={lr:.1f}  "
            f"total={r['total_rmse']:.4f} common={r['common_model_rmse']:.4f} "
            f"local={r['local_model_rmse']:.4f}  "
            f"{ok_mission} {ok_total}  ({elapsed:.1f}s)"
        )
        results.append(r)

    df = pd.DataFrame(results)
    # Add baseline legacy row
    legacy_row = {k: "" for k in df.columns}
    legacy_row["omega_bias_lp"] = "legacy"
    legacy_row["total_rmse"]    = f"{legacy_total:.4f}"
    legacy_row["mission_success"] = True
    df_with_legacy = pd.concat(
        [pd.DataFrame([legacy_row]), df], ignore_index=True
    )

    csv_path = OUT_DIR / "table_observer_sweep.csv"
    df_with_legacy.to_csv(csv_path, index=False)
    print(f"\nSweep results (with legacy baseline) saved -> {csv_path}")

    # ── Select best ──────────────────────────────────────────────────────
    mask_ok = (
        df["mission_success"].astype(bool)
        & (df["total_rmse"].astype(float) <= tol)
    )
    df_ok = df[mask_ok].copy()

    if df_ok.empty:
        print("  WARNING: no parameter combination passed all criteria!")
        best = df.loc[df["total_rmse"].astype(float).idxmin()]
    else:
        # Minimise common + local RMSE jointly
        df_ok["score"] = (df_ok["common_model_rmse"].astype(float)
                          + df_ok["local_model_rmse"].astype(float))
        best = df_ok.loc[df_ok["score"].idxmin()]

    print("\n" + "=" * 65)
    print("BEST parameter combination:")
    print(f"  omega_common_bias_lp  = {best['omega_bias_lp']}")
    print(f"  alpha_common_bias     = {best['alpha_common_bias']}")
    print(f"  omega_local_residual  = {best['omega_local_residual']}")
    print(f"  total_rmse            = {float(best['total_rmse']):.4f} N"
          f"  (legacy = {legacy_total:.4f} N)")
    print(f"  common_model_rmse     = {float(best['common_model_rmse']):.4f} N")
    print(f"  local_model_rmse      = {float(best['local_model_rmse']):.4f} N")
    print(f"  turb_rmse             = {float(best['turb_rmse']):.4f} N")
    print(f"  position_rmse         = {float(best['position_rmse']):.4f} m")
    print(f"  formation_rmse        = {float(best['formation_rmse']):.4f} m")
    print(f"  mission_success       = {best['mission_success']}")
    print("=" * 65)

    # Also save a txt summary
    txt_path = OUT_DIR / "table_observer_sweep.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=== Observer Parameter Sweep: Model-Aided (Scheme A) ===\n\n")
        f.write(f"Seed: {SEED}\n")
        f.write(f"Legacy baseline total RMSE: {legacy_total:.4f} N\n")
        f.write(f"Acceptance threshold (total): <= {tol:.4f} N\n\n")
        f.write(df_with_legacy.to_string(index=False))
        f.write("\n\n--- BEST COMBINATION ---\n")
        f.write(f"omega_common_bias_lp  = {best['omega_bias_lp']}\n")
        f.write(f"alpha_common_bias     = {best['alpha_common_bias']}\n")
        f.write(f"omega_local_residual  = {best['omega_local_residual']}\n")
        f.write(f"common_model_rmse     = {float(best['common_model_rmse']):.4f} N\n")
        f.write(f"local_model_rmse      = {float(best['local_model_rmse']):.4f} N\n")
        f.write(f"total_rmse            = {float(best['total_rmse']):.4f} N\n")
    print(f"Summary saved -> {txt_path}")


if __name__ == "__main__":
    main()
