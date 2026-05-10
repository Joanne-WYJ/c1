"""
Prior ablation experiment: A0 – A7.

Evaluates how each piece of the model-aided observer contributes to
disturbance estimation accuracy, and how model mismatch affects robustness.

Groups:
  A0_legacy          : legacy LP/filter observer (baseline)
  A1_common_only     : common prior only, no local prior
  A2_exact_prior_off : exact common+local prior, residual correction OFF
  A3_exact_prior_on  : exact common+local prior, residual correction ON (lp_residual)
  A4_mismatch_off    : moderate mismatch, residual correction OFF
  A5_mismatch_slow   : moderate mismatch, slow_bias residual correction
  A6_mismatch_lp     : moderate mismatch, lp_residual correction
  A7_mismatch_local_disabled : moderate mismatch on common only, local prior disabled

Fixed: seed=42, n_agents=5

Output:
  results/observer_ablation/table_prior_ablation.csv
  results/observer_ablation/ablation_summary.md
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

from python_sim.config import build_config, PriorMismatchConfig
from python_sim.simulation.simulator import run_simulation
from python_sim.analysis.metrics import compute_ablation_metrics
from python_sim.environment.buildings import build_scene

SEED    = 42
OUT_DIR = Path("results/observer_ablation")

# ---------------------------------------------------------------------------
# Moderate mismatch settings (from specification)
# ---------------------------------------------------------------------------
MODERATE_MISMATCH = dict(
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
)


def _apply_mismatch(cfg, mismatch_dict: dict) -> None:
    pm = cfg.prior_mismatch
    for k, v in mismatch_dict.items():
        if hasattr(pm, k):
            setattr(pm, k, v)


def run_group(label: str, cfg_overrides: dict) -> dict:
    """Build config, apply overrides, run simulation, return ablation metrics."""
    cfg = build_config(seed=SEED, n_agents=5)
    oc  = cfg.observer

    # Apply observer config overrides
    for k, v in cfg_overrides.get("observer", {}).items():
        setattr(oc, k, v)

    # Apply mismatch config overrides
    if "mismatch" in cfg_overrides:
        _apply_mismatch(cfg, cfg_overrides["mismatch"])

    buildings = build_scene()
    h_max = max(b.height for b in buildings)

    sim_out = OUT_DIR / f"runs/{label}"
    log = run_simulation(cfg, sim_out / "data")

    m = compute_ablation_metrics(log, cfg.mission, h_max)
    m["group"] = label
    return m


# ---------------------------------------------------------------------------
# Group definitions
# ---------------------------------------------------------------------------

GROUPS = [
    # ── A0: Legacy baseline ───────────────────────────────────────────────
    ("A0_legacy", {
        "observer": {
            "common_observer_mode": "legacy_lp",
            "local_observer_mode":  "legacy_filter",
        },
    }),

    # ── A1: Common prior only (no local prior) ────────────────────────────
    ("A1_common_only", {
        "observer": {
            "common_observer_mode":   "model_aided",
            "local_observer_mode":    "model_aided_residual",
            "local_residual_mode":    "lp_residual",
            "enable_model_aided_local": False,   # local prior = zeros
        },
    }),

    # ── A2: Exact prior, residual OFF ─────────────────────────────────────
    ("A2_exact_prior_off", {
        "observer": {
            "common_observer_mode":   "model_aided",
            "local_observer_mode":    "model_aided_residual",
            "local_residual_mode":    "off",
            "enable_model_aided_local": True,
        },
    }),

    # ── A3: Exact prior, residual ON (lp_residual) ───────────────────────
    ("A3_exact_prior_on", {
        "observer": {
            "common_observer_mode":   "model_aided",
            "local_observer_mode":    "model_aided_residual",
            "local_residual_mode":    "lp_residual",
            "enable_model_aided_local": True,
        },
    }),

    # ── A4: Moderate mismatch, residual OFF ──────────────────────────────
    ("A4_mismatch_off", {
        "observer": {
            "common_observer_mode":   "model_aided",
            "local_observer_mode":    "model_aided_residual",
            "local_residual_mode":    "off",
            "enable_model_aided_local": True,
        },
        "mismatch": MODERATE_MISMATCH,
    }),

    # ── A5: Moderate mismatch, slow_bias ─────────────────────────────────
    ("A5_mismatch_slow_bias", {
        "observer": {
            "common_observer_mode":   "model_aided",
            "local_observer_mode":    "model_aided_residual",
            "local_residual_mode":    "slow_bias",
            "enable_model_aided_local": True,
        },
        "mismatch": MODERATE_MISMATCH,
    }),

    # ── A6: Moderate mismatch, lp_residual ───────────────────────────────
    ("A6_mismatch_lp_residual", {
        "observer": {
            "common_observer_mode":   "model_aided",
            "local_observer_mode":    "model_aided_residual",
            "local_residual_mode":    "lp_residual",
            "enable_model_aided_local": True,
        },
        "mismatch": MODERATE_MISMATCH,
    }),

    # ── A7: Moderate mismatch on common prior, local disabled ─────────────
    ("A7_mismatch_local_disabled", {
        "observer": {
            "common_observer_mode":   "model_aided",
            "local_observer_mode":    "model_aided_residual",
            "local_residual_mode":    "lp_residual",
            "enable_model_aided_local": False,
        },
        "mismatch": MODERATE_MISMATCH,
    }),
]


# ---------------------------------------------------------------------------
# Columns for output table
# ---------------------------------------------------------------------------

COLUMNS = [
    "group",
    "mission_success", "takeoff_success", "overflight_success", "formation_success",
    "pos_rmse_steady", "form_rmse_steady",
    "total_rmse",
    "common_prior_rmse", "common_hat_rmse", "common_improvement",
    "local_prior_rmse",  "local_hat_rmse",  "local_improvement",
    "local_residual_rmse",
    "turb_rmse", "rot_rmse",
    "peak_thrust", "peak_torque",
    "common_corr", "local_corr", "turb_corr",
]


def write_summary(results: list, out_dir: Path) -> None:
    lines = []
    lines.append("# Prior Ablation Summary (A0 – A7)\n")
    lines.append(f"Seed: {SEED}  |  n_agents: 5\n\n")
    lines.append("## Modified Files\n")
    lines.append("- python_sim/config.py (PriorMismatchConfig, local_residual_mode)\n")
    lines.append("- python_sim/observer/prior_model.py (NEW: observer priors with mismatch)\n")
    lines.append("- python_sim/observer/local_observer.py (off/slow_bias/lp_residual modes)\n")
    lines.append("- python_sim/observer/observer_fusion.py (uses prior_model, accepts buildings)\n")
    lines.append("- python_sim/simulation/simulator.py (prev_R fix, passes buildings)\n")
    lines.append("- python_sim/simulation/logger.py (d_p_common_prior_hat array)\n")
    lines.append("- python_sim/analysis/metrics.py (compute_ablation_metrics, prior RMSE)\n")
    lines.append("- python_sim/analysis/tables.py (proper Phase-3 steady mask)\n")
    lines.append("- python_sim/experiments/sweep_model_aided_observer.py (save df_with_legacy)\n\n")

    lines.append("## New Config Parameters\n")
    lines.append("- `PriorMismatchConfig`: enable_prior_mismatch, prior_mean_wind_scale/bias, "
                 "prior_shear_ref/grad_scale/bias, prior_z_ref_bias, "
                 "prior_building_flow/position/height/radius/swirl/updraft_scale\n")
    lines.append("- `ObserverConfig.local_residual_mode`: 'off' | 'slow_bias' | 'lp_residual'\n")
    lines.append("- `ObserverConfig.omega_local_bias`: bandwidth for slow_bias mode\n\n")

    lines.append("## Truth vs Observer Prior Separation\n")
    lines.append("- Truth: computed by `DisturbanceTruth` using exact WindField/building parameters\n")
    lines.append("- Observer prior: computed by `prior_model.py` using PriorMismatchConfig\n")
    lines.append("- When mismatch=False: prior = truth (oracle/ideal case)\n")
    lines.append("- When mismatch=True: prior uses scaled/biased wind+building parameters\n\n")

    lines.append("## Ablation Results\n\n")

    # Table header
    header_cols = ["group", "total_rmse", "common_prior", "common_hat", "c_impr",
                   "local_prior", "local_hat", "l_impr", "turb", "mission"]
    col_w = [28, 10, 12, 11, 7, 11, 10, 7, 7, 8]
    header = "".join(f"{h:<{w}}" for h, w in zip(header_cols, col_w))
    sep = "-" * sum(col_w)
    lines.append(header + "\n")
    lines.append(sep + "\n")

    for r in results:
        ms = "OK" if r.get("mission_success") else "FAIL"
        row = "".join(f"{str(v):<{w}}" for v, w in zip([
            r["group"][:27],
            f"{r['total_rmse']:.4f}",
            f"{r['common_prior_rmse']:.4f}",
            f"{r['common_hat_rmse']:.4f}",
            f"{r['common_improvement']:+.4f}",
            f"{r['local_prior_rmse']:.4f}",
            f"{r['local_hat_rmse']:.4f}",
            f"{r['local_improvement']:+.4f}",
            f"{r['turb_rmse']:.4f}",
            ms,
        ], col_w))
        lines.append(row + "\n")
    lines.append("\n")

    lines.append("## Conclusions\n\n")

    # Auto-generate conclusions
    r_a0 = next(r for r in results if r["group"] == "A0_legacy")
    r_a2 = next((r for r in results if r["group"] == "A2_exact_prior_off"), None)
    r_a3 = next((r for r in results if r["group"] == "A3_exact_prior_on"), None)
    r_a4 = next((r for r in results if r["group"] == "A4_mismatch_off"), None)
    r_a5 = next((r for r in results if r["group"] == "A5_mismatch_slow_bias"), None)
    r_a6 = next((r for r in results if r["group"] == "A6_mismatch_lp_residual"), None)

    lines.append(f"1. **Legacy baseline (A0)**: common RMSE={r_a0['common_hat_rmse']:.4f}N, "
                 f"local RMSE={r_a0['local_hat_rmse']:.4f}N\n")

    if r_a2 and r_a3:
        direction = "improves" if r_a3['local_hat_rmse'] < r_a2['local_hat_rmse'] else "worsens"
        lines.append(f"2. **Exact prior + residual OFF (A2)**: local RMSE={r_a2['local_hat_rmse']:.4f}N\n")
        lines.append(f"3. **Exact prior + residual ON (A3)**: local RMSE={r_a3['local_hat_rmse']:.4f}N "
                     f"-- residual correction {direction} local estimate under exact prior\n")
        if r_a3['local_hat_rmse'] > r_a2['local_hat_rmse']:
            lines.append("   -> Turbulence/noise leaks into hat_local via delta_hat. "
                         "Exact prior + residual OFF is better.\n")
        else:
            lines.append("   -> Residual correction helps even with exact prior.\n")

    if r_a4 and r_a5 and r_a6:
        lines.append(f"4. **Mismatch prior + residual modes**:\n")
        lines.append(f"   OFF={r_a4['local_hat_rmse']:.4f}N, "
                     f"slow_bias={r_a5['local_hat_rmse']:.4f}N, "
                     f"lp_residual={r_a6['local_hat_rmse']:.4f}N\n")
        best_rm = min([(r_a4,'off'), (r_a5,'slow_bias'), (r_a6,'lp_residual')],
                      key=lambda x: x[0]['local_hat_rmse'])
        lines.append(f"   Best local RMSE under mismatch: {best_rm[1]} mode "
                     f"({best_rm[0]['local_hat_rmse']:.4f}N)\n")

    lines.append("\n## Key Findings\n\n")
    lines.append("- common_improvement = common_prior_rmse - common_hat_rmse "
                 "(positive = observer better than prior)\n")
    lines.append("- local_improvement  = local_prior_rmse  - local_hat_rmse "
                 "(positive = observer better than prior)\n")
    lines.append("- local_prior_rmse ~ 0 under exact prior (ideal/oracle case, not realistic)\n")
    lines.append("- Under mismatch, residual correction may (or may not) help depending on "
                 "noise level vs model error magnitude\n")

    md_path = out_dir / "ablation_summary.md"
    md_path.write_text("".join(lines), encoding="utf-8")
    print(f"\n  Summary -> {md_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Prior Ablation Experiment  (seed={SEED})\n{'='*60}")

    results = []
    for label, overrides in GROUPS:
        t0 = time.time()
        print(f"\n  [{label}] running ...", end=" ", flush=True)
        try:
            r = run_group(label, overrides)
            results.append(r)
            ms = "OK" if r["mission_success"] else "FAIL"
            print(f"{ms}  total={r['total_rmse']:.4f}N  "
                  f"c_prior={r['common_prior_rmse']:.4f} c_hat={r['common_hat_rmse']:.4f}  "
                  f"l_prior={r['local_prior_rmse']:.4f} l_hat={r['local_hat_rmse']:.4f}  "
                  f"({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"group": label, "mission_success": False,
                            "error": str(e)})

    # Save CSV
    df = pd.DataFrame(results)
    # Reorder columns
    available = [c for c in COLUMNS if c in df.columns]
    extra = [c for c in df.columns if c not in available]
    df = df[available + extra]

    csv_path = OUT_DIR / "table_prior_ablation.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Results -> {csv_path}")

    # Print table
    print("\n" + "=" * 80)
    print("ABLATION RESULTS")
    print("=" * 80)
    for r in results:
        ms = "OK" if r.get("mission_success") else "FAIL"
        print(f"  {r['group']:<30}  total={r.get('total_rmse', float('nan')):.4f}  "
              f"c_hat={r.get('common_hat_rmse', float('nan')):.4f}  "
              f"l_hat={r.get('local_hat_rmse', float('nan')):.4f}  "
              f"turb={r.get('turb_rmse', float('nan')):.4f}  {ms}")

    write_summary(results, OUT_DIR)


if __name__ == "__main__":
    main()
