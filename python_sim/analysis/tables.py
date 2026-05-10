"""
Table generation for all 4 experiments.
All tables are saved as CSV and formatted text.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Dict
import numpy as np
import pandas as pd

from python_sim.config import SimConfig
from python_sim.environment.buildings import build_scene
from python_sim.simulation.logger import SimLogger
from python_sim.analysis.metrics import (
    compute_summary, compute_mission_success, compute_observer_leakage, rmse, mae,
    _steady_mask,
)


def _save(df: pd.DataFrame, path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)
    with open(path.with_suffix(".txt"), "w", encoding="utf-8") as f:
        f.write(f"=== {title} ===\n")
        f.write(df.to_string(index=False))
        f.write("\n")


# -----------------------------------------------------------------------
# Experiment 2 -- disturbance estimation error table (model-defined)
# -----------------------------------------------------------------------

def table_exp2_disturbance_error(log: SimLogger, out_dir: Path) -> None:
    """Legacy error table using (hat - true) for all components."""
    sm = _steady_mask(log)   # proper Phase-3 steady mask
    rows = []
    for component, true_arr, hat_arr in [
        ("d_p_total",  log.d_p_total_true,  log.d_p_total_hat),
        ("d_p_common (model-defined)", log.d_p_common_true, log.d_p_common_hat),
        ("d_p_local  (model-defined)", log.d_p_local_true,  log.d_p_local_hat),
        ("d_p_turb",   log.d_p_turb_true,   log.d_p_turb_hat),
        ("d_w",        log.d_w_true,        log.d_w_hat),
    ]:
        err = hat_arr - true_arr   # (N, A, 3)
        err_norm = np.linalg.norm(err, axis=-1)              # (N, A)
        steady_rmse = (rmse(err_norm[sm, :].flatten())
                       if sm.any() else float("nan"))
        rows.append({
            "Component": component,
            "RMSE (N or N*m)": f"{rmse(err_norm.flatten()):.4f}",
            "MAE  (N or N*m)": f"{mae(err_norm.flatten()):.4f}",
            "Peak error":       f"{float(err_norm.max()):.4f}",
            "Steady RMSE (Phase 3)": f"{steady_rmse:.4f}",
        })
    df = pd.DataFrame(rows)
    _save(df, out_dir / "table_disturbance_error",
          "Exp2: Disturbance Estimation Error (model-defined components)")


def table_exp2_disturbance_error_model_aided(log: SimLogger, out_dir: Path) -> None:
    """
    Extended table for model-aided observer.
    Shows common model prior, bias, and local prior vs residual separately.
    """
    sm = _steady_mask(log)   # proper Phase-3 steady mask

    def _row(name, hat_arr, true_arr, note=""):
        err = hat_arr - true_arr
        err_norm = np.linalg.norm(err, axis=-1)   # (N, A)
        steady_rmse = (rmse(err_norm[sm, :].flatten())
                       if sm.any() else float("nan"))
        return {
            "Component": name,
            "Note": note,
            "RMSE (N)": f"{rmse(err_norm.flatten()):.4f}",
            "MAE  (N)": f"{mae(err_norm.flatten()):.4f}",
            "Peak":     f"{float(err_norm.max()):.4f}",
            "Steady RMSE": f"{steady_rmse:.4f}",
        }

    rows = []

    rows.append(_row("d_p_total", log.d_p_total_hat, log.d_p_total_true,
                     "hat_total vs d_p_total"))
    rows.append(_row("d_p_common_prior (observer model)", log.d_p_common_prior_hat, log.d_p_common_true,
                     "d_common_model_i vs d_p_common_true (prior before bias)"))
    rows.append(_row("d_p_common_model (hat_common)", log.d_p_common_hat, log.d_p_common_true,
                     "hat_common vs d_p_common_model_true (after bias correction)"))
    rows.append(_row("d_p_common_bias (hat_bias)", log.d_p_common_bias_hat,
                     np.zeros_like(log.d_p_common_bias_hat),
                     "bias_i magnitude (should -> 0 with exact prior)"))
    rows.append(_row("d_p_local_model (hat_local)", log.d_p_local_hat, log.d_p_local_true,
                     "hat_local vs d_p_local_model_true"))
    rows.append(_row("d_p_local_prior (model prior)", log.d_p_local_prior_hat, log.d_p_local_true,
                     "d_local_model_i vs d_p_local_true"))
    rows.append(_row("d_p_local_residual (delta_hat)", log.d_p_local_residual_hat,
                     np.zeros_like(log.d_p_local_residual_hat),
                     "delta_hat_i magnitude (turb leakage into hat_local)"))
    rows.append(_row("d_p_turb", log.d_p_turb_hat, log.d_p_turb_true,
                     "hat_turb vs d_p_turb_true"))
    rows.append(_row("d_w", log.d_w_hat, log.d_w_true,
                     "hat_rot vs d_w_true"))

    df = pd.DataFrame(rows)
    _save(df, out_dir / "table_disturbance_error_model_aided",
          "Exp2: Model-Aided Observer Disturbance Estimation Error (extended)")


def table_exp2_observer_leakage(log: SimLogger, out_dir: Path) -> None:
    """Inter-layer leakage diagnostics table."""
    d = compute_observer_leakage(log)

    rows = [
        {"Diagnostic": "e_total RMSE (N)",    "Value": f"{d['e_total_rmse']:.4f}",
         "Steady RMSE": f"{d['e_total_steady']:.4f}", "Note": "total estimation error"},
        {"Diagnostic": "e_common RMSE (N)",   "Value": f"{d['e_common_rmse']:.4f}",
         "Steady RMSE": f"{d['e_common_steady']:.4f}",
         "Note": "hat_common vs d_p_common_model_true"},
        {"Diagnostic": "e_local RMSE (N)",    "Value": f"{d['e_local_rmse']:.4f}",
         "Steady RMSE": f"{d['e_local_steady']:.4f}",
         "Note": "hat_local vs d_p_local_model_true"},
        {"Diagnostic": "e_turb RMSE (N)",     "Value": f"{d['e_turb_rmse']:.4f}",
         "Steady RMSE": f"{d['e_turb_steady']:.4f}", "Note": "hat_turb vs d_p_turb_true"},
        {"Diagnostic": "e_w RMSE (N*m)",      "Value": f"{d['e_w_rmse']:.4f}",
         "Steady RMSE": "N/A", "Note": "hat_rot vs d_w_true"},
        {"Diagnostic": "e_common peak (N)",   "Value": f"{d['e_common_peak']:.4f}",
         "Steady RMSE": "N/A", "Note": "peak common error"},
        {"Diagnostic": "e_local peak (N)",    "Value": f"{d['e_local_peak']:.4f}",
         "Steady RMSE": "N/A", "Note": "peak local error"},
        {"Diagnostic": "ratio e_common/e_total", "Value": f"{d['ratio_common_rmse_to_total']:.3f}",
         "Steady RMSE": "N/A", "Note": "leakage ratio (< 1 = decomposition adds value)"},
        {"Diagnostic": "ratio e_local/e_total",  "Value": f"{d['ratio_local_rmse_to_total']:.3f}",
         "Steady RMSE": "N/A", "Note": "leakage ratio"},
        {"Diagnostic": "corr(hat_common, true_common)", "Value": f"{d['corr_hat_common_true_common']:.4f}",
         "Steady RMSE": "N/A", "Note": "Pearson correlation (1=perfect)"},
        {"Diagnostic": "corr(hat_local, true_local)",   "Value": f"{d['corr_hat_local_true_local']:.4f}",
         "Steady RMSE": "N/A", "Note": "Pearson correlation"},
        {"Diagnostic": "corr(hat_turb, true_turb)",     "Value": f"{d['corr_hat_turb_true_turb']:.4f}",
         "Steady RMSE": "N/A", "Note": "Pearson correlation"},
        {"Diagnostic": "mean bias norm (N)",  "Value": f"{d['mean_common_bias_norm']:.4f}",
         "Steady RMSE": f"{d['steady_common_bias_norm']:.4f}",
         "Note": "model-aided bias_i; should be small if model is accurate"},
        {"Diagnostic": "peak bias norm (N)",  "Value": f"{d['peak_common_bias_norm']:.4f}",
         "Steady RMSE": "N/A", "Note": ""},
        {"Diagnostic": "mean local residual norm (N)", "Value": f"{d['mean_local_residual_norm']:.4f}",
         "Steady RMSE": f"{d['steady_local_residual_norm']:.4f}",
         "Note": "delta_hat_i; reflects turb leaking into hat_local"},
    ]
    df = pd.DataFrame(rows)
    _save(df, out_dir / "table_observer_leakage_diagnostics",
          "Exp2: Inter-Layer Leakage Diagnostics (model-aided observer)")


# -----------------------------------------------------------------------
# Experiment 3 -- environment/task parameters + mission completion metrics
# -----------------------------------------------------------------------

def table_exp3_environment(cfg: SimConfig, out_dir: Path) -> None:
    buildings = build_scene()
    h_max = max(b.height for b in buildings)
    rows = [{
        "Parameter":             "Number of buildings",
        "Value":                 str(len(buildings)),
    }, {
        "Parameter":             "Max building height (m)",
        "Value":                 f"{h_max:.1f}",
    }, {
        "Parameter":             "Safe overflight height (m)",
        "Value":                 f"{cfg.mission.overflight_center[2]:.1f}",
    }, {
        "Parameter":             "Final formation height (m)",
        "Value":                 f"{cfg.mission.final_center[2]:.1f}",
    }, {
        "Parameter":             "Final formation radius (m)",
        "Value":                 f"{cfg.mission.final_radius:.1f}",
    }, {
        "Parameter":             "Mean wind base (m/s)",
        "Value":                 f"[{cfg.wind.mean_base[0]:.1f}, {cfg.wind.mean_base[1]:.1f}, {cfg.wind.mean_base[2]:.1f}]",
    }, {
        "Parameter":             "Turbulence amplitude (m/s)",
        "Value":                 f"{cfg.wind.turbulence_amp:.2f}",
    }, {
        "Parameter":             "Building flow gain",
        "Value":                 f"{cfg.wind.building_gain:.2f}",
    }, {
        "Parameter":             "Phase 1 end (s)",
        "Value":                 f"{cfg.mission.takeoff_end:.1f}",
    }, {
        "Parameter":             "Phase 2 end (s)",
        "Value":                 f"{cfg.mission.overflight_end:.1f}",
    }, {
        "Parameter":             "Total duration (s)",
        "Value":                 f"{cfg.mission.duration:.1f}",
    }, {
        "Parameter":             "dt (s)",
        "Value":                 f"{cfg.mission.dt:.3f}",
    }, {
        "Parameter":             "Number of UAVs",
        "Value":                 str(cfg.vehicle.n_agents),
    }, {
        "Parameter":             "Observer mode (common)",
        "Value":                 cfg.observer.common_observer_mode,
    }, {
        "Parameter":             "Observer mode (local)",
        "Value":                 cfg.observer.local_observer_mode,
    }]
    df = pd.DataFrame(rows)
    _save(df, out_dir / "table_environment_parameters", "Exp3: Environment & Task Parameters")


def table_exp3_mission_metrics(cfg: SimConfig, log: SimLogger, out_dir: Path) -> None:
    """Mission completion metrics table (data-driven)."""
    m   = compute_summary(log)
    buildings = build_scene()
    h_max = max(b.height for b in buildings)
    sc  = compute_mission_success(log, cfg.mission, h_max)

    def _yn(b: bool) -> str:
        return "TRUE" if b else "FALSE"

    rows = [
        {
            "Metric":    "Takeoff success",
            "Value":     _yn(sc["takeoff_success"]),
            "Criterion": f"mean_z(end Phase1) >= z_safe*{cfg.mission.success_z_takeoff_frac:.2f}",
            "Measured":  f"{sc['mean_z_late_phase1']:.2f} m",
            "Threshold": f">= {sc['thr_z_takeoff']:.2f} m",
        },
        {
            "Metric":    "Overflight success (safe height maintained)",
            "Value":     _yn(sc["overflight_success"]),
            "Criterion": "min UAV altitude during Phase 2 > h_max + margin",
            "Measured":  f"{sc['min_z_phase2']:.2f} m",
            "Threshold": f"> {sc['thr_z_overflight']:.2f} m  (h_max={h_max:.1f} m)",
        },
        {
            "Metric":    "Formation convergence (Phase 3 steady-state)",
            "Value":     _yn(sc["formation_success"]),
            "Criterion": "steady pos RMSE < thr_pos AND form RMSE < thr_form",
            "Measured":  f"pos={sc['steady_pos_rmse']:.3f} m, form={sc['steady_form_rmse']:.3f} m",
            "Threshold": f"pos < {sc['thr_pos_rmse']:.1f} m, form < {sc['thr_form_rmse']:.1f} m",
        },
        {
            "Metric":    "Overall mission success",
            "Value":     _yn(sc["overall_success"]),
            "Criterion": "takeoff AND overflight AND formation",
            "Measured":  "",
            "Threshold": "",
        },
        {"Metric": "Steady-state position RMSE (m)",
         "Value": f"{m['steady_pos_rmse']:.4f}", "Criterion": "", "Measured": "", "Threshold": ""},
        {"Metric": "Steady-state formation RMSE (m)",
         "Value": f"{m['steady_form_rmse']:.4f}", "Criterion": "", "Measured": "", "Threshold": ""},
        {"Metric": "Steady-state attitude error (Lyapunov psi)",
         "Value": f"{m['steady_att_rmse']:.4f}", "Criterion": "", "Measured": "", "Threshold": ""},
        {"Metric": "Total disturbance estimation RMSE (N)",
         "Value": f"{m['dist_total_rmse']:.4f}", "Criterion": "", "Measured": "", "Threshold": ""},
        {"Metric": "Common disturbance RMSE (N)  [model-defined]",
         "Value": f"{m['dist_common_rmse']:.4f}", "Criterion": "", "Measured": "", "Threshold": ""},
        {"Metric": "Local disturbance RMSE (N)   [model-defined]",
         "Value": f"{m['dist_local_rmse']:.4f}", "Criterion": "", "Measured": "", "Threshold": ""},
        {"Metric": "Turbulence disturbance RMSE (N)",
         "Value": f"{m['dist_turb_rmse']:.4f}", "Criterion": "", "Measured": "", "Threshold": ""},
        {"Metric": "Peak thrust (N)",
         "Value": f"{m['thrust_peak']:.2f}", "Criterion": "", "Measured": "", "Threshold": ""},
        {"Metric": "Peak torque norm (N*m)",
         "Value": f"{m['torque_norm_peak']:.3f}", "Criterion": "", "Measured": "", "Threshold": ""},
    ]
    df = pd.DataFrame(rows)
    _save(df, out_dir / "table_mission_metrics", "Exp3: Mission Completion Metrics")


# -----------------------------------------------------------------------
# Experiment 4 -- multi-seed summary table
# -----------------------------------------------------------------------

def table_exp4_multiseed(results: List[Dict], out_dir: Path) -> None:
    """
    results: list of dicts from compute_summary() + overall_success field.
    Success rate is computed from data-driven overall_success field.
    """
    keys = [
        "steady_pos_rmse", "steady_form_rmse",
        "dist_total_rmse", "dist_common_rmse", "dist_local_rmse",
        "dist_turb_rmse",  "dist_rot_rmse",
        "thrust_peak", "torque_norm_peak",
    ]
    labels = {
        "steady_pos_rmse":    "Steady position RMSE (m)",
        "steady_form_rmse":   "Steady formation RMSE (m)",
        "dist_total_rmse":    "Total dist. RMSE (N)",
        "dist_common_rmse":   "Common dist. RMSE (N)  [model-defined]",
        "dist_local_rmse":    "Local dist. RMSE (N)   [model-defined]",
        "dist_turb_rmse":     "Turb dist. RMSE (N)",
        "dist_rot_rmse":      "Rotational dist. RMSE (N*m)",
        "thrust_peak":        "Peak thrust (N)",
        "torque_norm_peak":   "Peak torque norm (N*m)",
    }
    rows = []
    for k in keys:
        vals = np.array([r[k] for r in results])
        rows.append({
            "Metric":  labels[k],
            "Mean":    f"{vals.mean():.4f}",
            "Std":     f"{vals.std():.4f}",
            "Min":     f"{vals.min():.4f}",
            "Max":     f"{vals.max():.4f}",
            "Success rate": "N/A",
        })
    n_seeds = len(results)
    n_ok    = sum(1 for r in results if r.get("overall_success", False))
    rate    = n_ok / n_seeds
    rows.append({
        "Metric":  "Overall mission success rate (data-driven)",
        "Mean":    f"{rate:.2f}",
        "Std":     "",
        "Min":     "",
        "Max":     "",
        "Success rate": f"{n_ok}/{n_seeds}  ({rate*100:.0f}%)",
    })
    df = pd.DataFrame(rows)
    _save(df, out_dir / "table_multiseed_summary", "Exp4: Multi-Seed Robustness Summary")
