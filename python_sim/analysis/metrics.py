"""
Statistical metrics helpers.
"""
from __future__ import annotations

import numpy as np
from python_sim.simulation.logger import SimLogger
from python_sim.mission.phase_manager import PHASE_INT
from python_sim.config import MissionConfig


def rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def mae(x: np.ndarray) -> float:
    return float(np.mean(np.abs(x)))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation between two 1-D arrays."""
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _steady_mask(log: SimLogger, steady_fraction: float = 0.25) -> np.ndarray:
    """Boolean mask: True for time steps in the last `steady_fraction` of Phase 3."""
    phase3 = (log.phase_id == PHASE_INT["formation"])
    idx = np.where(phase3)[0]
    if len(idx) == 0:
        return np.zeros(log.N, dtype=bool)
    cut = idx[int(len(idx) * (1.0 - steady_fraction))]
    mask = np.zeros(log.N, dtype=bool)
    mask[cut:] = phase3[cut:]
    return mask


def compute_summary(log: SimLogger) -> dict:
    """Compute all scalar metrics from a SimLogger."""
    sm = _steady_mask(log)
    if sm.sum() == 0:
        sm = np.ones(log.N, dtype=bool)

    pos_err   = log.pos_err_norm.mean(axis=1)    # (N,)
    form_err  = log.form_err_norm.mean(axis=1)   # (N,)
    att_psi   = log.att_psi.mean(axis=1)         # (N,)

    # Disturbance error norms averaged over agents
    e_total_norm  = np.linalg.norm(log.e_p_total,  axis=-1).mean(axis=1)
    e_common_norm = np.linalg.norm(log.e_p_common, axis=-1).mean(axis=1)
    e_local_norm  = np.linalg.norm(log.e_p_local,  axis=-1).mean(axis=1)
    e_turb_norm   = np.linalg.norm(log.e_p_turb,   axis=-1).mean(axis=1)
    e_w_norm      = np.linalg.norm(log.e_w,        axis=-1).mean(axis=1)

    return {
        # Steady-state mission performance
        "steady_pos_rmse":    rmse(pos_err[sm]),
        "steady_form_rmse":   rmse(form_err[sm]),
        "steady_att_rmse":    rmse(att_psi[sm]),
        # Full-trajectory performance
        "pos_rmse":           rmse(pos_err),
        "form_rmse":          rmse(form_err),
        # Disturbance estimation (full trajectory, model-defined components)
        "dist_total_rmse":    rmse(e_total_norm),
        "dist_common_rmse":   rmse(e_common_norm),
        "dist_local_rmse":    rmse(e_local_norm),
        "dist_turb_rmse":     rmse(e_turb_norm),
        "dist_rot_rmse":      rmse(e_w_norm),
        "dist_total_mae":     mae(e_total_norm),
        "dist_common_mae":    mae(e_common_norm),
        "dist_local_mae":     mae(e_local_norm),
        "dist_rot_mae":       mae(e_w_norm),
        # Control effort
        "thrust_peak":        float(log.thrust.max()),
        "thrust_mean":        float(log.thrust.mean()),
        "torque_norm_peak":   float(log.torque_norm.max()),
        "torque_norm_mean":   float(log.torque_norm.mean()),
        # Final values
        "final_pos_err":      float(pos_err[-1]),
        "final_form_err":     float(form_err[-1]),
    }


def compute_ablation_metrics(log: SimLogger, mcfg, h_max: float) -> dict:
    """
    Comprehensive per-run metrics for ablation and mismatch sweep experiments.

    Includes prior RMSE (before observer correction) alongside hat RMSE (after),
    so experiments can assess whether the observer improves on its own prior.

    common_prior = d_p_common_prior_hat  (observer model before bias correction)
    local_prior  = d_p_local_prior_hat   (observer model before residual correction)
    """
    sm = _steady_mask(log)
    if sm.sum() == 0:
        sm = np.ones(log.N, dtype=bool)

    m  = compute_summary(log)
    sc = compute_mission_success(log, mcfg, h_max)

    def _component_rmse(hat_arr, true_arr):
        err = hat_arr - true_arr
        return rmse(np.linalg.norm(err, axis=-1).flatten())

    def _corr_mean(hat_arr, true_arr):
        corrs = []
        for a in range(log.A):
            for ch in range(3):
                c = _corr(hat_arr[:, a, ch], true_arr[:, a, ch])
                if not np.isnan(c):
                    corrs.append(c)
        return float(np.mean(corrs)) if corrs else float("nan")

    # Prior RMSE (how good is the prior model itself, before bias/residual correction)
    common_prior_rmse = _component_rmse(log.d_p_common_prior_hat, log.d_p_common_true)
    local_prior_rmse  = _component_rmse(log.d_p_local_prior_hat,  log.d_p_local_true)

    # Hat RMSE (how good is the final observer estimate, after correction)
    common_hat_rmse = _component_rmse(log.d_p_common_hat, log.d_p_common_true)
    local_hat_rmse  = _component_rmse(log.d_p_local_hat,  log.d_p_local_true)
    local_res_rmse  = rmse(np.linalg.norm(log.d_p_local_residual_hat, axis=-1).flatten())
    turb_rmse       = _component_rmse(log.d_p_turb_hat, log.d_p_turb_true)
    rot_rmse        = _component_rmse(log.d_w_hat, log.d_w_true)

    return {
        "mission_success":      bool(sc["overall_success"]),
        "takeoff_success":      bool(sc["takeoff_success"]),
        "overflight_success":   bool(sc["overflight_success"]),
        "formation_success":    bool(sc["formation_success"]),
        "pos_rmse_steady":      m["steady_pos_rmse"],
        "form_rmse_steady":     m["steady_form_rmse"],
        "total_rmse":           m["dist_total_rmse"],
        "common_prior_rmse":    common_prior_rmse,
        "common_hat_rmse":      common_hat_rmse,
        "common_improvement":   common_prior_rmse - common_hat_rmse,
        "local_prior_rmse":     local_prior_rmse,
        "local_hat_rmse":       local_hat_rmse,
        "local_improvement":    local_prior_rmse - local_hat_rmse,
        "local_residual_rmse":  local_res_rmse,
        "turb_rmse":            turb_rmse,
        "rot_rmse":             rot_rmse,
        "peak_thrust":          m["thrust_peak"],
        "peak_torque":          m["torque_norm_peak"],
        "common_corr":          _corr_mean(log.d_p_common_hat, log.d_p_common_true),
        "local_corr":           _corr_mean(log.d_p_local_hat,  log.d_p_local_true),
        "turb_corr":            _corr_mean(log.d_p_turb_hat,   log.d_p_turb_true),
    }


def compute_observer_leakage(log: SimLogger) -> dict:
    """
    Inter-layer leakage diagnostics for the model-aided observer.

    Returns per-component RMSE/MAE/Peak/Steady-RMSE, Pearson correlations
    between hat and true for each layer, leakage ratios, and bias/residual
    statistics for the model-aided diagnostic fields.
    """
    sm = _steady_mask(log)
    if sm.sum() == 0:
        sm = np.ones(log.N, dtype=bool)

    def _stats(err_arr):
        norms = np.linalg.norm(err_arr, axis=-1)   # (N, A)
        flat  = norms.flatten()
        flat_steady = norms[sm, :].flatten()
        return {
            "rmse":        rmse(flat),
            "mae":         mae(flat),
            "peak":        float(flat.max()),
            "steady_rmse": rmse(flat_steady) if len(flat_steady) > 0 else float("nan"),
        }

    def _corr_mean(hat_arr, true_arr):
        """Mean Pearson correlation across agents and xyz channels."""
        corrs = []
        for a in range(log.A):
            for ch in range(3):
                c = _corr(hat_arr[:, a, ch], true_arr[:, a, ch])
                if not np.isnan(c):
                    corrs.append(c)
        return float(np.mean(corrs)) if corrs else float("nan")

    s_total  = _stats(log.e_p_total)
    s_common = _stats(log.e_p_common)
    s_local  = _stats(log.e_p_local)
    s_turb   = _stats(log.e_p_turb)
    s_w      = _stats(log.e_w)

    ratio_common = (s_common["rmse"] / s_total["rmse"]
                    if s_total["rmse"] > 1e-10 else float("nan"))
    ratio_local  = (s_local["rmse"]  / s_total["rmse"]
                    if s_total["rmse"] > 1e-10 else float("nan"))

    corr_common = _corr_mean(log.d_p_common_hat, log.d_p_common_true)
    corr_local  = _corr_mean(log.d_p_local_hat,  log.d_p_local_true)
    corr_turb   = _corr_mean(log.d_p_turb_hat,   log.d_p_turb_true)

    bias_norm  = np.linalg.norm(log.d_p_common_bias_hat, axis=-1)
    res_norm   = np.linalg.norm(log.d_p_local_residual_hat, axis=-1)

    # Prior RMSE (model quality before observer correction)
    def _prior_stats(prior_arr, true_arr):
        err = prior_arr - true_arr
        norms = np.linalg.norm(err, axis=-1)
        flat = norms.flatten()
        flat_steady = norms[sm, :].flatten()
        return {
            "rmse": rmse(flat),
            "steady_rmse": rmse(flat_steady) if len(flat_steady) > 0 else float("nan"),
        }

    s_common_prior = _prior_stats(log.d_p_common_prior_hat, log.d_p_common_true)
    s_local_prior  = _prior_stats(log.d_p_local_prior_hat,  log.d_p_local_true)

    return {
        "e_total_rmse":    s_total["rmse"],
        "e_common_rmse":   s_common["rmse"],
        "e_local_rmse":    s_local["rmse"],
        "e_turb_rmse":     s_turb["rmse"],
        "e_w_rmse":        s_w["rmse"],
        "e_total_steady":  s_total["steady_rmse"],
        "e_common_steady": s_common["steady_rmse"],
        "e_local_steady":  s_local["steady_rmse"],
        "e_turb_steady":   s_turb["steady_rmse"],
        "e_common_peak":   s_common["peak"],
        "e_local_peak":    s_local["peak"],
        "e_common_mae":    s_common["mae"],
        "e_local_mae":     s_local["mae"],
        "ratio_common_rmse_to_total": ratio_common,
        "ratio_local_rmse_to_total":  ratio_local,
        "corr_hat_common_true_common": corr_common,
        "corr_hat_local_true_local":   corr_local,
        "corr_hat_turb_true_turb":     corr_turb,
        "mean_common_bias_norm":    float(bias_norm.mean()),
        "peak_common_bias_norm":    float(bias_norm.max()),
        "steady_common_bias_norm":  float(bias_norm[sm, :].mean()) if sm.any() else float("nan"),
        "mean_local_residual_norm":   float(res_norm.mean()),
        "steady_local_residual_norm": float(res_norm[sm, :].mean()) if sm.any() else float("nan"),
        # Prior model quality (before observer correction)
        "common_prior_rmse":          s_common_prior["rmse"],
        "common_prior_steady_rmse":   s_common_prior["steady_rmse"],
        "local_prior_rmse":           s_local_prior["rmse"],
        "local_prior_steady_rmse":    s_local_prior["steady_rmse"],
        # Improvement: positive = observer better than prior
        "common_improvement":  s_common_prior["rmse"] - s_common["rmse"],
        "local_improvement":   s_local_prior["rmse"]  - s_local["rmse"],
    }


def compute_mission_success(
    log: SimLogger,
    mcfg: MissionConfig,
    h_max: float,
) -> dict:
    """
    Data-driven mission success criteria.

    Criteria:
      takeoff_success   : at end of Phase 1, mean altitude >= z_safe * z_frac
      overflight_success: during all of Phase 2, every UAV's altitude > h_max + margin
      formation_success : in last 25% of Phase 3, steady_pos_rmse < pos_tol
                          AND steady_form_rmse < form_tol
      overall_success   : all three above are True
    """
    pos_z  = log.positions[:, :, 2]

    ph1 = log.phase_id == PHASE_INT["takeoff_climb"]
    ph2 = log.phase_id == PHASE_INT["overflight"]
    ph3 = log.phase_id == PHASE_INT["formation"]

    z_safe = float(mcfg.overflight_center[2])
    z_thr  = z_safe * mcfg.success_z_takeoff_frac

    if ph1.any():
        ph1_idx = np.where(ph1)[0]
        late_ph1 = ph1_idx[int(len(ph1_idx) * 0.8):]
        mean_z_late_ph1 = float(pos_z[late_ph1, :].mean())
    else:
        mean_z_late_ph1 = 0.0
    no_nan = not np.any(np.isnan(pos_z))
    takeoff_ok = (mean_z_late_ph1 >= z_thr) and no_nan

    h_thr = h_max + mcfg.success_overflight_margin
    if ph2.any():
        min_z_ph2 = float(pos_z[ph2, :].min())
    else:
        min_z_ph2 = float("nan")
    overflight_ok = (not np.isnan(min_z_ph2)) and (min_z_ph2 >= h_thr)

    sm = _steady_mask(log, steady_fraction=0.25)
    if sm.any():
        pos_err_steady  = float(log.pos_err_norm[sm, :].mean())
        form_err_steady = float(log.form_err_norm[sm, :].mean())
    else:
        pos_err_steady = form_err_steady = float("nan")
    formation_ok = (
        (not np.isnan(pos_err_steady))
        and pos_err_steady  < mcfg.success_pos_rmse_tol
        and form_err_steady < mcfg.success_form_rmse_tol
    )

    overall_ok = takeoff_ok and overflight_ok and formation_ok

    return {
        "takeoff_success":    bool(takeoff_ok),
        "overflight_success": bool(overflight_ok),
        "formation_success":  bool(formation_ok),
        "overall_success":    bool(overall_ok),
        "mean_z_late_phase1": mean_z_late_ph1,
        "min_z_phase2":       min_z_ph2,
        "steady_pos_rmse":    pos_err_steady,
        "steady_form_rmse":   form_err_steady,
        "thr_z_takeoff":   z_thr,
        "thr_z_overflight": h_thr,
        "thr_pos_rmse":    mcfg.success_pos_rmse_tol,
        "thr_form_rmse":   mcfg.success_form_rmse_tol,
        "h_max":           h_max,
        "z_safe":          z_safe,
    }
