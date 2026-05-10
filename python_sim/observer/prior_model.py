"""
Observer prior model: computes disturbance priors used by the model-aided observer.

Separates observer prior computation from truth computation so that ablation
and robustness experiments can inject controlled model mismatch.

When PriorMismatchConfig.enable_prior_mismatch=False (default) and all
scale=1 / bias=0, the priors equal the truth model exactly (ideal/oracle case).
When enable_prior_mismatch=True, scale/bias parameters introduce deliberate
error, simulating an imperfect on-board atmospheric/building model.

Common prior:
  d_common_prior = -C_dp @ (w_mean_prior(t) + w_shear_prior(z_des, t))

Local prior (no turbulence – left to Layer 3 / hat_turb):
  d_local_prior = -C_dp @ (shear_grad_prior * (z - z_des) + w_bld_prior(p, t))
"""
from __future__ import annotations

import numpy as np
from typing import List

from python_sim.config import PriorMismatchConfig, VehicleConfig, WindConfig
from python_sim.environment.wind_field import WindField
from python_sim.environment.buildings import Building


# ---------------------------------------------------------------------------
# Common prior
# ---------------------------------------------------------------------------

def compute_observer_common_prior(
    wind: WindField,
    vcfg: VehicleConfig,
    pmcfg: PriorMismatchConfig,
    z_des: float,
    t: float,
) -> np.ndarray:
    """
    Observer common disturbance prior.

    Exact prior (mismatch=False):
      d_common_prior = -(C_dp @ (w_mean_true(t) + w_shear_true(z_des, t)))
      Matches d_p_common_true exactly.

    Mismatched prior (mismatch=True):
      w_mean_prior  = scale * w_mean_true(t) + bias
      shear_ref_prior  = scale_r * shear_ref_true  + bias_r
      shear_grad_prior = scale_g * shear_grad_true + bias_g
      z_ref_prior      = z_ref_true + z_ref_bias
      w_shear_prior(z_des) = shear_ref_prior + shear_grad_prior*(z_des - z_ref_prior)
    """
    wc = wind.cfg

    if not pmcfg.enable_prior_mismatch:
        w = wind.mean_wind(t) + wind.shear_wind(z_des, t)
        return -(vcfg.cd_p @ w)

    mean_bias        = np.asarray(pmcfg.prior_mean_wind_bias,      dtype=float)
    shear_ref_bias   = np.asarray(pmcfg.prior_shear_ref_bias,      dtype=float)
    shear_grad_bias  = np.asarray(pmcfg.prior_shear_gradient_bias, dtype=float)

    w_mean_prior = pmcfg.prior_mean_wind_scale * wind.mean_wind(t) + mean_bias

    shear_ref_prior  = pmcfg.prior_shear_ref_scale       * wc.shear_ref  + shear_ref_bias
    shear_grad_prior = pmcfg.prior_shear_gradient_scale  * wc.shear_grad + shear_grad_bias
    z_ref_prior      = float(wc.z_ref) + pmcfg.prior_z_ref_bias
    w_shear_prior    = shear_ref_prior + shear_grad_prior * (z_des - z_ref_prior)

    w = w_mean_prior + w_shear_prior
    return -(vcfg.cd_p @ w)


# ---------------------------------------------------------------------------
# Local prior – building flow with mismatch
# ---------------------------------------------------------------------------

def _building_flow_prior_single(
    p: np.ndarray,
    b: Building,
    wc: WindConfig,
    pmcfg: PriorMismatchConfig,
) -> np.ndarray:
    """
    Building-induced flow with mismatched geometry and gain parameters.

    Position bias: observer thinks building is at center + position_bias,
    so it queries the flow using the shifted relative displacement.
    Height scale: sigma_z = 0.35 * h_prior where h_prior = height_scale * h_true.
    Radius scale: sigma_h scales with sqrt(length * width * radius_scale^2).
    Swirl scale, updraft scale: separate multipliers on those terms.
    Flow scale: additional multiplier on the decel (wake) component.
    """
    pos_bias = np.asarray(pmcfg.prior_building_position_bias, dtype=float)
    # Shift position so observer thinks the building is offset
    dx = float(p[0]) - float(b.center[0]) - pos_bias[0]
    dy = float(p[1]) - float(b.center[1]) - pos_bias[1]
    z  = float(p[2])

    r_scale  = pmcfg.prior_building_radius_scale
    h_prior  = pmcfg.prior_building_height_scale * b.height
    half_x   = 0.5 * b.length * r_scale
    sigma_h  = 0.7 * max(b.length, b.width) * r_scale
    sigma_z  = max(2.0, 0.35 * h_prior)

    # Wake (downstream)
    wake_cx  = float(b.center[0]) + half_x + wc.building_wake_length_scale * b.length * r_scale
    wake_x   = float(p[0]) - wake_cx
    wake = (np.exp(-(wake_x**2) / (2.0 * (2.2 * b.length * r_scale)**2))
            * np.exp(-(dy**2) / (2.0 * sigma_h**2)))

    # Roof perturbation
    roof = np.exp(-((z - (h_prior + 1.5))**2) / (2.0 * sigma_z**2))

    # Side swirl
    side = (np.exp(-((abs(dx) - half_x)**2) / (2.0 * sigma_h**2))
            * np.exp(-(dy**2) / (2.0 * (0.8 * sigma_h)**2)))

    decel    = -(wc.building_gain * pmcfg.prior_building_flow_scale
                 * wake * np.array([1.0, 0.0, 0.0]))
    swirl    = (wc.building_swirl_gain * pmcfg.prior_building_swirl_scale
                * side * np.array(
                    [-0.15 * dy / max(sigma_h, 1e-6), np.sign(dx + 1e-12) * 0.8, 0.0]
                ))
    updraft_val = (wc.building_vertical_gain * pmcfg.prior_building_updraft_scale
                   * roof * wake)
    vertical = np.array([0.0, 0.0, updraft_val])
    return decel + swirl + vertical


# ---------------------------------------------------------------------------
# Local prior
# ---------------------------------------------------------------------------

def compute_observer_local_prior(
    wind: WindField,
    buildings: List[Building],
    vcfg: VehicleConfig,
    pmcfg: PriorMismatchConfig,
    p: np.ndarray,
    z_des: float,
    t: float,
    include_building: bool = True,
    include_shear_alt_error: bool = True,
) -> np.ndarray:
    """
    Observer local disturbance prior. Never includes turbulence.

    Exact prior (mismatch=False):
      d_local_prior = -(C_dp @ (shear_grad*(z-z_des) + w_bld_true(p,t)))
      Matches d_p_local_true exactly.

    Mismatched prior (mismatch=True):
      shear_grad_prior = scale * shear_grad_true + bias
      w_bld_prior: mismatched building geometry/gains applied
    """
    wc = wind.cfg
    comps = np.zeros(3)

    if include_shear_alt_error:
        if not pmcfg.enable_prior_mismatch:
            comps += wind.shear_wind(float(p[2]), t) - wind.shear_wind(z_des, t)
        else:
            shear_grad_bias  = np.asarray(pmcfg.prior_shear_gradient_bias, dtype=float)
            shear_grad_prior = pmcfg.prior_shear_gradient_scale * wc.shear_grad + shear_grad_bias
            # z_ref cancels: shear_prior(z) - shear_prior(z_des) = grad*(z-z_des)
            comps += shear_grad_prior * (float(p[2]) - z_des)

    if include_building:
        if not pmcfg.enable_prior_mismatch:
            comps += wind.building_flow(p, t)
        else:
            for b in buildings:
                comps += _building_flow_prior_single(p, b, wc, pmcfg)

    return -(vcfg.cd_p @ comps)
