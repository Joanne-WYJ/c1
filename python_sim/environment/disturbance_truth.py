"""
Disturbance truth computation: maps wind field to body-frame force/torque disturbances.

Decomposition (consistent with paper and config.py):

  d_p_common(t)     = -C_dp @ (w_mean(t) + w_shear(z_des, t))
      Force from wind shared by all agents flying at the DESIRED altitude.
      Observer Layer 1 target.

  d_p_local(p, t)   = -C_dp @ (w_shear(z, t) - w_shear(z_des, t) + w_bld(p, t))
      Position-specific force: shear altitude-error + building-induced flow.
      Observer Layer 2 target. Does NOT include turbulence.

  d_p_turb(p, t)    = -C_dp @ w_turb(p, t)
      Turbulence-induced force (spatially decorrelated).
      Observer Layer 3 target.

  d_p_total(p, t)   = d_p_common + d_p_local + d_p_turb + unmodelled_small

  d_w(p, R, t)      = -C_dw @ (R^T @ w_total(p, t))
      Rotational disturbance torque in body frame.

These truth values are available ONLY within the simulation evaluator.
They are NOT passed to the controller unless an oracle flag is set.
The model-aided observer uses common_model() and local_model() which have
the same structure but are evaluated with model parameters, not truth arrays.
"""
from __future__ import annotations

import numpy as np

from python_sim.config import VehicleConfig
from python_sim.environment.wind_field import WindField


class DisturbanceTruth:
    def __init__(self, wind: WindField, vcfg: VehicleConfig):
        self.wind = wind
        self.vcfg = vcfg

    # ------------------------------------------------------------------
    # Model-prior helpers (truth only for evaluation; also used by
    # model-aided observer since wind model = truth model in simulation)
    # ------------------------------------------------------------------

    def common_model(self, z_des: float, t: float) -> np.ndarray:
        """
        Nominal common disturbance model:
          d_common_model = -C_dp @ (w_mean(t) + w_shear(z_des, t))
        Matches d_p_common_true exactly in this simulation (model = truth).
        Truth only for evaluation; used by model-aided observer as prior.
        """
        w = self.wind.mean_wind(t) + self.wind.shear_wind(z_des, t)
        return -(self.vcfg.cd_p @ w)

    def local_model(
        self,
        p: np.ndarray,
        z_des: float,
        t: float,
        include_building: bool = True,
        include_shear_alt_error: bool = True,
    ) -> np.ndarray:
        """
        Nominal local disturbance model:
          d_local_model = -C_dp @ (S_r*(z_actual - z_des) + w_bld(p, t))
        Matches d_p_local_true exactly when both flags are True.
        Truth only for evaluation; used by model-aided observer as local prior.
        Does NOT include turbulence — that is left to hat_turb (Layer 3).
        """
        comps = np.zeros(3)
        if include_shear_alt_error:
            # shear_wind(z, t) - shear_wind(z_des, t) = shear_grad * (z - z_des)
            comps += self.wind.shear_wind(float(p[2]), t) - self.wind.shear_wind(z_des, t)
        if include_building:
            comps += self.wind.building_flow(p, t)
        return -(self.vcfg.cd_p @ comps)

    # ------------------------------------------------------------------
    # Full truth computation (all components)
    # ------------------------------------------------------------------

    def compute(
        self,
        p: np.ndarray,
        R: np.ndarray,
        z_des: float,
        t: float,
    ) -> dict:
        """
        Returns a dict with keys:
          d_p_common      - common disturbance (= common_model exactly)
          d_p_local       - local disturbance (= local_model exactly)
          d_p_turb        - turbulence disturbance
          d_p_total       - sum of all three + small unmodelled residual
          d_w             - rotational disturbance
          wind_components - dict of raw wind components for diagnostics
          d_p_common_model_true - alias for d_p_common (paper notation)
          d_p_local_model_true  - alias for d_p_local  (paper notation)
        """
        cd_p = self.vcfg.cd_p
        cd_w = self.vcfg.cd_w

        comps = self.wind.components_at(p, t)

        # --- Common: mean + shear at desired altitude (shared by all agents) ---
        w_common = self.wind.mean_wind(t) + self.wind.shear_wind(z_des, t)
        d_p_common = -(cd_p @ w_common)

        # --- Local: shear deviation (actual z vs desired z) + building flow ---
        w_shear_actual  = self.wind.shear_wind(float(p[2]), t)
        w_shear_desired = self.wind.shear_wind(z_des, t)
        w_bld = comps["building"]
        d_p_local = -(cd_p @ ((w_shear_actual - w_shear_desired) + w_bld))

        # --- Turbulence ---
        d_p_turb = -(cd_p @ comps["turbulence"])

        # --- Total (sum of all three + small unmodelled residual) ---
        unmodelled = 0.035 * np.array([
            np.sin(0.31 * t + 0.05 * float(p[0])),
            np.cos(0.27 * t + 0.04 * float(p[1])),
            0.4 * np.sin(0.23 * t),
        ])
        d_p_total = d_p_common + d_p_local + d_p_turb + unmodelled

        # --- Rotational: wind in body frame via drag ---
        w_body = R.T @ comps["total"]
        rot_extra = 0.01 * np.array([
            np.sin(0.40 * t),
            np.cos(0.35 * t + 0.4),
            np.sin(0.30 * t + 1.0),
        ])
        d_w = -(cd_w @ w_body) + rot_extra

        return {
            "d_p_common":            d_p_common,
            "d_p_local":             d_p_local,
            "d_p_turb":              d_p_turb,
            "d_p_total":             d_p_total,
            "d_w":                   d_w,
            "wind_components":       comps,
            # Paper-notation aliases (same values; for clarity in logger/metrics)
            "d_p_common_model_true": d_p_common,
            "d_p_local_model_true":  d_p_local,
        }
