"""
Observer fusion: coordinates all observer layers and exposes the unified
estimate interface used by the simulator.

Model-aided hierarchical observer (default, Scheme A):
  At each step the fusion layer:
    1. Computes observer priors d_common_prior_i and d_local_prior_i using
       prior_model.py (which may apply PriorMismatchConfig to inject error).
    2. CommonObserver (Layer 1) estimates:
         hat_common_i = d_common_prior_i + bias_i
       where bias_i corrects for prior error via fleet-mean LP + consensus.
    3. LocalObserver (Layer 2) estimates:
         hat_local_i = d_local_prior_i + delta_hat_i
       where delta_hat_i is controlled by local_residual_mode:
         "off"       : delta_hat_i = 0  (pure prior)
         "slow_bias" : slow LP to track quasi-static model error
         "lp_residual": standard bandwidth filter (default)
    4. TurbulenceObserver (Layer 3) filters the remaining residual:
         residual_turb_i = d_meas_i - hat_common_i - hat_local_i
         hat_turb_i  (proper dynamic filter, NOT algebraic identity)
    5. hat_total_i = hat_common_i + hat_local_i + hat_turb_i

Per-agent estimate targets (paper notation):
  hat_common[i]  -- targets d_p_common_true (mean wind + shear at z_des)
  hat_local[i]   -- targets d_p_local_true  (shear error + building flow)
  hat_turb[i]    -- targets d_p_turb_true   (turbulence + residual)
  hat_total[i]   -- targets d_p_total_true  (sum of all)
  hat_rot[i]     -- targets d_w_true        (rotational disturbance)

Prior vs truth separation:
  d_common_model (in ObserverEstimates) = the OBSERVER'S common prior.
  d_local_model  (in ObserverEstimates) = the OBSERVER'S local prior.
  These are computed by prior_model.py and may differ from truth when
  PriorMismatchConfig.enable_prior_mismatch=True.

Measurement model (set by simulator.py):
  d_meas_i    ~= d_p_total_true_i + noise
  d_rot_meas_i ~= d_w_true_i      + noise
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from typing import List, TYPE_CHECKING

from python_sim.config import SimConfig
from python_sim.observer.common_observer import CommonObserver
from python_sim.observer.local_observer import LocalObserver
from python_sim.observer.rotational_observer import RotationalObserver
from python_sim.observer.prior_model import (
    compute_observer_common_prior,
    compute_observer_local_prior,
)

if TYPE_CHECKING:
    from python_sim.environment.disturbance_truth import DisturbanceTruth
    from python_sim.environment.buildings import Building


@dataclass
class ObserverEstimates:
    hat_common: np.ndarray         # (3,) targets d_p_common
    hat_local:  np.ndarray         # (3,) targets d_p_local
    hat_turb:   np.ndarray         # (3,) targets d_p_turb (dynamic filter)
    hat_total:  np.ndarray         # (3,) hat_common + hat_local + hat_turb
    hat_rot:    np.ndarray         # (3,) targets d_w
    # Observer prior and diagnostics (zeros in legacy mode)
    d_common_model:      np.ndarray = field(default_factory=lambda: np.zeros(3))
    hat_common_bias:     np.ndarray = field(default_factory=lambda: np.zeros(3))
    d_local_model:       np.ndarray = field(default_factory=lambda: np.zeros(3))
    hat_local_residual:  np.ndarray = field(default_factory=lambda: np.zeros(3))


class ObserverFusion:
    def __init__(
        self,
        cfg: SimConfig,
        dist_truth: "DisturbanceTruth | None" = None,
        buildings: "List[Building] | None" = None,
    ):
        n  = cfg.vehicle.n_agents
        oc = cfg.observer
        self._ocfg    = oc
        self._vcfg    = cfg.vehicle
        self._pmcfg   = cfg.prior_mismatch
        self._wind    = dist_truth.wind if dist_truth is not None else None
        self._buildings = buildings or []

        self._common = CommonObserver(
            n, oc.alpha_common, oc.beta_consensus, cfg.adjacency,
            mode=oc.common_observer_mode,
            omega_bias_lp=oc.omega_common_bias_lp,
            alpha_bias=oc.alpha_common_bias,
            omega_lp=oc.omega_common_lp,
        )
        self._local = LocalObserver(
            n,
            omega=oc.omega_local,
            omega_in=oc.omega_local_in,
            omega_out=oc.omega_local_out,
            mode=oc.local_observer_mode,
            omega_residual=oc.omega_local_residual,
            residual_mode=oc.local_residual_mode,
            omega_bias=oc.omega_local_bias,
        )
        self._rot    = RotationalObserver(n, oc.omega_rot)
        self._rng    = np.random.default_rng(cfg.mission.seed + 999)
        self._noise_std    = oc.meas_noise_std
        self._omega_turb   = oc.omega_turb_hat
        self._hat_turb = [np.zeros(3) for _ in range(n)]
        self.n = n

    def noisy_measurement(self, d_true: np.ndarray) -> np.ndarray:
        """Add white Gaussian measurement noise to a disturbance true value."""
        return d_true + self._rng.normal(scale=self._noise_std, size=3)

    def update(
        self,
        dt: float,
        d_meas_list: List[np.ndarray],
        d_rot_meas_list: List[np.ndarray],
        positions: List[np.ndarray] | None = None,
        pos_des: List[np.ndarray] | None = None,
        t: float = 0.0,
    ) -> List[ObserverEstimates]:
        n = self.n
        oc = self._ocfg

        # ── Compute observer model priors (may have mismatch) ────────────────
        d_common_model_list: List[np.ndarray] = []
        d_local_model_list:  List[np.ndarray] = []

        if self._wind is not None and positions is not None and pos_des is not None:
            for i in range(n):
                z_des_i = float(pos_des[i][2])
                d_common_model_list.append(
                    compute_observer_common_prior(
                        self._wind, self._vcfg, self._pmcfg, z_des_i, t
                    )
                )
                if oc.enable_model_aided_local:
                    d_local_model_list.append(
                        compute_observer_local_prior(
                            self._wind, self._buildings, self._vcfg, self._pmcfg,
                            positions[i], z_des_i, t,
                            include_building=oc.local_prior_include_building,
                            include_shear_alt_error=oc.local_prior_include_shear_alt_error,
                        )
                    )
                else:
                    d_local_model_list.append(np.zeros(3))
        else:
            d_common_model_list = [np.zeros(3) for _ in range(n)]
            d_local_model_list  = [np.zeros(3) for _ in range(n)]

        # ── Layer 1: Common observer ─────────────────────────────────────────
        # Subtract d_local_model from each residual before computing fleet mean
        # so that r_bar -> mean(d_p_turb) ~= 0 (turb is spatially decorrelated).
        hat_common_list, bias_list = self._common.update(
            dt, d_meas_list, d_common_model_list, d_local_model_list
        )

        # ── Layer 2: Local observer ──────────────────────────────────────────
        hat_local_list, delta_list, prior_list = self._local.update(
            dt, d_meas_list, hat_common_list, d_local_model_list
        )

        # ── Layer 3: Turbulence estimate (proper dynamic filter) ─────────────
        # residual_i = d_meas_i - hat_common_i - hat_local_i
        # hat_turb_dot_i = omega_turb * (residual_i - hat_turb_i)
        for i in range(n):
            residual_i = d_meas_list[i] - hat_common_list[i] - hat_local_list[i]
            turb_dot_i = self._omega_turb * (residual_i - self._hat_turb[i])
            self._hat_turb[i] = self._hat_turb[i] + dt * turb_dot_i

        # ── Rotational observer ──────────────────────────────────────────────
        hat_rot_list = self._rot.update(dt, d_rot_meas_list)

        # ── Assemble results ─────────────────────────────────────────────────
        results: List[ObserverEstimates] = []
        for i in range(n):
            hc = hat_common_list[i]
            hl = hat_local_list[i]
            ht = self._hat_turb[i]
            results.append(ObserverEstimates(
                hat_common          = hc.copy(),
                hat_local           = hl.copy(),
                hat_turb            = ht.copy(),
                hat_total           = (hc + hl + ht).copy(),
                hat_rot             = hat_rot_list[i].copy(),
                d_common_model      = d_common_model_list[i].copy(),
                hat_common_bias     = bias_list[i].copy(),
                d_local_model       = prior_list[i].copy(),
                hat_local_residual  = delta_list[i].copy(),
            ))
        return results
