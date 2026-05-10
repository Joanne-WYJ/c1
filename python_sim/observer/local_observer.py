"""
Local disturbance observer (Layer 2).

Two top-level modes (mode parameter):
  "model_aided_residual" (default, Scheme A):
    hat_local_i = d_local_prior_i + delta_hat_i
    where delta_hat_i is controlled by residual_mode (see below).

  "legacy_filter" (original two-stage behavior):
    Two-stage LP filter on (d_meas - hat_common). Kept for comparison.

Within "model_aided_residual", three residual sub-modes (residual_mode):
  "lp_residual" (default):
    r_local_i = d_meas_i - hat_common_i - d_local_prior_i
    delta_dot  = omega_residual * (r_local_i - delta_hat_i)
    Tracks the full residual. Exact prior -> picks up turb; mismatched -> corrects model error.

  "slow_bias":
    r_local_i = d_meas_i - hat_common_i - d_local_prior_i
    lp_r_i   += dt * omega_bias * (r_local_i - lp_r_i)     [slow LP of residual]
    delta_i  += dt * omega_bias * (lp_r_i    - delta_i)     [track LP-filtered residual]
    Estimates quasi-static bias only; turbulence/noise are attenuated.
    Recommended when model mismatch is slow-varying.

  "off":
    delta_hat_i = 0  (always)
    hat_local_i = d_local_prior_i
    Tests the value of the prior alone, without any residual correction.
"""
from __future__ import annotations

import numpy as np
from typing import List, Tuple


class LocalObserver:
    def __init__(
        self,
        n: int,
        omega: float = 4.0,          # legacy single-bandwidth
        omega_in: float = 1.0,       # legacy two-stage input bandwidth
        omega_out: float = 0.5,      # legacy two-stage output bandwidth
        mode: str = "model_aided_residual",
        omega_residual: float = 0.8,
        residual_mode: str = "lp_residual",  # "off" | "slow_bias" | "lp_residual"
        omega_bias: float = 0.2,             # bandwidth for "slow_bias" mode
    ):
        self.n = n
        self.mode = mode
        self.residual_mode = residual_mode

        # model_aided mode state
        self.omega_residual = omega_residual
        self.omega_bias     = omega_bias
        self._delta = [np.zeros(3) for _ in range(n)]
        self._lp_r  = [np.zeros(3) for _ in range(n)]   # slow-bias LP pre-filter state
        self._delta_initialized = False

        # legacy mode state
        self.omega_in  = omega_in
        self.omega_out = omega_out
        self.hat = [np.zeros(3) for _ in range(n)]
        self._r_mid = [np.zeros(3) for _ in range(n)]

    def reset(self) -> None:
        """Reset all internal state (used between ablation runs)."""
        n = self.n
        self._delta = [np.zeros(3) for _ in range(n)]
        self._lp_r  = [np.zeros(3) for _ in range(n)]
        self._delta_initialized = False
        self.hat    = [np.zeros(3) for _ in range(n)]
        self._r_mid = [np.zeros(3) for _ in range(n)]

    def update(
        self,
        dt: float,
        d_meas: List[np.ndarray],
        hat_common: List[np.ndarray],
        d_local_model: List[np.ndarray] | None = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        Returns (hat_local_list, delta_list, prior_list).
        hat_local_list : estimated local disturbance per agent.
        delta_list     : per-agent residual correction (zeros in "off" / legacy mode).
        prior_list     : local model prior used (zeros in legacy mode).
        """
        if self.mode == "model_aided_residual" and d_local_model is not None:
            return self._update_model_aided(dt, d_meas, hat_common, d_local_model)
        else:
            return self._update_legacy(dt, d_meas, hat_common)

    # ------------------------------------------------------------------
    # Model-aided update (dispatches to sub-modes)
    # ------------------------------------------------------------------

    def _update_model_aided(
        self,
        dt: float,
        d_meas: List[np.ndarray],
        hat_common: List[np.ndarray],
        d_local_model: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        if self.residual_mode == "off":
            return self._update_off(d_local_model)
        elif self.residual_mode == "slow_bias":
            return self._update_slow_bias(dt, d_meas, hat_common, d_local_model)
        else:
            return self._update_lp_residual(dt, d_meas, hat_common, d_local_model)

    def _update_off(
        self,
        d_local_model: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """No residual correction: hat_local = d_local_prior exactly."""
        zeros = [np.zeros(3) for _ in range(self.n)]
        hat_list   = [d_local_model[i].copy() for i in range(self.n)]
        prior_list = [d_local_model[i].copy() for i in range(self.n)]
        return hat_list, zeros, prior_list

    def _update_lp_residual(
        self,
        dt: float,
        d_meas: List[np.ndarray],
        hat_common: List[np.ndarray],
        d_local_model: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        LP-filtered residual tracking.
          r_local = d_meas - hat_common - d_local_model
          delta_dot = omega_residual * (r_local - delta)
        """
        n = self.n
        if not self._delta_initialized:
            for i in range(n):
                r = d_meas[i] - hat_common[i] - d_local_model[i]
                self._delta[i] = r.copy()
            self._delta_initialized = True

        for i in range(n):
            r = d_meas[i] - hat_common[i] - d_local_model[i]
            self._delta[i] += dt * self.omega_residual * (r - self._delta[i])

        hat_list   = [(d_local_model[i] + self._delta[i]).copy() for i in range(n)]
        delta_list = [self._delta[i].copy()                       for i in range(n)]
        prior_list = [d_local_model[i].copy()                     for i in range(n)]
        return hat_list, delta_list, prior_list

    def _update_slow_bias(
        self,
        dt: float,
        d_meas: List[np.ndarray],
        hat_common: List[np.ndarray],
        d_local_model: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        Slow bias estimation: double LP to suppress turbulence.
          lp_r  += dt * omega_bias * (r_local - lp_r)   [slow LP of residual]
          delta += dt * omega_bias * (lp_r - delta)       [track LP output]
        With omega_bias << omega_turb, turbulence is attenuated;
        only slow-varying model errors converge into delta.
        """
        n = self.n
        if not self._delta_initialized:
            for i in range(n):
                r = d_meas[i] - hat_common[i] - d_local_model[i]
                self._lp_r[i]  = r.copy()
                self._delta[i] = r.copy()
            self._delta_initialized = True

        for i in range(n):
            r = d_meas[i] - hat_common[i] - d_local_model[i]
            self._lp_r[i]  += dt * self.omega_bias * (r              - self._lp_r[i])
            self._delta[i] += dt * self.omega_bias * (self._lp_r[i]  - self._delta[i])

        hat_list   = [(d_local_model[i] + self._delta[i]).copy() for i in range(n)]
        delta_list = [self._delta[i].copy()                       for i in range(n)]
        prior_list = [d_local_model[i].copy()                     for i in range(n)]
        return hat_list, delta_list, prior_list

    # ------------------------------------------------------------------
    # Legacy update
    # ------------------------------------------------------------------

    def _update_legacy(
        self,
        dt: float,
        d_meas: List[np.ndarray],
        hat_common: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """Legacy two-stage LP filter (original behavior)."""
        n = self.n
        for i in range(n):
            r_local = d_meas[i] - hat_common[i]
            self._r_mid[i] = self._r_mid[i] + dt * self.omega_in  * (r_local        - self._r_mid[i])
            self.hat[i]    = self.hat[i]    + dt * self.omega_out * (self._r_mid[i] - self.hat[i])
        zeros = [np.zeros(3) for _ in range(n)]
        return list(self.hat), zeros, zeros
