"""
Common disturbance observer (Layer 1).

Two modes controlled by `mode` parameter:

"model_aided" (default, Scheme A):
  hat_common_i = d_common_model_i + bias_i

  d_common_model_i  -- wind model prior: -(C_dp @ (w_mean(t) + w_shear(z_des_i, t)))
                        Exact in simulation; in deployment would come from an
                        on-board atmospheric model.

  bias_i            -- slow-varying bias correcting for model error.
  Update law:
    r_i      = d_meas_i - d_common_model_i      (model residual per agent)
    r_bar    = (1/n) * sum_i(r_i)               (fleet-mean residual)
    bias_lp += dt * omega_lp * (r_bar - bias_lp)  (LP filtered fleet bias)
    bias_i  += dt * [-alpha*(bias_i - bias_lp)
                     + beta * sum_j a_ij*(bias_j - bias_i)]  (consensus)

  Warm start at first call: bias_lp = bias_i = r_bar(t=0)
  This removes the cold-start transient from 0 to 2N level.

"legacy_lp" (original behavior):
  LP prefilter per agent + consensus tracking of filtered signal.
  Kept for comparison. See _update_legacy().
"""
from __future__ import annotations

import numpy as np
from typing import List, Tuple


class CommonObserver:
    def __init__(
        self,
        n: int,
        alpha: float,
        beta: float,
        adjacency: np.ndarray,
        mode: str = "model_aided",
        omega_bias_lp: float = 0.35,
        alpha_bias: float = 0.5,
        omega_lp: float = 0.08,   # legacy mode LP cutoff
    ):
        self.n = n
        self.alpha = alpha          # legacy tracking rate
        self.beta = beta            # consensus gain (both modes)
        self.A = adjacency
        self.mode = mode

        # model_aided mode state
        self.omega_bias_lp = omega_bias_lp
        self.alpha_bias = alpha_bias
        self._bias_lp = np.zeros(3)
        self._bias = [np.zeros(3) for _ in range(n)]
        self._initialized = False

        # legacy mode state
        self.omega_lp = omega_lp
        self.hat = [np.zeros(3) for _ in range(n)]  # legacy consensus state
        self._z_lp = [np.zeros(3) for _ in range(n)]  # legacy LP prefilter

    def update(
        self,
        dt: float,
        d_meas: List[np.ndarray],
        d_common_model: List[np.ndarray] | None = None,
        d_local_model: List[np.ndarray] | None = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Returns (hat_common_list, bias_list).
        hat_common_list : estimated common disturbance per agent.
        bias_list       : per-agent bias over model prior (zeros in legacy mode).

        d_local_model: if provided, is subtracted from each agent's residual before
        computing the fleet-mean. This ensures that spatially-uniform local
        disturbances (e.g. building wake in formation zone) do NOT corrupt the
        fleet-average bias:
          r_i = d_meas_i - d_common_model_i - d_local_model_i
          r_bar = mean(r_i) ≈ mean(d_p_turb) ≈ 0  (turb is uncorrelated)
        Without d_local_model: r_bar absorbs mean(d_p_local) as a spurious bias.
        """
        if self.mode == "model_aided" and d_common_model is not None:
            return self._update_model_aided(dt, d_meas, d_common_model, d_local_model)
        else:
            return self._update_legacy(dt, d_meas)

    def _update_model_aided(
        self,
        dt: float,
        d_meas: List[np.ndarray],
        d_common_model: List[np.ndarray],
        d_local_model: List[np.ndarray] | None = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        n = self.n

        def _residuals():
            if d_local_model is not None:
                # Corrected residual: subtract both models so r_bar -> 0
                return [d_meas[i] - d_common_model[i] - d_local_model[i] for i in range(n)]
            else:
                return [d_meas[i] - d_common_model[i] for i in range(n)]

        # Warm start: initialise bias to fleet-mean residual at first call
        if not self._initialized:
            r_bar = np.mean(_residuals(), axis=0)
            self._bias_lp = r_bar.copy()
            for i in range(n):
                self._bias[i] = r_bar.copy()
            self._initialized = True

        # Fleet-mean residual (corrected)
        r_bar = np.mean(_residuals(), axis=0)

        # LP update of fleet-mean bias
        self._bias_lp += dt * self.omega_bias_lp * (r_bar - self._bias_lp)

        # Consensus update of per-agent bias
        dots = []
        for i in range(n):
            consensus = np.zeros(3)
            for j in range(n):
                if j != i and self.A[i, j] > 0:
                    consensus += self.A[i, j] * (self._bias[j] - self._bias[i])
            dot_i = (-self.alpha_bias * (self._bias[i] - self._bias_lp)
                     + self.beta * consensus)
            dots.append(dot_i)
        for i in range(n):
            self._bias[i] += dt * dots[i]

        hat_list  = [(d_common_model[i] + self._bias[i]).copy() for i in range(n)]
        bias_list = [self._bias[i].copy() for i in range(n)]
        return hat_list, bias_list

    def _update_legacy(
        self,
        dt: float,
        d_meas: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Legacy LP-prefilter + consensus (original behavior)."""
        n = self.n
        # Stage A: LP prefilter per agent
        for i in range(n):
            self._z_lp[i] = self._z_lp[i] + dt * self.omega_lp * (d_meas[i] - self._z_lp[i])
        # Stage B: consensus tracking of LP-filtered signal
        dots = []
        for i in range(n):
            consensus = np.zeros(3)
            for j in range(n):
                if j != i and self.A[i, j] > 0:
                    consensus += self.A[i, j] * (self.hat[j] - self.hat[i])
            dot_i = -self.alpha * (self.hat[i] - self._z_lp[i]) + self.beta * consensus
            dots.append(dot_i)
        for i in range(n):
            self.hat[i] = self.hat[i] + dt * dots[i]
        zeros = [np.zeros(3) for _ in range(n)]
        return list(self.hat), zeros
