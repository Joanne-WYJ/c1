"""
Data logger: pre-allocates numpy arrays and records all required quantities
at each time step, then exports to CSV.

Logged per agent per time step:
  position, velocity, attitude (R flattened), angular_velocity
  thrust, torque_norm
  d_p_total_true/hat/error, d_p_common_true/hat/error
  d_p_local_true/hat/error,  d_p_turb_true/hat/error
  d_w_true/hat/error
  -- model-aided diagnostics --
  d_p_common_model_true  (= d_p_common_true, paper-notation alias)
  d_p_local_model_true   (= d_p_local_true,  paper-notation alias)
  d_p_common_model_hat   (= d_p_common_hat,  model prior used by Layer 1)
  d_p_common_bias_hat    (bias_i: correction on top of model prior)
  d_p_local_model_hat    (= d_p_local_hat,   model prior used by Layer 2)
  d_p_local_prior_hat    (d_local_model_i:   the prior before residual)
  d_p_local_residual_hat (delta_hat_i:       residual correction)
  phase_id (1/2/3)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from typing import List

from python_sim.mission.phase_manager import PHASE_INT


class SimLogger:
    def __init__(self, n_steps: int, n_agents: int):
        N, A = n_steps, n_agents
        self.N = N
        self.A = A

        self.time            = np.zeros(N)
        self.phase_id        = np.zeros(N, dtype=int)
        self.phase_name      = [""] * N

        # States
        self.positions       = np.zeros((N, A, 3))
        self.velocities      = np.zeros((N, A, 3))
        self.rotations       = np.zeros((N, A, 9))
        self.angular_vels    = np.zeros((N, A, 3))

        # Control outputs
        self.thrust          = np.zeros((N, A))
        self.torque          = np.zeros((N, A, 3))
        self.torque_norm     = np.zeros((N, A))

        # Disturbance: translational total
        self.d_p_total_true  = np.zeros((N, A, 3))
        self.d_p_total_hat   = np.zeros((N, A, 3))
        self.e_p_total       = np.zeros((N, A, 3))

        # Disturbance: common (paper-model-defined)
        self.d_p_common_true = np.zeros((N, A, 3))  # = d_p_common_model_true
        self.d_p_common_hat  = np.zeros((N, A, 3))
        self.e_p_common      = np.zeros((N, A, 3))

        # Disturbance: local (paper-model-defined)
        self.d_p_local_true  = np.zeros((N, A, 3))  # = d_p_local_model_true
        self.d_p_local_hat   = np.zeros((N, A, 3))
        self.e_p_local       = np.zeros((N, A, 3))

        # Disturbance: turbulence
        self.d_p_turb_true   = np.zeros((N, A, 3))
        self.d_p_turb_hat    = np.zeros((N, A, 3))
        self.e_p_turb        = np.zeros((N, A, 3))

        # Disturbance: rotational
        self.d_w_true        = np.zeros((N, A, 3))
        self.d_w_hat         = np.zeros((N, A, 3))
        self.e_w             = np.zeros((N, A, 3))

        # Model-aided observer diagnostics
        self.d_p_common_prior_hat   = np.zeros((N, A, 3))  # d_common_model_i (observer prior, before bias)
        self.d_p_common_bias_hat    = np.zeros((N, A, 3))  # bias_i over model prior
        self.d_p_local_prior_hat    = np.zeros((N, A, 3))  # d_local_model_i (prior)
        self.d_p_local_residual_hat = np.zeros((N, A, 3))  # delta_hat_i (correction)

        # Formation and position errors
        self.pos_err_norm    = np.zeros((N, A))
        self.form_err_norm   = np.zeros((N, A))
        self.att_psi         = np.zeros((N, A))

    def record(self, k: int, t: float, phase: str, states, controls, truths, obs_ests,
               pos_des, form_offsets_final):
        from python_sim.control.attitude_geom import attitude_error
        from python_sim.control.formation_logic import formation_residuals

        self.time[k] = t
        self.phase_id[k] = PHASE_INT.get(phase, 0)
        self.phase_name[k] = phase

        centroid = np.mean([s.p for s in states], axis=0)
        form_resids = formation_residuals(states, form_offsets_final)

        for i, (s, ctrl, truth, est) in enumerate(zip(states, controls, truths, obs_ests)):
            self.positions[k, i]    = s.p
            self.velocities[k, i]   = s.v
            self.rotations[k, i]    = s.R.flatten()
            self.angular_vels[k, i] = s.Omega

            self.thrust[k, i]      = ctrl["thrust"]
            self.torque[k, i]      = ctrl["torque"]
            self.torque_norm[k, i] = np.linalg.norm(ctrl["torque"])

            # True disturbances
            self.d_p_total_true[k, i]  = truth["d_p_total"]
            self.d_p_common_true[k, i] = truth["d_p_common"]   # = d_p_common_model_true
            self.d_p_local_true[k, i]  = truth["d_p_local"]    # = d_p_local_model_true
            self.d_p_turb_true[k, i]   = truth["d_p_turb"]
            self.d_w_true[k, i]        = truth["d_w"]

            # Estimated disturbances
            self.d_p_total_hat[k, i]  = est.hat_total
            self.d_p_common_hat[k, i] = est.hat_common
            self.d_p_local_hat[k, i]  = est.hat_local
            self.d_p_turb_hat[k, i]   = est.hat_turb
            self.d_w_hat[k, i]        = est.hat_rot

            # Errors (hat - true)
            self.e_p_total[k, i]  = est.hat_total  - truth["d_p_total"]
            self.e_p_common[k, i] = est.hat_common - truth["d_p_common"]
            self.e_p_local[k, i]  = est.hat_local  - truth["d_p_local"]
            self.e_p_turb[k, i]   = est.hat_turb   - truth["d_p_turb"]
            self.e_w[k, i]        = est.hat_rot     - truth["d_w"]

            # Model-aided diagnostics
            self.d_p_common_prior_hat[k, i]   = est.d_common_model
            self.d_p_common_bias_hat[k, i]    = est.hat_common_bias
            self.d_p_local_prior_hat[k, i]    = est.d_local_model
            self.d_p_local_residual_hat[k, i] = est.hat_local_residual

            # Position and formation errors
            self.pos_err_norm[k, i]  = float(np.linalg.norm(s.p - pos_des[i]))
            self.form_err_norm[k, i] = float(np.linalg.norm(form_resids[i]))

            # Attitude error
            _, psi = attitude_error(s.R, ctrl["R_des"])
            self.att_psi[k, i] = psi

    def export_csv(self, out_dir: Path) -> None:
        """Export one CSV per agent with all logged quantities."""
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(self.A):
            rows = []
            for k in range(self.N):
                rows.append({
                    "t":          self.time[k],
                    "phase_id":   self.phase_id[k],
                    "phase_name": self.phase_name[k],
                    "px": self.positions[k,i,0], "py": self.positions[k,i,1], "pz": self.positions[k,i,2],
                    "vx": self.velocities[k,i,0],"vy": self.velocities[k,i,1],"vz": self.velocities[k,i,2],
                    "Ox": self.angular_vels[k,i,0],"Oy": self.angular_vels[k,i,1],"Oz": self.angular_vels[k,i,2],
                    "thrust": self.thrust[k,i],
                    "torque_x": self.torque[k,i,0],"torque_y": self.torque[k,i,1],"torque_z": self.torque[k,i,2],
                    "torque_norm": self.torque_norm[k,i],
                    # total
                    "d_p_total_true_x": self.d_p_total_true[k,i,0],
                    "d_p_total_true_y": self.d_p_total_true[k,i,1],
                    "d_p_total_true_z": self.d_p_total_true[k,i,2],
                    "d_p_total_hat_x":  self.d_p_total_hat[k,i,0],
                    "d_p_total_hat_y":  self.d_p_total_hat[k,i,1],
                    "d_p_total_hat_z":  self.d_p_total_hat[k,i,2],
                    "e_p_total_x": self.e_p_total[k,i,0],"e_p_total_y": self.e_p_total[k,i,1],"e_p_total_z": self.e_p_total[k,i,2],
                    # common (= common_model)
                    "d_p_common_model_true_x": self.d_p_common_true[k,i,0],
                    "d_p_common_model_true_y": self.d_p_common_true[k,i,1],
                    "d_p_common_model_true_z": self.d_p_common_true[k,i,2],
                    "d_p_common_model_hat_x":  self.d_p_common_hat[k,i,0],
                    "d_p_common_model_hat_y":  self.d_p_common_hat[k,i,1],
                    "d_p_common_model_hat_z":  self.d_p_common_hat[k,i,2],
                    "e_p_common_model_x": self.e_p_common[k,i,0],
                    "e_p_common_model_y": self.e_p_common[k,i,1],
                    "e_p_common_model_z": self.e_p_common[k,i,2],
                    # common prior (observer model before bias correction)
                    "d_p_common_prior_hat_x": self.d_p_common_prior_hat[k,i,0],
                    "d_p_common_prior_hat_y": self.d_p_common_prior_hat[k,i,1],
                    "d_p_common_prior_hat_z": self.d_p_common_prior_hat[k,i,2],
                    "e_p_common_prior_x": self.d_p_common_prior_hat[k,i,0] - self.d_p_common_true[k,i,0],
                    "e_p_common_prior_y": self.d_p_common_prior_hat[k,i,1] - self.d_p_common_true[k,i,1],
                    "e_p_common_prior_z": self.d_p_common_prior_hat[k,i,2] - self.d_p_common_true[k,i,2],
                    # common bias (correction on top of prior)
                    "d_p_common_bias_hat_x": self.d_p_common_bias_hat[k,i,0],
                    "d_p_common_bias_hat_y": self.d_p_common_bias_hat[k,i,1],
                    "d_p_common_bias_hat_z": self.d_p_common_bias_hat[k,i,2],
                    # local (= local_model)
                    "d_p_local_model_true_x": self.d_p_local_true[k,i,0],
                    "d_p_local_model_true_y": self.d_p_local_true[k,i,1],
                    "d_p_local_model_true_z": self.d_p_local_true[k,i,2],
                    "d_p_local_model_hat_x":  self.d_p_local_hat[k,i,0],
                    "d_p_local_model_hat_y":  self.d_p_local_hat[k,i,1],
                    "d_p_local_model_hat_z":  self.d_p_local_hat[k,i,2],
                    "e_p_local_model_x": self.e_p_local[k,i,0],
                    "e_p_local_model_y": self.e_p_local[k,i,1],
                    "e_p_local_model_z": self.e_p_local[k,i,2],
                    # local prior (observer model before residual correction) + error
                    "d_p_local_prior_hat_x": self.d_p_local_prior_hat[k,i,0],
                    "d_p_local_prior_hat_y": self.d_p_local_prior_hat[k,i,1],
                    "d_p_local_prior_hat_z": self.d_p_local_prior_hat[k,i,2],
                    "e_p_local_prior_x": self.d_p_local_prior_hat[k,i,0] - self.d_p_local_true[k,i,0],
                    "e_p_local_prior_y": self.d_p_local_prior_hat[k,i,1] - self.d_p_local_true[k,i,1],
                    "e_p_local_prior_z": self.d_p_local_prior_hat[k,i,2] - self.d_p_local_true[k,i,2],
                    # local residual correction (delta_hat)
                    "d_p_local_residual_hat_x": self.d_p_local_residual_hat[k,i,0],
                    "d_p_local_residual_hat_y": self.d_p_local_residual_hat[k,i,1],
                    "d_p_local_residual_hat_z": self.d_p_local_residual_hat[k,i,2],
                    # turb
                    "d_p_turb_true_x": self.d_p_turb_true[k,i,0],
                    "d_p_turb_true_y": self.d_p_turb_true[k,i,1],
                    "d_p_turb_true_z": self.d_p_turb_true[k,i,2],
                    "d_p_turb_hat_x":  self.d_p_turb_hat[k,i,0],
                    "d_p_turb_hat_y":  self.d_p_turb_hat[k,i,1],
                    "d_p_turb_hat_z":  self.d_p_turb_hat[k,i,2],
                    "e_p_turb_x": self.e_p_turb[k,i,0],"e_p_turb_y": self.e_p_turb[k,i,1],"e_p_turb_z": self.e_p_turb[k,i,2],
                    # rotational
                    "d_w_true_x": self.d_w_true[k,i,0],"d_w_true_y": self.d_w_true[k,i,1],"d_w_true_z": self.d_w_true[k,i,2],
                    "d_w_hat_x":  self.d_w_hat[k,i,0], "d_w_hat_y":  self.d_w_hat[k,i,1], "d_w_hat_z":  self.d_w_hat[k,i,2],
                    "e_w_x": self.e_w[k,i,0],"e_w_y": self.e_w[k,i,1],"e_w_z": self.e_w[k,i,2],
                    "pos_err_norm":  self.pos_err_norm[k,i],
                    "form_err_norm": self.form_err_norm[k,i],
                    "att_psi":       self.att_psi[k,i],
                })
            pd.DataFrame(rows).to_csv(out_dir / f"agent_{i:02d}.csv", index=False)
