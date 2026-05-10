"""
Outer-loop position + formation controller.

Computes the desired force vector f_des for each agent using:
  a_cmd = acc_des - kp*(p - p_des) - kd*(v - v_des) - k_form*eps_form + d_hat/m
  f_des = m * (a_cmd + g*e3)

Then maps f_des -> (thrust, R_des) via attitude geometry.
"""
from __future__ import annotations

import numpy as np
from typing import List

from python_sim.config import VehicleConfig, ControlConfig
from python_sim.control.attitude_geom import desired_R, attitude_torque, attitude_error
from python_sim.mission.init_sampler import AgentState
from python_sim.control.formation_logic import formation_error


def outer_loop_control(
    idx: int,
    states: List[AgentState],
    pos_des: np.ndarray,   # (n, 3)
    vel_des: np.ndarray,   # (n, 3)
    acc_des: np.ndarray,   # (n, 3)
    offsets: np.ndarray,   # (n, 3) formation offsets used for formation error
    d_hat: np.ndarray,     # (3,)   total disturbance estimate for agent idx
    adjacency: np.ndarray,
    vcfg: VehicleConfig,
    ccfg: ControlConfig,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      thrust (float)   – collective thrust (N)
      torque (3,)      – attitude control torque (N·m)
      f_des  (3,)      – desired force vector (for logging)
      R_des  (3,3)     – desired rotation matrix
    """
    s = states[idx]
    e3 = np.array([0.0, 0.0, 1.0])

    # Position and velocity errors
    e_p = s.p - pos_des[idx]
    e_v = s.v - vel_des[idx]

    # Formation consensus error
    eps = formation_error(idx, states, offsets, adjacency)

    # Disturbance compensation (subtract from commanded acceleration)
    dist_comp = d_hat / max(vcfg.mass, 1e-9)

    a_cmd = (acc_des[idx]
             - ccfg.kp_pos  * e_p
             - ccfg.kd_vel  * e_v
             - ccfg.k_form  * eps
             - dist_comp)

    # Desired force
    f_des = vcfg.mass * (a_cmd + vcfg.gravity * e3)

    # Desired attitude from force direction + fixed yaw
    R_des = desired_R(f_des, ccfg.yaw_des)

    # Thrust: projection onto current body z-axis
    body_z = s.R @ e3
    thrust = float(np.clip(np.dot(f_des, body_z), vcfg.thrust_min, vcfg.thrust_max))

    # Attitude torque (SO3 geometric controller)
    torque = attitude_torque(
        s.R, s.Omega, R_des,
        vcfg.inertia, ccfg.kR, ccfg.kOmega, vcfg.torque_max,
    )

    return thrust, torque, f_des, R_des
