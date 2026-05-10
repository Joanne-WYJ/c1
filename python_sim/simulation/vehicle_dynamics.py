"""
6-DoF quadrotor rigid-body dynamics (Euler integration).

State: (p, v, R, Omega)
  p     - position in world frame (m)
  v     - velocity in world frame (m/s)
  R     - rotation matrix body->world, R in SO(3)
  Omega - angular velocity in body frame (rad/s)

Equations of motion:
  p_dot   = v
  v_dot   = -g e3 + (T/m) R e3 + d_p/m
  R_dot   = R hat(Omega)
  Omega_dot = J^{-1}(tau - Omega × J Omega + d_w)

where T = thrust (N), tau = torque (N*m), d_p = translational disturbance force (N),
d_w = rotational disturbance torque (N*m).
"""
from __future__ import annotations

import numpy as np

from python_sim.mission.init_sampler import AgentState
from python_sim.control.attitude_geom import so3_exp, project_so3


_E3 = np.array([0.0, 0.0, 1.0])


def dynamics_step(
    state: AgentState,
    thrust: float,
    torque: np.ndarray,
    d_p: np.ndarray,
    d_w: np.ndarray,
    mass: float,
    gravity: float,
    inertia: np.ndarray,
    dt: float,
) -> AgentState:
    """Single Euler integration step."""
    # Translational dynamics (world frame)
    p_dot = state.v
    thrust_force = thrust * (state.R @ _E3)
    v_dot = -gravity * _E3 + thrust_force / mass + d_p / mass

    # Rotational dynamics (body frame)
    JOmega = inertia @ state.Omega
    Omega_dot = np.linalg.solve(inertia, torque - np.cross(state.Omega, JOmega) + d_w)

    # Integrate
    p_new     = state.p + dt * p_dot
    v_new     = state.v + dt * v_dot
    Omega_new = state.Omega + dt * Omega_dot

    # SO(3) exponential for rotation update (preserves structure better than naive Euler)
    R_new = project_so3(state.R @ so3_exp(state.Omega, dt))

    return AgentState(p=p_new, v=v_new, R=R_new, Omega=Omega_new)
