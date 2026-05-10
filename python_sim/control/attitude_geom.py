"""
SO(3) geometric attitude control and helpers.

References:
  Lee, Leok, McClamroch (2010) - "Geometric tracking control of a quadrotor
  UAV on SE(3)".

Key functions:
  hat(w)                – 3-vector -> skew-symmetric 3×3 matrix
  vee(W)                – skew-symmetric matrix -> 3-vector
  so3_exp(w, dt)        – local SO(3) exponential map
  project_so3(R)        – project approximate rotation to SO(3) via SVD
  desired_R(f_des, psi) – compute R_des from desired force vector + yaw
  attitude_error(R, Rd) – compute e_R (vee of error) and psi (Lyapunov function)
  attitude_torque(...)  – full SO(3) attitude controller output
"""
from __future__ import annotations

import numpy as np


def hat(w: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0,   -w[2],  w[1]],
        [w[2],   0.0,  -w[0]],
        [-w[1],  w[0],  0.0],
    ], dtype=float)


def vee(W: np.ndarray) -> np.ndarray:
    return np.array([W[2, 1], W[0, 2], W[1, 0]], dtype=float)


def so3_exp(w: np.ndarray, dt: float) -> np.ndarray:
    """Rodrigues formula: integrate angular velocity over dt."""
    theta = np.linalg.norm(w) * dt
    if theta < 1e-8:
        return np.eye(3) + hat(w * dt)
    k = w / np.linalg.norm(w)
    K = hat(k)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def project_so3(R: np.ndarray) -> np.ndarray:
    """Project to nearest SO(3) matrix via SVD (handles numerical drift)."""
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1.0
        Rn = U @ Vt
    return Rn


def desired_R(f_des: np.ndarray, yaw_des: float) -> np.ndarray:
    """
    Compute R_des s.t. R_des @ e3 aligns with f_des direction
    and yaw matches yaw_des.
    """
    f_norm = np.linalg.norm(f_des)
    if f_norm < 1e-6:
        return np.eye(3)
    b3 = f_des / f_norm
    b1_c = np.array([np.cos(yaw_des), np.sin(yaw_des), 0.0])
    c = np.cross(b3, b1_c)
    if np.linalg.norm(c) < 1e-8:
        b1_c = np.array([0.0, 1.0, 0.0])
        c = np.cross(b3, b1_c)
    b2 = c / np.linalg.norm(c)
    b1 = np.cross(b2, b3)
    return project_so3(np.column_stack([b1, b2, b3]))


def attitude_error(R: np.ndarray, Rd: np.ndarray) -> tuple[np.ndarray, float]:
    """
    e_R  = 0.5 * vee(Rd^T R - R^T Rd)   (rotation error vector)
    psi  = 0.5 * tr(I - Rd^T R)          (Lyapunov function, 0 = aligned)
    """
    err_mat = 0.5 * (Rd.T @ R - R.T @ Rd)
    eR = vee(err_mat)
    psi = 0.5 * np.trace(np.eye(3) - Rd.T @ R)
    return eR, float(np.clip(psi, 0.0, 2.0))


def attitude_torque(
    R: np.ndarray,
    Omega: np.ndarray,
    Rd: np.ndarray,
    inertia: np.ndarray,
    kR: float,
    kOmega: float,
    torque_max: float,
) -> np.ndarray:
    """
    SO(3) attitude controller:
      tau = -kR * e_R - kOmega * Omega - Omega x J Omega
    (Omega_des assumed zero for slow tracking.)
    """
    eR, _ = attitude_error(R, Rd)
    gyro = np.cross(Omega, inertia @ Omega)
    tau  = -kR * eR - kOmega * Omega - gyro
    return np.clip(tau, -torque_max, torque_max)
