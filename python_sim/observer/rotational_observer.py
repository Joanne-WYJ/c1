"""
Rotational disturbance observer – per-agent first-order filter.

Estimates d_w (rotational disturbance torque in body frame).

Update law:
  dot(hat_rot_i) = omega_rot * (d_rot_meas_i - hat_rot_i)
"""
from __future__ import annotations

import numpy as np
from typing import List


class RotationalObserver:
    def __init__(self, n: int, omega: float):
        self.n = n
        self.omega = omega
        self.hat = [np.zeros(3) for _ in range(n)]

    def update(self, dt: float, d_rot_meas: List[np.ndarray]) -> List[np.ndarray]:
        for i in range(self.n):
            dot_i = self.omega * (d_rot_meas[i] - self.hat[i])
            self.hat[i] = self.hat[i] + dt * dot_i
        return list(self.hat)
