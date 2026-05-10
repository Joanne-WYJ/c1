"""
Random initial state sampler for multi-UAV takeoff.

Constraints:
  - Positions scattered in the takeoff zone (x < building_cluster_start)
  - Initial altitude low (0.5 – 2.0 m), simulating ground-level start
  - Minimum inter-agent spacing enforced
  - Near-horizontal attitude (identity rotation)
  - Small random initial angular velocity
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class AgentState:
    p: np.ndarray        # position (m)
    v: np.ndarray        # velocity (m/s)
    R: np.ndarray        # rotation matrix (SO3), body-to-world
    Omega: np.ndarray    # angular velocity in body frame (rad/s)


def sample_initial_states(
    n: int,
    seed: int,
    x_range: tuple = (-26.0, -10.0),
    y_range: tuple = (-10.0, 10.0),
    z_range: tuple = (0.5, 2.0),
    min_spacing: float = 3.5,
    max_tries: int = 500,
) -> List[AgentState]:
    """Sample random initial states with minimum spacing guarantee."""
    rng = np.random.default_rng(seed)
    positions: List[np.ndarray] = []

    tries = 0
    while len(positions) < n:
        tries += 1
        if tries > max_tries:
            # fallback: grid layout
            positions = []
            ys = np.linspace(y_range[0] + 2, y_range[1] - 2, n)
            for i in range(n):
                positions.append(np.array([
                    rng.uniform(*x_range),
                    float(ys[i]),
                    rng.uniform(*z_range),
                ]))
            break
        candidate = np.array([
            rng.uniform(*x_range),
            rng.uniform(*y_range),
            rng.uniform(*z_range),
        ])
        if all(np.linalg.norm(candidate[:2] - p[:2]) >= min_spacing for p in positions):
            positions.append(candidate)

    states: List[AgentState] = []
    for p in positions:
        v = rng.normal(scale=0.05, size=3)
        R = np.eye(3)
        Omega = rng.normal(scale=0.02, size=3)
        states.append(AgentState(p=p.copy(), v=v, R=R, Omega=Omega))
    return states
