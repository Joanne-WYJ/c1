"""
Formation logic: consensus-based formation error computation.

The formation error for agent i is:
  eps_form_i = sum_{j in N_i} [ (p_i - delta_i) - (p_j - delta_j) ]

where delta_i is the fixed desired offset of agent i within the formation.
This drives the centred positions (p - delta) to consensus (all equal => formation).

In the 'full communication' setting all agents are neighbours.
"""
from __future__ import annotations

import numpy as np
from typing import List

from python_sim.mission.init_sampler import AgentState


def formation_error(
    idx: int,
    states: List[AgentState],
    offsets: np.ndarray,
    adjacency: np.ndarray,
) -> np.ndarray:
    """
    Consensus formation error for agent idx.

    offsets : (n, 3) desired offsets from centroid for each agent.
    adjacency: (n, n) communication graph weight matrix.
    """
    n = len(states)
    eps = np.zeros(3)
    p_i = states[idx].p - offsets[idx]
    for j in range(n):
        if j == idx or adjacency[idx, j] <= 0.0:
            continue
        p_j = states[j].p - offsets[j]
        eps += adjacency[idx, j] * (p_i - p_j)
    return eps


def formation_residuals(
    states: List[AgentState],
    offsets: np.ndarray,
) -> np.ndarray:
    """
    Per-agent deviation from the ideal formation shape (for logging/metrics).
    Returns (n, 3) array of residuals from the centroid-based desired position.
    """
    n = len(states)
    centroid = np.mean([s.p for s in states], axis=0)
    residuals = np.zeros((n, 3))
    for i, s in enumerate(states):
        residuals[i] = (s.p - centroid) - offsets[i]
    return residuals
