"""
Reference trajectory generator for the 3-phase overflight mission.

Phase 1 (takeoff_climb):
  Centre moves from start_center (on ground) to overflight_center (safe height).
  Formation: lateral line spacing (transit).

Phase 2 (overflight):
  Centre moves at safe altitude from overflight_center to a point just past the buildings.
  Formation: lateral line (transit). UAVs keep safe height while crossing building cluster.

Phase 3 (formation):
  Centre moves from end-of-overflight waypoint to final_center.
  Formation: blends from transit line to fixed polygon offsets.

Smooth blending uses a cubic smoothstep: s -> 3s^2 - 2s^3.
"""
from __future__ import annotations

import numpy as np

from python_sim.config import MissionConfig, polygon_offsets, transit_offsets
from python_sim.mission.phase_manager import get_phase, PHASE_TAKEOFF, PHASE_OVERFLIGHT, PHASE_FORMATION


def _smoothstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _blend(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
    return (1.0 - s) * a + s * b


def mission_reference(
    mcfg: MissionConfig,
    n: int,
    t: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Returns:
      center_ref  (3,)      – centroid reference position
      pos_des     (n, 3)    – per-agent desired position
      vel_des     (n, 3)    – per-agent desired velocity (zeros for simplicity)
      acc_des     (n, 3)    – per-agent desired acceleration (zeros)
      phase       str       – current phase name
    """
    phase, s = get_phase(mcfg, t)
    ss = _smoothstep(s)

    # Waypoints
    P_start    = mcfg.start_center.copy()
    P_over     = mcfg.overflight_center.copy()
    P_over_end = np.array([mcfg.final_center[0] - 10.0, 0.0, mcfg.overflight_center[2]])
    P_final    = mcfg.final_center.copy()

    # Transit (line) and final (polygon) offsets
    off_transit = transit_offsets(n, mcfg.transit_line_spacing)
    off_polygon = polygon_offsets(n, mcfg.final_radius)

    if phase == PHASE_TAKEOFF:
        center = _blend(P_start, P_over, ss)
        offsets = off_transit
    elif phase == PHASE_OVERFLIGHT:
        center = _blend(P_over, P_over_end, ss)
        offsets = off_transit
    else:  # PHASE_FORMATION
        center = _blend(P_over_end, P_final, ss)
        # Blend formation shape from line to polygon
        offsets = _blend(off_transit, off_polygon, ss)

    pos_des = center[None, :] + offsets
    vel_des = np.zeros_like(pos_des)
    acc_des = np.zeros_like(pos_des)
    return center, pos_des, vel_des, acc_des, phase
