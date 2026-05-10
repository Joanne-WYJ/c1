"""
Mission phase manager.

Phase 1: takeoff_climb  – t in [0,       takeoff_end)
Phase 2: overflight     – t in [takeoff_end, overflight_end)
Phase 3: formation      – t in [overflight_end, duration]

The manager provides the current phase label and normalised progress s in [0,1].
"""
from __future__ import annotations

from python_sim.config import MissionConfig


PHASE_TAKEOFF   = "takeoff_climb"
PHASE_OVERFLIGHT = "overflight"
PHASE_FORMATION  = "formation"


def get_phase(mcfg: MissionConfig, t: float) -> tuple[str, float]:
    """Return (phase_name, normalised_progress_s)."""
    t1 = mcfg.takeoff_end
    t2 = mcfg.overflight_end
    t3 = mcfg.duration

    if t <= t1:
        s = max(0.0, min(1.0, t / max(t1, 1e-6)))
        return PHASE_TAKEOFF, s
    elif t <= t2:
        s = max(0.0, min(1.0, (t - t1) / max(t2 - t1, 1e-6)))
        return PHASE_OVERFLIGHT, s
    else:
        s = max(0.0, min(1.0, (t - t2) / max(t3 - t2, 1e-6)))
        return PHASE_FORMATION, s


PHASE_INT = {PHASE_TAKEOFF: 1, PHASE_OVERFLIGHT: 2, PHASE_FORMATION: 3}
