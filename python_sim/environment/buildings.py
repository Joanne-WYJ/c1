"""
Building geometry definitions for the urban overflight scene.

Scene layout (top view, x rightward, y upward):
  - Takeoff zone:      x in [-30, -10], scattered starting positions
  - Building cluster:  x in [-5,  30],  6 buildings of varying height
  - Post-building zone: x in [32,  65],  polygon formation forms here

Buildings serve as sources of building-induced local flow; the UAVs
fly *above* them via a safe reference trajectory (not formal CBF avoidance).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from typing import List


@dataclass
class Building:
    """Rectangular building footprint."""
    center: np.ndarray   # (x, y) in metres
    length: float        # x-extent (m)
    width: float         # y-extent (m)
    height: float        # z-height (m)

    @property
    def x_min(self) -> float:
        return float(self.center[0]) - 0.5 * self.length

    @property
    def x_max(self) -> float:
        return float(self.center[0]) + 0.5 * self.length

    @property
    def y_min(self) -> float:
        return float(self.center[1]) - 0.5 * self.width

    @property
    def y_max(self) -> float:
        return float(self.center[1]) + 0.5 * self.width

    def footprint_contains(self, x: float, y: float) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def corners_xy(self) -> np.ndarray:
        """4×2 array of footprint corners (for plotting)."""
        return np.array([
            [self.x_min, self.y_min],
            [self.x_max, self.y_min],
            [self.x_max, self.y_max],
            [self.x_min, self.y_max],
        ])


def build_scene() -> List[Building]:
    """
    6-building urban scene with a high-rise cluster and a lateral flyway gap.

    Heights range from 10 m to 16 m; the tallest building defines z_safe.
    The gap between buildings B3 and B4 (y ≈ 0) provides a lateral channel
    visible in the wind-field slice plots.
    """
    return [
        # Entrance cluster (x ~ -3..5)
        Building(center=np.array([-2.0, -7.0]), length=6.0, width=5.0, height=10.0),
        Building(center=np.array([5.0,  6.0]),  length=7.0, width=6.0, height=12.0),
        # Central high-rise group (x ~ 10..20) — these drive z_safe
        Building(center=np.array([12.0, -2.0]), length=8.0, width=5.0, height=16.0),
        Building(center=np.array([19.0,  8.0]), length=6.0, width=6.0, height=14.0),
        # Exit cluster (x ~ 24..30)
        Building(center=np.array([25.0, -9.0]), length=7.0, width=4.0, height=11.0),
        Building(center=np.array([28.0,  4.0]), length=5.0, width=5.0, height=13.0),
    ]
