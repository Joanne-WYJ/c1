"""
Composite low-altitude wind field model.

Components:
  1. mean_wind(t)             – slowly time-varying mean wind vector (m/s)
  2. shear_wind(z, t)         – vertical wind shear (power-law approx, linear) (m/s)
  3. turbulence_wind(p, t)    – Dryden-like random turbulence (m/s)
  4. building_flow(p, t)      – building-induced local flow: wake + swirl + updraft (m/s)

Total wind:  w(p,t) = mean + shear + turbulence + building_flow
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from typing import List

from python_sim.config import WindConfig
from python_sim.environment.buildings import Building


@dataclass
class _TurbState:
    coeffs: np.ndarray   # (M, 3) amplitude coefficients
    phases: np.ndarray   # (M, 3) random phase offsets
    omegas: np.ndarray   # (M, 3) temporal frequencies
    kx: np.ndarray       # (M,)   spatial wavenumber x
    ky: np.ndarray       # (M,)   spatial wavenumber y


class WindField:
    """Evaluates all wind components at arbitrary (p, t)."""

    def __init__(self, cfg: WindConfig, buildings: List[Building], seed: int):
        self.cfg = cfg
        self.buildings = buildings
        rng = np.random.default_rng(seed)
        M = cfg.turbulence_modes
        self._turb = _TurbState(
            coeffs=rng.normal(scale=0.7, size=(M, 3)),
            phases=rng.uniform(0.0, 2 * np.pi, size=(M, 3)),
            omegas=rng.uniform(0.5, 2.0, size=(M, 3)),
            kx=rng.uniform(0.04, 0.18, size=M),
            ky=rng.uniform(0.04, 0.20, size=M),
        )

    # ------------------------------------------------------------------
    # Individual components
    # ------------------------------------------------------------------

    def mean_wind(self, t: float) -> np.ndarray:
        c = self.cfg
        phase = np.array([0.0, 0.7, 1.1])
        return c.mean_base + c.mean_slow_amp * np.sin(c.mean_freq * t + phase)

    def shear_wind(self, z: float, t: float) -> np.ndarray:
        c = self.cfg
        return c.shear_ref + c.shear_grad * (z - c.z_ref)

    def turbulence_wind(self, p: np.ndarray, t: float) -> np.ndarray:
        s = self._turb
        M = len(s.kx)
        val = np.zeros(3)
        altitude_decay = np.exp(-self.cfg.turbulence_decay * max(float(p[2]), 0.0) / 30.0)
        for k in range(M):
            spatial = s.kx[k] * p[0] + s.ky[k] * p[1]
            val += s.coeffs[k] * np.sin(spatial + s.omegas[k] * t + s.phases[k])
        return self.cfg.turbulence_amp * altitude_decay * val / max(M, 1)

    def _building_flow_single(self, p: np.ndarray, b: Building) -> np.ndarray:
        """Building-induced flow: wake deceleration + swirl + updraft/downdraft."""
        dx = float(p[0]) - float(b.center[0])
        dy = float(p[1]) - float(b.center[1])
        z  = float(p[2])
        c = self.cfg

        half_x = 0.5 * b.length
        half_y = 0.5 * b.width
        sigma_h = 0.7 * max(b.length, b.width)
        sigma_z = max(2.0, 0.35 * b.height)

        # Downstream wake centred behind the building
        wake_cx = float(b.center[0]) + half_x + c.building_wake_length_scale * b.length
        wake_x  = float(p[0]) - wake_cx
        wake = (np.exp(-(wake_x**2) / (2.0 * (2.2 * b.length)**2))
                * np.exp(-(dy**2) / (2.0 * sigma_h**2)))

        # Roof-level perturbation (updraft above roof edge)
        roof = np.exp(-((z - (b.height + 1.5))**2) / (2.0 * sigma_z**2))

        # Side swirl (shear around building walls)
        side = (np.exp(-((abs(dx) - half_x)**2) / (2.0 * sigma_h**2))
                * np.exp(-(dy**2) / (2.0 * (0.8 * sigma_h)**2)))

        updraft = c.building_vertical_gain * roof * wake
        decel   = -c.building_gain * wake * np.array([1.0, 0.0, 0.0])
        swirl   = c.building_swirl_gain * side * np.array(
            [-0.15 * dy / max(sigma_h, 1e-6), np.sign(dx + 1e-12) * 0.8, 0.0]
        )
        vertical = np.array([0.0, 0.0, updraft])
        return decel + swirl + vertical

    def building_flow(self, p: np.ndarray, t: float) -> np.ndarray:
        total = np.zeros(3)
        for b in self.buildings:
            total += self._building_flow_single(p, b)
        return total

    # ------------------------------------------------------------------
    # Aggregate queries
    # ------------------------------------------------------------------

    def wind_at(self, p: np.ndarray, t: float) -> np.ndarray:
        """Total wind vector at position p, time t."""
        return (self.mean_wind(t)
                + self.shear_wind(float(p[2]), t)
                + self.turbulence_wind(p, t)
                + self.building_flow(p, t))

    def components_at(self, p: np.ndarray, t: float) -> dict:
        mean  = self.mean_wind(t)
        shear = self.shear_wind(float(p[2]), t)
        turb  = self.turbulence_wind(p, t)
        bld   = self.building_flow(p, t)
        return {
            "mean": mean,
            "shear": shear,
            "turbulence": turb,
            "building": bld,
            "total": mean + shear + turb + bld,
        }
