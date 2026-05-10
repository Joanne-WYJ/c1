"""
Central configuration for the UAV overflight simulation.

Disturbance decomposition convention (must match environment/disturbance_truth.py):
  d_p_common  = -C_dp @ (w_mean(t) + w_shear(z_des, t))
                  -- aerodynamic force from wind shared by all agents at desired altitude
  d_p_local   = -C_dp @ (w_shear(z, t) - w_shear(z_des, t) + w_bld(p, t))
                  -- position-specific force: shear altitude-error + building-induced flow
  d_p_turb    = -C_dp @ w_turb(p, t)
                  -- turbulence-induced force (spatially decorrelated)
  d_p_total   = d_p_common + d_p_local + d_p_turb
  d_w         = -C_dw @ (R^T @ w_total(p,t))
                  -- rotational disturbance from wind in body frame
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Prior mismatch config (separates observer prior from truth model)
# ---------------------------------------------------------------------------

@dataclass
class PriorMismatchConfig:
    """
    Parameters that introduce deliberate error between the observer's prior
    model and the truth wind/building model.

    When enable_prior_mismatch=False (default) and all scale=1 / bias=0,
    the observer prior equals the truth model exactly (ideal case).
    When enable_prior_mismatch=True, the observer uses an imperfect prior,
    enabling robustness and ablation experiments.

    Common-prior mismatch:
      w_mean_prior(t)  = prior_mean_wind_scale  * w_mean_true(t)  + prior_mean_wind_bias
      shear_ref_prior  = prior_shear_ref_scale   * shear_ref_true  + prior_shear_ref_bias
      shear_grad_prior = prior_shear_grad_scale  * shear_grad_true + prior_shear_grad_bias
      z_ref_prior      = z_ref_true + prior_z_ref_bias

    Local/building-prior mismatch:
      building_flow_prior scale/position/geometry applied component-wise.
    """
    enable_prior_mismatch: bool = False
    # ── Common prior mismatch ──────────────────────────────────────────────
    prior_mean_wind_scale: float = 1.0
    prior_mean_wind_bias: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    prior_shear_ref_scale: float = 1.0
    prior_shear_ref_bias: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    prior_shear_gradient_scale: float = 1.0
    prior_shear_gradient_bias: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    prior_z_ref_bias: float = 0.0
    # ── Local/building prior mismatch ─────────────────────────────────────
    prior_building_flow_scale: float = 1.0       # overall decel scale
    prior_building_position_bias: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    prior_building_height_scale: float = 1.0
    prior_building_radius_scale: float = 1.0
    prior_building_swirl_scale: float = 1.0
    prior_building_updraft_scale: float = 1.0


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------

@dataclass
class VehicleConfig:
    n_agents: int = 5
    mass: float = 1.6          # kg
    inertia: np.ndarray = field(default_factory=lambda: np.diag([0.03, 0.03, 0.05]).astype(float))
    gravity: float = 9.81      # m/s^2
    thrust_min: float = 0.0
    thrust_max: float = 32.0   # N
    torque_max: float = 2.0    # N·m per axis
    # aerodynamic drag coefficient matrices (body-frame translational and rotational)
    cd_p: np.ndarray = field(default_factory=lambda: np.diag([0.65, 0.65, 0.55]).astype(float))
    cd_w: np.ndarray = field(default_factory=lambda: np.diag([0.08, 0.08, 0.05]).astype(float))


@dataclass
class ControlConfig:
    kp_pos: float = 2.0       # position error proportional gain
    kd_vel: float = 2.8       # velocity error derivative gain
    k_form: float = 0.7       # inter-agent formation consensus gain
    kR: float = 6.0           # SO(3) attitude error gain
    kOmega: float = 2.2       # angular velocity error gain
    yaw_des: float = 0.0      # desired yaw (rad) - fixed heading


@dataclass
class ObserverConfig:
    """Hierarchical disturbance observer parameters.

    Layer 1 (common): model-aided consensus observer.
      Mode "model_aided": uses wind model prior + bias correction.
      Mode "legacy_lp": legacy LP prefilter + consensus (original).

    Layer 2 (local): model-aided per-agent filter.
      Mode "model_aided_residual": uses local wind model prior + residual filter.
      Mode "legacy_filter": legacy two-stage LP filter (original).

    Layer 3 (turb): dynamic first-order filter on remaining residual.
    Rotational: independent first-order filter per agent.
    """
    # ── Layer 1: Common observer ──────────────────────────────────────────
    common_observer_mode: str = "model_aided"  # "model_aided" | "legacy_lp"
    alpha_common: float = 2.5      # legacy: tracking rate toward d_meas (1/s)
    beta_consensus: float = 1.2    # consensus coupling gain (shared by both modes)
    # model-aided mode parameters:
    omega_common_bias_lp: float = 0.50  # LP bandwidth for fleet-mean bias (rad/s) [sweep best]
    alpha_common_bias: float = 0.8      # agent bias convergence toward fleet LP (1/s) [sweep best]
    enable_model_aided_common: bool = True
    # legacy mode LP prefilter (used when mode == "legacy_lp"):
    omega_common_lp: float = 0.08       # LP prefilter cutoff (rad/s)

    # ── Layer 2: Local observer ───────────────────────────────────────────
    local_observer_mode: str = "model_aided_residual"  # "model_aided_residual" | "legacy_filter"
    local_residual_mode: str = "lp_residual"  # "off" | "slow_bias" | "lp_residual"
    omega_local_residual: float = 0.6   # residual correction filter bandwidth (rad/s) [sweep best]
    omega_local_bias: float = 0.2       # bias filter bandwidth for "slow_bias" mode (rad/s)
    local_prior_include_building: bool = True       # include building flow in model prior
    local_prior_include_shear_alt_error: bool = True  # include shear altitude error in prior
    # local_prior_include_turbulence: intentionally omitted — turbulence is never used as prior
    enable_model_aided_local: bool = True  # if False, local prior = zeros
    # legacy mode parameters:
    omega_local: float = 4.0       # legacy single-bandwidth filter (rad/s)
    omega_local_in: float = 1.0    # legacy two-stage input bandwidth (rad/s)
    omega_local_out: float = 0.5   # legacy two-stage output bandwidth (rad/s)

    # ── Layer 3: Turbulence observer ─────────────────────────────────────
    omega_turb: float = 8.0        # turbulence observer bandwidth (rad/s)
    omega_turb_hat: float = 6.0    # hat_turb 1st-order filter bandwidth (rad/s)
                                   # NOT an algebraic residual - proper dynamic state

    # ── Rotational observer ───────────────────────────────────────────────
    omega_rot: float = 12.0        # rotational disturbance filter bandwidth (rad/s)

    # ── Measurement noise ─────────────────────────────────────────────────
    meas_noise_std: float = 0.05   # additive Gaussian measurement noise std (N)


@dataclass
class WindConfig:
    # Mean wind
    mean_base: np.ndarray = field(default_factory=lambda: np.array([2.8, 0.5, 0.0]))
    mean_slow_amp: np.ndarray = field(default_factory=lambda: np.array([0.6, 0.3, 0.0]))
    mean_freq: float = 0.06                # slow variation frequency (rad/s)
    # Vertical wind shear (power-law approximated as linear)
    z_ref: float = 15.0                    # reference altitude (m)
    shear_ref: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.2, 0.0]))
    shear_grad: np.ndarray = field(default_factory=lambda: np.array([0.12, 0.025, 0.0]))
    # Turbulence (Dryden-like random modes)
    turbulence_amp: float = 1.0            # m/s amplitude scale
    turbulence_decay: float = 0.5          # altitude decay factor
    turbulence_modes: int = 5
    # Building-induced flow parameters
    building_gain: float = 2.0             # wake deceleration scale
    building_swirl_gain: float = 0.6       # side swirl scale
    building_vertical_gain: float = 0.8    # updraft/downdraft scale
    building_wake_length_scale: float = 2.0


@dataclass
class MissionConfig:
    dt: float = 0.02               # integration time step (s)
    duration: float = 42.0         # total simulation time (s)
    seed: int = 7
    world_xlim: Tuple[float, float] = (-30.0, 65.0)
    world_ylim: Tuple[float, float] = (-22.0, 22.0)
    world_zlim: Tuple[float, float] = (0.0, 35.0)
    # Phase transition times
    takeoff_end: float = 10.0      # end of Phase 1: takeoff + climb (s)
    overflight_end: float = 26.0   # end of Phase 2: overflight (s)
    safe_height_margin: float = 6.0  # metres above max building height
    # Geometry
    transit_line_spacing: float = 2.0  # lateral spacing in transit formation (m)
    final_radius: float = 6.0          # polygon formation radius (m)
    # Reference waypoints (z of overflight_center set by build_config)
    start_center: np.ndarray = field(default_factory=lambda: np.array([-22.0, 0.0, 0.0]))
    overflight_center: np.ndarray = field(default_factory=lambda: np.array([10.0, 0.0, 22.0]))
    final_center: np.ndarray = field(default_factory=lambda: np.array([45.0, 0.0, 14.0]))
    # Mission success thresholds (data-driven, not hardcoded)
    success_z_takeoff_frac: float = 0.70   # Phase-1 success: mean_z > z_safe * this fraction
    success_overflight_margin: float = 0.0 # Phase-2 success: min_z > h_max + this (m)
    success_pos_rmse_tol: float = 2.0      # Phase-3 success: steady pos RMSE < this (m)
    success_form_rmse_tol: float = 1.5     # Phase-3 success: steady form RMSE < this (m)


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    observer: ObserverConfig = field(default_factory=ObserverConfig)
    wind: WindConfig = field(default_factory=WindConfig)
    mission: MissionConfig = field(default_factory=MissionConfig)
    prior_mismatch: PriorMismatchConfig = field(default_factory=PriorMismatchConfig)
    adjacency: np.ndarray = field(default_factory=lambda: np.zeros((5, 5)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def complete_graph(n: int) -> np.ndarray:
    """Full communication: every agent connected to every other."""
    return np.ones((n, n), dtype=float) - np.eye(n)


def polygon_offsets(n: int, radius: float) -> np.ndarray:
    """Fixed polygon formation offsets centred at origin."""
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    offsets = np.stack([radius * np.cos(angles), radius * np.sin(angles), np.zeros(n)], axis=1)
    offsets -= offsets.mean(axis=0, keepdims=True)
    return offsets


def transit_offsets(n: int, spacing: float) -> np.ndarray:
    """Line formation for transit (overflight) phase."""
    ys = (np.arange(n) - 0.5 * (n - 1)) * spacing
    offsets = np.stack([np.zeros(n), ys, np.zeros(n)], axis=1)
    offsets -= offsets.mean(axis=0, keepdims=True)
    return offsets


def build_config(seed: int = 7, n_agents: int = 5) -> SimConfig:
    """Construct a fully-initialised SimConfig."""
    from python_sim.environment.buildings import build_scene
    cfg = SimConfig()
    cfg.vehicle.n_agents = n_agents
    cfg.mission.seed = seed
    buildings = build_scene()
    h_max = max(b.height for b in buildings)
    z_safe = h_max + cfg.mission.safe_height_margin
    cfg.mission.overflight_center = np.array([10.0, 0.0, z_safe])
    cfg.mission.final_center = np.array([45.0, 0.0, max(z_safe - 8.0, 10.0)])
    cfg.adjacency = complete_graph(n_agents)
    return cfg
