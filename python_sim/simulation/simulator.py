"""
Main simulation loop.

Connects all modules:
  environment (wind + disturbance truth)
  mission reference (3-phase trajectory)
  outer-loop controller (position + formation)
  observer (hierarchical disturbance estimation)
  vehicle dynamics (6-DoF integration)
  logger (data recording)

Measurement model for observer:
  At step k=0:  direct noisy sample of true disturbance.
  At step k>0:  finite-difference pseudo-measurement from state history:
    d_meas = m*(v[k]-v[k-1])/dt + m*g*e3 - prev_thrust*(prev_R @ e3)
    d_rot_meas = J*(Omega[k]-Omega[k-1])/dt + Omega x J*Omega - tau
  Uses prev_R (rotation from previous step) to match the thrust direction
  at which the thrust was actually applied.

Model-aided observer: at each step the current positions and desired positions
are passed to ObserverFusion so it can compute wind model priors internally.
ObserverFusion also receives the buildings list for building-flow prior computation.
"""
from __future__ import annotations

from pathlib import Path
from typing import List
import numpy as np

from python_sim.config import SimConfig, polygon_offsets
from python_sim.environment.buildings import build_scene
from python_sim.environment.wind_field import WindField
from python_sim.environment.disturbance_truth import DisturbanceTruth
from python_sim.mission.init_sampler import sample_initial_states, AgentState
from python_sim.mission.reference_generator import mission_reference
from python_sim.control.outer_loop import outer_loop_control
from python_sim.observer.observer_fusion import ObserverFusion
from python_sim.simulation.vehicle_dynamics import dynamics_step
from python_sim.simulation.logger import SimLogger

_E3 = np.array([0.0, 0.0, 1.0])


def run_simulation(cfg: SimConfig, out_dir: Path) -> SimLogger:
    """
    Run the full 3-phase mission simulation.
    Returns the populated SimLogger.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Setup ---
    buildings = build_scene()
    wind      = WindField(cfg.wind, buildings, cfg.mission.seed)
    dist_calc = DisturbanceTruth(wind, cfg.vehicle)
    # Observer receives dist_truth (for wind field access) and buildings list
    # (for local prior computation with optional mismatch)
    observer  = ObserverFusion(cfg, dist_calc, buildings)

    states: List[AgentState] = sample_initial_states(
        cfg.vehicle.n_agents, cfg.mission.seed
    )

    n       = cfg.vehicle.n_agents
    dt      = cfg.mission.dt
    times   = np.arange(0.0, cfg.mission.duration + 1e-12, dt)
    N       = len(times)
    form_final = polygon_offsets(n, cfg.mission.final_radius)

    logger = SimLogger(N, n)

    # Previous step values for finite-difference observer measurement
    prev_v      = np.stack([s.v.copy() for s in states])
    prev_Omega  = np.stack([s.Omega.copy() for s in states])
    prev_R      = np.stack([s.R.copy() for s in states])   # for correct Newton residual
    prev_thrust = np.zeros(n)
    prev_torque = np.zeros((n, 3))

    # Initial observer estimate = noisy true disturbance at t=0
    center0, pos_des0, _, _, _ = mission_reference(cfg.mission, n, 0.0)
    d_meas_init     = []
    d_rot_meas_init = []
    for i, s in enumerate(states):
        truth0 = dist_calc.compute(s.p, s.R, float(pos_des0[i, 2]), 0.0)
        d_meas_init.append(observer.noisy_measurement(truth0["d_p_total"]))
        d_rot_meas_init.append(observer.noisy_measurement(truth0["d_w"]))
    obs_ests = observer.update(
        dt, d_meas_init, d_rot_meas_init,
        positions=[s.p for s in states],
        pos_des=[pos_des0[i] for i in range(n)],
        t=0.0,
    )

    for k, t in enumerate(times):
        center, pos_des, vel_des, acc_des, phase = mission_reference(
            cfg.mission, n, float(t)
        )
        offsets = pos_des - center[None, :]

        # ----- Disturbance truth -----
        truths = []
        for i, s in enumerate(states):
            truths.append(dist_calc.compute(s.p, s.R, float(pos_des[i, 2]), float(t)))

        # ----- Observer measurement (finite-difference from k>0) -----
        if k > 0:
            d_meas     = []
            d_rot_meas = []
            for i, s in enumerate(states):
                # Translational Newton residual: use prev_R to match thrust direction
                dm_i = (cfg.vehicle.mass * (s.v - prev_v[i]) / dt
                        + cfg.vehicle.mass * cfg.vehicle.gravity * _E3
                        - prev_thrust[i] * (prev_R[i] @ _E3))
                # Rotational Euler residual
                JO   = cfg.vehicle.inertia @ s.Omega
                dr_i = (cfg.vehicle.inertia @ (s.Omega - prev_Omega[i]) / dt
                        + np.cross(s.Omega, JO)
                        - prev_torque[i])
                d_meas.append(observer.noisy_measurement(dm_i))
                d_rot_meas.append(observer.noisy_measurement(dr_i))
            obs_ests = observer.update(
                dt, d_meas, d_rot_meas,
                positions=[s.p for s in states],
                pos_des=[pos_des[i] for i in range(n)],
                t=float(t),
            )

        # ----- Control -----
        controls = []
        for i, s in enumerate(states):
            thrust, torque, f_des, R_des = outer_loop_control(
                idx=i,
                states=states,
                pos_des=pos_des,
                vel_des=vel_des,
                acc_des=acc_des,
                offsets=offsets,
                d_hat=obs_ests[i].hat_total,
                adjacency=cfg.adjacency,
                vcfg=cfg.vehicle,
                ccfg=cfg.control,
            )
            controls.append({"thrust": thrust, "torque": torque,
                              "f_des": f_des, "R_des": R_des})

        # ----- Log -----
        logger.record(k, float(t), phase, states, controls, truths, obs_ests,
                      pos_des, form_final)

        # ----- Save previous step for next FD measurement -----
        prev_v     = np.stack([s.v.copy() for s in states])
        prev_Omega = np.stack([s.Omega.copy() for s in states])
        prev_R     = np.stack([s.R.copy() for s in states])
        for i in range(n):
            prev_thrust[i]    = controls[i]["thrust"]
            prev_torque[i]    = controls[i]["torque"]

        # ----- Dynamics step -----
        new_states = []
        for i, s in enumerate(states):
            new_s = dynamics_step(
                state=s,
                thrust=controls[i]["thrust"],
                torque=controls[i]["torque"],
                d_p=truths[i]["d_p_total"],
                d_w=truths[i]["d_w"],
                mass=cfg.vehicle.mass,
                gravity=cfg.vehicle.gravity,
                inertia=cfg.vehicle.inertia,
                dt=dt,
            )
            new_states.append(new_s)
        states = new_states

    return logger
