"""
All figure generation for 4 experiments.
Every function saves PNG at 300 dpi.  Style is paper-ready.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Dict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 side-effect import
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from python_sim.config import SimConfig
from python_sim.environment.buildings import Building, build_scene
from python_sim.environment.wind_field import WindField
from python_sim.simulation.logger import SimLogger
from python_sim.analysis.metrics import compute_summary
from python_sim.mission.phase_manager import PHASE_INT

# ── global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "legend.fontsize":  9,
    "figure.dpi":       100,
    "axes.grid":        True,
    "grid.alpha":       0.3,
})
COLORS  = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
ALPHA_S = 0.35   # shading alpha


def _save(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _phase_spans(log: SimLogger, ax, ymin: float = None, ymax: float = None) -> None:
    """Shade phase regions on a 2-D axis."""
    t = log.time
    pid = log.phase_id
    colors = {1: "#e8f4fd", 2: "#fff9e6", 3: "#e8fde8"}
    labels = {1: "Phase 1\n(Takeoff)", 2: "Phase 2\n(Overflight)", 3: "Phase 3\n(Formation)"}
    for p_id in [1, 2, 3]:
        mask = pid == p_id
        if mask.sum() == 0:
            continue
        t0, t1 = t[mask].min(), t[mask].max()
        ax.axvspan(t0, t1, alpha=ALPHA_S, color=colors[p_id], label=labels[p_id])


def _add_buildings_3d(ax, buildings: List[Building], alpha: float = 0.35) -> None:
    """Draw building cuboids on a 3-D axes."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    for b in buildings:
        xm, xM = b.x_min, b.x_max
        ym, yM = b.y_min, b.y_max
        h = b.height
        verts = [
            [(xm,ym,0),(xM,ym,0),(xM,yM,0),(xm,yM,0)],   # floor
            [(xm,ym,h),(xM,ym,h),(xM,yM,h),(xm,yM,h)],   # roof
            [(xm,ym,0),(xM,ym,0),(xM,ym,h),(xm,ym,h)],   # front
            [(xm,yM,0),(xM,yM,0),(xM,yM,h),(xm,yM,h)],   # back
            [(xm,ym,0),(xm,yM,0),(xm,yM,h),(xm,ym,h)],   # left
            [(xM,ym,0),(xM,yM,0),(xM,yM,h),(xM,ym,h)],   # right
        ]
        poly = Poly3DCollection(verts, alpha=alpha, facecolor="steelblue",
                                edgecolor="navy", linewidth=0.4)
        ax.add_collection3d(poly)


# =============================================================================
# EXPERIMENT 1 - Environment Visualisation
# =============================================================================

def plot_exp1_buildings_3d(buildings: List[Building], out_dir: Path) -> None:
    """Fig 1 - 3-D building scene."""
    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_subplot(111, projection="3d")
    _add_buildings_3d(ax, buildings, alpha=0.45)

    # ground plane
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title("Experiment 1 - Urban Building Scene (3-D View)")
    ax.set_xlim(-30, 60); ax.set_ylim(-22, 22); ax.set_zlim(0, 35)

    # annotate tallest building
    tallest = max(buildings, key=lambda b: b.height)
    ax.text(float(tallest.center[0]), float(tallest.center[1]), tallest.height + 0.5,
            f"h={tallest.height:.0f} m", fontsize=9, color="red")

    # annotate flyway gap
    ax.text(10, 0, 5, "Flyway\ncorridor", fontsize=9, color="darkgreen")

    patch = mpatches.Patch(facecolor="steelblue", edgecolor="navy", alpha=0.45, label="Buildings")
    ax.legend(handles=[patch], loc="upper left")
    _save(fig, out_dir / "fig1_buildings_3d.png")


def plot_exp1_wind_3d(wind: WindField, buildings: List[Building], out_dir: Path,
                      t: float = 5.0) -> None:
    """Fig 2 - 3-D sparse wind vector field."""
    xs = np.linspace(-20, 50, 8)
    ys = np.linspace(-15, 15, 6)
    zs = np.array([5.0, 12.0, 22.0])
    fig = plt.figure(figsize=(11, 7))
    ax  = fig.add_subplot(111, projection="3d")
    _add_buildings_3d(ax, buildings, alpha=0.25)

    scale = 0.8
    for z in zs:
        for x in xs:
            for y in ys:
                p = np.array([x, y, z])
                w = wind.wind_at(p, t)
                ax.quiver(x, y, z, w[0]*scale, w[1]*scale, w[2]*scale,
                          color="#c0392b", linewidth=0.6, alpha=0.75,
                          arrow_length_ratio=0.3)

    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title(f"Experiment 1 - Composite Wind Field (3-D), t = {t:.0f} s")
    ax.set_xlim(-25, 55); ax.set_ylim(-20, 20); ax.set_zlim(0, 30)
    _save(fig, out_dir / "fig2_wind_3d.png")


def plot_exp1_wind_slices(wind: WindField, buildings: List[Building], out_dir: Path,
                          t: float = 5.0) -> None:
    """Fig 3 - 2-D wind vector slices at 3 altitudes."""
    z_slices = [5.0, 15.0, 22.0]
    xs = np.linspace(-20, 50, 18)
    ys = np.linspace(-18, 18, 12)
    XX, YY = np.meshgrid(xs, ys)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Experiment 1 - Wind Field Horizontal Slices at Different Altitudes",
                 fontsize=12, y=1.01)

    for ax, z in zip(axes, z_slices):
        U = np.zeros_like(XX); V = np.zeros_like(XX)
        for i in range(XX.shape[0]):
            for j in range(XX.shape[1]):
                w = wind.wind_at(np.array([XX[i,j], YY[i,j], z]), t)
                U[i,j] = w[0]; V[i,j] = w[1]
        speed = np.sqrt(U**2 + V**2)
        ax.streamplot(xs, ys, U, V, color=speed, cmap="plasma",
                      linewidth=0.8, density=1.3, arrowsize=1.0)
        # draw building footprints
        for b in buildings:
            rect = plt.Rectangle((b.x_min, b.y_min), b.length, b.width,
                                  facecolor="steelblue", edgecolor="navy",
                                  alpha=0.55, zorder=5)
            ax.add_patch(rect)
        ax.set_xlim(-22, 52); ax.set_ylim(-20, 20)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_title(f"z = {z:.0f} m")
        ax.set_aspect("equal")
        plt.colorbar(plt.cm.ScalarMappable(cmap="plasma"), ax=ax,
                     label="Wind speed (m/s)")
    plt.tight_layout()
    _save(fig, out_dir / "fig3_wind_slices.png")


def plot_exp1_building_local_flow(wind: WindField, buildings: List[Building],
                                  out_dir: Path, t: float = 5.0) -> None:
    """Fig 4 - building-induced local flow (zoom around tallest building)."""
    tallest = max(buildings, key=lambda b: b.height)
    cx, cy = float(tallest.center[0]), float(tallest.center[1])
    r  = 18.0
    xs = np.linspace(cx - r, cx + r, 22)
    ys = np.linspace(cy - r, cy + r, 16)
    z  = tallest.height * 0.6    # slightly below roof

    XX, YY = np.meshgrid(xs, ys)
    U = np.zeros_like(XX); V = np.zeros_like(XX); W = np.zeros_like(XX)
    for i in range(XX.shape[0]):
        for j in range(XX.shape[1]):
            p = np.array([XX[i,j], YY[i,j], z])
            bld = wind._building_flow_single(p, tallest)
            U[i,j] = bld[0]; V[i,j] = bld[1]; W[i,j] = bld[2]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Experiment 1 - Building-Induced Local Flow (tallest building, z={z:.1f} m)",
                 fontsize=12)

    # horizontal (x-y plane)
    speed_h = np.sqrt(U**2 + V**2)
    q = axes[0].quiver(XX, YY, U, V, speed_h, cmap="RdYlBu_r", scale=20)
    fig.colorbar(q, ax=axes[0], label="Horizontal speed (m/s)")
    rect = plt.Rectangle((tallest.x_min, tallest.y_min), tallest.length, tallest.width,
                          facecolor="steelblue", edgecolor="navy", alpha=0.6, zorder=5)
    axes[0].add_patch(rect)
    axes[0].set_xlabel("x (m)"); axes[0].set_ylabel("y (m)")
    axes[0].set_title("Horizontal flow (x-y plane)")
    axes[0].set_aspect("equal")

    # vertical component (z) as colour map
    im = axes[1].contourf(XX, YY, W, levels=20, cmap="seismic")
    fig.colorbar(im, ax=axes[1], label="Vertical wind component (m/s)")
    axes[1].quiver(XX[::2,::2], YY[::2,::2], U[::2,::2], V[::2,::2], alpha=0.5, scale=30)
    rect2 = plt.Rectangle((tallest.x_min, tallest.y_min), tallest.length, tallest.width,
                           facecolor="steelblue", edgecolor="navy", alpha=0.6, zorder=5)
    axes[1].add_patch(rect2)
    axes[1].set_xlabel("x (m)"); axes[1].set_ylabel("y (m)")
    axes[1].set_title("Vertical flow component + horizontal arrows")
    axes[1].set_aspect("equal")
    plt.tight_layout()
    _save(fig, out_dir / "fig4_building_local_flow.png")


def run_exp1(cfg: SimConfig, out_dir: Path) -> None:
    buildings = build_scene()
    wind = WindField(cfg.wind, buildings, cfg.mission.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_exp1_buildings_3d(buildings, out_dir)
    plot_exp1_wind_3d(wind, buildings, out_dir)
    plot_exp1_wind_slices(wind, buildings, out_dir)
    plot_exp1_building_local_flow(wind, buildings, out_dir)
    print(f"  [Exp1] 4 figures saved -> {out_dir}")


# =============================================================================
# EXPERIMENT 2 - Disturbance Observer Validation
# =============================================================================

def _dist_true_hat_subplot(ax, t, true_xyz, hat_xyz, label_prefix: str,
                            channel: int, phase_id: np.ndarray) -> None:
    ch = ["x", "y", "z"][channel]
    ax.plot(t, true_xyz[:, channel], color="steelblue", lw=1.4,
            label=f"True {label_prefix}_{ch}")
    ax.plot(t, hat_xyz[:, channel],  color="tomato",    lw=1.2, ls="--",
            label=f"Est.  {label_prefix}_{ch}")
    ax.set_ylabel("N" if "d_p" in label_prefix else "N*m")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)


def _plot_dist_comparison(t, true_arr, hat_arr, name: str, ax_title: str,
                          out_path: Path, agent_idx: int = 0) -> None:
    """True vs estimated for one agent, all 3 channels."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(f"Experiment 2 - {ax_title} (Agent {agent_idx})", fontsize=12)
    for ch in range(3):
        _dist_true_hat_subplot(axes[ch], t,
                               true_arr[:, agent_idx, :],
                               hat_arr[:, agent_idx, :],
                               name, ch, None)
        axes[ch].set_xlabel("Time (s)" if ch == 2 else "")
    plt.tight_layout()
    _save(fig, out_path)


def plot_exp2_all(log: SimLogger, out_dir: Path, agent_idx: int = 0) -> None:
    """All Experiment 2 figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t = log.time
    A = log.A

    # ── Fig 1: d_p_total true vs hat ──────────────────────────────────────────
    _plot_dist_comparison(t, log.d_p_total_true, log.d_p_total_hat,
                          "d_p_total", "Total Translational Disturbance True vs Estimated",
                          out_dir / "fig1_dp_total_true_vs_hat.png", agent_idx)

    # ── Fig 2: d_p_common ──────────────────────────────────────────────────────
    _plot_dist_comparison(t, log.d_p_common_true, log.d_p_common_hat,
                          "d_p_common", "Common Disturbance True vs Estimated",
                          out_dir / "fig2_dp_common_true_vs_hat.png", agent_idx)

    # ── Fig 3: d_p_local ───────────────────────────────────────────────────────
    _plot_dist_comparison(t, log.d_p_local_true, log.d_p_local_hat,
                          "d_p_local", "Local Disturbance True vs Estimated",
                          out_dir / "fig3_dp_local_true_vs_hat.png", agent_idx)

    # ── Fig 4: d_w (rotational) ────────────────────────────────────────────────
    _plot_dist_comparison(t, log.d_w_true, log.d_w_hat,
                          "d_w", "Rotational Disturbance True vs Estimated",
                          out_dir / "fig4_dw_true_vs_hat.png", agent_idx)

    # ── Fig 5: Error norms for selected agent ─────────────────────────────────
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    fig.suptitle(f"Experiment 2 - Disturbance Estimation Error Norms (Agent {agent_idx})",
                 fontsize=12)
    for ax, (err_arr, label, color) in zip(axes, [
        (log.e_p_total,  "||e_p_total||  (N)",    "#1f77b4"),
        (log.e_p_common, "||e_p_common|| (N)",    "#ff7f0e"),
        (log.e_p_local,  "||e_p_local||  (N)",    "#2ca02c"),
        (log.e_w,        "||e_w||        (N*m)",  "#d62728"),
    ]):
        norm = np.linalg.norm(err_arr[:, agent_idx, :], axis=-1)
        ax.plot(t, norm, color=color, lw=1.3, label=label)
        ax.set_ylabel(label.split("(")[1].rstrip(")") if "(" in label else "")
        ax.legend(loc="upper right", fontsize=9)
        _phase_spans(log, ax)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    _save(fig, out_dir / "fig5_error_norms_agent.png")

    # ── Fig 6: Multi-agent mean +- std error curves ────────────────────────────
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    fig.suptitle("Experiment 2 - Multi-Agent Disturbance Estimation Error (mean +- std)",
                 fontsize=12)
    err_pairs = [
        (log.e_p_total,  "||e_p_total||",  "#1f77b4"),
        (log.e_p_common, "||e_p_common||", "#ff7f0e"),
        (log.e_p_local,  "||e_p_local||",  "#2ca02c"),
        (log.e_w,        "||e_w||",        "#d62728"),
    ]
    units = ["N", "N", "N", "N*m"]
    for ax, (err_arr, label, color), unit in zip(axes, err_pairs, units):
        norms = np.linalg.norm(err_arr, axis=-1)   # (N, A)
        mu  = norms.mean(axis=1)
        std = norms.std(axis=1)
        ax.plot(t, mu, color=color, lw=1.4, label=f"{label} mean")
        ax.fill_between(t, mu - std, mu + std, alpha=0.25, color=color, label="+-1σ")
        ax.set_ylabel(f"{label} ({unit})")
        ax.legend(loc="upper right", fontsize=9)
        _phase_spans(log, ax)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    _save(fig, out_dir / "fig6_error_multiagent.png")
    print(f"  [Exp2] 6 figures saved -> {out_dir}")


# =============================================================================
# EXPERIMENT 3 - Mission Simulation
# =============================================================================

def plot_exp3_trajectory_3d(log: SimLogger, buildings: List[Building],
                             cfg: SimConfig, out_dir: Path) -> None:
    """Fig 1 - 3-D trajectories + buildings."""
    fig = plt.figure(figsize=(13, 8))
    ax  = fig.add_subplot(111, projection="3d")
    _add_buildings_3d(ax, buildings, alpha=0.3)

    n = log.A
    for i in range(n):
        traj = log.positions[:, i, :]
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                color=COLORS[i % len(COLORS)], lw=1.4, label=f"UAV {i}")
        ax.scatter(*traj[0],  color=COLORS[i % len(COLORS)], s=60, marker="^", zorder=6)
        ax.scatter(*traj[-1], color=COLORS[i % len(COLORS)], s=60, marker="*", zorder=6)

    # safe height line
    z_safe = cfg.mission.overflight_center[2]
    ax.plot([-30, 60], [0, 0], [z_safe, z_safe], "k--", lw=0.8, alpha=0.4,
            label=f"z_safe={z_safe:.1f} m")

    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title("Experiment 3 - UAV 3-D Trajectories (random takeoff -> overflight -> formation)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(-30, 60); ax.set_ylim(-20, 20); ax.set_zlim(0, 32)
    _save(fig, out_dir / "fig1_trajectory_3d.png")


def plot_exp3_traj_wind_joint(log: SimLogger, wind: WindField,
                               buildings: List[Building], out_dir: Path) -> None:
    """Fig 2 - 2-D top-view trajectory + wind field (combined)."""
    xs = np.linspace(-25, 55, 16)
    ys = np.linspace(-18, 18, 10)
    z_safe = log.positions[:, :, 2].max()
    XX, YY = np.meshgrid(xs, ys)
    U = np.zeros_like(XX); V = np.zeros_like(XX)
    t_mid = log.time[len(log.time)//2]
    for i in range(XX.shape[0]):
        for j in range(XX.shape[1]):
            w = wind.wind_at(np.array([XX[i,j], YY[i,j], z_safe]), t_mid)
            U[i,j] = w[0]; V[i,j] = w[1]

    fig, ax = plt.subplots(figsize=(13, 7))
    speed = np.sqrt(U**2 + V**2)
    ax.streamplot(xs, ys, U, V, color=speed, cmap="Blues", linewidth=0.8,
                  density=1.2, arrowsize=1.2)
    for b in buildings:
        rect = plt.Rectangle((b.x_min, b.y_min), b.length, b.width,
                              facecolor="steelblue", edgecolor="navy",
                              alpha=0.55, zorder=4)
        ax.add_patch(rect)
    n = log.A
    for i in range(n):
        ax.plot(log.positions[:, i, 0], log.positions[:, i, 1],
                color=COLORS[i % len(COLORS)], lw=1.5, label=f"UAV {i}", zorder=5)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"Experiment 3 - Top-View: UAV Trajectories + Wind Field (z≈{z_safe:.0f} m)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(-27, 57); ax.set_ylim(-20, 20)
    plt.colorbar(plt.cm.ScalarMappable(cmap="Blues"), ax=ax, label="Wind speed (m/s)")
    _save(fig, out_dir / "fig2_traj_wind_joint.png")


def _phase_lines(ax, log: SimLogger) -> None:
    """Draw vertical lines at phase transitions."""
    for p_id, color, label in [(1, "#2196F3", "Ph1->2"), (2, "#FF9800", "Ph2->3")]:
        mask = log.phase_id > p_id
        if mask.any():
            t_trans = log.time[np.argmax(mask)]
            ax.axvline(t_trans, color=color, lw=1.2, ls="--", alpha=0.8, label=label)


def plot_exp3_position_error(log: SimLogger, out_dir: Path) -> None:
    """Fig 3 - per-agent position error vs time."""
    fig, ax = plt.subplots(figsize=(11, 5))
    t = log.time
    for i in range(log.A):
        ax.plot(t, log.pos_err_norm[:, i], color=COLORS[i % len(COLORS)],
                lw=1.2, label=f"UAV {i}")
    ax.plot(t, log.pos_err_norm.mean(axis=1), "k-", lw=2.2, label="Mean")
    _phase_spans(log, ax)
    _phase_lines(ax, log)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Position error ||e_p|| (m)")
    ax.set_title("Experiment 3 - Position Tracking Error vs Time")
    ax.legend(loc="upper right", fontsize=9)
    _save(fig, out_dir / "fig3_position_error.png")


def plot_exp3_formation_error(log: SimLogger, out_dir: Path) -> None:
    """Fig 4 - per-agent formation error vs time."""
    fig, ax = plt.subplots(figsize=(11, 5))
    t = log.time
    for i in range(log.A):
        ax.plot(t, log.form_err_norm[:, i], color=COLORS[i % len(COLORS)],
                lw=1.2, label=f"UAV {i}")
    ax.plot(t, log.form_err_norm.mean(axis=1), "k-", lw=2.2, label="Mean")
    _phase_spans(log, ax)
    _phase_lines(ax, log)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Formation error (m)")
    ax.set_title("Experiment 3 - Formation Error vs Time")
    ax.legend(loc="upper right", fontsize=9)
    _save(fig, out_dir / "fig4_formation_error.png")


def plot_exp3_attitude_error(log: SimLogger, out_dir: Path) -> None:
    """Fig 5 - attitude Lyapunov value vs time."""
    fig, ax = plt.subplots(figsize=(11, 5))
    t = log.time
    for i in range(log.A):
        ax.plot(t, log.att_psi[:, i], color=COLORS[i % len(COLORS)],
                lw=1.1, alpha=0.8, label=f"UAV {i}")
    ax.plot(t, log.att_psi.mean(axis=1), "k-", lw=2.2, label="Mean")
    _phase_spans(log, ax)
    _phase_lines(ax, log)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Attitude error psi (Lyapunov)")
    ax.set_title("Experiment 3 - Attitude Error (SO3 Lyapunov) vs Time")
    ax.legend(loc="upper right", fontsize=9)
    _save(fig, out_dir / "fig5_attitude_error.png")


def plot_exp3_control_input(log: SimLogger, out_dir: Path) -> None:
    """Fig 6 - thrust and torque norm vs time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    t = log.time
    for i in range(log.A):
        ax1.plot(t, log.thrust[:, i], color=COLORS[i % len(COLORS)],
                 lw=1.1, alpha=0.8, label=f"UAV {i}")
        ax2.plot(t, log.torque_norm[:, i], color=COLORS[i % len(COLORS)],
                 lw=1.1, alpha=0.8, label=f"UAV {i}")
    _phase_spans(log, ax1)
    _phase_spans(log, ax2)
    _phase_lines(ax1, log)
    _phase_lines(ax2, log)
    ax1.set_ylabel("Thrust T (N)"); ax1.set_title("Experiment 3 - Thrust vs Time")
    ax1.legend(loc="upper right", fontsize=8)
    ax2.set_ylabel("||tau|| (N*m)"); ax2.set_xlabel("Time (s)")
    ax2.set_title("Torque Norm vs Time")
    ax2.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    _save(fig, out_dir / "fig6_control_inputs.png")


def plot_exp3_phase_annotated(log: SimLogger, out_dir: Path) -> None:
    """Fig 7 - phase-labelled summary: pos error + formation error."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    t = log.time
    # row 1: position error
    axes[0].plot(t, log.pos_err_norm.mean(axis=1), "steelblue", lw=2.0)
    axes[0].set_ylabel("||e_p|| mean (m)")
    axes[0].set_title("Experiment 3 - Phase-Annotated Mission Performance")
    # row 2: formation error
    axes[1].plot(t, log.form_err_norm.mean(axis=1), "tomato", lw=2.0)
    axes[1].set_ylabel("Formation error\nmean (m)")
    # row 3: phase id
    axes[2].step(t, log.phase_id, "k-", lw=1.5, where="post")
    axes[2].set_yticks([1, 2, 3])
    axes[2].set_yticklabels(["Phase 1\nTakeoff", "Phase 2\nOverflight", "Phase 3\nFormation"])
    axes[2].set_xlabel("Time (s)"); axes[2].set_ylabel("Phase")
    for ax in axes[:2]:
        _phase_spans(log, ax)
        _phase_lines(ax, log)
        ax.legend([], loc="upper right")
    plt.tight_layout()
    _save(fig, out_dir / "fig7_phase_annotated.png")


def run_exp3_plots(log: SimLogger, cfg: SimConfig, out_dir: Path) -> None:
    buildings = build_scene()
    wind = WindField(cfg.wind, buildings, cfg.mission.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_exp3_trajectory_3d(log, buildings, cfg, out_dir)
    plot_exp3_traj_wind_joint(log, wind, buildings, out_dir)
    plot_exp3_position_error(log, out_dir)
    plot_exp3_formation_error(log, out_dir)
    plot_exp3_attitude_error(log, out_dir)
    plot_exp3_control_input(log, out_dir)
    plot_exp3_phase_annotated(log, out_dir)
    print(f"  [Exp3] 7 figures saved -> {out_dir}")


# =============================================================================
# EXPERIMENT 4 - Multi-Seed Robustness
# =============================================================================

def plot_exp4_boxplots(seed_results: List[Dict], seeds: List[int], out_dir: Path) -> None:
    """Figs 1-4 for Experiment 4."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def _box(data_lists, labels, ylabel, title, fname, colors=None):
        fig, ax = plt.subplots(figsize=(8, 5))
        bp = ax.boxplot(data_lists, patch_artist=True, notch=False,
                        medianprops={"color": "black", "linewidth": 2.0})
        if colors:
            for patch, c in zip(bp["boxes"], colors):
                patch.set_facecolor(c)
                patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(labels)+1))
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel); ax.set_title(title)
        _save(fig, out_dir / fname)

    # Fig 1: steady position RMSE
    pos_vals  = [[r["steady_pos_rmse"]] for r in seed_results]
    _box(pos_vals, [f"Seed {s}" for s in seeds], "RMSE (m)",
         "Experiment 4 - Steady-State Position RMSE per Seed",
         "fig1_boxplot_pos_rmse.png", COLORS[:len(seeds)])

    # Fig 2: steady formation RMSE
    form_vals = [[r["steady_form_rmse"]] for r in seed_results]
    _box(form_vals, [f"Seed {s}" for s in seeds], "RMSE (m)",
         "Experiment 4 - Steady-State Formation RMSE per Seed",
         "fig2_boxplot_form_rmse.png", COLORS[:len(seeds)])

    # Fig 3: disturbance total RMSE
    dist_vals = [[r["dist_total_rmse"]] for r in seed_results]
    _box(dist_vals, [f"Seed {s}" for s in seeds], "RMSE (N)",
         "Experiment 4 - Disturbance Estimation RMSE per Seed",
         "fig3_boxplot_dist_rmse.png", COLORS[:len(seeds)])

    # Fig 4: success rate bar chart
    thr_pos  = 2.0
    thr_form = 1.5
    n_seeds = len(seed_results)
    pos_ok   = [r["steady_pos_rmse"]  < thr_pos  for r in seed_results]
    form_ok  = [r["steady_form_rmse"] < thr_form for r in seed_results]
    both_ok  = [p and f for p, f in zip(pos_ok, form_ok)]
    fig, ax = plt.subplots(figsize=(7, 5))
    rates = [
        sum(pos_ok)  / n_seeds,
        sum(form_ok) / n_seeds,
        sum(both_ok) / n_seeds,
    ]
    bar_labels = [f"Pos<{thr_pos}m", f"Form<{thr_form}m", "Both"]
    bars = ax.bar(bar_labels, [r * 100 for r in rates], color=["#2196F3", "#4CAF50", "#FF9800"],
                  edgecolor="black", linewidth=0.8)
    for bar, r in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{r*100:.0f}%", ha="center", va="bottom", fontsize=12)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Success rate (%)")
    ax.set_title(f"Experiment 4 - Task Success Rate across {n_seeds} Seeds")
    _save(fig, out_dir / "fig4_success_rate.png")

    # Aggregate box across all seeds (pos, form, dist side-by-side)
    fig, ax = plt.subplots(figsize=(10, 5))
    all_pos  = [r["steady_pos_rmse"]  for r in seed_results]
    all_form = [r["steady_form_rmse"] for r in seed_results]
    all_dist = [r["dist_total_rmse"]  for r in seed_results]
    all_drot = [r["dist_rot_rmse"]    for r in seed_results]
    bp = ax.boxplot(
        [all_pos, all_form, all_dist, all_drot],
        labels=["Pos RMSE\n(m)", "Form RMSE\n(m)",
                "Dist Total\nRMSE (N)", "Dist Rot\nRMSE (N*m)"],
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 2},
    )
    colors_box = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
    for patch, c in zip(bp["boxes"], colors_box):
        patch.set_facecolor(c); patch.set_alpha(0.65)
    ax.set_title(f"Experiment 4 - Combined Robustness Statistics ({n_seeds} seeds)")
    ax.set_ylabel("Value")
    _save(fig, out_dir / "fig5_combined_boxplot.png")

    print(f"  [Exp4] 5 figures saved -> {out_dir}")
