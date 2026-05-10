"""
Observer validation plots for model-aided hierarchical observer (Scheme A).

Figures produced:
  fig1_dp_total_true_vs_hat.png          -- total: true vs hat_total
  fig2_dp_common_model_true_vs_hat.png   -- model-defined common: true vs hat_common
  fig3_dp_local_model_true_vs_hat.png    -- model-defined local:  true vs hat_local
  fig4_dp_turb_true_vs_hat.png           -- turbulence: true vs hat_turb
  fig5_dw_true_vs_hat.png                -- rotational: true vs hat_rot
  fig6_observer_decomposition_stack.png  -- stack of all layers for one agent
  fig7_error_norms_agent.png             -- per-component error norms for one agent
  fig8_error_multiagent.png              -- multi-agent mean +- std error curves
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from python_sim.simulation.logger import SimLogger
from python_sim.mission.phase_manager import PHASE_INT

plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "font.size":      11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi":     100,
    "axes.grid":      True,
    "grid.alpha":     0.3,
})
ALPHA_S = 0.30


def _save(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _phase_spans(log: SimLogger, ax) -> None:
    t   = log.time
    pid = log.phase_id
    colors = {1: "#e8f4fd", 2: "#fff9e6", 3: "#e8fde8"}
    labels = {1: "Ph1 Takeoff", 2: "Ph2 Overflight", 3: "Ph3 Formation"}
    for p_id in [1, 2, 3]:
        mask = pid == p_id
        if not mask.any():
            continue
        ax.axvspan(t[mask].min(), t[mask].max(),
                   alpha=ALPHA_S, color=colors[p_id], label=labels[p_id])


def _plot_3ch(log, true_arr, hat_arr, agent_idx, title, label_true, label_hat, units, path):
    """Plot 3 channels (x/y/z) of true vs estimated for one agent."""
    t = log.time
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(title, fontsize=12)
    for ch, ax in enumerate(axes):
        ch_name = ["x", "y", "z"][ch]
        ax.plot(t, true_arr[:, agent_idx, ch], color="steelblue", lw=1.4,
                label=f"True  {ch_name}")
        ax.plot(t, hat_arr[:, agent_idx, ch], color="tomato", lw=1.2, ls="--",
                label=f"Est.  {ch_name}")
        ax.set_ylabel(units)
        ax.legend(fontsize=8, loc="upper right")
        _phase_spans(log, ax)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    _save(fig, path)


def plot_dp_total(log: SimLogger, out_dir: Path, agent_idx: int = 0) -> None:
    _plot_3ch(log, log.d_p_total_true, log.d_p_total_hat, agent_idx,
              f"Total Translational Disturbance: True vs hat_total (Agent {agent_idx})",
              "d_p_total_true", "hat_total", "N",
              out_dir / "fig1_dp_total_true_vs_hat.png")


def plot_dp_common_model(log: SimLogger, out_dir: Path, agent_idx: int = 0) -> None:
    _plot_3ch(log, log.d_p_common_true, log.d_p_common_hat, agent_idx,
              f"Model-Defined Common Disturbance: True vs hat_common (Agent {agent_idx})\n"
              "d_common_model = -C_dp @ (w_mean + w_shear(z_des))",
              "d_p_common_model_true", "hat_common", "N",
              out_dir / "fig2_dp_common_model_true_vs_hat.png")


def plot_dp_local_model(log: SimLogger, out_dir: Path, agent_idx: int = 0) -> None:
    _plot_3ch(log, log.d_p_local_true, log.d_p_local_hat, agent_idx,
              f"Model-Defined Local Disturbance: True vs hat_local (Agent {agent_idx})\n"
              "d_local_model = -C_dp @ (shear_alt_err + w_bld)",
              "d_p_local_model_true", "hat_local", "N",
              out_dir / "fig3_dp_local_model_true_vs_hat.png")


def plot_dp_turb(log: SimLogger, out_dir: Path, agent_idx: int = 0) -> None:
    _plot_3ch(log, log.d_p_turb_true, log.d_p_turb_hat, agent_idx,
              f"Turbulence Disturbance: True vs hat_turb (Agent {agent_idx})",
              "d_p_turb_true", "hat_turb", "N",
              out_dir / "fig4_dp_turb_true_vs_hat.png")


def plot_dw(log: SimLogger, out_dir: Path, agent_idx: int = 0) -> None:
    _plot_3ch(log, log.d_w_true, log.d_w_hat, agent_idx,
              f"Rotational Disturbance: True vs hat_rot (Agent {agent_idx})",
              "d_w_true", "hat_rot", "N*m",
              out_dir / "fig5_dw_true_vs_hat.png")


def plot_observer_decomposition_stack(
    log: SimLogger, out_dir: Path, agent_idx: int = 0
) -> None:
    """
    Stack plot showing all observer layers for one agent (x-channel).
    Rows: true_total, hat_total, hat_common, hat_local, hat_turb.
    """
    t = log.time
    a = agent_idx
    ch = 0   # x-channel

    series = [
        (log.d_p_total_true[:, a, ch],  "d_p_total_true (x)",   "steelblue", "-"),
        (log.d_p_total_hat[:, a, ch],   "hat_total (x)",         "tomato",    "--"),
        (log.d_p_common_hat[:, a, ch],  "hat_common (Layer 1 x)", "#2ca02c",   "-"),
        (log.d_p_local_hat[:, a, ch],   "hat_local  (Layer 2 x)", "#ff7f0e",   "-"),
        (log.d_p_turb_hat[:, a, ch],    "hat_turb   (Layer 3 x)", "#9467bd",   "-"),
    ]

    fig, axes = plt.subplots(len(series), 1, figsize=(11, 12), sharex=True)
    fig.suptitle(
        f"Observer Decomposition Stack (Agent {agent_idx}, x-channel)\n"
        "model-aided hierarchical observer: common + local + turb", fontsize=11
    )
    for ax, (data, label, color, ls) in zip(axes, series):
        ax.plot(t, data, color=color, lw=1.3, ls=ls, label=label)
        ax.set_ylabel("N")
        ax.legend(loc="upper right", fontsize=8)
        _phase_spans(log, ax)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    _save(fig, out_dir / "fig6_observer_decomposition_stack.png")


def plot_error_norms_agent(
    log: SimLogger, out_dir: Path, agent_idx: int = 0
) -> None:
    """Per-component error norm time series for one agent (model-defined)."""
    t = log.time
    a = agent_idx

    err_pairs = [
        (log.e_p_total,  "||e_p_total||   (N)",          "#1f77b4"),
        (log.e_p_common, "||e_common_model|| (N)",        "#ff7f0e"),
        (log.e_p_local,  "||e_local_model||  (N)",        "#2ca02c"),
        (log.e_p_turb,   "||e_turb||         (N)",        "#9467bd"),
        (log.e_w,        "||e_w||            (N*m)",      "#d62728"),
    ]

    fig, axes = plt.subplots(len(err_pairs), 1, figsize=(11, 12), sharex=True)
    fig.suptitle(
        f"Disturbance Estimation Error Norms (Agent {agent_idx})\n"
        "model-defined common/local (Scheme A)", fontsize=11
    )
    for ax, (err_arr, label, color) in zip(axes, err_pairs):
        norm = np.linalg.norm(err_arr[:, a, :], axis=-1)
        ax.plot(t, norm, color=color, lw=1.3, label=label)
        ax.set_ylabel("N" if "N*m" not in label else "N*m")
        ax.legend(loc="upper right", fontsize=8)
        _phase_spans(log, ax)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    _save(fig, out_dir / "fig7_error_norms_agent.png")


def plot_error_multiagent(log: SimLogger, out_dir: Path) -> None:
    """Multi-agent mean +- std error curves (model-defined common/local)."""
    t = log.time
    err_pairs = [
        (log.e_p_total,  "||e_p_total||",          "#1f77b4", "N"),
        (log.e_p_common, "||e_common_model||",      "#ff7f0e", "N"),
        (log.e_p_local,  "||e_local_model||",       "#2ca02c", "N"),
        (log.e_p_turb,   "||e_turb||",              "#9467bd", "N"),
        (log.e_w,        "||e_w||",                 "#d62728", "N*m"),
    ]

    fig, axes = plt.subplots(len(err_pairs), 1, figsize=(11, 13), sharex=True)
    fig.suptitle(
        "Multi-Agent Disturbance Estimation Error (mean +- std)\n"
        "model-defined common/local disturbance (Scheme A)", fontsize=11
    )
    for ax, (err_arr, label, color, unit) in zip(axes, err_pairs):
        norms = np.linalg.norm(err_arr, axis=-1)   # (N, A)
        mu  = norms.mean(axis=1)
        std = norms.std(axis=1)
        ax.plot(t, mu, color=color, lw=1.4, label=f"{label} mean")
        ax.fill_between(t, np.maximum(mu - std, 0), mu + std,
                        alpha=0.25, color=color, label="+/-1sigma")
        ax.set_ylabel(f"{label}\n({unit})")
        ax.legend(loc="upper right", fontsize=8)
        _phase_spans(log, ax)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    _save(fig, out_dir / "fig8_error_multiagent.png")


def plot_all_observer(
    log: SimLogger, out_dir: Path, agent_idx: int = 0
) -> None:
    """Generate all observer validation figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dp_total(log, out_dir, agent_idx)
    plot_dp_common_model(log, out_dir, agent_idx)
    plot_dp_local_model(log, out_dir, agent_idx)
    plot_dp_turb(log, out_dir, agent_idx)
    plot_dw(log, out_dir, agent_idx)
    plot_observer_decomposition_stack(log, out_dir, agent_idx)
    plot_error_norms_agent(log, out_dir, agent_idx)
    plot_error_multiagent(log, out_dir)
    print(f"  [ObserverPlots] 8 figures saved -> {out_dir}")
