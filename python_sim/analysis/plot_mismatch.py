"""
Mismatch and ablation visualisation figures.

Figures produced:
  fig1_observer_ablation_bar_rmse.png    -- A0-A7 bar chart (total/common/local/turb)
  fig2_prior_vs_hat_rmse.png             -- prior vs hat RMSE per group
  fig3_local_residual_mode_comparison.png-- lp/slow/off under each mismatch level
  fig4_mismatch_robustness_curve.png     -- robustness vs mismatch level
  fig5_leakage_diagnostics_mismatch.png  -- correlation diagnostics per mismatch level

All figures can be generated from the CSV outputs of:
  ablation_prior_observer.py  -> results/observer_ablation/table_prior_ablation.csv
  sweep_prior_mismatch.py     -> results/observer_mismatch/table_prior_mismatch_sweep.csv
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "font.size":      10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi":     100,
    "axes.grid":      True,
    "grid.alpha":     0.35,
    "grid.linestyle": "--",
})

MISMATCH_ORDER = ["none", "mild", "moderate", "severe"]
RESIDUAL_COLORS = {
    "off":         "#2ca02c",
    "slow_bias":   "#ff7f0e",
    "lp_residual": "#1f77b4",
}


def _save(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 1: Ablation bar chart A0-A7
# ---------------------------------------------------------------------------

def plot_ablation_bar_rmse(
    ablation_csv: Path,
    out_dir: Path,
) -> None:
    if not ablation_csv.exists():
        print(f"  [skip] {ablation_csv} not found")
        return
    df = pd.read_csv(ablation_csv)
    groups = df["group"].tolist()
    x = np.arange(len(groups))
    w = 0.20

    metrics = [
        ("total_rmse",       "Total RMSE",       "#1f77b4"),
        ("common_hat_rmse",  "Common hat RMSE",  "#ff7f0e"),
        ("local_hat_rmse",   "Local hat RMSE",   "#2ca02c"),
        ("turb_rmse",        "Turb RMSE",        "#9467bd"),
    ]

    fig, ax = plt.subplots(figsize=(13, 5))
    for k, (col, label, color) in enumerate(metrics):
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0).values
        ax.bar(x + k * w, vals, w, label=label, color=color, alpha=0.85)

    ax.set_xticks(x + 1.5 * w)
    ax.set_xticklabels([g[:25] for g in groups], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("RMSE (N)")
    ax.set_title("Ablation A0-A7: Disturbance Estimation RMSE\n"
                 "(total / common_hat / local_hat / turb)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    _save(fig, out_dir / "fig1_observer_ablation_bar_rmse.png")
    print(f"  [fig1] -> {out_dir / 'fig1_observer_ablation_bar_rmse.png'}")


# ---------------------------------------------------------------------------
# Fig 2: Prior vs hat RMSE (shows observer improvement)
# ---------------------------------------------------------------------------

def plot_prior_vs_hat_rmse(
    ablation_csv: Path,
    out_dir: Path,
) -> None:
    if not ablation_csv.exists():
        print(f"  [skip] {ablation_csv} not found")
        return
    df = pd.read_csv(ablation_csv)
    groups = df["group"].tolist()
    x = np.arange(len(groups))
    w = 0.18

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    fig.suptitle("Prior vs Hat RMSE: Does the Observer Improve on its Prior?", fontsize=12)

    for ax, (prior_col, hat_col, title) in zip(axes, [
        ("common_prior_rmse", "common_hat_rmse", "Common Disturbance"),
        ("local_prior_rmse",  "local_hat_rmse",  "Local Disturbance"),
    ]):
        prior_vals = pd.to_numeric(df[prior_col], errors="coerce").fillna(0).values
        hat_vals   = pd.to_numeric(df[hat_col],   errors="coerce").fillna(0).values
        ax.bar(x - w/2, prior_vals, w, label="Prior RMSE",  color="#aec7e8", alpha=0.9)
        ax.bar(x + w/2, hat_vals,   w, label="Hat RMSE",    color="#1f77b4", alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([g[:22] for g in groups], rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("RMSE (N)")
        ax.set_title(title)
        ax.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, out_dir / "fig2_prior_vs_hat_rmse.png")
    print(f"  [fig2] -> {out_dir / 'fig2_prior_vs_hat_rmse.png'}")


# ---------------------------------------------------------------------------
# Fig 3: Residual mode comparison across mismatch levels
# ---------------------------------------------------------------------------

def plot_local_residual_mode_comparison(
    mismatch_csv: Path,
    out_dir: Path,
) -> None:
    if not mismatch_csv.exists():
        print(f"  [skip] {mismatch_csv} not found")
        return
    df = pd.read_csv(mismatch_csv)
    levels = [ml for ml in MISMATCH_ORDER if ml in df["prior_mismatch_level"].values]
    modes  = [m for m in ["off", "slow_bias", "lp_residual"]
              if m in df["local_residual_mode"].values]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Local Residual Mode Comparison (per mismatch level)", fontsize=11)

    x = np.arange(len(levels))
    w = 0.25

    for ax, metric, title in zip(axes,
        ["local_hat_rmse", "total_rmse"],
        ["Local hat RMSE (N)", "Total RMSE (N)"]):
        for k, mode in enumerate(modes):
            sub = df[df["local_residual_mode"] == mode]
            vals = []
            for ml in levels:
                row = sub[sub["prior_mismatch_level"] == ml]
                if len(row) > 0:
                    v = float(pd.to_numeric(row[metric], errors="coerce").mean())
                else:
                    v = float("nan")
                vals.append(v)
            offset = (k - len(modes) / 2 + 0.5) * w
            ax.bar(x + offset, vals, w,
                   label=mode, color=RESIDUAL_COLORS.get(mode, "gray"), alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(levels)
        ax.set_xlabel("Mismatch level")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend()

    plt.tight_layout()
    _save(fig, out_dir / "fig3_local_residual_mode_comparison.png")
    print(f"  [fig3] -> {out_dir / 'fig3_local_residual_mode_comparison.png'}")


# ---------------------------------------------------------------------------
# Fig 4: Robustness curve vs mismatch level
# ---------------------------------------------------------------------------

def plot_mismatch_robustness_curve(
    mismatch_csv: Path,
    out_dir: Path,
) -> None:
    if not mismatch_csv.exists():
        print(f"  [skip] {mismatch_csv} not found")
        return
    df = pd.read_csv(mismatch_csv)
    levels = [ml for ml in MISMATCH_ORDER if ml in df["prior_mismatch_level"].values]
    modes  = [m for m in ["off", "slow_bias", "lp_residual"]
              if m in df["local_residual_mode"].values]

    metrics = [
        ("total_rmse",        "Total RMSE (N)"),
        ("common_hat_rmse",   "Common hat RMSE (N)"),
        ("local_hat_rmse",    "Local hat RMSE (N)"),
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 4))
    fig.suptitle("Mismatch Robustness: RMSE vs Model Error Level", fontsize=11)

    for ax, (metric, ylabel) in zip(axes, metrics):
        for mode in modes:
            sub = df[df["local_residual_mode"] == mode]
            vals = []
            for ml in levels:
                row = sub[sub["prior_mismatch_level"] == ml]
                if len(row) > 0:
                    v = float(pd.to_numeric(row[metric], errors="coerce").mean())
                else:
                    v = float("nan")
                vals.append(v)
            ax.plot(range(len(levels)), vals, "o-",
                    color=RESIDUAL_COLORS.get(mode, "gray"),
                    label=f"residual={mode}", lw=1.6, markersize=6)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels)
        ax.set_xlabel("Mismatch level")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, out_dir / "fig4_mismatch_robustness_curve.png")
    print(f"  [fig4] -> {out_dir / 'fig4_mismatch_robustness_curve.png'}")


# ---------------------------------------------------------------------------
# Fig 5: Leakage diagnostics (Pearson correlation) vs mismatch level
# ---------------------------------------------------------------------------

def plot_leakage_diagnostics_mismatch(
    mismatch_csv: Path,
    out_dir: Path,
) -> None:
    if not mismatch_csv.exists():
        print(f"  [skip] {mismatch_csv} not found")
        return
    df = pd.read_csv(mismatch_csv)
    levels = [ml for ml in MISMATCH_ORDER if ml in df["prior_mismatch_level"].values]
    modes  = [m for m in ["off", "slow_bias", "lp_residual"]
              if m in df["local_residual_mode"].values]

    corr_metrics = [
        ("local_corr",  "corr(hat_local, true_local)"),
        ("turb_corr",   "corr(hat_turb, true_turb)"),
        ("common_corr", "corr(hat_common, true_common)"),
    ]

    fig, axes = plt.subplots(1, len(corr_metrics), figsize=(15, 4))
    fig.suptitle("Leakage Diagnostics: Pearson Correlation vs Mismatch Level\n"
                 "(low local_corr + high turb tracking -> turb leaking into local)", fontsize=10)

    for ax, (col, title) in zip(axes, corr_metrics):
        for mode in modes:
            sub = df[df["local_residual_mode"] == mode]
            vals = []
            for ml in levels:
                row = sub[sub["prior_mismatch_level"] == ml]
                if len(row) > 0 and col in row.columns:
                    v = float(pd.to_numeric(row[col], errors="coerce").mean())
                else:
                    v = float("nan")
                vals.append(v)
            ax.plot(range(len(levels)), vals, "o-",
                    color=RESIDUAL_COLORS.get(mode, "gray"),
                    label=f"residual={mode}", lw=1.6, markersize=6)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels)
        ax.set_xlabel("Mismatch level")
        ax.set_ylabel("Pearson correlation")
        ax.set_ylim(-0.1, 1.05)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=8)
        ax.axhline(0, color="gray", lw=0.8, ls="--")

    plt.tight_layout()
    _save(fig, out_dir / "fig5_leakage_diagnostics_mismatch.png")
    print(f"  [fig5] -> {out_dir / 'fig5_leakage_diagnostics_mismatch.png'}")


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def plot_all_mismatch_figures(
    ablation_csv: Path | None = None,
    mismatch_csv: Path | None = None,
    ablation_out: Path | None = None,
    mismatch_out: Path | None = None,
) -> None:
    abl_csv = ablation_csv or Path("results/observer_ablation/table_prior_ablation.csv")
    mis_csv = mismatch_csv or Path("results/observer_mismatch/table_prior_mismatch_sweep.csv")
    abl_fig = ablation_out or Path("results/observer_ablation/figures")
    mis_fig = mismatch_out or Path("results/observer_mismatch/figures")

    abl_fig.mkdir(parents=True, exist_ok=True)
    mis_fig.mkdir(parents=True, exist_ok=True)

    print("[plot_mismatch] Generating ablation figures ...")
    plot_ablation_bar_rmse(abl_csv, abl_fig)
    plot_prior_vs_hat_rmse(abl_csv, abl_fig)

    print("[plot_mismatch] Generating mismatch sweep figures ...")
    plot_local_residual_mode_comparison(mis_csv, mis_fig)
    plot_mismatch_robustness_curve(mis_csv, mis_fig)
    plot_leakage_diagnostics_mismatch(mis_csv, mis_fig)
    print("[plot_mismatch] Done.")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    plot_all_mismatch_figures()
