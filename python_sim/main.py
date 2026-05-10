"""
Main entry point for the UAV overflight simulation framework.

Usage:
  python python_sim/main.py --mode env
  python python_sim/main.py --mode observer
  python python_sim/main.py --mode mission
  python python_sim/main.py --mode multiseed
  python python_sim/main.py --mode all

  --mode env        Experiment 1: environment & wind visualisation
  --mode observer   Experiment 2: disturbance observer validation
  --mode mission    Experiment 3: full 3-phase mission simulation
  --mode multiseed  Experiment 4: multi-seed robustness analysis
  --mode all        Run all four experiments in sequence

Optional flags:
  --seeds 7 13 42 99 123   seeds for multiseed experiment (>=5 recommended)
  --n-agents 5             number of UAVs (default: 5)
  --results ./results      output root directory
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List

import sys
import os
# Allow running from repo root: python python_sim/main.py
sys.path.insert(0, str(Path(__file__).parent.parent))
# Fix Windows console UTF-8 output
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from python_sim.config import build_config, SimConfig
from python_sim.environment.buildings import build_scene
from python_sim.environment.wind_field import WindField
from python_sim.analysis.plots import (
    run_exp1,
    plot_exp2_all,
    run_exp3_plots,
    plot_exp4_boxplots,
)
from python_sim.analysis.plot_observer import plot_all_observer
from python_sim.analysis.tables import (
    table_exp2_disturbance_error,
    table_exp2_disturbance_error_model_aided,
    table_exp2_observer_leakage,
    table_exp3_environment,
    table_exp3_mission_metrics,
    table_exp4_multiseed,
)
from python_sim.analysis.metrics import compute_summary, compute_mission_success
from python_sim.environment.buildings import build_scene as _build_scene
from python_sim.simulation.simulator import run_simulation


def _banner(title: str) -> None:
    line = "=" * 60
    print(f"\n{line}")
    print(f"  {title}")
    print(f"{line}")


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------

def exp1_environment(cfg: SimConfig, results_root: Path) -> None:
    _banner("Experiment 1 - Environment Visualisation")
    out = results_root / "experiment_1_environment"
    run_exp1(cfg, out)


def exp2_observer(cfg: SimConfig, results_root: Path) -> None:
    _banner("Experiment 2 - Disturbance Observer Validation")
    out_sim  = results_root / "experiment_2_observer"
    out_sim.mkdir(parents=True, exist_ok=True)

    print("  Running simulation for observer validation …")
    t0  = time.time()
    log = run_simulation(cfg, out_sim / "data")
    print(f"  Simulation done in {time.time()-t0:.1f} s  ({log.N} steps × {log.A} agents)")

    log.export_csv(out_sim / "csv")
    # Legacy Exp2 figures (6 figs, backward-compatible naming)
    plot_exp2_all(log, out_sim / "figures", agent_idx=0)
    # Model-aided observer figures (8 figs, new naming)
    plot_all_observer(log, out_sim / "figures_model_aided", agent_idx=0)
    # Tables
    table_exp2_disturbance_error(log, out_sim / "tables")
    table_exp2_disturbance_error_model_aided(log, out_sim / "tables")
    table_exp2_observer_leakage(log, out_sim / "tables")
    print(f"  [Exp2] tables saved -> {out_sim / 'tables'}")


def exp3_mission(cfg: SimConfig, results_root: Path) -> None:
    _banner("Experiment 3 - Full Mission Simulation")
    out_sim = results_root / "experiment_3_mission"
    out_sim.mkdir(parents=True, exist_ok=True)

    print("  Running mission simulation …")
    t0  = time.time()
    log = run_simulation(cfg, out_sim / "data")
    print(f"  Simulation done in {time.time()-t0:.1f} s")

    log.export_csv(out_sim / "csv")
    run_exp3_plots(log, cfg, out_sim / "figures")
    table_exp3_environment(cfg, out_sim / "tables")
    table_exp3_mission_metrics(cfg, log, out_sim / "tables")
    print(f"  [Exp3] tables saved -> {out_sim / 'tables'}")

    m = compute_summary(log)
    print(f"\n  ── Key metrics ──────────────────────────────────")
    print(f"  Steady pos RMSE  : {m['steady_pos_rmse']:.4f} m")
    print(f"  Steady form RMSE : {m['steady_form_rmse']:.4f} m")
    print(f"  Total dist RMSE  : {m['dist_total_rmse']:.4f} N")
    print(f"  Common dist RMSE : {m['dist_common_rmse']:.4f} N")
    print(f"  Local dist RMSE  : {m['dist_local_rmse']:.4f} N")
    print(f"  Peak thrust      : {m['thrust_peak']:.2f} N")
    return log


def exp4_multiseed(cfg: SimConfig, results_root: Path, seeds: List[int]) -> None:
    _banner(f"Experiment 4 - Multi-Seed Robustness ({len(seeds)} seeds)")
    out = results_root / "experiment_4_multiseed"
    out.mkdir(parents=True, exist_ok=True)

    buildings = _build_scene()
    h_max = max(b.height for b in buildings)

    seed_summaries = []
    for seed in seeds:
        print(f"  seed = {seed} ...", end=" ", flush=True)
        cfg_s = build_config(seed=seed, n_agents=cfg.vehicle.n_agents)
        t0    = time.time()
        log   = run_simulation(cfg_s, out / f"seed_{seed:04d}" / "data")
        elapsed = time.time() - t0
        m     = compute_summary(log)
        sc    = compute_mission_success(log, cfg_s.mission, h_max)
        m["seed"]            = seed
        m["overall_success"] = sc["overall_success"]   # data-driven bool
        m["min_z_phase2"]    = sc["min_z_phase2"]
        seed_summaries.append(m)
        ok_str = "OK" if sc["overall_success"] else "FAIL"
        print(f"done ({elapsed:.1f} s) | pos={m['steady_pos_rmse']:.3f} m | form={m['steady_form_rmse']:.3f} m | {ok_str}")

    plot_exp4_boxplots(seed_summaries, seeds, out / "figures")
    table_exp4_multiseed(seed_summaries, out / "tables")
    print(f"  [Exp4] summary -> {out / 'tables'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="UAV overflight + formation simulation - pure Python")
    p.add_argument("--mode", choices=["env", "observer", "mission", "multiseed", "all"],
                   default="all", help="Which experiment to run")
    p.add_argument("--seeds", nargs="+", type=int,
                   default=[7, 13, 42, 99, 123],
                   help="Random seeds for multiseed experiment")
    p.add_argument("--n-agents", type=int, default=5,
                   help="Number of UAVs")
    p.add_argument("--results", type=str, default="results",
                   help="Root directory for output files")
    p.add_argument("--seed", type=int, default=7,
                   help="Primary seed (used for env/observer/mission modes)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    results_root = Path(args.results)
    results_root.mkdir(parents=True, exist_ok=True)

    cfg = build_config(seed=args.seed, n_agents=args.n_agents)

    if args.mode in ("env", "all"):
        exp1_environment(cfg, results_root)

    if args.mode in ("observer", "all"):
        exp2_observer(cfg, results_root)

    if args.mode in ("mission", "all"):
        exp3_mission(cfg, results_root)

    if args.mode in ("multiseed", "all"):
        exp4_multiseed(cfg, results_root, args.seeds)

    print(f"\nAll done. Results in: {results_root.resolve()}")


if __name__ == "__main__":
    main()
