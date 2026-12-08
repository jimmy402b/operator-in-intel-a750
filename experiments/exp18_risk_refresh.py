"""Phase 18 - risk-refresh frequency.

Does the routing mask need to be refreshed every step?  Compares the six
schedules, and reports the refresh cost separately from the exact-render cost
(the explicit question: does risk cost more than the exact rendering it replaces?).
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import RAW, TABLES, RunContext, load_config, plt, save_figure, save_json, write_table
from .v03_common import run_one, summarize

METRICS = ["eval_oracle_psnr", "eval_oracle_mse", "eval_depth_mae_center", "eval_chamfer",
           "ledger_total_exact_evals", "ledger_risk_seconds", "ledger_exact_seconds",
           "ledger_risk_overhead_ratio", "ledger_refreshes", "wall_seconds"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run = RunContext("phase18", cfg, run_id="phase18", seed=int(cfg.get("seed_base", 18000)))
    run.save_config()
    run.log("phase 18 start")

    levels = list(cfg.get("levels", ["medium", "high"]))
    schedules = list(cfg.get("schedules", []))
    grid = [int(i) for i in cfg.get("iterations_grid", [20, 100])]
    seeds_map = {int(k): int(v) for k, v in cfg.get("seeds_by_iterations", {"20": 10, "100": 5}).items()}
    method = str(cfg.get("method", "TopRisk10"))
    n_prims = int(cfg.get("n_primitives", 100))
    res = tuple(cfg.get("resolution", [16, 16]))
    seed_base = int(cfg.get("seed_base", 18000))
    distance = float(cfg.get("camera_distance", 2.0))
    fov = float(cfg.get("fov_deg", 40.0))
    if args.quick:
        levels, schedules, grid = levels[:1], schedules[:2], grid[:1]
        seeds_map = {k: 1 for k in seeds_map}

    rows: list[dict[str, Any]] = []
    traj_rows: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    started = time.time()
    for iterations in grid:
        seeds = seeds_map.get(iterations, 5)
        for level in levels:
            for schedule in schedules:
                for inst in range(seeds):
                    seed = seed_base + inst * 131 + {"low": 0, "medium": 1000, "high": 2000}.get(level, 0)
                    row, traj, ledger = run_one(
                        method, level, seed, n_prims, res, cfg,
                        regime="equal_iteration", iterations=iterations, risk_mode=schedule,
                        eval_every=int(cfg.get("eval_every", 5)), distance=distance, fov=fov,
                        extra={"schedule": schedule, "iterations_target": iterations},
                    )
                    rows.append(row)
                    traj_rows.extend(traj)
                    ledger_rows.extend(ledger)
                run.log(f"{iterations}it {level}/{schedule}: {seeds} seeds ({time.time() - started:.0f}s)")

    write_table(rows, RAW / "phase18_records.parquet")
    if traj_rows:
        write_table(traj_rows, RAW / "phase18_trajectories.parquet")
    if ledger_rows:
        write_table(ledger_rows, RAW / "phase18_ledger.parquet")
    df = pd.DataFrame(rows)
    summary = summarize(df, ["iterations_target", "level", "schedule"], METRICS)
    write_table(summary, TABLES / "phase18_refresh_summary.csv")
    make_figures(df, levels, schedules, grid)
    payload = {
        "n_rows": len(rows),
        "schedules": schedules,
        "iterations": grid,
        "levels": levels,
        "summary": summary.to_dict(orient="records"),
        "elapsed_seconds": time.time() - started,
    }
    save_json(RAW.parent / "logs" / "phase18_summary.json", payload)
    run.finish(payload)
    run.log(f"phase 18 done in {time.time() - started:.1f}s")
    return 0


def make_figures(df: pd.DataFrame, levels: list[str], schedules: list[str], grid: list[int]) -> None:
    if df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    xs = np.arange(len(schedules))
    for iterations in grid:
        sub = df[df["iterations_target"] == iterations]
        psnr = [sub[(sub["schedule"] == s)]["eval_oracle_psnr"].mean() for s in schedules]
        risk = [sub[(sub["schedule"] == s)]["ledger_risk_seconds"].mean() for s in schedules]
        exact = [sub[(sub["schedule"] == s)]["ledger_exact_seconds"].mean() for s in schedules]
        axes[0].plot(xs, psnr, marker="o", label=f"{iterations} iterations")
        axes[1].plot(xs, risk, marker="o", label=f"{iterations} iterations")
        axes[2].plot(xs, exact, marker="o", label=f"{iterations} iterations")
    for ax, title, ylabel in (
        (axes[0], "final oracle PSNR", "PSNR (dB)"),
        (axes[1], "risk-refresh cost", "seconds"),
        (axes[2], "exact-render cost", "seconds"),
    ):
        ax.set_xticks(xs)
        ax.set_xticklabels([s.replace("_", "\n") for s in schedules], fontsize=6)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Phase 18: {title}", fontsize=9)
        ax.legend(fontsize=7)
    save_figure(fig, "phase18_risk_refresh.png")

if __name__ == "__main__":
    raise SystemExit(main())
