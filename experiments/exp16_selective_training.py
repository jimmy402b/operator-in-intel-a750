"""Phase 16 - selective-exact training baseline (100 primitives, 16x16, 20 iterations).

Compares FastFull / OracleFull / TopRisk5-10-20 / Random5-10-20 / UniformDepth10 and
the analysis-only OracleErrorTop10 under the *same iteration count*, with every
final parameter set re-evaluated by the oracle.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import RAW, TABLES, RunContext, load_config, plt, save_figure, save_json, write_table
from .v03_common import paired_table, run_one, summarize

from eggs_proto.selective_training import ANALYSIS_ONLY_METHODS

METRICS = ["eval_oracle_psnr", "eval_oracle_mse", "eval_depth_mae_center", "eval_depth_mae_emission",
           "eval_chamfer", "eval_normal_error_deg", "ledger_total_exact_evals", "wall_seconds",
           "mask_exact_fraction", "selection_precision", "selection_recall"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--levels", default="", help="comma separated subset of levels")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run = RunContext("phase16", cfg, run_id="phase16", seed=int(cfg.get("seed_base", 16000)))
    run.save_config()
    run.log("phase 16 start")

    levels = [l.strip() for l in args.levels.split(",")] if args.levels else list(cfg.get("levels", ["low", "medium", "high"]))
    seeds = int(cfg.get("seeds", 10))
    methods = list(cfg.get("methods", []))
    analysis_seeds = int(cfg.get("analysis_only_seeds", 3))
    n_prims = int(cfg.get("n_primitives", 100))
    res = tuple(cfg.get("resolution", [16, 16]))
    risk_mode = str(cfg.get("risk_schedule", "every_step"))
    seed_base = int(cfg.get("seed_base", 16000))
    distance = float(cfg.get("camera_distance", 2.0))
    fov = float(cfg.get("fov_deg", 40.0))
    if args.quick:
        seeds, levels, methods = 1, levels[:1], methods[:3]

    rows: list[dict[str, Any]] = []
    traj_rows: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    started = time.time()
    for level in levels:
        for method in methods:
            n_seeds = min(analysis_seeds, seeds) if method in ANALYSIS_ONLY_METHODS else seeds
            for inst in range(n_seeds):
                seed = seed_base + inst * 131 + {"low": 0, "medium": 1000, "high": 2000}.get(level, 0)
                row, traj, ledger = run_one(
                    method, level, seed, n_prims, res, cfg,
                    regime="equal_iteration", risk_mode=risk_mode, distance=distance, fov=fov,
                )
                rows.append(row)
                traj_rows.extend(traj)
                ledger_rows.extend(ledger)
            run.log(f"{level}/{method}: {n_seeds} seeds ({time.time() - started:.0f}s)")

    write_table(rows, RAW / "phase16_records.parquet")
    if traj_rows:
        write_table(traj_rows, RAW / "phase16_trajectories.parquet")
    if ledger_rows:
        write_table(ledger_rows, RAW / "phase16_ledger.parquet")
    df = pd.DataFrame(rows)

    summary = summarize(df, ["level", "method"], METRICS)
    write_table(summary, TABLES / "phase16_summary.csv")

    # compare every method against FastFull *and* its budget-matched random control
    paired_df = paired_table(df, keys=("level",), references=("FastFull", "OracleFull"))
    write_table(paired_df, TABLES / "phase16_paired.csv")
    paired_rows = paired_df.to_dict(orient="records")

    make_figures(df, pd.DataFrame(traj_rows), levels, methods)
    payload = {
        "n_rows": len(rows),
        "levels": levels,
        "methods": methods,
        "seeds": seeds,
        "analysis_only_seeds": analysis_seeds,
        "summary": summary.to_dict(orient="records"),
        "paired": paired_rows,
        "elapsed_seconds": time.time() - started,
    }
    save_json(RAW.parent / "logs" / "phase16_summary.json", payload)
    run.finish(payload)
    run.log(f"phase 16 done in {time.time() - started:.1f}s")
    return 0


def make_figures(df: pd.DataFrame, traj: pd.DataFrame, levels: list[str], methods: list[str]) -> None:
    if df.empty:
        return
    df = df[df["method"].isin(methods)]
    # trajectory curves on the most interesting level
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    level = "high" if "high" in levels else levels[0]
    if not traj.empty:
        sub = traj[(traj["level"] == level) & traj["evaluated"]]
        for method, group in sub.groupby("method"):
            curve = group.groupby("iteration")["oracle_psnr"].mean()
            ax.plot(curve.index, curve.values, marker="o", ms=3, label=method)
    ax.set_xlabel("iteration")
    ax.set_ylabel("oracle-evaluated PSNR (dB)")
    ax.set_title(f"Phase 16: training trajectory ({level} overlap)")
    ax.legend(fontsize=6, ncol=2)
    save_figure(fig, "phase16_trajectories.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    methods_sorted = sorted(df["method"].unique())
    xs = np.arange(len(methods_sorted))
    for level in levels:
        sub = df[df["level"] == level]
        psnr = [sub[sub["method"] == m]["eval_oracle_psnr"].mean() for m in methods_sorted]
        evals = [sub[sub["method"] == m]["ledger_total_exact_evals"].mean() for m in methods_sorted]
        wall = [sub[sub["method"] == m]["wall_seconds"].mean() for m in methods_sorted]
        width = 0.8 / max(len(levels), 1)
        offset = (levels.index(level) - (len(levels) - 1) / 2) * width
        axes[0].bar(xs + offset, psnr, width=width, label=level)
        axes[1].bar(xs + offset, evals, width=width, label=level)
        axes[2].bar(xs + offset, wall, width=width, label=level)
    for ax, title, ylabel in (
        (axes[0], "final oracle PSNR", "PSNR (dB)"),
        (axes[1], "exact ray evaluations", "exact evals"),
        (axes[2], "training wall-clock", "seconds"),
    ):
        ax.set_xticks(xs)
        ax.set_xticklabels(methods_sorted, rotation=30, fontsize=6)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Phase 16: {title}", fontsize=9)
        ax.legend(fontsize=6)
    save_figure(fig, "phase16_methods.png")


if __name__ == "__main__":
    raise SystemExit(main())
