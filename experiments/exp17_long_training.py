"""Phase 17 - long training and scale (the critical route-A phase).

Cells are declared in ``configs/exp17.yaml``; every row records iterations,
exact evaluations and wall-clock, and every final parameter set is re-evaluated by
the oracle.  Reductions relative to the manual's full grid are documented in the
config (``reduction_reason``) and echoed into the phase summary.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import RAW, TABLES, RunContext, load_config, plt, save_figure, save_json, write_table
from .v03_common import run_one, summarize

from eggs_proto.metrics import paired_wilcoxon

METRICS = ["eval_oracle_psnr", "eval_oracle_mse", "eval_depth_mae_center", "eval_chamfer",
           "eval_normal_error_deg", "ledger_total_exact_evals", "wall_seconds", "mask_exact_fraction"]


def _resolve_methods(cell: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    raw = cell.get("methods", cfg.get("methods_core", ["FastFull", "TopRisk10", "Random10"]))
    if isinstance(raw, str):
        return list(cfg.get(raw, []))
    return list(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cells", default="", help="comma separated cell indices")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run = RunContext("phase17", cfg, run_id="phase17", seed=int(cfg.get("seed_base", 17000)))
    run.save_config()
    run.log("phase 17 start")

    cells = list(cfg.get("cells", []))
    if args.cells:
        cells = [cells[int(i)] for i in args.cells.split(",")]
    if args.quick:
        cells = cells[:1]
    seed_base = int(cfg.get("seed_base", 17000))
    distance = float(cfg.get("camera_distance", 2.0))
    fov = float(cfg.get("fov_deg", 40.0))
    risk_mode = str(cfg.get("risk_schedule", "every_step"))

    rows: list[dict[str, Any]] = []
    traj_rows: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    started = time.time()
    for ci, cell in enumerate(cells):
        prims = int(cell["primitives"])
        res = tuple(cell["resolution"])
        iters = int(cell["iterations"])
        levels = list(cell["levels"])
        seeds = int(cell["seeds"])
        methods = _resolve_methods(cell, cfg)
        eval_every = int(cell.get("eval_every", 1 if iters <= 20 else 10))
        for level in levels:
            for inst in range(seeds):
                seed = seed_base + ci * 10_000 + inst * 131 + {"low": 0, "medium": 1000, "high": 2000}.get(level, 0)
                for method in methods:
                    row, traj, ledger = run_one(
                        method, level, seed, prims, res, cfg,
                        regime="equal_iteration", iterations=iters, risk_mode=risk_mode,
                        eval_every=eval_every, distance=distance, fov=fov,
                        extra={"cell_index": ci, "eval_every": eval_every},
                    )
                    rows.append(row)
                    traj_rows.extend(traj)
                    ledger_rows.extend(ledger)
            run.log(
                f"cell{ci} {prims}p {res[0]}x{res[1]} {iters}it {level}: {seeds} seeds "
                f"({time.time() - started:.0f}s)"
            )

    write_table(rows, RAW / "phase17_records.parquet")
    if traj_rows:
        write_table(traj_rows, RAW / "phase17_trajectories.parquet")
    if ledger_rows:
        write_table(ledger_rows, RAW / "phase17_ledger.parquet")
    df = pd.DataFrame(rows)

    summary = summarize(df, ["n_primitives", "resolution", "iterations_planned", "level", "method"], METRICS)
    write_table(summary, TABLES / "phase17_scale_summary.csv")

    # paired comparisons within each cell
    paired_rows = []
    for key, sub in df.groupby(["n_primitives", "resolution", "iterations_planned", "level"]):
        prims, resolution, iterations, level = key
        methods_here = sorted(sub["method"].unique())
        for method in methods_here:
            for reference in ("FastFull", "Random10"):
                if reference not in methods_here or method == reference:
                    continue
                a = sub[sub["method"] == method].sort_values("seed")
                b = sub[sub["method"] == reference].sort_values("seed")
                seeds = set(a["seed"]) & set(b["seed"])
                if len(seeds) < 3:
                    continue
                av = a[a["seed"].isin(seeds)]["eval_oracle_psnr"].to_numpy()
                bv = b[b["seed"].isin(seeds)]["eval_oracle_psnr"].to_numpy()
                test = paired_wilcoxon(av, bv)
                paired_rows.append({
                    "n_primitives": int(prims), "resolution": resolution, "iterations": int(iterations),
                    "level": level, "method": method, "reference": reference, "n": len(seeds),
                    "delta_psnr": float(np.mean(av) - np.mean(bv)),
                    "wilcoxon_p": float(test["p_value"]),
                })
    write_table(paired_rows, TABLES / "phase17_paired.csv")

    make_figures(df, pd.DataFrame(traj_rows), cells)
    payload = {
        "n_rows": len(rows),
        "cells": [
            {k: c[k] for k in ("primitives", "resolution", "iterations", "levels", "seeds")} for c in cells
        ],
        "reduction_reason": cfg.get("reduction_reason"),
        "summary": summary.to_dict(orient="records"),
        "paired": paired_rows,
        "elapsed_seconds": time.time() - started,
    }
    save_json(RAW.parent / "logs" / "phase17_summary.json", payload)
    run.finish(payload)
    run.log(f"phase 17 done in {time.time() - started:.1f}s")
    return 0


def make_figures(df: pd.DataFrame, traj: pd.DataFrame, cells: list[dict[str, Any]]) -> None:
    if df.empty:
        return
    # 1) long-training curves for the largest cell with trajectories
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    big_cells = [c for c in cells if int(c["iterations"]) >= 100]
    if big_cells:
        cell = big_cells[0]
        prims, res = int(cell["primitives"]), tuple(cell["resolution"])
        sub = df[(df["n_primitives"] == prims) & (df["resolution"] == f"{res[0]}x{res[1]}")
                 & (df["iterations_planned"] == int(cell["iterations"]))]
        levels = sorted(sub["level"].unique()) if not sub.empty else []
        for k, level in enumerate(levels):
            panel = axes[k]
            level_traj = traj[(traj["n_primitives"] == prims) & (traj["resolution"] == f"{res[0]}x{res[1]}")
                              & (traj["level"] == level) & traj["evaluated"]]
            for method, group in level_traj.groupby("method"):
                curve = group.groupby("iteration")["oracle_psnr"].mean()
                panel.plot(curve.index, curve.values, marker="o", ms=2.5, label=method)
            panel.set_title(f"Phase 17: {prims}p {res[0]}x{res[1]} {level}", fontsize=9)
            panel.set_xlabel("iteration")
            panel.set_ylabel("oracle PSNR (dB)")
            panel.legend(fontsize=6)
    else:
        axes[0].axis("off")
        axes[1].axis("off")
    save_figure(fig, "phase17_long_training.png")

    # 2) final quality vs scale
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for method in sorted(df["method"].unique()):
        curve = df[df["method"] == method].groupby("n_primitives")["eval_oracle_psnr"].mean()
        ax.plot(curve.index, curve.values, marker="o", label=method)
    ax.set_xscale("log")
    ax.set_xlabel("primitives")
    ax.set_ylabel("oracle-evaluated PSNR (dB)")
    ax.set_title("Phase 17: final quality vs scene size (all cells)")
    ax.legend(fontsize=7)
    save_figure(fig, "phase17_scale_quality.png")


if __name__ == "__main__":
    raise SystemExit(main())
