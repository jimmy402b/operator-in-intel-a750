"""Phase 20 - equal wall-clock training.

Every method gets the same CPU time limit (default 8 s for the small scenes) and
keeps the last complete parameter state.  Conclusions from this regime may only
be phrased as accuracy *per compute time*; the realised iteration counts are
reported next to every number.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import RAW, TABLES, RunContext, load_config, plt, save_figure, save_json, write_table
from .v03_common import paired_table, run_one, summarize


METRICS = ["eval_oracle_psnr", "eval_oracle_mse", "eval_depth_mae_center", "eval_chamfer",
           "eval_normal_error_deg", "iterations_run", "ledger_total_exact_evals", "wall_seconds"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run = RunContext("phase20", cfg, run_id="phase20", seed=int(cfg.get("seed_base", 20000)))
    run.save_config()
    run.log("phase 20 start")

    levels = list(cfg.get("levels", ["medium", "high"]))
    methods = list(cfg.get("methods", []))
    seeds = int(cfg.get("seeds", 10))
    n_prims = int(cfg.get("n_primitives", 100))
    res = tuple(cfg.get("resolution", [16, 16]))
    seed_base = int(cfg.get("seed_base", 20000))
    distance = float(cfg.get("camera_distance", 2.0))
    fov = float(cfg.get("fov_deg", 40.0))
    risk_mode = str(cfg.get("risk_schedule", "every_step"))
    if args.quick:
        seeds, levels, methods = 1, levels[:1], methods[:2]

    rows: list[dict[str, Any]] = []
    traj_rows: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    started = time.time()
    for level in levels:
        for method in methods:
            for inst in range(seeds):
                seed = seed_base + inst * 131 + {"low": 0, "medium": 1000, "high": 2000}.get(level, 0)
                row, traj, ledger = run_one(
                    method, level, seed, n_prims, res, cfg,
                    regime="equal_wall_clock", risk_mode=risk_mode,
                    eval_every=int(cfg.get("eval_every", 10)), distance=distance, fov=fov,
                )
                rows.append(row)
                traj_rows.extend(traj)
                ledger_rows.extend(ledger)
            run.log(f"{level}/{method}: {seeds} seeds ({time.time() - started:.0f}s)")

    write_table(rows, RAW / "phase20_records.parquet")
    if traj_rows:
        write_table(traj_rows, RAW / "phase20_trajectories.parquet")
    if ledger_rows:
        write_table(ledger_rows, RAW / "phase20_ledger.parquet")
    df = pd.DataFrame(rows)
    summary = summarize(df, ["level", "method"], METRICS)
    write_table(summary, TABLES / "phase20_wallclock_summary.csv")

    paired_df = paired_table(df, keys=("level",), references=("FastFull", "OracleFull"))
    write_table(paired_df, TABLES / f"phase{name[3:5]}_paired.csv")
    paired_rows = paired_df.to_dict(orient="records")

    make_figures(df, levels, methods)
    payload = {
        "n_rows": len(rows),
        "wall_seconds_limit": cfg.get("wall_seconds"),
        "levels": levels, "methods": methods, "seeds": seeds,
        "summary": summary.to_dict(orient="records"),
        "paired": paired_rows,
        "elapsed_seconds": time.time() - started,
    }
    save_json(RAW.parent / "logs" / "phase20_summary.json", payload)
    run.finish(payload)
    run.log(f"phase 20 done in {time.time() - started:.1f}s")
    return 0


def make_figures(df: pd.DataFrame, levels: list[str], methods: list[str]) -> None:
    if df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    xs = np.arange(len(methods))
    width = 0.8 / max(len(levels), 1)
    for level in levels:
        sub = df[df["level"] == level]
        offset = (levels.index(level) - (len(levels) - 1) / 2) * width
        psnr = [sub[sub["method"] == m]["eval_oracle_psnr"].mean() for m in methods]
        iters = [sub[sub["method"] == m]["iterations_run"].mean() for m in methods]
        wall = [sub[sub["method"] == m]["wall_seconds"].mean() for m in methods]
        axes[0].bar(xs + offset, psnr, width=width, label=level)
        axes[1].bar(xs + offset, iters, width=width, label=level)
        axes[2].bar(xs + offset, wall, width=width, label=level)
    for ax, title, ylabel in (
        (axes[0], "oracle PSNR at equal wall-clock", "PSNR (dB)"),
        (axes[1], "realised iterations", "iterations"),
        (axes[2], "wall-clock", "seconds"),
    ):
        ax.set_xticks(xs)
        ax.set_xticklabels(methods, rotation=30, fontsize=6)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Phase 20: {title}", fontsize=9)
        ax.legend(fontsize=6)
    save_figure(fig, "phase20_wallclock.png")

if __name__ == "__main__":
    raise SystemExit(main())
