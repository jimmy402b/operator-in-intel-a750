"""Phase 19 - equal exact-sample training.

All methods spend the same total number of *exact ray evaluations* (the reference
is a 20-iteration run at 10 %).  OracleFull therefore gets ~2 iterations, TopRisk10
20, TopRisk5 40, TopRisk20 10; FastFull spends none and keeps the reference
iteration count.  The comparison answers "which training strategy is most
effective at a fixed exact-gradient cost" and reports iterations, exact
evaluations and wall-clock side by side.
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
           "eval_normal_error_deg", "ledger_total_exact_evals", "wall_seconds", "iterations_run"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run = RunContext("phase19", cfg, run_id="phase19", seed=int(cfg.get("seed_base", 19000)))
    run.save_config()
    run.log("phase 19 start")

    levels = list(cfg.get("levels", ["low", "medium", "high"]))
    methods = list(cfg.get("methods", []))
    seeds = int(cfg.get("seeds", 10))
    n_prims = int(cfg.get("n_primitives", 100))
    res = tuple(cfg.get("resolution", [16, 16]))
    seed_base = int(cfg.get("seed_base", 19000))
    distance = float(cfg.get("camera_distance", 2.0))
    fov = float(cfg.get("fov_deg", 40.0))
    risk_mode = str(cfg.get("risk_schedule", "every_step"))
    if args.quick:
        seeds, levels, methods = 1, levels[:1], methods[:3]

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
                    regime="equal_exact_sample", risk_mode=risk_mode,
                    eval_every=int(cfg.get("eval_every", 2)), distance=distance, fov=fov,
                )
                rows.append(row)
                traj_rows.extend(traj)
                ledger_rows.extend(ledger)
            run.log(f"{level}/{method}: {seeds} seeds ({time.time() - started:.0f}s)")

    write_table(rows, RAW / "phase19_records.parquet")
    if traj_rows:
        write_table(traj_rows, RAW / "phase19_trajectories.parquet")
    if ledger_rows:
        write_table(ledger_rows, RAW / "phase19_ledger.parquet")
    df = pd.DataFrame(rows)
    summary = summarize(df, ["level", "method"], METRICS)
    write_table(summary, TABLES / "phase19_equal_sample_summary.csv")

    paired_df = paired_table(df, keys=("level",), references=("FastFull", "OracleFull"))
    write_table(paired_df, TABLES / f"phase{name[3:5]}_paired.csv")
    paired_rows = paired_df.to_dict(orient="records")

    make_figures(df, levels, methods)
    payload = {
        "n_rows": len(rows),
        "levels": levels,
        "methods": methods,
        "seeds": seeds,
        "base_exact_fraction": cfg.get("base_exact_fraction"),
        "reference_iterations": cfg.get("reference_iterations"),
        "summary": summary.to_dict(orient="records"),
        "paired": paired_rows,
        "elapsed_seconds": time.time() - started,
    }
    save_json(RAW.parent / "logs" / "phase19_summary.json", payload)
    run.finish(payload)
    run.log(f"phase 19 done in {time.time() - started:.1f}s")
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
        evals = [sub[sub["method"] == m]["ledger_total_exact_evals"].mean() for m in methods]
        wall = [sub[sub["method"] == m]["wall_seconds"].mean() for m in methods]
        axes[0].bar(xs + offset, psnr, width=width, label=level)
        axes[1].bar(xs + offset, evals, width=width, label=level)
        axes[2].bar(xs + offset, wall, width=width, label=level)
    for ax, title, ylabel in (
        (axes[0], "oracle PSNR at equal exact-sample", "PSNR (dB)"),
        (axes[1], "exact ray evaluations", "exact evals"),
        (axes[2], "wall-clock", "seconds"),
    ):
        ax.set_xticks(xs)
        ax.set_xticklabels(methods, rotation=30, fontsize=6)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Phase 19: {title}", fontsize=9)
        ax.legend(fontsize=6)
    save_figure(fig, "phase19_equal_sample.png")

if __name__ == "__main__":
    raise SystemExit(main())
