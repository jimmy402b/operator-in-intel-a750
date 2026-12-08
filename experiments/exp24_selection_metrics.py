"""Phase 16b - corrected selection precision/recall metrics.

Phase 16's first pass used a positive set ("rays above the 90th error percentile")
that degenerated to *all* rays on 16x16 images, because most rays are background
with exactly zero error.  This script re-runs the routing methods with the
corrected definition (positive = non-zero error above the 90th percentile) and
reports selection precision / recall / F1 per method and overlap level.

Output: results/raw/phase16_selection_records.parquet,
``results/tables/phase16_selection_metrics.csv``
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import RAW, TABLES, RunContext, load_config, save_json, write_table
from .v03_common import run_one


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run = RunContext("phase16b", cfg, run_id="phase16b", seed=int(cfg.get("seed_base", 16000)))
    run.save_config()
    run.log("phase 16b (selection metrics) start")

    methods = ["TopRisk5", "TopRisk10", "TopRisk20", "Random10", "UniformDepth10", "OracleErrorTop10"]
    levels = list(cfg.get("levels", ["low", "medium", "high"]))
    n_prims = int(cfg.get("n_primitives", 100))
    res = tuple(cfg.get("resolution", [16, 16]))
    seed_base = int(cfg.get("seed_base", 16000))
    distance = float(cfg.get("camera_distance", 2.0))
    fov = float(cfg.get("fov_deg", 40.0))
    rows: list[dict[str, Any]] = []
    started = time.time()
    for level in levels:
        for method in methods:
            for inst in range(args.seeds):
                seed = seed_base + inst * 131 + {"low": 0, "medium": 1000, "high": 2000}.get(level, 0)
                row, traj, ledger = run_one(
                    method, level, seed, n_prims, res, cfg,
                    regime="equal_iteration", risk_mode="every_step", eval_every=10**6,
                    distance=distance, fov=fov,
                )
                rows.append(row)
            run.log(f"{level}/{method}: {args.seeds} seeds ({time.time() - started:.0f}s)")

    write_table(rows, RAW / "phase16_selection_records.parquet")
    df = pd.DataFrame(rows)
    summary = df.groupby(["level", "method"]).agg(
        n_seeds=("seed", "nunique"),
        precision=("selection_precision", "mean"),
        recall=("selection_recall", "mean"),
        f1=("selection_f1", "mean"),
        n_positive=("selection_n_positive", "mean"),
        n_selected=("selection_selected", "mean"),
        exact_evals=("ledger_total_exact_evals", "mean"),
        psnr=("eval_oracle_psnr", "mean"),
    ).reset_index().round(4)
    write_table(summary, TABLES / "phase16_selection_metrics.csv")
    payload = {"n_rows": len(rows), "seeds": args.seeds,
               "summary": summary.to_dict(orient="records"), "elapsed_seconds": time.time() - started}
    save_json(RAW.parent / "logs" / "phase16b_summary.json", payload)
    run.finish(payload)
    print(summary.to_string(index=False))
    run.log(f"phase 16b done in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
