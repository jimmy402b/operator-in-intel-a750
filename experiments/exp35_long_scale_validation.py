"""Phase 35 - long training and scale validation.

Cells encode the CPU reductions explicitly (each cell states its own
resolution/iteration/seed budget), so a reduced cell can never be mistaken for a
full-scale result.  Every final parameter set is re-evaluated with the exact
renderer.  Methods: ContinuousThickness + best appearance, FixedSurface +
appearance, FixedVolume + appearance, HardTypeExchange.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import LOGS, plt, save_figure, save_json
from .continuous_common import RunContext, load_config, make_camera, write_frame, summarize

from eggs_proto.consistent_renderer import ConsistentContinuousRenderer
from eggs_proto.continuous_types import phase27_init_scene, phase27_target_scene
from eggs_proto.geometry_losses import LossConfig
from eggs_proto.render_core import RayBatch
from eggs_proto.training_regimes import FollowupConfig, evaluate_model, train_followup

METHODS = ("ContinuousThickness", "FixedSurface", "FixedVolume", "HardTypeExchange")


def _renderer(shared: dict[str, Any], node_count: int) -> ConsistentContinuousRenderer:
    return ConsistentContinuousRenderer(
        panel_scheme=str(shared.get("panel_scheme", "fixed_sigma")),
        node_count=int(node_count),
        tail_correction=str(shared.get("tail_correction", "none")),
        dtype=str(shared.get("dtype", "float64")),
        max_active=int(shared.get("max_active", 32)),
        ray_chunk=int(shared.get("ray_chunk", 64)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 35 long training and scale")
    parser.add_argument("--config", default="configs/exp35.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase35", cfg, run_id="phase35_long_scale_validation")
    ctx.save_config()

    cells = list(cfg["cells"])
    methods = list(cfg.get("methods", list(METHODS)))
    appearance = str(cfg.get("appearance", "sh1"))
    train_mode = str(cfg.get("train_mode", "fast"))
    loss_cfg = LossConfig(**{k: v for k, v in dict(cfg.get("loss", {})).items()
                             if k in LossConfig.__dataclass_fields__})
    shared = dict(cfg.get("render", {}))
    jitter = dict(cfg.get("jitter", {}))
    init_thickness = float(cfg.get("init_thickness", 2e-2))
    gt_nodes = int(cfg.get("gt_nodes", 32))
    rows: list[dict[str, Any]] = []

    for cell in cells:
        n = int(cell["n_primitives"])
        res = (int(cell["resolution"][0]), int(cell["resolution"][1]))
        its = [int(v) for v in cell["iterations"]]
        methods_here = list(cell.get("methods", methods))
        seeds = [int(cfg.get("seed_base", 35000)) + i for i in range(int(cell["seeds"]))]
        levels = list(cell.get("levels", ["low", "high"]))
        camera = make_camera(res, distance=float(cfg.get("camera_distance", 2.0)),
                             fov=float(cfg.get("fov_deg", 40.0)))
        gt_renderer = _renderer(shared, gt_nodes)
        ctx.log(f"cell {n}p {res[0]}x{res[1]} it={its} seeds={len(seeds)} levels={levels}")
        for level in levels:
            for seed in seeds:
                target = phase27_target_scene(n, level, seed, camera)
                init = phase27_init_scene(target, seed, jitter, init_thickness=init_thickness)
                gt = gt_renderer.render_buffers(target, "exact")
                shape = target.image_shape()
                pids = np.asarray([r.pixel_id for r in target.rays])
                batch = RayBatch.from_rays(target.rays, None)
                for method in methods_here:
                    for it in its:
                        cfg_run = FollowupConfig(iterations=it, method=method,
                                                 appearance=appearance,
                                                 train_mode=train_mode, loss=loss_cfg,
                                                 seed=int(seed))
                        renderer = _renderer(shared, int(cfg.get("train_nodes", 6)))
                        t0 = time.perf_counter()
                        result = train_followup(init, target, batch, gt, cfg_run, renderer,
                                                shape=shape)
                        wall = time.perf_counter() - t0
                        metrics = evaluate_model(result.model, renderer, gt, target, shape,
                                                 pids, target.rays, mode="exact")
                        rows.append({
                            "run_id": f"phase35_{method}_{n}p_{res[0]}x{res[1]}"
                                      f"_{level}_s{seed}_it{it}",
                            "method": method, "appearance": appearance,
                            "train_mode": train_mode, "n_primitives": int(n),
                            "resolution": f"{res[0]}x{res[1]}", "level": level,
                            "seed": int(seed), "iterations_planned": int(it),
                            "iterations_run": int(result.iterations_run),
                            "wall_seconds": float(wall), "diverged": bool(result.diverged),
                            "loss_final": float(result.final_loss),
                            **metrics,
                        })
                ctx.log(f"  {n}p {level} seed={seed}: {len(rows)} rows")

    df = pd.DataFrame(rows)
    write_frame(df, "raw", "phase35_records.parquet")
    metrics = ["psnr", "ssim", "depth_center_mae", "depth_emission_mae", "normal_error_deg",
               "chamfer", "wall_seconds", "thickness_h_median", "thickness_h_log_std",
               "quadrature_mean", "diverged", "nan_count"]
    summary = summarize(df, ("n_primitives", "resolution", "level", "iterations_planned", "method"),
                       metrics)
    write_frame(summary, "tables", "phase35_scale.csv")

    # ---- figure: PSNR vs iterations at each scale, plus wall-clock ----
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), layout="constrained")
    colors = plt.cm.tab10(np.linspace(0, 1, len(methods)))
    for i, method in enumerate(methods):
        for n, marker in zip(sorted(df["n_primitives"].unique()), ("o", "s", "^")):
            sub = summary[(summary["method"] == method) & (summary["n_primitives"] == n)
                          & (summary["resolution"] == "16x16")]
            if len(sub) == 0:
                continue
            axes[0].plot(sub["iterations_planned"], sub["psnr_mean"], marker + "-",
                         color=colors[i], label=f"{method} ({n}p)" if n == sorted(df['n_primitives'].unique())[0] else None)
            axes[1].plot(sub["iterations_planned"], sub["wall_seconds_mean"], marker + "--",
                         color=colors[i])
    axes[0].set_xlabel("iterations")
    axes[0].set_ylabel("PSNR (dB, exact-eval)")
    axes[0].set_xscale("log")
    axes[0].set_title("Phase 35 - quality vs iterations (16x16)")
    axes[0].legend(fontsize=6)
    axes[0].grid(alpha=0.3, which="both")
    axes[1].set_xlabel("iterations")
    axes[1].set_ylabel("training wall seconds")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title("training cost")
    axes[1].grid(alpha=0.3, which="both")
    save_figure(fig, "phase35_scale.png")

    payload = {
        "experiment": "phase35",
        "n_rows": int(len(df)),
        "cells": [
            {"n_primitives": int(c["n_primitives"]), "resolution": c["resolution"],
             "iterations": c["iterations"], "seeds": int(c["seeds"])}
            for c in cells
        ],
        "methods": methods,
        "appearance": appearance,
        "reductions": list(cfg.get("reductions", [])),
        "diverged": int(df["diverged"].sum()),
        "headline": {
            f"{method}|{int(n)}p|{res}|it{int(it)}": {
                "psnr": round(float(frame["psnr"].mean()), 2),
                "depth_mae": round(float(frame["depth_center_mae"].mean()), 4),
                "wall_s": round(float(frame["wall_seconds"].mean()), 2),
            }
            for (method, n, res, it), frame in df.groupby(
                ["method", "n_primitives", "resolution", "iterations_planned"])
        },
    }
    ctx.finish(payload)
    save_json(LOGS / "phase35_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
