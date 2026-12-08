"""Phase 34 - geometry / appearance trade-off over the four fixed loss regimes.

Regimes (manual section 5.3): ``photo_only``, ``photo_depth``,
``photo_depth_normal`` and ``photo_depth_normal_freq``.  All worse regimes are
run on the same model (ContinuousThickness + SH1) so the only variable is the
loss composition.  The output is a Pareto curve, not a single best point.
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
    parser = argparse.ArgumentParser(description="Phase 34 geometry/appearance trade-off")
    parser.add_argument("--config", default="configs/exp34.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase34", cfg, run_id="phase34_geometry_appearance_tradeoff")
    ctx.save_config()

    res = (int(cfg.get("resolution", [16, 16])[0]), int(cfg.get("resolution", [16, 16])[1]))
    seeds = [int(cfg.get("seed_base", 34000)) + i for i in range(int(cfg.get("seeds", 10)))]
    levels = list(cfg.get("levels", ["low", "medium", "high"]))
    its = [int(v) for v in cfg.get("iterations", [20, 100])]
    regimes = list(cfg.get("loss_regimes", ["photo_only", "photo_depth",
                                            "photo_depth_normal", "photo_depth_normal_freq"]))
    method = str(cfg.get("method", "ContinuousThickness"))
    appearance = str(cfg.get("appearance", "sh1"))
    train_mode = str(cfg.get("train_mode", "fast"))
    shared = dict(cfg.get("render", {}))
    weights = dict(cfg.get("loss_weights", {}))
    n_prims = int(cfg.get("n_primitives", 100))
    jitter = dict(cfg.get("jitter", {}))
    camera = make_camera(res, distance=float(cfg.get("camera_distance", 2.0)),
                         fov=float(cfg.get("fov_deg", 40.0)))
    gt_renderer = _renderer(shared, int(cfg.get("gt_nodes", 32)))
    rows: list[dict[str, Any]] = []

    for level in levels:
        for seed in seeds:
            target = phase27_target_scene(n_prims, level, seed, camera)
            init = phase27_init_scene(target, seed, jitter,
                                      init_thickness=float(cfg.get("init_thickness", 2e-2)))
            gt = gt_renderer.render_buffers(target, "exact")
            shape = target.image_shape()
            pids = np.asarray([r.pixel_id for r in target.rays])
            batch = RayBatch.from_rays(target.rays, None)
            for regime in regimes:
                regime_cfg = LossConfig(name=regime, **weights)
                for it in its:
                    cfg_run = FollowupConfig(iterations=int(it), method=method,
                                             appearance=appearance, train_mode=train_mode,
                                             loss=regime_cfg, seed=int(seed))
                    renderer = _renderer(shared, int(cfg.get("train_nodes", 6)))
                    t0 = time.perf_counter()
                    result = train_followup(init, target, batch, gt, cfg_run, renderer,
                                            shape=shape)
                    wall = time.perf_counter() - t0
                    metrics = evaluate_model(result.model, renderer, gt, target, shape,
                                             pids, target.rays, mode="exact")
                    rows.append({
                        "run_id": f"phase34_{regime}_{level}_s{seed}_it{it}",
                        "regime": regime, "method": method, "appearance": appearance,
                        "train_mode": train_mode, "resolution": f"{res[0]}x{res[1]}",
                        "level": level, "seed": int(seed), "iterations_planned": int(it),
                        "iterations_run": int(result.iterations_run),
                        "wall_seconds": float(wall), "diverged": bool(result.diverged),
                        "loss_first": float(result.losses[0]) if result.losses else float("nan"),
                        "loss_final": float(result.final_loss),
                        "w_photometric": regime_cfg.w_photometric,
                        "w_depth": regime_cfg.w_depth,
                        "w_normal": regime_cfg.w_normal,
                        "w_view_consistency": regime_cfg.w_view_consistency,
                        **metrics,
                    })
            ctx.log(f"phase34 {level} seed={seed}: {len(rows)} rows")

    df = pd.DataFrame(rows)
    write_frame(df, "raw", "phase34_records.parquet")
    metrics = ["psnr", "ssim", "depth_center_mae", "depth_emission_mae",
               "normal_error_deg", "chamfer", "wall_seconds", "thickness_h_median",
               "thickness_h_log_std", "diverged"]
    summary = summarize(df, ("regime", "level", "iterations_planned"), metrics)
    write_frame(summary, "tables", "phase34_tradeoff.csv")

    # ---- Pareto figure: appearance (PSNR/SSIM) vs geometry (depth/normal/chamfer) ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    colors = plt.cm.tab10(np.linspace(0, 1, len(regimes)))
    for i, regime in enumerate(regimes):
        sub = df[(df["regime"] == regime) & (df["iterations_planned"] == max(its))]
        axes[0].scatter(sub["depth_center_mae"], sub["psnr"], color=colors[i], s=22,
                        label=regime, alpha=0.8)
        axes[1].scatter(sub["normal_error_deg"], sub["ssim"], color=colors[i], s=22,
                        label=regime, alpha=0.8)
    axes[0].set_xlabel("CENTER_PROXY depth MAE")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].set_title("appearance vs depth (final iteration)")
    axes[0].invert_xaxis()
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("normal error (deg)")
    axes[1].set_ylabel("SSIM")
    axes[1].set_title("appearance vs normal")
    axes[1].invert_xaxis()
    axes[1].grid(alpha=0.3)
    fig.suptitle("Phase 34 - geometry/appearance Pareto (ContinuousThickness + SH1)")
    save_figure(fig, "phase34_geometry_appearance_tradeoff.png")

    payload = {
        "experiment": "phase34",
        "n_rows": int(len(df)),
        "regimes": regimes,
        "method": method, "appearance": appearance, "resolution": f"{res[0]}x{res[1]}",
        "headline": {
            f"{regime}|it{int(r.iterations_planned)}": {
                "psnr": round(float(r.psnr_mean), 2),
                "ssim": round(float(r.ssim_mean), 4),
                "depth_mae": round(float(r.depth_center_mae_mean), 4),
                "normal_deg": round(float(r.normal_error_deg_mean), 3),
                "chamfer": round(float(r.chamfer_mean), 4),
                "wall_s": round(float(r.wall_seconds_mean), 2),
            }
            for _, r in summary[summary["iterations_planned"] == max(its)].iterrows()
        },
        "diverged": int(df["diverged"].sum()),
    }
    ctx.finish(payload)
    save_json(LOGS / "phase34_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
