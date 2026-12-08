"""Phase 33b - confound check for the consistency arm.

Phase 33's consistency arm trained ContinuousThickness+SH1.  Since SH1 itself
costs PSNR on these constant-colour targets (Phase 33 grid: -1.35 dB), the
consistency gain must be re-measured with the *constant* appearance branch so
that the renderer effect is not confounded with the appearance branch.

Three combos, 16x16, 100 iterations, 5 seeds, 3 overlap levels:
ContinuousThickness+constant (fast vs fixed-node-6) and FixedSurface+constant
(fixed-node-6).  Results are stored separately (phase33b_*) and never merged into
the Phase 33 grid.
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

COMBOS = (
    ("ContinuousThickness", "constant", "fast", 6),
    ("ContinuousThickness", "constant", "fixed_node", 6),
    ("FixedSurface", "constant", "fixed_node", 6),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 33b consistency confound check")
    parser.add_argument("--config", default="configs/exp33b.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase33b", cfg, run_id="phase33b_consistency_confound")
    ctx.save_config()

    res = (int(cfg.get("resolution", [16, 16])[0]), int(cfg.get("resolution", [16, 16])[1]))
    iters = int(cfg.get("iterations", 100))
    seeds = [int(cfg.get("seed_base", 33100)) + i for i in range(int(cfg.get("seeds", 5)))]
    levels = list(cfg.get("levels", ["low", "medium", "high"]))
    n_prims = int(cfg.get("n_primitives", 100))
    shared = dict(cfg.get("render", {}))
    jitter = dict(cfg.get("jitter", {}))
    loss_cfg = LossConfig(name=str(cfg.get("loss_regime", "photo_depth_normal")))
    camera = make_camera(res, distance=float(cfg.get("camera_distance", 2.0)),
                         fov=float(cfg.get("fov_deg", 40.0)))
    gt_renderer = ConsistentContinuousRenderer(node_count=int(cfg.get("gt_nodes", 32)),
                                               panel_scheme="fixed_sigma")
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
            for method, appearance, mode, nodes in COMBOS:
                renderer = ConsistentContinuousRenderer(
                    panel_scheme=str(shared.get("panel_scheme", "fixed_sigma")),
                    node_count=int(nodes), tail_correction=str(shared.get("tail_correction", "none")),
                    dtype=str(shared.get("dtype", "float64")),
                    max_active=int(shared.get("max_active", 32)),
                    ray_chunk=int(shared.get("ray_chunk", 64)),
                )
                cfg_run = FollowupConfig(iterations=iters, method=method,
                                         appearance=appearance, train_mode=mode,
                                         loss=loss_cfg, seed=int(seed))
                t0 = time.perf_counter()
                result = train_followup(init, target, batch, gt, cfg_run, renderer, shape=shape)
                wall = time.perf_counter() - t0
                metrics = evaluate_model(result.model, renderer, gt, target, shape, pids,
                                         target.rays, mode="exact")
                rows.append({
                    "run_id": f"phase33b_{method}_{mode}_{level}_s{seed}",
                    "method": method, "appearance": appearance, "train_mode": mode,
                    "node_count": int(nodes), "resolution": f"{res[0]}x{res[1]}",
                    "level": level, "seed": int(seed), "iterations_planned": int(iters),
                    "iterations_run": int(result.iterations_run),
                    "wall_seconds": float(wall), "diverged": bool(result.diverged),
                    **metrics,
                })
            ctx.log(f"phase33b {level} seed={seed}: {len(rows)} rows")

    df = pd.DataFrame(rows)
    write_frame(df, "raw", "phase33b_confound_records.parquet")
    metrics = ["psnr", "ssim", "depth_center_mae", "normal_error_deg", "chamfer",
               "wall_seconds", "total_parameters", "diverged"]
    summary = summarize(df, ("method", "appearance", "train_mode"), metrics)
    write_frame(summary, "tables", "phase33b_confound.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    labels = [f"{m}+{a}/{mode}" for m, a, mode, _ in COMBOS]
    colors = plt.cm.tab10(np.linspace(0, 1, len(COMBOS)))
    for i, (method, appearance, mode, _) in enumerate(COMBOS):
        sub = df[(df["method"] == method) & (df["appearance"] == appearance)
                 & (df["train_mode"] == mode)]
        grouped = sub.groupby("level")["psnr"].mean()
        axes[0].plot(range(len(grouped)), grouped.to_numpy(), "o-", color=colors[i], label=labels[i])
        axes[1].scatter(sub["depth_center_mae"], sub["psnr"], color=colors[i], s=18)
    axes[0].set_xticks(range(3))
    axes[0].set_xticklabels(["low", "medium", "high"])
    axes[0].set_ylabel("PSNR (dB, exact-eval)")
    axes[0].set_title("consistency confound check (constant appearance)")
    axes[0].legend(fontsize=6)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("CENTER_PROXY depth MAE")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].set_title("appearance vs depth")
    axes[1].invert_xaxis()
    axes[1].grid(alpha=0.3)
    save_figure(fig, "phase33b_confound.png")

    payload = {
        "experiment": "phase33b",
        "n_rows": int(len(df)),
        "combos": [f"{m}+{a}/{mode}" for m, a, mode, _ in COMBOS],
        "psnr": {
            f"{m}+{a}/{mode}": round(float(df[(df['method'] == m) & (df['appearance'] == a)
                                              & (df['train_mode'] == mode)]["psnr"].mean()), 2)
            for m, a, mode, _ in COMBOS
        },
        "wall": {
            f"{m}+{a}/{mode}": round(float(df[(df['method'] == m) & (df['appearance'] == a)
                                              & (df['train_mode'] == mode)]["wall_seconds"].mean()), 2)
            for m, a, mode, _ in COMBOS
        },
        "diverged": int(df["diverged"].sum()),
    }
    ctx.finish(payload)
    save_json(LOGS / "phase33b_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
