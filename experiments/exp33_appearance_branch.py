"""Phase 33 - appearance branch (constant / SH1 / SH2) and renderer consistency.

Four arms (all evaluated with the exact renderer, PSNR/SSIM/depth/normal/Chamfer
plus parameter counts):

``grid16``      7 baseline combos at 16x16, 3 overlap levels, 20/100 it, 10 seeds
``grid32``      the 3 decisive combos at 32x32, 5 seeds
``consistency`` continuous+SH1 and surface+constant trained with the *fast* and the
                recommended *fixed-node* profile, to test whether a more consistent
                training renderer closes the v0.4 fast-vs-exact gap
``oracle``      OracleContinuous + SH1 (exact training renderer) at high overlap
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import LOGS, plt, save_figure, save_json
from .continuous_common import RunContext, load_config, make_camera
from .continuous_common import write_frame, summarize

from eggs_proto.consistent_renderer import ConsistentContinuousRenderer
from eggs_proto.continuous_types import phase27_init_scene, phase27_target_scene
from eggs_proto.geometry_losses import LossConfig
from eggs_proto.render_core import RayBatch
from eggs_proto.training_regimes import FollowupConfig, evaluate_model, train_followup


def _renderer(shared: dict[str, Any], node_count: int | None = None) -> ConsistentContinuousRenderer:
    return ConsistentContinuousRenderer(
        panel_scheme=str(shared.get("panel_scheme", "fixed_sigma")),
        node_count=int(node_count if node_count is not None else shared.get("node_count", 6)),
        tail_correction=str(shared.get("tail_correction", "none")),
        dtype=str(shared.get("dtype", "float64")),
        k_sigma_panel=float(shared.get("k_sigma_panel", 6.0)),
        k_sigma_support=float(shared.get("k_sigma_support", 6.0)),
        max_active=int(shared.get("max_active", 32)),
        ray_chunk=int(shared.get("ray_chunk", 64)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 33 appearance branch")
    parser.add_argument("--config", default="configs/exp33.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase33", cfg, run_id="phase33_appearance_branch")
    ctx.save_config()

    arms = list(cfg["arms"])
    n_prims = int(cfg.get("n_primitives", 100))
    jitter = dict(cfg.get("jitter", {}))
    init_thickness = float(cfg.get("init_thickness", 2e-2))
    shared = dict(cfg.get("render", {}))
    loss_cfg = LossConfig(**{k: v for k, v in dict(cfg.get("loss", {})).items()
                             if k in LossConfig.__dataclass_fields__})
    rows: list[dict[str, Any]] = []
    traj_rows: list[dict[str, Any]] = []

    for arm in arms:
        name = str(arm["name"])
        res = (int(arm["resolution"][0]), int(arm["resolution"][1]))
        seeds = [int(cfg.get("seed_base", 33000)) + i for i in range(int(arm.get("seeds", 10)))]
        levels = list(arm.get("levels", ["low", "medium", "high"]))
        its = [int(v) for v in arm.get("iterations", [20, 100])]
        combos = list(arm["combos"])
        camera = make_camera(res, distance=float(cfg.get("camera_distance", 2.0)),
                             fov=float(cfg.get("fov_deg", 40.0)))
        gt_renderer = _renderer(shared, node_count=int(cfg.get("gt_nodes", 32)))
        ctx.log(f"arm {name}: res={res} seeds={len(seeds)} levels={levels} combos={len(combos)}")

        for level in levels:
            for seed in seeds:
                target = phase27_target_scene(n_prims, level, seed, camera)
                init = phase27_init_scene(target, seed, jitter, init_thickness=init_thickness)
                gt = gt_renderer.render_buffers(target, "exact")
                shape = target.image_shape()
                pids = np.asarray([r.pixel_id for r in target.rays])
                batch = RayBatch.from_rays(target.rays, None)
                for combo in combos:
                    method = str(combo["method"])
                    appearance = str(combo.get("appearance", "constant"))
                    train_mode = str(combo.get("train_mode", "fast"))
                    node_count = int(combo.get("node_count", shared.get("node_count", 6)))
                    for it in its:
                        cfg_run = FollowupConfig(
                            iterations=int(it), method=method, appearance=appearance,
                            train_mode=train_mode, loss=loss_cfg,
                            h_min=float(cfg.get("h_min", 1e-5)),
                            h_max=float(cfg.get("h_max", 0.25)),
                            exchange_every=int(cfg.get("exchange_every", 5)),
                            exchange_patience=int(cfg.get("exchange_patience", 2)),
                            seed=int(seed),
                        )
                        renderer = _renderer(shared, node_count=node_count)
                        t0 = time.perf_counter()
                        result = train_followup(init, target, batch, gt, cfg_run, renderer,
                                                shape=shape)
                        train_wall = time.perf_counter() - t0
                        metrics = evaluate_model(result.model, renderer, gt, target, shape,
                                                 pids, target.rays, mode="exact")
                        row = {
                            "run_id": f"{name}_{method}_{appearance}_{train_mode}_{res[0]}x{res[1]}"
                                      f"_{level}_s{seed}_it{it}",
                            "arm": name, "method": method, "appearance": appearance,
                            "train_mode": train_mode, "node_count": int(node_count),
                            "resolution": f"{res[0]}x{res[1]}", "level": level,
                            "seed": int(seed), "iterations_planned": int(it),
                            "iterations_run": int(result.iterations_run),
                            "wall_seconds": float(train_wall),
                            "diverged": bool(result.diverged),
                            "exchange_flips": int(result.exchange_flips),
                            "n_quadrature_total": float(result.n_quadrature_total),
                            "loss_first": float(result.losses[0]) if result.losses else float("nan"),
                            "loss_final": float(result.final_loss),
                            **metrics,
                        }
                        rows.append(row)
                        for point in result.thickness_trajectory:
                            traj_rows.append({
                                "run_id": row["run_id"], "arm": name, "method": method,
                                "appearance": appearance, "train_mode": train_mode,
                                "level": level, "seed": int(seed),
                                **{k: float(v) for k, v in point.items()},
                            })
                ctx.log(f"  {name} {level} seed={seed} done ({len(rows)} rows)")

    df = pd.DataFrame(rows)
    df_traj = pd.DataFrame(traj_rows)
    write_frame(df, "raw", "phase33_records.parquet")
    write_frame(df_traj, "raw", "phase33_trajectories.parquet")

    metrics = ["psnr", "ssim", "rgb_mse", "depth_center_mae", "depth_emission_mae",
               "normal_error_deg", "chamfer", "alpha_error", "wall_seconds",
               "quadrature_mean", "thickness_h_median", "thickness_h_log_std",
               "thickness_h_floor_fraction", "thickness_h_cap_fraction",
               "geometry_parameters", "appearance_parameters", "total_parameters",
               "diverged", "nan_count", "lpips_available"]
    summary = summarize(df, ("arm", "resolution", "level", "iterations_planned",
                            "method", "appearance", "train_mode"), metrics)
    write_frame(summary, "tables", "phase33_appearance.csv")

    # ---- figure: appearance branch effect + consistency arm ----
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), layout="constrained")
    family = [("FixedSurface", "constant"), ("FixedSurface", "sh1"),
              ("FixedVolume", "constant"), ("HardTypeExchange", "constant"),
              ("ContinuousThickness", "constant"), ("ContinuousThickness", "sh1"),
              ("ContinuousThickness", "sh2")]
    labels = [f"{m.replace('ContinuousThickness', 'Cont')}+{a}" for m, a in family]
    colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))
    for i, (method, appearance) in enumerate(family):
        sub = df[(df["arm"] == "grid16") & (df["method"] == method)
                 & (df["appearance"] == appearance) & (df["iterations_planned"] == 100)]
        grouped = sub.groupby("level")["psnr"].mean()
        axes[0].plot(range(len(grouped)), grouped.to_numpy(), "o-", color=colors[i], label=labels[i])
    axes[0].set_xticks(range(3))
    axes[0].set_xticklabels(["low", "medium", "high"])
    axes[0].set_ylabel("PSNR (dB, exact-eval)")
    axes[0].set_title("Phase 33 - appearance branch (16x16, 100 it)")
    axes[0].legend(fontsize=6)
    axes[0].grid(alpha=0.3)

    for mode, style in (("fast", "o-"), ("fixed_node", "s--")):
        sub = df[(df["arm"] == "consistency") & (df["method"] == "ContinuousThickness")
                 & (df["train_mode"] == mode) & (df["iterations_planned"] == 100)]
        grouped = sub.groupby("level")["psnr"].mean()
        axes[1].plot(range(len(grouped)), grouped.to_numpy(), style, label=f"Cont+sh1 trained {mode}")
    sub = df[(df["arm"] == "consistency") & (df["method"] == "FixedSurface")
             & (df["train_mode"] == "fast") & (df["iterations_planned"] == 100)]
    axes[1].plot(range(3), sub.groupby("level")["psnr"].mean().to_numpy(), "^:", label="FixedSurface reference")
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(["low", "medium", "high"])
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].set_title("renderer consistency arm")
    axes[1].legend(fontsize=6)
    axes[1].grid(alpha=0.3)

    sub = df[(df["arm"] == "grid16") & (df["iterations_planned"] == 100)]
    grouped = sub.groupby(["method", "appearance"])[["psnr", "total_parameters"]].mean().reset_index()
    for i, (method, appearance) in enumerate(family):
        point = grouped[(grouped["method"] == method) & (grouped["appearance"] == appearance)]
        if len(point):
            axes[2].scatter(point["total_parameters"], point["psnr"], color=colors[i], s=40)
    axes[2].set_xlabel("total parameters (100 primitives)")
    axes[2].set_ylabel("PSNR (dB)")
    axes[2].set_title("quality vs parameter budget")
    axes[2].grid(alpha=0.3)
    save_figure(fig, "phase33_appearance_branch.png")

    payload = {
        "experiment": "phase33",
        "n_rows": int(len(df)),
        "arms": [a["name"] for a in arms],
        "lpips_available": bool(df["lpips_available"].iloc[0]) if len(df) else False,
        "headline": {
            f"{r['method']}+{r['appearance']}|{r['arm']}|{r['level']}|it{int(r['iterations_planned'])}":
                round(float(r["psnr_mean"]), 2)
            for _, r in summary[
                summary["iterations_planned"] == 100].iterrows()
        },
        "diverged": int(df["diverged"].sum()),
        "nan": int(df["nan_count"].sum()),
    }
    ctx.finish(payload)
    save_json(LOGS / "phase33_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
