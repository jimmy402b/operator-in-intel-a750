"""Phase 27 - continuous optimisation (the method-level test).

100 primitives, ``16x16`` and ``32x32``, low/medium/high overlap, 20 and 100
iterations, 10 seeds, five methods.  Every final parameter set is re-evaluated
with the independent high-precision ``exact`` renderer, never with the training
renderer.

Method budget reductions (CPU cost, recorded in the config and the report):

* ``OracleContinuous`` at ``32x32``: 20 iterations and 5 seeds only
  (the exact renderer costs ~1.7 s/iteration at 1024 rays, ~50x the fast path).
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from .common import LOGS, plt, save_figure, save_json
from .continuous_common import (
    RunContext,
    load_config,
    make_camera,
    paired_wilcoxon_rows,
    render_config,
    res_label,
    seed_list,
    summarize,
    write_frame,
)

from eggs_proto.buffers import depth_valid_mask, normal_valid_mask
from eggs_proto.continuous_evaluation import (
    continuous_gt_tensors,
    eval_config,
    scene_points,
    thickness_distribution,
)
from eggs_proto.continuous_optimization import (
    METHOD_SPECS,
    ContinuousOptimConfig,
    train_continuous,
)
from eggs_proto.continuous_renderer import (
    ContinuousRenderConfig,
    render_buffers_continuous,
)
from eggs_proto.continuous_types import phase27_init_scene, phase27_target_scene
from eggs_proto.metrics import (
    chamfer_distance,
    depth_mae,
    normal_angular_error,
    psnr,
    rgb_l1,
    rgb_mse,
)
from eggs_proto.render_core import RayBatch
from eggs_proto.types import GroundTruth


def _target_assets(target, rc_eval: ContinuousRenderConfig, per_prim: int = 120):
    buf = render_buffers_continuous(target, rc_eval, mode="exact")
    gt = GroundTruth(
        color=buf["color"], depth=buf["depth_emission"], normal=buf["normal"],
        transmittance=buf["transmittance"], alpha_coverage=1.0 - buf["transmittance"],
        num_samples=buf["n_quadrature"], resolution=buf["color"].shape[:2],
    )
    return buf, gt, continuous_gt_tensors(gt), scene_points(target, per_prim=per_prim)


def _chamfer_sampled(a: np.ndarray, b: np.ndarray, max_points: int = 2500,
                     seed: int = 12345) -> float:
    """Chamfer on subsampled point clouds (keeps the O(N^2) matrix small).

    ``chamfer_distance`` builds an ``(N, M, 3)`` difference array, so at 500
    primitives (60k points per cloud) the full matrix needs ~80 GB.  Both clouds
    are subsampled to ``max_points`` with a fixed seed, which keeps the metric
    comparable across methods and scales.
    """
    rng = np.random.default_rng(seed)
    def take(points: np.ndarray) -> np.ndarray:
        if points.shape[0] <= max_points:
            return points
        idx = rng.choice(points.shape[0], size=max_points, replace=False)
        return points[np.sort(idx)]

    return float(chamfer_distance(take(np.asarray(a)), take(np.asarray(b))))


def _evaluate(
    trained, target_buf, gt: GroundTruth, gt_tensors, target_points, rc_eval, rc_train,
    per_prim: int = 120,
) -> dict[str, Any]:
    pred = render_buffers_continuous(trained, rc_eval, mode="exact")
    fast = render_buffers_continuous(trained, rc_train, mode="fast")
    mask_depth = depth_valid_mask(gt, 0.05)
    mask_normal = normal_valid_mask(gt)
    metrics: dict[str, Any] = {
        "psnr": float(psnr(pred["color"], gt.color)),
        "rgb_mse": float(rgb_mse(pred["color"], gt.color)),
        "rgb_l1": float(rgb_l1(pred["color"], gt.color)),
        "alpha_error": float(np.mean(np.abs((1.0 - pred["transmittance"]) - (1.0 - gt.transmittance)))),
        "depth_center_mae": float(depth_mae(pred["depth_center"], target_buf["depth_center"], mask_depth)),
        "depth_emission_mae": float(depth_mae(pred["depth_emission"], gt.depth, mask_depth)),
        "normal_error_deg": float(normal_angular_error(pred["normal"], gt.normal, mask_normal)),
        "coverage_fraction": float(np.mean(mask_depth)),
        "nan_count": int(np.sum(~np.isfinite(pred["color"]))),
        "quadrature_mean": float(np.mean(pred["n_quadrature"])),
        "fast_exact_color_mean": float(np.mean(np.abs(fast["color"] - pred["color"]))),
        "fast_exact_alpha_mean": float(np.mean(np.abs(
            (1.0 - fast["transmittance"]) - (1.0 - pred["transmittance"])))),
        "fast_exact_depth_center_mean": float(np.mean(np.abs(fast["depth_center"] - pred["depth_center"]))),
        "chamfer": float(_chamfer_sampled(scene_points(trained, per_prim=per_prim), target_points)),
    }
    metrics.update({f"thickness_{key}": float(val) for key, val in thickness_distribution(trained).items()})
    return metrics


def _plot_figure(df: pd.DataFrame, resolutions, levels, methods, iteration_grid) -> None:
    """Four-panel comparison of the oracle re-evaluated optimisation results."""
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.4), layout="constrained")
    colors = plt.cm.tab10(np.linspace(0, 1, len(methods)))
    plot_res = res_label(resolutions[0])
    final_it = max(iteration_grid)
    for ax, metric, ylabel in ((axes[0, 0], "psnr", "PSNR (dB)"),
                               (axes[0, 1], "depth_center_mae", "CENTER_PROXY depth MAE"),
                               (axes[1, 0], "chamfer", "Chamfer"),
                               (axes[1, 1], "normal_error_deg", "normal error (deg)")):
        widths = 0.8 / max(len(levels), 1)
        for i, method in enumerate(methods):
            ys, xs, errs = [], [], []
            for j, level in enumerate(levels):
                sub = df[(df["method"] == method) & (df["level"] == level)
                         & (df["resolution"] == plot_res)
                         & (df["iterations_planned"] == final_it)]
                if len(sub) == 0:
                    continue
                xs.append(j + i * widths)
                ys.append(float(sub[metric].mean()))
                errs.append(float(sub[metric].std()))
            if xs:
                ax.bar(xs, ys, width=widths, yerr=errs, color=colors[i], label=method, capsize=2)
        ax.set_xticks(np.arange(len(levels)) + 0.4)
        ax.set_xticklabels([lvl + chr(10) + "(it=" + str(final_it) + ")" for lvl in levels], fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, axis="y")
        ax.set_title(ylabel + " - " + plot_res + ", final iteration")
        if metric == "psnr":
            lo = float(df[df["iterations_planned"] == final_it][metric].min()) - 1.0
            hi = float(df[df["iterations_planned"] == final_it][metric].max()) + 1.0
            ax.set_ylim(lo, hi)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        axes[0, 0].legend(fontsize=7)
    fig.suptitle("Phase 27 - continuous optimisation (oracle re-evaluated)")
    save_figure(fig, "phase27_optimization.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 27 continuous optimisation")
    parser.add_argument("--config", default="configs/exp27.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase27", cfg, run_id="phase27_continuous_optimization")
    ctx.save_config()

    seeds = seed_list(cfg)
    n_prims = int(cfg.get("n_primitives", 100))
    levels = list(cfg["levels"])
    resolutions = [(int(r[0]), int(r[1])) for r in cfg["resolutions"]]
    iteration_grid = [int(v) for v in cfg["iteration_grid"]]
    methods = list(cfg["methods"])
    init_thickness = float(cfg.get("init_thickness", 2e-2))
    jitter = dict(cfg.get("jitter", {}))
    oracle_seed_cap = int(cfg.get("oracle_seed_cap_32x32", 5))
    rc_train = render_config(cfg, mode="fast")
    rc_eval = eval_config(render_config(cfg, mode="exact"))
    ocfg_base = ContinuousOptimConfig(iterations=20)
    for key, value in dict(cfg.get("optim", {})).items():
        if key in ContinuousOptimConfig.__dataclass_fields__:
            setattr(ocfg_base, key, value)

    rows: list[dict[str, Any]] = []
    traj_rows: list[dict[str, Any]] = []
    started = time.perf_counter()

    for res in resolutions:
        camera = make_camera(res, distance=float(cfg.get("camera_distance", 2.0)),
                             fov=float(cfg.get("fov_deg", 40.0)))
        for level in levels:
            for seed in seeds:
                target = phase27_target_scene(n_prims, level, seed, camera)
                init = phase27_init_scene(target, seed, jitter, init_thickness=init_thickness)
                batch = RayBatch.from_rays(target.rays, None)
                target_buf, gt, gt_tensors, target_points = _target_assets(target, rc_eval)
                ctx.log(f"[{res_label(res)} {level} seed={seed}] target rendered")

                for it in iteration_grid:
                    ocfg = ContinuousOptimConfig(**{**ocfg_base.as_dict(), "iterations": it})
                    for method in methods:
                        # documented CPU reductions
                        if method == "OracleContinuous" and res[0] >= 32 and it >= 100:
                            continue
                        if method == "OracleContinuous" and res[0] >= 32 and \
                                seed - seeds[0] >= oracle_seed_cap:
                            continue
                        run_start = time.perf_counter()
                        result = train_continuous(init, target, batch, gt_tensors, ocfg,
                                                  rc_train, method, seed=seed)
                        train_wall = time.perf_counter() - run_start
                        metrics = _evaluate(result.final_scene, target_buf, gt, gt_tensors,
                                            target_points, rc_eval, rc_train)
                        row = {
                            "run_id": f"{method}_{res_label(res)}_{level}_s{seed}_it{it}",
                            "method": method, "resolution": res_label(res), "level": level,
                            "seed": int(seed), "n_primitives": int(n_prims),
                            "iterations_planned": int(it), "iterations_run": int(result.iterations_run),
                            "renderer": METHOD_SPECS[method]["renderer"],
                            "wall_seconds": float(train_wall),
                            "eval_wall_seconds": float(time.perf_counter() - run_start - train_wall),
                            "n_quadrature_total": float(result.n_quadrature_total),
                            "diverged": bool(result.diverged),
                            "exchange_flips": int(result.exchange_flips),
                            "grad_norm_mean": float(np.mean(result.grad_norms)) if result.grad_norms else 0.0,
                            "loss_first": float(result.losses[0]) if result.losses else float("nan"),
                            "loss_final": float(result.losses[-1]) if result.losses else float("nan"),
                            **metrics,
                        }
                        rows.append(row)
                        for point in result.thickness_trajectory:
                            traj_rows.append({
                                "run_id": row["run_id"], "method": method,
                                "resolution": res_label(res), "level": level, "seed": int(seed),
                                **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                   for k, v in point.items()},
                                "loss": float(result.losses[point["iteration"] - 1]),
                            })
                        ctx.log(f"  {method:20s} it={it:3d} psnr={metrics['psnr']:.2f} "
                                f"depth={metrics['depth_center_mae']:.4f} train={train_wall:.1f}s")
                ctx.log(f"[{res_label(res)} {level} seed={seed}] done "
                         f"({time.perf_counter() - started:.0f}s total)")

    df = pd.DataFrame(rows)
    df_traj = pd.DataFrame(traj_rows)
    write_frame(df, "raw", "phase27_records.parquet")
    write_frame(df_traj, "raw", "phase27_trajectories.parquet")

    metrics = ["psnr", "rgb_mse", "rgb_l1", "alpha_error", "depth_center_mae", "depth_emission_mae",
               "normal_error_deg", "chamfer", "wall_seconds", "n_quadrature_total",
               "fast_exact_color_mean", "fast_exact_alpha_mean", "fast_exact_depth_center_mean",
               "thickness_h_mean", "thickness_h_median", "thickness_h_log_std",
               "thickness_h_floor_fraction", "thickness_h_cap_fraction",
               "thickness_surface_fraction", "thickness_shell_fraction",
               "thickness_volume_fraction", "diverged", "nan_count"]
    summary = summarize(df, ("resolution", "level", "iterations_planned", "method"), metrics)
    write_frame(summary, "tables", "phase27_optimization.csv")

    pairs = [("ContinuousThickness", "FixedSurface"), ("ContinuousThickness", "FixedVolume"),
             ("ContinuousThickness", "HardTypeExchange"), ("ContinuousThickness", "OracleContinuous"),
             ("HardTypeExchange", "FixedVolume")]
    paired = paired_wilcoxon_rows(df, pairs, "psnr", by=("resolution", "level", "iterations_planned"),
                                  min_pairs=3)
    if len(paired):
        write_frame(paired, "tables", "phase27_paired.csv")

    _plot_figure(df, resolutions, levels, methods, iteration_grid)
    payload = {
        "experiment": "phase27",
        "n_runs": int(len(df)),
        "methods": methods,
        "resolutions": [res_label(r) for r in resolutions],
        "levels": levels,
        "iteration_grid": iteration_grid,
        "seeds": len(seeds),
        "n_primitives": n_prims,
        "init_thickness": init_thickness,
        "wall_seconds_total": float(time.perf_counter() - started),
        "diverged": int(df["diverged"].sum()),
        "headline_psnr": {
            f"{res_label(res)}_{level}_{method}_it{it}": float(
                df[(df["resolution"] == res_label(res)) & (df["level"] == level)
                   & (df["method"] == method) & (df["iterations_planned"] == it)]["psnr"].mean())
            for res in resolutions for level in levels for method in methods
            for it in iteration_grid
            if len(df[(df["resolution"] == res_label(res)) & (df["level"] == level)
                      & (df["method"] == method) & (df["iterations_planned"] == it)]) > 0
        },
        "reductions": list(cfg.get("reductions", [])),
    }
    ctx.finish(payload)
    save_json(LOGS / "phase27_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
