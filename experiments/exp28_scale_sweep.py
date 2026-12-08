"""Phase 28 - scale sweep.

* renderer-only: 100 / 500 / 2000 primitives at ``32x32`` and ``64x64``
  (throughput, quadrature samples, accuracy against the dense reference,
  NaN count);
* optimisation: 100 / 500 primitives, 20 / 100 iterations, 5 seeds, low/high
  overlap, methods ``FixedSurface``/``FixedVolume``/``ContinuousThickness``
  (the two expensive methods are dropped at scale - documented in the config).
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import LOGS, plt, save_figure, save_json
from .continuous_common import (
    RunContext,
    load_config,
    make_camera,
    render_config,
    res_label,
    seed_list,
    summarize,
    write_frame,
)
from .exp27_continuous_optimization import _evaluate, _target_assets

from eggs_proto.continuous_evaluation import eval_config
from eggs_proto.continuous_optimization import ContinuousOptimConfig, train_continuous
from eggs_proto.continuous_renderer import (
    reference_render_ray,
    render_buffers_continuous,
    render_scene_continuous,
    ContinuousRenderConfig,
)
from eggs_proto.continuous_types import phase27_init_scene, phase27_target_scene
from eggs_proto.render_core import RayBatch


def _renderer_rows(cfg, rc_fast: ContinuousRenderConfig, rc_exact: ContinuousRenderConfig,
                   sizes: list[int], resolutions: list[tuple[int, int]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n in sizes:
        for res in resolutions:
            camera = make_camera(res, distance=2.0, fov=40.0)
            scene = phase27_target_scene(n, "high", seed=int(cfg.get("renderer_seed", 28200)), camera=camera)
            batch = RayBatch.from_rays(scene.rays, None)
            for mode, rc in (("fast", rc_fast), ("exact", rc_exact)):
                t0 = time.perf_counter()
                buf = render_buffers_continuous(scene, rc, mode=mode)
                wall = time.perf_counter() - t0
                row = {
                    "n_primitives": int(n), "resolution": res_label(res), "mode": mode,
                    "n_rays": int(len(scene.rays)),
                    "wall_seconds": float(wall),
                    "ms_per_ray": float(1000.0 * wall / max(len(scene.rays), 1)),
                    "quadrature_mean": float(np.mean(buf["n_quadrature"])),
                    "alpha_mean": float(np.mean(1.0 - buf["transmittance"])),
                    "nan_count": int(np.sum(~np.isfinite(buf["color"]))),
                    "h_median": float(np.median(scene.thicknesses())),
                }
                # accuracy vs the dense reference on a handful of rays; the
                # reference costs O(n_primitives * samples), so the sampling
                # budget shrinks with the primitive count (documented in config)
                pids = buf["pixel_ids"]
                alpha_pred = 1.0 - buf["transmittance"][pids[:, 0], pids[:, 1]]
                n_check = 4 if n <= 500 else 2
                n_samples = 131072 if n <= 100 else (32768 if n <= 500 else 8192)
                ref_errors = []
                for i in range(0, min(n_check, len(scene.rays))):
                    ref = reference_render_ray(scene, scene.rays[i], n_samples=n_samples, k_sigma=6.0)
                    ref_errors.append(abs(float(alpha_pred[i]) - (1.0 - ref["transmittance"])))
                row["alpha_ref_error_max"] = float(np.max(ref_errors)) if ref_errors else float("nan")
                row["ref_samples"] = int(n_samples)
                row["ref_rays"] = int(min(n_check, len(scene.rays)))
                rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 28 scale sweep")
    parser.add_argument("--config", default="configs/exp28.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase28", cfg, run_id="phase28_scale_sweep")
    ctx.save_config()

    sizes = [int(v) for v in cfg.get("renderer_sizes", [100, 500, 2000])]
    resolutions = [(int(r[0]), int(r[1])) for r in cfg.get("renderer_resolutions", [[32, 32], [64, 64]])]
    opt_sizes = [int(v) for v in cfg.get("optim_sizes", [100, 500])]
    opt_res = [(int(r[0]), int(r[1])) for r in cfg.get("optim_resolutions", [[32, 32]])]
    opt_levels = list(cfg.get("optim_levels", ["low", "high"]))
    opt_iters = [int(v) for v in cfg.get("optim_iterations", [20, 100])]
    opt_methods = list(cfg.get("optim_methods", ["FixedSurface", "FixedVolume", "ContinuousThickness"]))
    opt_seeds = seed_list(cfg)
    rc_fast = render_config(cfg, mode="fast")
    rc_exact = render_config(cfg, mode="exact")
    rc_eval = eval_config(rc_exact)

    ctx.log("phase28: renderer-only sweep")
    renderer_rows = _renderer_rows(cfg, rc_fast, rc_exact, sizes, resolutions)
    df_renderer = pd.DataFrame(renderer_rows)
    write_frame(df_renderer, "raw", "phase28_records.parquet")

    ctx.log("phase28: optimisation sweep")
    opt_rows: list[dict[str, Any]] = []
    for res in opt_res:
        camera = make_camera(res, distance=2.0, fov=40.0)
        for n in opt_sizes:
            for level in opt_levels:
                for seed in opt_seeds:
                    target = phase27_target_scene(n, level, seed, camera)
                    init = phase27_init_scene(target, seed, {"center": 0.04, "normal": 0.15,
                                                            "scale": 0.15, "omega": 0.15,
                                                            "color": 0.12},
                                              init_thickness=float(cfg.get("init_thickness", 2e-2)))
                    batch = RayBatch.from_rays(target.rays, None)
                    target_buf, gt, gt_tensors, target_points = _target_assets(target, rc_eval)
                    for it in opt_iters:
                        ocfg = ContinuousOptimConfig(iterations=it)
                        for method in opt_methods:
                            t0 = time.perf_counter()
                            result = train_continuous(init, target, batch, gt_tensors, ocfg,
                                                      rc_fast, method, seed=seed)
                            train_wall = time.perf_counter() - t0
                            metrics = _evaluate(result.final_scene, target_buf, gt, gt_tensors,
                                                target_points, rc_eval, rc_fast)
                            opt_rows.append({
                                "run_id": f"{method}_{n}p_{res_label(res)}_{level}_s{seed}_it{it}",
                                "method": method, "n_primitives": int(n),
                                "resolution": res_label(res), "level": level, "seed": int(seed),
                                "iterations_planned": int(it), "iterations_run": int(result.iterations_run),
                                "wall_seconds": float(train_wall),
                                "diverged": bool(result.diverged),
                                "n_quadrature_total": float(result.n_quadrature_total),
                                **metrics,
                            })
                    ctx.log(f"  {n}p {res_label(res)} {level} seed={seed}: "
                            f"{opt_methods[-1]} psnr={opt_rows[-1]['psnr']:.2f}")
    df_opt = pd.DataFrame(opt_rows)
    write_frame(df_opt, "raw", "phase28_optimization_records.parquet")

    summary = summarize(df_opt, ("n_primitives", "resolution", "level", "iterations_planned", "method"),
                        ["psnr", "depth_center_mae", "chamfer", "normal_error_deg", "wall_seconds",
                         "thickness_h_median", "thickness_h_floor_fraction", "diverged"])
    renderer_summary = summarize(df_renderer, ("n_primitives", "resolution", "mode"),
                                 ["ms_per_ray", "wall_seconds", "quadrature_mean", "alpha_mean",
                                  "alpha_ref_error_max"])
    combined = pd.concat([summary.assign(section="optimization"),
                          renderer_summary.assign(section="renderer")], ignore_index=True)
    write_frame(combined, "tables", "phase28_scale.csv")

    # ---------------- figure ---------------- #
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))
    for res in resolutions:
        for mode, style in (("fast", "o-"), ("exact", "s--")):
            sub = df_renderer[(df_renderer["resolution"] == res_label(res)) & (df_renderer["mode"] == mode)]
            axes[0].loglog(sub["n_primitives"], sub["ms_per_ray"], style, label=f"{mode} {res_label(res)}")
    axes[0].set_xlabel("primitives")
    axes[0].set_ylabel("ms per ray")
    axes[0].set_title("renderer throughput (CPU)")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3, which="both")

    sub = summary[(summary["resolution"] == res_label(opt_res[0]))]
    for method in opt_methods:
        for level, style in (("low", "o-"), ("high", "s--")):
            s2 = sub[(sub["method"] == method) & (sub["level"] == level)]
            axes[1].semilogx(s2["n_primitives"], s2["psnr_mean"], style, label=f"{method} {level}")
    axes[1].set_xlabel("primitives")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].set_title("optimisation quality vs scale")
    axes[1].legend(fontsize=6)
    axes[1].grid(alpha=0.3, which="both")

    for method in opt_methods:
        s3 = sub[(sub["method"] == method) & (sub["level"] == "high")
                 & (sub["iterations_planned"] == max(opt_iters))]
        axes[2].semilogx(s3["n_primitives"], s3["wall_seconds_mean"], "o-", label=method)
    axes[2].set_xlabel("primitives")
    axes[2].set_ylabel("training wall seconds")
    axes[2].set_title(f"training cost (it={max(opt_iters)})")
    axes[2].legend(fontsize=7)
    axes[2].grid(alpha=0.3, which="both")
    fig.suptitle("Phase 28 - scale sweep")
    save_figure(fig, "phase28_scale.png")

    payload = {
        "experiment": "phase28",
        "renderer_sizes": sizes,
        "renderer_resolutions": [res_label(r) for r in resolutions],
        "optim_sizes": opt_sizes,
        "optim_levels": opt_levels,
        "optim_iterations": opt_iters,
        "optim_methods": opt_methods,
        "seeds": len(opt_seeds),
        "n_renderer_rows": int(len(df_renderer)),
        "n_optim_runs": int(len(df_opt)),
        "diverged": int(df_opt["diverged"].sum()) if len(df_opt) else 0,
        "psnr_2000p_64x64_exact_ms_per_ray": float(
            df_renderer[(df_renderer["n_primitives"] == max(sizes))
                        & (df_renderer["mode"] == "exact")]["ms_per_ray"].max()),
        "reductions": list(cfg.get("reductions", [])),
    }
    ctx.finish(payload)
    save_json(LOGS / "phase28_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
