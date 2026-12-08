"""Supporting ablations for the v0.4 report (Ablation Study section).

Four ablations, all measured (nothing is asserted without a run):

1. ``mass_normalisation``  - integrated density (``tau = Omega 2 pi s_u s_v``)
   vs a naive constant *peak* density as ``h`` shrinks.  The naive version loses
   mass like ``h`` and its surface limit collapses.
2. ``thickness_parameterisation`` - ``h_min + softplus(raw)`` vs an unconstrained
   ``clamp(raw)`` mapping, trained for the same budget.
3. ``renderer``  - fast vs exact *training* renderer (re-uses Phase 27 records).
4. ``geometry_loss`` - depth/normal loss weights on vs off.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd

from .common import LOGS, RAW, TABLES, plt, save_figure, save_json
from .continuous_common import (
    RunContext,
    load_config,
    make_camera,
    render_config,
    render_numpy,
    res_label,
    seed_list,
    summarize,
    thickness_values,
    write_frame,
)
from .exp27_continuous_optimization import _target_assets

from eggs_proto.continuous_evaluation import eval_config
from eggs_proto.continuous_optimization import ContinuousOptimConfig, train_continuous
from eggs_proto.continuous_renderer import ContinuousRenderConfig
from eggs_proto.continuous_types import (
    ContinuousScene,
    continuous_rays,
    make_continuous,
    phase27_init_scene,
    phase27_target_scene,
)
from eggs_proto.continuity_metrics import limit_error, loglog_slope
from eggs_proto.render_core import RayBatch
from eggs_proto.surface_limit import slab_surface_render


def ablation_mass_normalisation(rc: ContinuousRenderConfig, seeds: list[int]) -> pd.DataFrame:
    """Integrated density vs constant peak density as ``h -> 0``."""
    rows: list[dict[str, Any]] = []
    h_values = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
    h_ref = 1e-2
    omega = 0.8
    for seed in seeds:
        base = make_continuous([0.0, 0.0, 2.0], [0.1, 0.0, 1.0], 0.05, 0.045, h_ref, omega,
                               [0.85, 0.25, 0.15], 0)
        tau_ref = base.integrated_density
        peak_ref = tau_ref / ((2.0 * np.pi) ** 1.5 * base.scale_u * base.scale_v * h_ref)
        for h in h_values:
            for mode in ("integrated_density", "constant_peak_density"):
                tau = tau_ref if mode == "integrated_density" else \
                    peak_ref * (2.0 * np.pi) ** 1.5 * base.scale_u * base.scale_v * h
                prim = make_continuous([0.0, 0.0, 2.0], [0.1, 0.0, 1.0], 0.05, 0.045,
                                       h, omega, [0.85, 0.25, 0.15], 0)
                prim = prim.with_integrated_density(max(tau, 1e-300))
                scene = ContinuousScene([prim], rays=continuous_rays(6, half_angle=0.1,
                                                                     seed=seed))
                out = render_numpy(scene, rc, "exact")
                surf = slab_surface_render(scene.primitives, scene.rays[0])
                err = limit_error(surf, {k: out[k][0] for k in
                                         ("color", "transmittance", "depth_center",
                                          "depth_emission", "normal")})
                rows.append({
                    "ablation": "mass_normalisation", "seed": int(seed), "h": float(h),
                    "mode": mode,
                    "alpha_mean": float(np.mean(1.0 - out["transmittance"])),
                    "alpha_error_to_limit": err["alpha_error"],
                    "peak_amplitude": float(prim.integrated_density
                                            / ((2.0 * np.pi) ** 1.5 * prim.scale_u
                                               * prim.scale_v * prim.thickness)),
                    "nan_count": int(np.sum(~np.isfinite(out["color"]))),
                })
    return pd.DataFrame(rows)


def ablation_thickness_parameterisation(
    cfg: dict[str, Any], seeds: list[int], rc_train: ContinuousRenderConfig,
    rc_eval: ContinuousRenderConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    res = (16, 16)
    camera = make_camera(res, distance=2.0, fov=40.0)
    for seed in seeds:
        target = phase27_target_scene(100, "high", seed, camera)
        init = phase27_init_scene(target, seed, dict(cfg.get("jitter", {})), init_thickness=2e-2)
        batch = RayBatch.from_rays(target.rays, None)
        target_buf, gt, gt_tensors, target_points = _target_assets(target, rc_eval)
        from .exp27_continuous_optimization import _evaluate

        for mapping in ("softplus", "identity"):
            for it in (20, 100):
                ocfg = ContinuousOptimConfig(iterations=it, thickness_mapping=mapping)
                result = train_continuous(init, target, batch, gt_tensors, ocfg,
                                           rc_train, "ContinuousThickness", seed=seed)
                metrics = _evaluate(result.final_scene, target_buf, gt, gt_tensors,
                                    target_points, rc_eval, rc_train)
                rows.append({
                    "ablation": "thickness_parameterisation", "seed": int(seed),
                    "resolution": res_label(res), "level": "high", "iterations": int(it),
                    "mapping": mapping, "diverged": bool(result.diverged),
                    "psnr": metrics["psnr"], "depth_center_mae": metrics["depth_center_mae"],
                    "chamfer": metrics["chamfer"],
                    "thickness_h_median": metrics["thickness_h_median"],
                    "thickness_h_floor_fraction": metrics["thickness_h_floor_fraction"],
                    "thickness_h_log_std": metrics["thickness_h_log_std"],
                    "nan_count": metrics["nan_count"],
                    "wall_seconds": result.wall_seconds,
                })
    return pd.DataFrame(rows)


def ablation_geometry_loss(
    cfg: dict[str, Any], seeds: list[int], rc_train: ContinuousRenderConfig,
    rc_eval: ContinuousRenderConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    res = (16, 16)
    camera = make_camera(res, distance=2.0, fov=40.0)
    from .exp27_continuous_optimization import _evaluate

    for seed in seeds:
        target = phase27_target_scene(100, "high", seed, camera)
        init = phase27_init_scene(target, seed, dict(cfg.get("jitter", {})), init_thickness=2e-2)
        batch = RayBatch.from_rays(target.rays, None)
        target_buf, gt, gt_tensors, target_points = _target_assets(target, rc_eval)
        for weights, label in ((dict(w_depth=0.25, w_normal=0.05), "with_geometry_loss"),
                               (dict(w_depth=0.0, w_normal=0.0), "color_only")):
            for it in (20, 100):
                ocfg = ContinuousOptimConfig(iterations=it, **weights)
                result = train_continuous(init, target, batch, gt_tensors, ocfg,
                                          rc_train, "ContinuousThickness", seed=seed)
                metrics = _evaluate(result.final_scene, target_buf, gt, gt_tensors,
                                    target_points, rc_eval, rc_train)
                rows.append({
                    "ablation": "geometry_loss", "seed": int(seed), "resolution": res_label(res),
                    "level": "high", "iterations": int(it), "variant": label,
                    "psnr": metrics["psnr"], "depth_center_mae": metrics["depth_center_mae"],
                    "depth_emission_mae": metrics["depth_emission_mae"],
                    "chamfer": metrics["chamfer"], "normal_error_deg": metrics["normal_error_deg"],
                    "diverged": bool(result.diverged),
                })
    return pd.DataFrame(rows)


def ablation_thickness_lr(
    cfg: dict[str, Any], seeds: list[int], rc_train: ContinuousRenderConfig,
    rc_eval: ContinuousRenderConfig,
) -> pd.DataFrame:
    """Is "the learnt thickness barely moves" a representation or an LR artefact?"""
    rows: list[dict[str, Any]] = []
    res = (16, 16)
    camera = make_camera(res, distance=2.0, fov=40.0)
    from .exp27_continuous_optimization import _evaluate

    for seed in seeds:
        target = phase27_target_scene(100, "high", seed, camera)
        init = phase27_init_scene(target, seed, dict(cfg.get("jitter", {})), init_thickness=2e-2)
        batch = RayBatch.from_rays(target.rays, None)
        target_buf, gt, gt_tensors, target_points = _target_assets(target, rc_eval)
        for lr in (0.02, 0.1, 0.3):
            for it in (100,):
                ocfg = ContinuousOptimConfig(iterations=it, lr_thickness=lr)
                result = train_continuous(init, target, batch, gt_tensors, ocfg,
                                          rc_train, "ContinuousThickness", seed=seed)
                metrics = _evaluate(result.final_scene, target_buf, gt, gt_tensors,
                                    target_points, rc_eval, rc_train)
                traj = result.thickness_trajectory
                rows.append({
                    "ablation": "thickness_lr", "seed": int(seed), "resolution": res_label(res),
                    "level": "high", "iterations": int(it), "lr_thickness": float(lr),
                    "psnr": metrics["psnr"], "depth_center_mae": metrics["depth_center_mae"],
                    "chamfer": metrics["chamfer"],
                    "h_mean_first": float(traj[0]["h_mean"]) if traj else float("nan"),
                    "h_mean_final": float(traj[-1]["h_mean"]) if traj else float("nan"),
                    "h_log_std_final": float(traj[-1]["h_log_std"]) if traj else float("nan"),
                    "h_floor_fraction": metrics["thickness_h_floor_fraction"],
                    "h_cap_fraction": metrics["thickness_h_cap_fraction"],
                    "diverged": bool(result.diverged),
                })
    return pd.DataFrame(rows)


def ablation_renderer_section() -> pd.DataFrame:
    """Fast vs exact training renderer, read from the Phase 27 records."""
    path = RAW / "phase27_records.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    sub = df[df["method"].isin(["ContinuousThickness", "OracleContinuous"])].copy()
    sub["ablation"] = "renderer"
    sub["variant"] = np.where(sub["method"] == "OracleContinuous", "exact_training", "fast_training")
    keep = ["ablation", "variant", "resolution", "level", "iterations_planned", "seed",
            "psnr", "depth_center_mae", "chamfer", "wall_seconds", "quadrature_mean"]
    return sub[keep]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v0.4 support ablations")
    parser.add_argument("--config", default="configs/exp30.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase30", cfg, run_id="phase30_ablations")
    ctx.save_config()

    seeds = seed_list(cfg)
    rc_exact = eval_config(render_config(cfg, mode="exact"))
    rc_train = render_config(cfg, mode="fast")
    ctx.log(f"phase30: ablation seeds {len(seeds)}")

    df_mass = ablation_mass_normalisation(rc_exact, seeds)
    ctx.log("mass normalisation done")
    df_param = ablation_thickness_parameterisation(cfg, seeds, rc_train, rc_exact)
    ctx.log("thickness parameterisation done")
    df_geom = ablation_geometry_loss(cfg, seeds, rc_train, rc_exact)
    ctx.log("geometry loss done")
    df_lr = ablation_thickness_lr(cfg, seeds, rc_train, rc_exact)
    ctx.log("thickness lr done")
    df_renderer = ablation_renderer_section()

    write_frame(df_mass, "raw", "phase30_mass_normalisation.parquet")
    write_frame(df_param, "raw", "phase30_thickness_parameterisation.parquet")
    write_frame(df_geom, "raw", "phase30_geometry_loss.parquet")
    write_frame(df_lr, "raw", "phase30_thickness_lr.parquet")
    if len(df_renderer):
        write_frame(df_renderer, "raw", "phase30_renderer_ablation.parquet")

    # combined ablation table
    combined = pd.concat([
        summarize(df_mass, ("ablation", "mode", "h"),
                  ["alpha_error_to_limit", "alpha_mean", "peak_amplitude"])
        .rename(columns=lambda c: c if c.startswith("ablation") else f"mass_{c}"),
        summarize(df_param, ("ablation", "mapping", "iterations"),
                  ["psnr", "depth_center_mae", "chamfer", "thickness_h_median",
                   "thickness_h_floor_fraction", "thickness_h_log_std"])
        .rename(columns=lambda c: c if c.startswith("ablation") else f"param_{c}"),
        summarize(df_geom, ("ablation", "variant", "iterations"),
                  ["psnr", "depth_center_mae", "depth_emission_mae", "chamfer", "normal_error_deg"])
        .rename(columns=lambda c: c if c.startswith("ablation") else f"geom_{c}"),
        summarize(df_lr, ("ablation", "lr_thickness", "iterations"),
                  ["psnr", "depth_center_mae", "chamfer", "h_mean_first", "h_mean_final",
                   "h_log_std_final", "h_floor_fraction"])
        .rename(columns=lambda c: c if c.startswith("ablation") else f"lr_{c}"),
    ], ignore_index=True)
    write_frame(combined, "tables", "phase30_ablations.csv")

    # figure: mass normalisation, parameterisation, geometry loss, thickness lr
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    grouped = df_mass.groupby(["mode", "h"])["alpha_error_to_limit"].mean().reset_index()
    for mode, style in (("integrated_density", "o-"), ("constant_peak_density", "s--")):
        sub = grouped[grouped["mode"] == mode]
        axes[0, 0].loglog(sub["h"], np.maximum(sub["alpha_error_to_limit"].to_numpy(), 1e-16),
                          style, label=mode)
    axes[0, 0].set_xlabel("thickness h")
    axes[0, 0].set_ylabel("alpha error to surface limit")
    axes[0, 0].set_title("mass normalisation ablation")
    axes[0, 0].legend(fontsize=7)
    axes[0, 0].grid(alpha=0.3, which="both")

    for mapping, style in (("softplus", "o-"), ("identity", "s--")):
        sub = df_param[df_param["mapping"] == mapping].groupby("iterations")["psnr"].mean()
        axes[0, 1].plot(sub.index, sub.to_numpy(), style, label=mapping)
    axes[0, 1].set_xlabel("iterations")
    axes[0, 1].set_ylabel("PSNR (dB, oracle re-evaluated)")
    axes[0, 1].set_title("thickness parameterisation ablation")
    axes[0, 1].legend(fontsize=7)
    axes[0, 1].grid(alpha=0.3)

    for variant, style in (("with_geometry_loss", "o-"), ("color_only", "s--")):
        sub = df_geom[df_geom["variant"] == variant].groupby("iterations")[
            ["psnr", "depth_center_mae", "chamfer"]].mean()
        axes[1, 0].plot(sub.index, sub["depth_center_mae"], style, label=variant)
    axes[1, 0].set_xlabel("iterations")
    axes[1, 0].set_ylabel("CENTER_PROXY depth MAE")
    axes[1, 0].set_title("geometry loss ablation")
    axes[1, 0].legend(fontsize=7)
    axes[1, 0].grid(alpha=0.3)

    for lr, style in ((0.02, "o-"), (0.1, "s--"), (0.3, "^-")):
        sub = df_lr[df_lr["lr_thickness"] == lr].groupby("iterations")["psnr"].mean()
        axes[1, 1].plot(sub.index, sub.to_numpy(), style, label=f"lr={lr}")
    axes[1, 1].set_xlabel("iterations")
    axes[1, 1].set_ylabel("PSNR (dB)")
    axes[1, 1].set_title("thickness learning-rate ablation (high overlap)")
    axes[1, 1].legend(fontsize=7)
    axes[1, 1].grid(alpha=0.3)
    fig.suptitle("Phase 30 - supporting ablations")
    save_figure(fig, "phase30_ablations.png")

    payload = {
        "experiment": "phase30",
        "seeds": len(seeds),
        "mass_norm_alpha_error_slope_integrated": float(loglog_slope(
            grouped[grouped["mode"] == "integrated_density"].groupby("h")["alpha_error_to_limit"].mean().index,
            grouped[grouped["mode"] == "integrated_density"].groupby("h")["alpha_error_to_limit"].mean().to_numpy())),
        "param_psnr_final": {
            mapping: float(df_param[(df_param["mapping"] == mapping)
                                    & (df_param["iterations"] == df_param["iterations"].max())]["psnr"].mean())
            for mapping in ("softplus", "identity")
        },
        "geom_depth_final": {
            variant: float(df_geom[(df_geom["variant"] == variant)
                                  & (df_geom["iterations"] == df_geom["iterations"].max())]
                           ["depth_center_mae"].mean())
            for variant in ("with_geometry_loss", "color_only")
        },
        "lr_thickness_psnr": {
            f"lr{lr}": float(df_lr[df_lr["lr_thickness"] == lr]["psnr"].mean())
            for lr in sorted(df_lr["lr_thickness"].unique())
        },
        "lr_thickness_h_mean_final": {
            f"lr{lr}": float(df_lr[df_lr["lr_thickness"] == lr]["h_mean_final"].mean())
            for lr in sorted(df_lr["lr_thickness"].unique())
        },
    }
    ctx.finish(payload)
    save_json(LOGS / "phase30_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
