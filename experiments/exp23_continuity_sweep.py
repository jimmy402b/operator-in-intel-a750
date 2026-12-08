"""Phase 23 - thickness continuity sweep (v0.4).

For five scene classes (single surface, thin shell, finite volume,
surface-volume overlap, near-depth multiple primitives) the *same* geometry is
rendered for seven thicknesses ``1e-1 ... 1e-4`` and 20 seeds.  The sweep is one
continuous family: nothing switches a type bit, only ``h`` changes.

Outputs
-------
raw/phase23_records.parquet   one row per (scene, h, seed): aggregates, gradient
                              norms, quadrature samples, NaN / overflow counts
raw/phase23_rays.parquet      per-ray colour / alpha / depth / normal
raw/phase23_steps.parquet     adjacent-h step errors (colour, alpha, depth, grad)
raw/phase23_limit.parquet     distance to the closed-form surface limit
tables/phase23_summary.csv    mean/std per (scene, h)
tables/phase23_continuity.csv adjacent-h step errors per scene
tables/phase23_convergence.csv  log-log order of the surface-limit error
figures/phase23_thickness_curves.png, phase23_convergence.png
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd
import torch

from .continuous_common import (
    RunContext,
    aggregate_render,
    flatten_gradients,
    gradient_of_functional,
    load_config,
    max_amplitude,
    overflow_count,
    render_config,
    render_numpy,
    resolution_grid,
    seed_list,
    summarize,
    thickness_values,
    write_frame,
)
from .common import LOGS, plt, save_figure, save_json

from eggs_proto.continuity_metrics import (
    alpha_step_error,
    color_step_error,
    depth_step_error,
    gradient_step_error,
    limit_error,
    loglog_slope,
    transmittance_step_error,
)
from eggs_proto.continuous_types import phase23_scene
from eggs_proto.surface_limit import slab_surface_render

SURFACE_SCENES = ("single_surface", "thin_shell")


def _pair_rows(
    frame: pd.DataFrame,
    metric: str,
    keys: tuple[str, ...] = ("h_a", "h_b"),
) -> pd.DataFrame:
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 23 thickness continuity sweep")
    parser.add_argument("--config", default="configs/exp23.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase23", cfg, run_id="phase23_continuity_sweep")
    ctx.save_config()

    h_values = thickness_values(cfg)
    scenes = list(cfg["scenes"])
    seeds = seed_list(cfg)
    n_rays = int(cfg.get("n_rays", 36))
    rc = render_config(cfg, mode="exact")
    res = resolution_grid(cfg)[0]

    records: list[dict[str, Any]] = []
    ray_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    limit_rows: list[dict[str, Any]] = []
    grad_cache: dict[tuple[str, int, float], dict[str, np.ndarray]] = {}

    for kind in scenes:
        for seed in seeds:
            base = phase23_scene(kind, seed, n_rays=n_rays)
            renders: dict[float, dict[str, np.ndarray]] = {}
            ctx.log(f"{kind} seed={seed}: {base.n_primitives} primitives, {len(base.rays)} rays")
            for h in h_values:
                scene = base.with_primitives([p.with_thickness(float(h)) for p in base.primitives])
                out = render_numpy(scene, rc, "exact")
                renders[float(h)] = out
                grads = gradient_of_functional(scene, rc)
                grad_cache[(kind, seed, float(h))] = grads
                gnorm = float(np.linalg.norm(flatten_gradients(grads)))
                row = {
                    "scene": kind, "seed": int(seed), "h": float(h), "log10_h": float(np.log10(h)),
                    "n_primitives": int(scene.n_primitives),
                    "grad_norm": gnorm,
                    "max_amplitude": max_amplitude(scene),
                    "overflow_count": overflow_count(scene),
                    **aggregate_render(out),
                }
                for name, value in grads.items():
                    row[f"grad_norm_{name}"] = float(np.linalg.norm(value))
                records.append(row)

                for i in range(len(scene.rays)):
                    center = np.zeros(3)  # placeholder; per-ray data below
                    ray_rows.append({
                        "scene": kind, "seed": int(seed), "h": float(h), "ray": int(i),
                        "color_r": float(out["color"][i, 0]),
                        "color_g": float(out["color"][i, 1]),
                        "color_b": float(out["color"][i, 2]),
                        "alpha": float(1.0 - out["transmittance"][i]),
                        "transmittance": float(out["transmittance"][i]),
                        "depth_center": float(out["depth_center"][i]),
                        "depth_emission": float(out["depth_emission"][i]),
                        "normal_x": float(out["normal"][i, 0]),
                        "normal_y": float(out["normal"][i, 1]),
                        "normal_z": float(out["normal"][i, 2]),
                    })

                if kind in SURFACE_SCENES:
                    per_ray = []
                    for i, ray in enumerate(scene.rays):
                        surf = slab_surface_render(scene.primitives, ray)
                        continuous = {key: out[key][i] for key in
                                      ("color", "transmittance", "depth_center", "depth_emission", "normal")}
                        err = limit_error(surf, {k: np.asarray(v) for k, v in continuous.items()})
                        per_ray.append(err)
                    limit_rows.append({
                        "scene": kind, "seed": int(seed), "h": float(h),
                        "alpha_error": float(np.mean([e["alpha_error"] for e in per_ray])),
                        "alpha_error_max": float(np.max([e["alpha_error"] for e in per_ray])),
                        "color_error": float(np.mean([e["color_error"] for e in per_ray])),
                        "depth_center_error": float(np.mean([e["depth_center_error"] for e in per_ray])),
                        "depth_emission_error": float(np.mean([e["depth_emission_error"] for e in per_ray])),
                        "normal_error_deg": float(np.mean([e["normal_error_deg"] for e in per_ray])),
                    })

            # adjacent-h step errors for this seed
            for h_a, h_b in zip(h_values[:-1], h_values[1:]):
                a = renders[float(h_a)]
                b = renders[float(h_b)]
                grads_a = grad_cache[(kind, seed, float(h_a))]
                grads_b = grad_cache[(kind, seed, float(h_b))]
                step = {
                    "scene": kind, "seed": int(seed), "h_a": float(h_a), "h_b": float(h_b),
                    "log10_h_ratio": float(abs(np.log10(h_a) - np.log10(h_b))),
                    **{f"dcolor_{k}": v for k, v in color_step_error(a, b).items()},
                    **{f"dalpha_{k}": v for k, v in alpha_step_error(a, b).items()},
                    **{f"dT_{k}": v for k, v in transmittance_step_error(a, b).items()},
                    "ddepth_center_max": depth_step_error(a, b, "depth_center")["max"],
                    "ddepth_emission_max": depth_step_error(a, b, "depth_emission")["max"],
                    **{f"dgrad_{k}": v for k, v in gradient_step_error(grads_a, grads_b).items()},
                }
                step_rows.append(step)

    df_records = pd.DataFrame(records)
    df_rays = pd.DataFrame(ray_rows)
    df_steps = pd.DataFrame(step_rows)
    df_limit = pd.DataFrame(limit_rows)
    write_frame(df_records, "raw", "phase23_records.parquet")
    write_frame(df_rays, "raw", "phase23_rays.parquet")
    write_frame(df_steps, "raw", "phase23_steps.parquet")
    if len(df_limit):
        write_frame(df_limit, "raw", "phase23_limit.parquet")

    agg_metrics = [
        "color_mean", "alpha_mean", "alpha_std", "depth_center_mean", "depth_emission_mean",
        "depth_gap_mean", "grad_norm", "max_amplitude", "quadrature_mean", "overflow_count",
        "nan_count", "color_l2_mean",
    ]
    summary = summarize(df_records, ("scene", "h"), agg_metrics)
    write_frame(summary, "tables", "phase23_summary.csv")

    step_metrics = [c for c in df_steps.columns
                    if c.startswith(("dcolor_", "dalpha_", "dT_", "ddepth_", "dgrad_"))]
    continuity = summarize(df_steps, ("scene", "h_a", "h_b"), step_metrics)
    write_frame(continuity, "tables", "phase23_continuity.csv")

    # convergence order of the surface-limit error (surface scenes only)
    convergence_rows = []
    for kind in SURFACE_SCENES:
        for seed in seeds:
            sub = df_limit[(df_limit["scene"] == kind) & (df_limit["seed"] == seed)]
            if len(sub) < 3:
                continue
            h_sub = sub["h"].to_numpy()
            for metric in ("alpha_error", "color_error", "depth_center_error", "depth_emission_error"):
                convergence_rows.append({
                    "scene": kind, "seed": int(seed), "metric": metric,
                    "slope": loglog_slope(h_sub, sub[metric].to_numpy()),
                    "error_at_h_max": float(sub[sub["h"] == h_sub.max()][metric].iloc[0]),
                    "error_at_h_min": float(sub[sub["h"] == h_sub.min()][metric].iloc[0]),
                })
    df_conv = pd.DataFrame(convergence_rows)
    if len(df_conv):
        write_frame(df_conv, "tables", "phase23_convergence.csv")

    # ---------------- figures ---------------- #
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(scenes), 2)))
    for idx, kind in enumerate(scenes):
        sub = summary[summary["scene"] == kind]
        axes[0, 0].plot(sub["h"], sub["alpha_mean_mean"], "o-", color=colors[idx], label=kind)
        axes[0, 1].plot(sub["h"], sub["color_mean_mean"], "o-", color=colors[idx], label=kind)
        axes[1, 0].plot(sub["h"], sub["depth_center_mean_mean"], "o-", color=colors[idx])
        axes[1, 1].plot(sub["h"], sub["depth_emission_mean_mean"], "o-", color=colors[idx])
    axes[0, 0].set_ylabel("alpha coverage")
    axes[0, 1].set_ylabel("mean colour")
    axes[1, 0].set_ylabel("CENTER_PROXY depth")
    axes[1, 1].set_ylabel("EMISSION_MOMENT depth")
    for ax in axes.ravel():
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("thickness h (surface ← → volume)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle("Phase 23 - one continuous h sweep (no type switch)")
    save_figure(fig, "phase23_thickness_curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for idx, kind in enumerate(SURFACE_SCENES):
        sub = df_limit[df_limit["scene"] == kind]
        grouped = sub.groupby("h")[["alpha_error", "color_error", "depth_center_error"]].mean()
        axes[0].loglog(grouped.index, grouped["alpha_error"], "o-", color=colors[idx],
                       label=f"{kind} (alpha)")
        axes[0].loglog(grouped.index, grouped["color_error"], "s--", color=colors[idx],
                       label=f"{kind} (colour)")
        steps = df_steps[df_steps["scene"] == kind].groupby("h_b")[[
            "dcolor_max", "dalpha_max", "dgrad_rel_l2"]].mean()
        axes[1].loglog(steps.index, steps["dcolor_max"], "o-", color=colors[idx], label=f"{kind} dcolour")
        axes[1].loglog(steps.index, steps["dalpha_max"], "s--", color=colors[idx], label=f"{kind} dalpha")
    axes[0].set_xlabel("thickness h")
    axes[0].set_ylabel("error to surface limit")
    axes[0].set_title("log-log convergence (slope ~ h^2)")
    axes[1].set_xlabel("thickness h (smaller side of the step)")
    axes[1].set_ylabel("max adjacent-h step error")
    axes[1].set_title("step error vs h")
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.suptitle("Phase 23 - surface limit and step-wise continuity")
    save_figure(fig, "phase23_convergence.png")

    summary_json = {
        "experiment": "phase23",
        "n_records": int(len(df_records)),
        "scenes": scenes,
        "thickness_values": h_values,
        "seeds": len(seeds),
        "alpha_step_max": float(df_steps["dalpha_max"].max()) if len(df_steps) else float("nan"),
        "color_step_max": float(df_steps["dcolor_max"].max()) if len(df_steps) else float("nan"),
        "grad_step_cosine_min": float(df_steps["dgrad_cosine"].min()) if len(df_steps) else float("nan"),
        "overflow_total": int(df_records["overflow_count"].sum()),
        "nan_total": int(df_records["nan_count"].sum()),
        "limit_slope_mean": (
            float(df_conv[df_conv["metric"] == "alpha_error"]["slope"].mean())
            if len(df_conv) else float("nan")
        ),
    }
    ctx.finish(summary_json)
    save_json(LOGS / "phase23_summary.json", summary_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
