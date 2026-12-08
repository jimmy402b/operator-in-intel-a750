"""Phase 24 - surface limit vs independent surface oracles.

The ``h -> 0`` limit of the family is compared against two independent
references:

* ``slab``   - the closed-form thin-slab limit of the *same* density
               (``alpha = 1 - exp(-Omega * footprint / |cos|)``),
* ``surfel`` - the EGGS / 2DGS surface-event convention (``alpha = opacity *
               footprint``), which agrees at normal incidence and differs at
               grazing angles by construction.

Sweeps: ray-normal angle ``0/15/30/60/75 deg``, four tangent scale pairs, lateral
ray offsets (some rays miss the centre -> footprint < 1 -> scale sensitivity)
and four thicknesses.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd

from .common import LOGS, plt, save_figure, save_json
from .continuous_common import (
    RunContext,
    load_config,
    render_config,
    render_numpy,
    seed_list,
    summarize,
    thickness_values,
    write_frame,
)

from eggs_proto.continuous_types import ContinuousScene, make_continuous
from eggs_proto.continuity_metrics import limit_error
from eggs_proto.surface_limit import ray_angle_deg, slab_surface_render, surfel_surface_render
from eggs_proto.types import Ray


def _offset_rays(
    prim, angle_deg: float, count: int, offset_fraction: float,
    distance: float = 1.0, near: float = 0.05, far: float = 50.0, seed: int = 0,
) -> list[Ray]:
    """Rays at a prescribed angle to the normal, laterally offset by ``offset_fraction * scale``."""
    rng = np.random.default_rng(seed)
    n = np.asarray(prim.normal, dtype=np.float64)
    u = np.asarray(prim.tangent_u, dtype=np.float64)
    v = np.asarray(prim.tangent_v, dtype=np.float64)
    theta = np.radians(float(angle_deg))
    rays: list[Ray] = []
    for i in range(count):
        phi = 2.0 * np.pi * (i / count) + rng.normal(0.0, 0.05)
        d = np.sin(theta) * (np.cos(phi) * u + np.sin(phi) * v) + np.cos(theta) * n
        d = d / np.linalg.norm(d)
        lateral = offset_fraction * (
            np.cos(phi) * prim.scale_u * u + np.sin(phi) * prim.scale_v * v
        )
        origin = np.asarray(prim.center) + lateral - distance * d
        rays.append(Ray(origin=origin, direction=d, near=near, far=far,
                        pixel_id=(i // 5, i % 5)))
    return rays


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 24 surface limit")
    parser.add_argument("--config", default="configs/exp24.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase24", cfg, run_id="phase24_surface_limit")
    ctx.save_config()

    angles = [float(a) for a in cfg.get("angles_deg", [0, 15, 30, 60, 75])]
    scales = [(float(s[0]), float(s[1])) for s in cfg.get("scales", [[0.05, 0.05]])]
    offsets = [float(o) for o in cfg.get("offset_fractions", [0.0, 0.3])]
    h_values = [float(v) for v in cfg.get("thickness_values", [1e-4, 3e-4, 1e-3, 3e-3])]
    seeds = seed_list(cfg)
    count = int(cfg.get("rays_per_case", 8))
    rc = render_config(cfg, mode="exact")
    omega = float(cfg.get("omega", 0.8))
    color = [0.82, 0.31, 0.16]

    rows: list[dict[str, Any]] = []
    for angle in angles:
        for su, sv in scales:
            for offset in offsets:
                for h in h_values:
                    for seed in seeds:
                        prim = make_continuous(
                            center=[0.0, 0.0, 2.0], normal=[0.0, 0.0, 1.0],
                            scale_u=su, scale_v=sv, thickness=h, omega=omega,
                            color=color, primitive_id=0,
                        )
                        rays = _offset_rays(prim, angle, count, offset, seed=seed)
                        scene = ContinuousScene([prim], rays=rays)
                        out = render_numpy(scene, rc, "exact")
                        for i, ray in enumerate(rays):
                            slab = slab_surface_render(scene.primitives, ray)
                            surfel = surfel_surface_render(scene.primitives, ray)
                            continuous = {
                                "color": out["color"][i], "transmittance": out["transmittance"][i],
                                "depth_center": out["depth_center"][i],
                                "depth_emission": out["depth_emission"][i],
                                "normal": out["normal"][i],
                            }
                            err_slab = limit_error(slab, continuous)
                            err_surfel = limit_error(surfel, continuous)
                            rows.append({
                                "angle_deg": angle, "scale_u": su, "scale_v": sv,
                                "offset_fraction": offset, "h": h, "seed": int(seed),
                                "ray": int(i),
                                "cos_angle": float(np.cos(np.radians(angle))),
                                "footprint": float(np.asarray(prim.ray_parameters(ray).footprint)),
                                "angle_measured_deg": ray_angle_deg(prim, ray),
                                "alpha_continuous": float(1.0 - out["transmittance"][i]),
                                "alpha_slab": float(1.0 - slab.transmittance),
                                "alpha_surfel": float(1.0 - surfel.transmittance),
                                "alpha_error_slab": err_slab["alpha_error"],
                                "color_error_slab": err_slab["color_error"],
                                "depth_center_error_slab": err_slab["depth_center_error"],
                                "depth_emission_error_slab": err_slab["depth_emission_error"],
                                "normal_error_slab": err_slab["normal_error_deg"],
                                "alpha_error_surfel": err_surfel["alpha_error"],
                                "color_error_surfel": err_surfel["color_error"],
                                "convention_gap": float(abs((1.0 - slab.transmittance)
                                                            - (1.0 - surfel.transmittance))),
                            })
    df = pd.DataFrame(rows)
    write_frame(df, "raw", "phase24_records.parquet")

    metrics = ["alpha_error_slab", "color_error_slab", "depth_center_error_slab",
               "depth_emission_error_slab", "normal_error_slab", "alpha_error_surfel",
               "color_error_surfel", "convention_gap", "footprint"]
    summary = summarize(df, ("angle_deg", "scale_u", "scale_v", "offset_fraction", "h"), metrics)
    write_frame(summary, "tables", "phase24_surface_limit.csv")

    # per-angle / per-h headline numbers for the report
    headline = {}
    for angle in angles:
        sub = df[(df["angle_deg"] == angle) & (df["h"] == min(h_values))]
        headline[f"alpha_error_slab_deg{int(angle)}"] = float(sub["alpha_error_slab"].mean())
        headline[f"alpha_error_surfel_deg{int(angle)}"] = float(sub["alpha_error_surfel"].mean())
        headline[f"convention_gap_deg{int(angle)}"] = float(sub["convention_gap"].mean())
    for angle in (0.0, 60.0, 75.0):
        hset = sorted(h_values)
        errs = [float(df[(df["angle_deg"] == angle) & (df["h"] == h)]["alpha_error_slab"].mean())
                for h in hset]
        if len(hset) > 1:
            slope = float(np.polyfit(np.log(hset), np.log(np.maximum(errs, 1e-16)), 1)[0])
            headline[f"alpha_slab_slope_deg{int(angle)}"] = slope
    ctx.log(f"phase24 head line: {headline}")

    # ---------------- figure ---------------- #
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))
    sub0 = df[(df["h"] == min(h_values)) & (df["offset_fraction"] == 0.0) & (df["scale_u"] == 0.05)]
    ang = sorted(df["angle_deg"].unique())
    axes[0].plot(ang, [sub0[sub0["angle_deg"] == a]["alpha_error_slab"].mean() for a in ang],
                 "o-", label="vs slab oracle")
    axes[0].plot(ang, [sub0[sub0["angle_deg"] == a]["alpha_error_surfel"].mean() for a in ang],
                 "s--", label="vs surfel oracle (2DGS convention)")
    axes[0].plot(ang, [sub0[sub0["angle_deg"] == a]["convention_gap"].mean() for a in ang],
                 "^:", color="gray", label="slab-vs-surfel convention gap")
    axes[0].set_xlabel("angle to normal (deg)")
    axes[0].set_ylabel("alpha error")
    axes[0].set_yscale("log")
    axes[0].set_title("surface limit vs oracles (h = %.0e)" % min(h_values))
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3, which="both")

    for angle in (0.0, 60.0, 75.0):
        grouped = df[(df["angle_deg"] == angle) & (df["offset_fraction"] == 0.0) & (df["scale_u"] == 0.05)
                     ].groupby("h")["alpha_error_slab"].mean()
        axes[1].loglog(grouped.index, np.maximum(grouped.to_numpy(), 1e-16), "o-", label=f"{int(angle)} deg")
    axes[1].set_xlabel("thickness h")
    axes[1].set_ylabel("alpha error to slab limit")
    axes[1].set_title("h sensitivity (slope ~ 2)")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3, which="both")

    for offset, style in ((0.0, "o-"), (0.3, "s--")):
        grouped = df[(df["h"] == 1e-3) & (df["offset_fraction"] == offset)].groupby("scale_u")[
            "alpha_error_slab"].mean()
        axes[2].loglog(grouped.index, np.maximum(grouped.to_numpy(), 1e-16), style, label=f"offset {offset}")
    axes[2].set_xlabel("tangent scale s_u")
    axes[2].set_ylabel("alpha error to slab limit (h = 1e-3)")
    axes[2].set_title("scale sensitivity")
    axes[2].legend(fontsize=7)
    axes[2].grid(alpha=0.3, which="both")
    fig.suptitle("Phase 24 - numerical surface limit")
    save_figure(fig, "phase24_surface_limit.png")

    payload = {
        "experiment": "phase24",
        "n_records": int(len(df)),
        "angles_deg": angles,
        "scales": scales,
        "offset_fractions": offsets,
        "thickness_values": h_values,
        "seeds": len(seeds),
        "headline": headline,
        "alpha_error_slab_max": float(df["alpha_error_slab"].max()),
        "alpha_error_surfel_max": float(df["alpha_error_surfel"].max()),
    }
    ctx.finish(payload)
    save_json(LOGS / "phase24_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
