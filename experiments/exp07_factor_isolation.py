"""Phase 7 - factor isolation.

Six families share one palette per seed; only the target factor changes.
The experiment answers, per family and per ray/image:

1. is interval overlap a *necessary* condition for colour error?
2. does an event-inside-volume interaction produce error independently?
3. how large is the single-Gaussian depth floor under each depth convention?
4. does the adaptive correction still help once the depth convention is fixed?

Outputs
-------
``results/raw/phase7_records.parquet``
``results/tables/phase7_by_class.csv`` / ``phase7_depth_by_convention.csv``
``results/figures/phase7_factor_isolation.png`` / ``phase7_depth_conventions.png``
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    FIGURES,
    RAW,
    TABLES,
    RunContext,
    build_render_config,
    load_config,
    plt,
    save_figure,
    save_json,
    write_table,
)

from eggs_proto.buffers import render_buffers
from eggs_proto.camera import Camera
from eggs_proto.depth_conventions import DepthConvention, compute_depth_metrics, oracle_center_proxy_target
from eggs_proto.factor_scenes import FACTOR_CLASSES, factor_scene_1d, factor_scene_2d
from eggs_proto.metrics import alpha_error, depth_mae, normal_angular_error, psnr, rgb_mse, spearman
from eggs_proto.render_core import RayBatch, render_rays


def camera_for(res: tuple[int, int], distance: float, fov: float) -> Camera:
    return Camera(
        position=np.zeros(3),
        target=np.array([0.0, 0.0, distance]),
        width=res[1],
        height=res[0],
        fov_deg=fov,
        near=0.05,
        far=50.0,
    )


def run_1d(cls: str, seed: int, cfg: Any) -> dict[str, Any]:
    scene = factor_scene_1d(cls, seed)
    batch = RayBatch.from_rays(scene.rays, cfg)
    oracle = render_rays(scene, batch, "oracle", cfg)
    fast = render_rays(scene, batch, "fast", cfg)
    adaptive = render_rays(scene, batch, "adaptive", cfg)
    record: dict[str, Any] = {
        "class": cls,
        "seed": int(seed),
        "mode": "1d",
        "n_primitives": scene.n_primitives,
        "n_volumes": len(scene.gaussians_3d),
        "n_surfels": len(scene.surfels_2d),
        "risk": float(adaptive.risk[0]),
        "adaptive_expensive": bool(adaptive.expensive[0]),
        "fast_color_l2": float(np.linalg.norm(fast.color.numpy()[0] - oracle.color.numpy()[0])),
        "adaptive_color_l2": float(np.linalg.norm(adaptive.color.numpy()[0] - oracle.color.numpy()[0])),
        "fast_transmittance": abs(float(fast.transmittance[0]) - float(oracle.transmittance[0])),
        "adaptive_transmittance": abs(float(adaptive.transmittance[0]) - float(oracle.transmittance[0])),
        "oracle_transmittance": float(oracle.transmittance[0]),
    }
    # depth under both conventions (CENTER_PROXY is defined for every renderer)
    dc_fast = fast.depth_center.numpy()[0]
    dc_oracle = oracle.depth_center.numpy()[0]
    dc_adaptive = adaptive.depth_center.numpy()[0]
    em_oracle = oracle.depth.numpy()[0]
    em_adaptive = adaptive.depth.numpy()[0]
    record.update(
        {
            "depth_center_fast": float(dc_fast),
            "depth_center_oracle": float(dc_oracle),
            "depth_center_adaptive": float(dc_adaptive),
            "depth_emission_oracle": float(em_oracle),
            "depth_emission_adaptive": float(em_adaptive),
            "depth_center_error_fast": abs(dc_fast - dc_oracle),
            "depth_center_error_adaptive": abs(dc_adaptive - dc_oracle),
            # EMISSION_MOMENT is only defined where the adaptive path actually
            # integrated the radiation (cheap components use the centre proxy)
            "depth_emission_error_adaptive": (
                abs(em_adaptive - em_oracle) if bool(adaptive.expensive[0]) else float("nan")
            ),
            "n_emission_rays": int(bool(adaptive.expensive[0])),
            # convention gap of the oracle itself (isolation baseline)
            "convention_gap": abs(dc_oracle - em_oracle),
        }
    )
    return record


def run_2d(cls: str, seed: int, cfg: Any, camera: Camera) -> dict[str, Any]:
    scene = factor_scene_2d(cls, seed, camera)
    oracle = render_buffers(scene, "oracle", cfg)
    fast = render_buffers(scene, "fast", cfg)
    adaptive = render_buffers(scene, "adaptive", cfg)
    covered = (1.0 - oracle["transmittance"]) >= 0.05
    dmask = covered & np.isfinite(oracle["depth"])
    nmask = np.linalg.norm(oracle["normal"], axis=-1) > 1e-8
    record: dict[str, Any] = {
        "class": cls,
        "seed": int(seed),
        "mode": "2d",
        "n_primitives": scene.n_primitives,
        "n_volumes": len(scene.gaussians_3d),
        "n_surfels": len(scene.surfels_2d),
        "risk_mean": float(np.mean(adaptive["risk"])),
        "adaptive_expensive_ratio": float(np.mean(adaptive["expensive"])),
        "fast_mse": rgb_mse(fast["color"], oracle["color"]),
        "adaptive_mse": rgb_mse(adaptive["color"], oracle["color"]),
        "fast_psnr": psnr(fast["color"], oracle["color"]),
        "adaptive_psnr": psnr(adaptive["color"], oracle["color"]),
        "fast_alpha_error": alpha_error(fast["transmittance"], oracle["transmittance"]),
        "adaptive_alpha_error": alpha_error(adaptive["transmittance"], oracle["transmittance"]),
        "fast_normal_error": normal_angular_error(fast["normal"], oracle["normal"], nmask),
        "adaptive_normal_error": normal_angular_error(adaptive["normal"], oracle["normal"], nmask),
        "covered_fraction": float(covered.mean()),
    }
    # depth under both conventions
    center_pred = fast["depth_center"]
    center_ref = oracle["depth_center"]
    dc_eval = compute_depth_metrics(center_pred, center_ref, DepthConvention.CENTER_PROXY, dmask)
    record.update(
        {
            "depth_center_mae_fast": dc_eval["depth_mae"],
            "depth_center_rmse_fast": dc_eval["depth_rmse"],
            "depth_center_mae_adaptive": compute_depth_metrics(
                adaptive["depth_center"], center_ref, DepthConvention.CENTER_PROXY, dmask
            )["depth_mae"],
            "depth_emission_mae_adaptive": compute_depth_metrics(
                adaptive["depth_emission"],
                oracle["depth"],
                DepthConvention.EMISSION_MOMENT,
                dmask & (adaptive["expensive"] > 0.5),
            )["depth_mae"],
            "n_emission_rays": int(np.sum(dmask & (adaptive["expensive"] > 0.5))),
            "depth_center_target_mae_adaptive": compute_depth_metrics(
                adaptive["depth_center"], center_ref, DepthConvention.CENTER_PROXY, dmask
            )["depth_mae"],
            "depth_emission_oracle_center_gap": compute_depth_metrics(
                oracle["depth"], center_ref, DepthConvention.CENTER_PROXY, dmask
            )["depth_mae"],
        }
    )
    return record


def make_figures(records: list[dict[str, Any]]) -> None:
    df = pd.DataFrame(records)
    classes = list(FACTOR_CLASSES)
    df1 = df[df["mode"] == "1d"]
    df2 = df[df["mode"] == "2d"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    width = 0.35
    xs = np.arange(len(classes))
    for k, (mode, colour) in enumerate((("fast", "tab:red"), ("adaptive", "tab:blue"))):
        values_1d = [df1[df1["class"] == c][f"{mode}_color_l2"].mean() for c in classes]
        values_2d = [np.sqrt(max(df2[df2["class"] == c][f"{mode}_mse"].mean(), 1e-30)) for c in classes]
        axes[0].bar(xs + (k - 0.5) * width, values_1d, width=width, color=colour, label=mode)
        axes[1].bar(xs + (k - 0.5) * width, values_2d, width=width, color=colour, label=mode)
    for ax, title in ((axes[0], "Phase 7: 1-D ray colour error by factor"), (axes[1], "Phase 7: 2-D image RMSE by factor")):
        ax.set_xticks(xs)
        ax.set_xticklabels([c.replace("_", "\n") for c in classes], fontsize=6)
        ax.set_yscale("log")
        ax.set_ylabel("error vs oracle")
        ax.legend(fontsize=8)
        ax.set_title(title, fontsize=9)
    save_figure(fig, "phase7_factor_isolation.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    dc_1d = [df1[df1["class"] == c]["depth_center_error_fast"].mean() for c in classes]
    em_1d = [df1[df1["class"] == c]["depth_emission_error_adaptive"].mean() for c in classes]
    gap_1d = [df1[df1["class"] == c]["convention_gap"].mean() for c in classes]
    axes[0].bar(xs - 0.25, dc_1d, width=0.25, color="tab:gray", label="fast CENTER_PROXY")
    axes[0].bar(xs, gap_1d, width=0.25, color="tab:green", label="oracle convention gap")
    axes[0].bar(xs + 0.25, em_1d, width=0.25, color="tab:blue", label="adaptive EMISSION_MOMENT")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([c.replace("_", "\n") for c in classes], fontsize=6)
    axes[0].set_ylabel("depth error (world units)")
    axes[0].set_title("Phase 7: 1-D depth floor per convention", fontsize=9)
    axes[0].legend(fontsize=7)
    dc_2d = [df2[df2["class"] == c]["depth_center_mae_fast"].mean() for c in classes]
    dt_2d = [df2[df2["class"] == c]["depth_emission_oracle_center_gap"].mean() for c in classes]
    axes[1].bar(xs - 0.2, dc_2d, width=0.4, color="tab:gray", label="fast vs oracle CENTER_PROXY")
    axes[1].bar(xs + 0.2, dt_2d, width=0.4, color="tab:green", label="oracle emission vs center")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([c.replace("_", "\n") for c in classes], fontsize=6)
    axes[1].set_ylabel("depth MAE")
    axes[1].set_title("Phase 7: 2-D depth floors", fontsize=9)
    axes[1].legend(fontsize=7)
    save_figure(fig, "phase7_depth_conventions.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--instances", type=int, default=0, help="debug override")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    render_cfg = build_render_config(cfg)
    run = RunContext("phase7", cfg, run_id="phase7", seed=int(cfg.get("seed_base", 7000)))
    run.save_config()
    run.log(f"phase 7 start: {render_cfg.as_dict()}")

    classes = [c for c in cfg.get("classes", list(FACTOR_CLASSES)) if c in FACTOR_CLASSES]
    n_instances = int(args.instances or cfg.get("n_instances", 100))
    modes = cfg.get("modes", ["1d", "2d"])
    res = tuple(cfg.get("resolution", [32, 32]))
    camera = camera_for(res, float(cfg.get("camera_distance", 2.0)), float(cfg.get("fov_deg", 40.0)))
    seed_base = int(cfg.get("seed_base", 7000))

    records: list[dict[str, Any]] = []
    started = time.time()
    for ci, cls in enumerate(classes):
        for inst in range(n_instances):
            seed = seed_base + ci * 10_000 + inst * 131
            if "1d" in modes:
                records.append(run_1d(cls, seed, render_cfg))
            if "2d" in modes:
                records.append(run_2d(cls, seed, render_cfg, camera))
        run.log(f"{cls}: {n_instances} instances done ({time.time() - started:.0f}s)")

    parquet_path = write_table(records, RAW / "phase7_records.parquet")
    write_table(records, RAW / "phase7_records.csv")
    df = pd.read_parquet(parquet_path)

    # ---- tables ---------------------------------------------------------- #
    rows_1d = []
    for cls, sub in df[df["mode"] == "1d"].groupby("class"):
        rows_1d.append(
            {
                "class": cls,
                "n": int(len(sub)),
                "fast_color_l2": float(sub["fast_color_l2"].mean()),
                "adaptive_color_l2": float(sub["adaptive_color_l2"].mean()),
                "fast_transmittance": float(sub["fast_transmittance"].mean()),
                "depth_center_error_fast": float(sub["depth_center_error_fast"].mean()),
                "depth_center_error_adaptive": float(sub["depth_center_error_adaptive"].mean()),
                "depth_emission_error_adaptive": float(sub["depth_emission_error_adaptive"].mean()),
                "oracle_convention_gap": float(sub["convention_gap"].mean()),
                "risk_mean": float(sub["risk"].mean()),
                "adaptive_expensive_ratio": float(sub["adaptive_expensive"].mean()),
                "spearman_risk_error": spearman(sub["risk"].to_numpy(), sub["fast_color_l2"].to_numpy()),
            }
        )
    write_table(rows_1d, TABLES / "phase7_by_class_1d.csv")

    rows_2d = []
    for cls, sub in df[df["mode"] == "2d"].groupby("class"):
        rows_2d.append(
            {
                "class": cls,
                "n": int(len(sub)),
                "fast_mse": float(sub["fast_mse"].mean()),
                "adaptive_mse": float(sub["adaptive_mse"].mean()),
                "fast_psnr": float(sub["fast_psnr"].mean()),
                "adaptive_psnr": float(sub["adaptive_psnr"].mean()),
                "fast_alpha_error": float(sub["fast_alpha_error"].mean()),
                "fast_normal_error": float(sub["fast_normal_error"].mean()),
                "depth_center_mae_fast": float(sub["depth_center_mae_fast"].mean()),
                "depth_center_mae_adaptive": float(sub["depth_center_mae_adaptive"].mean()),
                "depth_emission_mae_adaptive": float(sub["depth_emission_mae_adaptive"].mean()),
                "oracle_emission_vs_center_gap": float(sub["depth_emission_oracle_center_gap"].mean()),
                "risk_mean": float(sub["risk_mean"].mean()),
                "adaptive_expensive_ratio": float(sub["adaptive_expensive_ratio"].mean()),
            }
        )
    write_table(rows_2d, TABLES / "phase7_by_class_2d.csv")

    depth_rows = []
    for convention, column in (
        ("CENTER_PROXY (fast)", "depth_center_mae_fast"),
        ("CENTER_PROXY (adaptive)", "depth_center_mae_adaptive"),
        ("EMISSION_MOMENT (adaptive)", "depth_emission_mae_adaptive"),
    ):
        sub = df[df["mode"] == "2d"]
        for cls, group in sub.groupby("class"):
            depth_rows.append(
                {
                    "convention": convention,
                    "class": cls,
                    "n": int(group[column].notna().sum()),
                    "depth_mae_mean": float(group[column].mean()),
                    "depth_mae_std": float(group[column].std()),
                }
            )
    write_table(depth_rows, TABLES / "phase7_depth_by_convention.csv")

    make_figures(records)

    # ---- headline questions --------------------------------------------- #
    d1 = df[df["mode"] == "1d"]
    overlap_classes = ["volume_volume_overlap", "full_mixed"]
    non_overlap_classes = ["single_volume", "separated_volumes", "event_inside_volume", "surface_only"]
    def _mean(cls_list: list[str], column: str) -> float:
        return float(d1[d1["class"].isin(cls_list)][column].mean())

    summary = {
        "n_records": len(records),
        "n_instances": n_instances,
        "classes": classes,
        "questions": {
            "overlap_error_1d": _mean(overlap_classes, "fast_color_l2"),
            "non_overlap_error_1d": _mean(non_overlap_classes, "fast_color_l2"),
            "separated_volumes_error_1d": float(d1[d1["class"] == "separated_volumes"]["fast_color_l2"].mean()),
            "single_volume_color_error_1d": float(d1[d1["class"] == "single_volume"]["fast_color_l2"].mean()),
            "event_inside_volume_error_1d": float(d1[d1["class"] == "event_inside_volume"]["fast_color_l2"].mean()),
            "surface_only_error_1d": float(d1[d1["class"] == "surface_only"]["fast_color_l2"].mean()),
            "adaptive_gain_overlap_1d": float(
                1.0 - _mean(overlap_classes, "adaptive_color_l2") / max(_mean(overlap_classes, "fast_color_l2"), 1e-12)
            ),
            "single_volume_depth_center_floor_1d": float(
                d1[d1["class"] == "single_volume"]["depth_center_error_fast"].mean()
            ),
            "single_volume_convention_gap_1d": float(d1[d1["class"] == "single_volume"]["convention_gap"].mean()),
            "adaptive_gain_under_center_convention_1d": float(
                d1[d1["class"].isin(overlap_classes)]["depth_center_error_adaptive"].mean()
            ),
            "fast_depth_center_error_overlap_1d": float(
                d1[d1["class"].isin(overlap_classes)]["depth_center_error_fast"].mean()
            ),
        },
        "render_config": render_cfg.as_dict(),
    }
    save_json(RAW.parent / "logs" / "phase7_summary.json", summary)
    run.finish(summary)
    run.log(f"phase 7 done in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
