"""Phase 1b / budget sweep: quality versus expensive-ray fraction.

For a fixed scene set we sweep the adaptive renderer's risk threshold and
record (real error vs oracle, expensive-ray fraction, quadrature samples).
That yields the speed/quality Pareto curve used in the go/no-go decision.

Outputs
-------
``results/raw/phase5_budget_records.parquet``
``results/tables/phase5_budget_summary.csv``
``results/figures/phase5_budget_pareto.png``
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import (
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
from eggs_proto.metrics import alpha_error, depth_mae, psnr, rgb_mse
from eggs_proto.render_core import RenderConfig
from eggs_proto.scene_gen import PHASE2_CLASSES, phase2_scene


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--instances", type=int, default=0, help="debug override")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    base_render = build_render_config(cfg)
    run = RunContext("phase5_budget", cfg, run_id="budget", seed=int(cfg.get("seed_base", 5000)))
    run.save_config()

    classes = cfg.get("classes", list(PHASE2_CLASSES))
    seeds_per_group = int(args.instances or cfg.get("seeds_per_group", 10))
    thresholds = [float(t) for t in cfg.get("thresholds", [0.001, 0.02, 0.1, 0.5, 1.0])]
    width, height = tuple(cfg.get("resolution", [32, 32]))
    fov = float(cfg.get("fov_deg", 40.0))
    distance = float(cfg.get("camera_distance", 2.0))
    seed_base = int(cfg.get("seed_base", 5000))

    records: list[dict[str, Any]] = []
    started = time.time()

    for ci, cls in enumerate(classes):
        camera = Camera(
            position=np.zeros(3),
            target=np.array([0.0, 0.0, distance]),
            width=width,
            height=height,
            fov_deg=fov,
            near=0.05,
            far=50.0,
        )
        for s in range(seeds_per_group):
            seed = seed_base + ci * 10_000 + s * 337
            scene = phase2_scene(cls, seed, camera)
            oracle = render_buffers(scene, "oracle", base_render)
            fast = render_buffers(scene, "fast", base_render)
            fast_row = {
                "class": cls,
                "seed": int(seed),
                "threshold": float("nan"),
                "renderer": "fast",
                "mse": rgb_mse(fast["color"], oracle["color"]),
                "psnr": psnr(fast["color"], oracle["color"]),
                "depth_mae": depth_mae(fast["depth"], oracle["depth"], (1 - oracle["transmittance"]) >= 0.05),
                "alpha_error": alpha_error(fast["transmittance"], oracle["transmittance"]),
                "expensive_ray_ratio": 0.0,
                "samples_mean": float(fast["n_samples"].mean()),
                "oracle_samples_mean": float(oracle["n_samples"].mean()),
                "oracle_mse": 0.0,
            }
            records.append(fast_row)
            for threshold in thresholds:
                render = RenderConfig(**{**base_render.as_dict(), "risk_threshold": float(threshold)})
                adaptive = render_buffers(scene, "adaptive", render)
                records.append(
                    {
                        "class": cls,
                        "seed": int(seed),
                        "threshold": threshold,
                        "renderer": "adaptive",
                        "mse": rgb_mse(adaptive["color"], oracle["color"]),
                        "psnr": psnr(adaptive["color"], oracle["color"]),
                        "depth_mae": depth_mae(
                            adaptive["depth"], oracle["depth"], (1 - oracle["transmittance"]) >= 0.05
                        ),
                        "alpha_error": alpha_error(adaptive["transmittance"], oracle["transmittance"]),
                        "expensive_ray_ratio": float(adaptive["expensive"].mean()),
                        "samples_mean": float(adaptive["n_samples"].mean()),
                        "oracle_samples_mean": float(oracle["n_samples"].mean()),
                        "oracle_mse": 0.0,
                    }
                )
        run.log(f"{cls}: {seeds_per_group} scenes swept ({time.time() - started:.0f}s)")

    parquet_path = write_table(records, RAW / "phase5_budget_records.parquet")
    write_table(records, RAW / "phase5_budget_records.csv")
    df = pd.read_parquet(parquet_path)

    summary_rows = []
    for (cls, renderer, threshold), sub in df.groupby(["class", "renderer", "threshold"], dropna=False):
        summary_rows.append(
            {
                "class": cls,
                "renderer": renderer,
                "threshold": threshold,
                "n": int(len(sub)),
                "mse_mean": float(sub["mse"].mean()),
                "psnr_mean": float(sub["psnr"].mean()),
                "depth_mae_mean": float(sub["depth_mae"].mean()),
                "alpha_error_mean": float(sub["alpha_error"].mean()),
                "expensive_ray_ratio": float(sub["expensive_ray_ratio"].mean()),
                "samples_mean": float(sub["samples_mean"].mean()),
                "oracle_samples_mean": float(sub["oracle_samples_mean"].mean()),
            }
        )
    write_table(summary_rows, TABLES / "phase5_budget_summary.csv")

    overall = []
    for (renderer, threshold), sub in df.groupby(["renderer", "threshold"], dropna=False):
        overall.append(
            {
                "renderer": renderer,
                "threshold": threshold,
                "mse_mean": float(sub["mse"].mean()),
                "psnr_mean": float(sub["psnr"].mean()),
                "depth_mae_mean": float(sub["depth_mae"].mean()),
                "alpha_error_mean": float(sub["alpha_error"].mean()),
                "expensive_ray_ratio": float(sub["expensive_ray_ratio"].mean()),
                "samples_mean": float(sub["samples_mean"].mean()),
                "oracle_samples_mean": float(sub["oracle_samples_mean"].mean()),
            }
        )
    write_table(overall, TABLES / "phase5_budget_overall.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for cls in classes:
        sub = df[(df["class"] == cls) & (df["renderer"] == "adaptive")]
        agg = sub.groupby("threshold")[["expensive_ray_ratio", "mse"]].mean()
        axes[0].plot(agg["expensive_ray_ratio"], agg["mse"], marker="o", label=cls.replace("_", " "), linewidth=1)
        base = df[(df["class"] == cls) & (df["renderer"] == "fast")][["expensive_ray_ratio", "mse"]].mean()
        axes[0].scatter([base["expensive_ray_ratio"]], [base["mse"]], marker="X", s=60)
    axes[0].set_xlabel("expensive-ray fraction")
    axes[0].set_ylabel("RGB MSE vs oracle")
    axes[0].set_yscale("log")
    axes[0].set_title("budget sweep: MSE vs expensive-ray fraction (X = fast baseline)")
    axes[0].legend(fontsize=6)

    for cls in classes:
        sub = df[(df["class"] == cls) & (df["renderer"] == "adaptive")]
        agg = sub.groupby("threshold")[["expensive_ray_ratio", "depth_mae"]].mean()
        axes[1].plot(agg["expensive_ray_ratio"], agg["depth_mae"], marker="s", label=cls.replace("_", " "), linewidth=1)
    axes[1].set_xlabel("expensive-ray fraction")
    axes[1].set_ylabel("depth MAE vs oracle")
    axes[1].set_title("budget sweep: depth MAE vs expensive-ray fraction")
    save_figure(fig, "phase5_budget_pareto.png")

    summary = {
        "n_records": len(records),
        "classes": classes,
        "seeds_per_group": seeds_per_group,
        "thresholds": thresholds,
        "overall": overall,
    }
    save_json(RAW.parent / "logs" / "phase5_budget_summary.json", summary)
    run.finish(summary)
    run.log(f"budget sweep done in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
