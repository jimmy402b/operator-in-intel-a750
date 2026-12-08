"""Phase 2: five families of small 2D scenes rendered at 32x32 and 64x64.

For every scene we render the three paths, use the float64 oracle as the
reference and record image-level metrics (RGB MSE/PSNR, depth MAE, normal
angular error, coverage/alpha error) plus compute-budget statistics.

Outputs
-------
``results/raw/phase2_records.parquet``
``results/tables/phase2_summary.csv``
``results/figures/phase2_metrics_by_class.png``
``results/figures/phase2_examples.png``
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

from eggs_proto.buffers import depth_valid_mask, normal_valid_mask, render_buffers
from eggs_proto.camera import Camera
from eggs_proto.metrics import (
    alpha_error,
    bootstrap_ci,
    depth_mae,
    normal_angular_error,
    psnr,
    rgb_mse,
    transmittance_error,
)
from eggs_proto.scene_gen import PHASE2_CLASSES, phase2_scene


def make_camera(width: int, height: int, distance: float, fov_deg: float) -> Camera:
    return Camera(
        position=np.array([0.0, 0.0, 0.0]),
        target=np.array([0.0, 0.0, distance]),
        width=width,
        height=height,
        fov_deg=fov_deg,
        near=0.05,
        far=50.0,
    )


def metrics_vs_reference(pred: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> dict[str, float]:
    covered = (1.0 - ref["transmittance"]) >= 0.05
    covered_any = covered | ((1.0 - pred["transmittance"]) >= 0.05)
    dmask = covered & np.isfinite(ref["depth"])
    nmask = np.linalg.norm(ref["normal"], axis=-1) > 1e-8
    mse_all = rgb_mse(pred["color"], ref["color"])
    mse_covered = rgb_mse(pred["color"][covered_any], ref["color"][covered_any]) if covered_any.any() else float("nan")
    return {
        "mse": mse_all,
        "psnr": psnr(pred["color"], ref["color"]),
        "mse_covered": mse_covered,
        "psnr_covered": psnr(pred["color"][covered_any], ref["color"][covered_any]) if covered_any.any() else float("nan"),
        "depth_mae": depth_mae(pred["depth"], ref["depth"], dmask),
        "normal_error_deg": normal_angular_error(pred["normal"], ref["normal"], nmask),
        "alpha_error": alpha_error(pred["transmittance"], ref["transmittance"]),
        "transmittance_mae": transmittance_error(pred["transmittance"], ref["transmittance"]),
        "covered_fraction": float(covered_any.mean()),
        "mean_alpha": float(np.mean(1.0 - ref["transmittance"])),
    }


def make_figures(records: list[dict[str, Any]], examples: dict[str, dict[str, np.ndarray]]) -> None:
    df = pd.DataFrame(records)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    classes = list(PHASE2_CLASSES)
    width = 0.35
    xs = np.arange(len(classes))
    for ax, metric, label, scale in (
        (axes[0], "mse", "RGB MSE vs oracle", 1000.0),
        (axes[1], "depth_mae", "depth MAE vs oracle", 100.0),
        (axes[2], "alpha_error", "coverage (alpha) error", 100.0),
    ):
        for k, (mode, color) in enumerate((("fast", "tab:red"), ("adaptive", "tab:blue"))):
            means = []
            for cls in classes:
                sub = df[(df["class"] == cls) & (df["renderer"] == mode)]
                means.append(float(sub[metric].mean()) * scale)
            ax.bar(xs + (k - 0.5) * width, means, width=width, color=color, label=mode)
        ax.set_xticks(xs)
        ax.set_xticklabels([c.replace("_", "\n") for c in classes], fontsize=7)
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
    axes[0].set_title("Phase 2: colour error by scene class (x1000)")
    axes[1].set_title("Phase 2: depth error by scene class (x100)")
    axes[2].set_title("Phase 2: coverage error by scene class (x100)")
    save_figure(fig, "phase2_metrics_by_class.png")

    # example images (one instance per class)
    n_classes = len(examples)
    fig, axes = plt.subplots(n_classes, 4, figsize=(10, 2.4 * n_classes))
    for row, (cls, data) in enumerate(examples.items()):
        axes[row, 0].imshow(np.clip(data["oracle"], 0, 1))
        axes[row, 0].set_ylabel(cls.replace("_", " "), fontsize=7)
        axes[row, 1].imshow(np.clip(data["fast"], 0, 1))
        diff_fast = np.abs(np.clip(data["fast"], 0, 1) - np.clip(data["oracle"], 0, 1)).mean(axis=-1)
        axes[row, 2].imshow(diff_fast, cmap="inferno", vmin=0, vmax=max(1e-6, float(diff_fast.max())))
        diff_ad = np.abs(np.clip(data["adaptive"], 0, 1) - np.clip(data["oracle"], 0, 1)).mean(axis=-1)
        axes[row, 3].imshow(diff_ad, cmap="viridis", vmin=0, vmax=max(1e-6, float(diff_ad.max())))
        for col, title in enumerate(("oracle", "fast", "|fast-oracle|", "|adaptive-oracle|")):
            axes[0, col].set_title(title, fontsize=8)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    save_figure(fig, "phase2_examples.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--instances", type=int, default=0, help="debug: override instance count")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    render_cfg = build_render_config(cfg)
    run = RunContext("phase2", cfg, run_id="phase2", seed=int(cfg.get("seed_base", 2000)))
    run.save_config()
    run.log(f"phase 2 start: {render_cfg.as_dict()}")

    classes = cfg.get("classes", list(PHASE2_CLASSES))
    instances = int(args.instances or cfg.get("instances_per_class", 50))
    resolutions = [tuple(r) for r in cfg.get("resolutions", [[32, 32], [64, 64]])]
    seed_base = int(cfg.get("seed_base", 2000))
    fov = float(cfg.get("fov_deg", 40.0))
    distance = float(cfg.get("camera_distance", 2.0))

    records: list[dict[str, Any]] = []
    examples: dict[str, dict[str, np.ndarray]] = {}
    started = time.time()

    for ci, cls in enumerate(classes):
        for w_res, h_res in resolutions:
            camera = make_camera(w_res, h_res, distance, fov)
            for inst in range(instances):
                seed = seed_base + ci * 10_000 + inst * 337
                scene = phase2_scene(cls, seed, camera)
                oracle = render_buffers(scene, "oracle", render_cfg)
                fast = render_buffers(scene, "fast", render_cfg)
                adaptive = render_buffers(scene, "adaptive", render_cfg)
                for mode, buf in (("fast", fast), ("adaptive", adaptive)):
                    metrics = metrics_vs_reference(buf, oracle)
                    record = {
                        "class": cls,
                        "seed": int(seed),
                        "instance": inst,
                        "resolution": f"{w_res}x{h_res}",
                        "image_size": int(w_res * h_res),
                        "n_primitives": int(scene.n_primitives),
                        "surfel_fraction": float(scene.surfel_fraction),
                        "renderer": mode,
                        **metrics,
                        "oracle_samples_mean": float(oracle["n_samples"].mean()),
                        "oracle_samples_total": float(oracle["n_samples"].sum()),
                        "adaptive_expensive_ray_ratio": float(adaptive["expensive"].mean()),
                        "adaptive_samples_mean": float(adaptive["n_samples"].mean()),
                        "fast_samples_mean": float(fast["n_samples"].mean()),
                        "mean_risk": float(adaptive["risk"].mean()),
                        "mean_components": float(adaptive["n_components"].mean()),
                        "elapsed_seconds": time.time() - started,
                    }
                    records.append(record)
                if inst == 0 and f"{cls}_{w_res}" not in examples:
                    examples[f"{cls}_{w_res}"] = {
                        "oracle": oracle["color"],
                        "fast": fast["color"],
                        "adaptive": adaptive["color"],
                    }
            run.log(
                f"{cls} @ {w_res}x{h_res}: {instances} instances done ({time.time() - started:.0f}s)"
            )

    parquet_path = write_table(records, RAW / "phase2_records.parquet")
    write_table(records, RAW / "phase2_records.csv")
    df = pd.read_parquet(parquet_path)

    summary_rows = []
    metric_keys = (
        "mse",
        "mse_covered",
        "psnr",
        "psnr_covered",
        "depth_mae",
        "normal_error_deg",
        "alpha_error",
        "transmittance_mae",
        "covered_fraction",
    )
    for (cls, resolution, mode), sub in df.groupby(["class", "resolution", "renderer"]):
        row: dict[str, Any] = {"class": cls, "resolution": resolution, "renderer": mode, "n": int(len(sub))}
        for metric in metric_keys:
            values = sub[metric].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if values.size == 0:
                row[f"{metric}_mean"] = float("nan")
                row[f"{metric}_std"] = float("nan")
                row[f"{metric}_ci95_lo"] = float("nan")
                row[f"{metric}_ci95_hi"] = float("nan")
                continue
            mean, lo, hi = bootstrap_ci(values, seed=3)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = float(np.std(values))
            row[f"{metric}_ci95_lo"] = lo
            row[f"{metric}_ci95_hi"] = hi
        row["fast_vs_adaptive_mse_ratio"] = float("nan")
        summary_rows.append(row)
    # add the fast/adaptive paired comparison per class+resolution
    for (cls, resolution), sub in df.groupby(["class", "resolution"]):
        fast_mse = sub[sub["renderer"] == "fast"]["mse"].to_numpy(dtype=float)
        adaptive_mse = sub[sub["renderer"] == "adaptive"]["mse"].to_numpy(dtype=float)
        for row in summary_rows:
            if row["class"] == cls and row["resolution"] == resolution:
                row["fast_vs_adaptive_mse_ratio"] = float(
                    np.mean(adaptive_mse) / max(np.mean(fast_mse), 1e-12)
                )
                row["n_paired"] = int(min(len(fast_mse), len(adaptive_mse)))
    write_table(summary_rows, TABLES / "phase2_summary.csv")

    by_class = []
    for cls, sub in df.groupby("class"):
        row = {"class": cls, "n": int(len(sub))}
        for mode in ("fast", "adaptive"):
            for metric in ("mse", "psnr", "depth_mae", "normal_error_deg", "alpha_error"):
                row[f"{mode}_{metric}_mean"] = float(sub[sub["renderer"] == mode][metric].mean())
        row["adaptive_expensive_ray_ratio"] = float(sub["adaptive_expensive_ray_ratio"].mean())
        row["oracle_samples_mean"] = float(sub["oracle_samples_mean"].mean())
        by_class.append(row)
    write_table(by_class, TABLES / "phase2_by_class.csv")

    make_figures(records, examples)

    summary = {
        "n_records": len(records),
        "n_instances_per_class": instances,
        "resolutions": [f"{w}x{h}" for w, h in resolutions],
        "render_config": render_cfg.as_dict(),
        "fast_mse_mean": float(df[df["renderer"] == "fast"]["mse"].mean()),
        "adaptive_mse_mean": float(df[df["renderer"] == "adaptive"]["mse"].mean()),
        "fast_psnr_mean": float(df[df["renderer"] == "fast"]["psnr"].mean()),
        "adaptive_psnr_mean": float(df[df["renderer"] == "adaptive"]["psnr"].mean()),
        "fast_depth_mae_mean": float(df[df["renderer"] == "fast"]["depth_mae"].mean()),
        "adaptive_depth_mae_mean": float(df[df["renderer"] == "adaptive"]["depth_mae"].mean()),
        "fast_alpha_error_mean": float(df[df["renderer"] == "fast"]["alpha_error"].mean()),
        "adaptive_alpha_error_mean": float(df[df["renderer"] == "adaptive"]["alpha_error"].mean()),
        "adaptive_expensive_ray_ratio": float(df["adaptive_expensive_ray_ratio"].mean()),
        "oracle_samples_mean": float(df["oracle_samples_mean"].mean()),
    }
    save_json(RAW.parent / "logs" / "phase2_summary.json", summary)
    run.finish(summary)
    run.log(f"phase 2 done in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
