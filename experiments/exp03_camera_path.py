"""Phase 2b: camera-path popping.

The same primitives are rendered along horizontal and vertical camera
translations.  For each renderer we measure the frame-to-frame colour
discontinuity (popping) and compare it with the oracle's own sequence, plus
the per-frame colour error.

Outputs
-------
``results/raw/phase3popping_records.parquet``
``results/tables/phase3popping_summary.csv``
``results/figures/phase3popping_curves.png``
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
from eggs_proto.metrics import popping_score, rgb_mse, psnr
from eggs_proto.scene_gen import PHASE2_CLASSES, phase2_scene


def make_camera(width: int, height: int, distance: float, fov_deg: float, offset: np.ndarray) -> Camera:
    return Camera(
        position=np.asarray(offset, dtype=np.float64),
        target=np.asarray(offset, dtype=np.float64) + np.array([0.0, 0.0, distance]),
        width=width,
        height=height,
        fov_deg=fov_deg,
        near=0.05,
        far=50.0,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--instances", type=int, default=0, help="debug override")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    render_cfg = build_render_config(cfg)
    run = RunContext("phase3popping", cfg, run_id="popping", seed=int(cfg.get("seed_base", 3000)))
    run.save_config()
    run.log(f"camera-path popping start: {render_cfg.as_dict()}")

    classes = cfg.get("classes", list(PHASE2_CLASSES))
    instances = int(args.instances or cfg.get("instances_per_class", 10))
    width, height = tuple(cfg.get("resolution", [32, 32]))
    fov = float(cfg.get("fov_deg", 40.0))
    distance = float(cfg.get("camera_distance", 2.0))
    steps = int(cfg.get("path", {}).get("steps", 9))
    amp_h = float(cfg.get("path", {}).get("horizontal_amplitude", 0.18))
    amp_v = float(cfg.get("path", {}).get("vertical_amplitude", 0.18))
    seed_base = int(cfg.get("seed_base", 3000))

    records: list[dict[str, Any]] = []
    curves: dict[str, dict[str, list[float]]] = {}
    started = time.time()

    for ci, cls in enumerate(classes):
        for inst in range(instances):
            seed = seed_base + ci * 10_000 + inst * 337
            for axis, offsets in (
                ("horizontal", [np.array([t, 0.0, 0.0]) for t in np.linspace(-amp_h, amp_h, steps)]),
                ("vertical", [np.array([0.0, t, 0.0]) for t in np.linspace(-amp_v, amp_v, steps)]),
            ):
                frames: dict[str, list[np.ndarray]] = {"fast": [], "adaptive": [], "oracle": []}
                for offset in offsets:
                    camera = make_camera(width, height, distance, fov, offset)
                    scene = phase2_scene(cls, seed, camera)
                    for mode in ("oracle", "fast", "adaptive"):
                        buf = render_buffers(scene, mode, render_cfg)
                        frames[mode].append(buf["color"])
                oracle = frames["oracle"]
                for mode in ("fast", "adaptive"):
                    own = popping_score(frames[mode])
                    ref = popping_score(oracle)
                    # colour error per frame
                    mse = [rgb_mse(f, o) for f, o in zip(frames[mode], oracle)]
                    psnr_vals = [psnr(f, o) for f, o in zip(frames[mode], oracle)]
                    records.append(
                        {
                            "class": cls,
                            "seed": int(seed),
                            "instance": inst,
                            "axis": axis,
                            "renderer": mode,
                            "n_frames": steps,
                            "own_popping_mean": own["mean"],
                            "own_popping_p95": own["p95"],
                            "own_popping_p99": own["p99"],
                            "own_popping_max": own["max"],
                            "oracle_popping_mean": ref["mean"],
                            "oracle_popping_p95": ref["p95"],
                            "oracle_popping_max": ref["max"],
                            "popping_ratio_mean": own["mean"] / max(ref["mean"], 1e-12),
                            "popping_ratio_max": own["max"] / max(ref["max"], 1e-12),
                            "mean_mse_vs_oracle": float(np.mean(mse)),
                            "max_mse_vs_oracle": float(np.max(mse)),
                            "mean_psnr_vs_oracle": float(np.mean(psnr_vals)),
                            "worst_frame_mse": float(np.max(mse)),
                        }
                    )
                    key = f"{cls}_{mode}"
                    curves.setdefault(key, {"mean": [], "p95": [], "max": []})
                    curves[key]["mean"].append(own["mean"])
                    curves[key]["p95"].append(own["p95"])
                    curves[key]["max"].append(own["max"])
            if inst % 5 == 0:
                run.log(f"{cls} instance {inst + 1}/{instances} ({time.time() - started:.0f}s)")

    parquet_path = write_table(records, RAW / "phase3popping_records.parquet")
    write_table(records, RAW / "phase3popping_records.csv")
    df = pd.read_parquet(parquet_path)

    summary_rows = []
    for (cls, axis, mode), sub in df.groupby(["class", "axis", "renderer"]):
        summary_rows.append(
            {
                "class": cls,
                "axis": axis,
                "renderer": mode,
                "n": int(len(sub)),
                "popping_mean": float(sub["own_popping_mean"].mean()),
                "popping_p95_mean": float(sub["own_popping_p95"].mean()),
                "popping_max_mean": float(sub["own_popping_max"].mean()),
                "popping_ratio_mean": float(sub["popping_ratio_mean"].mean()),
                "oracle_popping_mean": float(sub["oracle_popping_mean"].mean()),
                "mse_vs_oracle_mean": float(sub["mean_mse_vs_oracle"].mean()),
                "psnr_vs_oracle_mean": float(sub["mean_psnr_vs_oracle"].mean()),
            }
        )
    write_table(summary_rows, TABLES / "phase3popping_summary.csv")

    # figure: popping curves per class
    fig, axes = plt.subplots(1, len(classes), figsize=(4 * len(classes), 3.6), squeeze=False)
    for ax, cls in zip(axes[0], classes):
        for mode, color in (("fast", "tab:red"), ("adaptive", "tab:blue")):
            sub = df[(df["class"] == cls) & (df["renderer"] == mode)]
            ax.scatter(sub["oracle_popping_mean"], sub["own_popping_mean"], s=12, alpha=0.6, color=color, label=mode)
        lim = max(1e-4, float(df[df["class"] == cls][["oracle_popping_mean", "own_popping_mean"]].max().max()))
        ax.plot([0, lim], [0, lim], "k--", linewidth=1, label="equal")
        ax.set_xlabel("oracle frame-to-frame jump")
        ax.set_ylabel("renderer frame-to-frame jump")
        ax.set_title(cls.replace("_", " "), fontsize=8)
        ax.legend(fontsize=6)
    save_figure(fig, "phase3popping_curves.png")

    summary = {
        "n_records": len(records),
        "n_instances_per_class": instances,
        "resolution": f"{width}x{height}",
        "steps": steps,
        "fast_popping_ratio_mean": float(
            df[df["renderer"] == "fast"]["popping_ratio_mean"].mean()
        ),
        "adaptive_popping_ratio_mean": float(
            df[df["renderer"] == "adaptive"]["popping_ratio_mean"].mean()
        ),
        "fast_mse_mean": float(df[df["renderer"] == "fast"]["mean_mse_vs_oracle"].mean()),
        "adaptive_mse_mean": float(df[df["renderer"] == "adaptive"]["mean_mse_vs_oracle"].mean()),
    }
    save_json(RAW.parent / "logs" / "phase3popping_summary.json", summary)
    run.finish(summary)
    run.log(f"popping study done in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
