"""Phase 11 - wall-clock timing breakdown.

Warm-up 5, timed 10 repeats per configuration.  Stages: candidate generation,
risk, ray selection, fast rendering, exact rendering, merge, and the unattributed
Python dispatch time (total minus the measured stages).

Quadrature sample counts are recorded next to the timings but are *never*
interpreted as speed.

Outputs
-------
``results/raw/phase11_records.parquet``
``results/tables/phase11_timing.csv``
``results/figures/phase11_timing_breakdown.png``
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

from eggs_proto.budget_policy import make_policy
from eggs_proto.camera import Camera
from eggs_proto.factor_scenes import factor_scene_2d
from eggs_proto.scene_gen import phase2_scene
from eggs_proto.timing_breakdown import csv_ready, measure_budgeted, measure_plain
from eggs_proto.types import Scene

STAGES = (
    "candidate_intersection_seconds",
    "risk_seconds",
    "selection_seconds",
    "fast_render_seconds",
    "exact_render_seconds",
    "merge_seconds",
    "dispatch_seconds",
)


def build_scene(spec: dict[str, Any], res: tuple[int, int], distance: float, fov: float) -> Scene:
    camera = Camera(
        position=np.zeros(3),
        target=np.array([0.0, 0.0, distance]),
        width=res[1],
        height=res[0],
        fov_deg=fov,
        near=0.05,
        far=50.0,
    )
    if spec.get("kind") == "factor":
        return factor_scene_2d(spec["cls"], int(spec.get("seed", 0)), camera)
    return phase2_scene(spec["cls"], int(spec.get("seed", 0)), camera)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--scenes", type=int, default=0, help="debug: use first N scenes")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    render_cfg = build_render_config(cfg)
    run = RunContext("phase11", cfg, run_id="phase11", seed=int(cfg.get("seed_base", 11000)))
    run.save_config()
    run.log(f"phase 11 start: {render_cfg.as_dict()}")

    warmups = int(cfg.get("warmups", 5))
    repeats = int(cfg.get("repeats", 10))
    res = tuple(cfg.get("resolution", [32, 32]))
    distance = float(cfg.get("camera_distance", 2.0))
    fov = float(cfg.get("fov_deg", 40.0))
    specs = list(cfg.get("scenes", []))
    if args.scenes:
        specs = specs[: args.scenes]
    renderer_names = list(cfg.get("renderers", ["fast", "oracle", "adaptive"]))
    seed_base = int(cfg.get("seed_base", 11000))

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for si, spec in enumerate(specs):
        spec = dict(spec)
        spec.setdefault("seed", seed_base + si * 131)
        scene = build_scene(spec, res, distance, fov)
        for renderer in renderer_names:
            if "@" in renderer or renderer.startswith("budget:"):
                policy = make_policy(*_parse(renderer), seed=int(spec["seed"]))
                result = measure_budgeted(scene, render_cfg, policy, warmups=warmups, repeats=repeats)
                # keep the requested budget in the label (measure_budgeted only
                # knows the policy name)
                result["renderer"] = renderer
            else:
                result = measure_plain(scene, render_cfg, renderer, warmups=warmups, repeats=repeats)
            row = {"scene": spec.get("name", spec.get("cls", "?")), "class": spec.get("cls", "?"),
                   "n_primitives": scene.n_primitives, "n_rays": int(len(scene.rays)),
                   "resolution": f"{res[0]}x{res[1]}", **csv_ready(result)}
            rows.append(row)
        run.log(f"{row['scene']}: {len(renderer_names)} renderers timed ({time.perf_counter() - started:.0f}s)")

    write_table(rows, RAW / "phase11_records.parquet")
    df = pd.DataFrame(rows)
    summary = []
    for (scene_name, renderer), sub in df.groupby(["scene", "renderer"]):
        entry = {
            "scene": scene_name,
            "renderer": renderer,
            "n_rays": int(sub["n_rays"].iloc[0]),
            "exact_fraction_mean": float(sub["exact_fraction_mean"].iloc[0]) if "exact_fraction_mean" in sub else float("nan"),
            "total_seconds_mean": float(sub["total_seconds_mean"].mean()),
            "total_seconds_std": float(sub["total_seconds_std"].mean()),
            "n_samples_mean": float(sub["n_samples_mean"].mean()),
            "rays_per_second": float(sub["n_rays"].iloc[0] / max(float(sub["total_seconds_mean"].mean()), 1e-9)),
        }
        for stage in STAGES:
            entry[f"{stage}_mean"] = float(sub[f"{stage}_mean"].mean()) if f"{stage}_mean" in sub else float("nan")
        summary.append(entry)
    write_table(summary, TABLES / "phase11_timing.csv")
    make_figure(pd.DataFrame(summary))

    payload = {
        "n_records": len(rows),
        "warmups": warmups,
        "repeats": repeats,
        "scenes": [s.get("name", s.get("cls")) for s in specs],
        "renderers": renderer_names,
        "timing_summary": summary,
        "note": "wall-clock only; quadrature samples are reported separately and are not speed",
        "render_config": render_cfg.as_dict(),
    }
    save_json(RAW.parent / "logs" / "phase11_summary.json", payload)
    run.finish(payload)
    run.log(f"phase 11 done in {time.perf_counter() - started:.1f}s")
    return 0


def _parse(renderer: str) -> tuple[str, float]:
    if renderer.startswith("budget:"):
        parts = renderer.split(":")
        return parts[1], float(parts[2])
    name, raw = renderer.split("@", 1)
    value = float(raw)
    return name, value / 100.0 if value > 1 else value


def make_figure(df: pd.DataFrame) -> None:
    scenes = list(df["scene"].unique())
    renderers = list(df["renderer"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    labels = []
    bottoms = np.zeros(len(renderers))
    for stage, colour in zip(STAGES, ("tab:gray", "tab:olive", "tab:brown", "tab:blue", "tab:red", "tab:cyan", "tab:green")):
        values = np.array([
            float(df[(df["scene"] == scenes[0]) & (df["renderer"] == r)][f"{stage}_mean"].mean())
            for r in renderers
        ])
        values = np.nan_to_num(values, nan=0.0)
        axes[0].bar(range(len(renderers)), values, bottom=bottoms, color=colour, label=stage.replace("_seconds", ""))
        bottoms += values
    axes[0].set_xticks(range(len(renderers)))
    axes[0].set_xticklabels(renderers, rotation=20, fontsize=7)
    axes[0].set_ylabel("seconds per render")
    axes[0].set_title(f"Phase 11: stage breakdown ({scenes[0]})", fontsize=9)
    axes[0].legend(fontsize=6, ncol=2)
    for renderer, colour in zip(renderers, ["tab:gray", "tab:green", "tab:blue", "tab:red", "tab:orange", "tab:purple"]):
        totals = [float(df[(df["scene"] == s) & (df["renderer"] == renderer)]["total_seconds_mean"].mean()) for s in scenes]
        axes[1].plot(range(len(scenes)), totals, marker="o", color=colour, label=renderer)
    axes[1].set_xticks(range(len(scenes)))
    axes[1].set_xticklabels(scenes, rotation=20, fontsize=7)
    axes[1].set_ylabel("total wall-clock seconds")
    axes[1].set_title("Phase 11: total wall-clock per scene", fontsize=9)
    axes[1].legend(fontsize=6)
    save_figure(fig, "phase11_timing_breakdown.png")


if __name__ == "__main__":
    raise SystemExit(main())
