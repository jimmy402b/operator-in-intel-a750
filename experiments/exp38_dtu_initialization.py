"""Phase 38 - DTU sparse initialization: image-only triangulation + quality report.

Run with:
    .venv/Scripts/python.exe -m experiments.exp38_dtu_initialization --config configs/exp38.yaml

Produces, per (scan, view count, seed) of the Phase-37 splits:

* ``results/dtu/initialization/scanXXX_viewsNN_seedZZ.npz`` - the initialization
  contract consumed by Phase 39+ (``points``, ``colors``, ``source_view_ids``,
  ``reprojection_error``, ``visibility_count``, ``meta_json``)
* ``results/dtu/tables/dtu_initialization.csv`` - one row per initialization
  (plus a mirror under ``results/tables/dtu/`` in the repository table layout)
* ``results/dtu/figures/initialization_*.png`` - point cloud + camera positions
* ``results/logs/phase38_summary.json`` - scales, runtimes, checks, eval-only report

Order of operations is part of the contract: the ``.npz`` file is written *first*,
and only afterwards may the ``EVALUATION ONLY`` GT functions run.  GT depth / STL /
mask are never read on the initialization path (the module docstring documents the
same red line).
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import LOGS, TABLES, save_json
from .continuous_common import RunContext, load_config, write_frame

from eggs_proto.io_utils import git_commit

from eggs_proto.dtu_camera import DtuCamera
from eggs_proto.dtu_initialization import (
    GT_CLOUD_SIZE, FeatureCache, SparseInitConfig, config_for_views, evaluate_initialization,
    gt_depth_point_cloud, initialization_figure, initialize_scene, load_initialization,
    save_initialization,
)

REQUIRED_NPZ_KEYS = ("points", "colors", "source_view_ids", "reprojection_error",
                     "visibility_count", "meta_json")


def split_for(results_dir: Path, scan: int, n_views: int, seed: int) -> dict[str, Any]:
    """Read the Phase-37 fixed split for one (scan, view count, seed)."""
    path = results_dir / "splits" / f"scan{scan}_views.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["splits"][f"{int(n_views)}views_seed{int(seed)}"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 38 DTU sparse initialization")
    parser.add_argument("--config", default="configs/exp38.yaml")
    parser.add_argument("--scans", default=None, help="comma list, overrides config")
    parser.add_argument("--view-counts", default=None, help="comma list, overrides config")
    parser.add_argument("--seeds", default=None, help="comma list, overrides config")
    parser.add_argument("--tag", default=None, help="suffix for figures/summary (smoke runs)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    ctx = RunContext("phase38", cfg, run_id="phase38_dtu_initialization")
    ctx.save_config()

    scans = [int(v) for v in (args.scans.split(",") if args.scans else cfg.get("scans", [24, 37, 55, 65, 97]))]
    view_counts = [int(v) for v in (args.view_counts.split(",") if args.view_counts
                                    else cfg.get("view_counts", [3, 6, 12]))]
    seeds = [int(v) for v in (args.seeds.split(",") if args.seeds else cfg.get("split_seeds", [0, 1, 2]))]

    results_dir = Path(cfg.get("results_dir", "results/dtu"))
    cache_dir = Path(cfg.get("cache_dir", "results/dtu/cache"))
    init_dir = results_dir / "initialization"
    figure_dir = results_dir / "figures"
    table_dir = results_dir / "tables"
    for sub in (init_dir, figure_dir, table_dir):
        sub.mkdir(parents=True, exist_ok=True)
    (TABLES / "dtu").mkdir(parents=True, exist_ok=True)

    manifest = json.loads((results_dir / "dtu_manifest.json").read_text(encoding="utf-8"))
    all_views = list(range(len(manifest["scans"][f"scan{scans[0]}"]["camera_files"])))
    match_size = tuple(int(v) for v in cfg.get("match_size", [640, 512]))
    camera_image_size = tuple(int(v) for v in cfg.get("camera_image_size", [160, 128]))

    base_cfg = SparseInitConfig.from_mapping(cfg)
    profiles = cfg.get("view_profiles", {})
    ctx.log(f"config: {Path(args.config).resolve()}")
    ctx.log(f"scans={scans} view_counts={view_counts} seeds={seeds} "
            f"-> {len(scans) * len(view_counts) * len(seeds)} initializations")
    ctx.log(f"base thresholds: {json.dumps(base_cfg.frozen_thresholds())}")
    for n in view_counts:
        eff = config_for_views(base_cfg, n, profiles)
        ctx.log(f"view profile {n}: {json.dumps(eff.frozen_thresholds())}")

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    gt_clouds: dict[int, np.ndarray] = {}
    run_started = time.time()

    for scan in scans:
        scan_dir = cache_dir / f"scan{scan}"
        if not scan_dir.exists():
            ctx.log(f"scan{scan}: cache dir missing -> {scan_dir}")
            failures.append({"scan": scan, "reason": "cache dir missing"})
            continue
        for n_views in view_counts:
            cfg_view = config_for_views(base_cfg, n_views, profiles)
            cache = FeatureCache(scan_dir, cfg_view)
            for seed in seeds:
                config_name = f"{n_views}views_seed{seed}"
                npz_path = init_dir / f"scan{scan}_views{n_views}_seed{seed}.npz"
                try:
                    split = split_for(results_dir, scan, n_views, seed)
                    train_views = [int(v) for v in split["train"]]
                    started = time.time()
                    result = initialize_scene(scan_dir, train_views, cfg_view, cache=cache,
                                              log=ctx.log)
                    runtime_s = time.time() - started
                    # --- 1) persist the initialization contract first
                    save_initialization(npz_path, result, extra_meta={
                        "scan": int(scan),
                        "view_count": int(n_views),
                        "seed": int(seed),
                        "config_name": config_name,
                        "train_views": train_views,
                        "validation_views": [int(v) for v in split.get("validation", [])],
                        "test_views": [int(v) for v in split.get("test", [])],
                        "split_source": f"results/dtu/splits/scan{scan}_views.json:{config_name}",
                        "image_size_match": [int(v) for v in match_size],
                        "image_size_render": [int(v) for v in cfg.get("train_size", [48, 36])],
                        "image_size_gt_eval": [int(v) for v in GT_CLOUD_SIZE],
                        "n_points": int(len(result)),
                        "runtime_s": float(runtime_s),
                        "config_path": str(args.config),
                        "git_commit": git_commit(),
                        "config_note": "Phase 38 image-only sparse initialization; GT excluded",
                    })
                    # --- 2) EVALUATION ONLY: GT quality report, after the npz exists
                    if scan not in gt_clouds:
                        gt_clouds[scan] = gt_depth_point_cloud(scan_dir, all_views, GT_CLOUD_SIZE,
                                                               camera_image_size=camera_image_size)
                        ctx.log(f"scan{scan}: evaluation-only GT cloud "
                                f"{gt_clouds[scan].shape[0]} points "
                                f"(48x36 unprojection of all {len(all_views)} views)")
                    eval_metrics = evaluate_initialization(
                        result.points, scan_dir, all_views, out_size=GT_CLOUD_SIZE,
                        camera_image_size=camera_image_size, gt_cloud=gt_clouds[scan])

                    attempt = result.meta["attempts"][result.meta["attempt_used"]]
                    row = {
                        "scan": int(scan),
                        "views": int(n_views),
                        "seed": int(seed),
                        "n_points": int(len(result)),
                        "median_visibility": float(np.median(result.visibility_count)),
                        "median_patch_residual": float(np.median(result.patch_residual)),
                        "median_reprojection_px": float(np.nanmedian(result.reprojection_error)),
                        "p90_reprojection_px": float(np.nanpercentile(result.reprojection_error,
                                                                     90)),
                        "runtime_s": float(runtime_s),
                        "n_pairs": int(result.meta["n_pairs"]),
                        "attempt_used": int(result.meta["attempt_used"]),
                        "n_raw_candidates": int(attempt["n_candidate_rays"]),
                        "n_verified": int(attempt["n_verified"]),
                        "lr_check_px_median": float(attempt.get("lr_check_px_median",
                                                                float("nan"))),
                        "n_keypoints_total": int(result.meta["n_keypoints_total"]),
                        "median_consensus_views": float(np.median(result.consensus_view_count)),
                        "eval_only_median_nn_mm": float(eval_metrics["eval_only_median_nn_mm"]),
                        "eval_only_p90_nn_mm": float(eval_metrics["eval_only_p90_nn_mm"]),
                        "eval_only_frac_init_near_gt": float(
                            eval_metrics["eval_only_frac_init_near_gt"]),
                        "eval_only_frac_gt_near_init": float(
                            eval_metrics["eval_only_frac_gt_near_init"]),
                        "eval_only_n_gt_cloud": int(eval_metrics["eval_only_n_gt_cloud"]),
                        "npz": str(npz_path),
                    }
                    rows.append(row)
                    ctx.log(f"scan{scan} {config_name}: {row['n_points']} pts "
                            f"(vis>={int(np.median(result.visibility_count))}, "
                            f"res={row['median_patch_residual']:.3f}, "
                            f"rep={row['median_reprojection_px']:.2f}px, "
                            f"{runtime_s:.1f}s) | EVAL ONLY median NN "
                            f"{row['eval_only_median_nn_mm']:.1f} mm")
                    if row["n_points"] <= 200:
                        failures.append({"scan": scan, "config": config_name,
                                         "reason": f"only {row['n_points']} points",
                                         "npz": str(npz_path)})
                except Exception as exc:  # keep going, report honestly
                    ctx.log(f"FAILED scan{scan} {n_views}views_seed{seed}: {exc!r}")
                    ctx.log(traceback.format_exc())
                    failures.append({"scan": scan, "config": f"{n_views}views_seed{seed}",
                                     "reason": repr(exc)})
                finally:
                    cache.clear()

    total_runtime = time.time() - run_started
    df = pd.DataFrame(rows)
    if len(df):
        write_frame(df, "tables", str(Path("dtu") / "dtu_initialization.csv"))
        # the Phase 39+ consumers read this path (Phase 37 layout)
        df.to_csv(table_dir / "dtu_initialization.csv", index=False)
        ctx.log(f"table -> {table_dir / 'dtu_initialization.csv'}")

    # ---- figure: read back the npz (also exercises the storage contract) ----
    fig_scan = int(cfg.get("figure_scan", 24))
    fig_views = int(cfg.get("figure_views", 12))
    fig_seed = int(cfg.get("figure_seed", 0))
    fig_path = figure_dir / f"initialization_scan{fig_scan}_views{fig_views}_seed{fig_seed}.png"
    figure_ok = False
    try:
        npz = load_initialization(init_dir / f"scan{fig_scan}_views{fig_views}_seed{fig_seed}.npz")
        split = split_for(results_dir, fig_scan, fig_views, fig_seed)
        scan_dir = cache_dir / f"scan{fig_scan}"
        cams = [DtuCamera.from_file(scan_dir / "cameras" / f"{int(v):08d}_cam.txt",
                                    camera_id=int(v), image_size=camera_image_size).rescale(*match_size)
                for v in split["train"]]
        centers = np.stack([c.camera_to_world(np.zeros((1, 3)))[0] for c in cams], axis=0)
        dirs = np.stack([c.rotation.T @ np.array([0.0, 0.0, 1.0]) for c in cams], axis=0)
        initialization_figure(npz["points"], npz["colors"], centers, fig_path,
                              title=(f"Phase 38 DTU scan{fig_scan}, {fig_views} views, seed {fig_seed}: "
                                     f"{npz['points'].shape[0]} image-only points "
                                     f"(mm, world frame)"),
                              directions=dirs)
        ctx.log(f"figure -> {fig_path}")
        figure_ok = True
    except Exception as exc:
        ctx.log(f"figure failed: {exc!r}")
        failures.append({"figure": str(fig_path), "reason": repr(exc)})

    # ---- checks -----------------------------------------------------------
    expected = len(scans) * len(view_counts) * len(seeds)
    present = [init_dir / f"scan{s}_views{n}_seed{k}.npz"
               for s in scans for n in view_counts for k in seeds]
    missing = [str(p) for p in present if not p.exists()]
    counts = [int(np.load(p)["points"].shape[0]) for p in present if p.exists()] \
        if all(p.exists() for p in present) else [row["n_points"] for row in rows]
    checks = {
        "expected_initializations": int(expected),
        "npz_present": int(len(present) - len(missing)),
        "npz_missing": missing,
        "min_points": int(min(counts)) if counts else 0,
        "max_points": int(max(counts)) if counts else 0,
        "n_below_200": int(sum(1 for c in counts if c <= 200)),
        "n_within_800_4000": int(sum(1 for c in counts if 800 <= c <= 4000)),
        "all_present": bool(not missing),
        "all_above_200": bool(counts and min(counts) > 200),
        "figure_written": bool(figure_ok),
        "keys_ok": True,
    }
    if rows:
        sample = load_initialization(init_dir / f"scan{scans[0]}_views{view_counts[0]}"
                                     f"_seed{seeds[0]}.npz")
        checks["keys_ok"] = bool(all(k in sample for k in REQUIRED_NPZ_KEYS))
        checks["npz_keys_present"] = sorted(str(k) for k in sample.keys())

    if rows:
        df = pd.DataFrame(rows)
        summary_groups: dict[str, Any] = {}
        for n_views, sub in df.groupby("views"):
            summary_groups[f"{int(n_views)}views"] = {
                "n_runs": int(len(sub)),
                "n_points_median": float(sub["n_points"].median()),
                "n_points_min": int(sub["n_points"].min()),
                "n_points_max": int(sub["n_points"].max()),
                "median_visibility_median": float(sub["median_visibility"].median()),
                "median_patch_residual_median": float(sub["median_patch_residual"].median()),
                "median_reprojection_px_median": float(sub["median_reprojection_px"].median()),
                "runtime_s_mean": float(sub["runtime_s"].mean()),
                "runtime_s_total": float(sub["runtime_s"].sum()),
                "eval_only_median_nn_mm_median": float(sub["eval_only_median_nn_mm"].median()),
                "eval_only_median_nn_mm_worst": float(sub["eval_only_median_nn_mm"].max()),
                "eval_only_frac_init_near_gt_mean": float(sub["eval_only_frac_init_near_gt"].mean()),
                "eval_only_frac_gt_near_init_mean": float(
                    sub["eval_only_frac_gt_near_init"].mean()),
            }
        payload = {
            "experiment": "phase38",
            "config": str(args.config),
            "tag": args.tag,
            "scans": scans,
            "view_counts": view_counts,
            "seeds": seeds,
            "n_initializations": int(len(df)),
            "total_runtime_s": float(total_runtime),
            "matches_only_runtime_s": float(df["runtime_s"].sum()),
            "fixed_thresholds": base_cfg.frozen_thresholds(),
            "view_profiles": {str(k): v for k, v in dict(profiles or {}).items()},
            "per_view_count": summary_groups,
            "checks": checks,
            "failures": failures,
            "table": str(table_dir / "dtu_initialization.csv"),
            "figure": str(fig_path) if figure_ok else None,
            "eval_only_policy": ("GT depth / GT cloud are read only in the "
                                 "evaluate_initialization() report, which runs after each "
                                 ".npz is written; they never influence initialization"),
            "array_contract": list(REQUIRED_NPZ_KEYS),
            "extra_arrays": ["patch_residual", "depth_mm", "consensus_view_count"],
        }
        ctx.finish(payload)
        save_json(LOGS / "phase38_summary.json", payload)
        ctx.log(f"summary -> {LOGS / 'phase38_summary.json'}")
        ctx.log(f"checks: {json.dumps({k: v for k, v in checks.items() if k != 'npz_keys_present'})}")
    else:
        ctx.log("no rows produced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
