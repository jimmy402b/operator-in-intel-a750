"""Phase 37 - DTU data discovery, subset extraction, camera validation, view splits.

Reads the archives currently on this machine (see ``eggs_proto.dtu_manifest`` for the
full inventory), extracts the requested scans into ``results/dtu/cache``, and writes:

* ``results/dtu/dtu_manifest.json``      - per-scan asset lists, sizes, gaps
* ``results/dtu/splits/scanXXX_views.json`` - fixed train/validation/test splits
* ``results/dtu/figures/camera_layout.png`` - 49-camera rig visualisation
* ``results/dtu/tables/dtu_asset_inventory.csv``
* ``results/dtu/tables/dtu_geometry_check.csv`` - unprojected GT depth vs official STL
* ``results/logs/phase37_summary.json``

Nothing here uses a learned model; GT depth / GT cloud are evaluation-only assets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import LOGS, TABLES, save_json
from .continuous_common import RunContext, load_config, write_frame

from eggs_proto.dtu_manifest import (DtuPaths, build_manifest, camera_layout_figure,
                                     discover_scans, extract_scan,
                                     geometry_consistency_check, scan_capability,
                                     write_splits, TRAIN_VIEWS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 37 DTU manifest")
    parser.add_argument("--config", default="configs/exp37.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase37", cfg, run_id="phase37_dtu_manifest")
    ctx.save_config()

    scans = [int(s) for s in cfg.get("scans", [24, 37, 55, 65, 97])]
    lighting = int(cfg.get("lighting", 3))
    cache = Path(cfg.get("cache_dir", "results/dtu/cache"))
    results_dir = Path(cfg.get("results_dir", "results/dtu"))
    for sub in ("splits", "figures", "tables", "logs", "initialization"):
        (results_dir / sub).mkdir(parents=True, exist_ok=True)
    (TABLES / "dtu").mkdir(parents=True, exist_ok=True)

    paths = DtuPaths.from_config(cfg)
    ctx.log(f"mvsnet root: {paths.mvsnet_root}")
    ctx.log(f"official root: {paths.official_root}")
    for label, info in paths.describe().items():
        ctx.log(f"archive {label}: exists={info['exists']} size={info['size_bytes'] / 1e9:.2f} GB {info['path']}")

    inventory = discover_scans(paths)
    ctx.log(f"archives expose {inventory['n_scans_with_images']} scans with images; "
            f"{len(inventory['stl_scans'])} with STL; {len(inventory['obs_mask_scans'])} with ObsMask; "
            f"{inventory['n_camera_train_files']} shared camera files")
    ctx.log(f"manual-recommended scans present: "
            f"{[s for s in cfg.get('scans_recommended_by_manual', []) if s in inventory['scans_with_images']]}")

    capabilities = {scan: scan_capability(inventory, scan) for scan in scans}
    chosen, skipped = [], []
    for scan in scans:
        cap = capabilities[scan]
        if cap["images"] and cap["n_gt_depth"] and cap["n_cameras"] >= TRAIN_VIEWS:
            chosen.append(scan)
        else:
            skipped.append(scan)
            ctx.log(f"scan{scan}: insufficient assets -> {cap}")
    if skipped:
        ctx.log(f"scans skipped (incomplete): {skipped}")

    extracted = {}
    full_depth_views = [int(v) for v in cfg.get("extract_full_depth_views", []) or []]
    for scan in chosen:
        result = extract_scan(paths, scan, cache, lighting=lighting,
                              full_depth_views=full_depth_views)
        extracted[f"scan{scan}"] = result
        ctx.log(f"scan{scan} extracted: {result['images']} images, {result['depth']} GT depths, "
                f"{result['cameras']} cameras, {result['gt_cloud']} STL, {result['mask']} ObsMask")

    manifest = build_manifest(
        paths, inventory, chosen, cache, lighting=lighting,
        source_image_size=tuple(cfg.get("source_image_size", [640, 512])),
        render_size=tuple(cfg.get("train_size", [48, 36])),
    )
    manifest["config"] = {
        "scans_requested": scans,
        "scans_used": chosen,
        "scans_skipped": skipped,
        "view_counts": [int(v) for v in cfg.get("view_counts", [3, 6, 12])],
        "split_seeds": [int(s) for s in cfg.get("split_seeds", [0, 1, 2])],
        "lighting": lighting,
    }
    manifest["capabilities"] = {f"scan{s}": c for s, c in capabilities.items()}
    if skipped:
        manifest["missing_global"].append(f"requested scans with incomplete assets: {skipped}")

    # ---- geometry self-check: unproject GT depth, compare with the official STL ----
    geo_rows = geometry_consistency_check(
        manifest, cache,
        max_gt_points=int(cfg.get("geometry_check_max_points", 150_000)),
        max_pred_points=int(cfg.get("geometry_check_max_points", 150_000)),
    )
    geometry_summary = {}
    if geo_rows:
        df_geo = pd.DataFrame(geo_rows)
        write_frame(df_geo, "tables", str(Path("dtu") / "dtu_geometry_check.csv"))
        geometry_summary = {
            "n_scans": len(geo_rows),
            "gt_to_pred_median_mm": {f"scan{int(r['scan'])}": float(r["gt_to_pred_median_mm"]) for r in geo_rows},
            "gt_to_pred_mean_mm": {f"scan{int(r['scan'])}": float(r["gt_to_pred_mean_mm"]) for r in geo_rows},
            "gt_to_pred_p90_mm": {f"scan{int(r['scan'])}": float(r["gt_to_pred_p90_mm"]) for r in geo_rows},
            "gt_to_pred_frac_within_10mm": {f"scan{int(r['scan'])}": float(r["gt_to_pred_frac_within_10mm"])
                                            for r in geo_rows},
            "worst_median_mm": float(max(r["gt_to_pred_median_mm"] for r in geo_rows)),
            "interpretation": ("unprojected 49-view GT depth vs official STL; validates units (mm), "
                               "camera extrinsics, view index mapping and the GT cloud itself"),
            "passed": bool(max(r["gt_to_pred_median_mm"] for r in geo_rows) < 15.0),
        }
        manifest["geometry_check"] = geometry_summary
        ctx.log(f"geometry check medians (mm): {geometry_summary['gt_to_pred_median_mm']}")

    manifest_path = results_dir / "dtu_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ctx.log(f"manifest -> {manifest_path}")

    # ---- fixed view splits (seed-only, never GT-dependent) ----
    splits = write_splits(
        manifest, cache, results_dir / "splits",
        view_counts=[int(v) for v in cfg.get("view_counts", [3, 6, 12])],
        n_validation=int(cfg.get("n_validation", 2)),
        n_test=int(cfg.get("n_test", 8)),
        seeds=[int(s) for s in cfg.get("split_seeds", [0, 1, 2])],
        seed_rotation=int(cfg.get("seed_rotation", 3)),
    )
    ctx.log(f"splits -> {len(splits)} files under {results_dir / 'splits'}")

    # ---- camera layout figure ----
    figure = results_dir / "figures" / "camera_layout.png"
    camera_layout_figure(manifest, cache, figure)
    ctx.log(f"figure -> {figure}")

    # ---- asset inventory table ----
    rows = []
    for scan_key, scan_data in manifest["scans"].items():
        summary = scan_data["camera_validation_summary"]
        rows.append({
            "scan": scan_data["scan"],
            "n_train_images": len(scan_data["train_images"]),
            "n_cameras": len(scan_data["camera_files"]),
            "n_gt_depth_small": len(scan_data["gt_depth_small"]),
            "n_gt_point_cloud": len(scan_data["gt_point_cloud"]),
            "n_mask_files": len(scan_data["mask_files"]),
            "lighting": scan_data["lighting"],
            "image_size_source": "x".join(str(v) for v in scan_data["image_size_source"]),
            "image_size_gt_depth": "x".join(str(v) for v in scan_data["image_size_gt_depth"]),
            "image_size_render": "x".join(str(v) for v in scan_data["image_size_render"]),
            "all_rotations_orthogonal": summary["all_orthogonal"],
            "all_rotations_proper": summary["all_proper"],
            "max_orthogonality_err": summary["max_orthogonality_err"],
            "all_rays_normalized": summary["all_normalized"],
            "principal_points_in_frame": summary["principal_points_in_frame"],
            "intrinsics_complete": summary["intrinsics_complete"],
            "extrinsics_complete": summary["extrinsics_complete"],
            "missing": "; ".join(scan_data["missing"]),
        })
    df = pd.DataFrame(rows)
    write_frame(df, "tables", str(Path("dtu") / "dtu_asset_inventory.csv"))
    ctx.log(f"inventory table -> results/tables/dtu/dtu_asset_inventory.csv ({len(df)} rows)")

    # ---- camera intrinsics sanity across scans (the rig is shared) ----
    cam_consistency = {}
    for scan_key, scan_data in manifest["scans"].items():
        first = scan_data["camera_validation"][0]
        cam_consistency[scan_key] = {
            "fx": first["intrinsics_fx"],
            "fy": first["intrinsics_fy"],
            "cx": first["intrinsics_cx"],
            "cy": first["intrinsics_cy"],
            "translation_mm": first["extrinsic_translation_mm"],
        }

    payload = {
        "experiment": "phase37",
        "mvsnet_root": str(paths.mvsnet_root),
        "official_root": str(paths.official_root),
        "scans_used": chosen,
        "scans_skipped": skipped,
        "manifest": str(manifest_path),
        "splits": {k: v["file"] for k, v in splits.items()},
        "figure": str(figure),
        "n_scans_with_images": inventory["n_scans_with_images"],
        "n_scans_with_stl": len(inventory["stl_scans"]),
        "n_scans_with_obs_mask": len(inventory["obs_mask_scans"]),
        "n_camera_train_files": inventory["n_camera_train_files"],
        "extracted": extracted,
        "capabilities": {f"scan{s}": c for s, c in capabilities.items()},
        "camera_validation": {scan: d["camera_validation_summary"] for scan, d in manifest["scans"].items()},
        "camera_consistency": cam_consistency,
        "geometry_check": geometry_summary,
        "gt_policy": manifest["gt_policy"],
        "missing_global": manifest["missing_global"],
        "image_sizes": {
            "source": manifest["image_size_source"],
            "gt_depth": manifest["image_size_gt_depth"],
            "render": manifest["image_size_render"],
        },
    }
    ctx.finish(payload)
    save_json(LOGS / "phase37_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

