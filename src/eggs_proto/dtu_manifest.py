"""DTU data discovery, subset extraction, manifest and fixed view splits.

Data actually present in this workspace (verified 2026-12-08, see INDEX E-09/E-10):

```text
MVSnet/mvsnet/课程- dtu_training.zip              20.45 GB, complete
    dtu_training/Cameras/train/{i:08d}_cam.txt     49 shared cameras, intrinsics for 160x128
    dtu_training/Rectified/scan{N}_train/rect_{v:03d}_{l}_r5000.png   49 views x 7 lightings, 640x512
    dtu_training/Depths/scan{N}_train/depth_map_{i:04d}.pfm           49 GT depth maps, 160x128, mm
MVSnet/mvsnet/preprocessed_inputs/dtu.zip          22 official evaluation scans: 64 cams + 49 full-res JPG
MVSnet/mvsnet/results/dtu_evaluation.zip           MVSNet fused clouds: reference only, NOT ground truth
80_数据集/dtu_mvs_official/Points.zip              Points/stl/stl{N:03d}_total.ply   official GT point clouds
80_数据集/dtu_mvs_official/SampleSet.zip           SampleSet/MVS Data/{ObsMask,Calibration,Rectified,...}
80_数据集/dtu_mvs_official/Depths_raw.zip          Depths/scan{N}{,_train}/depth_map_*.pfm (1600x1200 / 160x128)
80_数据集/dtu_mvs_official/Rectified.zip           official 1600x1200 images (optional, not needed at 48x36)
```

Facts established by measurement in Phase 37 (not assumed):

* the extrinsic translation is in **millimetres** and the GT depth is in millimetres too,
  so world points come out of ``depth_to_world`` directly in the DTU frame (no unit scaling);
* view index ``v`` maps 1:1 to ``rect_{v+1:03d}_3_r5000.png`` and ``depth_map_{v:04d}.pfm``;
  the GT depth lighting is **lighting 3**;
* one single 49-camera rig serves every scan (rectified/canonical frame): unprojecting the
  49 GT depth maps of a scan reproduces the official STL with a GT->prediction median
  distance of 2.3-7.0 mm for the requested scans.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from zipfile import ZipFile

from .dtu_camera import DtuCamera
from .dtu_dataset import GT_SMALL_SIZE, read_pfm

SCAN_TRAIN_RE = re.compile(r"scan(\d+)_train")
SCAN_PLAIN_RE = re.compile(r"scan(\d+)$")
RECT_RE = re.compile(r"rect_(\d+)_(\d+)_r5000\.png$")
DEPTH_RE = re.compile(r"depth_map_(\d+)\.pfm$")
STL_RE = re.compile(r"stl(\d+)_total\.ply$")
OBS_RE = re.compile(r"ObsMask(\d+)_10\.mat$")

DEFAULT_SCANS = (24, 37, 55, 65, 97)
LIGHTING = 3
TRAIN_VIEWS = 49
SOURCE_IMAGE_SIZE = (640, 512)
GT_DEPTH_SIZE = GT_SMALL_SIZE
RENDER_SIZE = (48, 36)

CAMERA_SUBDIR = "cameras"
IMAGE_SUBDIR = "train"
DEPTH_SUBDIR = "depth"
FULL_DEPTH_SUBDIR = "gt_depth_full"
STL_SUBDIR = "gt_cloud"
MASK_SUBDIR = "mask"

CAMERA_FILE_PATTERN = "{view:08d}_cam.txt"
IMAGE_FILE_PATTERN = "rect_{view1:03d}_{lighting}_r5000.png"
DEPTH_FILE_PATTERN = "depth_map_{view:04d}.pfm"
STL_FILE_PATTERN = "stl{scan:03d}_total.ply"
MASK_FILE_PATTERN = "ObsMask{scan}_10.mat"


# --------------------------------------------------------------------------- paths
@dataclass
class DtuPaths:
    """Locations of the DTU archives currently on this machine."""

    mvsnet_root: Path
    official_root: Path

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "DtuPaths":
        return cls(
            mvsnet_root=Path(cfg["dtu_mvsnet_root"]),
            official_root=Path(cfg["dtu_official_root"]),
        )

    # ---- MVSNet-preprocessed derivative (images + shared cameras + 160x128 GT depth)
    @property
    def train_zip(self) -> Path:
        return self.mvsnet_root / "课程- dtu_training.zip"

    @property
    def test_inputs_zip(self) -> Path:
        return self.mvsnet_root / "preprocessed_inputs" / "dtu.zip"

    @property
    def mvsnet_results_zip(self) -> Path:
        return self.mvsnet_root / "results" / "dtu_evaluation.zip"

    # ---- official releases
    @property
    def points_zip(self) -> Path:
        return self.official_root / "Points.zip"

    @property
    def sampleset_zip(self) -> Path:
        return self.official_root / "SampleSet.zip"

    @property
    def depths_raw_zip(self) -> Path:
        return self.official_root / "Depths_raw.zip"

    @property
    def rectified_zip(self) -> Path:
        return self.official_root / "Rectified.zip"

    def describe(self) -> dict[str, dict[str, Any]]:
        out = {}
        for label, path in (
            ("dtu_training", self.train_zip),
            ("test_inputs", self.test_inputs_zip),
            ("mvsnet_results", self.mvsnet_results_zip),
            ("Points", self.points_zip),
            ("SampleSet", self.sampleset_zip),
            ("Depths_raw", self.depths_raw_zip),
            ("Rectified", self.rectified_zip),
        ):
            out[label] = {
                "path": str(path),
                "exists": bool(path.exists()),
                "size_bytes": int(path.stat().st_size) if path.exists() else 0,
            }
        return out


# ------------------------------------------------------------------ archive access
_MEMBER_CACHE: dict[str, list[str]] = {}


def members(zip_path: str | Path) -> list[str]:
    """Zip member names (cached per archive; read-only)."""
    key = str(zip_path)
    if key not in _MEMBER_CACHE:
        with ZipFile(zip_path) as zf:
            _MEMBER_CACHE[key] = zf.namelist()
    return _MEMBER_CACHE[key]


def reset_member_cache() -> None:
    _MEMBER_CACHE.clear()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_member(zip_path: Path, name: str, target: Path, overwrite: bool = False) -> Path:
    """Extract one archive member to ``target`` (idempotent)."""
    if target.exists() and not overwrite:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path) as zf:
        target.write_bytes(zf.read(name))
    return target


# ---------------------------------------------------------------------- discovery
def discover_scans(paths: DtuPaths) -> dict[str, Any]:
    """Inventory of the archives: which scans expose which assets (no extraction)."""
    train_names = members(paths.train_zip) if paths.train_zip.exists() else []
    stl_names = members(paths.points_zip) if paths.points_zip.exists() else []
    obs_names = members(paths.sampleset_zip) if paths.sampleset_zip.exists() else []
    depth_names = members(paths.depths_raw_zip) if paths.depths_raw_zip.exists() else []

    rectified: dict[int, dict[str, int]] = {}
    depths: dict[int, int] = {}
    for name in train_names:
        if not name.endswith(".png"):
            continue
        match = RECT_RE.search(name)
        if not match or match.group(1) == "0":
            continue
        scan_match = re.search(r"dtu_training/Rectified/scan(\d+)_train/", name)
        if not scan_match:
            continue
        scan = int(scan_match.group(1))
        entry = rectified.setdefault(scan, {"files": 0, "lightings": 0, "views": 0})
        entry["files"] += 1
        entry["lightings"] = max(entry["lightings"], 1)
        entry["views"] = max(entry["views"], int(match.group(1)))
    lightings: dict[int, set[int]] = {}
    for name in train_names:
        match = re.search(r"dtu_training/Rectified/scan(\d+)_train/(rect_[0-9]+_([0-9]+)_r5000\.png)$", name)
        if not match:
            continue
        lightings.setdefault(int(match.group(1)), set()).add(int(match.group(3)))
    for name in train_names:
        if not name.endswith(".pfm"):
            continue
        scan_match = re.search(r"dtu_training/Depths/scan(\d+)_train/", name)
        if scan_match:
            depths[int(scan_match.group(1))] = depths.get(int(scan_match.group(1)), 0) + 1

    camera_files = [n for n in train_names
                    if n.startswith("dtu_training/Cameras/train/") and n.endswith("_cam.txt")]

    stl_scans = sorted({int(STL_RE.search(n).group(1)) for n in stl_names if STL_RE.search(n)})
    obs_scans = sorted({int(OBS_RE.search(n).group(1)) for n in obs_names if OBS_RE.search(n)})
    full_depth = {}
    for name in depth_names:
        plain = re.search(r"Depths/scan(\d+)/", name)
        train = re.search(r"Depths/scan(\d+)_train/", name)
        key = None
        kind = None
        if plain:
            key, kind = int(plain.group(1)), "full"
        elif train:
            key, kind = int(train.group(1)), "train"
        if key is None:
            continue
        entry = full_depth.setdefault(key, {"full": 0, "train": 0})
        entry[kind] += 1

    for scan, entry in rectified.items():
        entry["lighting_ids"] = sorted(lightings.get(scan, set()))

    scans = sorted(rectified)
    return {
        "scans_with_images": scans,
        "n_scans_with_images": len(scans),
        "rectified": rectified,
        "depths_small": depths,
        "stl_scans": stl_scans,
        "obs_mask_scans": obs_scans,
        "full_depth": full_depth,
        "camera_train_files": [Path(n).name for n in camera_files],
        "n_camera_train_files": len(camera_files),
        "archives": paths.describe(),
    }


def scan_capability(inventory: dict[str, Any], scan: int) -> dict[str, Any]:
    """What assets the archives expose for one requested scan."""
    return {
        "scan": int(scan),
        "images": bool(inventory["rectified"].get(scan)),
        "n_views": int(inventory["rectified"].get(scan, {}).get("views", 0)),
        "n_rectified_files": int(inventory["rectified"].get(scan, {}).get("files", 0)),
        "lighting_ids": inventory["rectified"].get(scan, {}).get("lighting_ids", []),
        "n_gt_depth": int(inventory["depths_small"].get(scan, 0)),
        "gt_point_cloud": int(scan) in inventory["stl_scans"],
        "obs_mask": int(scan) in inventory["obs_mask_scans"],
        "full_depth_maps": int(inventory["full_depth"].get(scan, {}).get("full", 0)),
        "n_cameras": int(inventory["n_camera_train_files"]),
    }


# --------------------------------------------------------------------- extraction
def extract_scan(
    paths: DtuPaths,
    scan: int,
    cache: Path,
    lighting: int = LIGHTING,
    full_depth_views: Iterable[int] = (),
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract one scan's assets into ``cache/scan{scan}/`` (idempotent)."""
    dest = Path(cache) / f"scan{scan}"
    counts = {"images": 0, "depth": 0, "cameras": 0, "full_depth": 0,
              "gt_cloud": 0, "mask": 0}

    # ---- shared 49-camera rig (cam file index == view index) ----
    if paths.train_zip.exists():
        for name in members(paths.train_zip):
            if not (name.startswith("dtu_training/Cameras/train/") and name.endswith("_cam.txt")):
                continue
            _write_member(paths.train_zip, name,
                          dest / CAMERA_SUBDIR / Path(name).name, overwrite)
            counts["cameras"] += 1

    # ---- rectified images, requested lighting only ----
    if paths.train_zip.exists():
        prefix = f"dtu_training/Rectified/scan{scan}_train/"
        for name in members(paths.train_zip):
            if not name.startswith(prefix) or not name.endswith(".png"):
                continue
            match = RECT_RE.search(name)
            if not match or int(match.group(2)) != int(lighting):
                continue
            _write_member(paths.train_zip, name,
                          dest / IMAGE_SUBDIR / Path(name).name, overwrite)
            counts["images"] += 1

    # ---- 160x128 GT depth maps (evaluation only) ----
    if paths.train_zip.exists():
        prefix = f"dtu_training/Depths/scan{scan}_train/"
        for name in members(paths.train_zip):
            if not (name.startswith(prefix) and name.endswith(".pfm")):
                continue
            _write_member(paths.train_zip, name,
                          dest / DEPTH_SUBDIR / Path(name).name, overwrite)
            counts["depth"] += 1

    # ---- official STL ground-truth cloud (evaluation only) ----
    if paths.points_zip.exists():
        member = f"Points/stl/{STL_FILE_PATTERN.format(scan=scan)}"
        if member in members(paths.points_zip):
            _write_member(paths.points_zip, member,
                          dest / STL_SUBDIR / Path(member).name, overwrite)
            counts["gt_cloud"] += 1

    # ---- official observability mask (3D voxel mask used by the DTU protocol) ----
    if paths.sampleset_zip.exists():
        member = f"SampleSet/MVS Data/ObsMask/{MASK_FILE_PATTERN.format(scan=scan)}"
        if member in members(paths.sampleset_zip):
            _write_member(paths.sampleset_zip, member,
                          dest / MASK_SUBDIR / Path(member).name, overwrite)
            counts["mask"] += 1

    # ---- optional full-resolution GT depth (cross-check only; view mapping unverified) ----
    wanted = {f"depth_map_{int(v):04d}.pfm" for v in full_depth_views}
    if wanted and paths.depths_raw_zip.exists():
        for name in members(paths.depths_raw_zip):
            if not name.endswith(".pfm") or Path(name).name not in wanted:
                continue
            if not name.startswith(f"Depths/scan{scan}/"):
                continue
            _write_member(paths.depths_raw_zip, name,
                          dest / FULL_DEPTH_SUBDIR / Path(name).name, overwrite)
            counts["full_depth"] += 1

    return {"scan": int(scan), "dest": str(dest), **counts}


# ----------------------------------------------------------------------- manifest
def build_manifest(
    paths: DtuPaths,
    inventory: dict[str, Any],
    scans: Iterable[int],
    cache: Path,
    lighting: int = LIGHTING,
    source_image_size: tuple[int, int] = SOURCE_IMAGE_SIZE,
    render_size: tuple[int, int] = RENDER_SIZE,
) -> dict[str, Any]:
    """Manifest with the fields required by the experiment manual (section 2)."""
    out_scans: dict[str, Any] = {}
    cache = Path(cache)

    for scan in scans:
        scan_dir = cache / f"scan{scan}"
        images = sorted((scan_dir / IMAGE_SUBDIR).glob("*.png")) if (scan_dir / IMAGE_SUBDIR).exists() else []
        depths = sorted((scan_dir / DEPTH_SUBDIR).glob("*.pfm")) if (scan_dir / DEPTH_SUBDIR).exists() else []
        cameras = sorted((scan_dir / CAMERA_SUBDIR).glob("*_cam.txt")) if (scan_dir / CAMERA_SUBDIR).exists() else []
        clouds = sorted((scan_dir / STL_SUBDIR).glob("*.ply")) if (scan_dir / STL_SUBDIR).exists() else []
        masks = sorted((scan_dir / MASK_SUBDIR).glob("*.mat")) if (scan_dir / MASK_SUBDIR).exists() else []
        full_depths = sorted((scan_dir / FULL_DEPTH_SUBDIR).glob("*.pfm")) \
            if (scan_dir / FULL_DEPTH_SUBDIR).exists() else []

        camera_reports = []
        for cam_path in cameras[:TRAIN_VIEWS]:
            view = int(cam_path.name.split("_")[0])
            cam = DtuCamera.from_file(cam_path, camera_id=view, image_size=GT_DEPTH_SIZE)
            camera_reports.append({
                "file": cam_path.name,
                "view": view,
                **cam.validation_report(),
                "intrinsics_fx": float(cam.intrinsics[0, 0]),
                "intrinsics_fy": float(cam.intrinsics[1, 1]),
                "intrinsics_cx": float(cam.intrinsics[0, 2]),
                "intrinsics_cy": float(cam.intrinsics[1, 2]),
                "extrinsic_translation_mm": cam.translation.round(4).tolist(),
            })

        render_cams = []
        if cameras:
            base = DtuCamera.from_file(cameras[0], image_size=GT_DEPTH_SIZE)
            at_source = base.rescale(*source_image_size)
            scaled = base.rescale(*render_size)
            render_cams.append({
                "source_size": list(source_image_size),
                "render_size": list(render_size),
                "camera_0_native_160x128": base.to_dict(),
                "camera_0_at_source": at_source.to_dict(),
                "camera_0_at_render": scaled.to_dict(),
            })

        missing = []
        if len(images) < TRAIN_VIEWS:
            missing.append(f"images({len(images)}/{TRAIN_VIEWS})")
        if len(depths) < TRAIN_VIEWS:
            missing.append(f"gt_depth({len(depths)}/{TRAIN_VIEWS})")
        if len(cameras) < TRAIN_VIEWS:
            missing.append(f"cameras({len(cameras)}/{TRAIN_VIEWS})")
        if not clouds:
            missing.append("gt_point_cloud(stl)")
        if not masks:
            missing.append("obs_mask")

        out_scans[f"scan{scan}"] = {
            "scan": int(scan),
            "capability": scan_capability(inventory, scan),
            "train_images": [p.name for p in images],
            "camera_files": [p.name for p in cameras],
            "gt_depth_small": [p.name for p in depths],
            "gt_depth_full_sampled": [p.name for p in full_depths],
            "gt_point_cloud": [str(scan_dir / STL_SUBDIR / c.name) for c in clouds],
            "mask_files": [str(scan_dir / MASK_SUBDIR / m.name) for m in masks],
            "foreground_mask": None,
            "image_size_source": list(source_image_size),
            "image_size_gt_depth": list(GT_DEPTH_SIZE),
            "image_size_render": list(render_size),
            "n_views": TRAIN_VIEWS,
            "lighting": int(lighting),
            "view_file_map": {
                "cameras": CAMERA_FILE_PATTERN,
                "images": IMAGE_FILE_PATTERN,
                "gt_depth": DEPTH_FILE_PATTERN,
                "index_rule": "view v (0-based) -> camera v, image v+1, depth_map v",
            },
            "camera_validation": camera_reports,
            "camera_validation_summary": {
                "n": len(camera_reports),
                "all_orthogonal": all(c["rotation_orthogonal"] for c in camera_reports) if camera_reports else False,
                "all_proper": all(c["rotation_proper"] for c in camera_reports) if camera_reports else False,
                "max_orthogonality_err": max((c["rotation_orthogonality_max_err"] for c in camera_reports),
                                             default=float("nan")),
                "max_ray_norm_err": max((c["ray_norm_max_err"] for c in camera_reports), default=float("nan")),
                "all_normalized": all(c["ray_direction_normalized"] for c in camera_reports) if camera_reports else False,
                "principal_points_in_frame": all(c["principal_point_in_frame"] for c in camera_reports)
                if camera_reports else False,
                "intrinsics_complete": bool(camera_reports),
                "extrinsics_complete": bool(camera_reports),
            },
            "render_camera_example": render_cams[0] if render_cams else None,
            "missing": missing,
            "sha256": {
                "camera_sample": _sha256_file(cameras[0]) if cameras else None,
                "image_sample": _sha256_file(images[0]) if images else None,
                "gt_cloud_sample": _sha256_file(clouds[0]) if clouds else None,
            },
        }

    manifest = {
        "dataset": "DTU MVS Data Set 2014",
        "phase": "phase37",
        "source": {
            "mvsnet_preprocessed": str(paths.train_zip),
            "gt_point_cloud": str(paths.points_zip),
            "calibration_and_mask": str(paths.sampleset_zip),
            "full_resolution_depth": str(paths.depths_raw_zip),
        },
        "archives": inventory["archives"],
        "cache_dir": str(cache),
        "lighting": int(lighting),
        "n_scans_with_images": inventory["n_scans_with_images"],
        "scans_available": inventory["scans_with_images"],
        "image_size_source": list(source_image_size),
        "image_size_gt_depth": list(GT_DEPTH_SIZE),
        "image_size_render": list(render_size),
        "train_views_per_scan": TRAIN_VIEWS,
        "camera_model": {
            "projection": "pinhole",
            "extrinsic": "world->camera, OpenCV convention, translation in millimetres",
            "depth_units": "millimetres",
            "shared_rig": True,
            "shared_rig_note": ("one 49-camera rig serves every scan (rectified/canonical frame); "
                                "verified against official STL in Phase 37"),
        },
        "gt_policy": {
            "gt_depth": "evaluation only (no init, no loss, no pruning, no view selection)",
            "gt_point_cloud": "evaluation only (Chamfer / precision / recall / F-score / normal error)",
            "obs_mask": "evaluation only (official 3D observability mask, 10 mm margin)",
            "foreground_mask": ("not shipped by DTU in the archives we have; masked metrics use a mask "
                                "derived from the GT point cloud z-buffer coverage, identical for all methods"),
            "lighting": "lighting 3 is the lighting that carries GT depth",
        },
        "scans": out_scans,
        "missing_global": [],
    }
    if not out_scans:
        manifest["missing_global"].append("no scan found in the archives")
    return manifest


# ------------------------------------------------------------------------- splits
def spread_order(points: np.ndarray, start: int | None = None) -> list[int]:
    """Greedy farthest-point ordering of ``points`` (max-min 3D distance).

    The 49-view DTU rig is a 3D shell of camera centres (not a turntable ring: the
    azimuth spans -55..68 deg and the camera height zig-zags 20..720 mm), so view
    spread is measured in metric camera-centre space rather than in index space.
    """

    n = points.shape[0]
    if n == 0:
        return []
    dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    first = int(np.argmax(dist.sum(axis=1))) if start is None else int(start)
    order = [first]
    mindist = dist[first].copy()
    mindist[first] = -1.0
    for _ in range(n - 1):
        nxt = int(np.argmax(mindist))
        order.append(nxt)
        mindist = np.minimum(mindist, dist[nxt])
        mindist[nxt] = -1.0
    return order


def _scan_view_centers(manifest: dict[str, Any], cache: Path, scan_key: str) -> np.ndarray:
    scan_dir = Path(cache) / scan_key
    sizes = tuple(manifest["image_size_gt_depth"])
    centers = []
    for name in manifest["scans"][scan_key]["camera_files"]:
        cam = DtuCamera.from_file(scan_dir / CAMERA_SUBDIR / name, image_size=sizes)
        centers.append(cam.camera_to_world(np.zeros((1, 3)))[0])
    return np.stack(centers, axis=0) if centers else np.zeros((0, 3))


def write_splits(
    manifest: dict[str, Any],
    cache: Path,
    split_dir: Path,
    view_counts: Iterable[int] = (3, 6, 12),
    n_validation: int = 2,
    n_test: int = 8,
    seeds: Iterable[int] = (0, 1, 2),
    seed_rotation: int = 3,
) -> dict[str, Any]:
    """Fixed per-scan view splits: widely spread train / validation / test views.

    Views are ordered by ``spread_order`` (greedy max-min distance between camera
    centres).  Test views then take one out of every ``n_views // n_test`` spread
    positions, validation views sit between two test views (intermediate viewpoints,
    manual section 3.2), and the train subset is picked spread over what is left.
    ``seed`` rotates that role assignment, so different seeds see different - but
    equally spread - view sets; GT is never involved, and the split files record
    everything needed to reproduce them.
    """
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    for scan_key, scan_data in manifest["scans"].items():
        n_views = len(scan_data["camera_files"]) or len(scan_data["train_images"])
        if n_views == 0:
            continue
        order = spread_order(_scan_view_centers(manifest, cache, scan_key))
        step = max(1, n_views // max(1, int(n_test)))
        splits: dict[str, Any] = {}
        for seed in seeds:
            shift = (int(seed) * int(seed_rotation)) % n_views
            test_ranks = [(shift + step * m) % n_views for m in range(int(n_test))]
            val_ranks = [(shift + step * m + step // 2) % n_views for m in range(int(n_validation))]
            test = sorted({order[r] for r in test_ranks})
            validation = sorted({order[r] for r in val_ranks} - set(test))
            taken = set(test) | set(validation)
            remaining = [i for i in order if i not in taken]
            for count in view_counts:
                if int(count) > len(remaining):
                    continue
                positions = np.linspace(0, len(remaining) - 1, int(count)).round().astype(int)
                train = sorted({remaining[int(i)] for i in positions})
                splits[f"{count}views_seed{seed}"] = {
                    "train": train,
                    "validation": validation,
                    "test": test,
                    "n_train": len(train),
                    "n_validation": len(validation),
                    "n_test": len(test),
                    "seed": int(seed),
                    "disjoint": bool(not (set(train) & set(validation))
                                     and not (set(train) & set(test))
                                     and not (set(validation) & set(test))),
                    "selection_rule": ("greedy 3D camera-centre spread; test = every "
                                       f"{step}th spread position shifted by {shift}, "
                                       "validation = positions between test views"),
                }
        payload = {
            "scan": scan_data["scan"],
            "n_available_views": n_views,
            "lighting": manifest["lighting"],
            "image_size_source": manifest["image_size_source"],
            "image_size_render": manifest["image_size_render"],
            "view_file_map": scan_data["view_file_map"],
            "spread_order": order,
            "gt_policy": "test GT (depth / point cloud / mask) never used for training",
            "splits": splits,
        }
        split_file = split_dir / f"{scan_key}_views.json"
        split_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        out[scan_key] = {"file": str(split_file), "splits": splits}
    return out


# ------------------------------------------------------------ geometry self-check
def read_ply_xyz(path: str | Path, max_points: int | None = None, seed: int = 0) -> np.ndarray:
    """Read positions from a binary/ascii PLY (DTU ``stlXXX_total.ply``)."""
    path = Path(path)
    with path.open("rb") as handle:
        data = handle.read()
    header_end = data.index(b"end_header")
    first_newline = data.index(b"\n", header_end) + 1
    header = data[:first_newline].decode("ascii", "replace").splitlines()
    n_vertices = None
    dtype_list = []
    ascii_format = False
    for line in header:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format" and "ascii" in line:
            ascii_format = True
        if line.startswith("element vertex"):
            n_vertices = int(parts[-1])
        if line.startswith("property") and len(parts) >= 3:
            ptype = {"char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
                     "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4",
                     "float": "<f4", "float32": "<f4", "double": "<f8"}[parts[1]]
            dtype_list.append((parts[2], ptype))
    if n_vertices is None:
        raise ValueError(f"{path}: no vertex element")
    if ascii_format:
        tokens = data[first_newline:].split()
        width = len(dtype_list)
        arr = np.array([float(t) for t in tokens[:n_vertices * width]], dtype=np.float64).reshape(-1, width)
    else:
        dtype = np.dtype(dtype_list)
        arr = np.frombuffer(data[first_newline:first_newline + n_vertices * dtype.itemsize], dtype=dtype)
        arr = np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(np.float64) \
            if all(k in arr.dtype.names for k in ("x", "y", "z")) else arr.astype(np.float64)
    xyz = arr[:, :3]
    if max_points is not None and xyz.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        xyz = xyz[rng.choice(xyz.shape[0], int(max_points), replace=False)]
    return xyz


def depth_maps_to_world(scan_dir: Path, view_ids: Iterable[int],
                        camera_image_size: tuple[int, int] = GT_DEPTH_SIZE) -> np.ndarray:
    """Unproject the extracted 160x128 GT depth maps into the DTU world frame (mm)."""
    scan_dir = Path(scan_dir)
    points = []
    for vid in view_ids:
        cam = DtuCamera.from_file(scan_dir / CAMERA_SUBDIR / CAMERA_FILE_PATTERN.format(view=int(vid)),
                                  camera_id=int(vid), image_size=camera_image_size)
        depth = read_pfm(scan_dir / DEPTH_SUBDIR / DEPTH_FILE_PATTERN.format(view=int(vid)))
        h, w = depth.shape
        xs, ys = np.meshgrid(np.arange(w), np.arange(h))
        pixels = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=-1).astype(np.float64)
        flat = depth.reshape(-1).astype(np.float64)
        keep = flat > 0.0
        world = cam.depth_to_world(flat[keep], pixels[keep])
        points.append(world)
    return np.concatenate(points, axis=0) if points else np.zeros((0, 3))


def geometry_consistency_check(
    manifest: dict[str, Any],
    cache: Path,
    max_gt_points: int = 150_000,
    max_pred_points: int = 150_000,
    seed: int = 7,
) -> list[dict[str, Any]]:
    """Compare unprojected GT depth against the official STL (no model involved).

    This validates the whole evaluation chain before any training: units, camera
    extrinsics, view index mapping and the GT point cloud are all checked at once.
    """
    from scipy.spatial import cKDTree

    rows = []
    for scan_key, scan_data in manifest["scans"].items():
        scan = int(scan_data["scan"])
        cloud_paths = scan_data["gt_point_cloud"]
        if not cloud_paths:
            continue
        pred = depth_maps_to_world(Path(cache) / scan_key, range(TRAIN_VIEWS))
        ref = read_ply_xyz(cloud_paths[0], max_points=max_gt_points, seed=seed)
        rng = np.random.default_rng(seed)
        if pred.shape[0] > max_pred_points:
            pred = pred[rng.choice(pred.shape[0], max_pred_points, replace=False)]
        d_ref_to_pred, _ = cKDTree(pred).query(ref, k=1)
        d_pred_to_ref, _ = cKDTree(ref).query(pred, k=1)
        rows.append({
            "scan": scan,
            "n_pred_points": int(pred.shape[0]),
            "n_gt_points": int(ref.shape[0]),
            "gt_to_pred_median_mm": float(np.median(d_ref_to_pred)),
            "gt_to_pred_mean_mm": float(d_ref_to_pred.mean()),
            "gt_to_pred_p90_mm": float(np.percentile(d_ref_to_pred, 90)),
            "gt_to_pred_frac_within_10mm": float((d_ref_to_pred < 10.0).mean()),
            "pred_to_gt_median_mm": float(np.median(d_pred_to_ref)),
            "pred_to_gt_mean_mm": float(d_pred_to_ref.mean()),
        })
    return rows


# ------------------------------------------------------------------------- figure
def camera_layout_figure(manifest: dict[str, Any], cache: Path, out_path: Path,
                         scan_key: str | None = None) -> None:
    """Camera centres, view directions and camera heights for one scan."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scan_key = scan_key or next(iter(manifest["scans"]))
    scan_data = manifest["scans"][scan_key]
    scan_dir = Path(cache) / scan_key
    cameras = [DtuCamera.from_file(scan_dir / CAMERA_SUBDIR / name, camera_id=int(name.split("_")[0]),
                                   image_size=tuple(manifest["image_size_gt_depth"]))
               for name in scan_data["camera_files"]]
    centers = np.stack([c.camera_to_world(np.zeros((1, 3)))[0] for c in cameras])
    dirs = np.einsum("nji,j->ni", np.stack([c.rotation for c in cameras]),
                     np.array([0.0, 0.0, 1.0]))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), layout="constrained")
    scatter = axes[0].scatter(centers[:, 0], centers[:, 1], c=np.arange(len(centers)),
                              s=26, cmap="viridis")
    for i in range(0, len(centers), 3):
        axes[0].arrow(centers[i, 0], centers[i, 1], 40 * dirs[i, 0], 40 * dirs[i, 1],
                      head_width=6, length_includes_head=True, alpha=0.5)
    axes[0].set_xlabel("world x (mm)")
    axes[0].set_ylabel("world y (mm)")
    axes[0].set_title(f"{scan_key}: 49 camera centres + view directions (top view)")
    axes[0].set_aspect("equal")
    axes[0].grid(alpha=0.3)
    fig.colorbar(scatter, ax=axes[0], label="view index")
    axes[1].plot(np.arange(len(centers)), centers[:, 2], "o-", ms=3, lw=0.8, color="tab:blue")
    axes[1].set_xlabel("view index")
    axes[1].set_ylabel("world z (mm)")
    axes[1].set_title("camera height along z (49-view rig)")
    axes[1].grid(alpha=0.3)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
