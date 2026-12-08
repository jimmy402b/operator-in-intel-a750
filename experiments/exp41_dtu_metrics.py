"""Phase 41 - DTU geometry + appearance metrics (evaluation only, no training).

Reads a *runs manifest* describing the Phase 40 prediction artefacts and computes,
for every run, the manual's section-41 metric block:

geometry (prediction cloud vs the official DTU STL cloud)
    Chamfer (mean/median/p90, mm), precision/recall/F-score at 1/2/5 mm,
    normal angular error (mean/median/accuracy@10 deg), coverage at 1 mm,
    all three reported **before and after** the official 3D obs mask;
depth (evaluation-side GT depth)
    z-buffer depth from the GT cloud, MAE / AbsRel / RMSE / valid fraction /
    delta<1.25 (mm), against the official 160x128 -> 48x36 GT depth;
appearance (held-out views, 48x36)
    masked + unmasked PSNR / SSIM, LPIPS explicitly unavailable (no fabricated value).

Mask rule for the masked appearance metrics (no official DTU per-pixel foreground
mask exists in the archives here):

    mask = (GT depth valid) AND (GT point-cloud z-buffer coverage)

computed on the evaluation side only and identical for every method.

Runs manifest schema (JSON: a list or ``{"runs": [...]}``; CSV: one row per run,
list-valued columns as ``"17,19,22"``)::

    run_id        unique run label (required)
    scan          DTU scan number, e.g. 24 (required)
    method        method label used for aggregation (required)
    views         number of train views (label used by the grouping tables)
    seed          training seed
    split         split name key inside results/dtu/splits/scanNNN_views.json,
                  e.g. "6views_seed0" (used when view lists are not given)
    test_views    explicit test view ids (optional, overrides ``split``)
    train_views / validation_views   optional role lists
    pred_cloud    path to the predicted point cloud (.ply)
    pred_images_dir / pred_images_pattern   one rendered image per view
                  (pattern uses ``{view}`` and ``{scan}``, e.g. "view_{view:04d}.png")
    pred_depth_dir / pred_depth_pattern     one rendered depth map per view
                  (.npy/.npz/.pfm)
    outputs       JSON only: {"17": {"image": "...", "depth": "..."}, ...}

If the manifest is missing or has no runs the script prints that the Phase 40
artefacts do not exist yet, runs the known-answer selftest, still writes the metric
tables/logs and exits 0.

Outputs
    results/tables/dtu/dtu_view_metrics.csv
    results/tables/dtu/dtu_geometry_metrics.csv
    results/tables/dtu/dtu_statistics.csv
    results/dtu/logs/phase41_metrics.json      (includes the ``selftest`` block)
    results/dtu/figures/phase41_*.png          (1-2 comparison plots)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .common import LOGS, PROJECT_ROOT, TABLES, save_json
from .continuous_common import RunContext, load_config, write_frame

from eggs_proto.dtu_camera import DtuCamera
from eggs_proto.dtu_dataset import load_color, load_gt_depth, read_pfm
from eggs_proto.dtu_manifest import DEPTH_FILE_PATTERN, MASK_FILE_PATTERN, STL_FILE_PATTERN
from eggs_proto.dtu_manifest import depth_maps_to_world
from eggs_proto.dtu_metrics import (
    DEFAULT_MAX_POINTS,
    EVALUATION_MASK_DEFINITION,
    LPIPS_UNAVAILABLE,
    NORMAL_DEFINITION,
    VOXEL_RULE,
    appearance_metrics,
    apply_obs_mask,
    chamfer,
    depth_metrics,
    depth_z_buffer,
    estimate_point_normals,
    evaluation_mask,
    flatten_metrics,
    load_obs_mask,
    lpips,
    masked_geometry_metrics,
    match_clouds,
    normal_error,
    precision_recall_fscore,
    psnr,
    read_ply_points_normals,
    sample_points,
    ssim,
    voxel_downsample,
)

PROJECT_ROOT = PROJECT_ROOT


# --------------------------------------------------------------------------- #
# config accessors
# --------------------------------------------------------------------------- #
def _block(cfg: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = cfg.get(name, {})
    return dict(value) if isinstance(value, Mapping) else {}


class Params:
    """Resolved metric parameters (config -> plain attributes)."""

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        self.results_dir = Path(cfg.get("results_dir", "results/dtu"))
        self.cache_dir = Path(cfg.get("cache_dir", "results/dtu/cache"))
        self.splits_dir = Path(cfg.get("splits_dir", "results/dtu/splits"))
        self.runs_manifest = Path(cfg.get("runs_manifest", "results/dtu/runs_manifest.json"))
        self.scans = [int(s) for s in cfg.get("scans", [24, 37, 55, 65, 97])]
        self.render_size = tuple(int(v) for v in cfg.get("render_size", [48, 36]))
        self.gt_depth_size = tuple(int(v) for v in cfg.get("gt_depth_size", [160, 128]))
        self.default_split = str(cfg.get("default_split", "6views_seed0"))

        geo = _block(cfg, "geometry")
        self.max_points = int(geo.get("max_points", DEFAULT_MAX_POINTS))
        self.thresholds_mm = tuple(float(t) for t in geo.get("thresholds_mm", [1.0, 2.0, 5.0]))
        self.coverage_radius_mm = float(geo.get("coverage_radius_mm", 1.0))
        self.voxel_mm = float(geo.get("voxel_mm", 1.0))
        self.voxel_downsample_enabled = bool(geo.get("voxel_downsample", False))
        self.normal_threshold_degrees = float(geo.get("normal_threshold_degrees", 10.0))
        self.normal_max_match_distance_mm = float(geo.get("normal_max_match_distance_mm", 0.5))
        self.normal_min_pair_fraction = float(geo.get("normal_min_pair_fraction", 0.05))
        self.obs_mask_margin_mm = float(geo.get("obs_mask_margin_mm", 10.0))
        self.geometry_seed = int(geo.get("seed", 41))

        app = _block(cfg, "appearance")
        self.data_range = float(app.get("data_range", 1.0))
        self.ssim_window = int(app.get("ssim_window", 11))
        self.ssim_sigma = float(app.get("ssim_sigma", 1.5))

        depth = _block(cfg, "depth")
        self.delta_thresholds = tuple(float(v) for v in depth.get("delta_thresholds", [1.25]))
        self.zbuffer_backface_cull = bool(depth.get("backface_cull", False))

        stats_cfg = _block(cfg, "statistics")
        self.alpha = float(stats_cfg.get("alpha", 0.05))
        self.bootstrap = int(stats_cfg.get("bootstrap", 0))
        self.min_pairs = int(stats_cfg.get("min_pairs", 5))
        self.compare_pairs = [tuple(p) for p in stats_cfg.get("compare_pairs", []) or []]

        st = _block(cfg, "selftest")
        self.selftest_enabled = bool(st.get("enabled", True))
        self.selftest_scan = int(st.get("scan", 24))
        self.selftest_max_points = int(st.get("max_points", DEFAULT_MAX_POINTS))
        self.selftest_shifts_mm = [float(s) for s in st.get("shifts_mm", [2.0, 5.0])]
        self.selftest_test_views = [int(v) for v in st.get("test_views", [17, 19, 22])]
        self.selftest_noise_sigma = float(st.get("noise_sigma", 0.05))
        self.selftest_seed = int(st.get("seed", 41000))
        self.normal_gate_sweep_mm = [float(v) for v in st.get("normal_gate_sweep_mm", [0.2, 0.5, 1.0, 2.0])]
        self.stl_noise_floor_gate_mm = float(st.get("stl_noise_floor_gate_mm", 1.0))
        self.sphere_radius_mm = float(st.get("sphere_radius_mm", 100.0))
        self.control_max_points = [int(v) for v in st.get("control_max_points", [200_000, 500_000])]

    def as_dict(self) -> dict[str, Any]:
        return {
            "results_dir": str(self.results_dir),
            "cache_dir": str(self.cache_dir),
            "splits_dir": str(self.splits_dir),
            "runs_manifest": str(self.runs_manifest),
            "scans": self.scans,
            "render_size": list(self.render_size),
            "gt_depth_size": list(self.gt_depth_size),
            "default_split": self.default_split,
            "geometry": {
                "max_points": self.max_points,
                "thresholds_mm": list(self.thresholds_mm),
                "coverage_radius_mm": self.coverage_radius_mm,
                "voxel_mm": self.voxel_mm,
                "voxel_downsample": self.voxel_downsample_enabled,
                "normal_threshold_degrees": self.normal_threshold_degrees,
                "normal_max_match_distance_mm": self.normal_max_match_distance_mm,
                "normal_min_pair_fraction": self.normal_min_pair_fraction,
                "obs_mask_margin_mm": self.obs_mask_margin_mm,
                "sampling_rule": ("random subsample without replacement to max_points before kd-tree "
                                  "queries; identical budget for prediction and GT; actual counts recorded"),
                "voxel_rule": VOXEL_RULE,
            },
            "appearance": {
                "data_range": self.data_range,
                "ssim_window": self.ssim_window,
                "ssim_sigma": self.ssim_sigma,
                "mask_definition": EVALUATION_MASK_DEFINITION,
                "lpips": "unavailable",
            },
            "depth": {"delta_thresholds": list(self.delta_thresholds)},
            "statistics": {
                "alpha": self.alpha,
                "bootstrap": self.bootstrap,
                "ci_method": "percentile_bootstrap" if self.bootstrap > 0 else "student_t",
                "min_pairs": self.min_pairs,
            },
        }


# --------------------------------------------------------------------------- #
# assets: GT cloud / GT images / cameras (cached per scan)
# --------------------------------------------------------------------------- #
class GroundTruth:
    """Lazily loaded, cached evaluation-side GT assets (never used for training)."""

    def __init__(self, params: Params) -> None:
        self.p = params
        self._clouds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._obs: dict[int, dict[str, Any]] = {}

    def scan_dir(self, scan: int) -> Path:
        return self.p.cache_dir / f"scan{int(scan)}"

    def cloud_path(self, scan: int) -> Path:
        return self.scan_dir(scan) / "gt_cloud" / STL_FILE_PATTERN.format(scan=int(scan))

    def mask_path(self, scan: int) -> Path:
        return self.scan_dir(scan) / "mask" / MASK_FILE_PATTERN.format(scan=int(scan))

    def cloud(self, scan: int) -> tuple[np.ndarray, np.ndarray]:
        """GT cloud positions + normals, subsampled once to ``max_points`` (fixed seed)."""
        scan = int(scan)
        if scan not in self._clouds:
            points, normals = read_ply_points_normals(
                self.cloud_path(scan), max_points=self.p.max_points,
                seed=self.p.geometry_seed + scan)
            self._clouds[scan] = (points, normals)
        return self._clouds[scan]

    def obs_mask(self, scan: int) -> dict[str, Any]:
        scan = int(scan)
        if scan not in self._obs:
            self._obs[scan] = load_obs_mask(self.mask_path(scan),
                                            margin_mm=self.p.obs_mask_margin_mm)
        return self._obs[scan]

    def camera(self, scan: int, view: int, size: tuple[int, int]) -> DtuCamera:
        return DtuCamera.from_file(
            self.scan_dir(scan) / "cameras" / f"{int(view):08d}_cam.txt",
            camera_id=int(view), image_size=self.p.gt_depth_size).rescale(*size)

    def color(self, scan: int, view: int, size: tuple[int, int]) -> np.ndarray:
        path = self.scan_dir(scan) / "train" / f"rect_{int(view) + 1:03d}_3_r5000.png"
        return load_color(path, size)

    def depth(self, scan: int, view: int, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        path = self.scan_dir(scan) / "depth" / DEPTH_FILE_PATTERN.format(view=int(view))
        return load_gt_depth(path, size)

    def zbuffer(self, scan: int, view: int, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        points, normals = self.cloud(scan)
        camera = self.camera(scan, view, size)
        return depth_z_buffer(points, normals, camera, size[0], size[1],
                              backface_cull=self.p.zbuffer_backface_cull)

    def split(self, scan: int, split_key: str) -> dict[str, Any] | None:
        path = self.p.splits_dir / f"scan{int(scan)}_views.json"
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload.get("splits", {}).get(split_key)


# --------------------------------------------------------------------------- #
# manifest loading
# --------------------------------------------------------------------------- #
_LIST_FIELDS = ("test_views", "train_views", "validation_views")


def _parse_list(value: Any) -> list[int] | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return [int(v) for v in value]
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", "null"):
        return None
    if text.startswith("["):
        return [int(v) for v in json.loads(text)]
    return [int(v) for v in text.replace(";", ",").split(",") if v.strip()]


def _normalise_run(record: Mapping[str, Any], index: int) -> dict[str, Any]:
    out = {str(k): v for k, v in record.items()}
    for field in _LIST_FIELDS:
        if field in out:
            out[field] = _parse_list(out[field])
    for field in ("scan", "views", "seed"):
        if field in out and out[field] is not None:
            try:
                out[field] = int(float(out[field]))
            except (TypeError, ValueError):
                out[field] = None
    out.setdefault("method", "unknown")
    out.setdefault("run_id", f"run_{index:03d}")
    out.setdefault("stream", "unknown")
    out["run_id"] = str(out["run_id"])
    out["method"] = str(out["method"])
    return out


def load_runs_manifest(path: Path) -> list[dict[str, Any]]:
    """Load the runs manifest (JSON list / {"runs": [...]} / CSV); empty list if absent."""
    if not path.exists():
        return []
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        records = df.to_dict("records")
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            records = list(payload.get("runs", []))
        elif isinstance(payload, list):
            records = payload
        else:
            records = []
    return [_normalise_run(record, i) for i, record in enumerate(records)
            if isinstance(record, Mapping)]


def _resolve(path_like: str | Path | None) -> Path | None:
    if path_like is None:
        return None
    path = Path(str(path_like))
    return path if path.is_absolute() else PROJECT_ROOT / path


def run_view_ids(run: Mapping[str, Any], gt: GroundTruth, params: Params) -> dict[str, list[int]]:
    """Resolve train/validation/test view ids for one run (explicit lists or split file).

    Explicit ``train_views`` / ``validation_views`` / ``test_views`` entries always win;
    the remaining roles are filled from the split file, so a manifest that only lists
    test views still gets the proper train/validation labels for any extra renders it
    ships.
    """
    scan = int(run.get("scan", params.scans[0]))
    split = gt.split(scan, str(run.get("split") or params.default_split))
    roles: dict[str, list[int]] = {}
    for role in ("train", "validation", "test"):
        explicit = [int(v) for v in (run.get(f"{role}_views") or [])]
        if explicit:
            roles[role] = explicit
        elif split is not None:
            roles[role] = [int(v) for v in split.get(role, [])]
        else:
            roles[role] = []
    return roles


# --------------------------------------------------------------------------- #
# per-run evaluation
# --------------------------------------------------------------------------- #
APPEARANCE_METRICS = ("psnr_db", "ssim", "psnr_db_unmasked", "ssim_unmasked")
DEPTH_METRICS = ("depth_mae_mm", "depth_rmse_mm", "depth_absrel", "depth_median_abs_mm",
                 "depth_p90_abs_mm", "depth_valid_pixel_fraction")
GEOMETRY_METRICS = (
    "unmasked_chamfer_mean_mm", "unmasked_chamfer_median_mm", "unmasked_chamfer_p90_mm",
    "unmasked_precision_recall_precision_1mm", "unmasked_precision_recall_recall_1mm",
    "unmasked_precision_recall_fscore_1mm",
    "unmasked_precision_recall_precision_2mm", "unmasked_precision_recall_recall_2mm",
    "unmasked_precision_recall_fscore_2mm",
    "unmasked_precision_recall_precision_5mm", "unmasked_precision_recall_recall_5mm",
    "unmasked_precision_recall_fscore_5mm",
    "unmasked_normal_mean_deg", "unmasked_normal_median_deg", "unmasked_normal_p90_deg",
    "unmasked_normal_accuracy_at_threshold",
    "unmasked_normal_frac_pairs_excluded", "unmasked_normal_insufficient_pairs",
    "unmasked_normal_median_deg_ungated",
    "unmasked_coverage_gt_covered_fraction",
    "masked_chamfer_mean_mm", "masked_chamfer_median_mm",
    "masked_precision_recall_precision_2mm", "masked_precision_recall_recall_2mm",
    "masked_precision_recall_fscore_2mm",
    "masked_precision_recall_precision_5mm", "masked_precision_recall_fscore_5mm",
    "masked_normal_median_deg", "masked_normal_frac_pairs_excluded",
    "masked_normal_insufficient_pairs",
)


def _flatten_geometry(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten the nested geometry payload into ``<case>_<block>_<key>`` columns.

    Block names are de-duplicated (``chamfer`` returns ``chamfer_mean_mm``, so the
    flattened column is ``unmasked_chamfer_mean_mm`` rather than
    ``unmasked_chamfer_chamfer_mean_mm``).
    """
    flat: dict[str, Any] = {}
    for case in ("unmasked", "masked"):
        block = payload.get(case)
        if not isinstance(block, Mapping) or not block.get("available", True):
            continue
        for name, sub in block.items():
            if not isinstance(sub, Mapping):
                flat[f"{case}_{name}"] = sub
                continue
            for key, value in flatten_metrics(sub).items():
                suffix = key[len(name) + 1:] if key.startswith(f"{name}_") else key
                flat[f"{case}_{name}_{suffix}"] = value
    obs = payload.get("obs_mask")
    if isinstance(obs, Mapping):
        flat["obs_mask_retained_fraction"] = obs.get("retained_fraction")
        flat["obs_mask_n_before"] = obs.get("n_points_before")
        flat["obs_mask_n_after"] = obs.get("n_points_after")
        flat["obs_mask_extra_dilation_voxels"] = obs.get("extra_dilation_voxels")
    return flat



def _load_depth_any(path: Path, target_size: tuple[int, int]) -> tuple[np.ndarray, str]:
    """Load a predicted depth map (.npy/.npz/.pfm) and resize to the GT frame."""
    if path.suffix == ".pfm":
        depth = read_pfm(path).astype(np.float64)
    elif path.suffix == ".npz":
        with np.load(path) as handle:
            key = "depth" if "depth" in handle else list(handle.keys())[0]
            depth = np.asarray(handle[key], dtype=np.float64)
    elif path.suffix == ".npy":
        depth = np.asarray(np.load(path), dtype=np.float64)
    else:
        raise ValueError(f"unsupported depth file {path}")
    depth = depth.reshape(depth.shape[0], depth.shape[1])
    if depth.shape != (target_size[1], target_size[0]):
        from PIL import Image

        resized = np.asarray(Image.fromarray(depth.astype(np.float32), mode="F").resize(
            (target_size[0], target_size[1]), Image.NEAREST), dtype=np.float64)
        return resized, f"resized from {depth.shape[1]}x{depth.shape[0]}"
    return depth, "native"


def _load_image_any(path: Path, target_size: tuple[int, int]) -> np.ndarray:
    """Load a predicted view image (.png/.jpg/.npy) as float64 [0, 1] at the render frame."""
    suffix = path.suffix.lower()
    if suffix in (".npy", ".npz"):
        if suffix == ".npz":
            with np.load(path) as handle:
                key = "image" if "image" in handle else list(handle.keys())[0]
                arr = np.asarray(handle[key], dtype=np.float64)
        else:
            arr = np.asarray(np.load(path), dtype=np.float64)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.max() > 1.5:
            arr = arr / 255.0
    else:
        from PIL import Image

        with Image.open(path) as handle:
            arr = np.asarray(handle.convert("RGB"), dtype=np.uint8)
            if arr.shape[:2] != (target_size[1], target_size[0]):
                arr = np.asarray(handle.convert("RGB").resize(target_size, Image.BILINEAR),
                                 dtype=np.uint8)
        arr = arr.astype(np.float64) / 255.0
    if arr.shape[:2] != (target_size[1], target_size[0]):
        raise ValueError(f"{path}: image is {arr.shape[:2]}, expected {(target_size[1], target_size[0])}")
    return np.clip(arr, 0.0, 1.0)


def per_view_outputs(run: Mapping[str, Any], view: int) -> dict[str, Path | None]:
    """Resolve per-view artefact paths: explicit ``outputs`` mapping or dir+pattern."""
    explicit = run.get("outputs")
    out: dict[str, Path | None] = {"image": None, "depth": None}
    if isinstance(explicit, Mapping) and str(view) in explicit:
        entry = explicit[str(view)]
        if isinstance(entry, Mapping):
            for kind in ("image", "depth"):
                if entry.get(kind):
                    out[kind] = _resolve(entry[kind])
        return out
    scan = run.get("scan")
    for kind, dir_key, pattern_key in (
        ("image", "pred_images_dir", "pred_images_pattern"),
        ("depth", "pred_depth_dir", "pred_depth_pattern"),
    ):
        directory = run.get(dir_key)
        if not directory:
            continue
        pattern = str(run.get(pattern_key) or ("view_{view:04d}.png" if kind == "image"
                                               else "view_{view:04d}.npy"))
        name = pattern.format(view=int(view), scan=int(scan) if scan is not None else 0)
        candidate = _resolve(Path(str(directory)) / name)
        out[kind] = candidate if candidate is not None and candidate.exists() else None
    return out


def evaluate_run(
    run: Mapping[str, Any],
    gt: GroundTruth,
    params: Params,
    ctx: RunContext,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute the geometry row and the per-view appearance/depth rows for one run."""
    scan = int(run.get("scan", params.scans[0]))
    base = {
        "run_id": run["run_id"], "method": run["method"], "scan": scan,
        "views": int(run.get("views", 0) or 0), "seed": int(run.get("seed", 0) or 0),
        "split": str(run.get("split") or params.default_split),
    }
    roles = run_view_ids(run, gt, params)
    explicit_views: set[int] = set()
    outputs_mapping = run.get("outputs")
    if isinstance(outputs_mapping, Mapping):
        explicit_views.update(int(k) for k in outputs_mapping.keys() if str(k).isdigit())
    role_of: dict[int, str] = {}
    for role in ("train", "validation", "test"):
        for view_id in roles[role]:
            role_of[int(view_id)] = role
    eval_views = sorted(set(role_of) | explicit_views)
    started = time.perf_counter()

    geometry_row: dict[str, Any] = dict(base)
    geometry_row["n_view_candidates"] = int(len(eval_views))
    geometry_row["n_views_test"] = int(len(roles["test"]))
    cloud_path = _resolve(run.get("pred_cloud"))
    if cloud_path is not None and cloud_path.exists():
        pred_points, pred_normals = read_ply_points_normals(
            cloud_path, max_points=params.max_points, seed=params.geometry_seed)
        n_pred_raw = int(_ply_vertex_count(cloud_path))
        if params.voxel_downsample_enabled:
            pred_points, pred_normals = voxel_downsample(pred_points, params.voxel_mm, pred_normals)
        gt_points, gt_normals = gt.cloud(scan)
        payload = masked_geometry_metrics(
            pred_points, gt_points, gt.mask_path(scan),
            margin_mm=params.obs_mask_margin_mm,
            thresholds=params.thresholds_mm,
            radius_mm=params.coverage_radius_mm,
            max_points=params.max_points,
            seed=params.geometry_seed,
            pred_normals=pred_normals,
            gt_normals=gt_normals,
            obs=gt.obs_mask(scan),
            normal_max_match_distance_mm=params.normal_max_match_distance_mm,
            normal_min_pair_fraction=params.normal_min_pair_fraction,
            normal_threshold_degrees=params.normal_threshold_degrees,
        )
        geometry_row.update(_flatten_geometry(payload))
        geometry_row["n_pred_points_raw"] = n_pred_raw
        geometry_row["n_pred_points_used"] = int(pred_points.shape[0])
        geometry_row["n_gt_points_raw"] = int(_ply_vertex_count(gt.cloud_path(scan)))
        geometry_row["n_gt_points_used"] = int(gt_points.shape[0])
        geometry_row["available"] = 1
    else:
        geometry_row["available"] = 0
        geometry_row["note"] = "pred_cloud missing" if cloud_path is None else f"not found: {cloud_path}"

    view_rows: list[dict[str, Any]] = []
    n_missing = 0
    n_images = 0
    n_depths = 0
    for view in eval_views:
        role = role_of.get(view, "other")
        paths = per_view_outputs(run, view)
        if paths["image"] is None and paths["depth"] is None and role != "test":
            # no rendering for this view (typical: only test views are rendered)
            n_missing += 1
            continue
        row = dict(base)
        row.update({"scope": "view", "view_role": role, "view_id": int(view),
                    "mask_definition": EVALUATION_MASK_DEFINITION, "lpips": "unavailable"})
        gt_depth, gt_valid = gt.depth(scan, view, params.render_size)
        z_buffer, z_coverage = gt.zbuffer(scan, view, params.render_size)
        mask = evaluation_mask(gt_depth, gt_valid, z_coverage)
        row["mask_pixels"] = int(mask.sum())
        row["mask_fraction"] = float(mask.mean())
        row["zbuffer_coverage_fraction"] = float(z_coverage.mean())
        row["gt_depth_valid_fraction"] = float(gt_valid.mean())

        if paths["image"] is not None:
            pred_image = _load_image_any(paths["image"], params.render_size)
            gt_image = gt.color(scan, view, params.render_size)
            appearance = appearance_metrics(
                pred_image, gt_image, mask=mask, data_range=params.data_range,
                window=params.ssim_window, sigma=params.ssim_sigma)
            row.update({"psnr_db": appearance["psnr_db"], "ssim": appearance["ssim"],
                        "psnr_db_unmasked": appearance["psnr_db_unmasked"],
                        "ssim_unmasked": appearance["ssim_unmasked"],
                        "image_available": 1})
            n_images += 1
        else:
            row["image_available"] = 0
        if paths["depth"] is not None:
            pred_depth, depth_note = _load_depth_any(paths["depth"], params.render_size)
            depth_block = depth_metrics(pred_depth, gt_depth, mask,
                                        delta_thresholds=params.delta_thresholds)
            row.update({"depth_mae_mm": depth_block["mae_mm"],
                        "depth_rmse_mm": depth_block["rmse_mm"],
                        "depth_absrel": depth_block["absrel"],
                        "depth_median_abs_mm": depth_block["median_abs_mm"],
                        "depth_p90_abs_mm": depth_block["p90_abs_mm"],
                        "depth_valid_pixel_fraction": depth_block["valid_pixel_fraction"],
                        "depth_delta_1_25": depth_block.get("delta_1.25"),
                        "depth_resolution_note": depth_note})
            row["depth_available"] = 1
            n_depths += 1
        else:
            row["depth_available"] = 0
        view_rows.append(row)

    geometry_row["n_views_with_image"] = int(n_images)
    geometry_row["n_views_with_depth"] = int(n_depths)
    geometry_row["n_views_skipped_no_artifact"] = int(n_missing)

    elapsed = time.perf_counter() - started
    ctx.log(f"run {base['run_id']} (scan{scan}, {base['method']}, {base['views']} views, "
            f"seed {base['seed']}): {len(view_rows)} views evaluated in {elapsed:.2f} s")
    geometry_row["elapsed_seconds"] = elapsed
    for row in view_rows:
        row["elapsed_seconds"] = elapsed
    return geometry_row, view_rows


# --------------------------------------------------------------------------- #
# table folding (view / role / scan / view / run scopes)
# --------------------------------------------------------------------------- #
METRIC_COLUMNS = APPEARANCE_METRICS + DEPTH_METRICS


def fold_view_rows(view_df: pd.DataFrame, params: Params) -> pd.DataFrame:
    """Build the multi-scope view table required by the manual section 41.

    Scopes:
        ``view``                 one row per (run, test view)
        ``test_view_mean``       per run, mean over the test views
        ``train_view_mean`` / ``validation_view_mean``  present when the manifest
                                 provides outputs for those views (roles are
                                 resolved from the split file)
        ``scan_mean``            per run, mean over all evaluated views of its scan
        ``view_mean``            per (method, views, seed, view_id): mean over scans
        ``run_mean``             per run, mean over all evaluated views
    """
    frames: list[pd.DataFrame] = [view_df.copy()]
    metrics = [m for m in METRIC_COLUMNS if m in view_df.columns]

    for role in ("train", "validation", "test"):
        sub = view_df[view_df["view_role"] == role]
        if sub.empty:
            continue
        agg = sub.groupby(["run_id", "method", "scan", "views", "seed"], dropna=False)[metrics].mean()
        agg = agg.reset_index()
        agg["scope"] = f"{role}_view_mean"
        agg["view_role"] = role
        agg["view_id"] = -1
        agg["n_views"] = sub.groupby("run_id").size().reindex(agg["run_id"]).to_numpy()
        agg["mode"] = sub.groupby("run_id")["mode"].first().reindex(agg["run_id"]).to_numpy() \
            if "mode" in sub.columns else ""
        frames.append(agg)
        frames.append(_scan_and_run_means(sub, metrics, f"{role}_scan_mean", role))

    frames.append(_scan_and_run_means(view_df, metrics, "scan_mean", "all"))
    frames.append(_scan_and_run_means(view_df, metrics, "run_mean", "all"))
    sub = view_df.groupby(["method", "views", "seed", "view_id"], dropna=False)[metrics].mean().reset_index()
    sub["scope"] = "view_mean"
    sub["view_role"] = "all"
    sub["run_id"] = "all_scans"
    sub["scan"] = -1
    sub["n_views"] = 0
    sub["mode"] = "aggregate"
    frames.append(sub)

    out = pd.concat(frames, ignore_index=True, sort=False)
    columns = ["scope", "view_role", "run_id", "method", "scan", "views", "seed", "split",
               "view_id", "n_views", "mode"] + metrics + [
               "mask_pixels", "mask_fraction", "zbuffer_coverage_fraction",
               "gt_depth_valid_fraction", "image_available", "depth_available", "lpips",
               "mask_definition", "elapsed_seconds"]
    for column in columns:
        if column not in out.columns:
            out[column] = np.nan
    return out[[c for c in columns if c in out.columns]]


def _scan_and_run_means(sub: pd.DataFrame, metrics: Sequence[str], scope: str,
                        role: str) -> pd.DataFrame:
    keys = ["run_id", "method", "scan", "views", "seed"]
    agg = sub.groupby(keys, dropna=False)[list(metrics)].mean().reset_index()
    agg["scope"] = scope
    agg["view_role"] = role
    agg["view_id"] = -1
    agg["n_views"] = sub.groupby("run_id").size().reindex(agg["run_id"]).to_numpy()
    agg["split"] = sub.groupby("run_id")["split"].first().reindex(agg["run_id"]).to_numpy()
    agg["mode"] = sub.groupby("run_id")["mode"].first().reindex(agg["run_id"]).to_numpy() \
        if "mode" in sub.columns else ""
    return agg


# --------------------------------------------------------------------------- #
# selftest with known answers
# --------------------------------------------------------------------------- #
def run_selftest(gt: GroundTruth, params: Params, ctx: RunContext) -> dict[str, Any]:
    """Known-answer checks for every metric (numbers are recorded in the JSON log)."""
    scan = int(params.selftest_scan)
    ctx.log(f"selftest on scan{scan}: {len(params.selftest_test_views)} test views, "
            f"max_points={params.selftest_max_points}")
    payload: dict[str, Any] = {
        "scan": scan,
        "max_points": int(params.selftest_max_points),
        "thresholds_mm": list(params.thresholds_mm),
        "sampling_rule": ("random subsample without replacement to max_points before kd-tree "
                          "queries; identical budget for prediction and GT; actual counts recorded"),
        "voxel_rule": VOXEL_RULE,
        "mask_definition": EVALUATION_MASK_DEFINITION,
        "normal_definition": NORMAL_DEFINITION,
        "normal_convention": {
            "angle": "orientation-invariant arccos(|cos(n_pred, n_gt)|), degrees",
            "pairing": "each sampled prediction point -> its nearest sampled GT point",
            "distance_gate_mm": float(params.normal_max_match_distance_mm),
            "min_pair_fraction": float(params.normal_min_pair_fraction),
            "insufficient_pairs_policy": ("angles returned as NaN when surviving pairs are below "
                                          "min_pair_fraction of the sampled GT points"),
            "gate_sweep_mm_for_this_selftest": list(params.normal_gate_sweep_mm),
        },
        "checks": {},
        "timing": {},
    }

    gt_points, gt_normals = gt.cloud(scan)
    n_gt = int(gt_points.shape[0])
    payload["checks"]["gt_cloud"] = {
        "n_points_full": int(_ply_vertex_count(gt.cloud_path(scan))),
        "n_points_used": n_gt,
        "n_points_note": "GT reference subsampled to max_points (recorded), see sampling rule",
    }

    # ---- 1. perfect prediction: same GT sample (identity) and independent sample ----
    rng = np.random.default_rng(params.selftest_seed)
    perm = rng.permutation(n_gt)
    perfect_same = gt_points[perm]
    matched = match_clouds(perfect_same, gt_points, max_points=params.selftest_max_points,
                           seed=params.selftest_seed)
    ch_same = chamfer(matched=matched)
    pr_same = precision_recall_fscore(thresholds=params.thresholds_mm, matched=matched)
    ne_same = normal_error(pred_normals=gt_normals[perm], gt_normals=gt_normals, matched=matched,
                           max_match_distance_mm=params.normal_max_match_distance_mm,
                           min_pair_fraction=params.normal_min_pair_fraction)

    independent_seed = params.selftest_seed + 1
    full_points, full_normals = read_ply_points_normals(
        gt.cloud_path(scan), max_points=params.selftest_max_points, seed=independent_seed)
    # ONE permutation shared by positions and normals (a separate permutation would
    # scramble the normal-point pairing and is the reason an earlier version of this
    # selftest reported ~40 deg here instead of the asset's ~22 deg normal noise floor).
    perm_ind = rng.permutation(full_points.shape[0])
    independent = np.asarray(full_points)[perm_ind]
    independent_normals = np.asarray(full_normals)[perm_ind]
    matched_ind = match_clouds(independent, gt_points, max_points=params.selftest_max_points,
                               seed=params.selftest_seed)
    ch_ind = chamfer(matched=matched_ind)
    pr_ind = precision_recall_fscore(thresholds=params.thresholds_mm, matched=matched_ind)
    ne_ind = normal_error(pred_normals=independent_normals, gt_normals=gt_normals,
                          matched=matched_ind,
                          max_match_distance_mm=params.normal_max_match_distance_mm,
                          min_pair_fraction=params.normal_min_pair_fraction)
    payload["checks"]["perfect_prediction"] = {
        "same_sample": {"n_pred": int(perfect_same.shape[0]), "n_gt": n_gt,
                        **ch_same, **pr_same, "normal": ne_same},
        "independent_sample": {"n_pred": int(independent.shape[0]), "n_gt": n_gt,
                               "seed": independent_seed,
                               **ch_ind, **pr_ind, "normal": ne_ind},
        "normal_note": ("the independent-sample normal error is NOT expected to be ~0 on the DTU "
                        "asset: the official STL normal field is a per-point estimate whose "
                        "neighbour-to-neighbour dispersion is ~22.8 deg (measured below). The gate "
                        "removes cross-gap pairings; it cannot remove that asset noise. Exact-normal "
                        "known answers (synthetic sphere) do reach ~0."),
        "expectation": "same-sample chamfer == 0 and PRF == 1 at every threshold; "
                       "independent sample is a real nearest-neighbour test (chamfer small)",
    }

    # ---- 1b. normal-error known answers: gate sweep, exact normals, STL noise floor ----
    def gate_block(pred_pts: np.ndarray, pred_normals: np.ndarray, ref_pts: np.ndarray,
                   ref_normals: np.ndarray, gate_mm: float | None,
                   match_budget: int = params.selftest_max_points,
                   matched_clouds: Any = None) -> dict[str, Any]:
        clouds = matched_clouds if matched_clouds is not None \
            else match_clouds(pred_pts, ref_pts, max_points=match_budget,
                              seed=params.selftest_seed)
        block = normal_error(pred_normals=pred_normals, gt_normals=ref_normals,
                             matched=clouds, max_match_distance_mm=gate_mm,
                             min_pair_fraction=params.normal_min_pair_fraction,
                             threshold_degrees=params.normal_threshold_degrees)
        block["gate_mm"] = gate_mm
        block["n_gt_sampled"] = int(clouds.gt.shape[0])
        return block

    gate_sweep = [gate_block(independent, independent_normals, gt_points, gt_normals, gate,
                             matched_clouds=matched_ind)
                  for gate in params.normal_gate_sweep_mm]
    independent_half = gate_block(independent, independent_normals, gt_points, gt_normals, 0.5,
                                  matched_clouds=matched_ind)
    payload["checks"]["independent_sample_gated"] = {
        "at_gate_mm": float(params.normal_max_match_distance_mm),
        "result": ne_ind,
        "at_0.5mm": independent_half,
        "gate_sweep": gate_sweep,
        "expectation": ("pairs outside the gate are excluded and counted; on this asset the "
                        "median angle stays near the STL normal noise floor because the official "
                        "normals are noisy per point, not because the pairing is wrong"),
    }

    # exact-normal known answer: two independent samples on an analytic sphere
    sphere_rng = np.random.default_rng(params.selftest_seed + 7)
    radius = float(params.sphere_radius_mm)

    def _sphere(n: int) -> tuple[np.ndarray, np.ndarray]:
        direction = sphere_rng.normal(size=(n, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        return direction * radius, direction

    sphere_p1, sphere_n1 = _sphere(params.selftest_max_points)
    sphere_p2, sphere_n2 = _sphere(params.selftest_max_points)
    sphere_blocks = []
    for gate in (params.normal_max_match_distance_mm, 0.5):
        block = gate_block(sphere_p2, sphere_n2, sphere_p1, sphere_n1, gate)
        sphere_blocks.append(block)
    curvature_bound_deg = float(np.degrees(2.0 * np.arcsin(
        min(1.0, 0.5 * params.normal_max_match_distance_mm / max(radius, 1e-9)))))
    payload["checks"]["normal_known_answer_sphere"] = {
        "radius_mm": radius, "n_per_sample": int(params.selftest_max_points),
        "checks": sphere_blocks,
        "max_possible_angle_at_gate_deg": curvature_bound_deg,
        "expectation": "exact analytic normals + gated nearest pairs -> median angle near 0 "
                       "(bounded above by the sphere curvature over the gate distance)",
        "passed": bool(all(block.get("available") and not block.get("insufficient_pairs")
                           and block["normal_median_deg"] < 2.0
                           for block in sphere_blocks)),
    }

    # STL intra-cloud normal dispersion: nearest *other* point on the same cloud
    gt_tree_local = cKDTree(gt_points)
    gt_dist, gt_idx = gt_tree_local.query(gt_points, k=2)
    gt_angle = np.degrees(np.arccos(np.clip(
        np.abs(np.sum(gt_normals * gt_normals[gt_idx[:, 1]], axis=1)), 0.0, 1.0)))
    noise_floor = {}
    for gate in (0.5, 1.0, 2.0, 3.0):
        selected = gt_dist[:, 1] <= gate
        if not selected.any():
            continue
        noise_floor[f"gate_{gate:g}mm"] = {
            "fraction_within_gate": float(selected.mean()),
            "median_deg": float(np.median(gt_angle[selected])),
            "mean_deg": float(gt_angle[selected].mean()),
            "p90_deg": float(np.percentile(gt_angle[selected], 90)),
        }
    payload["checks"]["stl_normal_noise_floor"] = {
        "measurement": ("angle between a GT point's normal and the normal of its nearest other "
                        "GT point, same official cloud, 200k subsample"),
        "by_gate": noise_floor,
        "interpretation": ("this is the floor of any nearest-neighbour normal metric on this asset; "
                           "a prediction with exact normals would still measure ~this median"),
    }

    # density control: independent samples of increasing size (500k etc.), GT matched at
    # the same budget so the control really changes the cloud density
    control = []
    for budget in params.control_max_points:
        if int(budget) == params.selftest_max_points:
            control.append({"n_per_sample": int(budget), "reused_200k": True,
                            "gate_0.5mm": independent_half,
                            "median_mm_at_gate_0.5": independent_half.get("normal_median_deg"),
                            "frac_excluded_at_gate_0.5": independent_half.get("frac_pairs_excluded")})
            continue
        ctrl_points, ctrl_normals = read_ply_points_normals(
            gt.cloud_path(scan), max_points=int(budget), seed=params.selftest_seed + 3)
        ctrl_gt_points, ctrl_gt_normals = read_ply_points_normals(
            gt.cloud_path(scan), max_points=int(budget), seed=params.geometry_seed + 5)
        matched_ctrl = match_clouds(ctrl_points, ctrl_gt_points, max_points=int(budget),
                                    seed=params.selftest_seed)
        block = gate_block(ctrl_points, ctrl_normals, ctrl_gt_points, ctrl_gt_normals,
                           params.normal_max_match_distance_mm, matched_clouds=matched_ctrl)
        control.append({"n_per_sample": int(budget),
                        "median_nn_distance_mm": float(np.median(matched_ctrl.pred_to_gt)),
                        "gate_0.5mm": block,
                        "median_mm_at_gate_0.5": block.get("normal_median_deg"),
                        "frac_excluded_at_gate_0.5": block.get("frac_pairs_excluded")})
    payload["checks"]["normal_density_control"] = {
        "samples": control,
        "note": ("a denser prediction sample reduces the nearest-neighbour spacing; the gate "
                 "retains more pairs, the median angle is limited by the STL normal noise floor"),
    }

    # gate mechanics known answer: two perpendicular sheets 3 mm apart
    sheet_rng = np.random.default_rng(params.selftest_seed + 11)
    n_sheet = 20_000
    sheet_xy = sheet_rng.uniform(-40.0, 40.0, size=(n_sheet, 2))
    sheet_pred = np.column_stack([sheet_xy, np.zeros(n_sheet)])          # z = 0, normal +z
    sheet_pred_normals = np.tile(np.array([0.0, 0.0, 1.0]), (n_sheet, 1))
    sheet_gt = np.column_stack([sheet_xy, np.full(n_sheet, 3.0)])        # z = 3 mm, normal +x
    sheet_gt_normals = np.tile(np.array([1.0, 0.0, 0.0]), (n_sheet, 1))
    cross_ungated = gate_block(sheet_pred, sheet_pred_normals, sheet_gt, sheet_gt_normals, None,
                               match_budget=n_sheet)
    cross_gated = gate_block(sheet_pred, sheet_pred_normals, sheet_gt, sheet_gt_normals, 0.5,
                             match_budget=n_sheet)
    payload["checks"]["normal_gate_mechanism"] = {
        "scenario": "prediction sheet at z=0 with normal +z; GT sheet at z=3 mm with normal +x",
        "ungated": cross_ungated,
        "gated_0.5mm": cross_gated,
        "expectation": ("ungated pairing would report ~90 deg (a cross-sheet artefact); the gate "
                        "must exclude those pairs and flag insufficient_pairs instead of a number"),
        "passed": bool(cross_gated.get("insufficient_pairs")
                       and cross_ungated.get("available")
                       and cross_ungated.get("normal_median_deg", 0.0) > 80.0),
    }

    # ---- 2. controlled degradation: rigid translation of the perfect prediction ----
    degradation = []
    degraded_matches: dict[tuple[float, str], Any] = {}
    for shift in params.selftest_shifts_mm:
        for axis, axis_name in enumerate(("x", "y", "z")):
            translation = np.zeros(3)
            translation[axis] = float(shift)
            degraded = gt_points[perm] + translation
            matched_deg = match_clouds(degraded, gt_points, max_points=params.selftest_max_points,
                                       seed=params.selftest_seed)
            degraded_matches[(float(shift), axis_name)] = matched_deg
            pr = precision_recall_fscore(thresholds=params.thresholds_mm, matched=matched_deg)
            ch = chamfer(matched=matched_deg)
            degradation.append({
                "shift_mm": float(shift), "axis": axis_name,
                "precision_1mm": pr["precision_1mm"], "recall_1mm": pr["recall_1mm"],
                "fscore_1mm": pr["fscore_1mm"],
                "precision_2mm": pr["precision_2mm"], "recall_2mm": pr["recall_2mm"],
                "fscore_2mm": pr["fscore_2mm"],
                "precision_5mm": pr["precision_5mm"], "recall_5mm": pr["recall_5mm"],
                "fscore_5mm": pr["fscore_5mm"],
                "chamfer_mean_mm": ch["chamfer_mean_mm"],
                "chamfer_median_mm": ch["chamfer_median_mm"],
            })
    def _decreases_with_shift(metric: str) -> dict[str, bool]:
        out = {}
        for axis_name in ("x", "y", "z"):
            values = [d[metric] for d in degradation if d["axis"] == axis_name]
            out[axis_name] = bool(_monotone(values, decreasing=True))
        return out

    payload["checks"]["translation_degradation"] = {
        "rows": degradation,
        "expectation": ("F@2mm and F@5mm must fall below the perfect-prediction value 1.0 and "
                        "must not increase with the shift along any world axis"),
        "fscore_2mm_decreases_with_shift": _decreases_with_shift("fscore_2mm"),
        "fscore_5mm_decreases_with_shift": _decreases_with_shift("fscore_5mm"),
        "fscore_2mm_by_shift": {f"{d['axis']}_{d['shift_mm']:g}mm": d["fscore_2mm"] for d in degradation},
    }

    # ---- 2b. distance CDFs for the geometry figure (perfect / 2 mm / 5 mm along z) ----
    def _cdf(matched_like: Any) -> dict[str, list[float]]:
        pooled = np.concatenate([matched_like.pred_to_gt, matched_like.gt_to_pred])
        xs = np.linspace(0.0, 8.0, 81)
        ys = np.array([float(np.mean(pooled <= value)) for value in xs])
        return {"x": xs.tolist(), "y": ys.tolist()}

    distance_cdf = {
        "perfect (independent sample)": _cdf(matched_ind),
        "perfect (same sample)": _cdf(matched),
    }
    for shift in params.selftest_shifts_mm:
        key = (float(shift), "z")
        if key in degraded_matches:
            distance_cdf[f"shift {float(shift):g} mm (z)"] = _cdf(degraded_matches[key])
    payload["checks"]["distance_cdf"] = distance_cdf

    # ---- 3. GT depth unprojection as a prediction cloud (pipeline self-consistency) ----
    t0 = time.perf_counter()
    depth_points_full = depth_maps_to_world(gt.scan_dir(scan), range(49), params.gt_depth_size)
    payload["timing"]["unproject_49_views_s"] = float(time.perf_counter() - t0)

    # predictions from depth maps carry no normals -> multi-neighbour PCA fallback.
    # Sampling first with the same seed the geometry block would use keeps the evaluated
    # subset identical while cutting the PCA cost by the density ratio.
    depth_points, depth_indices = sample_points(
        depth_points_full, params.selftest_max_points, seed=params.geometry_seed)
    t0 = time.perf_counter()
    depth_normals = estimate_point_normals(depth_points, k=12)
    payload["timing"]["estimate_pred_normals_s"] = float(time.perf_counter() - t0)
    payload["timing"]["estimate_pred_normals_n_points"] = int(depth_points.shape[0])

    t0 = time.perf_counter()
    obs = load_obs_mask(gt.mask_path(scan), margin_mm=params.obs_mask_margin_mm)
    payload["timing"]["obs_mask_load_s"] = float(time.perf_counter() - t0)
    t0 = time.perf_counter()
    apply_obs_mask(depth_points, gt.mask_path(scan), obs=obs)
    apply_obs_mask(gt_points, gt.mask_path(scan), obs=obs)
    n_mask_points = int(depth_points.shape[0] + gt_points.shape[0])
    payload["timing"]["obs_mask_apply_us_per_point"] = float(
        (time.perf_counter() - t0) * 1e6 / max(1, n_mask_points))

    t0 = time.perf_counter()
    geometry = masked_geometry_metrics(
        depth_points, gt_points, gt.mask_path(scan),
        margin_mm=params.obs_mask_margin_mm, thresholds=params.thresholds_mm,
        radius_mm=params.coverage_radius_mm, max_points=params.selftest_max_points,
        seed=params.geometry_seed, pred_normals=depth_normals, gt_normals=gt_normals, obs=obs,
        normal_max_match_distance_mm=params.normal_max_match_distance_mm,
        normal_min_pair_fraction=params.normal_min_pair_fraction,
        normal_threshold_degrees=params.normal_threshold_degrees)
    payload["timing"]["geometry_full_block_s"] = float(time.perf_counter() - t0)
    payload["timing"]["geometry_full_block_max_points"] = int(params.selftest_max_points)

    t0 = time.perf_counter()
    masked_geometry_metrics(
        gt_points, gt_points, gt.mask_path(scan),
        margin_mm=params.obs_mask_margin_mm, thresholds=params.thresholds_mm,
        radius_mm=params.coverage_radius_mm, max_points=params.selftest_max_points,
        seed=params.geometry_seed, pred_normals=gt_normals, gt_normals=gt_normals, obs=obs,
        normal_max_match_distance_mm=params.normal_max_match_distance_mm,
        normal_min_pair_fraction=params.normal_min_pair_fraction,
        normal_threshold_degrees=params.normal_threshold_degrees)
    payload["timing"]["geometry_full_block_with_normals_s"] = float(time.perf_counter() - t0)

    matched_depth = match_clouds(depth_points, gt_points, max_points=params.selftest_max_points,
                                 seed=params.geometry_seed)
    depth_normal_blocks = []
    for gate in (0.5, params.normal_max_match_distance_mm):
        block = normal_error(pred_normals=depth_normals, gt_normals=gt_normals,
                             matched=matched_depth, max_match_distance_mm=gate,
                             min_pair_fraction=params.normal_min_pair_fraction,
                             threshold_degrees=params.normal_threshold_degrees)
        depth_normal_blocks.append(block)
    payload["checks"]["gt_depth_unprojection"] = {
        "n_pred_points_full": int(depth_points_full.shape[0]),
        "n_pred_points_used": int(depth_points.shape[0]),
        "geometry": _flatten_geometry(geometry),
        "normal_gated_blocks": depth_normal_blocks,
        "normal_definition": "PCA(k=12) normals estimated on the unprojected depth cloud, then gated NN comparison against STL normals",
        "obs_mask_pred_and_gt": geometry["obs_mask"],
        "obs_mask_gt": geometry["obs_mask_gt"],
        "expectation": "sub-millimetre to a few mm median: unprojected GT depth and the official "
                       "STL share the same world frame (mm units, same camera rig)",
    }

    # ---- 3b. obs mask validation across the configured scans (axis order check) ----
    mask_checks = {}
    for scan_i in params.scans:
        if not gt.mask_path(scan_i).exists() or not gt.cloud_path(scan_i).exists():
            continue
        mask_checks[f"scan{int(scan_i)}"] = obs_axis_order_check(gt, int(scan_i))
    payload["checks"]["obs_mask_gt_fractions"] = mask_checks
    payload["checks"]["obs_mask_note"] = (
        "voxel index = floor((p - BB[0]) / Res) with axis order (x, y, z); the (x, y, z) order was "
        "verified by comparing the in-mask fraction of the (x, y, z) and (z, y, x) interpretations "
        "of the same .mat file on every scan (obs_mask_gt_fractions: xyz_in_mask_fraction must be "
        "clearly above zyx_in_mask_fraction)")

    # ---- 4. z-buffer depth vs official GT depth ----
    zbuffer_checks = []
    for view in params.selftest_test_views:
        row = {"view_id": int(view)}
        for size in (params.gt_depth_size, params.render_size):
            gt_depth, gt_valid = gt.depth(scan, view, size)
            t0 = time.perf_counter()
            z_depth, z_cov = gt.zbuffer(scan, view, size)
            elapsed = time.perf_counter() - t0
            valid = z_cov & gt_valid
            if valid.sum() == 0:
                row[f"{size[1]}x{size[0]}"] = {"available": False}
                continue
            diff = np.abs(z_depth[valid] - gt_depth[valid])
            dm = depth_metrics(z_depth, gt_depth, valid,
                               delta_thresholds=params.delta_thresholds)
            row[f"{size[1]}x{size[0]}"] = {
                "z_buffer_coverage_fraction": float(z_cov.mean()),
                "gt_depth_valid_fraction": float(gt_valid.mean()),
                "intersection_fraction": float(valid.mean()),
                "median_abs_diff_mm": float(np.median(diff)),
                "mean_abs_diff_mm": float(diff.mean()),
                "p90_abs_diff_mm": float(np.percentile(diff, 90)),
                "depth_metrics": dm,
                "elapsed_seconds": float(elapsed),
            }
        zbuffer_checks.append(row)
    all_medians = [row["36x48"]["median_abs_diff_mm"] for row in zbuffer_checks
                   if isinstance(row.get("36x48"), dict) and "median_abs_diff_mm" in row["36x48"]]
    payload["checks"]["depth_z_buffer"] = {
        "views": zbuffer_checks,
        "median_abs_mm_at_render_size": all_medians,
        "worst_median_abs_mm_at_render_size": float(max(all_medians)) if all_medians else float("nan"),
        "natural_resolution": "median abs diff at native 160x128 is reported as well",
        "expectation": "a few mm at 48x36 (values >> 10 mm would mean a wrong z-buffer/camera scale)",
        "passed": bool(all_medians and max(all_medians) < 10.0),
    }
    t0 = time.perf_counter()
    for view in params.selftest_test_views:
        gt.zbuffer(scan, view, params.render_size)
        gt.depth(scan, view, params.render_size)
    payload["timing"]["depth_block_per_test_view_s"] = float((time.perf_counter() - t0)
                                                            / max(1, len(params.selftest_test_views)))

    # ---- 5. appearance self-check ----
    appearance_checks = []
    t_app = 0.0
    for view in params.selftest_test_views:
        gt_depth, gt_valid = gt.depth(scan, view, params.render_size)
        z_depth, z_cov = gt.zbuffer(scan, view, params.render_size)
        mask = evaluation_mask(gt_depth, gt_valid, z_cov)
        image = gt.color(scan, view, params.render_size)
        t0 = time.perf_counter()
        same = {"psnr_db": psnr(image, image), "ssim": ssim(image, image),
                "psnr_db_masked": psnr(image, image, mask=mask),
                "ssim_masked": ssim(image, image, mask=mask)}
        noisy = np.clip(image + np.random.default_rng(params.selftest_seed + view).normal(
            0.0, params.selftest_noise_sigma, size=image.shape), 0.0, 1.0)
        noisy_metrics = appearance_metrics(noisy, image, mask=mask, data_range=params.data_range,
                                           window=params.ssim_window, sigma=params.ssim_sigma)
        t_app += time.perf_counter() - t0
        appearance_checks.append({
            "view_id": int(view),
            "mask_fraction": float(mask.mean()),
            "same_image": same,
            "noisy_sigma": float(params.selftest_noise_sigma),
            "noisy": {k: v for k, v in noisy_metrics.items() if k != "mask_definition"},
        })
    payload["timing"]["appearance_per_view_s"] = float(t_app / max(1, len(params.selftest_test_views)))
    noise_psnr = [row["noisy"]["psnr_db"] for row in appearance_checks]
    payload["checks"]["appearance"] = {
        "views": appearance_checks,
        "expectation": ("same image -> PSNR = inf and SSIM = 1.0 (masked and unmasked); "
                        f"gaussian noise sigma={params.selftest_noise_sigma:g} -> finite PSNR/SSIM below 1"),
        "passed": bool(all(math.isinf(row["same_image"]["psnr_db"])
                           and abs(row["same_image"]["ssim"] - 1.0) < 1e-9
                           for row in appearance_checks)),
        "noisy_psnr_db_at_render_size": noise_psnr,
    }

    # ---- 6. LPIPS must be explicit, never fabricated ----
    lpips_probe_image = appearance_checks[0] if appearance_checks else None
    probe = np.zeros((4, 4, 3), dtype=np.float64) if lpips_probe_image is None \
        else gt.color(scan, int(lpips_probe_image["view_id"]), params.render_size)
    try:
        lpips(probe, probe)
        lpips_behaviour = {"raised": False, "error": None, "message": None}
    except NotImplementedError as exc:
        lpips_behaviour = {"raised": True, "error_type": "NotImplementedError", "message": str(exc)}
    payload["checks"]["lpips"] = {
        **lpips_behaviour,
        "json_value": "unavailable",
        "expectation": "raises NotImplementedError('lpips unavailable in this CPU environment')",
        "passed": bool(lpips_behaviour["raised"]
                       and lpips_behaviour["message"] == LPIPS_UNAVAILABLE),
        "expected_message": LPIPS_UNAVAILABLE,
    }

    # ---- 7. voxel downsample registration ----
    t0 = time.perf_counter()
    vd_points = voxel_downsample(gt_points, params.voxel_mm, gt_normals)
    payload["timing"]["voxel_downsample_s"] = float(time.perf_counter() - t0)
    payload["checks"]["voxel_downsample"] = {
        "voxel_mm": float(params.voxel_mm),
        "rule": VOXEL_RULE,
        "n_before": int(gt_points.shape[0]),
        "n_after": int(vd_points[0].shape[0]),
    }

    # ---- 8. timing summary for the extrapolation to 45 runs ----
    geo_no_normals = float(payload["timing"]["geometry_full_block_s"])
    geo_with_normals = float(payload["timing"].get("geometry_full_block_with_normals_s", geo_no_normals))
    views_per_run = 8
    appearance_per_run = float(payload["timing"]["appearance_per_view_s"] * views_per_run)
    depth_per_run = float(payload["timing"]["depth_block_per_test_view_s"] * views_per_run)
    payload["timing"]["single_scan_single_run_seconds"] = {
        "geometry_full_block_no_normals": geo_no_normals,
        "geometry_full_block_with_normals": geo_with_normals,
        "appearance_8_test_views": appearance_per_run,
        "depth_8_test_views": depth_per_run,
        "total_per_run_estimate_no_normals": geo_no_normals + appearance_per_run + depth_per_run,
        "total_per_run_estimate_with_normals": geo_with_normals + appearance_per_run + depth_per_run,
        "views_per_run_assumed": views_per_run,
        "note": ("measured on this machine during the selftest, under concurrent CPU load; the "
                 "geometry block includes cloud reading + subsampling + kd-tree + "
                 "chamfer/PRF/normal/coverage, once masked and once unmasked; appearance/depth "
                 "are per test view. The predicted cloud is an extra PLY read (~0.16 s per run)."),
    }
    payload["passed"] = bool(
        payload["checks"]["appearance"]["passed"]
        and payload["checks"]["depth_z_buffer"]["passed"]
        and payload["checks"]["lpips"]["passed"]
        and payload["checks"]["normal_known_answer_sphere"]["passed"]
        and payload["checks"]["normal_gate_mechanism"]["passed"]
        and abs(payload["checks"]["perfect_prediction"]["same_sample"]["chamfer_mean_mm"]) < 1e-9
    )
    return payload


def _ply_vertex_count(path: Path) -> int:
    with Path(path).open("rb") as handle:
        head = handle.read(4096)
    for line in head.split(b"\n"):
        if line.startswith(b"element vertex"):
            return int(line.split()[-1])
    return 0


def _monotone(values: Sequence[float], decreasing: bool = False) -> bool:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return True
    diffs = np.diff(arr)
    return bool(np.all(diffs <= 1e-12) if decreasing else np.all(diffs >= -1e-12))


def obs_axis_order_check(gt: GroundTruth, scan: int) -> dict[str, Any]:
    """Empirically confirm the .mat axis order on a GT cloud (xyz vs zyx interpretation).

    The official ``ObsMask`` array is indexed by the three world axes in some order;
    the fraction of GT cloud points that land inside a set voxel is maximal for the
    correct interpretation, so this check records both candidates.
    """
    from eggs_proto.dtu_metrics import obs_mask_indices

    points, _ = gt.cloud(int(scan))
    protocol = gt.obs_mask(int(scan))
    voxels = np.asarray(protocol["voxels"], dtype=bool)
    shape = np.asarray(voxels.shape, dtype=np.int64)
    base = obs_mask_indices(points, protocol["bb_min_mm"], protocol["res_mm"])
    result: dict[str, Any] = {
        "n_gt_points_used": int(points.shape[0]),
        "mat_shape": list(protocol["shape"]),
        "bb_min_mm": np.asarray(protocol["bb_min_mm"]).tolist(),
        "bb_max_mm": np.asarray(protocol["bb_max_mm"]).tolist(),
        "res_mm": float(protocol["res_mm"]),
        "file_margin_mm": float(protocol["file_margin_mm"]),
        "extra_dilation_voxels": int(protocol["extra_dilation_voxels"]),
    }
    for name, candidate in (("xyz", base), ("zyx", base[:, ::-1])):
        inside = np.all((candidate >= 0) & (candidate < shape[None, :]), axis=1)
        hit = np.zeros(candidate.shape[0], dtype=bool)
        ii = candidate[inside]
        hit[inside] = voxels[ii[:, 0], ii[:, 1], ii[:, 2]]
        result[f"{name}_in_bounds_fraction"] = float(inside.mean())
        result[f"{name}_in_mask_fraction"] = float(hit.mean())
    result["axis_order_used"] = "xyz"
    result["xyz_better_than_zyx"] = bool(
        result["xyz_in_mask_fraction"] > result["zyx_in_mask_fraction"])
    return result


# --------------------------------------------------------------------------- #
# selftest tables (so the CSV plumbing is exercised even without Phase 40 runs)
# --------------------------------------------------------------------------- #
def selftest_tables(payload: Mapping[str, Any], params: Params,
                    gt: GroundTruth) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build geometry + view metric frames from the selftest numbers."""
    scan = int(payload["scan"])
    checks = payload["checks"]
    rows: list[dict[str, Any]] = []

    def add(method: str, flat: Mapping[str, Any], note: str) -> None:
        row = {"run_id": method, "method": method, "scan": scan,
               "views": 49, "seed": params.selftest_seed, "split": "selftest",
               "mode": "selftest", "note": note, "available": 1}
        row.update(flat)
        rows.append(row)

    CHAMFER_KEYS = ("chamfer_mean_mm", "chamfer_median_mm", "chamfer_p90_mm",
                    "pred_to_gt_mean_mm", "pred_to_gt_median_mm", "pred_to_gt_p90_mm",
                    "gt_to_pred_mean_mm", "gt_to_pred_median_mm", "gt_to_pred_p90_mm")
    PRF_KEYS = ("precision_1mm", "recall_1mm", "fscore_1mm",
                "precision_2mm", "recall_2mm", "fscore_2mm",
                "precision_5mm", "recall_5mm", "fscore_5mm")

    def prefixed(source: Mapping[str, Any],
                 normal_block: Mapping[str, Any] | None = None) -> dict[str, Any]:
        nested = {
            "chamfer": {k: source[k] for k in CHAMFER_KEYS if k in source},
            "precision_recall": {k: source[k] for k in PRF_KEYS if k in source},
        }
        if normal_block:
            nested["normal"] = dict(normal_block)
        return _flatten_geometry({"unmasked": nested})

    perfect = checks["perfect_prediction"]["same_sample"]
    add("selftest_perfect_same_sample",
        prefixed(perfect, perfect.get("normal")),
        "GT sample permuted: identity check")
    independent = checks["perfect_prediction"]["independent_sample"]
    add("selftest_perfect_independent_sample",
        prefixed(independent, independent.get("normal")),
        "independent 200k GT sample: nearest-neighbour check (gated normal error)")
    for deg in checks["translation_degradation"]["rows"]:
        add(f"selftest_shift_{deg['shift_mm']:g}mm_{deg['axis']}",
            prefixed(deg),
            f"GT translated {deg['shift_mm']:g} mm along {deg['axis']}")
    unproj = checks["gt_depth_unprojection"]
    add("selftest_gt_depth_unprojection",
        {"n_pred_points_full": unproj["n_pred_points_full"],
         **unproj["geometry"]},
        "unprojected 49-view GT depth vs official STL (pipeline consistency)")

    geometry_df = pd.DataFrame(rows)
    geometry_df["scope"] = "run"
    geometry_df["elapsed_seconds"] = 0.0
    geometry_df["mask_definition"] = EVALUATION_MASK_DEFINITION

    # ---- view table from the depth/appearance checks (clearly labelled selftest) ----
    view_rows: list[dict[str, Any]] = []
    appearance = checks["appearance"]["views"]
    for view in appearance:
        view_id = int(view["view_id"])
        base = {"run_id": f"selftest_view{view_id}", "method": "selftest_perfect_gt_image",
                "scan": scan, "views": 49, "seed": params.selftest_seed, "split": "selftest",
                "mode": "selftest", "scope": "view", "view_role": "test", "view_id": view_id,
                "n_views": 1, "mask_pixels": int(view["mask_fraction"] * np.prod(params.render_size)),
                "mask_fraction": view["mask_fraction"], "lpips": "unavailable",
                "mask_definition": EVALUATION_MASK_DEFINITION, "elapsed_seconds": 0.0,
                "psnr_db": view["same_image"]["psnr_db"],
                "ssim": view["same_image"]["ssim"],
                "psnr_db_unmasked": view["same_image"]["psnr_db"],
                "ssim_unmasked": view["same_image"]["ssim"]}
        view_rows.append(base)
        noisy = {**base, "run_id": f"selftest_noisy_view{view_id}",
                 "method": "selftest_noisy_image",
                 "psnr_db": view["noisy"]["psnr_db"], "ssim": view["noisy"]["ssim"],
                 "psnr_db_unmasked": view["noisy"]["psnr_db_unmasked"],
                 "ssim_unmasked": view["noisy"]["ssim_unmasked"]}
        view_rows.append(noisy)
    for row in checks["depth_z_buffer"]["views"]:
        block = row.get("36x48")
        if not isinstance(block, dict) or "depth_metrics" not in block:
            continue
        dm = block["depth_metrics"]
        view_rows.append({
            "run_id": f"selftest_zbuffer_view{row['view_id']}", "method": "selftest_zbuffer_depth",
            "scan": scan, "views": 49, "seed": params.selftest_seed, "split": "selftest",
            "mode": "selftest", "scope": "view", "view_role": "test",
            "view_id": int(row["view_id"]), "n_views": 1,
            "mask_pixels": int(block["intersection_fraction"] * np.prod(params.render_size)),
            "mask_fraction": block["intersection_fraction"], "lpips": "unavailable",
            "mask_definition": EVALUATION_MASK_DEFINITION, "elapsed_seconds": 0.0,
            "depth_mae_mm": dm["mae_mm"], "depth_rmse_mm": dm["rmse_mm"],
            "depth_absrel": dm["absrel"], "depth_median_abs_mm": dm["median_abs_mm"],
            "depth_p90_abs_mm": dm["p90_abs_mm"],
            "depth_valid_pixel_fraction": dm["valid_pixel_fraction"],
            "depth_ground_truth": "official 160x128 GT depth resampled to 48x36",
        })
    view_df = pd.DataFrame(view_rows)
    return geometry_df, fold_view_rows(view_df, params)


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def geometry_figure(selftest: Mapping[str, Any], path: Path,
                    geometry_df: pd.DataFrame | None = None) -> None:
    """Distance CDF of the perfect / degraded predictions + F-score vs threshold."""
    import matplotlib.pyplot as plt

    scan = int(selftest["scan"])
    checks = selftest["checks"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), layout="constrained")
    ax = axes[0]
    curves = checks.get("distance_cdf")
    if curves:
        for label, values in curves.items():
            ax.plot(values["x"], values["y"], label=label, lw=1.4)
        ax.legend(fontsize=8, title="prediction")
    else:
        ax.text(0.5, 0.5, "distance CDF not recorded", ha="center", va="center")
    ax.set_xlabel("distance (mm)")
    ax.set_ylabel("fraction of points")
    ax.set_title(f"scan{scan}: bidirectional distance CDF")
    ax.grid(alpha=0.3)
    ax.set_xlim(0.0, 8.0)

    ax = axes[1]
    deg = checks["translation_degradation"]["rows"]
    shifts = sorted({(d["shift_mm"], d["axis"]) for d in deg}, key=lambda t: (t[0], t[1]))
    width = 0.25
    for i, threshold in enumerate(("fscore_1mm", "fscore_2mm", "fscore_5mm")):
        values = []
        for shift, axis_name in shifts:
            match = [d for d in deg if d["shift_mm"] == shift and d["axis"] == axis_name]
            values.append(match[0][threshold] if match else np.nan)
        positions = np.arange(len(shifts)) + (i - 1) * width
        ax.bar(positions, values, width=width, label=f"F@{threshold.replace('fscore_', '').replace('mm', ' mm')}")
    ax.set_xticks(np.arange(len(shifts)))
    ax.set_xticklabels([f"{s:g} mm\n{axis}" for s, axis in shifts], fontsize=7)
    ax.set_ylabel("F-score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("controlled translation degradation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def depth_figure(selftest: Mapping[str, Any], params: Params, gt: GroundTruth,
                 path: Path) -> None:
    """GT depth | z-buffer depth | absolute difference for one selftest view."""
    import matplotlib.pyplot as plt

    scan = int(selftest["scan"])
    view = int(params.selftest_test_views[0]) if params.selftest_test_views else 17
    size = params.render_size
    gt_depth, gt_valid = gt.depth(scan, view, size)
    z_depth, z_cov = gt.zbuffer(scan, view, size)
    valid = z_cov & gt_valid
    diff = np.where(valid, np.abs(z_depth - gt_depth), np.nan)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), layout="constrained")
    images = ((np.where(gt_valid, gt_depth, np.nan), "official GT depth (mm)", "viridis"),
              (np.where(z_cov, z_depth, np.nan), "GT cloud z-buffer (mm)", "viridis"),
              (diff, "|difference| (mm)", "magma"))
    for ax, (image, title, cmap) in zip(axes, images):
        im = ax.imshow(image, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    median = float(np.nanmedian(diff)) if np.any(np.isfinite(diff)) else float("nan")
    fig.suptitle(f"scan{scan} view {view} ({size[0]}x{size[1]}): median |diff| = {median:.2f} mm",
                 fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 41 DTU geometry + appearance metrics")
    parser.add_argument("--config", default="configs/exp41.yaml")
    parser.add_argument("--selftest", dest="selftest", action="store_true",
                        help="force the known-answer selftest")
    parser.add_argument("--no-selftest", dest="selftest", action="store_false",
                        help="skip the known-answer selftest")
    parser.set_defaults(selftest=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    ctx = RunContext("phase41", cfg, run_id="phase41_dtu_metrics")
    ctx.save_config()
    params = Params(cfg)
    ctx.log(f"phase 41 DTU metrics; outputs under {params.results_dir}")

    tables_dir = TABLES / "dtu"
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = params.results_dir / "logs"
    figures_dir = params.results_dir / "figures"
    logs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    gt = GroundTruth(params)
    runs = load_runs_manifest(params.runs_manifest)
    do_selftest = params.selftest_enabled if args.selftest is None else bool(args.selftest)

    payload: dict[str, Any] = {
        "experiment": "phase41",
        "mode": "runs" if runs else ("selftest" if do_selftest else "empty"),
        "runs_manifest": str(params.runs_manifest),
        "runs_manifest_exists": bool(params.runs_manifest.exists()),
        "n_runs": len(runs),
        "params": params.as_dict(),
        "mask_definition": EVALUATION_MASK_DEFINITION,
        "normal_definition": NORMAL_DEFINITION,
        "normal_convention": (
            "orientation-invariant arccos(|cos|); nearest-neighbour pairing with a distance "
            "gate; excluded pairs and the insufficient-pairs flag are reported"),
        "obs_mask_definition": obs_mask_note(),
        "lpips": "unavailable",
        "note": ("geometry metrics use the official DTU STL cloud as GT; GT depth / GT cloud / "
                 "obs mask are evaluation-only assets"),
    }

    if not runs:
        message = (f"no runs manifest at {params.runs_manifest} (or it is empty): Phase 40 "
                   "prediction artefacts do not exist yet -> selftest mode")
        ctx.log(message)
        print(message, flush=True)

    selftest_payload = None
    if do_selftest:
        selftest_payload = run_selftest(gt, params, ctx)
        payload["selftest"] = selftest_payload
    if not runs and selftest_payload is None:
        payload["mode"] = "empty"
        payload["message"] = "no runs manifest and selftest disabled: nothing to evaluate"

    geometry_frames: list[pd.DataFrame] = []
    view_frames: list[pd.DataFrame] = []

    if runs:
        geometry_rows: list[dict[str, Any]] = []
        view_rows: list[dict[str, Any]] = []
        for run in runs:
            geometry_row, rows = evaluate_run(run, gt, params, ctx)
            geometry_rows.append(geometry_row)
            view_rows.extend(rows)
        geometry_df = pd.DataFrame(geometry_rows)
        view_table = fold_view_rows(pd.DataFrame(view_rows), params) if view_rows else pd.DataFrame()
        geometry_frames.append(geometry_df)
        if not view_table.empty:
            view_frames.append(view_table)
        payload["runs"] = [
            {"run_id": r.get("run_id"), "scan": r.get("scan"), "method": r.get("method"),
             "views": r.get("views"), "seed": r.get("seed"),
             "available": bool(r.get("available", 0))}
            for r in geometry_rows
        ]
        payload["n_runs_evaluated"] = len(geometry_rows)
    elif selftest_payload is not None:
        geometry_df, view_table = selftest_tables(selftest_payload, params, gt)
        geometry_frames.append(geometry_df)
        view_frames.append(view_table)
        payload["selftest_tables"] = "rows labelled mode=selftest in the CSV tables"

    if not geometry_frames and not view_frames:
        geometry_df = pd.DataFrame(columns=["scope", "method", "scan", "views", "seed"])
        view_table = pd.DataFrame(columns=["scope", "method", "scan", "views", "seed"])
        geometry_frames.append(geometry_df)
        view_frames.append(view_table)

    geometry_df = pd.concat(geometry_frames, ignore_index=True, sort=False)
    view_table = pd.concat(view_frames, ignore_index=True, sort=False)

    write_frame(view_table, "tables", "dtu/dtu_view_metrics.csv")
    write_frame(geometry_df, "tables", "dtu/dtu_geometry_metrics.csv")

    # ---- statistics: per-scope mean/std/95% CI + paired tests ----
    from eggs_proto.dtu_metrics import compare_methods, summarize_runs

    stats_frames: list[pd.DataFrame] = []
    metric_columns = [c for c in METRIC_COLUMNS if c in view_table.columns]
    if "scope" in view_table.columns and metric_columns:
        scopes = sorted(str(s) for s in view_table["scope"].dropna().unique())
        for scope in scopes:
            sub = view_table[view_table["scope"] == scope]
            if sub.empty:
                continue
            by = ("scope", "method", "views", "view_role")
            agg = summarize_runs(sub, metrics=metric_columns, by=by, alpha=params.alpha,
                                 n_boot=params.bootstrap if params.bootstrap > 0 else None,
                                 seed=params.selftest_seed)
            agg["stat_type"] = "aggregate"
            stats_frames.append(agg)
    geo_metrics = [c for c in geometry_df.columns
                   if c in GEOMETRY_METRICS
                   or c in ("chamfer_mean_mm", "chamfer_median_mm", "chamfer_p90_mm",
                            "fscore_2mm", "fscore_5mm", "precision_2mm", "recall_2mm",
                            "pred_to_gt_median_mm", "gt_to_pred_median_mm")]
    if geo_metrics:
        agg = summarize_runs(geometry_df.assign(scope="run"), metrics=geo_metrics,
                             by=("scope", "method", "views"), alpha=params.alpha,
                             n_boot=params.bootstrap if params.bootstrap > 0 else None,
                             seed=params.selftest_seed)
        agg["stat_type"] = "aggregate"
        stats_frames.append(agg)
        frame = geometry_df.copy()
        frame["scope"] = "run"
        for metric in ("unmasked_fscore_2mm", "unmasked_chamfer_mean_mm",
                       "masked_fscore_2mm"):
            if metric in frame.columns and params.compare_pairs:
                comparisons = compare_methods(frame, metric, params.compare_pairs,
                                              by=("views",), min_pairs=params.min_pairs)
                if not comparisons.empty:
                    comparisons["scope"] = "run"
                    comparisons["stat_type"] = "paired_test"
                    stats_frames.append(comparisons)
    if view_table.empty:
        stats_frames = []
    if stats_frames:
        statistics = pd.concat(stats_frames, ignore_index=True, sort=False)
        if "n" in statistics.columns:
            statistics = statistics[pd.to_numeric(statistics["n"], errors="coerce").fillna(0) > 0]
    else:
        statistics = pd.DataFrame(columns=["scope", "stat_type", "method", "views", "metric",
                                           "n", "mean", "std", "ci95_lo", "ci95_hi", "median"])
    write_frame(statistics, "tables", "dtu/dtu_statistics.csv")
    payload["n_statistic_rows"] = int(len(statistics))

    # ---- figures ----
    figures: list[str] = []
    if selftest_payload is not None:
        geo_path = figures_dir / "phase41_selftest_geometry.png"
        geometry_figure(selftest_payload, geo_path)
        depth_path = figures_dir / "phase41_selftest_depth.png"
        depth_figure(selftest_payload, params, gt, depth_path)
        figures = [str(geo_path), str(depth_path)]
        ctx.log(f"figures -> {geo_path}, {depth_path}")
    payload["figures"] = figures

    # ---- JSON log ----
    metrics_json = logs_dir / "phase41_metrics.json"
    payload["tables"] = {
        "view_metrics": str(tables_dir / "dtu_view_metrics.csv"),
        "geometry_metrics": str(tables_dir / "dtu_geometry_metrics.csv"),
        "statistics": str(tables_dir / "dtu_statistics.csv"),
    }
    if selftest_payload is not None:
        payload["selftest_passed"] = bool(selftest_payload.get("passed"))
        ctx.log(f"selftest passed: {payload['selftest_passed']}")
        for key, value in selftest_payload["checks"].items():
            if isinstance(value, Mapping) and "passed" in value:
                ctx.log(f"  check {key}: passed={value['passed']}")
    save_json(metrics_json, payload)
    save_json(LOGS / "phase41_summary.json", {
        "experiment": payload["experiment"],
        "mode": payload["mode"],
        "n_runs": payload["n_runs"],
        "selftest_passed": payload.get("selftest_passed"),
        "tables": payload["tables"],
        "figures": payload["figures"],
        "metrics_json": str(metrics_json),
    })
    ctx.log(f"metrics log -> {metrics_json}")
    ctx.finish({"mode": payload["mode"], "n_runs": payload["n_runs"],
                "selftest_passed": payload.get("selftest_passed"),
                "tables": payload["tables"]})
    return 0


def obs_mask_note() -> str:
    from eggs_proto.dtu_metrics import OBS_MASK_DEFINITION

    return OBS_MASK_DEFINITION


if __name__ == "__main__":
    raise SystemExit(main())
