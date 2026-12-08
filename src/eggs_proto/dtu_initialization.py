"""Phase 38 - DTU sparse initialization from training images + known cameras only.

Red line (experiment constraint)
--------------------------------
The initialization path may read ONLY the training-view RGB images
(``train/rect_{v+1}_3_r5000.png``) and the known DTU cameras
(``cameras/{v}_cam.txt``).  ``depth/`` (GT depth), ``gt_cloud/`` (official STL) and
``mask/`` must never influence anything here: not a threshold, not a pruning rule,
not a view selection, not a pose refinement.  GT is consumed exclusively inside the
functions marked ``EVALUATION ONLY`` below, which the experiment script calls only
after the ``.npz`` file has been written to disk.

Method (and why it is not SIFT/COLMAP)
--------------------------------------
This machine has no cv2 / pycolmap / COLMAP, and the DTU 49-view rig is a *known*
calibrated rig: structure-from-motion would only re-estimate quantities we already
have.  Instead we run the classic multi-view-stereo "plane sweep on a known ray":

1. Harris corners on the 640x512 grayscale training images (structure tensor, local
   non-maximum suppression, per-grid-cell cap so corners do not clump).
2. For every ordered view pair ``a -> b`` each source corner sweeps the DTU depth
   interval (400..1100 mm, camera-frame z) coarse-to-fine.  A depth hypothesis ``d``
   unprojects the corner into ``X(d)``, which is projected into ``b`` and scored by a
   zero-mean / unit-norm patch distance ``sqrt(2 - 2*NCC)`` in ``[0, 2]`` (illumination
   invariant, K-independent, so the threshold does not depend on the patch size).
3. "Front-most consistent depth": after the sweep, a depth much smaller than the best
   one but photometrically almost as good wins.  Within a known depth interval the
   DTU object is the first surface along the ray, so free-space carving from images
   alone rejects the background plane behind the object.  No GT involved.
4. Every candidate 3D point is projected into all training views; the number of views
   whose patch distance stays below the support threshold is ``visibility_count``.
   Candidates below ``min_support`` are dropped (occlusion / outlier rejection).
5. Geometric verification: in each supporting view a +/-2 px local patch search
   around the projection locates the true correspondence; its sub-pixel offset
   magnitude is the ``reprojection_error`` in 640x512 match-frame pixels.
6. World-space voxel de-duplication (4 mm) keeps the best-scored point per voxel, so
   one surface patch does not explode into thousands of near-duplicate points.

All thresholds are fixed rules (declared in ``configs/exp38.yaml`` and copied into
every ``.npz`` ``meta_json``); none of them was tuned on test GT.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

from .dtu_camera import DtuCamera
from .dtu_dataset import DtuView, load_gt_depth, load_views

IMAGE_PATTERN = "rect_{view:03d}_{lighting}_r5000.png"
MATCH_SIZE = (640, 512)          # matching happens at this resolution
CAMERA_IMAGE_SIZE = (160, 128)    # pixel frame the *_cam.txt intrinsics belong to
GT_CLOUD_SIZE = (48, 36)          # EVALUATION ONLY: GT cloud unprojected at render scale
EPS = 1e-9


def image_pattern(lighting: int = 3) -> str:
    """File-name template understood by ``dtu_dataset.load_views`` (keeps ``{view:03d}``)."""
    return IMAGE_PATTERN.replace("{lighting}", str(int(lighting)))


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SparseInitConfig:
    """Fixed thresholds of the image-only initialization (nothing GT-derived)."""

    # --- matching frame
    match_size: tuple[int, int] = MATCH_SIZE
    camera_image_size: tuple[int, int] = CAMERA_IMAGE_SIZE
    lighting: int = 3

    # --- depth hypothesis sweep (millimetres, camera-frame z)
    depth_min_mm: float = 400.0
    depth_max_mm: float = 1100.0
    n_depth_coarse: int = 20
    n_depth_mid: int = 10
    n_depth_fine: int = 8
    n_depth_front: int = 8

    # --- photometric score
    patch_radius: int = 2                 # 5x5 patch during the sweep
    min_patch_std: float = 0.02           # flat patches carry no correspondence
    patch_residual_max: float = 0.55      # sqrt(2-2NCC): NCC >= 0.85
    support_residual_max: float = 0.50    # NCC >= 0.875 for multi-view support

    # --- front-most (free-space) depth selection
    front_most_ratio: float = 1.15
    front_most_margin: float = 0.02

    # --- keypoints
    max_keypoints: int = 2000
    harris_k: float = 0.04
    harris_block: int = 5
    nms_radius: int = 3
    min_response_ratio: float = 1e-4
    grid_cell_px: int = 32
    max_per_cell: int = 8

    # --- pairs and multi-view verification
    max_partners: int = 4
    partner_max_angle_deg: float = 55.0
    max_candidates_per_pair: int = 300
    min_support_ratio: float = 0.25
    min_support_abs: int = 2
    max_reproject_views: int = 3

    # --- geometric consensus: independent pairs must agree in 3D (voxel neighbourhood)
    consensus_radius_mm: float = 6.0
    consensus_min_distinct_views: int = 2

    # --- feature repeatability check: the projection must land on an actual corner of
    # the other view (left-right consistency at the feature level, in pixels)
    lr_check_px: float = 5.0

    # --- geometric reprojection check
    reproject_search_px: int = 2

    # --- deduplication / volume targets
    voxel_size_mm: float = 4.0
    max_points: int = 4000
    min_points_target: int = 600
    max_attempts: int = 3
    relaxation_factor: float = 1.35

    # ------------------------------------------------------------- constructors
    @classmethod
    def from_mapping(cls, mapping: Any) -> "SparseInitConfig":
        known = set(cls.__dataclass_fields__.keys())
        kwargs: dict[str, Any] = {}
        for key, value in dict(mapping or {}).items():
            if key not in known or value is None:
                continue
            if key in ("match_size", "camera_image_size"):
                kwargs[key] = (int(value[0]), int(value[1]))
            elif key == "lighting":
                kwargs[key] = int(value)
            else:
                kwargs[key] = value
        return cls(**kwargs)

    # ---------------------------------------------------------------- reporting
    def frozen_thresholds(self) -> dict[str, Any]:
        """The threshold set written to the config and into every npz ``meta_json``."""
        keys = (
            "lighting", "match_size", "depth_min_mm", "depth_max_mm", "n_depth_coarse",
            "n_depth_mid", "n_depth_fine", "n_depth_front", "patch_radius", "min_patch_std",
            "patch_residual_max", "support_residual_max", "front_most_ratio",
            "front_most_margin", "max_keypoints", "harris_k", "harris_block", "nms_radius",
            "min_response_ratio", "grid_cell_px", "max_per_cell", "max_partners",
            "partner_max_angle_deg", "max_candidates_per_pair", "min_support_ratio",
            "min_support_abs", "consensus_radius_mm", "consensus_min_distinct_views",
            "lr_check_px",
            "voxel_size_mm", "max_points", "min_points_target",
            "max_attempts", "relaxation_factor", "reproject_search_px", "max_reproject_views",
        )
        payload: dict[str, Any] = {}
        for key in keys:
            value = getattr(self, key)
            if isinstance(value, tuple):
                payload[key] = [int(v) for v in value]
            else:
                payload[key] = value
        return payload

    def min_support(self, n_views: int) -> int:
        return int(max(self.min_support_abs, int(np.ceil(self.min_support_ratio * n_views))))

    def as_dict(self) -> dict[str, Any]:
        return self.frozen_thresholds()


# --------------------------------------------------------------------------- #
# image primitives
# --------------------------------------------------------------------------- #
def to_gray(color: np.ndarray) -> np.ndarray:
    """RGB in [0,1] -> luminance (float32)."""
    rgb = np.asarray(color, dtype=np.float64)
    return (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114).astype(np.float32)


def harris_response(gray: np.ndarray, block: int = 5, k: float = 0.04) -> np.ndarray:
    """Harris corner response (float64) from the structure tensor."""
    img = np.asarray(gray, dtype=np.float64)
    gy, gx = np.gradient(img)
    ixx = uniform_filter(gx * gx, size=block, mode="nearest")
    iyy = uniform_filter(gy * gy, size=block, mode="nearest")
    ixy = uniform_filter(gx * gy, size=block, mode="nearest")
    det = ixx * iyy - ixy * ixy
    trace = ixx + iyy
    return det - k * trace * trace


def _grid_indices(shape: tuple[int, int], cell: int) -> np.ndarray:
    rows = np.arange(shape[0]) // cell
    cols = np.arange(shape[1]) // cell
    n_cells_x = int(cols.max()) + 1
    return rows[:, None] * n_cells_x + cols[None, :]


def local_maxima_mask(response: np.ndarray, nms_radius: int, min_response: float) -> np.ndarray:
    """Non-maximum-suppressed Harris peaks above ``min_response``."""
    peak = maximum_filter(response, size=2 * int(nms_radius) + 1, mode="nearest")
    return (response >= peak) & (response > float(min_response))


def select_keypoints(response: np.ndarray, cfg: SparseInitConfig) -> np.ndarray:
    """Top Harris peaks with a per-cell cap; returns ``(N, 2)`` pixel coords (x, y)."""
    positive = response[response > 0]
    if positive.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    min_response = float(positive.max()) * float(cfg.min_response_ratio)
    mask = local_maxima_mask(response, int(cfg.nms_radius), min_response)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    values = response[ys, xs]
    cells = _grid_indices(response.shape, int(cfg.grid_cell_px))[ys, xs]
    order = np.lexsort((-values, cells))
    cells_sorted = cells[order]
    starts = np.r_[True, cells_sorted[1:] != cells_sorted[:-1]]
    group_start = np.maximum.accumulate(np.where(starts, np.arange(order.size), 0))
    rank = np.arange(order.size) - group_start
    keep = order[rank < int(cfg.max_per_cell)]
    if keep.size > int(cfg.max_keypoints):
        strengths = response[ys[keep], xs[keep]]
        keep = keep[np.argsort(-strengths, kind="stable")[: int(cfg.max_keypoints)]]
    return np.stack([xs[keep], ys[keep]], axis=1).astype(np.float64)


def patch_offsets(radius: int) -> np.ndarray:
    """(K, 2) integer pixel offsets (dx, dy) of a square patch."""
    r = int(radius)
    d = np.arange(-r, r + 1, dtype=np.float32)
    dy, dx = np.meshgrid(d, d, indexing="ij")
    return np.stack([dx.reshape(-1), dy.reshape(-1)], axis=1)


def bilinear_sample(image: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Bilinear sampling at float pixel coords (x = column, y = row).

    Returns ``(values, inside)``; ``inside`` is False where the coordinate falls
    outside the image support.
    """
    h, w = image.shape[:2]
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    inside = (x >= 0.0) & (x <= w - 1.0) & (y >= 0.0) & (y <= h - 1.0)
    x0 = np.clip(x0, 0, w - 2)
    y0 = np.clip(y0, 0, h - 2)
    top = image[y0, x0] * (1.0 - fx) + image[y0, x0 + 1] * fx
    bottom = image[y0 + 1, x0] * (1.0 - fx) + image[y0 + 1, x0 + 1] * fx
    return top * (1.0 - fy) + bottom * fy, inside


def sample_patches(gray: np.ndarray, centers: np.ndarray, radius: int):
    """Bilinear square patches at ``centers`` (N, 2); returns ``(N, K)`` and inside ``(N, K)``."""
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    offsets = patch_offsets(radius).astype(np.float64)
    x = centers[:, 0:1] + offsets[None, :, 0]
    y = centers[:, 1:2] + offsets[None, :, 1]
    values, inside = bilinear_sample(gray, x, y)
    values = np.asarray(values, dtype=np.float32).reshape(centers.shape[0], -1)
    return values, np.asarray(inside, dtype=bool).reshape(centers.shape[0], -1)


def patch_vectors(patches: np.ndarray, valid: np.ndarray, min_std: float):
    """Zero-mean / unit-norm patch vectors; also returns a "usable" mask.

    ``sqrt(2 - 2 <u_a, u_b>)`` is then the patch distance: independent of the patch
    size and of any affine intensity change, and bounded in ``[0, 2]``.
    """
    patches = np.asarray(patches, dtype=np.float32)
    centered = patches - patches.mean(axis=1, keepdims=True)
    norm = np.sqrt((centered * centered).sum(axis=1))
    std = norm / np.sqrt(float(patches.shape[1]))
    ok = np.asarray(valid, dtype=bool) & (std > float(min_std)) & np.isfinite(norm)
    unit = np.zeros_like(centered)
    safe_norm = np.where(ok, norm, 1.0)[:, None]
    np.divide(centered, safe_norm, out=unit, where=ok[:, None])
    return unit, ok


def patch_distance(unit_a: np.ndarray, unit_b: np.ndarray, ok_b: np.ndarray) -> np.ndarray:
    """``sqrt(2 - 2*NCC)`` per row; ``inf`` where the target patch is unusable."""
    corr = (np.asarray(unit_a, dtype=np.float64) * np.asarray(unit_b, dtype=np.float64)).sum(axis=1)
    value = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * corr))
    return np.where(np.asarray(ok_b, dtype=bool), value, np.inf)


# --------------------------------------------------------------------------- #
# per-view-count profiles
# --------------------------------------------------------------------------- #
def config_for_views(base: SparseInitConfig, n_views: int,
                     profiles: Any = None) -> SparseInitConfig:
    """Apply the fixed per-view-count profile (density / gate overrides).

    The spread view split can put the 3 training views more than 60 deg apart, so a
    single photometric gate cannot serve every configuration: with 12 views the
    multi-view check is the safety net and the gate can stay tight, while with 3 views
    there is almost no redundant confirmation and the gate has to admit the view
    dependent shading that a wide baseline produces.  The profile is a *fixed rule*
    keyed on the number of training views and is recorded in every ``.npz`` meta.
    """
    from dataclasses import replace

    overriding: dict[str, Any] = {}
    if profiles:
        for key in (int(n_views), str(int(n_views))):
            if key in profiles:
                overriding = dict(profiles[key] or {})
                break
    known = set(base.__dataclass_fields__.keys())
    valid = {k: v for k, v in overriding.items() if k in known}
    if not valid:
        return base
    return replace(base, **valid)


# --------------------------------------------------------------------------- #
# view features + cache
# --------------------------------------------------------------------------- #
@dataclass
class ViewFeatures:
    """Loaded training view: camera, RGB, grayscale, keypoints and their patches."""

    view_id: int
    camera: DtuCamera
    color: np.ndarray
    gray: np.ndarray
    keypoints: np.ndarray          # (N, 2) float64 (x, y) at match resolution
    patch_unit: np.ndarray         # (N, K) float32 zero-mean unit-norm patches
    patch_valid: np.ndarray        # (N,) bool

    @property
    def n_keypoints(self) -> int:
        return int(self.keypoints.shape[0])


def build_view_features(view: DtuView, cfg: SparseInitConfig) -> ViewFeatures:
    """Grayscale + Harris keypoints + normalized patches for one training view."""
    gray = to_gray(view.color)
    response = harris_response(gray, block=int(cfg.harris_block), k=float(cfg.harris_k))
    keypoints = select_keypoints(response, cfg)
    patches, inside = sample_patches(gray, keypoints, int(cfg.patch_radius))
    unit, ok = patch_vectors(patches, inside.all(axis=1), float(cfg.min_patch_std))
    return ViewFeatures(view_id=int(view.view_id), camera=view.camera, color=view.color,
                        gray=gray, keypoints=keypoints, patch_unit=unit, patch_valid=ok)


class FeatureCache:
    """Per-scan cache of loaded views, so 3 seeds do not re-decode the same PNGs."""

    def __init__(self, scan_dir: str | Path, cfg: SparseInitConfig):
        self.scan_dir = Path(scan_dir)
        self.cfg = cfg
        self._views: dict[int, DtuView] = {}
        self._features: dict[int, ViewFeatures] = {}

    def view(self, view_id: int) -> DtuView:
        vid = int(view_id)
        if vid not in self._views:
            pattern = image_pattern(int(self.cfg.lighting))
            loaded = load_views(self.scan_dir, [vid], tuple(self.cfg.match_size),
                                image_pattern=pattern,
                                camera_image_size=tuple(self.cfg.camera_image_size))
            self._views[vid] = loaded[0]
        return self._views[vid]

    def features(self, view_id: int) -> ViewFeatures:
        vid = int(view_id)
        if vid not in self._features:
            self._features[vid] = build_view_features(self.view(vid), self.cfg)
        return self._features[vid]

    def clear(self) -> None:
        self._views.clear()
        self._features.clear()


# --------------------------------------------------------------------------- #
# camera pair selection (geometry only: camera centres / optical axes)
# --------------------------------------------------------------------------- #
def camera_centers(views: Sequence[ViewFeatures]) -> np.ndarray:
    return np.stack([v.camera.camera_to_world(np.zeros((1, 3)))[0] for v in views], axis=0)


def camera_directions(views: Sequence[ViewFeatures]) -> np.ndarray:
    return np.stack([v.camera.rotation.T @ np.array([0.0, 0.0, 1.0]) for v in views], axis=0)


def view_angles(views: Sequence[ViewFeatures]) -> np.ndarray:
    """Pairwise angle (degrees) between camera optical axes."""
    dirs = camera_directions(views)
    return np.degrees(np.arccos(np.clip(dirs @ dirs.T, -1.0, 1.0)))


def select_pairs(views: Sequence[ViewFeatures], cfg: SparseInitConfig) -> list[tuple[int, int]]:
    """Ordered view pairs ``(a, b)``; partners are the most photometrically compatible views.

    "Compatible" means a small angle between optical axes.  When the spread split
    leaves only wide-baseline partners (3-view configs), the closest-angle views are
    used anyway: there is no alternative, and multi-view verification still rejects
    the spurious matches that a wide baseline would otherwise introduce.
    """
    n = len(views)
    if n < 2:
        return []
    angles = view_angles(views)
    pairs: list[tuple[int, int]] = []
    for a in range(n):
        others = [b for b in range(n) if b != a]
        others.sort(key=lambda b: (float(angles[a, b]), b))
        near = [b for b in others if angles[a, b] <= float(cfg.partner_max_angle_deg)]
        chosen = near[: int(cfg.max_partners)]
        if len(chosen) < min(int(cfg.max_partners), len(others)):
            extra = [b for b in others if b not in chosen]
            chosen.extend(extra[: min(int(cfg.max_partners), len(others)) - len(chosen)])
        pairs.extend((int(a), int(b)) for b in chosen)
    return pairs


# --------------------------------------------------------------------------- #
# depth sweep
# --------------------------------------------------------------------------- #
def _score_depth(src_unit: np.ndarray, keypoints: np.ndarray, cam_src: DtuCamera,
                 cam_tgt: DtuCamera, gray_tgt: np.ndarray, depth: np.ndarray,
                 cfg: SparseInitConfig) -> tuple[np.ndarray, np.ndarray]:
    """Score per-keypoint depth hypotheses; returns (distance (N,), projection (N,2))."""
    depth = np.asarray(depth, dtype=np.float64).reshape(-1)
    points = cam_src.depth_to_world(depth, keypoints)
    uv, _z, in_frame = cam_tgt.project(points)
    patches, inside = sample_patches(gray_tgt, uv, int(cfg.patch_radius))
    row_valid = inside.all(axis=1) & in_frame
    unit, ok = patch_vectors(patches, row_valid, float(cfg.min_patch_std))
    return patch_distance(src_unit, unit, ok), uv


def sweep_pair_depth(src: ViewFeatures, tgt: ViewFeatures,
                     cfg: SparseInitConfig) -> dict[str, np.ndarray]:
    """Coarse-to-fine depth sweep plus front-most selection for one ordered view pair."""
    valid = np.asarray(src.patch_valid, dtype=bool)
    keypoints = src.keypoints[valid]
    src_unit = src.patch_unit[valid]
    n = keypoints.shape[0]
    result = {
        "keypoint_index": np.flatnonzero(valid).astype(np.int64),
        "depth_mm": np.full(n, float(cfg.depth_min_mm)),
        "distance": np.full(n, np.inf),
        "uv": np.full((n, 2), np.nan),
        "n_samples": 0,
    }
    if n == 0:
        return result
    bounds = (float(cfg.depth_min_mm), float(cfg.depth_max_mm))
    span = bounds[1] - bounds[0]
    coarse_step = span / max(int(cfg.n_depth_coarse) - 1, 1)
    coarse = np.linspace(bounds[0], bounds[1], int(cfg.n_depth_coarse))
    samples = 0
    for d in coarse:
        resid, uv = _score_depth(src_unit, keypoints, src.camera, tgt.camera, tgt.gray,
                                 np.full(n, d, dtype=np.float64), cfg)
        samples += 1
        better = resid < result["distance"]
        result["distance"][better] = resid[better]
        result["depth_mm"][better] = d
        result["uv"][better] = uv[better]

    mid_range = 0.75 * coarse_step
    mid_step = 2.0 * mid_range / max(int(cfg.n_depth_mid) - 1, 1)
    for off in np.linspace(-mid_range, mid_range, int(cfg.n_depth_mid)):
        probe = result["depth_mm"] + off
        resid, uv = _score_depth(src_unit, keypoints, src.camera, tgt.camera, tgt.gray, probe, cfg)
        samples += 1
        better = resid < result["distance"]
        result["distance"][better] = resid[better]
        result["depth_mm"][better] = probe[better]
        result["uv"][better] = uv[better]

    fine_range = 0.75 * mid_step
    for off in np.linspace(-fine_range, fine_range, int(cfg.n_depth_fine)):
        probe = result["depth_mm"] + off
        resid, uv = _score_depth(src_unit, keypoints, src.camera, tgt.camera, tgt.gray, probe, cfg)
        samples += 1
        better = resid < result["distance"]
        result["distance"][better] = resid[better]
        result["depth_mm"][better] = probe[better]
        result["uv"][better] = uv[better]

    result["depth_mm"] = np.clip(result["depth_mm"], bounds[0], bounds[1])
    # --- front-most consistent depth (free-space carving; images only)
    informative = np.isfinite(result["distance"]) & (result["depth_mm"] > bounds[0] + span / 100.0)
    if int(cfg.n_depth_front) > 1 and np.any(informative):
        tolerance_all = np.minimum(result["distance"] * float(cfg.front_most_ratio)
                                   + float(cfg.front_most_margin), float(cfg.patch_residual_max))
        subset = np.flatnonzero(informative)
        live = np.ones(subset.size, dtype=bool)
        for q in np.linspace(0.0, 1.0, int(cfg.n_depth_front), endpoint=False):
            if not np.any(live):
                break
            idx = subset[live]
            probe = bounds[0] + float(q) * (result["depth_mm"][idx] - bounds[0])
            resid, uv = _score_depth(src_unit[idx], keypoints[idx], src.camera, tgt.camera,
                                     tgt.gray, probe, cfg)
            samples += 1
            hit = resid <= tolerance_all[idx]
            hit_idx = idx[hit]
            result["distance"][hit_idx] = resid[hit]
            result["depth_mm"][hit_idx] = probe[hit]
            result["uv"][hit_idx] = uv[hit]
            live[np.flatnonzero(live)[hit]] = False
    result["n_samples"] = int(samples)
    return result


# --------------------------------------------------------------------------- #
# multi-view verification + geometric reprojection offset
# --------------------------------------------------------------------------- #
def verify_candidates(points: np.ndarray, src_unit: np.ndarray,
                      views: Sequence[ViewFeatures], cfg: SparseInitConfig) -> dict[str, np.ndarray]:
    """Project every candidate into all training views and score the patches."""
    n_cand = points.shape[0]
    n_views = len(views)
    distances = np.full((n_cand, n_views), np.inf, dtype=np.float32)
    for j, view in enumerate(views):
        uv, _z, in_frame = view.camera.project(points)
        patches, inside = sample_patches(view.gray, uv, int(cfg.patch_radius))
        unit, ok = patch_vectors(patches, inside.all(axis=1) & in_frame,
                                 float(cfg.min_patch_std))
        distances[:, j] = patch_distance(src_unit, unit, ok)
    support = distances <= float(cfg.support_residual_max)
    vis = support.sum(axis=1).astype(np.int64)
    mean_distance = np.where(support, distances, 0.0).sum(axis=1) / np.maximum(vis, 1)
    return {"distances": distances, "support": support,
            "visibility_count": vis,
            "mean_distance": np.asarray(mean_distance, dtype=np.float64)}


def local_pixel_offset(gray: np.ndarray, uv: np.ndarray, src_unit: np.ndarray,
                       cfg: SparseInitConfig) -> np.ndarray:
    """Sub-pixel offset (px) of the best local patch match around each projection."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    n = uv.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    s = int(cfg.reproject_search_px)
    side = 2 * s + 1
    shifts = [(dx, dy) for dy in range(-s, s + 1) for dx in range(-s, s + 1)]
    residual = np.full((n, len(shifts)), np.inf, dtype=np.float32)
    for k, (dx, dy) in enumerate(shifts):
        shifted = uv + np.array([float(dx), float(dy)], dtype=np.float64)
        patches, inside = sample_patches(gray, shifted, int(cfg.patch_radius))
        unit, ok = patch_vectors(patches, inside.all(axis=1), float(cfg.min_patch_std))
        residual[:, k] = patch_distance(src_unit, unit, ok)
    best = np.argmin(residual, axis=1)
    best_dx = np.array([shifts[int(b)][0] for b in best], dtype=np.float64)
    best_dy = np.array([shifts[int(b)][1] for b in best], dtype=np.float64)
    best_r = residual[np.arange(n), int(0) + best].astype(np.float64)
    rows = np.arange(n)
    sub_dx = np.zeros(n)
    sub_dy = np.zeros(n)
    for axis, base, sub in ((0, best_dx, sub_dx), (1, best_dy, sub_dy)):
        # neighbouring indices in the (side x side) residual grid
        if axis == 0:
            k_minus = ((best_dy + s) * side + (best_dx - 1 + s)).astype(np.int64)
            k_plus = ((best_dy + s) * side + (best_dx + 1 + s)).astype(np.int64)
        else:
            k_minus = ((best_dy - 1 + s) * side + (best_dx + s)).astype(np.int64)
            k_plus = ((best_dy + 1 + s) * side + (best_dx + s)).astype(np.int64)
        usable = (np.abs(base) < float(s)) & np.isfinite(best_r)
        r_minus = np.full(n, np.nan)
        r_plus = np.full(n, np.nan)
        r_minus[usable] = residual[rows[usable], k_minus[usable]]
        r_plus[usable] = residual[rows[usable], k_plus[usable]]
        denom = r_minus - 2.0 * best_r + r_plus
        good = usable & np.isfinite(r_minus) & np.isfinite(r_plus) & (denom > EPS)
        sub[good] = np.clip(0.5 * (r_minus[good] - r_plus[good]) / denom[good], -0.5, 0.5)
    magnitude = np.hypot(best_dx + sub_dx, best_dy + sub_dy)
    return np.where(np.isfinite(best_r), magnitude, np.nan)


# --------------------------------------------------------------------------- #
# dedup + sampling
# --------------------------------------------------------------------------- #
def voxel_dedupe(points: np.ndarray, order: np.ndarray, voxel_size: float,
                 max_points: int) -> np.ndarray:
    """Keep the best-scored point per world voxel; ``order`` lists preference first."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    size = float(voxel_size)
    kept: list[int] = []
    seen: set[tuple[int, int, int]] = set()
    for idx in np.asarray(order, dtype=np.int64):
        key = (int(np.floor(points[idx, 0] / size)), int(np.floor(points[idx, 1] / size)),
               int(np.floor(points[idx, 2] / size)))
        if key in seen:
            continue
        seen.add(key)
        kept.append(int(idx))
        if len(kept) >= int(max_points):
            break
    return np.asarray(kept, dtype=np.int64)


def sample_colors(color: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Bilinear RGB sample (float64 in [0, 1]) at (x, y) pixels."""
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    channels = []
    for c in range(int(color.shape[2])):
        value, _inside = bilinear_sample(np.asarray(color[..., c], dtype=np.float32),
                                         pixels[:, 0], pixels[:, 1])
        channels.append(np.asarray(value, dtype=np.float64).reshape(-1))
    return np.clip(np.stack(channels, axis=1), 0.0, 1.0)


# --------------------------------------------------------------------------- #
# initialization result
# --------------------------------------------------------------------------- #
@dataclass
class InitializationResult:
    """Sparse initialization of one (scan, view count, seed) configuration."""

    scan: int
    train_views: list[int]
    points: np.ndarray             # (N, 3) float64, world millimetres
    colors: np.ndarray             # (N, 3) float64 in [0, 1]
    source_view_ids: np.ndarray    # (N,) int64
    reprojection_error: np.ndarray  # (N,) float64, 640x512 match-frame pixels
    visibility_count: np.ndarray   # (N,) int64
    patch_residual: np.ndarray     # (N,) float64, sqrt(2-2NCC) of the accepted match
    depth_mm: np.ndarray           # (N,) float64, camera-frame z in the source view
    consensus_view_count: np.ndarray  # (N,) int64, distinct source views agreeing in 3D
    meta: dict[str, Any]

    def __len__(self) -> int:
        return int(self.points.shape[0])


def initialize_scene(scan_dir: str | Path, train_views: Iterable[int], cfg: SparseInitConfig,
                     cache: FeatureCache | None = None, log: Any = None,
                     ) -> InitializationResult:
    """Run the image-only sparse initialization.  GT is never touched here."""
    started = time.time()
    scan_dir = Path(scan_dir)
    view_ids = [int(v) for v in train_views]
    cache = cache or FeatureCache(scan_dir, cfg)
    views = [cache.features(v) for v in view_ids]
    min_support = cfg.min_support(len(views))
    pairs = select_pairs(views, cfg)
    if log is not None:
        log(f"init scan{scan_dir.name[-2:]}: views={view_ids} pairs={len(pairs)} "
            f"min_support={min_support} keypoints={[v.n_keypoints for v in views]}")

    attempts: list[dict[str, Any]] = []
    result: InitializationResult | None = None
    for attempt in range(int(cfg.max_attempts)):
        relax = float(cfg.relaxation_factor) ** attempt
        search_max = float(cfg.patch_residual_max) * relax
        support_max = float(cfg.support_residual_max) * relax
        candidate = run_matching_pass(views, view_ids, pairs, cfg, search_max, support_max,
                                      min_support)
        result = Finalization(candidate, scan_dir, view_ids, cfg, len(pairs), attempt).build()
        attempts.append({
            "attempt": int(attempt),
            "patch_residual_max": float(search_max),
            "support_residual_max": float(support_max),
            "n_candidate_rays": int(candidate["n_candidate"]),
            "n_verified": int(candidate["n_verified"]),
            "n_points": int(len(result)),
            "lr_check_px_median": float(candidate.get("lr_px_median", float("nan"))),
        })
        if log is not None:
            log(f"  attempt {attempt}: search<={search_max:.3f} support<={support_max:.3f} "
                f"candidates={candidate['n_candidate']} verified={candidate['n_verified']} "
                f"points={len(result)}")
        if len(result) >= int(cfg.min_points_target) or attempt == int(cfg.max_attempts) - 1:
            break

    assert result is not None
    result.meta.update({
        "attempts": attempts,
        "attempt_used": int(attempts[-1]["attempt"]),
        "n_pairs": int(len(pairs)),
        "min_support": int(min_support),
        "n_keypoints_by_view": {int(v.view_id): int(v.n_keypoints) for v in views},
        "n_keypoints_total": int(sum(v.n_keypoints for v in views)),
        "runtime_s": float(time.time() - started),
    })
    return result


def run_matching_pass(views: Sequence[ViewFeatures], view_ids: Sequence[int],
                      pairs: Sequence[tuple[int, int]], cfg: SparseInitConfig,
                      search_max: float, support_max: float,
                      min_support: int) -> dict[str, Any]:
    """One pass: pair sweeps -> candidates -> multi-view verification -> dedupe."""
    point_parts: list[np.ndarray] = []
    unit_parts: list[np.ndarray] = []
    src_parts: list[np.ndarray] = []
    resid_parts: list[np.ndarray] = []
    depth_parts: list[np.ndarray] = []
    kp_parts: list[np.ndarray] = []
    n_candidate = 0
    for a, b in pairs:
        src, tgt = views[a], views[b]
        sweep = sweep_pair_depth(src, tgt, cfg)
        keep = np.flatnonzero(np.isfinite(sweep["distance"]) & (sweep["distance"] <= search_max))
        n_candidate += int(keep.size)
        if keep.size == 0:
            continue
        resid = sweep["distance"][keep]
        if keep.size > int(cfg.max_candidates_per_pair):
            keep = keep[np.argsort(resid, kind="stable")[: int(cfg.max_candidates_per_pair)]]
            resid = sweep["distance"][keep]
        kp_idx = sweep["keypoint_index"][keep]
        depth = sweep["depth_mm"][keep]
        keypoints = src.keypoints[kp_idx]
        point_parts.append(src.camera.depth_to_world(depth, keypoints))
        unit_parts.append(np.asarray(src.patch_unit[kp_idx], dtype=np.float32))
        src_parts.append(np.full(kp_idx.size, int(a), dtype=np.int64))
        resid_parts.append(np.asarray(resid, dtype=np.float64))
        depth_parts.append(np.asarray(depth, dtype=np.float64))
        kp_parts.append(kp_idx.astype(np.int64))
    empty = {"points": np.zeros((0, 3)), "colors": np.zeros((0, 3)),
             "source_view_ids": np.zeros(0, np.int64), "reprojection_error": np.zeros(0),
             "visibility_count": np.zeros(0, np.int64), "patch_residual": np.zeros(0),
             "depth_mm": np.zeros(0), "source_view_index": np.zeros(0, np.int64),
             "keypoint_index": np.zeros(0, np.int64), "consensus_view_count": np.zeros(0, np.int64),
             "n_candidate": int(n_candidate), "n_verified": 0,
             "lr_px_median": float("nan")}
    if not point_parts:
        return empty
    points = np.concatenate(point_parts, axis=0)
    src_unit = np.concatenate(unit_parts, axis=0)
    src_view = np.concatenate(src_parts)
    resid = np.concatenate(resid_parts)
    depth = np.concatenate(depth_parts)
    kp_index = np.concatenate(kp_parts)
    verification = verify_candidates(points, src_unit, views, cfg)
    vis = verification["visibility_count"]
    accepted = np.flatnonzero(vis >= int(min_support))
    if accepted.size == 0:
        empty["n_verified"] = 0
        return empty
    mean_distance = verification["mean_distance"][accepted]
    # preference: more supporting views first, then lower mean patch distance
    order = np.lexsort((mean_distance, -vis[accepted].astype(np.float64)))
    accepted = accepted[order]
    support = verification["support"][accepted]
    ac_src = src_view[accepted]

    # --- geometric consensus: independent pairs must land in the same 3D neighbourhood.
    # With 12 views the multi-view check already supplies this; with 3 views (only 2
    # partners per view) it is the only geometric redundancy available, and it is what
    # keeps wide-baseline pairs from admitting isolated depth-ambiguous outliers.
    consensus = np.ones(accepted.size, dtype=np.int64)
    if accepted.size and int(cfg.consensus_min_distinct_views) > 1:
        from scipy.spatial import cKDTree

        tree = cKDTree(points[accepted])
        neighbours = tree.query_ball_point(points[accepted],
                                           r=float(cfg.consensus_radius_mm))
        for i, cell in enumerate(neighbours):
            consensus[i] = len(set(int(ac_src[j]) for j in cell if int(ac_src[j]) != int(ac_src[i]))
                               ) + 1
        keep_mask = consensus >= int(cfg.consensus_min_distinct_views)
        accepted = accepted[keep_mask]
        support = support[keep_mask]
        ac_src = ac_src[keep_mask]
        consensus = consensus[keep_mask]
        if accepted.size == 0:
            empty["n_verified"] = 0
            return empty

    # --- feature repeatability (left-right) check: the point must project onto a
    # detected corner of at least one other supporting view.  This rejects matches that
    # slide along a low-contrast ridge, which is the main failure mode of a single
    # wide-baseline pair.
    lr_px = np.full(accepted.size, np.nan)
    if accepted.size and float(cfg.lr_check_px) > 0.0:
        from scipy.spatial import cKDTree

        best = np.full(accepted.size, np.inf)
        for j, view in enumerate(views):
            rows = np.flatnonzero(support[:, j] & (ac_src != j))
            if rows.size == 0 or view.keypoints.shape[0] == 0:
                continue
            uv, _z, in_frame = view.camera.project(points[accepted[rows]])
            if not np.any(in_frame):
                continue
            tree2d = cKDTree(view.keypoints)
            dist, _idx = tree2d.query(uv[in_frame], k=1)
            target = rows[in_frame]
            np.minimum.at(best, target, np.asarray(dist, dtype=np.float64))
        lr_px = np.where(np.isfinite(best), best, np.nan)
        keep_mask = np.isfinite(best) & (best <= float(cfg.lr_check_px))
        accepted = accepted[keep_mask]
        support = support[keep_mask]
        ac_src = ac_src[keep_mask]
        consensus = consensus[keep_mask]
        lr_px = lr_px[keep_mask]
        if accepted.size == 0:
            empty["n_verified"] = 0
            return empty

    # --- geometric reprojection error (>=1 and <= max_reproject_views views)
    error_accum = np.zeros(accepted.size)
    error_count = np.zeros(accepted.size, dtype=np.int64)
    for j, view in enumerate(views):
        todo = np.flatnonzero((ac_src != j) & (error_count < int(cfg.max_reproject_views)))
        if todo.size == 0:
            continue
        todo = todo[support[todo, j]]
        if todo.size == 0:
            continue
        uv, _z, _in_frame = view.camera.project(points[accepted[todo]])
        offset = local_pixel_offset(view.gray, uv, src_unit[accepted[todo]], cfg)
        good = np.isfinite(offset)
        error_accum[todo[good]] += offset[good]
        error_count[todo[good]] += 1
    reprojection = np.where(error_count > 0, error_accum / np.maximum(error_count, 1), np.nan)

    # --- colors from the source-view keypoint
    kp_pixels = np.zeros((accepted.size, 2), dtype=np.float64)
    for i in range(accepted.size):
        kp_pixels[i] = views[int(ac_src[i])].keypoints[int(kp_index[accepted[i]])]
    colors = np.zeros((accepted.size, 3), dtype=np.float64)
    for j in np.unique(ac_src):
        rows = np.flatnonzero(ac_src == j)
        colors[rows] = sample_colors(views[int(j)].color, kp_pixels[rows])

    kept = voxel_dedupe(points[accepted], np.arange(accepted.size), float(cfg.voxel_size_mm),
                        int(cfg.max_points))
    return {
        "points": points[accepted][kept],
        "colors": colors[kept],
        "source_view_ids": np.asarray([int(view_ids[int(ac_src[i])]) for i in kept], dtype=np.int64),
        "reprojection_error": reprojection[kept],
        "visibility_count": vis[accepted][kept].astype(np.int64),
        "patch_residual": resid[accepted][kept],
        "depth_mm": depth[accepted][kept],
        "source_view_index": ac_src[kept].astype(np.int64),
        "keypoint_index": kp_index[accepted][kept].astype(np.int64),
        "consensus_view_count": consensus[kept].astype(np.int64),
        "n_candidate": int(n_candidate),
        "n_verified": int(accepted.size),
        "lr_px_median": float(np.nanmedian(lr_px)) if lr_px.size and np.any(np.isfinite(lr_px))
        else float("nan"),
    }


class Finalization:
    """Turns one matching pass into an :class:`InitializationResult` with its meta."""

    def __init__(self, candidate: dict[str, Any], scan_dir: Path, view_ids: Sequence[int],
                 cfg: SparseInitConfig, n_pairs: int, attempt: int):
        self.candidate = candidate
        self.scan_dir = scan_dir
        self.view_ids = [int(v) for v in view_ids]
        self.cfg = cfg
        self.n_pairs = int(n_pairs)
        self.attempt = int(attempt)

    def scan_number(self) -> int:
        name = self.scan_dir.name
        digits = "".join(ch for ch in name if ch.isdigit())
        return int(digits) if digits else 0

    def build(self) -> InitializationResult:
        meta = {
            "scan": int(self.scan_number()),
            "view_count": len(self.view_ids),
            "train_views": self.view_ids,
            "attempt": int(self.attempt),
            "n_pairs": int(self.n_pairs),
            "image_size_match": [int(v) for v in self.cfg.match_size],
            "image_size_render": [48, 36],
            "array_contract": ["points", "colors", "source_view_ids", "reprojection_error",
                               "visibility_count", "meta_json"],
            "extra_arrays": ["patch_residual", "depth_mm", "consensus_view_count"],
            "units": "points and depth_mm in millimetres (world / camera-frame z)",
            "reprojection_error_units": ("640x512 match-frame pixels (aspect 1.25); the 48x36 "
                                         "render frame trims 16 rows top/bottom, so these values "
                                         "are NOT 48x36 render pixels"),
            "patch_residual_definition": ("sqrt(2 - 2*NCC) of a zero-mean unit-norm 5x5 patch; "
                                          "0 = identical, 2 = anti-correlated"),
            "visibility_count_definition": ("training views (including the source view) whose "
                                            "patch distance is <= support_residual_max"),
            "pairs": "ordered view pairs (source -> partner), partners = smallest optical-axis angle",
            "gt_policy": ("initialization used training RGB images + known cameras only; "
                          "GT depth / STL / mask were never read on this path"),
            "thresholds": self.cfg.frozen_thresholds(),
        }
        cand = self.candidate
        return InitializationResult(
            scan=int(meta["scan"]),
            train_views=list(self.view_ids),
            points=np.asarray(cand["points"], dtype=np.float64).reshape(-1, 3),
            colors=np.asarray(cand["colors"], dtype=np.float64).reshape(-1, 3),
            source_view_ids=np.asarray(cand["source_view_ids"], dtype=np.int64),
            reprojection_error=np.asarray(cand["reprojection_error"], dtype=np.float64),
            visibility_count=np.asarray(cand["visibility_count"], dtype=np.int64),
            patch_residual=np.asarray(cand["patch_residual"], dtype=np.float64),
            depth_mm=np.asarray(cand["depth_mm"], dtype=np.float64),
            consensus_view_count=np.asarray(cand.get("consensus_view_count", np.zeros(len(cand["points"]))), dtype=np.int64),
            meta=meta,
        )


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def save_initialization(path: str | Path, result: InitializationResult,
                        extra_meta: dict[str, Any] | None = None) -> Path:
    """Write the ``.npz`` contract consumed by Phase 39+ (GT eval may run afterwards)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(result.meta)
    meta.update(extra_meta or {})
    meta.setdefault("n_points", int(len(result)))
    np.savez_compressed(
        path,
        points=np.asarray(result.points, dtype=np.float64).reshape(-1, 3),
        colors=np.asarray(result.colors, dtype=np.float64).reshape(-1, 3),
        source_view_ids=np.asarray(result.source_view_ids, dtype=np.int64),
        reprojection_error=np.asarray(result.reprojection_error, dtype=np.float64),
        visibility_count=np.asarray(result.visibility_count, dtype=np.int64),
        patch_residual=np.asarray(result.patch_residual, dtype=np.float64).reshape(-1),
        depth_mm=np.asarray(result.depth_mm, dtype=np.float64).reshape(-1),
        consensus_view_count=np.asarray(result.consensus_view_count, dtype=np.int64).reshape(-1),
        meta_json=np.array(json.dumps(meta, default=json_default)),
    )
    return path


def load_initialization(path: str | Path) -> dict[str, Any]:
    """Read a Phase-38 ``.npz`` (``meta_json`` decoded into ``meta``)."""
    with np.load(Path(path), allow_pickle=False) as handle:
        data = {key: handle[key] for key in handle.files}
    data["meta"] = json.loads(str(data["meta_json"])) if "meta_json" in data else {}
    return data


def json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)}")


# --------------------------------------------------------------------------- #
# EVALUATION ONLY - GT depth / GT cloud.  Called after the npz has been saved.
# Nothing in this section may feed back into thresholds, pruning or view selection.
# --------------------------------------------------------------------------- #
def gt_depth_point_cloud(scan_dir: str | Path, view_ids: Iterable[int], out_size: tuple[int, int],
                         camera_image_size: tuple[int, int] = CAMERA_IMAGE_SIZE,
                         ) -> np.ndarray:
    """EVALUATION ONLY: unproject official GT depth of the given views into world mm."""
    scan_dir = Path(scan_dir)
    width, height = int(out_size[0]), int(out_size[1])
    pixels = np.stack(np.meshgrid(np.arange(width, dtype=np.float64),
                                 np.arange(height, dtype=np.float64)), axis=-1).reshape(-1, 2)
    clouds = []
    for vid in [int(v) for v in view_ids]:
        cam = DtuCamera.from_file(scan_dir / "cameras" / f"{vid:08d}_cam.txt",
                                  camera_id=vid, image_size=tuple(camera_image_size))
        cam = cam.rescale(width, height)
        depth, valid = load_gt_depth(scan_dir / "depth" / f"depth_map_{vid:04d}.pfm",
                                     (width, height))
        depth_flat = np.asarray(depth, dtype=np.float64).reshape(-1)
        valid_flat = np.asarray(valid, dtype=bool).reshape(-1)
        if int(np.count_nonzero(valid_flat)) < 4:
            continue
        clouds.append(cam.depth_to_world(depth_flat[valid_flat], pixels[valid_flat]))
    if not clouds:
        return np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(clouds, axis=0)


def evaluate_initialization(points: np.ndarray, scan_dir: str | Path,
                            all_view_ids: Iterable[int],
                            out_size: tuple[int, int] = GT_CLOUD_SIZE,
                            camera_image_size: tuple[int, int] = CAMERA_IMAGE_SIZE,
                            gt_cloud: np.ndarray | None = None,
                            near_mm: float = 25.0) -> dict[str, Any]:
    """EVALUATION ONLY - nearest-neighbour agreement of the init cloud with GT.

    The reference cloud is the official GT depth of all available views, unprojected
    with the same cameras at the 48x36 render scale (plus an optional finer cross-check
    supplied by the caller).  Reported for the quality table only.
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cloud = np.asarray(gt_cloud, dtype=np.float64) if gt_cloud is not None else \
        gt_depth_point_cloud(scan_dir, all_view_ids, out_size,
                             camera_image_size=camera_image_size)
    metrics: dict[str, Any] = {
        "eval_only": True,
        "eval_only_gt_cloud_size": [int(out_size[0]), int(out_size[1])],
        "eval_only_n_gt_cloud": int(cloud.shape[0]),
        "eval_only_n_init_points": int(points.shape[0]),
        "eval_only_near_mm": float(near_mm),
    }
    if cloud.shape[0] == 0 or points.shape[0] == 0:
        metrics.update({"eval_only_median_nn_mm": float("nan"),
                        "eval_only_mean_nn_mm": float("nan"),
                        "eval_only_p90_nn_mm": float("nan"),
                        "eval_only_frac_init_near_gt": float("nan"),
                        "eval_only_frac_gt_near_init": float("nan")})
        return metrics
    init_to_gt, _ = cKDTree(cloud).query(points, k=1)
    gt_to_init, _ = cKDTree(points).query(cloud, k=1)
    metrics.update({
        "eval_only_median_nn_mm": float(np.median(init_to_gt)),
        "eval_only_mean_nn_mm": float(np.mean(init_to_gt)),
        "eval_only_p90_nn_mm": float(np.percentile(init_to_gt, 90)),
        "eval_only_frac_init_near_gt": float(np.mean(init_to_gt <= float(near_mm))),
        "eval_only_frac_gt_near_init": float(np.mean(gt_to_init <= float(near_mm))),
    })
    return metrics


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def initialization_figure(points: np.ndarray, colors: np.ndarray,
                          centers: np.ndarray, path: str | Path, title: str = "",
                          directions: np.ndarray | None = None) -> Path:
    """Two orthographic projections of the cloud plus the training camera positions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    colors = np.clip(np.asarray(colors, dtype=np.float64).reshape(-1, 3), 0.0, 1.0)
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
    azim = np.deg2rad(35.0)
    dirs = None if directions is None else np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    panels = [
        ("top view (world XY)",
         points[:, 0], points[:, 1], centers[:, 0], centers[:, 1], "X [mm]", "Y [mm]"),
        ("oblique view (azimuth 35 deg)",
         points[:, 0] * np.cos(azim) + points[:, 1] * np.sin(azim), points[:, 2],
         centers[:, 0] * np.cos(azim) + centers[:, 1] * np.sin(azim), centers[:, 2],
         "X cos(a) + Y sin(a) [mm]", "Z [mm]"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.8))
    arrow = 45.0
    for ax, (name, px, py, cx, cy, xlabel, ylabel) in zip(axes, panels):
        if px.size:
            ax.scatter(px, py, c=colors, s=7, marker=".", linewidths=0)
        ax.scatter(cx, cy, c="tab:blue", s=55, marker="^", edgecolors="k", linewidths=0.4,
                   label="train cameras", zorder=5)
        if dirs is not None:
            for i in range(centers.shape[0]):
                if name.startswith("top"):
                    dx, dy = dirs[i, 0], dirs[i, 1]
                else:
                    dx = dirs[i, 0] * np.cos(azim) + dirs[i, 1] * np.sin(azim)
                    dy = dirs[i, 2]
                ax.annotate("", xy=(cx[i] + arrow * dx, cy[i] + arrow * dy), xytext=(cx[i], cy[i]),
                            arrowprops=dict(arrowstyle="-|>", color="tab:blue", lw=1.0, alpha=0.85))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(name)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, lw=0.3, alpha=0.5)
    axes[0].scatter([], [], c="k", s=7, marker=".", label="initialized points")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    if title:
        fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
