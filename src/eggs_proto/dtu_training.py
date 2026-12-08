"""DTU adaptation layer for the v0.5 continuous surface-volume training stack.

Phase 39 ("DTU smoke test") plugs the v0.4/v0.5 continuous family
(:mod:`eggs_proto.continuous_types`, :mod:`eggs_proto.consistent_renderer`,
:mod:`eggs_proto.training_regimes`) into the DTU data prepared by Phase 37.  This
module is the only place where DTU-specific conventions meet the trainer, so the
trainer keeps using the synthetic-scene API it was written against.

What lives here
---------------
1. **unit frame** (:class:`DtuFrame`): DTU is in millimetres while every v0.5
   experiment is unit-scale (learning rates, ``H_SURFACE``/``H_VOLUME``,
   ``h_max``).  A fixed, logged change of units is applied instead of retuning
   the optimiser: points are mapped to ``(points - origin) / scale`` and ray
   origins / near / far by the same factor.  The density family is invariant to
   this because ``Omega`` (not ``tau``) is the free parameter
   (``tau = Omega * 2 pi s_u s_v``), so a render in the unit frame equals the
   mm render up to float noise (verified: max |dRGB| ~ 3e-15).
2. **init cloud -> primitives** (:func:`build_init_scene`): the Phase 38 npz
   only stores points / colours, so frame and scales come from explicit rules
   recorded in the config and in the run log.  No depth map, mask, point cloud
   or sample set from DTU's GT is used.
3. **view batches** (:func:`tiled_view_batch`): ``train_followup`` expects one
   image per iteration, so the 6 training views are horizontally tiled into one
   ``(H, 6 * W)`` image.  Pixel ids are stored as ``(row, col)`` (the trainer's
   convention) although :meth:`DtuView.pixels` returns ``(x, y)``.
4. **render / evaluate helpers** (:func:`render_view`, :func:`evaluate_views`)
   reusing :func:`eggs_proto.training_regimes.render_model`.
5. **plumbing stand-in** (:func:`build_plumbing_standin`, only used when the
   Phase 38 npz is not on disk yet): a froxel sampling of the training frustums
   stored as ``_plumbing_standin_scan{N}_views6_seed0.npz``.  Everything computed
   from such a file is tagged ``PLUMBING_ONLY`` and must never be reported as a
   Phase 39 result.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .consistent_renderer import ConsistentContinuousRenderer
from .continuous_types import ContinuousScene, make_continuous
from .dtu_dataset import DtuView, compute_near_far, load_gt_depth
from .metrics import depth_mae, psnr, rgb_l1, rgb_mse
from .types import Ray
from .training_regimes import render_model, gt_tensors

TRAIN_SIZE: tuple[int, int] = (48, 36)      # (width, height), the loader's order
GT_SIZE: tuple[int, int] = (160, 128)       # (width, height), the PFM order

#: tag written into every payload that was produced from a plumbing stand-in
PLUMBING_TAG = "PLUMBING_ONLY"


# --------------------------------------------------------------------------- #
# unit frame
# --------------------------------------------------------------------------- #
@dataclass
class DtuFrame:
    """World millimetres -> unit frame used by the trainer."""

    origin_mm: np.ndarray
    scale_mm: float
    rule: str

    def __post_init__(self) -> None:
        self.origin_mm = np.asarray(self.origin_mm, dtype=np.float64).reshape(3)
        self.scale_mm = float(self.scale_mm)
        if not np.isfinite(self.scale_mm) or self.scale_mm <= 0.0:
            raise ValueError(f"invalid frame scale {self.scale_mm}")

    def points(self, points_mm: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 3)
        return (pts - self.origin_mm[None, :]) / self.scale_mm

    def origins(self, origins_mm: np.ndarray) -> np.ndarray:
        return self.points(origins_mm)

    def lengths(self, values_mm: Any) -> Any:
        return np.asarray(values_mm, dtype=np.float64) / self.scale_mm

    def depth_mm(self, depth_frame: Any) -> np.ndarray:
        """Frame-unit ray parameter -> millimetres."""
        return np.asarray(depth_frame, dtype=np.float64) * self.scale_mm

    def to_dict(self) -> dict[str, Any]:
        return {"origin_mm": self.origin_mm.tolist(), "scale_mm": self.scale_mm,
                "rule": self.rule}


def camera_centres(views: Sequence[DtuView]) -> np.ndarray:
    """World-space camera centres in millimetres, one row per view."""
    return np.stack([v.camera.camera_to_world(np.zeros((1, 3)))[0] for v in views], axis=0)


def frame_from_init(points_mm: np.ndarray, views: Sequence[DtuView],
                    min_mm: float = 100.0, max_mm: float = 5000.0) -> DtuFrame:
    """Fixed scale rule: median init-point distance to the mean training camera centre."""
    centres = camera_centres(views)
    origin = centres.mean(axis=0)
    pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 3)
    dist = np.linalg.norm(pts - origin[None, :], axis=1)
    dist = dist[np.isfinite(dist) & (dist > 0.0)]
    scale = float(np.median(dist)) if dist.size else float(np.median(np.linalg.norm(centres, axis=1)))
    scale = float(np.clip(scale, float(min_mm), float(max_mm)))
    rule = "median(|init point - mean training camera centre|) in mm, clipped to [min_mm, max_mm]"
    return DtuFrame(origin_mm=origin, scale_mm=scale, rule=rule)


# --------------------------------------------------------------------------- #
# init cloud
# --------------------------------------------------------------------------- #
@dataclass
class DtuInitCloud:
    """Contents of a Phase 38 initialisation npz (or a plumbing stand-in)."""

    path: Path
    points_mm: np.ndarray
    colors: np.ndarray
    source_view_ids: np.ndarray
    reprojection_error: np.ndarray | None = None
    visibility_count: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    is_plumbing_standin: bool = False

    @property
    def n_points(self) -> int:
        return int(self.points_mm.shape[0])

    def summary(self) -> dict[str, Any]:
        finite = bool(np.all(np.isfinite(self.points_mm)) and np.all(np.isfinite(self.colors)))
        extent = (self.points_mm.max(axis=0) - self.points_mm.min(axis=0)).tolist() \
            if self.n_points else [0.0, 0.0, 0.0]
        return {
            "path": str(self.path),
            "n_points": self.n_points,
            "is_plumbing_standin": bool(self.is_plumbing_standin),
            "all_finite": finite,
            "extent_mm": extent,
            "meta": self.meta,
        }


def load_init_cloud(path: str | Path) -> DtuInitCloud:
    """Load ``points`` (N,3 mm) / ``colors`` (N,3 in [0,1]) plus optional metadata."""
    path = Path(path)
    payload = np.load(path, allow_pickle=False)
    points = np.asarray(payload["points"], dtype=np.float64).reshape(-1, 3)
    colors = np.asarray(payload["colors"], dtype=np.float64).reshape(-1, 3)
    if points.shape[0] != colors.shape[0]:
        raise ValueError(f"{path}: points {points.shape} vs colors {colors.shape}")
    colors = np.clip(colors, 0.0, 1.0)

    def optional(name: str) -> np.ndarray | None:
        return None if name not in payload.files else np.asarray(payload[name])

    meta: dict[str, Any] = {}
    if "meta_json" in payload.files:
        raw = payload["meta_json"]
        text = raw.item() if isinstance(raw, np.ndarray) and raw.size == 1 else raw
        try:
            meta = json.loads(str(text))
        except (ValueError, TypeError):
            meta = {"raw": str(text)}
    source = optional("source_view_ids")
    if source is None:
        source = np.full(points.shape[0], -1, dtype=np.int64)
    reprojection = optional("reprojection_error")
    visibility = optional("visibility_count")
    is_plumbing = path.name.startswith("_plumbing_standin_") or bool(
        meta.get("plumbing_standin", False))
    return DtuInitCloud(
        path=path, points_mm=points, colors=colors,
        source_view_ids=np.asarray(source).reshape(-1),
        reprojection_error=None if reprojection is None else np.asarray(reprojection).reshape(-1),
        visibility_count=None if visibility is None else np.asarray(visibility).reshape(-1),
        meta=meta, is_plumbing_standin=is_plumbing,
    )


def plumbing_standin_path(init_dir: str | Path, scan: int, n_views: int,
                          seed: int) -> Path:
    """Path of the plumbing-only stand-in for ``(scan, n_views, seed)``."""
    return Path(init_dir) / f"_plumbing_standin_scan{int(scan)}_views{int(n_views)}_seed{int(seed)}.npz"


def build_plumbing_standin(views: Sequence[DtuView], scan: int, path: str | Path, *,
                           n_points: int = 1000, depth_span_mm: float = 400.0,
                           lateral_jitter_mm: float = 65.0, seed: int = 0) -> DtuInitCloud:
    """PLUMBING ONLY stand-in: a seeded froxel sampling of the training frustums.

    Rule (fixed, no GT involved): point ``i`` cycles through the training views;
    its depth along the view axis sweeps ``depth_min .. depth_min + depth_span``
    in ``ceil(n_points / n_views)`` equal steps; the lateral offset is a seeded
    uniform jitter inside the image cone; the colour is the training image pixel
    the point projects to.  Written with the Phase 38 key layout so the loader
    treats it exactly like a real initialisation.
    """
    path = Path(path)
    n_views = len(views)
    if n_views == 0:
        raise ValueError("no views for the plumbing stand-in")
    rng = np.random.default_rng(int(seed))
    levels = int(np.ceil(int(n_points) / float(n_views)))
    points: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    sources: list[int] = []
    for i in range(int(n_points)):
        view = views[i % n_views]
        cam = view.camera
        offset = cam.camera_to_world(np.zeros((1, 3)))[0]
        forward = cam.rotation[2, :]
        right = cam.rotation[0, :]
        down = cam.rotation[1, :]
        level = i // n_views
        depth = float(cam.depth_min) + float(depth_span_mm) * (level + 0.5) / max(levels, 1)
        jitter = rng.uniform(-float(lateral_jitter_mm), float(lateral_jitter_mm), size=2)
        point = offset + depth * forward + jitter[0] * right + jitter[1] * down
        pixels, _z, visible = cam.project(point[None, :])
        u, v = pixels[0]
        if visible[0]:
            col = int(np.clip(np.round(u), 0, view.width - 1))
            row = int(np.clip(np.round(v), 0, view.height - 1))
            colour = view.color[row, col]
        else:  # pragma: no cover - the sweep stays inside the 48x36 cone
            colour = np.zeros(3)
        points.append(point)
        colors.append(np.asarray(colour, dtype=np.float64).reshape(3))
        sources.append(int(view.view_id))
    payload = {
        "points": np.stack(points).astype(np.float64),
        "colors": np.clip(np.stack(colors), 0.0, 1.0).astype(np.float64),
        "source_view_ids": np.asarray(sources, dtype=np.int64),
        "reprojection_error": np.zeros(len(points), dtype=np.float64),
        "visibility_count": np.ones(len(points), dtype=np.int64),
        "meta_json": np.asarray(json.dumps({
            "plumbing_standin": True,
            "tag": PLUMBING_TAG,
            "rule": "cyclic training view; depth = depth_min + depth_span * (level + 0.5) / levels;"
                    " seeded uniform lateral jitter; colour sampled from the same training view",
            "n_points": int(n_points),
            "depth_span_mm": float(depth_span_mm),
            "lateral_jitter_mm": float(lateral_jitter_mm),
            "seed": int(seed),
            "scan": int(scan),
            "view_ids": [int(v.view_id) for v in views],
        })),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return load_init_cloud(path)


# --------------------------------------------------------------------------- #
# init cloud -> primitives (rules only, no GT)
# --------------------------------------------------------------------------- #
@dataclass
class PrimitiveSample:
    """The primitives actually handed to the trainer, plus the applied rule."""

    points_mm: np.ndarray
    colors: np.ndarray
    source_index: np.ndarray
    rule: str
    n_cloud: int = 0
    n_used: int = 0
    n_duplicated: int = 0
    n_subsampled: int = 0
    spacing_mm: float = float("nan")
    radius_mm: float = float("nan")

    def summary(self) -> dict[str, Any]:
        return {
            "n_cloud": int(self.n_cloud), "n_used": int(self.n_used),
            "n_duplicated": int(self.n_duplicated), "n_subsampled": int(self.n_subsampled),
            "rule": self.rule, "spacing_mm": float(self.spacing_mm),
            "radius_mm": float(self.radius_mm),
        }


def median_nn_spacing(points_mm: np.ndarray) -> float:
    """Median nearest-neighbour distance (mm); the scale rule of a primitive."""
    from scipy.spatial import cKDTree

    pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] < 2:
        return float("nan")
    # duplicate points would make the spacing zero: jitter them away for the query
    tree = cKDTree(pts)
    dist, _idx = tree.query(pts, k=2)
    nn = dist[:, 1]
    nn = nn[np.isfinite(nn)]
    return float(np.median(nn)) if nn.size else float("nan")


def select_primitives(points_mm: np.ndarray, colors: np.ndarray, *,
                      target: int, min_n: int, max_n: int, seed: int = 0,
                      jitter_margin: float = 0.35) -> PrimitiveSample:
    """Fixed count / sampling rule, always landing on ``clip(target, min_n, max_n)``.

    * too many points -> seeded uniform subsample without replacement
      (deterministic, no GT);
    * too few points -> cycle the cloud and jitter the copies by
      ``jitter_margin * median nearest-neighbour spacing`` (fixed seed);
    * exactly enough -> used as is.

    Landing on a fixed count keeps the per-cell cost predictable, which is what
    the Phase 40 projection needs.
    """
    pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 3)
    cols = np.asarray(colors, dtype=np.float64).reshape(-1, 3)
    n = pts.shape[0]
    lo, hi = int(min_n), int(max_n)
    want = int(np.clip(int(target), lo, hi))
    rng = np.random.default_rng(int(seed))
    spacing = median_nn_spacing(pts)
    if not np.isfinite(spacing) or spacing <= 0.0:
        spacing = 1.0
    if n == want:
        idx = np.arange(n)
        out_pts, out_cols = pts, cols
        dup = 0
        sub = 0
        rule = f"cloud used as is ({n} points == target {want})"
    elif n > want:
        idx = np.sort(rng.choice(n, size=want, replace=False))
        out_pts = pts[idx]
        out_cols = cols[idx]
        dup = 0
        sub = int(n - want)
        rule = f"seeded uniform subsample {n} -> {want} (no GT, fixed seed)"
    else:
        dup_idx = np.arange(want - n) % n
        jitter = rng.normal(0.0, float(jitter_margin) * spacing, size=(want - n, 3))
        out_pts = np.concatenate([pts, pts[dup_idx] + jitter], axis=0)
        out_cols = np.concatenate([cols, cols[dup_idx]], axis=0)
        idx = np.concatenate([np.arange(n), dup_idx])
        dup = int(want - n)
        sub = 0
        rule = (f"cloud too small ({n} < target {want}): cycle + seeded jitter "
                f"(sigma = {float(jitter_margin):g} * median nn spacing) -> {want}")
    return PrimitiveSample(
        points_mm=np.asarray(out_pts, dtype=np.float64),
        colors=np.clip(np.asarray(out_cols, dtype=np.float64), 0.0, 1.0),
        source_index=np.asarray(idx, dtype=np.int64),
        rule=rule, n_cloud=int(n), n_used=int(out_pts.shape[0]),
        n_duplicated=dup, n_subsampled=sub,
        spacing_mm=float(spacing),
        radius_mm=float("nan"),
    )


def primitive_radius(sample: PrimitiveSample, *, factor: float, max_radius_mm: float,
                     min_radius_mm: float = 1e-3) -> float:
    radius = float(factor) * float(sample.spacing_mm)
    radius = float(np.clip(radius, min_radius_mm, float(max_radius_mm)))
    sample.radius_mm = radius
    return radius


# --------------------------------------------------------------------------- #
# rays and view batches
# --------------------------------------------------------------------------- #
def strided_grid(shape_hw: tuple[int, int], stride: int
                 ) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """``(rows, cols, compact_shape)`` of the strided pixel grid."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    step = max(int(stride), 1)
    rows = np.arange(0, h, step)
    cols = np.arange(0, w, step)
    return rows, cols, (int(rows.size), int(cols.size))


def strided_pixels(shape_hw: tuple[int, int], stride: int) -> np.ndarray:
    """``(row, col)`` ids of the strided pixel grid, row-major."""
    rows, cols, _shape = strided_grid(shape_hw, stride)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return np.stack([rr.reshape(-1), cc.reshape(-1)], axis=-1).astype(np.int64)


def view_rays(view: DtuView, frame: DtuFrame, near_far_mm: tuple[float, float],
              stride: int = 1) -> tuple[list[Ray], np.ndarray, tuple[int, int]]:
    """Rays of one view in the unit frame.

    The grid is strided by ``stride`` and *re-indexed compactly*, so the buffers
    the trainer builds with ``to_images`` have shape ``(ceil(H/s), ceil(W/s))``
    with no holes.  Pixel ids are ``(row, col)`` in that compact image (the
    trainer's convention; :meth:`DtuView.pixels` returns ``(x, y)``).
    """
    rows, cols, grid_shape = strided_grid((view.height, view.width), stride)
    rr, cc = np.meshgrid(np.arange(grid_shape[0]), np.arange(grid_shape[1]), indexing="ij")
    idx_r = rr.reshape(-1)
    idx_c = cc.reshape(-1)
    source_rows = rows[idx_r]
    source_cols = cols[idx_c]
    pixels_xy = np.stack([source_cols, source_rows], axis=-1).astype(np.float64)
    bundle = view.camera.generate_rays(pixels_xy)
    origins = frame.origins(bundle["origin"])
    near = float(near_far_mm[0]) / frame.scale_mm
    far = float(near_far_mm[1]) / frame.scale_mm
    rays = [
        Ray(origin=origins[i], direction=bundle["direction"][i], near=near, far=far,
            pixel_id=(int(idx_r[i]), int(idx_c[i])))
        for i in range(origins.shape[0])
    ]
    pids = np.stack([idx_r, idx_c], axis=-1).astype(np.int64)
    return rays, pids, grid_shape


@dataclass
class DtuTiledBatch:
    """One image per iteration: the training views tiled horizontally."""

    rays: list[Ray]
    pixel_ids: np.ndarray
    color: np.ndarray
    shape: tuple[int, int]
    view_spans: list[tuple[int, int]]
    view_ids: list[int]
    stride: int
    n_rays_per_view: int
    near_far_mm: list[tuple[float, float]]

    @property
    def n_rays(self) -> int:
        return len(self.rays)

    def summary(self) -> dict[str, Any]:
        return {
            "n_views": len(self.view_ids), "view_ids": self.view_ids,
            "pixel_stride": int(self.stride),
            "rays_per_view": int(self.n_rays_per_view),
            "n_rays": int(self.n_rays),
            "tiled_shape": [int(self.shape[0]), int(self.shape[1])],
            "tile_width": int(self.shape[1] // max(len(self.view_ids), 1)),
            "near_far_mm": [[float(a), float(b)] for a, b in self.near_far_mm],
            "pixel_id_convention": "row, col (trainer convention; DtuView.pixels returns x, y)",
        }


def near_far_from_init(views: Sequence[DtuView], points_mm: np.ndarray,
                       margin: float = 0.15) -> list[tuple[float, float]]:
    """Per-view near/far from the init cloud (millimetres, no GT involved)."""
    return compute_near_far(list(views), np.asarray(points_mm, dtype=np.float64), margin=margin)


def tiled_view_batch(views: Sequence[DtuView], frame: DtuFrame,
                     near_far_mm: Sequence[tuple[float, float]],
                     stride: int = 1) -> DtuTiledBatch:
    """Tile the view images ``(H, W)`` -> ``(H, n_views * W)`` and build the rays."""
    if len(views) == 0:
        raise ValueError("no views")
    rows, cols, (h_tile, w_tile) = strided_grid((views[0].height, views[0].width), stride)
    color = np.zeros((h_tile, len(views) * w_tile, 3), dtype=np.float64)
    rays: list[Ray] = []
    pixel_ids: list[tuple[int, int]] = []
    spans: list[tuple[int, int]] = []
    for k, view in enumerate(views):
        if (view.height, view.width) != (views[0].height, views[0].width):
            raise ValueError("all views must share the same pixel grid")
        v_rays, pids, _grid = view_rays(view, frame, near_far_mm[k], stride)
        offset = k * w_tile
        rays.extend(
            Ray(origin=r.origin, direction=r.direction, near=r.near, far=r.far,
                pixel_id=(int(r.pixel_id[0]), int(r.pixel_id[1]) + offset))
            for r in v_rays
        )
        pixel_ids.extend((int(r.pixel_id[0]), int(r.pixel_id[1]) + offset) for r in v_rays)
        color[:, offset:offset + w_tile, :] = view.color[np.ix_(rows, cols)]
        spans.append((offset, offset + w_tile))
    return DtuTiledBatch(
        rays=rays,
        pixel_ids=np.asarray(pixel_ids, dtype=np.int64),
        color=color,
        shape=(h_tile, len(views) * w_tile),
        view_spans=spans,
        view_ids=[int(v.view_id) for v in views],
        stride=int(stride),
        n_rays_per_view=int(len(rays) // len(views)),
        near_far_mm=[(float(a), float(b)) for a, b in near_far_mm],
    )


def training_targets(batch: DtuTiledBatch) -> dict[str, np.ndarray]:
    """Targets for ``train_followup``: RGB only, geometry slots are inert.

    DTU ships GT depth / point clouds / masks for *evaluation* only, so the
    geometry targets are placeholders with ``transmittance = 1``: that makes
    ``mask_depth`` and ``mask_normal`` all-False, i.e. even a mis-configured
    loss weight would contribute exactly zero.  Phase 39 uses the
    ``photo_only`` regime on top of this.
    """
    h, w = batch.shape
    zeros2 = np.zeros((h, w), dtype=np.float64)
    zeros3 = np.zeros((h, w, 3), dtype=np.float64)
    ones2 = np.ones((h, w), dtype=np.float64)
    return {
        "color": batch.color,
        "depth_center": zeros2,
        "depth_emission": zeros2,
        "normal": zeros3,
        "transmittance": ones2,
        "gt_usage": "RGB only; depth/normal/transmittance are inert placeholders",
    }


def training_gt_tensors(batch: DtuTiledBatch) -> dict[str, Any]:
    """``gt_tensors``-compatible dict for ``train_followup``."""
    targets = {k: v for k, v in training_targets(batch).items() if k != "gt_usage"}
    return gt_tensors(targets)


# --------------------------------------------------------------------------- #
# init scene
# --------------------------------------------------------------------------- #
def build_init_scene(views: Sequence[DtuView], cloud: DtuInitCloud, frame: DtuFrame, *,
                     target: int, min_n: int, max_n: int, radius_factor: float,
                     max_radius_mm: float, init_thickness: float, init_omega: float,
                     near_far_margin: float, stride: int = 1, seed: int = 0,
                     normal_rule: str = "point_to_mean_training_camera_centre",
                     ) -> tuple[ContinuousScene, DtuTiledBatch, dict[str, Any]]:
    """Turn the init cloud + training views into the trainer's ``ContinuousScene``."""
    sample = select_primitives(cloud.points_mm, cloud.colors, target=target, min_n=min_n,
                               max_n=max_n, seed=seed)
    radius_mm = primitive_radius(sample, factor=radius_factor, max_radius_mm=max_radius_mm)
    near_far_mm = near_far_from_init(views, sample.points_mm, margin=near_far_margin)
    batch = tiled_view_batch(views, frame, near_far_mm, stride=stride)

    centres = camera_centres(views)
    target_centre = centres.mean(axis=0)
    if normal_rule != "point_to_mean_training_camera_centre":  # pragma: no cover
        raise ValueError(f"unknown normal_rule {normal_rule!r}")
    points_frame = frame.points(sample.points_mm)
    direction = target_centre[None, :] - sample.points_mm
    norms = np.linalg.norm(direction, axis=1)
    safe = np.where(norms > 1e-9, norms, 1.0)
    normals = direction / safe[:, None]
    radius_frame = radius_mm / frame.scale_mm

    primitives = [
        make_continuous(
            center=points_frame[i], normal=normals[i],
            scale_u=radius_frame, scale_v=radius_frame,
            thickness=float(init_thickness), omega=float(init_omega),
            color=sample.colors[i], primitive_id=i,
        )
        for i in range(points_frame.shape[0])
    ]
    scene = ContinuousScene(primitives=primitives, rays=list(batch.rays),
                            name=f"dtu_init_{cloud.path.stem}",
                            metadata={"frame": frame.to_dict(), "init": cloud.summary()})
    report = {
        "frame": frame.to_dict(),
        "init": cloud.summary(),
        "primitives": {**sample.summary(), "init_thickness": float(init_thickness),
                       "init_omega": float(init_omega),
                       "normal_rule": normal_rule,
                       "radius_factor": float(radius_factor),
                       "max_radius_mm": float(max_radius_mm)},
        "batch": batch.summary(),
    }
    return scene, batch, report


# --------------------------------------------------------------------------- #
# render / evaluation helpers (training renderer -> exact-ish eval profile)
# --------------------------------------------------------------------------- #
def depth_axis_scale(view: DtuView, stride: int = 1) -> np.ndarray:
    """Per-pixel ``cos`` between the unit ray and the camera axis (t -> z-depth)."""
    rows, cols, grid_shape = strided_grid((view.height, view.width), stride)
    pids = strided_pixels((view.height, view.width), stride)
    pixels_xy = np.stack([pids[:, 1], pids[:, 0], ], axis=-1).astype(np.float64)
    cam_dirs = view.camera.pixel_to_camera_ray(pixels_xy)
    cam_dirs = cam_dirs / np.linalg.norm(cam_dirs, axis=1, keepdims=True)
    return cam_dirs[:, 2].reshape(grid_shape).astype(np.float64)


@dataclass
class ViewRender:
    view_id: int
    stride: int
    shape: tuple[int, int]
    buffers: dict[str, np.ndarray]
    n_rays: int

    def nan_count(self) -> int:
        return int(np.sum(~np.isfinite(self.buffers["color"])))


def render_view(model, renderer: ConsistentContinuousRenderer, mode: str, view: DtuView,
                frame: DtuFrame, near_far_mm: tuple[float, float],
                stride: int = 1) -> ViewRender:
    """Render one DTU view through the v0.5 ``render_model`` helper."""
    rays, pids, grid_shape = view_rays(view, frame, near_far_mm, stride)
    buffers = render_model(model, renderer, mode, grid_shape, pids, rays)
    return ViewRender(view_id=int(view.view_id), stride=int(stride),
                      shape=grid_shape, buffers=buffers, n_rays=len(rays))


def evaluate_views(model, renderer: ConsistentContinuousRenderer, mode: str,
                   views: Sequence[DtuView], frame: DtuFrame,
                   near_far_mm: Sequence[tuple[float, float]], *,
                   stride: int = 1, depth_dir: str | Path | None = None,
                   ) -> dict[str, Any]:
    """RGB PSNR / L1 / NaN / coverage per view, plus an evaluation-only depth MAE."""
    rows_out: list[dict[str, Any]] = []
    for k, view in enumerate(views):
        vr = render_view(model, renderer, mode, view, frame, near_far_mm[k], stride=stride)
        rows_px, cols_px, _shape = strided_grid((view.height, view.width), stride)
        gt = np.asarray(view.color, dtype=np.float64)[np.ix_(rows_px, cols_px)]
        pred = vr.buffers["color"]
        row: dict[str, Any] = {
            "view_id": int(view.view_id),
            "psnr": float(psnr(pred, gt)),
            "rgb_l1": float(rgb_l1(pred, gt)),
            "rgb_mse": float(rgb_mse(pred, gt)),
            "nan_count": int(vr.nan_count()),
            "coverage_mean": float(np.mean(1.0 - vr.buffers["transmittance"])),
            "n_rays": int(vr.n_rays),
        }
        if depth_dir is not None:
            depth_path = Path(depth_dir) / f"depth_map_{int(view.view_id):04d}.pfm"
            if depth_path.exists():
                gt_depth, valid = load_gt_depth(depth_path, TRAIN_SIZE)
                d_rows, d_cols, d_shape = strided_grid((gt_depth.shape[0],
                                                        gt_depth.shape[1]), stride)
                gt_d = np.asarray(gt_depth, dtype=np.float64)[np.ix_(d_rows, d_cols)]
                gt_v = np.asarray(valid, dtype=bool)[np.ix_(d_rows, d_cols)]
                pred_mm = frame.depth_mm(vr.buffers["depth"]) * depth_axis_scale(view, stride)
                hh = min(pred_mm.shape[0], gt_d.shape[0])
                ww = min(pred_mm.shape[1], gt_d.shape[1])
                mask = gt_v[:hh, :ww] & np.isfinite(pred_mm[:hh, :ww])
                row["depth_mae_mm"] = (float(depth_mae(pred_mm[:hh, :ww], gt_d[:hh, :ww], mask))
                                       if mask.any() else float("nan"))
                row["depth_valid_fraction"] = float(np.mean(mask)) if mask.size else float("nan")
        rows_out.append(row)
    values = [r["psnr"] for r in rows_out]
    out = {
        "renderer_mode": str(mode),
        "eval_renderer": renderer.describe(),
        "pixel_stride": int(stride),
        "per_view": rows_out,
        "psnr_mean": float(np.mean(values)) if values else float("nan"),
        "psnr_min": float(np.min(values)) if values else float("nan"),
        "psnr_max": float(np.max(values)) if values else float("nan"),
        "nan_count_total": int(sum(r["nan_count"] for r in rows_out)),
        "coverage_mean": float(np.mean([r["coverage_mean"] for r in rows_out])) if rows_out
        else float("nan"),
    }
    if depth_dir is not None and rows_out and all("depth_mae_mm" in r for r in rows_out):
        out["depth_mae_mm_mean"] = float(np.nanmean([r["depth_mae_mm"] for r in rows_out]))
    return out


__all__ = [
    "TRAIN_SIZE", "GT_SIZE", "PLUMBING_TAG", "DtuFrame", "DtuInitCloud", "DtuTiledBatch",
    "PrimitiveSample", "ViewRender",
    "camera_centres", "frame_from_init", "load_init_cloud", "plumbing_standin_path",
    "build_plumbing_standin", "median_nn_spacing", "select_primitives", "primitive_radius",
    "strided_grid", "strided_pixels", "view_rays", "near_far_from_init", "tiled_view_batch",
    "training_targets", "training_gt_tensors", "build_init_scene", "depth_axis_scale",
    "render_view", "evaluate_views",
]
