"""Phase 41 - DTU geometry + appearance metrics (pure numeric, no training).

All functions here are evaluation-only, deterministic given a seed and pure:
they take arrays (plus optional camera / mask assets) and return plain dicts or
arrays.  Nothing in this module loads a trained model and nothing here is used
for training.

Metric definitions (the ones the phase 41 manual asks for):

geometry (prediction point cloud vs the official DTU STL cloud)
    * ``chamfer``                 symmetric Chamfer distance, mm.
    * ``precision_recall_fscore`` KNVG / MVSNet definition:
                                  precision(t) = fraction of *predicted* points whose
                                  nearest GT point is closer than t mm,
                                  recall(t)    = fraction of *GT* points whose nearest
                                  predicted point is closer than t mm,
                                  F(t) = 2PR/(P+R).
    * ``normal_error``            angular error (deg) after nearest-neighbour matching,
                                  orientation-invariant (|cos|), plus accuracy under
                                  ``normal_error_threshold_degrees = 10``.
    * ``coverage``                fraction of GT points that have a predicted point
                                  within ``radius_mm``.
    * ``apply_obs_mask``          official DTU observability voxel mask (``ObsMask``,
                                  ``BB``, ``Res``, ``Margin`` from the .mat file).

appearance (held-out test views, images in float64 [0, 1])
    * ``psnr``                    masked / unmasked (mask=None is unmasked).
    * ``ssim``                    gaussian window (default 11x11, sigma 1.5), masked
                                  local statistics; ``ssim(a, a) == 1.0``.
    * ``lpips``                   NOT AVAILABLE in this CPU environment and it
                                  *raises* ``NotImplementedError`` instead of
                                  returning a fabricated number.

depth (evaluation-side GT depth)
    * ``depth_z_buffer``          project the GT point cloud into a camera and keep
                                  the minimum z per pixel -> evaluation depth.
    * ``depth_metrics``           MAE / AbsRel / RMSE / valid fraction / delta<1.25.

masked appearance mask definition (no per-pixel foreground mask is shipped by
DTU in the archives available here):

    mask = (GT depth valid) AND (GT point-cloud z-buffer coverage)

evaluated at the evaluation resolution, computed only on the evaluation side and
identical for every method compared (see ``EVALUATION_MASK_DEFINITION``).

Sampling rule used whenever two point clouds are matched
    Both clouds are randomly subsampled (without replacement, fixed seed) to
    ``max_points`` (default 200000) *before* the kd-tree queries, so the cost of
    every nearest-neighbour metric is bounded; the actual point counts are
    recorded in the returned payloads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import binary_dilation, convolve1d
from scipy.spatial import cKDTree

from .dtu_camera import DtuCamera

# --------------------------------------------------------------------------- #
# constants used by the phase 41 protocol (also recorded in the output JSON)
# --------------------------------------------------------------------------- #
DEFAULT_MAX_POINTS = 200_000
DEFAULT_THRESHOLDS_MM = (1.0, 2.0, 5.0)
DEFAULT_RADIUS_MM = 1.0
NORMAL_ERROR_THRESHOLD_DEGREES = 10.0
normal_error_threshold_degrees = NORMAL_ERROR_THRESHOLD_DEGREES  # public alias (phase 41 protocol)
NORMAL_MAX_MATCH_DISTANCE_MM = 0.5
NORMAL_MIN_PAIR_FRACTION = 0.05
NORMAL_DEFINITION = (
    "Normal error: orientation-invariant angle arccos(|cos(n_pred, n_gt)|) in degrees, evaluated "
    "on nearest-neighbour pairs (each prediction point is paired with its nearest GT point). "
    "Only pairs whose nearest-neighbour distance is <= max_match_distance_mm are counted "
    "(distance gate); excluded pairs are reported as frac_pairs_excluded and, when fewer than "
    "min_pair_fraction of the GT points survive the gate, insufficient_pairs is True and the "
    "angles are returned as NaN instead of a plausible-looking number. "
    "The angle uses |cos| because the official DTU STL normals and learned normals have no shared "
    "orientation convention; the oriented angle is reported separately. "
    "Known-answer checks on exact normals (synthetic sphere, two independent 200k samples) give "
    "~0.17 deg median under a 0.5 mm gate. The official DTU STL normal field itself is a per-point "
    "estimate with a measured ~22.8 deg neighbour-to-neighbour dispersion at 0.5-3 mm spacing, so "
    "on that asset the gated metric has a noise floor of the same order; the gate removes "
    "cross-gap / different-surface pairings, it cannot remove the asset's normal noise."
)
SSIM_WINDOW = 11
SSIM_SIGMA = 1.5
SSIM_C1 = (0.01 * 1.0) ** 2
SSIM_C2 = (0.03 * 1.0) ** 2

EVALUATION_MASK_DEFINITION = (
    "(GT depth valid) AND (GT point-cloud z-buffer coverage), evaluated at the evaluation "
    "resolution; computed on the evaluation side only and identical for every method. "
    "The archives available here ship no official per-pixel DTU foreground mask."
)
VOXEL_RULE = (
    "voxel key = floor(coord / voxel_mm); one representative per voxel = mean of the member "
    "points (normals averaged then re-normalised); the SAME rule is applied to prediction and "
    "GT clouds; no random sampling is involved."
)
LPIPS_UNAVAILABLE = "lpips unavailable in this CPU environment"
OBS_MASK_DEFINITION = (
    "official DTU 3D observability mask (SampleSet/MVS Data/ObsMask/ObsMask{scan}_10.mat): "
    "voxel index = floor((p - BB[0]) / Res); point kept when the voxel is inside the array and "
    "ObsMask[voxel] > 0. ObsMask already contains the 10 mm margin declared by the file's "
    "Margin field, so margin_mm=10 (default) means no extra dilation; any margin beyond the "
    "file's own Margin is applied as cube dilation of ceil((margin_mm - file_Margin) / Res) voxels."
)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _as_points(points: np.ndarray, name: str = "points") -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 3)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"{name}: expected (N, 3), got {pts.shape}")
    return np.ascontiguousarray(pts)


def _as_normals(normals: np.ndarray | None, n: int, name: str = "normals") -> np.ndarray | None:
    if normals is None:
        return None
    out = np.asarray(normals, dtype=np.float64)
    if out.ndim == 1:
        out = out.reshape(-1, 3)
    if out.shape != (n, 3):
        raise ValueError(f"{name}: expected {(n, 3)}, got {out.shape}")
    return out


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norm > 1e-12, norm, 1.0)


def _finite_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


# --------------------------------------------------------------------------- #
# PLY point cloud reading (positions + normals)
# --------------------------------------------------------------------------- #
_PLY_PROPERTY_TYPES = {
    "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
    "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}


def read_ply_points_normals(
    path: str | Path,
    max_points: int | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Read positions *and* normals from a binary/ascii PLY (DTU ``stlXXX_total.ply``).

    The header parsing follows ``eggs_proto.dtu_manifest.read_ply_xyz`` (element
    vertex, property list -> structured dtype, binary little-endian body after
    ``end_header``).  DTU STL clouds carry ``x y z nx ny nz`` plus ``uchar`` RGB;
    RGB is ignored here.

    Returns ``(points (N, 3) float64, normals (N, 3) float64)``.  If the PLY has no
    normal properties the normals array is all zeros (callers must then skip the
    normal metric).  ``max_points`` subsamples the vertices *before* any float64
    copy, which keeps a 5.17 M point cloud cheap.
    """
    path = Path(path)
    data = path.read_bytes()
    header_end = data.index(b"end_header")
    first_newline = data.index(b"\n", header_end) + 1
    header = data[:first_newline].decode("ascii", "replace").splitlines()

    n_vertices: int | None = None
    dtype_fields: list[tuple[str, str]] = []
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
            ptype = _PLY_PROPERTY_TYPES[parts[1]]
            dtype_fields.append((parts[2], ptype))
    if n_vertices is None:
        raise ValueError(f"{path}: no vertex element")

    rng = np.random.default_rng(int(seed))
    if max_points is not None and n_vertices > int(max_points):
        indices = np.sort(rng.choice(n_vertices, size=int(max_points), replace=False))
    else:
        indices = None

    names = [name for name, _ in dtype_fields]
    has_normals = all(k in names for k in ("nx", "ny", "nz"))
    has_xyz = all(k in names for k in ("x", "y", "z"))
    if not has_xyz:
        raise ValueError(f"{path}: properties {names} do not contain x/y/z")

    if ascii_format:
        tokens = data[first_newline:].split()
        width = len(dtype_fields)
        raw = np.array([float(t) for t in tokens[: n_vertices * width]],
                       dtype=np.float64).reshape(n_vertices, width)
        col = {name: raw[:, i] for i, name in enumerate(names)}
        if indices is not None:
            col = {name: value[indices] for name, value in col.items()}
        points = np.stack([col["x"], col["y"], col["z"]], axis=-1)
        normals = (np.stack([col["nx"], col["ny"], col["nz"]], axis=-1)
                   if has_normals else np.zeros_like(points))
        return points, normals

    dtype = np.dtype(dtype_fields)
    nbytes = n_vertices * dtype.itemsize
    body = data[first_newline:first_newline + nbytes]
    arr = np.frombuffer(body, dtype=dtype)
    if indices is not None:
        arr = arr[indices]
    points = np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(np.float64)
    normals = (np.stack([arr["nx"], arr["ny"], arr["nz"]], axis=-1).astype(np.float64)
               if has_normals else np.zeros_like(points))
    return points, normals


# --------------------------------------------------------------------------- #
# sampling / downsampling
# --------------------------------------------------------------------------- #
def sample_points(
    points: np.ndarray,
    max_points: int | None = DEFAULT_MAX_POINTS,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Random subsample (without replacement) to ``max_points``; returns (points, indices).

    If ``points`` has at most ``max_points`` rows the full set is returned with
    ``indices = arange(n)``.  Indices are sorted so the selection is deterministic
    and reproducible.
    """
    pts = _as_points(points)
    n = pts.shape[0]
    if max_points is None or n <= int(max_points):
        return pts, np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    indices = np.sort(rng.choice(n, size=int(max_points), replace=False))
    return pts[indices], indices.astype(np.int64)


def voxel_downsample(
    points: np.ndarray,
    voxel_mm: float,
    normals: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Voxel-grid deduplication: one representative point per voxel cell.

    Rule (recorded in the result JSON as ``voxel_rule`` and applied identically to
    prediction and GT clouds): ``voxel key = floor(coord / voxel_mm)``; the
    representative is the *mean* of the member points; normals are averaged and
    re-normalised.  Deterministic, no RNG.

    Returns ``points`` or ``(points, normals)`` when ``normals`` is given.
    """
    pts = _as_points(points)
    voxel_mm = float(voxel_mm)
    if not math.isfinite(voxel_mm) or voxel_mm <= 0.0:
        raise ValueError(f"voxel_mm must be positive, got {voxel_mm}")
    nrm = _as_normals(normals, pts.shape[0])
    if pts.shape[0] == 0:
        return (pts.copy(), np.zeros((0, 3))) if nrm is not None else pts.copy()

    keys = np.floor(pts / voxel_mm).astype(np.int64)
    origin = keys.min(axis=0)
    span = (keys.max(axis=0) - origin + 1).astype(np.float64)
    total = float(span[0]) * float(span[1]) * float(span[2])
    if total < 9.0e18:  # cheap single-integer key path (normal case)
        shift = keys - origin
        flat = (shift[:, 0] * np.int64(span[1]) + shift[:, 1]) * np.int64(span[2]) + shift[:, 2]
        uniq, inverse = np.unique(flat, return_inverse=True)
        size = uniq.size
        count = np.bincount(inverse, minlength=size).astype(np.float64)
        reps = np.stack(
            [np.bincount(inverse, weights=pts[:, c], minlength=size) / count for c in range(3)],
            axis=-1,
        )
    else:  # pragma: no cover - only for pathological coordinate ranges
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        size = uniq.shape[0]
        count = np.bincount(inverse, minlength=size).astype(np.float64)
        reps = np.stack(
            [np.bincount(inverse, weights=pts[:, c], minlength=size) / count for c in range(3)],
            axis=-1,
        )
    if nrm is None:
        return reps
    nrep = np.stack(
        [np.bincount(inverse, weights=nrm[:, c], minlength=size) / count for c in range(3)],
        axis=-1,
    )
    nrep = _normalize_rows(nrep)
    return reps, nrep


# --------------------------------------------------------------------------- #
# nearest-neighbour matching
# --------------------------------------------------------------------------- #
@dataclass
class MatchedClouds:
    """Two clouds subsampled to a common budget plus their bidirectional distances."""

    pred: np.ndarray
    gt: np.ndarray
    pred_to_gt: np.ndarray
    gt_to_pred: np.ndarray
    pred_tree: cKDTree
    gt_tree: cKDTree
    pred_indices: np.ndarray
    gt_indices: np.ndarray
    pred_neighbor: np.ndarray
    gt_neighbor: np.ndarray
    n_pred_raw: int
    n_gt_raw: int
    sampling: dict[str, Any] = field(default_factory=dict)


def match_clouds(
    pred: np.ndarray,
    gt: np.ndarray,
    max_points: int | None = DEFAULT_MAX_POINTS,
    seed: int = 0,
) -> MatchedClouds:
    """Subsample both clouds to ``max_points`` and compute both nearest-neighbour distances.

    The two directions are *not* symmetric: ``pred_to_gt`` (used for precision and
    Chamfer prediction->GT) and ``gt_to_pred`` (used for recall and GT->prediction).
    Both kd-trees are kept in the result so per-point queries (coverage, normals)
    can reuse them.
    """
    pred_pts = _as_points(pred, "pred")
    gt_pts = _as_points(gt, "gt")
    n_pred_raw, n_gt_raw = int(pred_pts.shape[0]), int(gt_pts.shape[0])
    pred_pts, p_idx = sample_points(pred_pts, max_points, seed)
    gt_pts, g_idx = sample_points(gt_pts, max_points, seed + 1)
    if pred_pts.shape[0] == 0 or gt_pts.shape[0] == 0:
        raise ValueError("cannot match empty point clouds")
    gt_tree = cKDTree(gt_pts)
    pred_tree = cKDTree(pred_pts)
    pred_to_gt, pred_neighbor = gt_tree.query(pred_pts, k=1)
    gt_to_pred, gt_neighbor = pred_tree.query(gt_pts, k=1)
    sampling = {
        "rule": "random subsample without replacement, sorted indices, fixed seed, before kd-tree queries",
        "max_points": int(max_points) if max_points is not None else None,
        "seed": int(seed),
        "n_pred_raw": n_pred_raw,
        "n_gt_raw": n_gt_raw,
        "n_pred_sampled": int(pred_pts.shape[0]),
        "n_gt_sampled": int(gt_pts.shape[0]),
    }
    return MatchedClouds(
        pred=pred_pts, gt=gt_pts,
        pred_to_gt=np.asarray(pred_to_gt, dtype=np.float64),
        gt_to_pred=np.asarray(gt_to_pred, dtype=np.float64),
        pred_tree=pred_tree, gt_tree=gt_tree,
        pred_indices=p_idx, gt_indices=g_idx,
        pred_neighbor=np.asarray(pred_neighbor, dtype=np.int64),
        gt_neighbor=np.asarray(gt_neighbor, dtype=np.int64),
        n_pred_raw=n_pred_raw, n_gt_raw=n_gt_raw,
        sampling=sampling,
    )


def _ensure_matched(
    pred: np.ndarray | None,
    gt: np.ndarray | None,
    matched: MatchedClouds | None,
    max_points: int | None,
    seed: int,
) -> MatchedClouds:
    if matched is not None:
        return matched
    if pred is None or gt is None:
        raise ValueError("either pass (pred, gt) or a precomputed MatchedClouds")
    return match_clouds(pred, gt, max_points=max_points, seed=seed)


def _threshold_key(threshold: float) -> str:
    return f"{float(threshold):g}mm"


# --------------------------------------------------------------------------- #
# geometry metrics
# --------------------------------------------------------------------------- #
def chamfer(
    pred: np.ndarray | None = None,
    gt: np.ndarray | None = None,
    *,
    max_points: int | None = DEFAULT_MAX_POINTS,
    seed: int = 0,
    matched: MatchedClouds | None = None,
) -> dict[str, Any]:
    """Symmetric Chamfer distance in mm (mean / median / p90), plus directional values.

    ``chamfer_mean_mm`` is the classic symmetric Chamfer distance,
    ``0.5 * (mean(pred->GT) + mean(GT->pred))``.  ``chamfer_median_mm`` and
    ``chamfer_p90_mm`` are quantiles of the *pooled* bidirectional distance set
    (both directions have the same number of samples after common subsampling).
    """
    m = _ensure_matched(pred, gt, matched, max_points, seed)
    pooled = np.concatenate([m.pred_to_gt, m.gt_to_pred])
    return {
        "chamfer_mean_mm": float(0.5 * (m.pred_to_gt.mean() + m.gt_to_pred.mean())),
        "chamfer_median_mm": float(np.median(pooled)),
        "chamfer_p90_mm": float(np.percentile(pooled, 90)),
        "pred_to_gt_mean_mm": float(m.pred_to_gt.mean()),
        "pred_to_gt_median_mm": float(np.median(m.pred_to_gt)),
        "pred_to_gt_p90_mm": float(np.percentile(m.pred_to_gt, 90)),
        "gt_to_pred_mean_mm": float(m.gt_to_pred.mean()),
        "gt_to_pred_median_mm": float(np.median(m.gt_to_pred)),
        "gt_to_pred_p90_mm": float(np.percentile(m.gt_to_pred, 90)),
        "rule": "symmetric mean = 0.5*(mean pred->GT + mean GT->pred); median/p90 = pooled bidirectional quantiles",
        "n_pred": int(m.pred.shape[0]),
        "n_gt": int(m.gt.shape[0]),
        "n_pred_raw": int(m.n_pred_raw),
        "n_gt_raw": int(m.n_gt_raw),
    }


def precision_recall_fscore(
    pred: np.ndarray | None = None,
    gt: np.ndarray | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS_MM,
    *,
    max_points: int | None = DEFAULT_MAX_POINTS,
    seed: int = 0,
    matched: MatchedClouds | None = None,
) -> dict[str, Any]:
    """KNVG / MVSNet precision, recall and F-score at distance thresholds (mm).

    ``precision(t) = mean(pred_to_gt < t)``, ``recall(t) = mean(gt_to_pred < t)``,
    ``F(t) = 2 P R / (P + R)`` (0 when both are 0).  Keys are
    ``precision_<t>mm`` / ``recall_<t>mm`` / ``fscore_<t>mm``.
    """
    m = _ensure_matched(pred, gt, matched, max_points, seed)
    payload: dict[str, Any] = {
        "thresholds_mm": [float(t) for t in thresholds],
        "rule": "precision = fraction of predicted points with nearest GT point < t; "
                "recall = fraction of GT points with nearest prediction < t; F = 2PR/(P+R)",
        "n_pred": int(m.pred.shape[0]),
        "n_gt": int(m.gt.shape[0]),
    }
    f_values = []
    for threshold in thresholds:
        t = float(threshold)
        precision = float(np.mean(m.pred_to_gt < t))
        recall = float(np.mean(m.gt_to_pred < t))
        fscore = float(2.0 * precision * recall / (precision + recall)) \
            if (precision + recall) > 0.0 else 0.0
        key = _threshold_key(t)
        payload[f"precision_{key}"] = precision
        payload[f"recall_{key}"] = recall
        payload[f"fscore_{key}"] = fscore
        f_values.append(fscore)
    payload["fscore_mean_over_thresholds"] = float(np.mean(f_values)) if f_values else float("nan")
    return payload


def estimate_point_normals(
    points: np.ndarray,
    k: int = 12,
    *,
    tree: cKDTree | None = None,
    chunk_size: int = 200_000,
) -> np.ndarray:
    """Estimate unit normals from a point cloud by local PCA (multi-neighbour).

    For every point the covariance of its ``k`` nearest neighbours (including itself)
    is built and the eigenvector of the smallest eigenvalue is taken as the normal.
    This is only a *fallback* for predictions that ship no normals (Phase 40 clouds
    should carry them); it is used in the phase 41 selftest to evaluate a
    depth-unprojected cloud. Sign is arbitrary (the normal metric is
    orientation-invariant). Returns a zero vector where PCA is degenerate.
    ``chunk_size`` bounds peak memory on large clouds.
    """
    pts = _as_points(points)
    if pts.shape[0] < 3:
        return np.zeros_like(pts)
    tree = tree if tree is not None else cKDTree(pts)
    kk = int(min(max(3, int(k)), pts.shape[0]))
    normals = np.zeros_like(pts)
    chunk = max(1, int(chunk_size))
    for start in range(0, pts.shape[0], chunk):
        stop = min(pts.shape[0], start + chunk)
        _, indices = tree.query(pts[start:stop], k=kk)
        neighbours = pts[indices]  # (m, k, 3)
        centered = neighbours - neighbours.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", centered, centered) / float(kk)
        _, eigenvectors = np.linalg.eigh(cov)
        normals[start:stop] = eigenvectors[:, :, 0]
    return _normalize_rows(normals)


def normal_error(
    pred_points: np.ndarray | None = None,
    pred_normals: np.ndarray | None = None,
    gt_points: np.ndarray | None = None,
    gt_normals: np.ndarray | None = None,
    *,
    threshold_degrees: float = NORMAL_ERROR_THRESHOLD_DEGREES,
    max_match_distance_mm: float | None = NORMAL_MAX_MATCH_DISTANCE_MM,
    min_pair_fraction: float = NORMAL_MIN_PAIR_FRACTION,
    max_points: int | None = DEFAULT_MAX_POINTS,
    seed: int = 0,
    matched: MatchedClouds | None = None,
) -> dict[str, Any]:
    """Normal angular error (deg) on gated nearest-neighbour pairs.

    Pairing rule: each (sampled) prediction point is paired with its nearest GT point.
    Only pairs with ``distance <= max_match_distance_mm`` are counted
    (``max_match_distance_mm=None`` disables the gate).  If the number of surviving
    pairs is below ``min_pair_fraction`` of the sampled GT points, the metric returns
    ``insufficient_pairs=True`` with NaN angles instead of an unrepresentative number.

    The angle itself is **orientation-invariant**: ``arccos(|n_pred . n_gt|)``, because
    DTU STL normals and learned normals have no shared orientation convention.  The
    oriented (signed) angle, the ungated angles and the retained-pair counts are
    reported alongside.  See ``NORMAL_DEFINITION`` for the exact convention.
    """
    m = _ensure_matched(pred_points, gt_points, matched, max_points, seed)
    pn = _as_normals(pred_normals, m.n_pred_raw, "pred_normals")
    gn = _as_normals(gt_normals, m.n_gt_raw, "gt_normals")
    base: dict[str, Any] = {
        "threshold_degrees": float(threshold_degrees),
        "normal_error_threshold_degrees": float(threshold_degrees),
        "max_match_distance_mm": (None if max_match_distance_mm is None
                                  else float(max_match_distance_mm)),
        "min_pair_fraction": float(min_pair_fraction),
        "pairing_rule": "pred point -> nearest GT point; gate on that distance",
        "n_pred": int(m.pred.shape[0]),
        "n_gt": int(m.gt.shape[0]),
    }
    if pn is None or gn is None:
        return {**base, "available": False,
                "reason": "normals not provided or absent from the PLY",
                "insufficient_pairs": True}

    pn = pn[m.pred_indices]
    gn_sampled = gn[m.gt_indices]
    gn_paired = gn_sampled[m.pred_neighbor]
    dist = m.pred_to_gt

    pn_norm = np.linalg.norm(pn, axis=-1)
    gn_norm = np.linalg.norm(gn_paired, axis=-1)
    usable = (pn_norm > 1e-12) & (gn_norm > 1e-12)
    # ungated reference (all usable pairs, gate ignored) -> shows what the gate removed
    if usable.sum() > 0:
        dot_u = np.sum(_normalize_rows(pn[usable]) * _normalize_rows(gn_paired[usable]), axis=-1)
        angles_ungated = np.degrees(np.arccos(np.clip(np.abs(dot_u), 0.0, 1.0)))
        ungated_median = float(np.median(angles_ungated))
        ungated_mean = float(angles_ungated.mean())
    else:
        ungated_median = float("nan")
        ungated_mean = float("nan")
    if max_match_distance_mm is None:
        gate = np.ones_like(dist, dtype=bool)
    else:
        gate = np.isfinite(dist) & (dist <= float(max_match_distance_mm))
    selected = usable & gate
    n_pairs = int(selected.sum())
    n_gt_sampled = int(m.gt.shape[0])
    frac_pairs_excluded = float(1.0 - n_pairs / max(1, m.pred.shape[0]))
    frac_gt_unmatched = float(1.0 - n_pairs / max(1, n_gt_sampled))
    sufficient = n_pairs >= max(1, int(math.ceil(float(min_pair_fraction) * n_gt_sampled)))
    base.update({
        "n_pairs": n_pairs,
        "frac_pairs_excluded": frac_pairs_excluded,
        "frac_gt_unmatched": frac_gt_unmatched,
        "insufficient_pairs": not sufficient,
        "min_pairs_required": int(math.ceil(float(min_pair_fraction) * n_gt_sampled)),
        "normal_mean_deg_ungated": ungated_mean,
        "normal_median_deg_ungated": ungated_median,
        "n_pairs_ungated": int(usable.sum()),
    })
    if n_pairs == 0:
        return {**base, "available": True, "reason": "no pair inside the distance gate"}
    if not sufficient:
        return {**base, "available": True,
                "reason": (f"only {n_pairs} pairs inside {max_match_distance_mm} mm, below "
                           f"{min_pair_fraction:.0%} of {n_gt_sampled} GT points")}

    dot = np.sum(_normalize_rows(pn[selected]) * _normalize_rows(gn_paired[selected]), axis=-1)
    cos_abs = np.clip(np.abs(dot), 0.0, 1.0)
    cos_signed = np.clip(dot, -1.0, 1.0)
    angles = np.degrees(np.arccos(cos_abs))
    angles_oriented = np.degrees(np.arccos(cos_signed))
    return {
        **base,
        "available": True,
        "normal_mean_deg": float(angles.mean()),
        "normal_median_deg": float(np.median(angles)),
        "normal_p90_deg": float(np.percentile(angles, 90)),
        "normal_accuracy_at_threshold": float(np.mean(angles < float(threshold_degrees))),
        "normal_oriented_mean_deg": float(angles_oriented.mean()),
        "angle_convention": "orientation-invariant |cos(n_pred, n_gt)|; oriented angle reported separately",
        "n_pairs_gated": n_pairs,
    }


def coverage(
    pred: np.ndarray | None = None,
    gt: np.ndarray | None = None,
    radius_mm: float = DEFAULT_RADIUS_MM,
    *,
    max_points: int | None = DEFAULT_MAX_POINTS,
    seed: int = 0,
    matched: MatchedClouds | None = None,
) -> dict[str, Any]:
    """Fraction of GT points with a predicted point within ``radius_mm``."""
    m = _ensure_matched(pred, gt, matched, max_points, seed)
    distances = m.gt_to_pred  # nearest predicted point for every (sampled) GT point
    return {
        "radius_mm": float(radius_mm),
        "gt_covered_fraction": float(np.mean(distances < float(radius_mm))),
        "gt_covered_fraction_2mm": float(np.mean(distances < 2.0)),
        "gt_covered_fraction_5mm": float(np.mean(distances < 5.0)),
        "rule": "fraction of GT points whose nearest predicted point is < radius_mm",
        "n_gt": int(m.gt.shape[0]),
        "n_pred": int(m.pred.shape[0]),
    }


def evaluate_geometry(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    pred_normals: np.ndarray | None = None,
    gt_normals: np.ndarray | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS_MM,
    radius_mm: float = DEFAULT_RADIUS_MM,
    max_points: int | None = DEFAULT_MAX_POINTS,
    seed: int = 0,
    normal_max_match_distance_mm: float | None = NORMAL_MAX_MATCH_DISTANCE_MM,
    normal_min_pair_fraction: float = NORMAL_MIN_PAIR_FRACTION,
    normal_threshold_degrees: float = NORMAL_ERROR_THRESHOLD_DEGREES,
) -> dict[str, Any]:
    """One-shot geometry block: chamfer + PRF + normal error + coverage, one matching."""
    matched = match_clouds(pred, gt, max_points=max_points, seed=seed)
    return {
        "chamfer": chamfer(matched=matched),
        "precision_recall": precision_recall_fscore(thresholds=thresholds, matched=matched),
        "normal": normal_error(
            pred_normals=pred_normals, gt_normals=gt_normals, matched=matched,
            threshold_degrees=normal_threshold_degrees,
            max_match_distance_mm=normal_max_match_distance_mm,
            min_pair_fraction=normal_min_pair_fraction),
        "coverage": coverage(radius_mm=radius_mm, matched=matched),
        "sampling": dict(matched.sampling),
    }


# --------------------------------------------------------------------------- #
# official DTU observability mask
# --------------------------------------------------------------------------- #
def load_obs_mask(mat_path: str | Path, margin_mm: float = 10.0) -> dict[str, Any]:
    """Load an official ``ObsMask{scan}_10.mat`` and expand it beyond its own margin.

    The shipped mask already carries the margin declared by its ``Margin`` field
    (10 mm here).  ``margin_mm`` is the *total* requested margin, so the extra
    dilation is ``ceil((margin_mm - file_margin) / Res)`` voxels (0 for the
    default).  Returns the voxel array plus the protocol constants.
    """
    import scipy.io

    data = scipy.io.loadmat(str(mat_path))
    for key in ("ObsMask", "BB", "Res"):
        if key not in data:
            raise ValueError(f"{mat_path}: missing key {key}")
    voxels = np.asarray(data["ObsMask"]).astype(bool)
    bb = np.asarray(data["BB"], dtype=np.float64).reshape(2, 3)
    res = float(np.asarray(data["Res"]).ravel()[0])
    file_margin = float(np.asarray(data["Margin"]).ravel()[0]) if "Margin" in data else 0.0
    margin_mm = float(margin_mm)
    extra_mm = max(0.0, margin_mm - file_margin)
    extra_voxels = int(math.ceil(extra_mm / res)) if extra_mm > 0.0 else 0
    if extra_voxels > 0:
        voxels = binary_dilation(voxels, structure=np.ones((3, 3, 3), dtype=bool),
                                 iterations=extra_voxels)
    return {
        "voxels": voxels,
        "bb_min_mm": bb[0].copy(),
        "bb_max_mm": bb[1].copy(),
        "res_mm": res,
        "file_margin_mm": file_margin,
        "requested_margin_mm": margin_mm,
        "extra_dilation_voxels": extra_voxels,
        "shape": tuple(int(v) for v in voxels.shape),
    }


def obs_mask_indices(points: np.ndarray, bb_min_mm: np.ndarray, res_mm: float) -> np.ndarray:
    """Voxel indices ``floor((p - BB[0]) / Res)`` (ints, may be out of bounds)."""
    pts = _as_points(points)
    return np.floor((pts - np.asarray(bb_min_mm, dtype=np.float64)[None, :])
                    / float(res_mm)).astype(np.int64)


def apply_obs_mask(
    points: np.ndarray,
    mat_path: str | Path,
    margin_mm: float = 10.0,
    obs: Mapping[str, Any] | None = None,
    extra_margin_mm: float | None = None,
) -> np.ndarray:
    """Boolean mask of points inside the official DTU 3D observability volume.

    ``margin_mm`` is the total margin (default 10 mm, matching the file's own
    ``Margin``); pass ``extra_margin_mm`` to request *additional* dilation on top of
    the file's margin.  Points outside the mask array bounds are excluded.
    """
    protocol = dict(obs) if obs is not None else load_obs_mask(mat_path, margin_mm=margin_mm)
    if extra_margin_mm is not None and float(extra_margin_mm) > 0.0:
        voxels = protocol["voxels"]
        res = float(protocol["res_mm"])
        n = int(math.ceil(float(extra_margin_mm) / res))
        voxels = binary_dilation(voxels, structure=np.ones((3, 3, 3), dtype=bool),
                                 iterations=n) if n > 0 else voxels
        protocol = {**protocol, "voxels": voxels, "extra_dilation_voxels":
                    int(protocol["extra_dilation_voxels"]) + n}
    voxels = np.asarray(protocol["voxels"], dtype=bool)
    shape = np.asarray(voxels.shape, dtype=np.int64)
    idx = obs_mask_indices(points, protocol["bb_min_mm"], protocol["res_mm"])
    inside = np.all((idx >= 0) & (idx < shape[None, :]), axis=1)
    valid = np.zeros(idx.shape[0], dtype=bool)
    ii = idx[inside]
    valid[inside] = voxels[ii[:, 0], ii[:, 1], ii[:, 2]]
    return valid


def obs_mask_report(protocol: Mapping[str, Any], n_before: int, n_after: int) -> dict[str, Any]:
    """JSON-friendly record of the obs-mask protocol and how many points it kept."""
    return {
        "definition": OBS_MASK_DEFINITION,
        "mat_shape": list(protocol["shape"]),
        "bb_min_mm": np.asarray(protocol["bb_min_mm"]).tolist(),
        "bb_max_mm": np.asarray(protocol["bb_max_mm"]).tolist(),
        "res_mm": float(protocol["res_mm"]),
        "file_margin_mm": float(protocol["file_margin_mm"]),
        "requested_margin_mm": float(protocol["requested_margin_mm"]),
        "extra_dilation_voxels": int(protocol["extra_dilation_voxels"]),
        "n_points_before": int(n_before),
        "n_points_after": int(n_after),
        "retained_fraction": float(n_after / n_before) if n_before else float("nan"),
        "voxel_index_rule": "index = floor((p - BB[0]) / Res) with axis order (x, y, z) -> (i0, i1, i2)",
    }


def masked_geometry_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    mat_path: str | Path,
    *,
    margin_mm: float = 10.0,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS_MM,
    radius_mm: float = DEFAULT_RADIUS_MM,
    max_points: int | None = DEFAULT_MAX_POINTS,
    seed: int = 0,
    pred_normals: np.ndarray | None = None,
    gt_normals: np.ndarray | None = None,
    obs: Mapping[str, Any] | None = None,
    normal_max_match_distance_mm: float | None = NORMAL_MAX_MATCH_DISTANCE_MM,
    normal_min_pair_fraction: float = NORMAL_MIN_PAIR_FRACTION,
    normal_threshold_degrees: float = NORMAL_ERROR_THRESHOLD_DEGREES,
) -> dict[str, Any]:
    """Geometry metrics before and after the official obs mask (both reported)."""
    protocol = dict(obs) if obs is not None else load_obs_mask(mat_path, margin_mm=margin_mm)
    pred = _as_points(pred, "pred")
    gt = _as_points(gt, "gt")
    pred_mask = apply_obs_mask(pred, mat_path, margin_mm=margin_mm, obs=protocol)
    gt_mask = apply_obs_mask(gt, mat_path, margin_mm=margin_mm, obs=protocol)
    geometry_kwargs = dict(
        thresholds=thresholds, radius_mm=radius_mm, max_points=max_points, seed=seed,
        normal_max_match_distance_mm=normal_max_match_distance_mm,
        normal_min_pair_fraction=normal_min_pair_fraction,
        normal_threshold_degrees=normal_threshold_degrees,
    )
    if pred_mask.sum() < 3 or gt_mask.sum() < 3:
        masked = {"available": False, "reason": "fewer than 3 points survive the obs mask"}
    else:
        masked = evaluate_geometry(
            pred[pred_mask], gt[gt_mask],
            pred_normals=(None if pred_normals is None else np.asarray(pred_normals)[pred_mask]),
            gt_normals=(None if gt_normals is None else np.asarray(gt_normals)[gt_mask]),
            **geometry_kwargs,
        )
    unmasked = evaluate_geometry(
        pred, gt, pred_normals=pred_normals, gt_normals=gt_normals, **geometry_kwargs,
    )
    return {
        "unmasked": unmasked,
        "masked": masked,
        "obs_mask": obs_mask_report(protocol, int(pred.shape[0] + gt.shape[0]),
                                    int(pred_mask.sum() + gt_mask.sum())),
        "obs_mask_gt": obs_mask_report(protocol, int(gt.shape[0]), int(gt_mask.sum())),
    }


# --------------------------------------------------------------------------- #
# depth evaluation (z-buffer from the GT point cloud)
# --------------------------------------------------------------------------- #
def depth_z_buffer(
    gt_points: np.ndarray,
    gt_normals: np.ndarray | None,
    camera: DtuCamera,
    out_w: int | None = None,
    out_h: int | None = None,
    *,
    backface_cull: bool = False,
    splat_radius: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project the GT point cloud into a camera; keep the minimum z per pixel.

    Returns ``(depth (H, W) float64 in mm with 0 at invalid pixels, coverage (H, W) bool)``.
    A pixel is covered when at least one point projects inside the frame with ``z > 0``
    (optionally front-facing: ``n . (camera_center - p) > 0``, i.e. normals pointing
    towards the camera).  ``splat_radius > 0`` also marks the 8 neighbours of every
    projected point (only when the neighbour is not already closer), which makes the
    coverage mask less sparse at low resolution.

    The evaluation camera must be the rescaled camera that matches the requested
    output size (``DtuCamera.rescale(out_w, out_h)``); the GT cloud is in the same
    millimetre world frame as the extrinsics.
    """
    out_w = int(camera.image_width if out_w is None else out_w)
    out_h = int(camera.image_height if out_h is None else out_h)
    if out_w != int(camera.image_width) or out_h != int(camera.image_height):
        raise ValueError(f"camera frame is {camera.image_width}x{camera.image_height}, "
                         f"requested {out_w}x{out_h}; call camera.rescale() first")
    points = _as_points(gt_points, "gt_points")
    cam = camera.world_to_camera(points)
    z = cam[:, 2]
    valid = np.isfinite(z) & (z > 0.0)
    if backface_cull:
        nrm = _as_normals(gt_normals, points.shape[0], "gt_normals")
        if nrm is None:
            raise ValueError("backface_cull requires gt_normals")
        center = camera.camera_to_world(np.zeros((1, 3)))[0]
        view = center[None, :] - points
        valid &= np.sum(nrm * view, axis=-1) > 0.0
    safe_z = np.where(valid, z, 1.0)
    u = camera.intrinsics[0, 0] * cam[:, 0] / safe_z + camera.intrinsics[0, 2]
    v = camera.intrinsics[1, 1] * cam[:, 1] / safe_z + camera.intrinsics[1, 2]
    valid &= np.isfinite(u) & np.isfinite(v)
    valid &= (u >= 0.0) & (u <= out_w - 1.0) & (v >= 0.0) & (v <= out_h - 1.0)
    if not np.any(valid):
        return np.zeros((out_h, out_w), dtype=np.float64), np.zeros((out_h, out_w), dtype=bool)

    px = np.rint(u[valid]).astype(np.int64)
    py = np.rint(v[valid]).astype(np.int64)
    pz = z[valid]
    np.clip(px, 0, out_w - 1, out=px)
    np.clip(py, 0, out_h - 1, out=py)
    buffer = np.full(out_h * out_w, np.inf, dtype=np.float64)
    np.minimum.at(buffer, py * out_w + px, pz)
    if splat_radius > 0:
        offsets = [(dy, dx) for dy in range(-int(splat_radius), int(splat_radius) + 1)
                   for dx in range(-int(splat_radius), int(splat_radius) + 1)]
        for dy, dx in offsets:
            if dy == 0 and dx == 0:
                continue
            ny = py + dy
            nx = px + dx
            keep = (ny >= 0) & (ny < out_h) & (nx >= 0) & (nx < out_w)
            if np.any(keep):
                np.minimum.at(buffer, ny[keep] * out_w + nx[keep], pz[keep])
    covered = np.isfinite(buffer)
    depth = np.where(covered, buffer, 0.0).reshape(out_h, out_w)
    return depth, covered.reshape(out_h, out_w)


def gauss_points_to_depth_note() -> str:  # pragma: no cover - documentation helper
    return ("GT point cloud z-buffer: minimum z per pixel, mm; coverage = any projected "
            "point; evaluation only, identical for all methods.")


def depth_metrics(
    pred_depth: np.ndarray,
    gt_depth: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    delta_thresholds: Sequence[float] = (1.25, 1.25 ** 2, 1.25 ** 3),
) -> dict[str, Any]:
    """Depth error metrics in mm (MAE / AbsRel / RMSE / valid fraction / delta<1.25...).

    ``valid_mask`` defaults to ``(gt_depth > 0) & (pred_depth > 0) & finite``.
    ``valid_pixel_fraction`` is ``n_valid / n_pixels``; ``gt_valid_covered_fraction``
    is ``n_valid / n_gt_valid`` (how much of the GT-valid support the prediction
    actually covers).  ``delta_k`` is the fraction of valid pixels with
    ``max(pred/gt, gt/pred) < k``.
    """
    pred = np.asarray(pred_depth, dtype=np.float64).reshape(-1)
    gt = np.asarray(gt_depth, dtype=np.float64).reshape(-1)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")
    gt_valid = np.isfinite(gt) & (gt > 0.0)
    pred_valid = np.isfinite(pred) & (pred > 0.0)
    if valid_mask is None:
        mask = gt_valid & pred_valid
    else:
        mask = np.asarray(valid_mask, dtype=bool).reshape(-1)
        mask = mask & gt_valid & pred_valid
    n_pixels = int(mask.size)
    n_valid = int(mask.sum())
    if n_valid == 0:
        return {
            "n_pixels": n_pixels, "n_valid_pixels": 0,
            "mae_mm": float("nan"), "rmse_mm": float("nan"), "absrel": float("nan"),
            "median_abs_mm": float("nan"), "p90_abs_mm": float("nan"),
            "valid_pixel_fraction": 0.0,
            "gt_valid_covered_fraction": 0.0,
        }
    p = pred[mask]
    g = gt[mask]
    diff = p - g
    abs_diff = np.abs(diff)
    payload: dict[str, Any] = {
        "n_pixels": n_pixels,
        "n_valid_pixels": n_valid,
        "mae_mm": float(abs_diff.mean()),
        "rmse_mm": float(np.sqrt(np.mean(diff ** 2))),
        "absrel": float(np.mean(abs_diff / g)),
        "median_abs_mm": float(np.median(abs_diff)),
        "p90_abs_mm": float(np.percentile(abs_diff, 90)),
        "valid_pixel_fraction": float(n_valid / n_pixels),
        "gt_valid_covered_fraction": float(n_valid / max(1, int(gt_valid.sum()))),
        "gt_valid_fraction": float(gt_valid.mean()),
        "units": "mm",
    }
    ratio = np.maximum(p / g, g / p)
    for k in delta_thresholds:
        payload[f"delta_{float(k):g}"] = float(np.mean(ratio < float(k)))
    return payload


# --------------------------------------------------------------------------- #
# appearance metrics
# --------------------------------------------------------------------------- #
def _to_float_image(image: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(f"{name}: expected (H, W) or (H, W, C), got {arr.shape}")
    return arr


def _masked_pixels(n: int, mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return np.arange(n, dtype=np.int64)
    m = np.asarray(mask).reshape(-1)
    if m.shape[0] != n:
        raise ValueError(f"mask has {m.shape[0]} entries, image has {n} pixels")
    if m.dtype == bool:
        return np.flatnonzero(m)
    if m.dtype.kind in "iu":
        return np.flatnonzero(m != 0)
    if m.dtype.kind == "f":
        return np.flatnonzero(m > 0.5)
    raise ValueError(f"unsupported mask dtype {m.dtype}")


def psnr(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray | None = None,
    data_range: float = 1.0,
) -> float:
    """PSNR in dB for float images in ``[0, 1]`` (``mask=None`` is the unmasked value).

    MSE is the mean over the selected pixels and all channels; identical images give
    ``inf``.  ``data_range`` defaults to 1.0 (images are scaled to [0, 1]).
    """
    p = _to_float_image(pred, "pred")
    g = _to_float_image(gt, "gt")
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {g.shape}")
    idx = _masked_pixels(p.shape[0] * p.shape[1], mask)
    if idx.size == 0:
        return float("nan")
    p_flat = p.reshape(p.shape[0] * p.shape[1], -1)
    g_flat = g.reshape(g.shape[0] * g.shape[1], -1)
    mse = float(np.mean((p_flat[idx] - g_flat[idx]) ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(float(data_range) ** 2 / mse))


def _gauss_kernel(size: int = SSIM_WINDOW, sigma: float = SSIM_SIGMA) -> np.ndarray:
    if size < 3 or size % 2 == 0:
        raise ValueError("ssim window must be an odd integer >= 3")
    half = size // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * float(sigma) ** 2))
    return k / k.sum()


def _sep_conv2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    out = convolve1d(np.asarray(image, dtype=np.float64), kernel, axis=0, mode="reflect")
    return convolve1d(out, kernel, axis=1, mode="reflect")


def _ssim_plane(x: np.ndarray, y: np.ndarray, weights: np.ndarray,
                valid: np.ndarray) -> tuple[float, np.ndarray]:
    """Masked SSIM of two 2-D planes with a normalised gaussian window.

    Local statistics are *masked* averages: ``mu = conv(x*m) / conv(m)``, so a mask
    simply excludes pixels from the local means/variances instead of zeroing them.
    """
    m = valid.astype(np.float64)
    support = _sep_conv2d(m, weights)
    support_safe = np.where(support > 1e-8, support, 1.0)
    mu_x = _sep_conv2d(x * m, weights) / support_safe
    mu_y = _sep_conv2d(y * m, weights) / support_safe
    mu_xx = _sep_conv2d(x * x * m, weights) / support_safe
    mu_yy = _sep_conv2d(y * y * m, weights) / support_safe
    mu_xy = _sep_conv2d(x * y * m, weights) / support_safe
    var_x = np.maximum(mu_xx - mu_x ** 2, 0.0)
    var_y = np.maximum(mu_yy - mu_y ** 2, 0.0)
    cov = mu_xy - mu_x * mu_y
    ssim_map = (((2.0 * mu_x * mu_y + SSIM_C1) * (2.0 * cov + SSIM_C2)
                 / ((mu_x ** 2 + mu_y ** 2 + SSIM_C1) * (var_x + var_y + SSIM_C2))))
    inside = valid & (support > 1e-8)
    if not np.any(inside):
        return float("nan"), ssim_map
    value = float(np.sum(ssim_map[inside] * m[inside]) / np.sum(m[inside]))
    return value, ssim_map


def ssim(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    window: int = SSIM_WINDOW,
    sigma: float = SSIM_SIGMA,
    return_map: bool = False,
) -> float | tuple[float, np.ndarray]:
    """SSIM with a gaussian window (default 11x11, sigma 1.5), optionally masked.

    For colour images the per-channel SSIM values are averaged.  Masked statistics
    are computed with the normalised convolution ``conv(x*m)/conv(m)``; the final
    value is the mask-weighted mean of the SSIM map.  Self-check: ``ssim(a, a) == 1.0``
    (masked or not).  ``return_map=True`` additionally returns the (H, W) SSIM map
    (channel-averaged).
    """
    p = _to_float_image(pred, "pred")
    g = _to_float_image(gt, "gt")
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {g.shape}")
    weights = _gauss_kernel(window, sigma)
    if mask is None:
        valid = np.ones(p.shape[:2], dtype=bool)
    else:
        m = np.asarray(mask)
        valid = m.reshape(p.shape[:2])
        valid = valid.astype(bool) if valid.dtype == bool else (valid > 0.5)
    planes = [p] if p.ndim == 2 else [p[..., c] for c in range(p.shape[2])]
    ref_planes = [g] if g.ndim == 2 else [g[..., c] for c in range(g.shape[2])]
    values = []
    maps = []
    for plane, ref in zip(planes, ref_planes):
        value, ssim_map = _ssim_plane(plane, ref, weights, valid)
        values.append(value)
        maps.append(ssim_map)
    value = float(np.nanmean(values)) if values else float("nan")
    if return_map:
        return value, (np.mean(np.stack(maps), axis=0) if maps else np.zeros(p.shape[:2]))
    return value


def lpips(*args: Any, **kwargs: Any) -> None:
    """LPIPS is not available in this CPU environment: always raises.

    The archives run on an offline CPU image without ``lpips`` / ``torchvision`` /
    ``kornia``; rather than fabricate a number this metric is reported as the string
    ``"unavailable"`` in the result JSON.
    """
    raise NotImplementedError(LPIPS_UNAVAILABLE)


def appearance_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    data_range: float = 1.0,
    window: int = SSIM_WINDOW,
    sigma: float = SSIM_SIGMA,
) -> dict[str, Any]:
    """Appearance block for one view: PSNR/SSIM masked and unmasked, LPIPS unavailable."""
    masked = mask is not None
    return {
        "psnr_db": psnr(pred, gt, mask=mask, data_range=data_range),
        "ssim": ssim(pred, gt, mask=mask, window=window, sigma=sigma),
        "psnr_db_unmasked": psnr(pred, gt, mask=None, data_range=data_range),
        "ssim_unmasked": ssim(pred, gt, mask=None, window=window, sigma=sigma),
        "masked": bool(masked),
        "mask_pixels": int(_masked_pixels(np.asarray(pred).shape[0] * np.asarray(pred).shape[1],
                                          mask).size) if masked else int(np.asarray(pred).shape[0] * np.asarray(pred).shape[1]),
        "lpips": "unavailable",
        "ssim_window": int(window),
        "ssim_sigma": float(sigma),
        "psnr_data_range": float(data_range),
        "mask_definition": EVALUATION_MASK_DEFINITION,
    }


def evaluation_mask(
    gt_depth: np.ndarray,
    gt_depth_valid: np.ndarray,
    gt_zbuffer_coverage: np.ndarray,
) -> np.ndarray:
    """The phase 41 appearance mask: (GT depth valid) AND (GT z-buffer coverage)."""
    depth_valid = np.asarray(gt_depth_valid).astype(bool)
    coverage = np.asarray(gt_zbuffer_coverage).astype(bool)
    if depth_valid.shape != coverage.shape:
        raise ValueError(f"shape mismatch: {depth_valid.shape} vs {coverage.shape}")
    return depth_valid & coverage


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def mean_std_ci(
    values: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
    n_boot: int | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Mean, sample std (ddof=1) and a 95% CI (t interval; optional bootstrap).

    ``n_boot`` selects a percentile bootstrap instead of the t interval; the t
    interval is used by default because it is deterministic and the per-cell sample
    counts here are small (seeds x scans).
    """
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"),
                "ci95_lo": float("nan"), "ci95_hi": float("nan"), "ci95_method": "none"}
    if v.size == 1:
        return {"n": 1, "mean": float(v[0]), "std": 0.0,
                "ci95_lo": float(v[0]), "ci95_hi": float(v[0]), "ci95_method": "single_sample"}
    if n_boot is not None and int(n_boot) > 0:
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, v.size, size=(int(n_boot), v.size))
        means = v[idx].mean(axis=1)
        return {"n": int(v.size), "mean": float(v.mean()),
                "std": float(v.std(ddof=1)),
                "ci95_lo": float(np.percentile(means, 100 * alpha / 2)),
                "ci95_hi": float(np.percentile(means, 100 * (1 - alpha / 2))),
                "ci95_method": "percentile_bootstrap"}
    mean = float(v.mean())
    std = float(v.std(ddof=1))
    se = std / math.sqrt(v.size)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, v.size - 1))
    return {"n": int(v.size), "mean": mean, "std": std,
            "ci95_lo": mean - t_crit * se, "ci95_hi": mean + t_crit * se,
            "ci95_method": "student_t"}


def summarize_runs(
    frame: pd.DataFrame,
    metrics: Sequence[str] | None = None,
    by: Sequence[str] = ("method", "views", "seed"),
    *,
    alpha: float = 0.05,
    n_boot: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Long-format aggregate: group mean / std / 95% CI / median for every metric.

    Group keys default to ``method x views x seed``; pass other keys (for example
    ``("scope", "method", "views")``) to aggregate at the train/validation/test /
    scan-mean / view-mean levels used by the phase 41 tables.
    """
    if metrics is None:
        metrics = [c for c in frame.columns
                   if c not in set(by) and pd.api.types.is_numeric_dtype(frame[c])]
    rows: list[dict[str, Any]] = []
    for key, sub in frame.groupby(list(by), dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        for metric in metrics:
            if metric not in sub.columns:
                continue
            values = pd.to_numeric(sub[metric], errors="coerce").to_numpy(dtype=np.float64)
            stats_row = mean_std_ci(values, alpha=alpha, n_boot=n_boot, seed=seed)
            row = {name: value for name, value in zip(by, key)}
            row.update({
                "metric": metric,
                "n": int(stats_row["n"]),
                "mean": stats_row["mean"],
                "std": stats_row["std"],
                "ci95_lo": stats_row["ci95_lo"],
                "ci95_hi": stats_row["ci95_hi"],
                "median": float(np.nanmedian(values)) if stats_row["n"] else float("nan"),
                "ci95_method": stats_row["ci95_method"],
            })
            rows.append(row)
    return pd.DataFrame(rows)


def paired_wilcoxon(a: Sequence[float] | np.ndarray,
                    b: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Paired Wilcoxon signed-rank test plus paired Cohen's d effect size.

    Returns ``statistic``, ``p_value``, ``n`` (finite pairs), ``mean_a``, ``mean_b``,
    ``mean_diff`` (a - b), ``cohens_d_paired`` (mean diff / std of the differences),
    ``relative_change`` (mean_diff / mean_b) and ``significant_at_0.05``.
    Pairs must be aligned (same seed / same scan).  Fewer than 5 pairs or an
    all-zero difference vector gives NaN p-value and statistic.
    """
    a_arr = np.asarray(a, dtype=np.float64).reshape(-1)
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)
    n = min(a_arr.size, b_arr.size)
    a_arr, b_arr = a_arr[:n], b_arr[:n]
    finite = np.isfinite(a_arr) & np.isfinite(b_arr)
    a_arr, b_arr = a_arr[finite], b_arr[finite]
    payload: dict[str, Any] = {
        "n": int(a_arr.size),
        "mean_a": float(a_arr.mean()) if a_arr.size else float("nan"),
        "mean_b": float(b_arr.mean()) if b_arr.size else float("nan"),
        "statistic": float("nan"),
        "p_value": float("nan"),
    }
    if a_arr.size == 0:
        payload.update({"mean_diff": float("nan"), "cohens_d_paired": float("nan"),
                        "relative_change": float("nan"), "significant_at_0.05": False})
        return payload
    diff = a_arr - b_arr
    mean_diff = float(diff.mean())
    payload["mean_diff"] = mean_diff
    payload["relative_change"] = (float(mean_diff / b_arr.mean())
                                  if float(b_arr.mean()) != 0.0 else float("nan"))
    std_diff = float(diff.std(ddof=1)) if diff.size > 1 else 0.0
    payload["cohens_d_paired"] = (float(mean_diff / std_diff)
                                  if std_diff > 0.0 else float("nan"))
    if diff.size >= 5 and not np.allclose(diff, 0.0):
        res = stats.wilcoxon(a_arr, b_arr)
        payload["statistic"] = float(res.statistic)
        payload["p_value"] = float(res.pvalue)
    payload["significant_at_0.05"] = bool(np.isfinite(payload["p_value"])
                                          and payload["p_value"] < 0.05)
    return payload


def compare_methods(
    frame: pd.DataFrame,
    metric: str,
    pairs: Sequence[tuple[str, str]],
    *,
    by: Sequence[str] = ("views",),
    min_pairs: int = 5,
) -> pd.DataFrame:
    """Paired comparisons between methods for one metric, grouped by ``by``.

    Rows are matched by ``scan``/``seed``/``view_role`` depending on what is in the
    frame: the frame must carry those columns (the phase 41 view-mean scope does).
    """
    rows: list[dict[str, Any]] = []
    key_columns = ["scan", "seed", "view_role", "view_id"]
    key_columns = [c for c in key_columns if c in frame.columns]
    for key, sub in frame.groupby(list(by), dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        for a_name, b_name in pairs:
            a = sub[sub["method"] == a_name]
            b = sub[sub["method"] == b_name]
            if key_columns:
                a = a.sort_values(key_columns)[metric]
                b = b.sort_values(key_columns)[metric]
            n_aligned = min(len(a), len(b))
            if n_aligned < int(min_pairs):
                continue
            test = paired_wilcoxon(a.to_numpy()[:n_aligned], b.to_numpy()[:n_aligned])
            row = {name: value for name, value in zip(by, key)}
            row.update({"metric": metric, "method": a_name, "reference": b_name})
            row.update({k: (bool(v) if isinstance(v, (bool, np.bool_)) else v)
                        for k, v in test.items()})
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# payload flattening helper (CSV rows)
# --------------------------------------------------------------------------- #
def flatten_metrics(payload: Mapping[str, Any], prefix: str = "",
                    sep: str = "_", max_depth: int = 2) -> dict[str, Any]:
    """Flatten a nested metric payload into one CSV-friendly row.

    Numeric leaves are kept as-is, everything else (strings, lists) is JSON-ish
    scalarised where simple (lists -> joined string, bool -> int).
    """
    out: dict[str, Any] = {}

    def walk(node: Mapping[str, Any], path: str, depth: int) -> None:
        for key, value in node.items():
            name = f"{path}{sep}{key}" if path else str(key)
            if isinstance(value, Mapping) and depth > 0:
                walk(value, name, depth - 1)
            elif isinstance(value, (bool, np.bool_)):
                out[name] = int(value)
            elif isinstance(value, (int, np.integer)):
                out[name] = int(value)
            elif isinstance(value, (float, np.floating)):
                out[name] = float(value)
            elif isinstance(value, (list, tuple)):
                out[name] = ";".join(str(v) for v in value)
            elif value is None:
                out[name] = ""
            else:
                out[name] = str(value)

    walk(payload, prefix, max_depth)
    return out
