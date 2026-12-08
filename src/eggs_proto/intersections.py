"""Ray / primitive intersection helpers and depth-interval bookkeeping."""

from __future__ import annotations

import numpy as np

from .types import Gaussian3D, Ray, Surfel2D, SurfelIntersection, SurfaceEvent, EPS


# --------------------------------------------------------------------------- #
# ray / plane
# --------------------------------------------------------------------------- #
def ray_plane_t(
    ray: Ray, center: np.ndarray, normal: np.ndarray, eps: float = 1e-10
) -> float | None:
    """Ray parameter of an infinite plane hit (``None`` if parallel/behind range)."""
    denom = float(np.asarray(normal, dtype=np.float64) @ ray.direction)
    if abs(denom) < eps:
        return None
    t = float((np.asarray(center, dtype=np.float64) - ray.origin) @ np.asarray(normal)) / denom
    if not ray.contains(t):
        return None
    return t


def tangent_frame_coordinates(
    point: np.ndarray, center: np.ndarray, tangent_u: np.ndarray, tangent_v: np.ndarray
) -> tuple[float, float]:
    delta = np.asarray(point, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    return float(delta @ tangent_u), float(delta @ tangent_v)


def gaussian_footprint(du: float, dv: float, scale_u: float, scale_v: float) -> float:
    """``exp(-0.5 * ((du/su)^2 + (dv/sv)^2))``."""
    if scale_u <= 0.0 or scale_v <= 0.0:
        raise ValueError("surfel scales must be positive")
    r2 = (du / scale_u) ** 2 + (dv / scale_v) ** 2
    return float(np.exp(-0.5 * r2))


def surface_event_alpha(
    opacity: float, footprint: float, cos_angle: float = 1.0, grazing_power: float = 0.0
) -> float:
    alpha = float(opacity) * float(footprint)
    if grazing_power > 0.0:
        alpha *= float(max(cos_angle, 0.0)) ** grazing_power
    return float(min(max(alpha, 0.0), 1.0))


def intersect_surfel(ray: Ray, surfel: Surfel2D) -> SurfelIntersection | None:
    return surfel.intersect_ray(ray)


def surfel_event(ray: Ray, surfel: Surfel2D) -> SurfaceEvent | None:
    return surfel.event(ray)


# --------------------------------------------------------------------------- #
# intervals
# --------------------------------------------------------------------------- #
def interval_overlap_length(
    lo_i: float, hi_i: float, lo_j: float, hi_j: float, tol: float = 1e-9
) -> float:
    """Intersection length of two intervals (``>= 0``), ``tol`` treats touching."""
    overlap = min(hi_i, hi_j) - max(lo_i, lo_j)
    if overlap <= 0.0:
        return 0.0 if overlap < -tol else 0.0
    return float(overlap)


def interval_contains(lo: float, hi: float, t: float, tol: float = 1e-9) -> bool:
    return lo - tol <= t <= hi + tol


def normalized_interval_overlap(
    lo_i: float, hi_i: float, lo_j: float, hi_j: float
) -> float:
    """Overlap length divided by the *smaller* interval width."""
    width_i = hi_i - lo_i
    width_j = hi_j - lo_j
    denom = min(width_i, width_j)
    if denom <= 0.0:
        # point interval: 1 if contained in the other interval else 0
        if interval_contains(lo_j, hi_j, lo_i) or interval_contains(lo_i, hi_i, lo_j):
            return 1.0
        return 0.0
    return float(min(interval_overlap_length(lo_i, hi_i, lo_j, hi_j), denom) / denom)


def volume_interval(gaussian: Gaussian3D, ray: Ray, k_sigma: float = 3.0) -> tuple[float, float] | None:
    return gaussian.depth_interval(ray, k_sigma=k_sigma)


def surfel_interval(ray: Ray, surfel: Surfel2D, thickness: float = 0.0) -> tuple[float, float] | None:
    inter = surfel.intersect_ray(ray)
    if inter is None:
        return None
    if thickness <= 0.0:
        if not ray.contains(inter.t):
            return None
        return inter.t, inter.t
    return surfel.finite_thickness_interval(ray, thickness)


def depth_order_margin(t_i: float, t_j: float, width_i: float, width_j: float) -> float:
    """How far the two centre depths are apart relative to the interval widths."""
    mean_width = 0.5 * (abs(width_i) + abs(width_j))
    if mean_width <= 0.0:
        return float("inf") if t_i != t_j else 0.0
    return float(abs(t_i - t_j) / mean_width)


def clip_interval_to_ray(ray: Ray, lo: float, hi: float) -> tuple[float, float] | None:
    return ray.clip(lo, hi)
