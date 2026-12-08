"""Per-ray overlap graph (NumPy diagnostics).

The batched renderers build the same structure vectorised in ``render_core``;
this module is the *interpretable* reference used for tables, tests and the
report: it gives you the intervals, the edges, the components and the local
swap bounds of a single ray.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from .gaussian_math import (
    alpha_from_optical_depth,
    overlap_integral_1d,
)
from .intersections import (
    normalized_interval_overlap,
    interval_overlap_length,
    volume_interval,
    surfel_interval,
)
from .types import Gaussian3D, OverlapEdge, Ray, Scene, Surfel2D

EPS = 1e-12


@dataclass
class PrimitiveInterval:
    primitive_id: int
    kind: str                 # "gaussian3d" | "surfel2d"
    lo: float
    hi: float
    center_depth: float
    alpha: float
    color: np.ndarray
    normal: np.ndarray | None = None
    amplitude: float = 0.0
    beta: float = 0.0
    mu: float = 0.0

    @property
    def width(self) -> float:
        return float(self.hi - self.lo)

    @property
    def is_point(self) -> bool:
        return self.width <= 1e-12

    def to_dict(self) -> dict[str, Any]:
        return {
            "primitive_id": int(self.primitive_id),
            "kind": self.kind,
            "lo": float(self.lo),
            "hi": float(self.hi),
            "center_depth": float(self.center_depth),
            "alpha": float(self.alpha),
            "width": float(self.width),
        }


def build_ray_intervals(
    scene: Scene,
    ray: Ray,
    k_sigma: float = 3.0,
    thickness: float = 0.0,
) -> list[PrimitiveInterval]:
    """Effective depth intervals of every primitive that touches the ray."""
    out: list[PrimitiveInterval] = []
    for g in scene.gaussians_3d:
        params = g.ray_parameters(ray, k_sigma=k_sigma)
        if params.amplitude <= 0.0:
            continue
        interval = volume_interval(g, ray, k_sigma=k_sigma)
        if interval is None:
            continue
        out.append(
            PrimitiveInterval(
                primitive_id=g.primitive_id,
                kind="gaussian3d",
                lo=float(interval[0]),
                hi=float(interval[1]),
                center_depth=float(params.mean_t),
                alpha=alpha_from_optical_depth(params.analytic_optical_depth()),
                color=g.color[0].copy(),
                normal=None,
                amplitude=float(params.amplitude),
                beta=float(params.std_t),
                mu=float(params.mean_t),
            )
        )
    for s in scene.surfels_2d:
        interval = surfel_interval(ray, s, thickness=thickness)
        if interval is None:
            continue
        ev = s.event(ray)
        if ev is None or ev.alpha <= 0.0:
            continue
        out.append(
            PrimitiveInterval(
                primitive_id=s.primitive_id,
                kind="surfel2d",
                lo=float(interval[0]),
                hi=float(interval[1]),
                center_depth=float(ev.t),
                alpha=float(ev.alpha),
                color=s.color.copy(),
                normal=s.normal.copy(),
            )
        )
    out.sort(key=lambda x: x.center_depth)
    return out


def overlap_ratio(intervals: list[PrimitiveInterval], tol: float = 1e-9) -> float:
    """Fraction of primitives whose interval intersects at least one other."""
    n = len(intervals)
    if n <= 1:
        return 0.0
    overlapping = 0
    for i, a in enumerate(intervals):
        for j, b in enumerate(intervals):
            if i == j:
                continue
            if interval_overlap_length(a.lo, a.hi, b.lo, b.hi, tol=tol) > 0.0:
                overlapping += 1
                break
    return overlapping / n


def build_edges(
    scene: Scene,
    ray: Ray,
    k_sigma: float = 3.0,
    lambda_overlap: float = 1.0,
    pair_colors: bool = True,
) -> tuple[list[OverlapEdge], list[PrimitiveInterval]]:
    """Overlap edges with interval / density overlap and the pairwise swap bound."""
    intervals = build_ray_intervals(scene, ray, k_sigma=k_sigma)
    edges: list[OverlapEdge] = []
    for i in range(len(intervals)):
        for j in range(i + 1, len(intervals)):
            a, b = intervals[i], intervals[j]
            inter = interval_overlap_length(a.lo, a.hi, b.lo, b.hi)
            if inter <= 0.0:
                continue
            norm_overlap = normalized_interval_overlap(a.lo, a.hi, b.lo, b.hi)
            if a.kind == "gaussian3d" and b.kind == "gaussian3d":
                density_overlap = overlap_integral_1d(
                    a.amplitude, a.mu, a.beta, b.amplitude, b.mu, b.beta
                )
            else:
                density_overlap = float(min(a.alpha, b.alpha)) * inter
            dc = float(np.linalg.norm(a.color - b.color)) if pair_colors else 1.0
            margin = abs(a.center_depth - b.center_depth) / max(
                0.5 * (abs(a.width) + abs(b.width)), EPS
            )
            swap_bound = float(a.alpha * b.alpha * dc * (1.0 + lambda_overlap * norm_overlap))
            edges.append(
                OverlapEdge(
                    primitive_i=int(a.primitive_id),
                    primitive_j=int(b.primitive_id),
                    interval_overlap=float(inter),
                    density_overlap=float(density_overlap),
                    depth_order_margin=float(margin),
                    swap_bound=swap_bound,
                )
            )
    return edges, intervals


def components(intervals: list[PrimitiveInterval], tol: float = 1e-9) -> list[list[PrimitiveInterval]]:
    """1-D interval overlap connected components (sweep, exact)."""
    if not intervals:
        return []
    order = sorted(intervals, key=lambda x: x.lo)
    groups: list[list[PrimitiveInterval]] = [[order[0]]]
    run_hi = order[0].hi
    for item in order[1:]:
        if item.lo > run_hi + tol:
            groups.append([item])
            run_hi = item.hi
        else:
            groups[-1].append(item)
            run_hi = max(run_hi, item.hi)
    return groups


def component_summary(intervals: list[PrimitiveInterval]) -> list[dict[str, Any]]:
    groups = components(intervals)
    return [
        {
            "size": len(g),
            "lo": float(min(x.lo for x in g)),
            "hi": float(max(x.hi for x in g)),
            "primitive_ids": [x.primitive_id for x in g],
        }
        for g in groups
    ]


def mean_overlap_ratio(scene: Scene, k_sigma: float = 3.0) -> float:
    if not scene.rays:
        return 0.0
    return float(np.mean([overlap_ratio(build_ray_intervals(scene, r, k_sigma=k_sigma)) for r in scene.rays]))
