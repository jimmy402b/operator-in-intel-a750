"""Factor-isolated scenes for Phase 7 (v0.2).

Six mutually exclusive scene families are generated from one shared palette per
seed, so that *only* the intended factor changes between families:

======================  =========================================================
family                  factor that is switched on
======================  =========================================================
``single_volume``       nothing (one volume: depth-convention floor probe)
``separated_volumes``   a second volume with a **non-overlapping** interval
``volume_volume_overlap`` a second volume whose interval **overlaps** the first
``event_inside_volume`` a surface event **inside** the volume's depth interval
``surface_only``        a surface event with no volume at all
``full_mixed``          overlapping volumes **and** an event inside the overlap
======================  =========================================================

The palette (colours, opacities, scale, base depth, surfel parameters) is
identical across families for a given seed; counts and intervals are the only
difference.  That is what makes "overlap is the necessary condition for colour
error" a *testable* statement rather than a slogan.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .camera import Camera
from .scene_gen import make_gaussian, make_surfel
from .types import Ray, Scene

FACTOR_CLASSES = (
    "single_volume",
    "separated_volumes",
    "volume_volume_overlap",
    "event_inside_volume",
    "surface_only",
    "full_mixed",
)

#: interval half-width used by the overlap graph (3 sigma), fixed for the factor study
K_SIGMA_INTERVAL = 3.0
SEPARATED_GAP_SIGMA = 12.0   # never overlaps (12 sigma between centres, 3 sigma intervals)
OVERLAP_GAP_SIGMA = 0.3      # heavy overlap (centre gap << 3 sigma intervals)
EVENT_INSIDE_OFFSET_SIGMA = 0.5  # surface event inside the volume support, not at its centre


@dataclass
class FactorPalette:
    """Per-seed palette shared by every family (controls the non-factored variables)."""

    c1: np.ndarray
    c2: np.ndarray
    c3: np.ndarray
    op_volume: float
    op_volume_2: float
    op_surfel: float
    scale: float
    surfel_scale_u: float
    surfel_scale_v: float
    z_base: float
    z_second: float
    offset_1: np.ndarray
    offset_2: np.ndarray
    offset_s: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "c1": self.c1.tolist(),
            "c2": self.c2.tolist(),
            "c3": self.c3.tolist(),
            "op_volume": float(self.op_volume),
            "op_volume_2": float(self.op_volume_2),
            "op_surfel": float(self.op_surfel),
            "scale": float(self.scale),
            "surfel_scale_u": float(self.surfel_scale_u),
            "surfel_scale_v": float(self.surfel_scale_v),
            "z_base": float(self.z_base),
            "z_second": float(self.z_second),
            "offset_1": self.offset_1.tolist(),
            "offset_2": self.offset_2.tolist(),
            "offset_s": self.offset_s.tolist(),
        }


def factor_palette(seed: int) -> FactorPalette:
    """Deterministic palette shared by all six families for this seed."""
    rng = np.random.default_rng(int(seed) + 17)
    return FactorPalette(
        c1=rng.uniform(0.05, 0.95, size=3),
        c2=rng.uniform(0.05, 0.95, size=3),
        c3=rng.uniform(0.05, 0.95, size=3),
        op_volume=float(rng.uniform(0.35, 0.85)),
        op_volume_2=float(rng.uniform(0.35, 0.85)),
        op_surfel=float(rng.uniform(0.3, 0.8)),
        scale=float(rng.uniform(0.06, 0.14)),
        surfel_scale_u=float(rng.uniform(0.25, 0.5)),
        surfel_scale_v=float(rng.uniform(0.25, 0.5)),
        z_base=float(rng.uniform(1.8, 2.2)),
        z_second=float(rng.uniform(1.8, 2.2)),
        offset_1=rng.uniform(-0.03, 0.03, size=2),
        offset_2=rng.uniform(-0.03, 0.03, size=2),
        offset_s=rng.uniform(-0.02, 0.02, size=2),
    )


def _ray_default() -> Ray:
    return Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=50.0, pixel_id=(0, 0))


def factor_scene_1d(cls: str, seed: int) -> Scene:
    """Single-ray version: every primitive sits on the ray axis."""
    if cls not in FACTOR_CLASSES:
        raise ValueError(f"unknown factor class {cls!r}")
    pal = factor_palette(seed)
    ray = _ray_default()
    gaussians = []
    surfels = []
    meta: dict[str, Any] = {"class": cls, "seed": int(seed), "palette": pal.to_dict(), "mode": "1d"}
    beta = pal.scale

    def z_gap(sigmas: float) -> float:
        return sigmas * beta

    g1 = make_gaussian((0.0, 0.0, pal.z_base), beta, pal.op_volume, pal.c1, 0)
    g2_sep = make_gaussian((0.0, 0.0, pal.z_base + z_gap(SEPARATED_GAP_SIGMA)), beta, pal.op_volume_2, pal.c2, 1)
    g2_ovl = make_gaussian((0.0, 0.0, pal.z_base + z_gap(OVERLAP_GAP_SIGMA)), beta, pal.op_volume_2, pal.c2, 1)
    surf_in = make_surfel(
        (0.0, 0.0, pal.z_base + z_gap(EVENT_INSIDE_OFFSET_SIGMA)),
        (0.0, 0.0, 1.0),
        pal.surfel_scale_u,
        pal.surfel_scale_v,
        pal.op_surfel,
        pal.c3,
        2,
    )

    if cls == "single_volume":
        gaussians = [g1]
    elif cls == "separated_volumes":
        gaussians = [g1, g2_sep]
    elif cls == "volume_volume_overlap":
        gaussians = [g1, g2_ovl]
    elif cls == "event_inside_volume":
        gaussians = [g1]
        surfels = [surf_in]
    elif cls == "surface_only":
        surfels = [surf_in]
    elif cls == "full_mixed":
        gaussians = [g1, g2_ovl]
        surfels = [surf_in]

    scene = Scene(gaussians_3d=gaussians, surfels_2d=surfels, rays=[ray], name=f"factor_{cls}_1d_{seed}", metadata=meta)
    scene.assign_ids()
    return scene


def factor_scene_2d(cls: str, seed: int, camera: Camera) -> Scene:
    """Image version: same palette, primitives placed near the optical axis."""
    if cls not in FACTOR_CLASSES:
        raise ValueError(f"unknown factor class {cls!r}")
    pal = factor_palette(seed)
    beta = pal.scale
    meta: dict[str, Any] = {
        "class": cls,
        "seed": int(seed),
        "palette": pal.to_dict(),
        "mode": "2d",
        "resolution": [camera.height, camera.width],
    }

    def pos(offset: np.ndarray, z: float) -> tuple[float, float, float]:
        return (float(offset[0]), float(offset[1]), float(z))

    g1 = make_gaussian(pos(pal.offset_1, pal.z_base), beta, pal.op_volume, pal.c1, 0)
    g2_sep = make_gaussian(
        pos(pal.offset_2, pal.z_base + SEPARATED_GAP_SIGMA * beta), beta, pal.op_volume_2, pal.c2, 1
    )
    g2_ovl = make_gaussian(
        pos(pal.offset_2, pal.z_base + OVERLAP_GAP_SIGMA * beta), beta, pal.op_volume_2, pal.c2, 1
    )
    surf_in = make_surfel(
        pos(pal.offset_s, pal.z_base + EVENT_INSIDE_OFFSET_SIGMA * beta),
        (0.05, -0.03, 1.0),
        pal.surfel_scale_u,
        pal.surfel_scale_v,
        pal.op_surfel,
        pal.c3,
        2,
    )

    gaussians = []
    surfels = []
    if cls == "single_volume":
        gaussians = [g1]
    elif cls == "separated_volumes":
        gaussians = [g1, g2_sep]
    elif cls == "volume_volume_overlap":
        gaussians = [g1, g2_ovl]
    elif cls == "event_inside_volume":
        gaussians = [g1]
        surfels = [surf_in]
    elif cls == "surface_only":
        surfels = [surf_in]
    elif cls == "full_mixed":
        gaussians = [g1, g2_ovl]
        surfels = [surf_in]

    scene = Scene(
        gaussians_3d=gaussians, surfels_2d=surfels, rays=camera.rays(), name=f"factor_{cls}_2d_{seed}", metadata=meta
    )
    scene.assign_ids()
    return scene


def factor_expected_intervals(cls: str, seed: int) -> dict[str, Any]:
    """Interval bookkeeping for the report (which factor is actually active)."""
    pal = factor_palette(seed)
    beta = pal.scale
    half = K_SIGMA_INTERVAL * beta
    rows: dict[str, Any] = {"class": cls, "seed": int(seed), "beta": beta, "interval_half_width": half}

    def interval(lo: float, hi: float) -> tuple[float, float]:
        return (lo - half, hi + half)

    a = interval(pal.z_base, pal.z_base)
    if cls == "separated_volumes":
        centre = pal.z_base + SEPARATED_GAP_SIGMA * beta
        rows["centre_gap"] = SEPARATED_GAP_SIGMA * beta
        b = interval(centre, centre)
        rows["interval_overlap"] = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    elif cls in ("volume_volume_overlap", "full_mixed"):
        centre = pal.z_base + OVERLAP_GAP_SIGMA * beta
        rows["centre_gap"] = OVERLAP_GAP_SIGMA * beta
        b = interval(centre, centre)
        rows["interval_overlap"] = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    elif cls == "event_inside_volume":
        offset = EVENT_INSIDE_OFFSET_SIGMA * beta
        rows["event_offset"] = offset
        rows["event_inside_interval"] = bool(a[0] < pal.z_base + offset < a[1])
    elif cls in ("single_volume", "surface_only"):
        rows["interval_overlap"] = 0.0
    return rows
