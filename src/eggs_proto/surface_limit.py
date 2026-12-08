"""Analytic surface-limit references (v0.4).

Two independent surface references are implemented:

``slab``
    The ``h -> 0`` limit of the *same* continuous density: a thin absorbing
    layer whose optical depth is ``Omega * footprint / |cos|``.  This is the
    limit the continuous renderer must converge to, and it is computed here in
    closed form (no quadrature, no panel machinery).

``surfel``
    The EGGS / 2DGS surface-event convention (``types.Surfel2D``): ``alpha =
    opacity * footprint`` with *no* ``1/cos`` factor.  It agrees with ``slab`` at
    normal incidence and differs at grazing angles by construction, so the
    difference is reported as a *convention* gap, not as a renderer error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .continuous_math import surface_limit_optical_depth
from .continuous_types import ContinuousGaussian, ContinuousScene
from .types import Ray, Surfel2D

EPS = 1e-12


@dataclass
class SurfaceResult:
    color: np.ndarray
    transmittance: float
    depth_center: float
    depth_emission: float
    normal: np.ndarray
    weights: np.ndarray
    event_times: np.ndarray


def _event_alpha(alpha: np.ndarray) -> np.ndarray:
    return np.clip(alpha, 0.0, 1.0 - 1e-12)


def _composite(
    times: np.ndarray, alphas: np.ndarray, colors: np.ndarray, normals: np.ndarray
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Front-to-back compositing of delta events sorted by depth."""
    if times.size == 0:
        return np.zeros(3), 1.0, 0.0, np.zeros(3), np.zeros(0)
    order = np.argsort(times)
    times = times[order]
    alphas = _event_alpha(alphas[order])
    colors = colors[order]
    normals = normals[order]
    one_minus = 1.0 - alphas
    cum = np.cumprod(one_minus)
    t_before = np.concatenate([[1.0], cum[:-1]])
    w = t_before * alphas
    color = (w[:, None] * colors).sum(axis=0)
    trans = float(cum[-1])
    wsum = float(w.sum())
    depth = float(w @ times / wsum) if wsum > EPS else 0.0
    normal = (w[:, None] * normals).sum(axis=0)
    nlen = float(np.linalg.norm(normal))
    normal = normal / nlen if nlen > EPS else np.zeros(3)
    return color, trans, depth, normal, w


def slab_surface_render(
    primitives: Sequence[ContinuousGaussian], ray: Ray
) -> SurfaceResult:
    """Closed-form ``h -> 0`` surface oracle of the continuous family."""
    times = []
    alphas = []
    colors = []
    normals = []
    for prim in primitives:
        params = prim.ray_parameters(ray)
        if params.cos_angle <= 1e-9 or not ray.contains(params.mu_t):
            continue
        depth = surface_limit_optical_depth(prim.omega, params.footprint, params.cos_angle)
        alpha = 1.0 if depth == np.inf else float(-np.expm1(-depth))
        if alpha <= EPS or not np.isfinite(params.mu_t):
            continue
        times.append(params.mu_t)
        alphas.append(alpha)
        colors.append(prim.color)
        normals.append(prim.normal)
    color, trans, depth_c, normal, _w = _composite(
        np.asarray(times), np.asarray(alphas), np.asarray(colors).reshape(-1, 3),
        np.asarray(normals).reshape(-1, 3),
    )
    return SurfaceResult(
        color=color, transmittance=trans, depth_center=depth_c, depth_emission=depth_c,
        normal=normal, weights=_w, event_times=np.asarray(times),
    )


def surfel_from_continuous(prim: ContinuousGaussian) -> Surfel2D:
    """EGGS-style 2D surfel with the same footprint and integrated opacity."""
    return Surfel2D(
        center=prim.center.copy(),
        tangent_u=prim.tangent_u.copy(),
        tangent_v=prim.tangent_v.copy(),
        scale_u=prim.scale_u,
        scale_v=prim.scale_v,
        opacity=float(1.0 - np.exp(-prim.omega)),
        color=prim.color.copy(),
        primitive_id=prim.primitive_id,
        normal=prim.normal.copy(),
    )


def surfel_surface_render(
    primitives: Sequence[ContinuousGaussian], ray: Ray
) -> SurfaceResult:
    """EGGS / 2DGS surface-event oracle (no ``1/cos`` grazing factor)."""
    times, alphas, colors, normals = [], [], [], []
    for prim in primitives:
        inter = surfel_from_continuous(prim).intersect_ray(ray)
        if inter is None or inter.alpha <= EPS:
            continue
        times.append(inter.t)
        alphas.append(inter.alpha)
        colors.append(prim.color)
        normals.append(prim.normal)
    color, trans, depth_c, normal, w = _composite(
        np.asarray(times), np.asarray(alphas), np.asarray(colors).reshape(-1, 3),
        np.asarray(normals).reshape(-1, 3),
    )
    return SurfaceResult(
        color=color, transmittance=trans, depth_center=depth_c, depth_emission=depth_c,
        normal=normal, weights=w, event_times=np.asarray(times),
    )


def flat_slab_render(
    primitives: Sequence[ContinuousGaussian], ray: Ray
) -> SurfaceResult:
    """Analytic thin-slab oracle for a *flat* layer: exact at grazing angles too."""
    return slab_surface_render([p.with_thickness(1e-12) for p in primitives], ray)


# --------------------------------------------------------------------------- #
# limit error metrics
# --------------------------------------------------------------------------- #
def limit_errors(
    continuous: dict[str, np.ndarray],
    surface: SurfaceResult,
) -> dict[str, float]:
    """Per-ray difference between a continuous render and the surface limit."""
    return {
        "alpha_error": float(abs((1.0 - float(continuous["transmittance"]))
                                 - (1.0 - surface.transmittance))),
        "color_error": float(np.linalg.norm(np.asarray(continuous["color"]) - surface.color)),
        "depth_center_error": float(abs(float(continuous["depth_center"]) - surface.depth_center)),
        "depth_emission_error": float(abs(float(continuous["depth_emission"]) - surface.depth_emission)),
        "normal_error_deg": float(np.degrees(np.arccos(np.clip(
            float(np.dot(np.asarray(continuous["normal"]), surface.normal)), -1.0, 1.0)))),
    }


def ray_angle_deg(prim: ContinuousGaussian, ray: Ray) -> float:
    """Angle between the ray and the primitive normal (0 = head-on)."""
    cos = abs(float(np.asarray(prim.normal) @ np.asarray(ray.direction)))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def cone_rays_about_normal(
    prim: ContinuousGaussian,
    angle_deg: float,
    count: int = 5,
    distance: float = 1.0,
    near: float = 0.05,
    far: float = 50.0,
    seed: int = 0,
) -> list[Ray]:
    """Rays hitting the primitive centre under a prescribed angle to its normal."""
    rng = np.random.default_rng(seed)
    n = np.asarray(prim.normal, dtype=np.float64)
    u = np.asarray(prim.tangent_u, dtype=np.float64)
    v = np.asarray(prim.tangent_v, dtype=np.float64)
    theta = np.radians(float(angle_deg))
    rays: list[Ray] = []
    for i in range(count):
        phi = 2.0 * np.pi * (i / count) + rng.normal(0.0, 0.05)
        d = np.sin(theta) * (np.cos(phi) * u + np.sin(phi) * v) + np.cos(theta) * n
        d = d / np.linalg.norm(d)
        # start behind the primitive along -d so that the centre is at t = distance
        origin = prim.center - distance * d
        rays.append(Ray(origin=origin, direction=d, near=near, far=far,
                        pixel_id=(i // 5, i % 5)))
    return rays


__all__ = [
    "SurfaceResult", "slab_surface_render", "surfel_surface_render", "flat_slab_render",
    "limit_errors", "ray_angle_deg", "cone_rays_about_normal", "surfel_from_continuous",
]
