"""Oracle renderer: high-precision mixed surface/volume path integral.

Two implementations are provided:

``render_ray_reference``
    Pure NumPy/SciPy, float64, adaptive Gauss-Kronrod (``scipy.integrate.quad``)
    per panel between surface events.  It doubles as the numerical reference
    for the batched torch oracle and records the number of integrand
    evaluations.

``OracleRenderer``
    The batched implementation from :mod:`eggs_proto.render_core` (float64,
    fixed-order Gauss-Legendre panels), used everywhere the oracle is needed at
    image scale.  Its convergence with respect to panel/node count is verified
    against the SciPy reference in ``tests/test_gaussian_integral.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.special import erf

from .gaussian_math import SQRT2, SQRT_PI_2, alpha_from_optical_depth
from .render_core import RayBatch, RenderConfig, RenderOutput, render_rays, scene_to_tensors
from .types import CompositingResult, Ray, Scene

EPS = 1e-300


def _surface_list(scene: Scene, ray: Ray) -> list[tuple[float, float, np.ndarray, np.ndarray, int]]:
    events = []
    for surfel in scene.surfels_2d:
        ev = surfel.event(ray)
        if ev is not None and ev.alpha > 0.0:
            events.append((ev.t, ev.alpha, ev.color, ev.normal, ev.primitive_id))
    events.sort(key=lambda e: e[0])
    return events


def _volume_params(scene: Scene, ray: Ray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(amp, mu, beta, color, prim_id)`` arrays of the ray-active Gaussians."""
    amps, mus, betas, colors, ids = [], [], [], [], []
    for g in scene.gaussians_3d:
        p = g.ray_parameters(ray)
        if p.amplitude <= 0.0:
            continue
        if p.mean_t + 12.0 * p.std_t < ray.near or p.mean_t - 12.0 * p.std_t > ray.far:
            continue
        amps.append(p.amplitude)
        mus.append(p.mean_t)
        betas.append(p.std_t)
        colors.append(g.color[0])
        ids.append(g.primitive_id)
    if not amps:
        return (
            np.zeros(0),
            np.zeros(0),
            np.zeros(0),
            np.zeros((0, 3)),
            np.zeros(0, dtype=int),
        )
    return (
        np.asarray(amps),
        np.asarray(mus),
        np.asarray(betas),
        np.asarray(colors),
        np.asarray(ids, dtype=int),
    )


def _optical_depth(t: float, amps: np.ndarray, mus: np.ndarray, betas: np.ndarray) -> float:
    if amps.size == 0:
        return 0.0
    z = (t - mus) / (SQRT2 * betas)
    return float(np.sum(amps * betas * SQRT_PI_2 * (1.0 + erf(z))))


def _surface_before(
    t: float, events: list[tuple[float, float, np.ndarray, np.ndarray, int]], inclusive: bool = True
) -> float:
    factor = 1.0
    for t_k, alpha_k, *_ in events:
        if (t_k <= t + 1e-12) if inclusive else (t_k < t - 1e-12):
            factor *= 1.0 - alpha_k
    return float(factor)


def render_ray_reference(
    scene: Scene, ray: Ray, cfg: RenderConfig | None = None
) -> CompositingResult:
    """Adaptive-quadrature mixed surface/volume integral for a single ray."""
    cfg = cfg or RenderConfig()
    amps, mus, betas, colors, vol_ids = _volume_params(scene, ray)
    events = _surface_list(scene, ray)

    boundaries = [ray.near, *[e[0] for e in events], ray.far]
    boundaries = sorted(boundaries)

    integral = np.zeros(3, dtype=np.float64)
    depth_integral = 0.0
    weight_volume = 0.0
    neval = 0

    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if hi <= lo:
            continue
        t_pre = _surface_before(lo, events)

        def integrand(t: float, lo=lo, t_pre=t_pre) -> np.ndarray:
            if amps.size == 0:
                return np.zeros(3, dtype=np.float64)
            sigma = amps * np.exp(-0.5 * ((t - mus) / betas) ** 2)
            trans = np.exp(-_optical_depth(t, amps, mus, betas)) * t_pre
            return trans * np.sum(sigma[:, None] * colors, axis=0)

        for axis in range(3):
            val, err = quad(
                lambda t, axis=axis: float(integrand(t)[axis]),  # type: ignore[misc]
                lo,
                hi,
                epsabs=1e-13,
                epsrel=1e-12,
                limit=400,
                full_output=0,
            )
            integral[axis] += val

        def weight_integrand(t: float, lo=lo, t_pre=t_pre) -> float:
            if amps.size == 0:
                return 0.0
            sigma = float(np.sum(amps * np.exp(-0.5 * ((t - mus) / betas) ** 2)))
            return float(np.exp(-_optical_depth(t, amps, mus, betas)) * t_pre * sigma)

        def depth_integrand(t: float, lo=lo, t_pre=t_pre) -> float:
            if amps.size == 0:
                return 0.0
            sigma = float(np.sum(amps * np.exp(-0.5 * ((t - mus) / betas) ** 2)))
            return float(np.exp(-_optical_depth(t, amps, mus, betas)) * t_pre * sigma * t)

        w_val, w_err, w_info = quad(
            weight_integrand, lo, hi, epsabs=1e-13, epsrel=1e-12, limit=400, full_output=1
        )
        d_val, d_err, d_info = quad(
            depth_integrand, lo, hi, epsabs=1e-12, epsrel=1e-12, limit=400, full_output=1
        )
        neval += w_info["neval"] + d_info["neval"]
        weight_volume += w_val
        depth_integral += d_val

    # surface (delta) contributions
    color_surface = np.zeros(3)
    depth_surface_num = 0.0
    weight_surface = 0.0
    normal_surface = np.zeros(3)
    for t_k, alpha_k, color_k, normal_k, _ in events:
        trans = np.exp(-_optical_depth(t_k, amps, mus, betas)) * _surface_before(t_k, events, inclusive=False)
        w = alpha_k * trans
        color_surface += w * color_k
        depth_surface_num += w * t_k
        weight_surface += w
        normal_surface += w * normal_k

    total_optical = float(np.sum(amps * np.sqrt(2 * np.pi) * betas)) if amps.size else 0.0
    surf_factor = float(np.prod([1.0 - a for _, a, *_ in events])) if events else 1.0
    trans_final = float(np.exp(-total_optical)) * surf_factor
    weight_sum = weight_volume + weight_surface
    depth = (depth_integral + depth_surface_num) / weight_sum if weight_sum > 1e-300 else 0.0
    color = integral + color_surface
    normal = normal_surface
    if np.linalg.norm(normal) < 1e-12:
        normal_out = None
    else:
        normal_out = normal / np.linalg.norm(normal)

    primitive_ids = np.concatenate([vol_ids, np.asarray([e[4] for e in events], dtype=int)])
    return CompositingResult(
        color=color,
        depth=float(depth),
        normal=normal_out,
        transmittance=trans_final,
        per_primitive_weights=np.zeros(len(scene.primitives)),
        risk_score=0.0,
        num_expensive_operations=int(neval),
        renderer_name="oracle_reference_scipy",
        alpha_coverage=float(1.0 - trans_final),
        expensive=True,
        num_components=1,
        num_expensive_components=1,
        num_quadrature_samples=int(neval),
        primitive_ids=primitive_ids,
    )


@dataclass
class OracleRenderer:
    """Batched float64 oracle (Gauss-Legendre panels, exact analytic optical depth)."""

    config: RenderConfig

    def __post_init__(self) -> None:
        self.config.dtype = "float64"

    def render_batch(self, scene: Scene, batch: RayBatch, chunk: int | None = None) -> RenderOutput:
        return render_rays(scene, batch, "oracle", self.config, chunk=chunk)

    def render_scene(self, scene: Scene) -> RenderOutput:
        batch = RayBatch.from_rays(scene.rays, self.config)
        return self.render_batch(scene, batch)

    def render_ray(self, scene: Scene, ray: Ray) -> CompositingResult:
        out = self.render_batch(scene, RayBatch.from_rays([ray], self.config))
        return render_output_to_result(scene, out, 0, "oracle")


def render_output_to_result(
    scene: Scene, out: RenderOutput, index: int, renderer_name: str
) -> CompositingResult:
    """Convert one entry of a batched :class:`RenderOutput` into a ``CompositingResult``."""
    normal = out.normal[index].detach().cpu().numpy().copy()
    if float(np.linalg.norm(normal)) < 1e-8:
        normal_out = None
    else:
        normal_out = normal / float(np.linalg.norm(normal))
    return CompositingResult(
        color=out.color[index].detach().cpu().numpy().copy(),
        depth=float(out.depth[index].detach().cpu().numpy()),
        normal=normal_out,
        transmittance=float(out.transmittance[index].detach().cpu().numpy()),
        per_primitive_weights=out.weights[index].detach().cpu().numpy().copy(),
        risk_score=float(out.risk[index].detach().cpu().numpy()),
        num_expensive_operations=int(out.n_samples[index].detach().cpu().numpy()),
        renderer_name=renderer_name,
        alpha_coverage=float(1.0 - out.transmittance[index].detach().cpu().numpy()),
        expensive=bool(out.expensive[index].detach().cpu().numpy()),
        num_components=int(out.n_components[index].detach().cpu().numpy()),
        num_expensive_components=int(out.n_expensive_components[index].detach().cpu().numpy()),
        num_quadrature_samples=int(out.n_samples[index].detach().cpu().numpy()),
        primitive_ids=np.asarray([p.primitive_id for p in scene.primitives], dtype=np.int64),
    )


def tolerance_sweep(
    scene: Scene,
    ray: Ray,
    tolerances: list[float],
) -> list[dict[str, Any]]:
    """Record the oracle colour as a function of the SciPy absolute tolerance."""
    amps, mus, betas, colors, _ = _volume_params(scene, ray)
    events = _surface_list(scene, ray)
    boundaries = sorted([ray.near, *[e[0] for e in events], ray.far])
    rows = []
    for tol in tolerances:
        color = np.zeros(3)
        neval = 0
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            if hi <= lo:
                continue
            t_pre = _surface_before(lo, events)

            def integrand(t: float, t_pre=t_pre) -> np.ndarray:
                if amps.size == 0:
                    return np.zeros(3)
                sigma = amps * np.exp(-0.5 * ((t - mus) / betas) ** 2)
                return np.exp(-_optical_depth(t, amps, mus, betas)) * t_pre * np.sum(sigma[:, None] * colors, axis=0)

            for axis in range(3):
                val, err = quad(
                    lambda t, axis=axis: float(integrand(t)[axis]), lo, hi, epsabs=tol, epsrel=1e-13,
                    limit=400, full_output=0,
                )
                color[axis] += val
                neval += 1
        for t_k, alpha_k, color_k, *_ in events:
            trans = np.exp(-_optical_depth(t_k, amps, mus, betas)) * _surface_before(t_k, events, inclusive=False)
            color += alpha_k * trans * color_k
        rows.append({"tolerance": tol, "color": color.tolist()})
    return rows
