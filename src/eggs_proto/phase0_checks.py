"""Phase-0 numerical checks, shared by the unit tests and the Phase-0 log.

Each ``check_*`` function returns a dict with the measured value, the threshold
and a ``passed`` flag, so ``results/logs/phase0_tests.json`` can record the
actual numbers instead of a bare "ok".
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.integrate import quad

from .gaussian_math import (
    depth_moment,
    gaussian_1d_parameters,
    overlap_integral_1d,
    pintegral_density,
)
from .render_core import RayBatch, RenderConfig, render_rays, scene_to_tensors
from .scene_gen import make_gaussian, make_surfel
from .types import Gaussian3D, Ray, Scene, Surfel2D

INTEGRAL_TOL = 1e-6
GRADIENT_COS_TOL = 0.99
NO_OVERLAP_TOL = 1e-6
ORACLE_TOL = 1e-5


def _record(name: str, value: float, threshold: float, passed: bool, **extra: Any) -> dict[str, Any]:
    return {"check": name, "value": float(value), "threshold": float(threshold), "passed": bool(passed), **extra}


# --------------------------------------------------------------------------- #
# 1. analytic single-Gaussian integral vs numerical integration
# --------------------------------------------------------------------------- #
def check_analytic_integral(seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    worst = 0.0
    worst_case = None
    for _ in range(20):
        amp = float(rng.uniform(0.5, 4.0))
        mu = float(rng.uniform(-2.0, 2.0))
        beta = float(rng.uniform(0.05, 0.5))
        lo = mu + float(rng.uniform(-6.0, -1.0)) * beta
        hi = mu + float(rng.uniform(1.0, 6.0)) * beta
        analytic = pintegral_density(amp, mu, beta, lo, hi)
        numeric = quad(
            lambda t: amp * np.exp(-((t - mu) ** 2) / (2 * beta**2)),
            lo,
            hi,
            epsabs=1e-14,
            epsrel=1e-13,
            limit=200,
        )[0]
        err = abs(analytic - numeric)
        if err > worst:
            worst = err
            worst_case = {"amp": amp, "mu": mu, "beta": beta, "lo": lo, "hi": hi}
    return _record(
        "analytic_integral_vs_numerical",
        worst,
        INTEGRAL_TOL,
        worst < INTEGRAL_TOL,
        worst_case=worst_case,
    )


def check_depth_moment(seed: int = 1) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(20):
        amp = float(rng.uniform(0.5, 4.0))
        mu = float(rng.uniform(-2.0, 2.0))
        beta = float(rng.uniform(0.05, 0.5))
        lo, hi = mu - 4.0 * beta, mu + 4.0 * beta
        analytic = depth_moment(amp, mu, beta, lo, hi)
        numeric = quad(
            lambda t: t * amp * np.exp(-((t - mu) ** 2) / (2 * beta**2)),
            lo,
            hi,
            epsabs=1e-14,
            epsrel=1e-13,
            limit=200,
        )[0]
        worst = max(worst, abs(analytic - numeric))
    return _record("depth_moment_vs_numerical", worst, INTEGRAL_TOL, worst < INTEGRAL_TOL)


def check_overlap_integral(seed: int = 2) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(20):
        a1 = float(rng.uniform(0.2, 2.0))
        a2 = float(rng.uniform(0.2, 2.0))
        m1 = float(rng.uniform(-1.0, 1.0))
        m2 = float(rng.uniform(-1.0, 1.0))
        b1 = float(rng.uniform(0.05, 0.4))
        b2 = float(rng.uniform(0.05, 0.4))
        analytic = overlap_integral_1d(a1, m1, b1, a2, m2, b2)
        numeric = quad(
            lambda t: a1 * np.exp(-((t - m1) ** 2) / (2 * b1**2))
            * a2 * np.exp(-((t - m2) ** 2) / (2 * b2**2)),
            -20.0,
            20.0,
            epsabs=1e-14,
            epsrel=1e-13,
            limit=400,
        )[0]
        worst = max(worst, abs(analytic - numeric) / max(numeric, 1e-12))
    return _record("overlap_integral_relative_error", worst, INTEGRAL_TOL, worst < INTEGRAL_TOL)


def check_ray_projection(seed: int = 3) -> dict[str, Any]:
    """Projection onto an oblique ray must equal direct 3D density evaluation."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(10):
        mean = rng.uniform(-0.5, 0.5, 3)
        scale = rng.uniform(0.1, 0.4, 3)
        g = make_gaussian(mean, scale, 0.6, (0.2, 0.4, 0.8), 0)
        origin = rng.uniform(-0.5, 0.5, 3)
        direction = rng.uniform(-0.4, 0.4, 3) + np.array([0.0, 0.0, 1.0])
        direction = direction / np.linalg.norm(direction)
        ray = Ray(origin=origin, direction=direction, near=0.01, far=20.0)
        params = g.ray_parameters(ray)
        for t in np.linspace(params.mean_t - 2 * params.std_t, params.mean_t + 2 * params.std_t, 5):
            expected = g.density_at(ray.point(t))
            actual = params.amplitude * np.exp(-((t - params.mean_t) ** 2) / (2 * params.std_t**2))
            worst = max(worst, abs(expected - actual))
    return _record("ray_projection_vs_3d_density", worst, INTEGRAL_TOL, worst < INTEGRAL_TOL)


# --------------------------------------------------------------------------- #
# 2. surfel intersections
# --------------------------------------------------------------------------- #
def _scene_with_surfel() -> tuple[Scene, Surfel2D]:
    surfel = make_surfel(
        center=(0.0, 0.0, 2.0),
        normal=(0.0, 0.0, 1.0),
        scale_u=0.5,
        scale_v=0.5,
        opacity=0.7,
        color=(0.9, 0.2, 0.1),
        primitive_id=0,
    )
    scene = Scene(surfels_2d=[surfel], rays=[])
    return scene, surfel


def check_surfel_orthogonal() -> dict[str, Any]:
    _, surfel = _scene_with_surfel()
    ray = Ray(origin=np.array([0.0, 0.0, 0.0]), direction=np.array([0.0, 0.0, 1.0]), near=0.01, far=10.0)
    inter = surfel.intersect_ray(ray)
    err_t = abs(inter.t - 2.0)
    err_uv = abs(inter.u_coord) + abs(inter.v_coord)
    err_alpha = abs(inter.alpha - 0.7)
    worst = max(err_t, err_uv, err_alpha)
    return _record("surfel_orthogonal_incidence", worst, 1e-9, worst < 1e-9, t=inter.t, alpha=inter.alpha)


def check_surfel_oblique() -> dict[str, Any]:
    """Oblique incidence: hit the surfel centre, then compare against closed-form geometry."""
    _, surfel = _scene_with_surfel()
    theta = np.deg2rad(35.0)
    direction = np.array([np.sin(theta), 0.0, np.cos(theta)])
    distance = 2.0
    origin = surfel.center - distance * direction
    ray = Ray(origin=origin, direction=direction, near=0.01, far=10.0)
    inter = surfel.intersect_ray(ray)
    expected_t = float((surfel.center - origin) @ surfel.normal) / float(surfel.normal @ direction)
    err_t = abs(inter.t - expected_t)
    err_uv = abs(inter.u_coord) + abs(inter.v_coord)  # centre hit -> zero tangential offset
    err_alpha = abs(inter.alpha - surfel.opacity)     # footprint == 1 at the centre
    err_cos = abs(inter.cos_angle - abs(np.cos(theta)))
    # off-centre hit: alpha must equal opacity * footprint (footprint formula, not a guess)
    off_ray = Ray(origin=origin, direction=direction + np.array([0.0, 0.25, 0.0]), near=0.01, far=10.0)
    off = surfel.intersect_ray(off_ray)
    expected_footprint = float(np.exp(-0.5 * ((off.u_coord / surfel.scale_u) ** 2 + (off.v_coord / surfel.scale_v) ** 2)))
    err_off = abs(off.alpha - surfel.opacity * expected_footprint)
    worst = max(err_t, err_uv, err_alpha, err_cos, err_off)
    return _record(
        "surfel_oblique_incidence",
        worst,
        1e-9,
        worst < 1e-9,
        t=inter.t,
        cos=inter.cos_angle,
        alpha=inter.alpha,
        off_centre_footprint=expected_footprint,
    )


def check_surfel_behind_camera() -> dict[str, Any]:
    _, surfel = _scene_with_surfel()
    ray = Ray(origin=np.array([0.0, 0.0, 0.0]), direction=np.array([0.0, 0.0, -1.0]), near=0.01, far=10.0)
    inter = surfel.intersect_ray(ray)
    return _record(
        "surfel_behind_camera_returns_none", 0.0 if inter is None else 1.0, 1.0, inter is None
    )


def check_surfel_parallel() -> dict[str, Any]:
    _, surfel = _scene_with_surfel()
    ray = Ray(origin=np.zeros(3), direction=np.array([1.0, 0.0, 0.0]), near=0.01, far=10.0)
    inter = surfel.intersect_ray(ray)
    return _record(
        "surfel_parallel_returns_none", 0.0 if inter is None else 1.0, 1.0, inter is None
    )


# --------------------------------------------------------------------------- #
# 3. compositing identities
# --------------------------------------------------------------------------- #
def _two_layer_scene(opacity: float) -> Scene:
    g1 = make_gaussian((0.0, 0.0, 1.5), 0.15, opacity, (1.0, 0.0, 0.0), 0)
    g2 = make_gaussian((0.0, 0.0, 2.2), 0.15, opacity, (0.0, 0.0, 1.0), 1)
    ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=20.0)
    return Scene(gaussians_3d=[g1, g2], rays=[ray])


def check_zero_opacity() -> dict[str, Any]:
    scene = _two_layer_scene(0.0)
    cfg = RenderConfig()
    for mode in ("fast", "oracle", "adaptive"):
        out = render_rays(scene, RayBatch.from_rays(scene.rays, cfg), mode, cfg)
        err = max(
            float(np.max(np.abs(out.color.numpy()))),
            abs(float(out.transmittance[0]) - 1.0),
        )
        if err > 1e-12:
            return _record(f"zero_opacity_{mode}", err, 1e-12, False)
    return _record("zero_opacity_identity", 0.0, 1e-12, True)


def check_full_opacity() -> dict[str, Any]:
    g1 = make_gaussian((0.0, 0.0, 1.5), 0.15, 0.999999, (1.0, 0.0, 0.0), 0)
    g2 = make_gaussian((0.0, 0.0, 2.2), 0.15, 0.999999, (0.0, 0.0, 1.0), 1)
    ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=20.0)
    scene = Scene(gaussians_3d=[g1, g2], rays=[ray])
    cfg = RenderConfig()
    out = render_rays(scene, RayBatch.from_rays(scene.rays, cfg), "oracle", cfg)
    trans = float(out.transmittance[0])
    color = out.color.numpy()[0]
    err = max(trans, abs(color[0] - 1.0), abs(color[2]))
    return _record("full_opacity_occludes_background", err, 1e-4, err < 1e-4, transmittance=trans)


def check_no_overlap_fast_vs_oracle() -> dict[str, Any]:
    cfg = RenderConfig()
    worst = 0.0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        gs = []
        z = 1.4
        for i in range(3):
            gs.append(
                make_gaussian(
                    (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), z),
                    0.12,
                    rng.uniform(0.2, 0.8),
                    rng.uniform(0.0, 1.0, 3),
                    i,
                )
            )
            z += 10.0 * 0.12  # 10 sigma apart -> no interval overlap
        ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=50.0)
        scene = Scene(gaussians_3d=gs, rays=[ray])
        batch = RayBatch.from_rays([ray], cfg)
        fast = render_rays(scene, batch, "fast", cfg)
        oracle = render_rays(scene, batch, "oracle", cfg)
        worst = max(
            worst,
            float(np.max(np.abs(fast.color.numpy() - oracle.color.numpy()))),
            abs(float(fast.transmittance[0]) - float(oracle.transmittance[0])),
        )
    return _record("no_overlap_fast_vs_oracle", worst, 1e-4, worst < 1e-4)


def check_alpha_range() -> dict[str, Any]:
    cfg = RenderConfig()
    worst = 0.0
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        gs = [
            make_gaussian(
                (rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(1.0, 3.0)),
                rng.uniform(0.05, 0.3),
                rng.uniform(0.0, 1.0),
                rng.uniform(0.0, 1.0, 3),
                i,
            )
            for i in range(5)
        ]
        ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=20.0)
        scene = Scene(gaussians_3d=gs, rays=[ray])
        batch = RayBatch.from_rays([ray], cfg)
        for mode in ("fast", "oracle", "adaptive"):
            out = render_rays(scene, batch, mode, cfg)
            color = out.color.numpy()[0]
            trans = float(out.transmittance[0])
            weights = out.weights.numpy()[0]
            worst = max(
                worst,
                float(np.max(np.clip(color, 0.0, 1.0) - color)),
                float(np.max(np.clip(-color, 0.0, 1.0))),
                max(0.0, -trans),
                max(0.0, trans - 1.0),
                float(np.max(np.clip(-weights, 0.0, 1.0))),
            )
    return _record("alpha_compositing_in_range", worst, 1e-12, worst < 1e-12)


# --------------------------------------------------------------------------- #
# 4. gradients
# --------------------------------------------------------------------------- #
def _gradient_scene(seed: int = 0) -> Scene:
    rng = np.random.default_rng(seed)
    gs = [
        make_gaussian(
            (rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(1.6, 2.2)),
            rng.uniform(0.08, 0.18),
            rng.uniform(0.3, 0.8),
            rng.uniform(0.0, 1.0, 3),
            i,
        )
        for i in range(2)
    ]
    surf = make_surfel(
        center=(0.02, -0.01, 1.9),
        normal=(0.1, -0.05, 1.0),
        scale_u=0.3,
        scale_v=0.3,
        opacity=0.5,
        color=(0.2, 0.7, 0.9),
        primitive_id=2,
    )
    rays = [
        Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=20.0, pixel_id=(0, 0)),
        Ray(origin=np.zeros(3), direction=np.array([0.1, 0.05, 1.0]), near=0.05, far=20.0, pixel_id=(0, 1)),
    ]
    return Scene(gaussians_3d=gs, surfels_2d=[surf], rays=rays)


def _loss_from_params(params, batch, mode: str, cfg: RenderConfig) -> Any:
    import torch

    out = render_rays(Scene(), batch, mode, cfg, tensors=params.scene_tensors())
    return (out.color.sum() + out.depth.sum() + out.transmittance.sum())


def check_gradients(seed: int = 0) -> dict[str, Any]:
    """Finite-difference vs autograd gradient cosine similarity per renderer."""
    import torch

    from .optimization import TorchScene

    scene = _gradient_scene(seed)
    cfg = RenderConfig(gl_nodes=16, ray_chunk=8, dtype="float64")
    batch = RayBatch.from_rays(scene.rays, cfg)
    results: dict[str, Any] = {}
    worst = 1.0
    for mode in ("fast", "oracle", "adaptive"):
        params = TorchScene(scene, dtype="float64")
        loss = _loss_from_params(params, batch, mode, cfg)
        loss.backward()
        autograd = np.concatenate(
            [p.grad.detach().numpy().reshape(-1).copy() for p in params.parameters() if p.grad is not None]
        )
        fd = np.zeros_like(autograd)
        eps = 1e-6
        offset = 0
        for p in params.parameters():
            flat = p.detach().numpy().reshape(-1).copy()
            for k in range(flat.size):
                original = flat[k]
                flat[k] = original + eps
                p.data = torch.as_tensor(flat.reshape(p.shape), dtype=p.dtype)
                lp = float(_loss_from_params(params, batch, mode, cfg))
                flat[k] = original - eps
                p.data = torch.as_tensor(flat.reshape(p.shape), dtype=p.dtype)
                lm = float(_loss_from_params(params, batch, mode, cfg))
                flat[k] = original
                p.data = torch.as_tensor(flat.reshape(p.shape), dtype=p.dtype)
                fd[offset + k] = (lp - lm) / (2 * eps)
            offset += flat.size
        cos = float(
            np.dot(autograd, fd) / (np.linalg.norm(autograd) * np.linalg.norm(fd) + 1e-30)
        )
        results[mode] = {"cosine": cos, "n_params": int(autograd.size)}
        worst = min(worst, cos)
    return _record(
        "finite_difference_vs_autograd_cosine",
        worst,
        GRADIENT_COS_TOL,
        worst >= GRADIENT_COS_TOL,
        per_renderer=results,
    )


def check_renderer_gradient_consistency(seed: int = 0) -> dict[str, Any]:
    """Cosine similarity of the loss gradient between renderers (same parameters)."""
    from .optimization import TorchScene, gradient_cosine, gradient_vector

    scene = _gradient_scene(seed)
    cfg = RenderConfig(gl_nodes=16, ray_chunk=8, dtype="float64")
    batch = RayBatch.from_rays(scene.rays, cfg)

    gt_like = None
    grads = {}
    for mode in ("fast", "oracle", "adaptive"):
        params = TorchScene(scene, dtype="float64")
        out = render_rays(Scene(), batch, mode, cfg, tensors=params.scene_tensors())
        loss = out.color.sum() + out.depth.sum()
        loss.backward()
        grads[mode] = [p.grad.detach().reshape(-1).clone() for p in params.parameters() if p.grad is not None]

    def cos(a, b):
        va = np.concatenate([t.numpy() for t in a])
        vb = np.concatenate([t.numpy() for t in b])
        return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-30))

    fast_vs_oracle = cos(grads["fast"], grads["oracle"])
    adaptive_vs_oracle = cos(grads["adaptive"], grads["oracle"])
    worst = min(fast_vs_oracle, adaptive_vs_oracle)
    return _record(
        "renderer_gradient_cosine_vs_oracle",
        worst,
        0.9,
        worst >= 0.9,
        fast_vs_oracle=fast_vs_oracle,
        adaptive_vs_oracle=adaptive_vs_oracle,
    )


# --------------------------------------------------------------------------- #
# 5. oracle implementation vs SciPy adaptive quadrature
# --------------------------------------------------------------------------- #
def check_oracle_vs_scipy(seed: int = 0) -> dict[str, Any]:
    from .oracle_renderer import render_ray_reference

    cfg = RenderConfig(gl_nodes=16, ray_chunk=8, dtype="float64")
    worst_color = 0.0
    worst_depth = 0.0
    worst_trans = 0.0
    for s in range(5):
        scene = _gradient_scene(seed + s)
        batch = RayBatch.from_rays(scene.rays, cfg)
        out = render_rays(scene, batch, "oracle", cfg)
        for idx, ray in enumerate(scene.rays):
            ref = render_ray_reference(scene, ray, cfg)
            worst_color = max(
                worst_color, float(np.max(np.abs(out.color.numpy()[idx] - ref.color)))
            )
            worst_depth = max(worst_depth, abs(float(out.depth[idx]) - ref.depth))
            worst_trans = max(worst_trans, abs(float(out.transmittance[idx]) - ref.transmittance))
    worst = max(worst_color, worst_depth, worst_trans)
    return _record(
        "batched_oracle_vs_scipy_reference",
        worst,
        ORACLE_TOL,
        worst < ORACLE_TOL,
        color=worst_color,
        depth=worst_depth,
        transmittance=worst_trans,
    )


def check_adaptive_vs_oracle_high_risk(seed: int = 0) -> dict[str, Any]:
    """When everything overlaps, adaptive (risky path) must reproduce the oracle."""
    cfg = RenderConfig(gl_nodes=16, ray_chunk=8)
    worst = 0.0
    for s in range(5):
        rng = np.random.default_rng(seed + s)
        gs = [
            make_gaussian(
                (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 2.0 + rng.uniform(-0.02, 0.02)),
                0.12,
                rng.uniform(0.4, 0.9),
                rng.uniform(0.0, 1.0, 3),
                i,
            )
            for i in range(3)
        ]
        ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=20.0)
        scene = Scene(gaussians_3d=gs, rays=[ray])
        batch = RayBatch.from_rays([ray], cfg)
        adaptive = render_rays(scene, batch, "adaptive", cfg)
        oracle = render_rays(scene, batch, "oracle", cfg)
        worst = max(
            worst,
            float(np.max(np.abs(adaptive.color.numpy() - oracle.color.numpy()))),
            abs(float(adaptive.depth[0]) - float(oracle.depth[0])),
            abs(float(adaptive.transmittance[0]) - float(oracle.transmittance[0])),
        )
    return _record("adaptive_reproduces_oracle_on_high_risk", worst, 1e-4, worst < 1e-4)


ALL_CHECKS: dict[str, Callable[[], dict[str, Any]]] = {
    "analytic_integral": check_analytic_integral,
    "depth_moment": check_depth_moment,
    "overlap_integral": check_overlap_integral,
    "ray_projection": check_ray_projection,
    "surfel_orthogonal": check_surfel_orthogonal,
    "surfel_oblique": check_surfel_oblique,
    "surfel_behind_camera": check_surfel_behind_camera,
    "surfel_parallel": check_surfel_parallel,
    "zero_opacity": check_zero_opacity,
    "full_opacity": check_full_opacity,
    "no_overlap": check_no_overlap_fast_vs_oracle,
    "alpha_range": check_alpha_range,
    "gradients": check_gradients,
    "gradient_consistency": check_renderer_gradient_consistency,
    "oracle_vs_scipy": check_oracle_vs_scipy,
    "adaptive_high_risk": check_adaptive_vs_oracle_high_risk,
}


def run_all() -> dict[str, Any]:
    results = {}
    for name, fn in ALL_CHECKS.items():
        try:
            results[name] = fn()
        except Exception as exc:  # pragma: no cover
            results[name] = {"check": name, "passed": False, "error": repr(exc)}
    return {
        "checks": results,
        "all_passed": bool(all(r.get("passed", False) for r in results.values())),
    }
