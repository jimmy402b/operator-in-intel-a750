"""Phase 0 numerical tests: compositing identities and oracle agreement."""

from __future__ import annotations

import numpy as np
import pytest

from eggs_proto.eggs_renderer import first_order_weights
from eggs_proto.render_core import RayBatch, RenderConfig, render_rays
from eggs_proto.scene_gen import make_gaussian, make_surfel
from eggs_proto.types import Ray, Scene


def _config(**kwargs) -> RenderConfig:
    params = dict(gl_nodes=6, ray_chunk=64, dtype="float64")
    params.update(kwargs)
    return RenderConfig(**params)


def _two_layer(opacity: float) -> Scene:
    g1 = make_gaussian((0.0, 0.0, 1.5), 0.15, opacity, (1.0, 0.0, 0.0), 0)
    g2 = make_gaussian((0.0, 0.0, 2.2), 0.15, opacity, (0.0, 0.0, 1.0), 1)
    ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=20.0, pixel_id=(0, 0))
    return Scene(gaussians_3d=[g1, g2], rays=[ray])


def test_zero_opacity_identity():
    scene = _two_layer(0.0)
    cfg = _config()
    batch = RayBatch.from_rays(scene.rays, cfg)
    for mode in ("fast", "oracle", "adaptive"):
        out = render_rays(scene, batch, mode, cfg)
        assert np.max(np.abs(out.color.numpy())) < 1e-12
        assert abs(float(out.transmittance[0]) - 1.0) < 1e-12


def test_full_opacity_occlusion():
    scene = _two_layer(0.999999)
    cfg = _config()
    out = render_rays(scene, RayBatch.from_rays(scene.rays, cfg), "oracle", cfg)
    assert float(out.transmittance[0]) < 1e-4
    color = out.color.numpy()[0]
    assert abs(color[0] - 1.0) < 1e-3 and abs(color[2]) < 1e-3


def test_no_overlap_fast_matches_oracle():
    rng = np.random.default_rng(0)
    cfg = _config()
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
        z += 10.0 * 0.12
    ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=50.0, pixel_id=(0, 0))
    scene = Scene(gaussians_3d=gs, rays=[ray])
    batch = RayBatch.from_rays([ray], cfg)
    fast = render_rays(scene, batch, "fast", cfg)
    oracle = render_rays(scene, batch, "oracle", cfg)
    assert np.max(np.abs(fast.color.numpy() - oracle.color.numpy())) < 1e-4
    assert abs(float(fast.transmittance[0]) - float(oracle.transmittance[0])) < 1e-6


def test_alpha_range_and_weight_sum():
    rng = np.random.default_rng(11)
    cfg = _config()
    for seed in range(5):
        r = np.random.default_rng(seed)
        gs = [
            make_gaussian(
                (r.uniform(-0.2, 0.2), r.uniform(-0.2, 0.2), r.uniform(1.0, 3.0)),
                r.uniform(0.05, 0.3),
                r.uniform(0.0, 1.0),
                r.uniform(0.0, 1.0, 3),
                i,
            )
            for i in range(4)
        ]
        surf = make_surfel((0.05, -0.02, 1.8), (0.1, 0.0, 1.0), 0.4, 0.4, 0.6, (0.3, 0.9, 0.2), 4)
        ray = Ray(origin=np.zeros(3), direction=np.array([0.02, 0.01, 1.0]), near=0.05, far=20.0, pixel_id=(0, 0))
        scene = Scene(gaussians_3d=gs, surfels_2d=[surf], rays=[ray])
        batch = RayBatch.from_rays([ray], cfg)
        for mode in ("fast", "oracle", "adaptive"):
            out = render_rays(scene, batch, mode, cfg)
            color = out.color.numpy()[0]
            assert np.all(color >= -1e-12) and np.all(color <= 1.0 + 1e-12)
            trans = float(out.transmittance[0])
            assert -1e-12 <= trans <= 1.0 + 1e-12
            weights = out.weights.numpy()[0]
            assert np.all(weights >= -1e-12)
            # the identity holds up to the k_sigma support truncation of the
            # quadrature (Gaussian tails beyond 5 sigma)
            assert abs(float(weights.sum()) - (1.0 - trans)) < 1e-5


def test_fast_reference_matches_numpy_compositing():
    """The batched fast path must reproduce the textbook front-to-back blend."""
    rng = np.random.default_rng(5)
    gs = [
        make_gaussian((0.0, 0.0, 1.5 + 0.09 * i), 0.12, 0.6, (i / 3.0, 0.4, 0.2), i)
        for i in range(3)
    ]
    ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=20.0, pixel_id=(0, 0))
    scene = Scene(gaussians_3d=gs, rays=[ray])
    cfg = _config()
    out = render_rays(scene, RayBatch.from_rays([ray], cfg), "fast", cfg)
    alphas = np.array([g.ray_parameters(ray).alpha() for g in gs])
    depths = np.array([g.ray_parameters(ray).mean_t for g in gs])
    colors = np.array([g.color[0] for g in gs])
    weights, order, trans = first_order_weights(alphas, depths)
    expected = np.sum(weights[:, None] * colors[order], axis=0)
    assert np.allclose(out.color.numpy()[0], expected, atol=1e-12)
    assert abs(float(out.transmittance[0]) - trans) < 1e-12


def test_adaptive_reproduces_oracle_when_everything_overlaps():
    rng = np.random.default_rng(0)
    cfg = _config()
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
    ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=20.0, pixel_id=(0, 0))
    scene = Scene(gaussians_3d=gs, rays=[ray])
    batch = RayBatch.from_rays([ray], cfg)
    adaptive = render_rays(scene, batch, "adaptive", cfg)
    oracle = render_rays(scene, batch, "oracle", cfg)
    assert np.max(np.abs(adaptive.color.numpy() - oracle.color.numpy())) < 1e-4
    assert abs(float(adaptive.depth[0]) - float(oracle.depth[0])) < 1e-4
    assert abs(float(adaptive.transmittance[0]) - float(oracle.transmittance[0])) < 1e-6


def test_surface_only_is_exact():
    """Stacked surfels have an unambiguous order: fast must equal the oracle."""
    cfg = _config()
    surfels = [
        make_surfel((0.0, 0.0, 1.5 + 0.3 * i), (0.0, 0.0, 1.0), 0.5, 0.5, 0.5, (i / 3.0, 0.5, 0.2), i)
        for i in range(3)
    ]
    ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=20.0, pixel_id=(0, 0))
    scene = Scene(surfels_2d=surfels, rays=[ray])
    batch = RayBatch.from_rays([ray], cfg)
    fast = render_rays(scene, batch, "fast", cfg)
    oracle = render_rays(scene, batch, "oracle", cfg)
    assert np.max(np.abs(fast.color.numpy() - oracle.color.numpy())) < 1e-9
