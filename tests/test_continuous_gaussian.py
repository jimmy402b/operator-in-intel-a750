"""Unit tests for the continuous surface-volume Gaussian family (v0.4)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from eggs_proto.continuous_math import (
    integrated_density_from_omega,
    optical_depth_reference,
    ray_plane_terms,
    ray_terms,
    surface_limit_optical_depth,
    volume_oracle_optical_depth,
    omega_from_opacity,
)
from eggs_proto.continuous_renderer import (
    ContinuousRenderConfig,
    continuous_scene_to_tensors,
    primitives_from_tensors,
    reference_render_ray,
    render_rays_continuous,
    render_scene_continuous,
)
from eggs_proto.continuous_types import (
    H_MIN,
    H_SURFACE,
    ContinuousGaussian,
    ContinuousScene,
    continuous_rays,
    hard_type_partition,
    make_continuous,
    phase23_scene,
    phase27_init_scene,
    phase27_target_scene,
)
from eggs_proto.render_core import RayBatch
from eggs_proto.scene_gen import forward_camera


def _ray(origin=(0.0, 0.0, 1.0), direction=(0.0, 0.0, 1.0), near=0.05, far=50.0):
    from eggs_proto.types import Ray

    return Ray(origin=np.asarray(origin, float), direction=np.asarray(direction, float),
               near=near, far=far)


def _single_prim(h: float, su: float = 0.05, sv: float = 0.05, omega: float = 0.8,
                 tilt: float = 0.0) -> ContinuousGaussian:
    n = np.array([tilt, 0.0, 1.0])
    return make_continuous(
        center=[0.0, 0.0, 2.0], normal=n, scale_u=su, scale_v=sv, thickness=h,
        omega=omega, color=[0.8, 0.3, 0.2], primitive_id=0,
    )


# --------------------------------------------------------------------------- #
# closed-form math
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("h", [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
def test_optical_depth_matches_scipy_reference(h: float) -> None:
    prim = _single_prim(h, tilt=0.2)
    ray = _ray(origin=(0.01, -0.02, 1.0), direction=(0.02, 0.01, 1.0))
    params = prim.ray_parameters(ray)
    analytic = params.optical_depth()
    reference = optical_depth_reference(
        prim.center, prim.tangent_u, prim.tangent_v, prim.normal,
        prim.scale_u, prim.scale_v, prim.thickness, prim.integrated_density,
        ray.origin, ray.direction,
    )
    assert analytic > 0.0
    np.testing.assert_allclose(analytic, reference, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("h", [1e-4, 3e-4, 1e-3])
def test_surface_limit_is_second_order_in_h(h: float) -> None:
    prim = _single_prim(h, tilt=0.15)
    ray = _ray(origin=(0.02, 0.01, 1.0), direction=(0.05, 0.0, 1.0))
    params = prim.ray_parameters(ray)
    limit = surface_limit_optical_depth(prim.omega, params.footprint, params.cos_angle)
    err = abs(params.optical_depth() - limit) / limit
    assert err < 2e-3 * (h / 1e-4) ** 1.7  # ~ h^2 convergence
    # h -> 0 must approach the analytic thin-slab optical depth
    assert params.optical_depth() <= limit * (1.0 + 1e-3)


def test_volume_state_matches_gaussian3d_convention() -> None:
    # isotropic: h == s_u == s_v makes the family identical to a 3D Gaussian
    prim = _single_prim(0.05, su=0.05, sv=0.05, omega=0.6, tilt=0.0)
    g3d = prim.as_gaussian3d()
    for direction in ([0.0, 0.0, 1.0], [0.3, 0.1, 1.0], [0.6, -0.2, 1.0]):
        ray = _ray(origin=(0.03, 0.02, 1.0), direction=direction)
        continuous = prim.ray_parameters(ray).optical_depth()
        g_params = g3d.ray_parameters(ray, k_sigma=8.0)
        oracle = volume_oracle_optical_depth(
            g3d.mean, g3d.covariance, g3d.peak_density, ray.origin, ray.direction
        )
        np.testing.assert_allclose(continuous, oracle, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(continuous, g_params.analytic_optical_depth(), rtol=1e-10)


def test_density_normalisation_integrates_to_integrated_density() -> None:
    prim = _single_prim(0.01, omega=0.7)
    ray = _ray()
    params = prim.ray_parameters(ray, k_sigma=12.0)
    # full line mass == tau * exp(-q_min/2): check against tau for a central ray
    central = _single_prim(0.01, omega=0.7)
    p_central = central.ray_parameters(_ray())
    np.testing.assert_allclose(p_central.optical_depth(),
                               central.integrated_density / (2 * np.pi * central.scale_u * central.scale_v)
                               * p_central.footprint / (p_central.beta / central.thickness)
                               * (p_central.beta / central.thickness), rtol=1e-12)
    assert params.optical_depth() > 0.0


def test_thickness_floor_and_validation() -> None:
    with pytest.raises(ValueError):
        _single_prim(0.0)
    with pytest.raises(ValueError):
        _single_prim(H_MIN * 0.01, su=0.0)
    prim = _single_prim(H_MIN)
    assert np.isfinite(prim.ray_parameters(_ray()).amplitude)


# --------------------------------------------------------------------------- #
# renderer
# --------------------------------------------------------------------------- #
def _overlap_scene(h: float = 0.02) -> ContinuousScene:
    prims = [
        make_continuous([0.0, 0.0, 2.00], [0.1, 0.0, 1.0], 0.05, 0.045, h, 0.8, [0.9, 0.2, 0.1], 0),
        make_continuous([0.01, 0.0, 2.01], [0.0, 0.2, 1.0], 0.05, 0.05, h, 0.6, [0.1, 0.7, 0.9], 1),
        make_continuous([-0.01, 0.01, 2.04], [0.2, 0.1, 1.0], 0.04, 0.05, h, 0.7, [0.2, 0.9, 0.3], 2),
    ]
    return ContinuousScene(primitives=prims, rays=continuous_rays(5, half_angle=0.1, seed=0))


@pytest.mark.parametrize("h", [H_SURFACE, 1e-2, 3e-2, 1e-1])
def test_exact_renderer_matches_dense_reference(h: float) -> None:
    scene = _overlap_scene(h)
    cfg = ContinuousRenderConfig(mode="exact", gl_nodes=24, max_active=8, ray_chunk=8)
    out = render_scene_continuous(scene, cfg)
    data = out.to_numpy()
    for i, ray in enumerate(scene.rays):
        ref = reference_render_ray(scene, ray, n_samples=131072, k_sigma=8.0)
        assert abs(data["transmittance"][i] - ref["transmittance"]) < 2e-8
        np.testing.assert_allclose(data["color"][i], ref["color"], atol=2e-6, rtol=1e-6)
        if ref["coverage"] > 1e-6:
            assert abs(data["depth_emission"][i] - ref["depth_emission"]) < 5e-5
            assert abs(data["depth_center"][i] - ref["depth_center"]) < 5e-5


def test_exact_and_fast_agree_without_overlap() -> None:
    prims = [
        make_continuous([0.0, 0.0, 1.5], [0.0, 0.0, 1.0], 0.04, 0.04, 1e-2, 0.6, [1.0, 0.0, 0.0], 0),
        make_continuous([0.0, 0.0, 2.5], [0.0, 0.0, 1.0], 0.04, 0.04, 3e-2, 0.6, [0.0, 1.0, 0.0], 1),
    ]
    scene = ContinuousScene(primitives=prims, rays=continuous_rays(3, half_angle=0.02, seed=1))
    cfg_exact = ContinuousRenderConfig(mode="exact", max_active=4)
    cfg_fast = ContinuousRenderConfig(mode="fast")
    a = render_scene_continuous(scene, cfg_exact).to_numpy()
    b = render_scene_continuous(scene, cfg_fast).to_numpy()
    np.testing.assert_allclose(a["transmittance"], b["transmittance"], atol=1e-10)
    np.testing.assert_allclose(a["color"], b["color"], atol=1e-9)
    np.testing.assert_allclose(a["depth_center"], b["depth_center"], atol=1e-9)


def test_single_primitive_depth_and_coverage() -> None:
    prim = _single_prim(0.03, omega=0.9)
    scene = ContinuousScene(primitives=[prim], rays=[_ray()])
    max_cfg = ContinuousRenderConfig(mode="exact", gl_nodes=24, max_active=2)
    out = render_scene_continuous(scene, max_cfg).to_numpy()
    full_depth = prim.ray_parameters(_ray()).optical_depth()
    assert abs((1.0 - out["transmittance"][0]) - float(-np.expm1(-full_depth))) < 1e-10
    # CENTER_PROXY depth is the primitive centre exactly ...
    assert abs(out["depth_center"][0] - 1.0) < 1e-8
    # ... while EMISSION_MOMENT is biased towards the front of the blob (T drops
    # behind the peak), which is the v0.1/v0.2 convention difference, not an error
    assert 0.97 < out["depth_emission"][0] < 1.0
    np.testing.assert_allclose(out["color"][0], prim.color * float(-np.expm1(-full_depth)),
                              rtol=1e-8)


def test_renderer_is_differentiable_in_thickness_and_no_overflow() -> None:
    scene = _overlap_scene(1e-4)
    cfg = ContinuousRenderConfig(mode="exact", gl_nodes=16, max_active=8, ray_chunk=8)
    st = continuous_scene_to_tensors(scene, cfg)
    st.thickness.requires_grad_(True)
    st.center.requires_grad_(True)
    st.integrated_density.requires_grad_(True)
    batch = RayBatch.from_rays(scene.rays, None)
    out = render_rays_continuous(batch, st, cfg)
    loss = (out.color.pow(2).sum() + out.depth_emission.sum() + out.transmittance.sum())
    loss.backward()
    for name in ("thickness", "center", "integrated_density"):
        grad = getattr(st, name).grad
        assert grad is not None
        assert torch.all(torch.isfinite(grad))
    assert torch.all(st.thickness.grad.abs().sum(dim=0) >= 0.0)
    assert float(torch.max(torch.abs(st.thickness.grad))) > 0.0


def test_multiple_thickness_values_are_continuous() -> None:
    """No output jumps when ``h`` is swept continuously (surface -> volume)."""
    values = np.geomspace(3e-4, 1e-1, 9)
    scene0 = _overlap_scene(values[0])
    prev = None
    steps = []
    for h in values:
        scene = scene0.with_primitives([p.with_thickness(float(h)) for p in scene0.primitives])
        out = render_scene_continuous(scene, ContinuousRenderConfig(mode="exact", max_active=8)).to_numpy()
        if prev is not None:
            steps.append({
                "d_color": float(np.abs(out["color"] - prev["color"]).max()),
                "d_alpha": float(np.abs(out["transmittance"] - prev["transmittance"]).max()),
                "d_depth": float(np.abs(out["depth_emission"] - prev["depth_emission"]).max()),
            })
        prev = out
    max_step = max(s["d_color"] + s["d_alpha"] + s["d_depth"] for s in steps)
    assert max_step < 0.6, f"discontinuous jump across the sweep: {max_step}"
    assert all(np.isfinite(s["d_color"]) for s in steps)


def test_batches_are_chunk_independent() -> None:
    scene = _overlap_scene(1e-2)
    cfg_a = ContinuousRenderConfig(mode="exact", max_active=8, ray_chunk=2)
    cfg_b = ContinuousRenderConfig(mode="exact", max_active=8, ray_chunk=64)
    a = render_scene_continuous(scene, cfg_a).to_numpy()
    b = render_scene_continuous(scene, cfg_b).to_numpy()
    np.testing.assert_allclose(a["color"], b["color"], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(a["transmittance"], b["transmittance"], atol=1e-12, rtol=0.0)


def test_surface_limit_event_matches_alpha() -> None:
    prim = _single_prim(1e-4, omega=0.9, tilt=0.3)
    ray = _ray(origin=(0.01, 0.0, 1.0), direction=(0.1, 0.0, 1.0))
    event = prim.surface_limit_event(ray)
    assert event is not None
    params = prim.ray_parameters(ray)
    expected = float(-np.expm1(-surface_limit_optical_depth(
        prim.omega, params.footprint, params.cos_angle)))
    np.testing.assert_allclose(event.alpha, expected, rtol=1e-12)
    np.testing.assert_allclose(event.t, params.mu_t, rtol=1e-12)


# --------------------------------------------------------------------------- #
# scenes / container plumbing
# --------------------------------------------------------------------------- #
def test_scene_roundtrip_and_stats() -> None:
    scene = phase23_scene("surface_volume_overlap", seed=2)
    data = scene.to_dict()
    again = ContinuousScene.from_dict(data)
    assert again.n_primitives == scene.n_primitives
    for a, b in zip(scene.primitives, again.primitives):
        np.testing.assert_allclose(a.center, b.center)
        np.testing.assert_allclose(a.integrated_density, b.integrated_density, rtol=1e-12)
        assert a.thickness == b.thickness
    stats = scene.thickness_stats()
    assert stats["h_min"] <= stats["h_median"] <= stats["h_max"]


def test_hard_type_partition_keeps_params() -> None:
    camera = forward_camera(6, 6, distance=2.0)
    target = phase27_target_scene(12, "high", seed=1, camera=camera)
    hard, bits = hard_type_partition(target)
    assert hard.n_primitives == target.n_primitives
    assert set(np.unique(hard.thicknesses())).issubset({H_SURFACE, 5e-2})
    assert bits.shape == (target.n_primitives,)
    for a, b in zip(target.primitives, hard.primitives):
        np.testing.assert_allclose(a.center, b.center)


def test_phase27_init_and_tensor_roundtrip() -> None:
    camera = forward_camera(7, 7, distance=2.0)
    target = phase27_target_scene(9, "medium", seed=3, camera=camera)
    init = phase27_init_scene(target, seed=3, jitter={"center": 0.01, "normal": 0.05})
    st = continuous_scene_to_tensors(target)
    back = primitives_from_tensors(st)
    for a, b in zip(target.primitives, back.primitives):
        np.testing.assert_allclose(a.center, b.center, atol=1e-12)
        np.testing.assert_allclose(a.thickness, b.thickness, rtol=1e-12)
    assert init.thicknesses()[0] == pytest.approx(2e-2)


def test_weights_sum_to_coverage() -> None:
    scene = _overlap_scene(1e-2)
    for mode, tol in (("exact", 1e-9), ("fast", 1e-10)):
        out = render_scene_continuous(scene, ContinuousRenderConfig(mode=mode, max_active=8)).to_numpy()
        np.testing.assert_allclose(
            out["weights"].sum(axis=1), out["alpha_coverage"], atol=tol, rtol=0.0
        )
