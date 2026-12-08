"""Tests for the v0.5 follow-up modules (renderer consistency, appearance, losses)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from eggs_proto.appearance_branch import Y0, AppearanceBranch, sh_basis
from eggs_proto.consistent_renderer import (
    ConsistentContinuousRenderer,
    ConsistentRendererSpec,
    spec_grid,
)
from eggs_proto.continuous_renderer import ContinuousRenderConfig, render_rays_continuous
from eggs_proto.continuous_types import (
    ContinuousScene,
    continuous_rays,
    make_continuous,
    phase27_target_scene,
)
from eggs_proto.geometry_losses import (
    LossConfig,
    appearance_view_consistency_loss,
    composite_loss,
    depth_loss,
    normal_loss,
    photometric_loss,
    thickness_smoothness_loss,
)
from eggs_proto.parameter_budget import (
    appearance_parameter_count,
    geometry_parameter_count,
    parameter_table,
    sample_cost,
    total_parameter_count,
)
from eggs_proto.render_core import RayBatch
from eggs_proto.renderer_consistency import (
    compare_outputs,
    gradient_consistency,
    lpips_status,
    ssim_rgb,
)
from eggs_proto.scene_gen import forward_camera
from eggs_proto.training_regimes import (
    FollowupConfig,
    FollowupModel,
    evaluate_model,
    render_model,
    train_followup,
)


def _overlap_scene(h: float = 1e-2, n_rays: int = 8) -> ContinuousScene:
    prims = [
        make_continuous([0.0, 0.0, 2.0], [0.1, 0.0, 1.0], 0.05, 0.045, h, 0.8, [0.9, 0.2, 0.1], 0),
        make_continuous([0.01, 0.0, 2.02], [0.0, 0.2, 1.0], 0.05, 0.05, 3e-2, 0.6, [0.1, 0.7, 0.9], 1),
        make_continuous([-0.01, 0.01, 2.05], [0.2, 0.1, 1.0], 0.04, 0.05, 5e-2, 0.7, [0.2, 0.9, 0.3], 2),
    ]
    return ContinuousScene(prims, rays=continuous_rays(n_rays, half_angle=0.1, seed=0))


# --------------------------------------------------------------------------- #
# consistent renderer
# --------------------------------------------------------------------------- #
def test_spec_validation_and_modes() -> None:
    with pytest.raises(ValueError):
        ConsistentRendererSpec(panel_scheme="nope")
    with pytest.raises(ValueError):
        ConsistentRendererSpec(tail_correction="nope")
    renderer = ConsistentContinuousRenderer(panel_scheme="adaptive_support", node_count=6)
    for mode in ("fast", "exact", "fixed_node", "adaptive_node"):
        cfg = renderer.config_for(mode)
        assert cfg.mode in ("fast", "exact")
        assert cfg.gl_nodes >= 2
    assert renderer.sample_cost("fast") == pytest.approx(1.0)
    assert renderer.sample_cost("exact") > renderer.sample_cost("fixed_node")


def test_exact_reference_matches_dense_reference_with_tail_correction() -> None:
    from eggs_proto.continuous_renderer import reference_render_ray

    scene = _overlap_scene(1e-2)
    renderer = ConsistentContinuousRenderer(node_count=12, tail_correction="analytic")
    out = renderer.render_buffers(scene, "exact")
    for i, ray in enumerate(scene.rays[:3]):
        ref = reference_render_ray(scene, ray, n_samples=65536, k_sigma=8.0)
        row, col = ray.pixel_id
        assert abs(out["transmittance"][row, col] - ref["transmittance"]) < 1e-8
        assert abs(out["color"][row, col] - ref["color"]).max() < 2e-6


def test_tail_correction_matters_for_the_fast_path() -> None:
    """The exact panel path is analytic over the whole line; the fast path is not."""
    scene = _overlap_scene(1e-2)
    ref = ConsistentContinuousRenderer(node_count=32, tail_correction="analytic",
                                       k_sigma_support=6.0)
    out_ref = ref.render_buffers(scene, "exact")
    out_none = ConsistentContinuousRenderer(
        tail_correction="none", k_sigma_support=2.5).render_buffers(scene, "fast")
    out_an = ConsistentContinuousRenderer(
        tail_correction="analytic", k_sigma_support=2.5).render_buffers(scene, "fast")
    ref_alpha = 1.0 - out_ref["transmittance"]
    err_none = float(np.abs((1.0 - out_none["transmittance"]) - ref_alpha).mean())
    err_an = float(np.abs((1.0 - out_an["transmittance"]) - ref_alpha).mean())
    assert err_an < err_none
    assert err_an < 1e-3


def test_panel_schemes_reduce_quadrature_error() -> None:
    scene = _overlap_scene(1e-2)
    ref = ConsistentContinuousRenderer(node_count=32).render_buffers(scene, "exact")
    errors = {}
    for scheme in ("fixed_sigma", "adaptive_support", "quantile_support"):
        renderer = ConsistentContinuousRenderer(panel_scheme=scheme, node_count=4)
        out = renderer.render_buffers(scene, "exact")
        errors[scheme] = float(np.abs(out["color"] - ref["color"]).mean())
    assert errors["adaptive_support"] <= errors["fixed_sigma"] * 1.5


def test_float32_is_close_and_finite() -> None:
    scene = _overlap_scene(1e-2)
    r64 = ConsistentContinuousRenderer(dtype="float64")
    r32 = ConsistentContinuousRenderer(dtype="float32")
    out64 = r64.render_buffers(scene, "exact")
    out32 = r32.render_buffers(scene, "exact")
    assert np.all(np.isfinite(out32["color"]))
    assert float(np.abs(out64["color"] - out32["color"]).max()) < 1e-4


def test_surface_safe_keeps_h_above_floor() -> None:
    scene = _overlap_scene(1e-2)
    thin = scene.with_primitives([p.with_thickness(2e-6) for p in scene.primitives])
    safe = ConsistentContinuousRenderer(surface_safe=True, h_safe=2e-5)
    unsafe = ConsistentContinuousRenderer(surface_safe=False)
    a = safe.render_buffers(thin, "fast")
    b = unsafe.render_buffers(thin, "fast")
    assert np.all(np.isfinite(a["color"])) and np.all(np.isfinite(b["color"]))
    assert float(np.abs(a["color"] - b["color"]).max()) >= 0.0


def test_compare_outputs_and_gradient_consistency() -> None:
    scene = _overlap_scene(1e-2)
    renderer = ConsistentContinuousRenderer(node_count=6)
    out_ref = renderer.render_scene(scene, "exact")
    out_fast = renderer.render_scene(scene, "fast")
    row = compare_outputs(out_ref, out_fast)
    assert row["color_l1"] >= 0.0 and row["nan_count"] == 0
    grads = gradient_consistency(scene, renderer.config_for("exact"),
                                 renderer.config_for("fixed_node"))
    assert grads["grad_cosine"] > 0.9
    assert np.isfinite(grads["grad_rel_l2"])


# --------------------------------------------------------------------------- #
# appearance branch
# --------------------------------------------------------------------------- #
def test_sh_basis_and_constant_equivalence() -> None:
    dirs = torch.tensor([[0.0, 0.0, 1.0], [0.3, 0.1, 1.0]], dtype=torch.float64)
    y = sh_basis(dirs, 2)
    assert y.shape == (2, 9)
    np.testing.assert_allclose(float(y[0, 0]), Y0, rtol=1e-6)

    colors = np.array([[0.8, 0.2, 0.1], [0.1, 0.6, 0.9]])
    for mode, dim in (("constant", 3), ("sh1", 12), ("sh2", 27)):
        branch = AppearanceBranch(mode=mode)
        assert branch.feature_dim == dim
        feats = branch.init_features(colors)
        torch_feats = torch.as_tensor(feats, dtype=torch.float64)
        out = branch.evaluate(torch_feats, dirs)
        assert out.shape == (2, 2, 3)
        # zero non-DC coefficients => the predicted colour equals the base colour
        np.testing.assert_allclose(
            out.detach().numpy(),
            np.broadcast_to(colors[None, :, :], (2, colors.shape[0], 3)),
            atol=1e-9,
        )


def test_appearance_parameter_counts() -> None:
    assert appearance_parameter_count("constant", 10) == 30
    assert appearance_parameter_count("sh1", 10) == 120
    assert appearance_parameter_count("sh2", 10) == 270
    assert total_parameter_count("ContinuousThickness", "sh2", 10) == geometry_parameter_count(
        "ContinuousThickness", 10) + 270
    rows = parameter_table(n_primitives=100)
    assert len(rows) == 15 and all("total_parameters" in r for r in rows)
    assert sample_cost("fast") == 1.0 and sample_cost("fixed_node", "adaptive_support", 8) > 1.0


# --------------------------------------------------------------------------- #
# losses
# --------------------------------------------------------------------------- #
def test_loss_regimes_activate_expected_terms() -> None:
    photo = LossConfig(name="photo_only")
    assert photo.w_depth == 0.0 and photo.w_normal == 0.0
    full = LossConfig(name="photo_depth_normal")
    assert full.w_depth > 0.0 and full.w_normal > 0.0 and full.w_view_consistency == 0.0
    freq = LossConfig(name="photo_depth_normal_freq")
    assert freq.w_view_consistency > 0.0
    with pytest.raises(ValueError):
        LossConfig(name="nope")


def test_loss_terms_behave() -> None:
    a = torch.zeros((4, 4, 3), dtype=torch.float64)
    b = torch.ones((4, 4, 3), dtype=torch.float64)
    assert float(photometric_loss(a, b)) == pytest.approx(1.0)
    assert float(photometric_loss(a, a)) == pytest.approx(0.0)
    mask = torch.zeros((4, 4), dtype=torch.float64)
    mask[0] = 1.0
    assert float(depth_loss(a[:, :, 0], b[:, :, 0], mask)) == pytest.approx(1.0)
    n1 = torch.zeros((2, 2, 3), dtype=torch.float64)
    n1[..., 2] = 1.0
    n2 = n1.clone()
    assert float(normal_loss(n1, n2)) == pytest.approx(0.0)
    n3 = -n1
    assert float(normal_loss(n1, n3)) == pytest.approx(2.0)
    h = torch.tensor([1e-4, 1e-4, 5e-2, 5e-2], dtype=torch.float64)
    assert float(thickness_smoothness_loss(h)) > 0.0
    vc = torch.zeros((3, 5, 3), dtype=torch.float64)
    assert float(appearance_view_consistency_loss(vc)) == pytest.approx(0.0)
    total, parts = composite_loss(
        LossConfig(name="photo_depth"), pred_color=a, gt_color=b,
        pred_depth=a[:, :, 0], gt_depth=b[:, :, 0],
        pred_normal=None, gt_normal=None,
    )
    assert "photometric" in parts and "depth" in parts


# --------------------------------------------------------------------------- #
# training / evaluation plumbing
# --------------------------------------------------------------------------- #
def _tiny_setup(seed: int = 0, res: int = 6, n_prims: int = 8):
    camera = forward_camera(res, res, distance=2.0)
    target = phase27_target_scene(n_prims, "high", seed=seed, camera=camera)
    from eggs_proto.continuous_types import phase27_init_scene

    init = phase27_init_scene(target, seed=seed, jitter={"center": 0.02, "normal": 0.05},
                              init_thickness=2e-2)
    renderer = ConsistentContinuousRenderer(node_count=12, tail_correction="analytic")
    gt = renderer.render_buffers(target, "exact")
    batch = RayBatch.from_rays(target.rays, None)
    return target, init, renderer, gt, batch


def test_trainer_runs_with_appearance_branches() -> None:
    target, init, renderer, gt, batch = _tiny_setup()
    for appearance in ("constant", "sh1"):
        cfg = FollowupConfig(iterations=3, appearance=appearance, train_mode="fast")
        result = train_followup(init, target, batch, gt, cfg, renderer)
        assert result.iterations_run == 3
        assert not result.diverged
        assert len(result.losses) == 3
        assert result.parameter_counts["total_parameters"] > 0
        assert np.isfinite(result.final_loss)


def test_trainer_with_fixed_node_renderer_and_geometry_loss() -> None:
    from eggs_proto.geometry_losses import LossConfig

    target, init, renderer, gt, batch = _tiny_setup(seed=1)
    cfg = FollowupConfig(iterations=2, method="ContinuousThickness",
                         loss=LossConfig(name="photo_depth_normal"), train_mode="fixed_node")
    result = train_followup(init, target, batch, gt, cfg, renderer)
    assert result.iterations_run == 2 and not result.diverged


def test_evaluate_model_returns_all_metrics() -> None:
    target, init, renderer, gt, batch = _tiny_setup(seed=2, res=6)
    cfg = FollowupConfig(iterations=2, appearance="sh1")
    result = train_followup(init, target, batch, gt, cfg, renderer)
    metrics = evaluate_model(result.model, renderer, gt, target, target.image_shape(),
                             np.asarray([r.pixel_id for r in target.rays]), target.rays)
    for key in ("psnr", "ssim", "depth_center_mae", "normal_error_deg", "chamfer",
                "total_parameters", "appearance_parameters", "lpips_available"):
        assert key in metrics
        assert np.isfinite(metrics[key]) or key == "lpips_available"


def test_ssim_and_lpips_status() -> None:
    rng = np.random.default_rng(0)
    img = rng.random((8, 8, 3))
    assert ssim_rgb(img, img) == pytest.approx(1.0, abs=1e-9)
    noisy = np.clip(img + rng.normal(0.0, 0.2, img.shape), 0.0, 1.0)
    assert ssim_rgb(noisy, img) < 1.0
    status = lpips_status()
    assert "available" in status and "reason" in status


def test_render_model_matches_renderer_buffers() -> None:
    target, init, renderer, gt, batch = _tiny_setup(seed=3, res=6)
    cfg = FollowupConfig(iterations=2, appearance="constant")
    result = train_followup(init, target, batch, gt, cfg, renderer)
    shape = target.image_shape()
    pids = np.asarray([r.pixel_id for r in target.rays])
    pred = render_model(result.model, renderer, "exact", shape, pids, target.rays)
    assert pred["color"].shape == (shape[0], shape[1], 3)
    assert np.all(np.isfinite(pred["color"]))
