"""Tests for thickness schedules, continuity metrics and the optimiser (v0.4)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from eggs_proto.continuous_evaluation import (
    continuous_gt_tensors,
    eval_config,
    evaluate_scene,
    renderer_bias,
)
from eggs_proto.continuous_optimization import (
    METHOD_SPECS,
    METHODS,
    ContinuousOptimConfig,
    TorchContinuousScene,
    gradient_signature,
    train_continuous,
)
from eggs_proto.continuous_renderer import ContinuousRenderConfig
from eggs_proto.continuous_types import (
    H_SURFACE,
    H_VOLUME,
    phase27_init_scene,
    phase27_target_scene,
)
from eggs_proto.continuity_metrics import (
    convergence_ratio,
    gradient_step_error,
    jump_score,
    limit_error,
    loglog_slope,
    switch_stability,
)
from eggs_proto.render_core import RayBatch
from eggs_proto.scene_gen import forward_camera
from eggs_proto.surface_limit import slab_surface_render
from eggs_proto.thickness_schedules import (
    annealed_h,
    fixed_h,
    log_h_sweep,
    random_walk_log_h,
    raw_from_thickness,
    surface_to_volume_schedule,
    thickness_from_raw,
    thickness_from_raw_torch,
)


# --------------------------------------------------------------------------- #
# schedules / parameterisation
# --------------------------------------------------------------------------- #
def test_softplus_roundtrip_and_floor() -> None:
    for h in (1e-4, 3e-3, 5e-2, 0.2):
        raw = raw_from_thickness(h)
        np.testing.assert_allclose(thickness_from_raw(raw), h, rtol=1e-12)
    assert thickness_from_raw(-50.0) > 0.0
    raw_t = torch.tensor([-5.0, 0.0, 3.0])
    h_t = thickness_from_raw_torch(raw_t)
    assert torch.all(h_t > 0.0)
    assert float(h_t.max()) <= 0.25


def test_schedules_are_monotone_and_recorded() -> None:
    sweep = log_h_sweep(1e-1, 1e-4, 7)
    seq = sweep.sequence()
    assert seq[0] == pytest.approx(1e-1)
    assert seq[-1] == pytest.approx(1e-4)
    assert np.all(np.diff(seq) < 0.0)
    rows = sweep.trajectory()
    assert len(rows) == 7 and "log_h" in rows[0]
    anneal = annealed_h(1e-1, 1e-4, 10, warmup=3)
    seq_a = anneal.sequence()
    assert seq_a[0] == pytest.approx(1e-1) and seq_a[2] == pytest.approx(1e-1)
    # cosine annealing: the first step is much smaller than the last one
    assert abs(seq_a[1] - seq_a[0]) < abs(seq_a[-1] - seq_a[-2])
    walk = random_walk_log_h(2e-2, 0.3, 12, seed=4)
    seq_w = walk.sequence()
    assert np.all(seq_w > 0.0) and len(seq_w) == 12
    assert fixed_h(1e-2, 5).sequence().tolist() == [1e-2] * 5
    schedule = surface_to_volume_schedule(6)
    assert schedule.sequence()[0] == pytest.approx(H_SURFACE)
    assert schedule.sequence()[-1] == pytest.approx(H_VOLUME)


# --------------------------------------------------------------------------- #
# continuity metrics
# --------------------------------------------------------------------------- #
def test_step_error_metrics_behave() -> None:
    a = {"color": np.array([[0.0, 0.0, 0.0]]), "transmittance": np.array([1.0]),
         "depth_emission": np.array([0.5]), "normal": np.array([[0.0, 0.0, 1.0]])}
    b = {"color": np.array([[0.1, 0.0, 0.0]]), "transmittance": np.array([0.9]),
         "depth_emission": np.array([0.6]), "normal": np.array([[0.0, 0.0, 1.0]])}
    from eggs_proto.continuity_metrics import (
        alpha_step_error, color_step_error, depth_step_error, normal_step_error,
    )

    assert color_step_error(a, b)["max"] == pytest.approx(0.1)
    assert alpha_step_error(a, b)["max"] == pytest.approx(0.1)
    assert depth_step_error(a, b)["max"] == pytest.approx(0.1)
    assert normal_step_error(a, b)["max_deg"] == pytest.approx(0.0)


def test_gradient_step_error_and_jump_score() -> None:
    g1 = {"center": np.array([[1.0, 0.0, 0.0]])}
    g2 = {"center": np.array([[0.0, 1.0, 0.0]])}
    report = gradient_step_error(g1, g2)
    assert report["cosine"] == pytest.approx(0.0)
    assert report["rel_l2"] == pytest.approx(np.sqrt(2.0) / 1.0, rel=1e-9)
    js = jump_score([0.0, 0.1, 0.2, 5.0])
    assert js["jump_ratio"] > 10.0


def test_loglog_slope_and_oscillation() -> None:
    hs = np.array([1e-1, 1e-2, 1e-3, 1e-4])
    errs = 3.0 * hs**2
    assert loglog_slope(hs, errs) == pytest.approx(2.0, abs=1e-6)
    cr = convergence_ratio(errs, hs)
    assert cr["local_order_mean"] == pytest.approx(2.0, abs=1e-6)
    smooth = switch_stability([1e-1, 5e-2, 2e-2, 1e-2])
    zigzag = switch_stability([1e-1, 1e-2, 1e-1, 1e-2])
    assert smooth["oscillation"] < zigzag["oscillation"]
    assert zigzag["sign_flips"] >= 2


def test_limit_error_against_slab() -> None:
    from eggs_proto.continuous_renderer import ContinuousRenderConfig, render_scene_continuous
    from eggs_proto.continuous_types import continuous_rays, make_continuous, ContinuousScene

    prim = make_continuous([0.0, 0.0, 2.0], [0.1, 0.0, 1.0], 0.05, 0.045, 1e-4, 0.8, [0.9, 0.2, 0.1], 0)
    scene = ContinuousScene([prim], rays=continuous_rays(1, half_angle=0.05, seed=0))
    ray = scene.rays[0]
    surf = slab_surface_render(scene.primitives, ray)
    out = render_scene_continuous(scene, ContinuousRenderConfig(mode="exact", max_active=2)).to_numpy()
    err = limit_error(surf, out)
    assert err["alpha_error"] < 5e-4
    assert err["color_error"] < 5e-4
    assert err["depth_center_error"] < 1e-3


# --------------------------------------------------------------------------- #
# optimisation plumbing
# --------------------------------------------------------------------------- #
def _tiny_setup(seed: int = 0, res: int = 6):
    camera = forward_camera(res, res, distance=2.0)
    target = phase27_target_scene(10, "high", seed=seed, camera=camera)
    init = phase27_init_scene(target, seed=seed, jitter={"center": 0.02, "normal": 0.05, "scale": 0.05})
    render_cfg = ContinuousRenderConfig(mode="exact", gl_nodes=16, max_active=16, ray_chunk=32)
    batch = RayBatch.from_rays(target.rays, None)
    return target, init, render_cfg, batch


def test_trainer_runs_and_thickness_moves() -> None:
    target, init, render_cfg, batch = _tiny_setup()
    gt = continuous_gt_tensors(__import__("eggs_proto.continuous_renderer", fromlist=["continuous_ground_truth"]).continuous_ground_truth(target, render_cfg))
    cfg = ContinuousOptimConfig(iterations=6, lr_thickness=5e-2)
    result = train_continuous(init, target, batch, gt, cfg, render_cfg, "ContinuousThickness")
    assert result.iterations_run == 6
    assert not result.diverged
    assert len(result.losses) == 6
    assert len(result.thickness_trajectory) == 6
    h_start = result.thickness_trajectory[0]["h_mean"]
    h_end = result.thickness_trajectory[-1]["h_mean"]
    assert np.isfinite(h_start) and np.isfinite(h_end)
    assert abs(h_end - h_start) > 0.0
    assert result.final_scene is not None
    assert result.final_scene.n_primitives == target.n_primitives


def test_fixed_thickness_methods_do_not_move_h() -> None:
    target, init, render_cfg, batch = _tiny_setup(seed=1)
    from eggs_proto.continuous_renderer import continuous_ground_truth

    gt = continuous_gt_tensors(continuous_ground_truth(target, render_cfg))
    cfg = ContinuousOptimConfig(iterations=3)
    for method, expected in (("FixedSurface", H_SURFACE), ("FixedVolume", H_VOLUME)):
        result = train_continuous(init, target, batch, gt, cfg, render_cfg, method)
        h = result.final_scene.thicknesses()
        np.testing.assert_allclose(h, expected, rtol=1e-12)


def test_parameterisation_and_method_table() -> None:
    target, init, render_cfg, batch = _tiny_setup(seed=2)
    params = TorchContinuousScene(init, "ContinuousThickness", ContinuousOptimConfig())
    st = params.tensors()
    assert st.n_primitives == init.n_primitives
    assert torch.all(st.thickness > 0.0)
    np.testing.assert_allclose(
        torch.linalg.norm(st.normal, dim=1).detach().numpy(), np.ones(init.n_primitives), atol=1e-12
    )
    ortho = torch.einsum("ni,ni->n", st.tangent_u, st.normal).detach().numpy()
    np.testing.assert_allclose(ortho, np.zeros(init.n_primitives), atol=1e-12)
    assert set(METHODS) == set(METHOD_SPECS)
    fixed = TorchContinuousScene(init, "FixedSurface", ContinuousOptimConfig())
    assert not fixed.raw_h.requires_grad


def test_hard_type_exchange_partition_is_discrete() -> None:
    target, init, render_cfg, batch = _tiny_setup(seed=3)
    from eggs_proto.continuous_types import hard_type_partition

    hard, bits = hard_type_partition(target)
    params = TorchContinuousScene(hard, "HardTypeExchange", ContinuousOptimConfig())
    h = params.thickness_values().numpy()
    assert set(np.unique(h)).issubset({H_SURFACE, H_VOLUME})
    assert params.thickness_mode == "discrete"
    assert len(params.parameters()) == 6


def test_evaluation_and_renderer_bias() -> None:
    target, init, render_cfg, batch = _tiny_setup(seed=4, res=6)
    metrics = evaluate_scene(init, target, eval_config(render_cfg))
    for key in ("psnr", "depth_center_mae", "chamfer", "normal_error_deg", "thickness_h_median"):
        assert key in metrics
        assert np.isfinite(metrics[key])
    bias = renderer_bias(init, render_cfg)
    assert bias["fast_exact_color_max"] >= 0.0


def test_gradient_signature_has_all_parameters() -> None:
    target, init, render_cfg, batch = _tiny_setup(seed=5, res=5)
    sig = gradient_signature(init, target, render_cfg, "ContinuousThickness", ContinuousOptimConfig())
    for name in ("center", "normal", "log_scale_u", "log_scale_v", "raw_omega", "color", "raw_h"):
        assert name in sig["grads"]
        assert sig["grads"][name].size > 0
        assert np.all(np.isfinite(sig["grads"][name]))
    assert sig["grads"]["raw_h"].size == init.n_primitives
