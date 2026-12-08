"""Tests for the v0.2 optimisation helpers (budget parsing, equal-sample math,
unified depth targets)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.v02_optim import budget_policy, equal_sample_iterations, make_forward, renderer_label

from eggs_proto.budget_policy import make_policy
from eggs_proto.buffers import oracle_ground_truth
from eggs_proto.camera import Camera
from eggs_proto.depth_conventions import DepthConvention, compute_depth_metrics
from eggs_proto.render_core import RayBatch, RenderConfig, render_rays
from eggs_proto.scene_gen import phase3_target_scene


def _cfg() -> RenderConfig:
    return RenderConfig(gl_nodes=6, panel_sigmas=(1.5, 3.0, 5.0), max_prims_per_ray=16,
                        cull_alpha=1e-3, ray_chunk=64, dtype="float64")


def test_budget_policy_parsing():
    for kind, name, fraction in (
        ("budget:GlobalTopRisk:0.10", "GlobalTopRisk", 0.10),
        ("GlobalTopRisk@10", "GlobalTopRisk", 0.10),
        ("GlobalTopRisk@0.05", "GlobalTopRisk", 0.05),
        ("RandomBudget@20", "RandomBudget", 0.20),
    ):
        policy = budget_policy(kind)
        assert policy is not None and policy.name == name
        assert policy.budget_fraction == pytest.approx(fraction)
        assert renderer_label(kind) == f"{name}@{int(round(fraction * 100))}"
    assert budget_policy("fast") is None
    assert budget_policy("oracle") is None


def test_equal_sample_iterations_math():
    # 20 iterations at 10 % spend the same exact passes as 2 full-oracle iterations
    assert equal_sample_iterations(0.10, 20, 1.0) == 2
    assert equal_sample_iterations(0.10, 20, 0.10) == 20
    assert equal_sample_iterations(0.10, 20, 0.05) == 40
    assert equal_sample_iterations(0.10, 20, 0.20) == 10
    assert equal_sample_iterations(0.10, 20, 0.05, max_iterations=30) == 30
    assert equal_sample_iterations(0.10, 20, 0.0) == 20


def test_make_forward_fast_matches_plain_renderer():
    cfg = _cfg()
    camera = Camera(np.zeros(3), np.array([0.0, 0.0, 2.0]), 8, 8, fov_deg=40.0)
    scene = phase3_target_scene(20, "medium", 5, camera)
    batch = RayBatch.from_rays(scene.rays, cfg)
    forward = make_forward("fast", cfg)
    st = None  # the forward builds tensors from Scene() when needed
    from eggs_proto.render_core import scene_to_tensors
    from eggs_proto.types import Scene

    st = scene_to_tensors(scene, cfg)
    out_budgeted = forward(st, batch)
    out_plain = render_rays(scene, batch, "fast", cfg, tensors=st)
    assert np.allclose(out_budgeted.color.detach().numpy(), out_plain.color.detach().numpy(), atol=1e-9)


def test_make_forward_budget_has_policy_and_is_differentiable():
    import torch

    cfg = _cfg()
    camera = Camera(np.zeros(3), np.array([0.0, 0.0, 2.0]), 8, 8, fov_deg=40.0)
    scene = phase3_target_scene(20, "high", 7, camera)
    batch = RayBatch.from_rays(scene.rays, cfg)
    forward = make_forward("GlobalTopRisk@20", cfg)
    assert forward.policy.name == "GlobalTopRisk"
    assert forward.policy.budget_fraction == pytest.approx(0.2)
    from eggs_proto.optimization import TorchScene

    params = TorchScene(scene, dtype="float64")
    st = params.scene_tensors()
    out = forward(st, batch)
    assert out.exact_mask.sum() == 0 or out.exact_fraction == pytest.approx(0.2, abs=0.05)
    loss = out.color.sum()
    loss.backward()
    assert params.g_color.grad is not None
    assert torch.isfinite(params.g_color.grad).all()


def test_unified_depth_target_convention():
    cfg = _cfg()
    camera = Camera(np.zeros(3), np.array([0.0, 0.0, 2.0]), 8, 8, fov_deg=40.0)
    scene = phase3_target_scene(10, "medium", 3, camera)
    batch = RayBatch.from_rays(scene.rays, cfg)
    gt = oracle_ground_truth(scene, cfg)
    oracle = render_rays(scene, batch, "oracle", cfg)
    center_self = compute_depth_metrics(
        oracle.depth_center.numpy(), oracle.depth_center.numpy(), DepthConvention.CENTER_PROXY
    )
    assert center_self["n"] == batch.n_rays
    assert center_self["depth_mae"] == pytest.approx(0.0, abs=1e-12)
    # the two conventions are numerically different for the oracle itself
    gap = compute_depth_metrics(
        oracle.depth.numpy(), oracle.depth_center.numpy(), DepthConvention.EMISSION_MOMENT
    )["depth_mae"]
    assert gap > 0.0
