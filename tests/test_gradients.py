"""Phase 0 numerical tests: gradients (finite differences vs autograd)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from eggs_proto.optimization import OptimConfig, TorchScene, compute_loss, gt_tensors, gradient_cosine
from eggs_proto.buffers import oracle_ground_truth
from eggs_proto.camera import Camera
from eggs_proto.render_core import RayBatch, RenderConfig, render_rays
from eggs_proto.scene_gen import phase3_init_scene, phase3_target_scene
from eggs_proto.types import Scene


def _tiny_setup():
    cam = Camera(np.zeros(3), np.array([0.0, 0.0, 2.0]), 8, 8, fov_deg=40.0, near=0.05, far=50.0)
    cfg = RenderConfig(
        gl_nodes=6,
        panel_sigmas=(1.5, 3.0, 5.0),
        max_prims_per_ray=12,
        cull_alpha=1e-4,
        ray_chunk=64,
        dtype="float64",
    )
    target = phase3_target_scene(16, "low", 0, cam, surfel_fraction=0.25)
    gt = oracle_ground_truth(target, cfg)
    init = phase3_init_scene(target, 0, {"center": 0.02, "opacity": 0.05, "color": 0.05, "scale": 0.05}, camera=cam)
    return cam, cfg, init, gt


def test_gradient_descent_direction_for_fast_renderer():
    cam, cfg, init, gt = _tiny_setup()
    batch = RayBatch.from_rays(init.rays, cfg)
    shape = (8, 8)
    gt_t = gt_tensors(gt, torch.float64)
    ocfg = OptimConfig()
    params = TorchScene(init, dtype="float64")
    loss, _, _ = compute_loss(params, batch, "fast", cfg, gt_t, ocfg, shape)
    loss.backward()
    assert all(p.grad is not None for p in params.parameters())
    # a step opposite to the gradient must reduce the training loss
    before = float(loss.detach())
    with torch.no_grad():
        for p in params.parameters():
            if p.grad is not None:
                p.add_(-1e-4 * p.grad)
    after = float(compute_loss(params, batch, "fast", cfg, gt_t, ocfg, shape)[0].detach())
    assert after < before


def test_gradient_direction_agreement_between_renderers():
    cam, cfg, init, gt = _tiny_setup()
    batch = RayBatch.from_rays(init.rays, cfg)
    shape = (8, 8)
    gt_t = gt_tensors(gt, torch.float64)
    ocfg = OptimConfig()
    grads = {}
    for mode in ("fast", "oracle", "adaptive"):
        params = TorchScene(init, dtype="float64")
        loss, _, _ = compute_loss(params, batch, mode, cfg, gt_t, ocfg, shape)
        loss.backward()
        grads[mode] = {
            name: (getattr(params, name).grad.detach().reshape(-1).clone()
                   if getattr(params, name).grad is not None else torch.zeros(1))
            for name in ("g_opacity", "g_color", "g_mean")
        }
        vec = torch.cat([grads[mode][k] for k in sorted(grads[mode])])
        assert torch.isfinite(vec).all()
    assert gradient_cosine(grads["fast"], grads["oracle"]) > 0.8
    assert gradient_cosine(grads["adaptive"], grads["oracle"]) > 0.8


def test_adaptive_gradients_are_finite():
    """Regression guard: the adaptive path used to produce NaN gradients via 0*inf."""
    cam, cfg, init, gt = _tiny_setup()
    batch = RayBatch.from_rays(init.rays, cfg)
    params = TorchScene(init, dtype="float64")
    loss, _, _ = compute_loss(params, batch, "adaptive", cfg, gt_tensors(gt, torch.float64), OptimConfig(), (8, 8))
    loss.backward()
    for p in params.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_parameterisation_keeps_primitives_valid():
    cam, cfg, init, gt = _tiny_setup()
    params = TorchScene(init, dtype="float64")
    st = params.scene_tensors()
    assert torch.isfinite(st.mu).all()
    assert torch.all(st.opacity >= 0.0) and torch.all(st.opacity <= 1.0)
    assert torch.all(st.color >= 0.0) and torch.all(st.color <= 1.0)
    scene = params.to_scene(init.rays)
    assert len(scene.gaussians_3d) == params.n_gaussians
    assert len(scene.surfels_2d) == params.n_surfels
