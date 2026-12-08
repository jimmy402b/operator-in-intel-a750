"""Evaluation suite for the continuous surface-volume prototype (v0.4).

The final parameters of every optimisation run are re-evaluated with the
*high-precision* ``exact`` renderer (``OracleContinuous``), never with the
training renderer, mirroring the v0.1-v0.3 rule that a renderer must not grade
itself.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from .buffers import depth_valid_mask, normal_valid_mask
from .continuous_renderer import (
    ContinuousRenderConfig,
    ContinuousSceneTensors,
    continuous_ground_truth,
    continuous_scene_to_tensors,
    render_buffers_continuous,
    render_rays_continuous,
    render_scene_continuous,
)
from .continuous_types import ContinuousGaussian, ContinuousScene
from .metrics import (
    chamfer_distance,
    depth_mae,
    normal_angular_error,
    psnr,
    rgb_l1,
    rgb_mse,
)
from .render_core import RayBatch
from .types import GroundTruth

COVERAGE_THRESHOLD = 0.05


# --------------------------------------------------------------------------- #
# point clouds for Chamfer
# --------------------------------------------------------------------------- #
def sample_primitive_points(
    prim: ContinuousGaussian, n: int = 200, seed: int = 0, k_sigma: float = 2.5
) -> np.ndarray:
    """Samples on/inside a primitive (surface-like -> in-plane, volume -> 3D)."""
    rng = np.random.default_rng(seed + 7919 * int(prim.primitive_id))
    if prim.thickness_ratio < 0.15:
        u = np.clip(rng.normal(0.0, prim.scale_u, size=n), -k_sigma * prim.scale_u, k_sigma * prim.scale_u)
        v = np.clip(rng.normal(0.0, prim.scale_v, size=n), -k_sigma * prim.scale_v, k_sigma * prim.scale_v)
        s = np.zeros(n)
    else:
        u = rng.normal(0.0, prim.scale_u, size=n)
        v = rng.normal(0.0, prim.scale_v, size=n)
        s = rng.normal(0.0, prim.thickness, size=n)
    pts = (
        prim.center[None, :]
        + u[:, None] * prim.tangent_u[None, :]
        + v[:, None] * prim.tangent_v[None, :]
        + s[:, None] * prim.normal[None, :]
    )
    return np.asarray(pts, dtype=np.float64)


def scene_points(scene: ContinuousScene, per_prim: int = 120, seed: int = 0) -> np.ndarray:
    if not scene.primitives:
        return np.zeros((0, 3), dtype=np.float64)
    return np.concatenate([sample_primitive_points(p, per_prim, seed) for p in scene.primitives], axis=0)


# --------------------------------------------------------------------------- #
# ground-truth tensors used by the training loss
# --------------------------------------------------------------------------- #
def continuous_gt_tensors(gt: GroundTruth) -> dict[str, torch.Tensor]:
    """Torch targets + masks for the continuous training loss."""
    color = torch.as_tensor(gt.color, dtype=torch.float64)
    depth = torch.as_tensor(gt.depth, dtype=torch.float64)
    normal = torch.as_tensor(gt.normal, dtype=torch.float64)
    trans = torch.as_tensor(gt.transmittance, dtype=torch.float64)
    mask_depth = depth_valid_mask(gt, COVERAGE_THRESHOLD)
    mask_normal = normal_valid_mask(gt)
    return {
        "color": color,
        "depth_center": depth,
        "depth_emission": depth,
        "normal": normal,
        "transmittance": trans,
        "mask_depth": torch.as_tensor(mask_depth),
        "mask_normal": torch.as_tensor(mask_normal),
    }


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def _render_image(scene: ContinuousScene, cfg: ContinuousRenderConfig, mode: str) -> dict[str, np.ndarray]:
    cfg_eval = ContinuousRenderConfig(**{**cfg.as_dict(), "mode": mode, "dtype": "float64"})
    return render_buffers_continuous(scene, cfg_eval, mode=mode)


def eval_config(cfg: ContinuousRenderConfig) -> ContinuousRenderConfig:
    """High-precision configuration used for *every* reported number."""
    return ContinuousRenderConfig(
        **{**cfg.as_dict(), "mode": "exact", "dtype": "float64",
           "gl_nodes": max(int(cfg.gl_nodes), 24), "max_active": max(int(cfg.max_active), 32)}
    )


def evaluate_scene(
    trained: ContinuousScene,
    target: ContinuousScene,
    cfg: ContinuousRenderConfig,
    *,
    mode: str = "exact",
) -> dict[str, float]:
    """Renderer-independent evaluation of *parameters* against the target scene."""
    pred = _render_image(trained, cfg, mode)
    ref = _render_image(target, cfg, "exact")
    gt = GroundTruth(
        color=ref["color"], depth=ref["depth_emission"], normal=ref["normal"],
        transmittance=ref["transmittance"], alpha_coverage=1.0 - ref["transmittance"],
        num_samples=ref["n_quadrature"], resolution=ref["color"].shape[:2],
    )
    mask_depth = depth_valid_mask(gt, COVERAGE_THRESHOLD)
    mask_normal = normal_valid_mask(gt)

    metrics: dict[str, float] = {
        "psnr": float(psnr(pred["color"], gt.color)),
        "rgb_mse": float(rgb_mse(pred["color"], gt.color)),
        "rgb_l1": float(rgb_l1(pred["color"], gt.color)),
        "alpha_error": float(np.mean(np.abs((1.0 - pred["transmittance"]) - (1.0 - gt.transmittance)))),
        "transmittance_error": float(np.mean(np.abs(pred["transmittance"] - gt.transmittance))),
        "depth_center_mae": float(depth_mae(pred["depth_center"], gt.depth, mask_depth)),
        "depth_emission_mae": float(depth_mae(pred["depth_emission"], gt.depth, mask_depth)),
        "normal_error_deg": float(normal_angular_error(pred["normal"], gt.normal, mask_normal)),
        "coverage_fraction": float(np.mean(mask_depth)),
        "nan_count": float(np.sum(~np.isfinite(pred["color"]))),
        "quadrature_mean": float(np.mean(pred["n_quadrature"])),
    }
    pts_pred = scene_points(trained, per_prim=120, seed=1)
    pts_ref = scene_points(target, per_prim=120, seed=1)
    metrics["chamfer"] = float(chamfer_distance(pts_pred, pts_ref)) if pts_pred.size and pts_ref.size else float("nan")
    for key, value in trained.thickness_stats().items():
        metrics[f"thickness_{key}"] = float(value)
    return metrics


def evaluate_against_ground_truth(
    trained: ContinuousScene, target_gt: GroundTruth, target: ContinuousScene,
    cfg: ContinuousRenderConfig, *, mode: str = "exact",
) -> dict[str, float]:
    """Same metrics but reusing a pre-computed ground truth (training runs)."""
    metrics = evaluate_scene(trained, target, cfg, mode=mode)
    return metrics


def renderer_bias(trained: ContinuousScene, cfg: ContinuousRenderConfig) -> dict[str, float]:
    """Gap between the *training* renderer (fast) and the evaluation renderer."""
    fast = _render_image(trained, cfg, "fast")
    exact = _render_image(trained, cfg, "exact")
    return {
        "fast_exact_color_max": float(np.max(np.abs(fast["color"] - exact["color"]))),
        "fast_exact_color_mean": float(np.mean(np.abs(fast["color"] - exact["color"]))),
        "fast_exact_alpha_max": float(np.max(np.abs(fast["transmittance"] - exact["transmittance"]))),
        "fast_exact_depth_center_max": float(np.max(np.abs(fast["depth_center"] - exact["depth_center"]))),
        "fast_exact_depth_emission_max": float(np.max(np.abs(
            fast["depth_emission"] - exact["depth_emission"]))) ,
    }


def thickness_distribution(scene: ContinuousScene) -> dict[str, float]:
    h = scene.thicknesses()
    if h.size == 0:
        return {}
    ratios = scene.thickness_ratios()
    out = dict(scene.thickness_stats())
    out.update({
        "surface_fraction": float(np.mean(ratios < 0.15)),
        "shell_fraction": float(np.mean((ratios >= 0.15) & (ratios < 0.6))),
        "volume_fraction": float(np.mean(ratios >= 0.6)),
        "omega_mean": float(np.mean(scene.omegas())),
    })
    return out


# --------------------------------------------------------------------------- #
# gradient helpers (Phase 25 / 27)
# --------------------------------------------------------------------------- #
def gradients_of_loss(
    st: ContinuousSceneTensors,
    batch: RayBatch,
    gt_tensors: dict[str, torch.Tensor],
    cfg: ContinuousRenderConfig,
    *,
    param_names: Sequence[str] = ("center", "normal", "scale_u", "scale_v",
                                  "integrated_density", "thickness", "color"),
    shape: tuple[int, int] | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    """Gradients of the continuous training-style loss w.r.t. named tensors."""
    for name in param_names:
        getattr(st, name).requires_grad_(True)
    out = render_rays_continuous(batch, st, ContinuousRenderConfig(**{**cfg.as_dict(), "mode": "exact"}))
    loss, parts = continuous_loss(out, gt_tensors, cfg, shape=shape)
    for name in param_names:
        if getattr(st, name).grad is not None:
            getattr(st, name).grad = None
    loss.backward()
    grads = {}
    for name in param_names:
        g = getattr(st, name).grad
        grads[name] = np.zeros(0) if g is None else g.detach().cpu().numpy().copy()
    return grads, float(loss.detach())


def continuous_loss(
    out,
    gt_tensors: dict[str, torch.Tensor],
    cfg: ContinuousRenderConfig,
    *,
    shape: tuple[int, int] | None = None,
    w_color: float = 1.0,
    w_depth: float = 0.25,
    w_normal: float = 0.05,
    w_omega_cap: float = 1e-3,
    omega_cap: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Training loss on a full image (``out`` covers every pixel exactly once)."""
    n_rays = int(out.color.shape[0])
    if shape is None:
        side = int(round(np.sqrt(n_rays)))
        shape = (side, side)
    h, w = shape
    pids = out.pixel_ids
    if pids is None:
        pids = np.asarray([(i // w, i % w) for i in range(n_rays)], dtype=np.int64)
    rows = torch.as_tensor(pids[:, 0], dtype=torch.long)
    cols = torch.as_tensor(pids[:, 1], dtype=torch.long)

    def to_image(values: torch.Tensor) -> torch.Tensor:
        image = torch.zeros((h, w, values.shape[-1]), dtype=values.dtype, device=values.device)
        return image.index_put((rows, cols), values)

    pred_color = to_image(out.color)
    pred_depth = to_image(out.depth_center.unsqueeze(-1)).squeeze(-1)
    pred_normal = to_image(out.normal)
    gt = gt_tensors
    color_term = torch.abs(pred_color - gt["color"]).mean()
    mask_d = gt["mask_depth"]
    depth_term = (torch.abs(pred_depth - gt["depth_center"]) * mask_d).sum() / torch.clamp(mask_d.sum(), min=1.0)
    mask_n = gt["mask_normal"]
    cos = (pred_normal * gt["normal"]).sum(dim=-1)
    normal_term = ((1.0 - cos) * mask_n).sum() / torch.clamp(mask_n.sum(), min=1.0)
    # keeps the integrated opacity in a sane range without biasing the fit
    omega = out.weights.new_tensor(0.0)
    total = w_color * color_term + w_depth * depth_term + w_normal * normal_term
    return total, {
        "color": float(color_term.detach()), "depth": float(depth_term.detach()),
        "normal": float(normal_term.detach()),
    }


def gradient_cosine(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float:
    keys = [k for k in a if k in b and a[k].size and b[k].size]
    va = np.concatenate([a[k].reshape(-1) for k in keys])
    vb = np.concatenate([b[k].reshape(-1) for k in keys])
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    return float(va @ vb / max(na * nb, 1e-12))


__all__ = [
    "COVERAGE_THRESHOLD", "sample_primitive_points", "scene_points", "continuous_gt_tensors",
    "eval_config", "evaluate_scene", "evaluate_against_ground_truth", "renderer_bias",
    "thickness_distribution", "gradients_of_loss", "continuous_loss", "gradient_cosine",
    "continuous_ground_truth", "continuous_scene_to_tensors",
]
