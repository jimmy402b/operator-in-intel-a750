"""Independent (oracle-based) evaluation suite for v0.3 training runs.

Every final parameter set is re-rendered by the oracle renderer; the training
renderer's own view is reported separately and never as the primary metric.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .buffers import oracle_ground_truth, render_buffers
from .depth_conventions import DepthConvention, compute_depth_metrics, oracle_center_proxy_target
from .metrics import (
    chamfer_distance,
    depth_mae,
    normal_angular_error,
    psnr,
    rgb_mse,
    transmittance_error,
)
from .render_core import RayBatch, RenderConfig, render_rays
from .types import Scene


def _centers(scene: Scene) -> np.ndarray:
    return np.array([p.mean for p in scene.gaussians_3d] + [s.center for s in scene.surfels_2d])


def evaluate_final(
    trained: Scene,
    target: Scene,
    batch: RayBatch,
    cfg: RenderConfig,
    shape: tuple[int, int],
    *,
    gt: Any | None = None,
    own_renderer: str | None = None,
    include_fast_render: bool = True,
) -> dict[str, float]:
    """Full evaluation of a trained parameter set (oracle re-rendering by default)."""
    gt = gt if gt is not None else oracle_ground_truth(target, cfg)
    oracle = render_buffers(trained, "oracle", cfg)
    covered = (1.0 - gt.transmittance) >= 0.05
    dmask = covered & np.isfinite(gt.depth)
    nmask = np.linalg.norm(gt.normal, axis=-1) > 1e-8

    # depth under both conventions
    center_pred = oracle["depth_center"]
    center_ref = np.zeros(shape, dtype=np.float64)
    rows = np.asarray(batch.pixel_ids)[:, 0]
    cols = np.asarray(batch.pixel_ids)[:, 1]
    center_ref[rows, cols] = oracle_center_proxy_target(target, batch, cfg)
    depth_center = compute_depth_metrics(center_pred, center_ref, DepthConvention.CENTER_PROXY, dmask)
    depth_emission = compute_depth_metrics(
        oracle["depth"], gt.depth, DepthConvention.EMISSION_MOMENT, dmask
    )

    out: dict[str, float] = {
        "oracle_psnr": psnr(oracle["color"], gt.color),
        "oracle_mse": rgb_mse(oracle["color"], gt.color),
        "depth_mae_center": depth_center["depth_mae"],
        "depth_rmse_center": depth_center["depth_rmse"],
        "depth_mae_emission": depth_emission["depth_mae"],
        "depth_n_center": float(depth_center["n"]),
        "chamfer": chamfer_distance(_centers(trained), _centers(target)),
        "normal_error_deg": normal_angular_error(oracle["normal"], gt.normal, nmask),
        "transmittance_mae": transmittance_error(oracle["transmittance"], gt.transmittance),
    }
    if include_fast_render:
        fast = render_buffers(trained, "fast", cfg)
        out["fast_psnr_of_params"] = psnr(fast["color"], gt.color)
        out["fast_mse_of_params"] = rgb_mse(fast["color"], gt.color)
    if own_renderer is not None:
        own = render_buffers(trained, own_renderer, cfg)  # type: ignore[arg-type]
        out["own_renderer_psnr"] = psnr(own["color"], gt.color)
    return out


def evaluate_trajectory(
    trained: Scene,
    target: Scene,
    batch: RayBatch,
    cfg: RenderConfig,
    gt: Any,
    shape: tuple[int, int],
    *,
    include_fast: bool = True,
) -> dict[str, float]:
    """Cheap subset used inside the training loop (oracle PSNR, depth, fast PSNR)."""
    oracle = render_buffers(trained, "oracle", cfg)
    covered = (1.0 - gt.transmittance) >= 0.05
    dmask = covered & np.isfinite(gt.depth)
    center_ref = np.zeros(shape, dtype=np.float64)
    rows = np.asarray(batch.pixel_ids)[:, 0]
    cols = np.asarray(batch.pixel_ids)[:, 1]
    center_ref[rows, cols] = oracle_center_proxy_target(target, batch, cfg)
    depth = compute_depth_metrics(oracle["depth_center"], center_ref, DepthConvention.CENTER_PROXY, dmask)
    out = {
        "oracle_psnr": psnr(oracle["color"], gt.color),
        "oracle_mse": rgb_mse(oracle["color"], gt.color),
        "depth_mae_center": depth["depth_mae"],
    }
    if include_fast:
        fast = render_buffers(trained, "fast", cfg)
        out["fast_psnr"] = psnr(fast["color"], gt.color)
        out["fast_mse"] = rgb_mse(fast["color"], gt.color)
    return out


def evaluate_ray_subset(
    scene: Scene,
    batch: RayBatch,
    batch_subset: RayBatch,
    cfg: RenderConfig,
    gt: Any,
    index: np.ndarray,
) -> dict[str, float]:
    """PSNR/MSE on a ray subset (used for the pivot analysis of selected rays)."""
    out = render_rays(scene, batch_subset, "oracle", cfg)
    gt_color = gt.color.reshape(-1, 3)[index]
    return {"psnr": psnr(out.color.detach().numpy(), gt_color), "mse": rgb_mse(out.color.detach().numpy(), gt_color)}
