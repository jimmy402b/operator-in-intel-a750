"""Measurement harness for renderer consistency (v0.5 Phase 31/32).

Compares a candidate renderer profile against the high-precision reference and
reports the quantities the manual asks for: colour / alpha / depth error,
gradient cosine and relative L2, quadrature samples, wall-clock and NaN count.

Also contains the image metrics that Phase 33 needs (SSIM; LPIPS status).
"""

from __future__ import annotations

import time
from typing import Any, Iterable, Mapping

import numpy as np
import torch

from .consistent_renderer import ConsistentContinuousRenderer, ConsistentRendererSpec
from .continuous_renderer import (
    ContinuousRenderConfig,
    ContinuousRenderOutput,
    ContinuousSceneTensors,
    continuous_scene_to_tensors,
    render_rays_continuous,
)
from .continuous_types import ContinuousScene
from .render_core import RayBatch

_FUNCTIONAL_FIELDS = ("center", "normal", "scale_u", "scale_v", "thickness",
                      "integrated_density", "color")


# --------------------------------------------------------------------------- #
# image metrics
# --------------------------------------------------------------------------- #
def ssim_rgb(pred: np.ndarray, ref: np.ndarray, sigma: float = 1.5, data_range: float = 1.0) -> float:
    """Standard Gaussian-window SSIM, averaged over channels (numpy, float64).

    The window is truncated at 3 sigma and clamped to the image, so it also works
    on the 16x16 buffers used in this round (no ``skimage`` dependency).
    """
    a = np.asarray(pred, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError("ssim_rgb expects two (H, W, 3) arrays of equal shape")
    radius = int(max(1, round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    kernel = np.outer(g, g)
    k1, k2 = 0.01, 0.03
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    def blur(img: np.ndarray) -> np.ndarray:
        h, w = img.shape
        pad = np.pad(img, radius, mode="edge")
        out = np.zeros_like(img)
        for dy in range(2 * radius + 1):
            for dx in range(2 * radius + 1):
                out += kernel[dy, dx] * pad[dy:dy + h, dx:dx + w]
        return out

    values = []
    for c in range(a.shape[2]):
        mu_a = blur(a[..., c])
        mu_b = blur(b[..., c])
        var_a = blur(a[..., c] ** 2) - mu_a**2
        var_b = blur(b[..., c] ** 2) - mu_b**2
        cov = blur(a[..., c] * b[..., c]) - mu_a * mu_b
        ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
            (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
        )
        values.append(float(np.mean(ssim_map)))
    return float(np.mean(values))


def lpips_status() -> dict[str, Any]:
    """LPIPS availability probe (the manual asks for LPIPS in Phase 33)."""
    missing = []
    for module in ("torchvision", "lpips"):
        try:  # pragma: no cover - import-only probe
            __import__(module)
        except Exception:
            missing.append(module)
    return {
        "available": not missing,
        "missing_modules": missing,
        "reason": (
            "none" if not missing else
            "no pretrained LPIPS / AlexNet weights are available offline in this "
            "environment; LPIPS is reported as unavailable instead of substituting "
            "a hand-made proxy metric"
        ),
    }


# --------------------------------------------------------------------------- #
# renderer comparison
# --------------------------------------------------------------------------- #
def _arr(value) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().astype(np.float64)
    return np.asarray(value, dtype=np.float64)


def compare_outputs(ref: ContinuousRenderOutput, test: ContinuousRenderOutput) -> dict[str, float]:
    """Per-ray error of ``test`` against the ``ref`` output."""
    color_ref, color_test = _arr(ref.color), _arr(test.color)
    trans_ref, trans_test = _arr(ref.transmittance), _arr(test.transmittance)
    dc_ref, dc_test = _arr(ref.depth_center), _arr(test.depth_center)
    de_ref, de_test = _arr(ref.depth_emission), _arr(test.depth_emission)
    n_ref, n_test = _arr(ref.normal), _arr(test.normal)
    cos = np.clip(np.sum(n_ref * n_test, axis=-1), -1.0, 1.0)
    return {
        "color_l1": float(np.mean(np.abs(color_test - color_ref))),
        "color_l2": float(np.sqrt(np.mean((color_test - color_ref) ** 2))),
        "color_max": float(np.max(np.abs(color_test - color_ref))),
        "alpha_l1": float(np.mean(np.abs((1.0 - trans_test) - (1.0 - trans_ref)))),
        "alpha_max": float(np.max(np.abs((1.0 - trans_test) - (1.0 - trans_ref)))),
        "transmittance_l1": float(np.mean(np.abs(trans_test - trans_ref))),
        "depth_center_l1": float(np.mean(np.abs(dc_test - dc_ref))),
        "depth_center_max": float(np.max(np.abs(dc_test - dc_ref))),
        "depth_emission_l1": float(np.mean(np.abs(de_test - de_ref))),
        "depth_emission_max": float(np.max(np.abs(de_test - de_ref))),
        "normal_deg_mean": float(np.mean(np.degrees(np.arccos(cos)))),
        "nan_count": int(np.sum(~np.isfinite(color_test))) + int(np.sum(~np.isfinite(_arr(test.depth_emission)))),
    }


def functional_gradient(scene: ContinuousScene, cfg: ContinuousRenderConfig) -> np.ndarray:
    """Flat gradient of the standard render functional under one configuration."""
    st = continuous_scene_to_tensors(scene, cfg)
    batch = RayBatch.from_rays(scene.rays, None)
    for name in _FUNCTIONAL_FIELDS:
        getattr(st, name).requires_grad_(True)
    out = render_rays_continuous(batch, st, cfg)
    functional = out.color.pow(2).sum() + out.depth_emission.sum() + (1.0 - out.transmittance).sum()
    for name in _FUNCTIONAL_FIELDS:
        getattr(st, name).grad = None
    functional.backward()
    parts = []
    for name in _FUNCTIONAL_FIELDS:
        g = getattr(st, name).grad
        parts.append(np.zeros(0) if g is None else g.detach().cpu().numpy().reshape(-1))
    return np.concatenate(parts)


def compare_gradients(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    """Cosine / relative L2 between two flattened gradient vectors."""
    a = np.asarray(reference, dtype=np.float64).reshape(-1)
    b = np.asarray(candidate, dtype=np.float64).reshape(-1)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return {
        "grad_cosine": float(a @ b / max(na * nb, 1e-30)),
        "grad_rel_l2": float(np.linalg.norm(b - a) / max(0.5 * (na + nb), 1e-30)),
        "grad_norm_ref": na,
        "grad_norm_test": nb,
    }


def gradient_consistency(
    scene: ContinuousScene,
    ref_cfg: ContinuousRenderConfig,
    test_cfg: ContinuousRenderConfig,
    *,
    fields: Iterable[str] = _FUNCTIONAL_FIELDS,
) -> dict[str, float]:
    """Gradient of one scalar functional under two renderer configurations."""
    st = continuous_scene_to_tensors(scene, ref_cfg)
    batch = RayBatch.from_rays(scene.rays, None)
    out: dict[str, list[float]] = {}
    for label, cfg in (("ref", ref_cfg), ("test", test_cfg)):
        st = continuous_scene_to_tensors(scene, cfg)
        for name in fields:
            getattr(st, name).requires_grad_(True)
        config = ContinuousRenderConfig(**{**cfg.as_dict()})
        o = render_rays_continuous(batch, st, config)
        functional = o.color.pow(2).sum() + o.depth_emission.sum() + (1.0 - o.transmittance).sum()
        for name in fields:
            getattr(st, name).grad = None
        functional.backward()
        grads = []
        for name in fields:
            g = getattr(st, name).grad
            grads.append(np.zeros(0) if g is None else g.detach().cpu().numpy().reshape(-1))
        out[label] = np.concatenate(grads)
    a, b = out["ref"], out["test"]
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return {
        "grad_cosine": float(a @ b / max(na * nb, 1e-30)),
        "grad_rel_l2": float(np.linalg.norm(b - a) / max(0.5 * (na + nb), 1e-30)),
        "grad_norm_ref": na,
        "grad_norm_test": nb,
    }


def consistency_row(
    scene: ContinuousScene,
    renderer: ConsistentContinuousRenderer,
    mode: str,
    *,
    reference: str = "exact",
    with_gradients: bool = False,
) -> dict[str, Any]:
    """One measurement row: profile vs reference, cost included."""
    ref_cfg = renderer.config_for(reference)
    cfg = renderer.config_for(mode)
    ref_out = renderer.render_scene(scene, reference)
    t0 = time.perf_counter()
    out = renderer.render_scene(scene, mode)
    wall = time.perf_counter() - t0
    row: dict[str, Any] = {
        "mode": mode,
        "renderer_mode": cfg.mode,
        "panel_scheme": cfg.panel_scheme,
        "node_count": int(cfg.gl_nodes),
        "tail_correction": cfg.tail_correction,
        "dtype": cfg.dtype,
        "n_rays": int(len(scene.rays)),
        "n_primitives": int(scene.n_primitives),
        **renderer.spec.as_dict(),
        **compare_outputs(ref_out, out),
        "quadrature_mean": float(np.mean(_arr(out.n_quadrature))),
        "wall_seconds": float(wall),
        "wall_per_ray_ms": float(1000.0 * wall / max(len(scene.rays), 1)),
        "sample_ratio": float(renderer.sample_cost(mode)),
    }
    if with_gradients:
        row.update(gradient_consistency(scene, ref_cfg, cfg))
    return row


__all__ = [
    "functional_gradient", "compare_gradients", "ssim_rgb", "lpips_status", "compare_outputs", "gradient_consistency",
    "consistency_row",
]
