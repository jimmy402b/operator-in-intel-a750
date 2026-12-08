"""Image buffer helpers: rays -> (H, W, C) arrays, ground-truth construction."""

from __future__ import annotations

from typing import Any

import numpy as np

from .render_core import RayBatch, RenderConfig, render_rays
from .types import GroundTruth, Scene

_BUFFER_KEYS = ("color", "depth", "normal", "transmittance", "risk", "n_samples", "n_components",
                "n_expensive_components", "expensive")


def image_shape(scene: Scene) -> tuple[int, int]:
    pids = [r.pixel_id for r in scene.rays if r.pixel_id is not None]
    if not pids:
        raise ValueError("scene rays have no pixel ids")
    h = max(p[0] for p in pids) + 1
    w = max(p[1] for p in pids) + 1
    return h, w


def render_buffers(
    scene: Scene, mode: str, cfg: RenderConfig, chunk: int | None = None
) -> dict[str, np.ndarray]:
    """Render the scene's rays and reshape buffers into images / per-ray arrays."""
    out = render_rays(scene, RayBatch.from_rays(scene.rays, cfg), mode, cfg, chunk=chunk)  # type: ignore[arg-type]
    data = out.to_numpy()
    h, w = image_shape(scene)
    pids = out.pixel_ids
    if pids is None:
        pids = np.asarray([r.pixel_id if r.pixel_id is not None else (-1, -1) for r in scene.rays])
    rows, cols = pids[:, 0], pids[:, 1]
    buffers: dict[str, Any] = {}
    for key in ("color", "normal"):
        buf = np.zeros((h, w, 3), dtype=np.float64)
        buf[rows, cols] = data[key]
        buffers[key] = buf
    for key in ("depth", "transmittance", "risk", "n_samples", "n_components",
                "n_expensive_components", "expensive"):
        buf = np.zeros((h, w), dtype=np.float64)
        buf[rows, cols] = data[key].astype(np.float64)
        buffers[key] = buf
    # both depth conventions (v0.2): CENTER_PROXY is available everywhere,
    # EMISSION_MOMENT only where the renderer integrates the radiation
    if "depth_center" in data:
        buf = np.zeros((h, w), dtype=np.float64)
        buf[rows, cols] = data["depth_center"]
        buffers["depth_center"] = buf
    if "depth_emission" in data:
        buf = np.full((h, w), np.nan, dtype=np.float64)
        buf[rows, cols] = data["depth_emission"]
        buffers["depth_emission"] = buf
    elif mode in ("oracle", "adaptive"):
        # these paths integrate the radiation, so their native depth *is* the
        # emission first moment
        buffers["depth_emission"] = buffers["depth"].copy()
    else:
        buffers["depth_emission"] = np.full((h, w), np.nan, dtype=np.float64)
    buffers["weights"] = data["weights"]
    buffers["pixel_ids"] = pids
    buffers["n_rays"] = np.array([len(scene.rays)])
    return buffers


def oracle_ground_truth(scene: Scene, cfg: RenderConfig) -> GroundTruth:
    """High-precision reference buffers (float64 oracle)."""
    cfg_o = RenderConfig(**{**cfg.as_dict(), "dtype": "float64"})
    buf = render_buffers(scene, "oracle", cfg_o)
    return GroundTruth(
        color=buf["color"],
        depth=buf["depth"],
        normal=buf["normal"],
        transmittance=buf["transmittance"],
        alpha_coverage=1.0 - buf["transmittance"],
        num_samples=buf["n_samples"],
        resolution=buf["color"].shape[:2],
    )


def depth_valid_mask(gt: GroundTruth, coverage_threshold: float = 0.05) -> np.ndarray:
    covered = (1.0 - gt.transmittance) >= coverage_threshold
    return covered & np.isfinite(gt.depth)


def normal_valid_mask(gt: GroundTruth) -> np.ndarray:
    return np.linalg.norm(gt.normal, axis=-1) > 1e-8
