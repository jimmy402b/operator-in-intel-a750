"""EGGS-style fast renderer: primitive sorting + front-to-back alpha blending.

This reproduces the *compositing semantics* of EGGS (2D surfels enter as
surface events, 3D Gaussians as single-primitive alpha layers, both sorted by
centre depth), not its CUDA implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .oracle_renderer import render_output_to_result
from .render_core import RayBatch, RenderConfig, RenderOutput, render_rays
from .types import CompositingResult, Ray, Scene


@dataclass
class EggsRenderer:
    config: RenderConfig

    def render_batch(self, scene: Scene, batch: RayBatch, chunk: int | None = None) -> RenderOutput:
        return render_rays(scene, batch, "fast", self.config, chunk=chunk)

    def render_scene(self, scene: Scene) -> RenderOutput:
        return self.render_batch(scene, RayBatch.from_rays(scene.rays, self.config))

    def render_ray(self, scene: Scene, ray: Ray) -> CompositingResult:
        out = self.render_batch(scene, RayBatch.from_rays([ray], self.config))
        return render_output_to_result(scene, out, 0, "eggs_fast")


def first_order_weights(
    alphas: np.ndarray, depths: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Reference NumPy implementation of the fast path (used by the unit tests)."""
    order = np.argsort(depths, kind="stable")
    alpha = alphas[order]
    t_before = np.concatenate([[1.0], np.cumprod(1.0 - alpha)[:-1]])
    weights = alpha * t_before
    transmittance = float(np.prod(1.0 - alpha))
    return weights, order, transmittance
