"""Consistent differentiable renderer for the continuous family (v0.5).

The v0.4 renderer had two paths (``fast`` / ``exact``) with a fixed panel layout
and no tail handling.  This module exposes the *same* density integral as one
configurable renderer with four modes and four consistency knobs:

=============  ==================================================================
mode           meaning
=============  ==================================================================
``fast``       depth-sorted analytic alpha (v0.4 training path)
``exact``      high-precision reference (>= 32 nodes per panel, v0.4 eval path)
``fixed_node`` panels from ``panel_scheme`` with exactly ``node_count`` nodes
``adaptive_node`` adaptive-support panels with ``node_count`` nodes
=============  ==================================================================

knobs: ``panel_scheme`` (fixed_sigma / adaptive_support / quantile_support),
``tail_correction`` (none / analytic / extended), ``depth_mode``
(center / emission), ``dtype`` (float64 / float32) and ``surface_safe``
(clamp ``h`` to ``h_safe`` so a surface-limit primitive never underflows).

Every knob maps onto ``ContinuousRenderConfig`` fields, so the renderer stays a
thin, testable wrapper around one implementation (no duplicated math).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import torch

from .continuous_renderer import (
    ContinuousRenderConfig,
    ContinuousRenderOutput,
    ContinuousSceneTensors,
    continuous_scene_to_tensors,
    render_rays_continuous,
)
from .continuous_types import ContinuousScene
from .render_core import RayBatch

MODES: tuple[str, ...] = ("fast", "exact", "fixed_node", "adaptive_node")
PANEL_SCHEMES: tuple[str, ...] = ("fixed_sigma", "adaptive_support", "quantile_support")
TAIL_MODES: tuple[str, ...] = ("none", "analytic", "extended")
DEPTH_MODES: tuple[str, ...] = ("center", "emission")


@dataclass
class ConsistentRendererSpec:
    """Serialisable description of one consistent-renderer configuration."""

    panel_scheme: str = "fixed_sigma"
    node_count: int = 8
    tail_correction: str = "analytic"
    depth_mode: str = "emission"
    dtype: str = "float64"
    surface_safe: bool = True
    h_safe: float = 2e-5
    k_sigma_panel: float = 6.0
    k_sigma_support: float = 6.0
    max_active: int = 32
    ray_chunk: int = 64

    def __post_init__(self) -> None:
        if self.panel_scheme not in PANEL_SCHEMES:
            raise ValueError(f"unknown panel_scheme {self.panel_scheme!r}")
        if self.tail_correction not in TAIL_MODES:
            raise ValueError(f"unknown tail_correction {self.tail_correction!r}")
        if self.depth_mode not in DEPTH_MODES:
            raise ValueError(f"unknown depth_mode {self.depth_mode!r}")
        if self.dtype not in ("float64", "float32"):
            raise ValueError("dtype must be float64 or float32")
        if int(self.node_count) < 2:
            raise ValueError("node_count must be >= 2")

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    def config(self, mode: str, *, exact_nodes: int = 32) -> ContinuousRenderConfig:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r} (expected one of {MODES})")
        if mode == "fast":
            path = "fast"
            nodes = self.node_count
            scheme = self.panel_scheme
        elif mode == "exact":
            path = "exact"
            nodes = int(exact_nodes)
            scheme = "fixed_sigma"
        elif mode == "fixed_node":
            path = "exact"
            nodes = int(self.node_count)
            scheme = self.panel_scheme
        else:  # adaptive_node
            path = "exact"
            nodes = int(self.node_count)
            scheme = "adaptive_support"
        return ContinuousRenderConfig(
            k_sigma_support=float(self.k_sigma_support),
            k_sigma_panel=float(self.k_sigma_panel),
            gl_nodes=int(nodes),
            max_active=int(self.max_active),
            ray_chunk=int(self.ray_chunk),
            dtype=str(self.dtype),
            mode=path,
            panel_scheme=scheme,
            tail_correction=str(self.tail_correction),
            surface_safe=bool(self.surface_safe),
            h_safe=float(self.h_safe),
            depth_mode=str(self.depth_mode),
        )


class ConsistentContinuousRenderer:
    """One density model, several consistency profiles."""

    def __init__(
        self,
        panel_scheme: str = "fixed_sigma",
        node_count: int = 8,
        tail_correction: str = "analytic",
        depth_mode: str = "emission",
        *,
        dtype: str = "float64",
        surface_safe: bool = True,
        h_safe: float = 2e-5,
        k_sigma_panel: float = 6.0,
        k_sigma_support: float = 6.0,
        max_active: int = 32,
        ray_chunk: int = 64,
    ) -> None:
        self.spec = ConsistentRendererSpec(
            panel_scheme=panel_scheme, node_count=int(node_count),
            tail_correction=tail_correction, depth_mode=depth_mode, dtype=dtype,
            surface_safe=bool(surface_safe), h_safe=float(h_safe),
            k_sigma_panel=float(k_sigma_panel), k_sigma_support=float(k_sigma_support),
            max_active=int(max_active), ray_chunk=int(ray_chunk),
        )

    # ---- introspection -------------------------------------------------
    def config_for(self, mode: str) -> ContinuousRenderConfig:
        return self.spec.config(mode)

    def describe(self) -> dict[str, Any]:
        return {**self.spec.as_dict(), "modes": list(MODES)}

    def sample_cost(self, mode: str) -> float:
        """Quadrature samples per ray, relative to the fast path (1.0 = free)."""
        if mode == "fast":
            return 1.0
        panels = {"fixed_sigma": 3, "adaptive_support": 7,
                  "quantile_support": 5}["fixed_sigma" if mode == "exact" else
                                        ("adaptive_support" if mode == "adaptive_node"
                                         else self.spec.panel_scheme)]
        nodes = 32 if mode == "exact" else int(self.spec.node_count)
        return float(panels * nodes) / 3.0

    # ---- rendering -----------------------------------------------------
    def render_batch(
        self,
        tensors: ContinuousSceneTensors,
        batch: RayBatch,
        mode: str = "fast",
        *,
        color_matrix: torch.Tensor | None = None,
        chunk: int | None = None,
    ) -> ContinuousRenderOutput:
        if tensors.dtype != batch.dtype:
            batch = RayBatch(
                origin=batch.origin.to(tensors.dtype),
                direction=batch.direction.to(tensors.dtype),
                near=batch.near.to(tensors.dtype),
                far=batch.far.to(tensors.dtype),
                pixel_ids=batch.pixel_ids,
            )
        return render_rays_continuous(
            batch, tensors, self.config_for(mode), chunk=chunk, color_matrix=color_matrix
        )

    def render_scene(
        self, scene: ContinuousScene, mode: str = "fast", *,
        color_matrix: torch.Tensor | None = None,
    ) -> ContinuousRenderOutput:
        cfg = self.config_for(mode)
        st = continuous_scene_to_tensors(scene, cfg)
        batch = RayBatch.from_rays(scene.rays, None)
        return self.render_batch(st, batch, mode, color_matrix=color_matrix)

    def render_ray(self, scene: ContinuousScene, ray, mode: str = "fast") -> ContinuousRenderOutput:
        one = ContinuousScene(primitives=list(scene.primitives), rays=[ray], name=scene.name)
        return self.render_scene(one, mode)

    # ---- image buffers --------------------------------------------------
    def render_buffers(self, scene: ContinuousScene, mode: str = "fast") -> dict[str, np.ndarray]:
        out = self.render_scene(scene, mode)
        data = out.to_numpy()
        h, w = scene.image_shape()
        pids = out.pixel_ids
        if pids is None:
            pids = np.asarray([r.pixel_id if r.pixel_id is not None else (-1, -1)
                               for r in scene.rays])
        rows, cols = pids[:, 0], pids[:, 1]
        buffers: dict[str, Any] = {}
        for key in ("color", "normal"):
            buf = np.zeros((h, w, 3), dtype=np.float64)
            buf[rows, cols] = data[key]
            buffers[key] = buf
        for key in ("transmittance", "depth_center", "depth_emission", "alpha_coverage",
                    "n_quadrature"):
            buf = np.zeros((h, w), dtype=np.float64)
            buf[rows, cols] = np.asarray(data[key], dtype=np.float64)
            buffers[key] = buf
        buffers["depth"] = buffers["depth_center"] if self.spec.depth_mode == "center" \
            else buffers["depth_emission"]
        buffers["weights"] = data["weights"]
        buffers["pixel_ids"] = pids
        return buffers


def spec_grid(
    panel_schemes: Iterable[str] = PANEL_SCHEMES,
    node_counts: Iterable[int] = (4, 6, 8, 12, 16),
    tail_modes: Iterable[str] = TAIL_MODES,
    dtypes: Iterable[str] = ("float64", "float32"),
) -> list[ConsistentRendererSpec]:
    """Cartesian product used by the Phase 32 ablation."""
    out = []
    for scheme in panel_schemes:
        for nodes in node_counts:
            for tail in tail_modes:
                for dtype in dtypes:
                    out.append(ConsistentRendererSpec(
                        panel_scheme=scheme, node_count=int(nodes),
                        tail_correction=tail, dtype=dtype,
                    ))
    return out


__all__ = [
    "MODES", "PANEL_SCHEMES", "TAIL_MODES", "DEPTH_MODES", "ConsistentRendererSpec",
    "ConsistentContinuousRenderer", "spec_grid",
]
