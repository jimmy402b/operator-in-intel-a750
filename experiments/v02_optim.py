"""Shared v0.2 optimisation helpers (used by Phase 9 and Phase 10).

Every final parameter set is scored by **re-rendering with the oracle**, so the
score is renderer-independent.  Depth is scored under the unified CENTER_PROXY
convention (``evaluate_scene(..., depth_convention="center")``), which fixes the
v0.1 problem where each renderer was compared against the other renderer's native
depth definition.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from eggs_proto.budget_policy import BudgetPolicy, make_policy
from eggs_proto.budget_renderer import BudgetedRenderer
from eggs_proto.buffers import oracle_ground_truth
from eggs_proto.depth_conventions import oracle_center_proxy_target
from eggs_proto.optimization import gt_tensors
from eggs_proto.render_core import RayBatch, RenderConfig, SceneTensors, render_rays
from eggs_proto.types import Scene


def build_gt(
    target: Scene,
    batch: RayBatch,
    cfg: RenderConfig,
    shape: tuple[int, int],
    depth_convention: str = "center",
    dtype: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    """Ground-truth tensors for training, with a unified depth definition."""
    gt = oracle_ground_truth(target, cfg)
    tensors = gt_tensors(gt, dtype)
    if depth_convention == "center":
        ref = oracle_center_proxy_target(target, batch, cfg)
        image = np.zeros(shape, dtype=np.float64)
        rows = batch.pixel_ids[:, 0]
        cols = batch.pixel_ids[:, 1]
        image[rows, cols] = ref
        tensors["depth"] = torch.as_tensor(image, dtype=dtype)
    return tensors


def budget_policy(kind: str) -> BudgetPolicy | None:
    """Parse a renderer kind into a budget policy.

    Accepted forms: ``budget:GlobalTopRisk:0.10`` and ``GlobalTopRisk@10``
    (a number > 1 is read as a percentage).
    """
    if kind.startswith("budget:"):
        parts = kind.split(":")
        name = parts[1] if len(parts) > 1 else "GlobalTopRisk"
        fraction = float(parts[2]) if len(parts) > 2 else 0.1
        return make_policy(name, budget_fraction=fraction, seed=0)
    if "@" in kind:
        name, raw = kind.split("@", 1)
        value = float(raw)
        fraction = value / 100.0 if value > 1.0 else value
        return make_policy(name, budget_fraction=fraction, seed=0)
    return None


def make_forward(kind: str, cfg: RenderConfig) -> Callable[[SceneTensors, RayBatch], Any]:
    """Differentiable forward pass for a renderer kind.

    ``kind`` is ``"fast"``, ``"oracle"`` or ``"budget:<policy>:<fraction>"``.
    """
    policy = budget_policy(kind)
    if policy is None:
        if kind not in ("fast", "oracle"):
            raise ValueError(f"unknown renderer kind {kind!r}")
        return lambda st, batch: render_rays(Scene(), batch, kind, cfg, tensors=st)  # type: ignore[arg-type]

    renderer = BudgetedRenderer(cfg, policy, measure_timings=False)

    def forward(st: SceneTensors, batch: RayBatch) -> Any:
        return renderer.render_batch(
            Scene(), batch, tensors=st, differentiable=True, budget_fraction=policy.budget_fraction
        )

    forward.renderer = "budgeted"  # type: ignore[attr-defined]
    forward.policy = policy  # type: ignore[attr-defined]
    return forward


def equal_sample_iterations(
    base_fraction: float,
    reference_iterations: int,
    fraction: float,
    max_iterations: int | None = None,
) -> int:
    """Iterations that spend the same number of *exact ray evaluations*.

    A run with exact fraction ``f`` for ``n`` iterations spends ``n * f``
    full-image exact passes.  The reference configuration is
    ``reference_iterations * base_fraction`` passes, so a renderer with
    fraction ``f`` may run ``reference_iterations * base_fraction / f``
    iterations.
    """
    if fraction <= 0.0:
        return int(reference_iterations)
    value = reference_iterations * base_fraction / fraction
    n = int(round(value))
    if max_iterations is not None:
        n = min(n, int(max_iterations))
    return max(1, n)


def renderer_label(kind: str) -> str:
    """Canonical short label, e.g. ``GlobalTopRisk@10``."""
    policy = budget_policy(kind)
    if policy is not None:
        return f"{policy.name}@{int(round(policy.budget_fraction * 100))}"
    return kind
