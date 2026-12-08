"""Budgeted renderer: fast path for most rays, exact path for a fixed number.

Pipeline (per batch / per image group):

1. **candidate generation** — build the per-ray active primitive set;
2. **risk pass** — overlap graph -> analytic risk score per ray (no integration);
3. **ray selection** — a :class:`~eggs_proto.budget_policy.BudgetPolicy` picks
   exactly ``budget_fraction * n_rays`` rays;
4. **fast render** — the cheap path on the complement;
5. **exact render** — the float64 oracle on the selected rays only;
6. **merge** — combine the two outputs and keep the mask + accounting.

This is the v0.2 "whole-ray routing" baseline: it does not restructure overlap
components, which keeps the policy, the cost accounting and the eventual CUDA
translation simple.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from .budget_policy import BudgetPolicy, selection_stats, target_count
from .render_core import (
    ActiveSet,
    RayBatch,
    RenderConfig,
    SceneTensors,
    _cumulative_front_to_back,
    _gather_items,
    _sort_by_depth,
    build_active_set,
    build_components,
    ray_risk,
    render_rays,
    scene_to_tensors,
)
from .types import Scene


@dataclass
class BudgetedResult:
    """Merged output of the budgeted renderer plus selection accounting."""

    color: torch.Tensor
    depth: torch.Tensor            # native per ray: exact -> emission moment, fast -> centre proxy
    depth_center: torch.Tensor     # CENTER_PROXY for every ray (fair cross-renderer metric)
    depth_emission: torch.Tensor   # EMISSION_MOMENT on exact rays only (NaN elsewhere)
    normal: torch.Tensor
    transmittance: torch.Tensor
    weights: torch.Tensor
    risk: torch.Tensor
    n_samples: torch.Tensor
    exact_mask: np.ndarray
    exact_fraction: float
    policy_name: str
    budget_fraction: float
    timings: dict[str, float] = field(default_factory=dict)
    fast_samples: torch.Tensor | None = None
    renderer_mode: str = "budgeted"
    depth_native_convention: str = "mixed (exact=emission_moment, fast=center_proxy)"

    def to_numpy(self) -> dict[str, np.ndarray]:
        def arr(t: torch.Tensor | None) -> np.ndarray | None:
            return None if t is None else t.detach().cpu().numpy()

        return {
            "color": arr(self.color),
            "depth": arr(self.depth),
            "depth_center": arr(self.depth_center),
            "depth_emission": arr(self.depth_emission),
            "normal": arr(self.normal),
            "transmittance": arr(self.transmittance),
            "weights": arr(self.weights),
            "risk": arr(self.risk),
            "n_samples": arr(self.n_samples),
            "fast_samples": arr(self.fast_samples),
            "exact_mask": self.exact_mask.copy(),
            "exact_fraction": float(self.exact_fraction),
        }


class BudgetedRenderer:
    """Fast + fixed-budget oracle routing (whole-ray routing, v0.2 baseline)."""

    def __init__(
        self,
        cfg: RenderConfig,
        policy: BudgetPolicy,
        *,
        tensors: SceneTensors | None = None,
        measure_timings: bool = True,
    ) -> None:
        self.cfg = cfg
        self.policy = policy
        self._tensors = tensors
        self.measure_timings = measure_timings
        self.renderer_mode = "budgeted"

    # ------------------------------------------------------------------ #
    def _tensors_for(self, scene: Scene) -> SceneTensors:
        if self._tensors is not None:
            return self._tensors
        return scene_to_tensors(scene, self.cfg)

    def _risk_pass(
        self, st: SceneTensors, batch: RayBatch, timings: dict[str, float] | None
    ) -> np.ndarray:
        """Per-ray risk score with no integration (candidate gen + graph + score)."""
        risk_chunks: list[np.ndarray] = []
        chunk = int(self.cfg.ray_chunk)
        for start in range(0, batch.n_rays, chunk):
            sub = batch.slice(slice(start, min(start + chunk, batch.n_rays)))
            t0 = time.perf_counter()
            aset = build_active_set(st, sub, self.cfg)
            if timings is not None:
                timings["candidate_intersection_seconds"] += time.perf_counter() - t0
            t1 = time.perf_counter()
            info = build_components(aset, sub, self.cfg)
            items = {
                "depth": aset.item_depth(sub.near),
                "valid": aset.item_valid(),
                "alpha": aset.item_alpha(),
                "color": aset.item_color(),
            }
            order = _sort_by_depth(items["depth"], items["valid"])
            alpha_sorted = _gather_items(items["alpha"], order)
            t_before_sorted, _ = _cumulative_front_to_back(alpha_sorted)
            t_before_slot = torch.zeros_like(t_before_sorted).scatter_(1, order, t_before_sorted)
            risk_ray, _, _ = ray_risk(aset, info, items["alpha"], items["color"], t_before_slot, self.cfg)
            if timings is not None:
                timings["risk_seconds"] += time.perf_counter() - t1
            risk_chunks.append(risk_ray.detach().cpu().numpy())
        if not risk_chunks:
            return np.zeros(0, dtype=np.float64)
        return np.concatenate(risk_chunks)

    # ------------------------------------------------------------------ #
    def render_batch(
        self,
        scene: Scene,
        batch: RayBatch,
        *,
        tensors: SceneTensors | None = None,
        budget_fraction: float | None = None,
        policy: BudgetPolicy | None = None,
        rng: np.random.Generator | None = None,
        image_ids: np.ndarray | None = None,
        error: np.ndarray | None = None,
        differentiable: bool = False,
    ) -> BudgetedResult:
        cfg = self.cfg
        st = tensors if tensors is not None else self._tensors_for(scene)
        policy = policy or self.policy
        budget = policy.budget_fraction if budget_fraction is None else float(budget_fraction)
        timings = {
            key: 0.0
            for key in (
                "candidate_intersection_seconds",
                "risk_seconds",
                "selection_seconds",
                "fast_render_seconds",
                "exact_render_seconds",
                "merge_seconds",
            )
        } if self.measure_timings else None
        total_start = time.perf_counter()
        n = batch.n_rays

        # --- 1+2: risk pass (no integration, no gradient) ----------------- #
        risk = self._risk_pass(st, batch, timings)

        # --- 4: fast render (needed for selection depth and for the merge) #
        if timings is not None:
            t0 = time.perf_counter()
        if differentiable:
            fast = render_rays(scene, batch, "fast", cfg, tensors=st)
        else:
            with torch.no_grad():
                fast = render_rays(scene, batch, "fast", cfg, tensors=st)
        if timings is not None:
            timings["fast_render_seconds"] += time.perf_counter() - t0

        # --- 3: selection -------------------------------------------------#
        if timings is not None:
            t0 = time.perf_counter()
        depth_for_selection = fast.depth_center.detach().cpu().numpy()
        valid = np.ones(n, dtype=bool)
        if error is not None:
            error = np.asarray(error, dtype=np.float64).reshape(-1)
        mask = policy.select_exact_rays(
            risk,
            valid,
            budget_fraction=budget,
            rng=rng,
            depth=depth_for_selection,
            image_ids=image_ids,
            error=error,
        )
        if timings is not None:
            timings["selection_seconds"] += time.perf_counter() - t0
        exact_idx = np.where(mask)[0]
        exact_fraction = float(exact_idx.size / n) if n else 0.0

        # --- 5: exact render on the selected rays -------------------------- #
        if timings is not None:
            t0 = time.perf_counter()
        if exact_idx.size:
            sub_batch = batch.index(exact_idx)
            if differentiable:
                exact = render_rays(scene, sub_batch, "oracle", cfg, tensors=st)
            else:
                with torch.no_grad():
                    exact = render_rays(scene, sub_batch, "oracle", cfg, tensors=st)
        else:
            exact = None
        if timings is not None:
            timings["exact_render_seconds"] += time.perf_counter() - t0

        # --- 6: merge ------------------------------------------------------ #
        if timings is not None:
            t0 = time.perf_counter()
        idx_t = torch.as_tensor(exact_idx, dtype=torch.long, device=batch.origin.device)
        color = fast.color.clone()
        depth_center = fast.depth_center.clone()
        depth = fast.depth.clone()
        normal = fast.normal.clone()
        transmittance = fast.transmittance.clone()
        weights = fast.weights.clone()
        n_samples = torch.zeros((n,), dtype=torch.long, device=batch.origin.device)
        depth_emission = torch.full((n,), float("nan"), dtype=st.dtype, device=batch.origin.device)
        if exact is not None and exact_idx.size:
            color = color.index_copy(0, idx_t, exact.color)
            depth_center = depth_center.index_copy(0, idx_t, exact.depth_center)
            depth = depth.index_copy(0, idx_t, exact.depth)
            depth_emission = depth_emission.index_copy(0, idx_t, exact.depth)
            normal = normal.index_copy(0, idx_t, exact.normal)
            transmittance = transmittance.index_copy(0, idx_t, exact.transmittance)
            weights = weights.index_copy(0, idx_t, exact.weights)
            n_samples = n_samples.index_copy(0, idx_t, exact.n_samples.to(torch.long))
        if timings is not None:
            timings["merge_seconds"] += time.perf_counter() - t0
            total = time.perf_counter() - total_start
            timings["total_seconds"] = total
            timings["dispatch_seconds"] = max(
                0.0, total - sum(v for k, v in timings.items() if k in (
                    "candidate_intersection_seconds",
                    "risk_seconds",
                    "selection_seconds",
                    "fast_render_seconds",
                    "exact_render_seconds",
                    "merge_seconds",
                ))
            )

        return BudgetedResult(
            color=color,
            depth=depth,
            depth_center=depth_center,
            depth_emission=depth_emission,
            normal=normal,
            transmittance=transmittance,
            weights=weights,
            risk=torch.as_tensor(risk, dtype=st.dtype, device=batch.origin.device),
            n_samples=n_samples,
            exact_mask=mask,
            exact_fraction=exact_fraction,
            policy_name=policy.name,
            budget_fraction=budget,
            timings=timings or {},
            fast_samples=fast.n_samples,
        )

    # ------------------------------------------------------------------ #
    def render_scene(self, scene: Scene, **kwargs: Any) -> BudgetedResult:
        batch = RayBatch.from_rays(scene.rays, self.cfg)
        return self.render_batch(scene, batch, **kwargs)

    def render_ray(self, scene: Scene, ray: Any) -> BudgetedResult:
        return self.render_batch(scene, RayBatch.from_rays([ray], self.cfg))


# --------------------------------------------------------------------------- #
# multi-image routing (needed for PerImageTopRisk)
# --------------------------------------------------------------------------- #
def render_group(
    scenes: Sequence[Scene],
    cfg: RenderConfig,
    policy: BudgetPolicy,
    *,
    budget_fraction: float | None = None,
    seed: int = 0,
) -> tuple[list[BudgetedResult], dict[str, Any]]:
    """Render several images and route the budget *across* the group.

    ``GlobalTopRisk`` spends the whole budget on the images with the highest risk
    (which can starve the others), while ``PerImageTopRisk`` gives every image its
    own quota.  This function makes that difference measurable.
    """
    if not scenes:
        return [], {}
    budget = policy.budget_fraction if budget_fraction is None else float(budget_fraction)
    rng = np.random.default_rng(seed)
    weights = [scene.n_primitives for scene in scenes]
    del weights  # unused, kept for clarity

    risks: list[np.ndarray] = []
    fast_outputs = []
    batches = [RayBatch.from_rays(scene.rays, cfg) for scene in scenes]
    tensors = [scene_to_tensors(scene, cfg) for scene in scenes]
    renderer = BudgetedRenderer(cfg, policy, measure_timings=False)
    for scene, batch, st in zip(scenes, batches, tensors):
        risk = renderer._risk_pass(st, batch, None)
        with torch.no_grad():
            fast = render_rays(scene, batch, "fast", cfg, tensors=st)
        risks.append(risk)
        fast_outputs.append(fast)
    sizes = [r.size for r in risks]
    risk_all = np.concatenate(risks)
    image_ids = np.concatenate([np.full(s, i, dtype=np.int64) for i, s in enumerate(sizes)])
    depth_all = np.concatenate([f.depth_center.detach().cpu().numpy() for f in fast_outputs])
    mask_all = policy.select_exact_rays(
        risk_all,
        np.ones(risk_all.size, dtype=bool),
        budget_fraction=budget,
        rng=rng,
        depth=depth_all,
        image_ids=image_ids,
    )

    results: list[BudgetedResult] = []
    offset = 0
    total_exact = 0
    for scene, batch, st, fast, size in zip(scenes, batches, tensors, fast_outputs, sizes):
        mask = mask_all[offset : offset + size]
        offset += size
        idx = np.where(mask)[0]
        total_exact += idx.size
        exact = None
        if idx.size:
            with torch.no_grad():
                exact = render_rays(scene, batch.index(idx), "oracle", cfg, tensors=st)
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=batch.origin.device)
        color = fast.color.clone()
        depth_center = fast.depth_center.clone()
        depth = fast.depth.clone()
        normal = fast.normal.clone()
        transmittance = fast.transmittance.clone()
        weights = fast.weights.clone()
        n_samples = torch.zeros((size,), dtype=torch.long, device=batch.origin.device)
        depth_emission = torch.full((size,), float("nan"), dtype=st.dtype, device=batch.origin.device)
        if exact is not None and idx.size:
            color = color.index_copy(0, idx_t, exact.color)
            depth_center = depth_center.index_copy(0, idx_t, exact.depth_center)
            depth = depth.index_copy(0, idx_t, exact.depth)
            depth_emission = depth_emission.index_copy(0, idx_t, exact.depth)
            normal = normal.index_copy(0, idx_t, exact.normal)
            transmittance = transmittance.index_copy(0, idx_t, exact.transmittance)
            weights = weights.index_copy(0, idx_t, exact.weights)
            n_samples = n_samples.index_copy(0, idx_t, exact.n_samples.to(torch.long))
        results.append(
            BudgetedResult(
                color=color,
                depth=depth,
                depth_center=depth_center,
                depth_emission=depth_emission,
                normal=normal,
                transmittance=transmittance,
                weights=weights,
                risk=torch.as_tensor(risks[len(results)], dtype=st.dtype, device=batch.origin.device),
                n_samples=n_samples,
                exact_mask=mask,
                exact_fraction=float(idx.size / size) if size else 0.0,
                policy_name=policy.name,
                budget_fraction=budget,
                fast_samples=fast.n_samples,
            )
        )
    meta = {
        "n_images": len(scenes),
        "n_rays": int(risk_all.size),
        "n_exact": int(total_exact),
        "exact_fraction": float(total_exact / risk_all.size) if risk_all.size else 0.0,
        "policy": policy.name,
        "budget_fraction": budget,
        "target_count": target_count(int(risk_all.size), budget),
        "selection_stats": selection_stats(mask_all, np.ones_like(mask_all)),
    }
    return results, meta
