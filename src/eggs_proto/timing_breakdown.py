"""Wall-clock timing breakdown for the budgeted renderer.

The manual is explicit: quadrature-sample counts say nothing about wall-clock
speed.  This module measures the actual stages (candidate generation, risk,
selection, fast render, exact render, merge) and the unattributed Python
dispatch time, with warm-up and repeated runs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict, field
from typing import Any, Callable, Sequence

import numpy as np

from .budget_policy import BudgetPolicy
from .budget_renderer import BudgetedRenderer
from .render_core import RayBatch, RenderConfig, render_rays
from .types import Scene

STAGES = (
    "candidate_intersection_seconds",
    "risk_seconds",
    "selection_seconds",
    "fast_render_seconds",
    "exact_render_seconds",
    "merge_seconds",
)


@dataclass
class TimingBreakdown:
    candidate_intersection_seconds: float = float("nan")
    risk_seconds: float = float("nan")
    selection_seconds: float = float("nan")
    fast_render_seconds: float = float("nan")
    exact_render_seconds: float = float("nan")
    merge_seconds: float = float("nan")
    total_seconds: float = float("nan")
    dispatch_seconds: float = float("nan")
    n_samples: float = float("nan")
    n_rays: int = 0
    exact_fraction: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _aggregate(rows: list[TimingBreakdown]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (*STAGES, "total_seconds", "dispatch_seconds", "n_samples", "exact_fraction"):
        values = np.array([getattr(r, key) for r in rows], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            out[f"{key}_mean"] = float("nan")
            out[f"{key}_std"] = float("nan")
        else:
            out[f"{key}_mean"] = float(values.mean())
            out[f"{key}_std"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
    out["n_runs"] = len(rows)
    out["n_rays"] = int(rows[0].n_rays) if rows else 0
    return out


def measure_budgeted(
    scene: Scene,
    cfg: RenderConfig,
    policy: BudgetPolicy,
    *,
    warmups: int = 5,
    repeats: int = 10,
) -> dict[str, Any]:
    """Timing breakdown of one budgeted render (warm-up then repeated timing)."""
    batch = RayBatch.from_rays(scene.rays, cfg)
    renderer = BudgetedRenderer(cfg, policy, measure_timings=True)
    # warm-up
    for _ in range(max(int(warmups), 0)):
        renderer.render_batch(scene, batch)
    rows: list[TimingBreakdown] = []
    for _ in range(max(int(repeats), 1)):
        result = renderer.render_batch(scene, batch)
        rows.append(
            TimingBreakdown(
                **{stage: float(result.timings.get(stage, float("nan"))) for stage in STAGES},
                total_seconds=float(result.timings.get("total_seconds", float("nan"))),
                dispatch_seconds=float(result.timings.get("dispatch_seconds", float("nan"))),
                n_samples=float(result.n_samples.sum().item()),
                n_rays=int(result.exact_mask.size),
                exact_fraction=float(result.exact_fraction),
            )
        )
    out = _aggregate(rows)
    out.update(
        {
            "renderer": f"budgeted:{policy.name}",
            "policy": policy.name,
            "policy_budget": float(policy.budget_fraction),
            "exact_ray_count": int(np.sum(rows[0].n_rays * rows[0].exact_fraction)) if rows else 0,
            "warmups": int(warmups),
            "repeats": int(repeats),
        }
    )
    return out


def measure_plain(
    scene: Scene,
    cfg: RenderConfig,
    mode: str,
    *,
    warmups: int = 5,
    repeats: int = 10,
) -> dict[str, Any]:
    """Total wall-clock of a plain renderer (no stage breakdown available)."""
    batch = RayBatch.from_rays(scene.rays, cfg)
    for _ in range(max(int(warmups), 0)):
        render_rays(scene, batch, mode, cfg)
    totals: list[float] = []
    samples: list[float] = []
    for _ in range(max(int(repeats), 1)):
        start = time.perf_counter()
        out = render_rays(scene, batch, mode, cfg)
        totals.append(time.perf_counter() - start)
        samples.append(float(out.n_samples.sum().item()))
    values = np.array(totals, dtype=np.float64)
    out: dict[str, Any] = {
        "renderer": mode,
        "policy": "",
        "policy_budget": float("nan"),
        "total_seconds_mean": float(values.mean()),
        "total_seconds_std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "n_samples_mean": float(np.mean(samples)),
        "n_rays": int(batch.n_rays),
        "exact_fraction_mean": 1.0 if mode == "oracle" else 0.0,
        "warmups": int(warmups),
        "repeats": int(repeats),
    }
    # stage fields are not available for the plain paths
    for stage in STAGES:
        out[f"{stage}_mean"] = float("nan")
        out[f"{stage}_std"] = float("nan")
    out["dispatch_seconds_mean"] = float("nan")
    out["dispatch_seconds_std"] = float("nan")
    return out


def csv_ready(row: dict[str, Any]) -> dict[str, Any]:
    """Flatten a timing row for parquet/CSV (values already scalar)."""
    return {k: v for k, v in row.items() if isinstance(v, (int, float, str, bool))}
