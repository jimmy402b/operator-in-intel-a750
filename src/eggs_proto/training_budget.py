"""Exact-gradient budget accounting for selective exact training (v0.3).

One unit is *one exact ray evaluation* (one ray through the oracle).  A training
run has an optional total number of such evaluations, an optional CPU wall-clock
limit and a maximum iteration count; whichever binds first stops the run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TrainingBudget:
    """Budget for one training run."""

    exact_ray_fraction: float = 0.0
    total_exact_ray_evals: int | None = None
    max_wall_seconds: float | None = None
    max_iterations: int = 20
    fast_ray_cost: float = 1.0
    exact_ray_cost: float = 1.0
    used_exact_ray_evals: int = 0
    used_iterations: int = 0
    used_wall_seconds: float = 0.0

    def __post_init__(self) -> None:
        self.exact_ray_fraction = float(min(max(self.exact_ray_fraction, 0.0), 1.0))
        if self.total_exact_ray_evals is not None:
            self.total_exact_ray_evals = int(max(self.total_exact_ray_evals, 0))

    # ------------------------------------------------------------------ #
    def reserve_exact_rays(self, n_rays: int) -> bool:
        """Can this iteration still afford ``exact_ray_fraction * n_rays`` exact rays?"""
        if self.exhausted():
            return False
        need = self.exact_rays_per_iteration(n_rays)
        remaining = self.remaining_exact_evals()
        return remaining is None or need <= remaining

    def record_exact_evals(self, count: int) -> None:
        self.used_exact_ray_evals += int(max(count, 0))

    def remaining_exact_evals(self) -> int | None:
        if self.total_exact_ray_evals is None:
            return None
        return max(self.total_exact_ray_evals - self.used_exact_ray_evals, 0)

    def exhausted(self) -> bool:
        if self.total_exact_ray_evals is not None and self.used_exact_ray_evals >= self.total_exact_ray_evals:
            return True
        if self.max_wall_seconds is not None and self.used_wall_seconds >= self.max_wall_seconds:
            return True
        return self.used_iterations >= self.max_iterations

    # ------------------------------------------------------------------ #
    def exact_rays_per_iteration(self, n_rays: int) -> int:
        return int(round(self.exact_ray_fraction * n_rays))

    def estimated_cost_per_iteration(self, n_rays: int) -> float:
        """Relative cost estimate: fast rays at ``fast_ray_cost``, exact at ``exact_ray_cost``."""
        k = self.exact_rays_per_iteration(n_rays)
        return float((n_rays - k) * self.fast_ray_cost + k * self.exact_ray_cost)

    def iterations_for_exact_budget(self, n_rays: int) -> int:
        """Iterations that consume ``total_exact_ray_evals`` at this fraction."""
        if self.total_exact_ray_evals is None:
            return int(self.max_iterations)
        k = max(self.exact_rays_per_iteration(n_rays), 0)
        if k <= 0:
            return int(self.max_iterations)
        return max(1, int(self.total_exact_ray_evals // k))

    def as_dict(self) -> dict[str, Any]:
        return {
            "exact_ray_fraction": float(self.exact_ray_fraction),
            "total_exact_ray_evals": None if self.total_exact_ray_evals is None else int(self.total_exact_ray_evals),
            "max_wall_seconds": self.max_wall_seconds,
            "max_iterations": int(self.max_iterations),
            "fast_ray_cost": float(self.fast_ray_cost),
            "exact_ray_cost": float(self.exact_ray_cost),
            "used_exact_ray_evals": int(self.used_exact_ray_evals),
            "used_iterations": int(self.used_iterations),
            "used_wall_seconds": float(self.used_wall_seconds),
        }


def equal_exact_sample_budget(
    n_rays: int,
    base_fraction: float = 0.10,
    reference_iterations: int = 20,
) -> int:
    """Total exact-ray evaluations of a reference run (default: 20 steps at 10 %)."""
    return int(round(reference_iterations * base_fraction * n_rays))
