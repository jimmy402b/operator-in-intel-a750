"""Thickness schedules and the ``h_min + softplus(raw_h)`` parameterisation.

The parameterisation is the one recommended by the v0.4 manual::

    h = h_min + softplus(raw_h)

``softplus`` keeps ``h > h_min`` for every real ``raw_h`` and is invertible
(``raw_h = log(expm1(h - h_min))``), so a thickness can be optimised
unconstrained and still never reaches exactly zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .continuous_types import H_MIN, H_SURFACE, H_VOLUME

#: hard cap used by the optimiser (keeps ``softplus`` in a sane range)
H_MAX = 0.25


def thickness_from_raw(raw: float | np.ndarray, h_min: float = H_MIN) -> float | np.ndarray:
    """``h = h_min + softplus(raw)`` (numpy, numerically stable)."""
    raw = np.asarray(raw, dtype=np.float64)
    # softplus(x) = max(x, 0) + log1p(exp(-|x|))
    value = np.maximum(raw, 0.0) + np.log1p(np.exp(-np.abs(raw)))
    out = h_min + value
    return float(out) if out.ndim == 0 else out


def raw_from_thickness(h: float, h_min: float = H_MIN) -> float:
    """Inverse of :func:`thickness_from_raw` (``raw -> -inf`` as ``h -> h_min``)."""
    shifted = float(h) - float(h_min)
    if shifted <= 0.0:
        return float(np.log(np.finfo(np.float64).tiny))
    # softplus^{-1}(y) = y + log(-expm1(-y)) for y > 0
    return float(shifted + np.log(-np.expm1(-shifted)))


def thickness_from_raw_torch(raw, h_min: float = H_MIN, h_max: float = H_MAX):
    """Torch mirror, clamped so that ``h`` stays inside ``[h_min, h_max]``."""
    import torch

    raw_c = torch.clamp(raw, min=-30.0, max=10.0)
    h = h_min + torch.nn.functional.softplus(raw_c)
    return torch.clamp(h, max=float(h_max))


# --------------------------------------------------------------------------- #
# schedules
# --------------------------------------------------------------------------- #
@dataclass
class ThicknessSchedule:
    """A deterministic ``h(step)`` path plus its recorded trajectory."""

    kind: str
    steps: int
    start: float
    end: float
    warmup: int = 0
    sigma: float = 0.0
    seed: int = 0
    values: list[float] = field(default_factory=list)

    def thickness_at(self, step: int) -> float:
        t = max(int(step), 0)
        if self.kind == "fixed":
            return float(self.start)
        if self.kind == "log_sweep":
            frac = min(t / max(self.steps - 1, 1), 1.0)
            return float(np.exp(np.log(self.start) + frac * (np.log(self.end) - np.log(self.start))))
        if self.kind == "annealed":
            warm = max(int(self.warmup), 0)
            if t < warm:
                return float(self.start)
            frac = min((t - warm) / max(self.steps - warm - 1, 1), 1.0)
            # cosine in log space: derivative -> 0 at both ends (no jump at the start)
            blend = 0.5 - 0.5 * np.cos(np.pi * frac)
            return float(np.exp(np.log(self.start) + blend * (np.log(self.end) - np.log(self.start))))
        if self.kind == "random_walk":
            rng = np.random.default_rng(self.seed)
            h = np.log(float(self.start))
            out = h
            for i in range(t):
                h += rng.normal(0.0, float(self.sigma))
                out = h
            return float(np.clip(np.exp(out), H_MIN * 1.01, H_MAX))
        raise ValueError(f"unknown schedule kind {self.kind!r}")

    def sequence(self, n: int | None = None) -> np.ndarray:
        n = int(n if n is not None else self.steps)
        return np.asarray([self.thickness_at(k) for k in range(n)], dtype=np.float64)

    def trajectory(self, n: int | None = None) -> list[dict[str, float]]:
        seq = self.sequence(n)
        return [{"step": int(k), "h": float(v), "log_h": float(np.log(v))} for k, v in enumerate(seq)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "steps": int(self.steps), "start": float(self.start),
            "end": float(self.end), "warmup": int(self.warmup), "sigma": float(self.sigma),
            "seed": int(self.seed),
        }


def fixed_h(h: float, steps: int) -> ThicknessSchedule:
    return ThicknessSchedule(kind="fixed", steps=int(steps), start=float(h), end=float(h))


def log_h_sweep(start: float, end: float, steps: int) -> ThicknessSchedule:
    return ThicknessSchedule(kind="log_sweep", steps=int(steps), start=float(start), end=float(end))


def annealed_h(start: float, end: float, steps: int, warmup: int = 0) -> ThicknessSchedule:
    return ThicknessSchedule(kind="annealed", steps=int(steps), start=float(start),
                             end=float(end), warmup=int(warmup))


def surface_to_volume_schedule(steps: int, start: float = H_SURFACE, end: float = H_VOLUME,
                               warmup: int = 0) -> ThicknessSchedule:
    return annealed_h(start, end, steps, warmup=warmup)


def random_walk_log_h(start: float, sigma: float, steps: int, seed: int = 0) -> ThicknessSchedule:
    return ThicknessSchedule(kind="random_walk", steps=int(steps), start=float(start),
                             end=float(start), sigma=float(sigma), seed=int(seed))


def schedule_trajectory_rows(
    schedule: ThicknessSchedule, *, prefix: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    rows = []
    for point in schedule.trajectory():
        row = dict(prefix or {})
        row.update(point)
        rows.append(row)
    return rows


def h_grid_values(spec: Sequence[float]) -> np.ndarray:
    """The manual's thickness sweep, sorted from thickest to thinnest."""
    return np.asarray(sorted((float(v) for v in spec), reverse=True), dtype=np.float64)


__all__ = [
    "ThicknessSchedule", "fixed_h", "log_h_sweep", "annealed_h", "random_walk_log_h",
    "surface_to_volume_schedule", "thickness_from_raw", "raw_from_thickness",
    "thickness_from_raw_torch", "schedule_trajectory_rows", "h_grid_values",
    "H_MIN", "H_MAX", "H_SURFACE", "H_VOLUME",
]
