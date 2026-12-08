"""Per-iteration budget ledger for selective exact training (v0.3).

The point of the ledger is that no result can hide *how* the compute was spent:
every iteration records the ray split, the exact-sample count and the wall-clock
of each stage, and the summary aggregates them for the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class IterationBudget:
    iteration: int = 0
    n_rays: int = 0
    exact_rays: int = 0
    fast_rays: int = 0
    exact_samples: int = 0
    risk_seconds: float = 0.0
    selection_seconds: float = 0.0
    fast_seconds: float = 0.0
    exact_seconds: float = 0.0
    merge_seconds: float = 0.0
    total_seconds: float = 0.0
    refreshed_risk: bool = False

    @property
    def exact_fraction(self) -> float:
        return float(self.exact_rays / self.n_rays) if self.n_rays else 0.0

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["exact_fraction"] = self.exact_fraction
        return payload


class BudgetLedger:
    """Collects one :class:`IterationBudget` per training iteration."""

    def __init__(self) -> None:
        self.records: list[IterationBudget] = []
        self._current: IterationBudget | None = None

    # ------------------------------------------------------------------ #
    def start_iteration(self, iteration: int) -> IterationBudget:
        if self._current is not None:
            self.finish_iteration()
        self._current = IterationBudget(iteration=int(iteration))
        return self._current

    def _ensure(self) -> IterationBudget:
        if self._current is None:
            raise RuntimeError("start_iteration() must be called first")
        return self._current

    def record_risk(self, seconds: float) -> None:
        self._ensure().risk_seconds += float(seconds)

    def record_selection(self, seconds: float) -> None:
        self._ensure().selection_seconds += float(seconds)

    def record_fast(self, count: int, seconds: float) -> None:
        cur = self._ensure()
        cur.fast_rays += int(count)
        cur.fast_seconds += float(seconds)

    def record_exact(self, count: int, samples: int, seconds: float) -> None:
        cur = self._ensure()
        cur.exact_rays += int(count)
        cur.exact_samples += int(samples)
        cur.exact_seconds += float(seconds)

    def record_n_rays(self, count: int) -> None:
        self._ensure().n_rays += int(count)

    def mark_refresh(self, refreshed: bool) -> None:
        self._ensure().refreshed_risk = bool(refreshed)

    def finish_iteration(self) -> IterationBudget:
        cur = self._current
        self._current = None
        if cur is None:
            raise RuntimeError("no iteration in progress")
        parts = cur.risk_seconds + cur.selection_seconds + cur.fast_seconds + cur.exact_seconds + cur.merge_seconds
        cur.total_seconds = max(cur.total_seconds, parts)
        self.records.append(cur)
        return cur

    # ------------------------------------------------------------------ #
    def summary(self) -> dict[str, Any]:
        if not self.records:
            return {
                "iterations": 0,
                "total_exact_evals": 0,
                "total_exact_samples": 0,
                "mean_exact_fraction": 0.0,
                "risk_seconds": 0.0,
                "selection_seconds": 0.0,
                "fast_seconds": 0.0,
                "exact_seconds": 0.0,
                "merge_seconds": 0.0,
                "total_seconds": 0.0,
                "risk_overhead_ratio": 0.0,
                "refreshes": 0,
            }
        total_exact = sum(r.exact_rays for r in self.records)
        total_fast = sum(r.fast_rays for r in self.records)
        risk = sum(r.risk_seconds for r in self.records)
        exact = sum(r.exact_seconds for r in self.records)
        fast = sum(r.fast_seconds for r in self.records)
        selection = sum(r.selection_seconds for r in self.records)
        merge = sum(r.merge_seconds for r in self.records)
        total = sum(r.total_seconds for r in self.records)
        return {
            "iterations": len(self.records),
            "total_exact_evals": int(total_exact),
            "total_fast_rays": int(total_fast),
            "total_exact_samples": int(sum(r.exact_samples for r in self.records)),
            "mean_exact_fraction": float(total_exact / (total_exact + total_fast)) if (total_exact + total_fast) else 0.0,
            "risk_seconds": risk,
            "selection_seconds": selection,
            "fast_seconds": fast,
            "exact_seconds": exact,
            "merge_seconds": merge,
            "total_seconds": total,
            # the explicit question of Phase 18: does risk cost more than it saves?
            "risk_overhead_ratio": float(risk / exact) if exact > 0 else float("inf") if risk > 0 else 0.0,
            "refreshes": int(sum(1 for r in self.records if r.refreshed_risk)),
        }

    def to_records(self) -> list[dict[str, Any]]:
        return [r.as_dict() for r in self.records]
