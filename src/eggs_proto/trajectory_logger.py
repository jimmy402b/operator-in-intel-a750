"""Per-iteration trajectory logging for selective exact training (v0.3).

Every iteration is recorded, not just the final number: training loss, the
oracle-evaluated validation metrics (sampled every ``eval_every`` iterations to
keep the cost bounded), exact-evaluation accounting and the gradient statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class TrajectoryPoint:
    iteration: int = 0
    loss: float = float("nan")
    loss_color: float = float("nan")
    loss_depth: float = float("nan")
    loss_normal: float = float("nan")
    grad_norm: float = float("nan")
    grad_cos_oracle: float = float("nan")
    oracle_psnr: float = float("nan")
    oracle_mse: float = float("nan")
    fast_psnr: float = float("nan")
    depth_mae_center: float = float("nan")
    chamfer: float = float("nan")
    normal_error_deg: float = float("nan")
    exact_fraction: float = float("nan")
    cumulative_exact_evals: int = 0
    risk_seconds: float = 0.0
    total_seconds: float = 0.0
    evaluated: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class TrajectoryLogger:
    def __init__(self, eval_every: int = 1) -> None:
        self.eval_every = max(int(eval_every), 1)
        self.points: list[TrajectoryPoint] = []

    def should_evaluate(self, iteration: int, is_last: bool) -> bool:
        return is_last or (iteration % self.eval_every == 0)

    def add(self, point: TrajectoryPoint) -> None:
        self.points.append(point)

    # ------------------------------------------------------------------ #
    def curve(self, key: str) -> list[tuple[int, float]]:
        out: list[tuple[int, float]] = []
        for p in self.points:
            value = getattr(p, key, float("nan"))
            if value == value and value not in (float("inf"), float("-inf")):
                out.append((p.iteration, float(value)))
        return out

    def final(self) -> TrajectoryPoint | None:
        evaluated = [p for p in self.points if p.evaluated]
        if evaluated:
            return evaluated[-1]
        return self.points[-1] if self.points else None

    def best(self, key: str = "oracle_psnr", maximize: bool = True) -> TrajectoryPoint | None:
        candidates = [p for p in self.points if getattr(p, key) == getattr(p, key)]
        if not candidates:
            return None
        return max(candidates, key=lambda p: getattr(p, key)) if maximize else min(
            candidates, key=lambda p: getattr(p, key)
        )

    def to_records(self) -> list[dict[str, Any]]:
        return [p.as_dict() for p in self.points]

    def summary(self) -> dict[str, Any]:
        evaluated = [p for p in self.points if p.evaluated]
        return {
            "n_iterations": len(self.points),
            "n_evaluated": len(evaluated),
            "eval_every": self.eval_every,
            "initial_psnr": evaluated[0].oracle_psnr if evaluated else float("nan"),
            "final_psnr": evaluated[-1].oracle_psnr if evaluated else float("nan"),
            "final_depth_mae_center": evaluated[-1].depth_mae_center if evaluated else float("nan"),
            "final_chamfer": evaluated[-1].chamfer if evaluated else float("nan"),
            "best_psnr": max((p.oracle_psnr for p in evaluated), default=float("nan")),
            "cumulative_exact_evals": self.points[-1].cumulative_exact_evals if self.points else 0,
            "total_seconds": sum(p.total_seconds for p in self.points),
        }
