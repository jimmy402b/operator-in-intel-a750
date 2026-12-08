"""Fixed-budget exact-ray selection policies (v0.2).

The budgeted renderer keeps the fast path for most rays and sends a *fixed
number* of rays to the oracle.  The number is controlled directly, which is the
whole point of v0.2: a global risk threshold cannot hit a target budget, a top-k
policy can.

All policies share the signature

    select_exact_rays(risk, valid, budget_fraction, rng, *, depth=None,
                      image_ids=None, error=None) -> np.ndarray  # bool mask

Policies
--------
``GlobalTopRisk``      top-k risk over the whole batch (the proposed router)
``PerImageTopRisk``    top-k per image, so one high-risk image cannot eat the budget
``RandomBudget``       random rays, same count (the budget-matched baseline)
``UniformDepthBudget`` rays spread uniformly over the depth range (non-risk baseline)
``GlobalThreshold``    the v0.1 threshold router (count is whatever the risk gives)
``OracleErrorTopRisk`` top-k by the *measured* error — an analysis-only upper bound
                       on what any routing signal could achieve at that budget
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

EPS = 1e-12
POLICY_NAMES = (
    "GlobalTopRisk",
    "PerImageTopRisk",
    "RandomBudget",
    "UniformDepthBudget",
    "GlobalThreshold",
    "OracleErrorTopRisk",
)


def target_count(n_valid: int, budget_fraction: float) -> int:
    """Exact number of rays for a budget fraction (banker's rounding, clamped)."""
    fraction = float(min(max(budget_fraction, 0.0), 1.0))
    if n_valid <= 0:
        return 0
    return int(min(n_valid, max(0, round(fraction * n_valid))))


def selection_stats(mask: np.ndarray, positives: np.ndarray, valid: np.ndarray | None = None) -> dict[str, float]:
    """Precision / recall / F1 of a selection mask against "rays worth fixing".

    ``positives`` is the boolean ground truth (e.g. rays whose fast-vs-oracle
    error exceeds a threshold).  Recall is only defined if there is at least one
    positive ray.
    """
    mask = np.asarray(mask, dtype=bool)
    positives = np.asarray(positives, dtype=bool)
    if valid is not None:
        mask = mask & np.asarray(valid, dtype=bool)
        positives = positives & np.asarray(valid, dtype=bool)
    selected = int(mask.sum())
    true_positive = float(np.sum(mask & positives))
    precision = true_positive / selected if selected else float("nan")
    n_pos = int(positives.sum())
    recall = true_positive / n_pos if n_pos else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if selected and n_pos and (precision + recall) > 0
        else float("nan")
    )
    return {
        "selected": selected,
        "n_positive": n_pos,
        "true_positive": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


@dataclass
class BudgetPolicy:
    """A named exact-ray selection policy."""

    name: str
    budget_fraction: float = 0.0
    seed: int = 0
    risk_threshold: float = 0.02
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name not in POLICY_NAMES:
            raise ValueError(f"unknown policy {self.name!r}; expected one of {POLICY_NAMES}")
        self.budget_fraction = float(min(max(self.budget_fraction, 0.0), 1.0))

    # ------------------------------------------------------------------ #
    def select_exact_rays(
        self,
        risk: np.ndarray,
        valid: np.ndarray | None = None,
        budget_fraction: float | None = None,
        rng: np.random.Generator | None = None,
        *,
        depth: np.ndarray | None = None,
        image_ids: np.ndarray | None = None,
        error: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return a boolean mask of rays that take the exact (oracle) path."""
        risk = np.asarray(risk, dtype=np.float64).reshape(-1)
        n = risk.size
        if valid is None:
            valid = np.ones(n, dtype=bool)
        valid = np.asarray(valid, dtype=bool).reshape(-1) & np.isfinite(risk)
        fraction = self.budget_fraction if budget_fraction is None else float(budget_fraction)
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        mask = np.zeros(n, dtype=bool)

        n_valid = int(valid.sum())
        if n_valid == 0 or fraction <= 0.0:
            return mask
        k = target_count(n_valid, fraction)

        if self.name == "GlobalTopRisk":
            scores = np.where(valid, risk, -np.inf)
            order = np.argsort(-scores, kind="stable")
            mask[order[:k]] = True

        elif self.name == "PerImageTopRisk":
            if image_ids is None:
                image_ids = np.zeros(n, dtype=np.int64)
            image_ids = np.asarray(image_ids).reshape(-1)
            for image in np.unique(image_ids[valid]):
                idx = np.where(valid & (image_ids == image))[0]
                k_i = target_count(idx.size, fraction)
                if k_i <= 0:
                    continue
                order = idx[np.argsort(-risk[idx], kind="stable")]
                mask[order[:k_i]] = True

        elif self.name == "RandomBudget":
            # budget-matched baseline: same *count*, random rays, fixed seed
            candidates = np.where(valid)[0]
            chosen = rng.choice(candidates, size=min(k, candidates.size), replace=False)
            mask[chosen] = True

        elif self.name == "UniformDepthBudget":
            if depth is None:
                raise ValueError("UniformDepthBudget requires the per-ray depth array")
            depth = np.asarray(depth, dtype=np.float64).reshape(-1)
            candidates = np.where(valid)[0]
            order = candidates[np.argsort(depth[candidates], kind="stable")]
            if k >= order.size:
                mask[order] = True
            else:
                positions = np.linspace(0, order.size - 1, k)
                chosen = np.unique(order[np.round(positions).astype(int)])
                mask[chosen] = True

        elif self.name == "GlobalThreshold":
            mask = valid & (risk >= float(self.risk_threshold))

        elif self.name == "OracleErrorTopRisk":
            if error is None:
                raise ValueError("OracleErrorTopRisk requires the measured error array")
            error = np.asarray(error, dtype=np.float64).reshape(-1)
            scores = np.where(valid, np.nan_to_num(error, nan=-np.inf), -np.inf)
            order = np.argsort(-scores, kind="stable")
            mask[order[:k]] = True

        return mask

    # ------------------------------------------------------------------ #
    @property
    def is_budget_controlled(self) -> bool:
        """True if the policy hits the requested count exactly."""
        return self.name in (
            "GlobalTopRisk",
            "PerImageTopRisk",
            "RandomBudget",
            "UniformDepthBudget",
            "OracleErrorTopRisk",
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "budget_fraction": self.budget_fraction,
            "seed": int(self.seed),
            "risk_threshold": float(self.risk_threshold),
            "budget_controlled": self.is_budget_controlled,
        }

    def with_budget(self, budget_fraction: float) -> "BudgetPolicy":
        return BudgetPolicy(
            name=self.name,
            budget_fraction=float(budget_fraction),
            seed=self.seed,
            risk_threshold=self.risk_threshold,
            extra=dict(self.extra),
        )


def make_policy(name: str, budget_fraction: float = 0.0, seed: int = 0, risk_threshold: float = 0.02) -> BudgetPolicy:
    return BudgetPolicy(name=name, budget_fraction=budget_fraction, seed=seed, risk_threshold=risk_threshold)


def default_policy_set(budget_fraction: float, seed: int = 0, risk_threshold: float = 0.02) -> list[BudgetPolicy]:
    """Every policy that does not need extra signals (excludes OracleErrorTopRisk)."""
    return [
        make_policy(name, budget_fraction=budget_fraction, seed=seed, risk_threshold=risk_threshold)
        for name in ("GlobalTopRisk", "PerImageTopRisk", "RandomBudget", "UniformDepthBudget")
    ]


def budgets_from_config(cfg: dict[str, Any]) -> list[float]:
    budgets = [float(b) for b in cfg.get("budgets", [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0])]
    if 0.0 not in budgets:
        budgets.insert(0, 0.0)
    return sorted(budgets)
