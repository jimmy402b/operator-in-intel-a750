"""Parameter and cost accounting for the v0.5 comparisons (manual sections 6/9).

Two budgets are reported for every configuration:

* **parameters** - geometry parameters (free ones only) + appearance parameters;
* **samples per ray** - the quadrature cost of the training renderer relative to
  the analytic fast path (1.0 = no extra quadrature).

The manual requires these numbers next to every quality number, and explicitly
forbids attributing an SH2 gain to the representation when it is only extra
parameters - so both counts are always carried together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .appearance_branch import AppearanceBranch

#: free geometry parameters per primitive:
#: centre 3 + normal 3 + log_scale_u 1 + log_scale_v 1 + raw_omega 1
_GEOMETRY_BASE = 9
_THICKNESS_FREE = {"FixedSurface": 0, "FixedVolume": 0, "HardTypeExchange": 0,
                   "ContinuousThickness": 1, "OracleContinuous": 1}

METHOD_NAMES: tuple[str, ...] = tuple(_THICKNESS_FREE)


def geometry_parameter_count(method: str, n_primitives: int) -> int:
    if method not in _THICKNESS_FREE:
        raise ValueError(f"unknown method {method!r}")
    return int(n_primitives) * (_GEOMETRY_BASE + _THICKNESS_FREE[method])


def appearance_parameter_count(mode: str, n_primitives: int) -> int:
    return AppearanceBranch(mode=mode).parameter_count(int(n_primitives))


def total_parameter_count(method: str, appearance: str, n_primitives: int) -> int:
    return geometry_parameter_count(method, n_primitives) + appearance_parameter_count(
        appearance, n_primitives
    )


@dataclass
class ParameterBudget:
    method: str
    appearance: str
    n_primitives: int

    def as_row(self) -> dict[str, Any]:
        geo = geometry_parameter_count(self.method, self.n_primitives)
        app = appearance_parameter_count(self.appearance, self.n_primitives)
        return {
            "method": self.method,
            "appearance": self.appearance,
            "n_primitives": int(self.n_primitives),
            "geometry_parameters": int(geo),
            "appearance_parameters": int(app),
            "total_parameters": int(geo + app),
            "geometry_per_primitive": round(geo / max(self.n_primitives, 1), 3),
            "appearance_per_primitive": round(app / max(self.n_primitives, 1), 3),
            "appearance_share": round(app / max(geo + app, 1), 4),
        }


def parameter_table(
    methods: Iterable[str] = METHOD_NAMES,
    appearances: Iterable[str] = ("constant", "sh1", "sh2"),
    n_primitives: int = 100,
) -> list[dict[str, Any]]:
    rows = []
    for method in methods:
        for appearance in appearances:
            rows.append(ParameterBudget(method, appearance, n_primitives).as_row())
    return rows


def sample_cost(
    mode: str, panel_scheme: str = "fixed_sigma", node_count: int = 8, exact_nodes: int = 32
) -> float:
    """Quadrature samples per ray relative to the analytic fast path."""
    if mode == "fast":
        return 1.0
    panels = {"fixed_sigma": 3, "adaptive_support": 7, "quantile_support": 5}
    if mode == "exact":
        scheme = "fixed_sigma"
    elif mode == "adaptive_node":
        scheme = "adaptive_support"
    else:
        scheme = panel_scheme
    nodes = exact_nodes if mode == "exact" else int(node_count)
    return float(panels[scheme] * nodes) / 3.0


def cost_row(
    method: str, appearance: str, n_primitives: int, mode: str,
    panel_scheme: str = "fixed_sigma", node_count: int = 8,
) -> dict[str, Any]:
    return {
        **ParameterBudget(method, appearance, n_primitives).as_row(),
        "train_render_mode": mode,
        "quadrature_per_ray_ratio": round(sample_cost(mode, panel_scheme, node_count), 2),
    }


__all__ = [
    "METHOD_NAMES", "geometry_parameter_count", "appearance_parameter_count",
    "total_parameter_count", "ParameterBudget", "parameter_table", "sample_cost", "cost_row",
]
