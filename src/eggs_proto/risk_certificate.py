"""Risk certificate: pairwise swap bound, per-ray risk score and validation.

The certificate is deliberately *analytic and interpretable* (no learned
component, per the protocol).  Its job is to upper bound the compositing error
that a fast path can produce when two overlapping primitives swap their
contributions.

For two alpha layers with prefix transmittance ``T``:

    Delta_C_ij = T * alpha_i * alpha_j * (color_i - color_j)

For volume Gaussians the pairwise density overlap is available in closed form:

    o_ij = int sigma_i(t) sigma_j(t) dt

and the per-ray score is

    B_r = sum_{(i,j) in E_r} |Delta_C_ij| (1 + lambda_overlap * normalized_overlap_ij)

If the score systematically underestimates the measured fast-vs-oracle error,
the report must downgrade it to a heuristic (see ``certificate_report``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from .metrics import bootstrap_ci, spearman
from .types import Gaussian3D, OverlapEdge, Ray, Scene

EPS = 1e-12


def pairwise_swap_bound(
    alpha_i: float,
    alpha_j: float,
    color_i: np.ndarray,
    color_j: np.ndarray,
    prefix_transmittance: float,
    norm_overlap: float = 0.0,
    lambda_overlap: float = 1.0,
) -> float:
    """``|Delta_C_ij| (1 + lambda * normalized_overlap)`` for one layer pair."""
    dc = float(np.linalg.norm(np.asarray(color_i, dtype=np.float64) - np.asarray(color_j, dtype=np.float64)))
    return float(
        max(prefix_transmittance, 0.0) * alpha_i * alpha_j * dc
        * (1.0 + lambda_overlap * norm_overlap)
    )


def overlap_score_gaussians(g_i: Gaussian3D, g_j: Gaussian3D, ray: Ray) -> float:
    return g_i.overlap_score(g_j, ray)


def overlap_score_surface_gaussian(
    event_alpha: float, interval_overlap: float, gaussian_alpha: float
) -> float:
    """Event-depth-in-interval proxy for a surface/volume pair."""
    return float(event_alpha * gaussian_alpha * max(interval_overlap, 0.0))


def ray_risk_score(
    edges: Sequence[OverlapEdge],
    lambda_overlap: float = 1.0,
    normalized_overlaps: Sequence[float] | None = None,
) -> float:
    """``B_r = sum_(i,j) Delta_C_ij (1 + lambda * normalized_overlap_ij)``."""
    if not edges:
        return 0.0
    terms = []
    for idx, edge in enumerate(edges):
        norm = 0.0 if normalized_overlaps is None else float(normalized_overlaps[idx])
        terms.append(float(edge.swap_bound) * (1.0 + float(lambda_overlap) * norm))
    return float(np.sum(terms))


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
@dataclass
class CertificateReport:
    n: int
    coverage: float          # fraction of rays with risk >= measured error
    underestimate_ratio: float
    median_ratio: float
    spearman: float
    risk_mean: float
    error_mean: float
    confidence: dict[str, Any]

    @property
    def is_conservative(self) -> bool:
        return self.coverage >= 0.95

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": int(self.n),
            "coverage": float(self.coverage),
            "underestimate_ratio": float(self.underestimate_ratio),
            "median_ratio": float(self.median_ratio),
            "spearman": float(self.spearman),
            "risk_mean": float(self.risk_mean),
            "error_mean": float(self.error_mean),
            "is_conservative_95": bool(self.is_conservative),
            "confidence": self.confidence,
        }


def certificate_report(
    risk: Sequence[float] | np.ndarray,
    error: Sequence[float] | np.ndarray,
    tolerance: float = 1e-6,
    bootstrap: int = 2000,
    seed: int = 0,
) -> CertificateReport:
    """Compare the analytic score against the measured fast-vs-oracle error."""
    r = np.asarray(risk, dtype=np.float64)
    e = np.asarray(error, dtype=np.float64)
    n = r.size
    finite = np.isfinite(r) & np.isfinite(e)
    r, e = r[finite], e[finite]
    if r.size == 0:
        return CertificateReport(0, 0.0, float("nan"), float("nan"), float("nan"), 0.0, 0.0, {})
    coverage = float(np.mean(r >= e - tolerance))
    ratio = r / np.maximum(e, 1e-8)
    confidence = {}
    for name, values in (("risk", r), ("error", e), ("ratio", ratio)):
        mean, lo, hi = bootstrap_ci(values, n_boot=bootstrap, seed=seed)
        confidence[name] = {"mean": mean, "ci95_lo": lo, "ci95_hi": hi}
    return CertificateReport(
        n=int(r.size),
        coverage=coverage,
        underestimate_ratio=float(np.mean(ratio < 1.0)),
        median_ratio=float(np.median(ratio)),
        spearman=spearman(r, e),
        risk_mean=float(np.mean(r)),
        error_mean=float(np.mean(e)),
        confidence=confidence,
    )


def coverage_by_bin(
    risk: Sequence[float],
    error: Sequence[float],
    quantiles: int = 5,
) -> list[dict[str, Any]]:
    """Coverage and mean error per risk quantile bin (for the coverage figure)."""
    r = np.asarray(risk, dtype=np.float64)
    e = np.asarray(error, dtype=np.float64)
    finite = np.isfinite(r) & np.isfinite(e)
    r, e = r[finite], e[finite]
    if r.size < quantiles:
        return []
    bins = np.quantile(r, np.linspace(0, 1, quantiles + 1))
    bins[-1] += 1e-12
    rows = []
    for k in range(quantiles):
        mask = (r >= bins[k]) & (r < bins[k + 1])
        if not np.any(mask):
            continue
        rows.append(
            {
                "bin": k,
                "risk_lo": float(bins[k]),
                "risk_hi": float(bins[k + 1]),
                "n": int(mask.sum()),
                "coverage": float(np.mean(r[mask] >= e[mask] - 1e-6)),
                "risk_mean": float(np.mean(r[mask])),
                "error_mean": float(np.mean(e[mask])),
            }
        )
    return rows
