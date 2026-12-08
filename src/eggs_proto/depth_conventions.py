"""Explicit depth conventions (v0.2 requirement).

v0.1 mixed two different depth definitions and reported their difference as
"depth error":

* ``CENTER_PROXY``      — alpha/weight-weighted centroid of primitive *centre*
                          depths (``mu_t`` for volumes, event depth for surfels).
                          The fast path computes this natively.
* ``EMISSION_MOMENT``   — first moment of the emission integral
                          ``int t T(t) sum sigma_i(t) dt / int T(t) sum sigma_i dt``
                          (plus the surface delta terms). The oracle and the
                          adaptive path compute this natively.

Both are reported separately from now on.  ``CENTER_PROXY`` is available for
*every* renderer (it is recomputed from each renderer's own per-primitive
weights), so it is the unbiased cross-renderer depth metric.
``EMISSION_MOMENT`` is only meaningful where the renderer actually integrates the
radiation (oracle / adaptive / exact rays of the budgeted renderer); the fast
path is marked *convention-confounded* instead of being compared.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Sequence

import numpy as np

EPS = 1e-12


class DepthConvention(str, Enum):
    CENTER_PROXY = "center_proxy"
    EMISSION_MOMENT = "emission_moment"

    def __str__(self) -> str:  # nicer printing in tables
        return self.value


#: which convention each renderer can output *natively / fairly*
NATIVE_CONVENTION: dict[str, DepthConvention] = {
    "fast": DepthConvention.CENTER_PROXY,
    "oracle": DepthConvention.EMISSION_MOMENT,
    "adaptive": DepthConvention.EMISSION_MOMENT,
}

#: for which (renderer, convention) pairs the depth number is fair to compare
SUPPORTED: dict[tuple[str, DepthConvention], bool] = {
    ("fast", DepthConvention.CENTER_PROXY): True,
    ("fast", DepthConvention.EMISSION_MOMENT): False,
    ("oracle", DepthConvention.CENTER_PROXY): True,
    ("oracle", DepthConvention.EMISSION_MOMENT): True,
    ("adaptive", DepthConvention.CENTER_PROXY): True,
    ("adaptive", DepthConvention.EMISSION_MOMENT): True,
}


# --------------------------------------------------------------------------- #
# scalar helpers
# --------------------------------------------------------------------------- #
def depth_from_center_proxy(weights: np.ndarray, centre_depths: np.ndarray) -> float:
    """``sum_i w_i d_i / sum_i w_i`` over primitives that have a centre depth."""
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    centres = np.asarray(centre_depths, dtype=np.float64).reshape(-1)
    if weights.size != centres.size:
        raise ValueError(f"weights ({weights.size}) and centres ({centres.size}) must match")
    wsum = float(np.sum(weights))
    if wsum <= EPS:
        return 0.0
    return float(np.dot(weights, centres) / wsum)


def depth_from_emission_moment(moment_numerator: float, moment_denominator: float) -> float:
    """``int t T Sigma sigma dt / int T Sigma sigma dt`` (surface terms already included)."""
    if moment_denominator <= EPS:
        return 0.0
    return float(moment_numerator) / float(moment_denominator)


def convention_supported(mode: str, convention: DepthConvention) -> bool:
    return bool(SUPPORTED.get((mode, DepthConvention(convention)), False))


def depth_convention_note(mode: str) -> str:
    """Human-readable status of the depth numbers for a renderer."""
    if mode == "fast":
        return "CENTER_PROXY only (EMISSION_MOMENT convention-confounded)"
    return "CENTER_PROXY and EMISSION_MOMENT"


# --------------------------------------------------------------------------- #
# per-batch helpers
# --------------------------------------------------------------------------- #
def resolve_depth(
    out: Any, convention: DepthConvention, mode: str | None = None
) -> np.ndarray:
    """Return the depth buffer for the requested convention, ``NaN`` if unfair.

    ``out`` is a :class:`~eggs_proto.render_core.RenderOutput` or any object/dict
    with ``depth``/``depth_center``.
    """
    convention = DepthConvention(convention)
    mode = mode or getattr(out, "renderer_mode", None) or ""
    if convention is DepthConvention.CENTER_PROXY:
        dc = getattr(out, "depth_center", None)
        if dc is None and isinstance(out, dict):
            dc = out.get("depth_center")
        if dc is None:
            raise ValueError("output has no CENTER_PROXY depth (depth_center)")
        return np.asarray(_to_np(dc), dtype=np.float64)
    if mode and not convention_supported(mode, convention):
        depth = _get(out, "depth")
        return np.full(np.asarray(_to_np(depth)).shape, np.nan, dtype=np.float64)
    return np.asarray(_to_np(_get(out, "depth")), dtype=np.float64)


def _get(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj[name]
    return getattr(obj, name)


def _to_np(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def compute_depth_metrics(
    pred_depth: np.ndarray,
    target_depth: np.ndarray,
    convention: DepthConvention | str,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Depth error statistics for one convention (``NaN`` if no valid ray)."""
    convention = DepthConvention(convention)
    pred = np.asarray(pred_depth, dtype=np.float64)
    target = np.asarray(target_depth, dtype=np.float64)
    valid = np.isfinite(pred) & np.isfinite(target)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if not np.any(valid):
        return {
            "convention": str(convention),
            "n": 0,
            "depth_mae": float("nan"),
            "depth_rmse": float("nan"),
            "depth_bias": float("nan"),
        }
    diff = pred[valid] - target[valid]
    return {
        "convention": str(convention),
        "n": int(valid.sum()),
        "depth_mae": float(np.mean(np.abs(diff))),
        "depth_rmse": float(np.sqrt(np.mean(diff**2))),
        "depth_bias": float(np.mean(diff)),
    }


@dataclass
class DepthPair:
    center_proxy: np.ndarray
    emission_moment: np.ndarray

    def for_convention(self, convention: DepthConvention | str) -> np.ndarray:
        convention = DepthConvention(convention)
        return self.center_proxy if convention is DepthConvention.CENTER_PROXY else self.emission_moment


def depth_pair_from_output(out: Any, mode: str) -> DepthPair:
    """Extract both depth buffers from a renderer output (NaN where unfair)."""
    center = resolve_depth(out, DepthConvention.CENTER_PROXY, mode)
    emission = resolve_depth(out, DepthConvention.EMISSION_MOMENT, mode)
    return DepthPair(center_proxy=center, emission_moment=emission)


def oracle_center_proxy_target(
    scene: Any,
    batch: Any,
    cfg: Any,
    chunk: int | None = None,
) -> np.ndarray:
    """CENTER_PROXY depth image rendered with the oracle's weights.

    This is the *unified* depth target used by the equal-budget optimisation
    experiments: every renderer is compared on the same definition, and the
    target is produced by the most accurate path.
    """
    from .render_core import render_rays

    out = render_rays(scene, batch, "oracle", cfg, chunk=chunk)
    return resolve_depth(out, DepthConvention.CENTER_PROXY, "oracle")


def depth_convention_table() -> list[dict[str, Any]]:
    """Which renderer can output which convention (for the report/tables)."""
    rows = []
    for mode in ("fast", "oracle", "adaptive"):
        for convention in DepthConvention:
            rows.append(
                {
                    "renderer": mode,
                    "convention": str(convention),
                    "native": NATIVE_CONVENTION[mode] is convention,
                    "comparable": convention_supported(mode, convention),
                }
            )
    return rows
