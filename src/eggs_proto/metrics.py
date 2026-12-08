"""Metrics used across the phases: colours, depth, normals, transmittance, statistics."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-12


# --------------------------------------------------------------------------- #
# image / buffer metrics
# --------------------------------------------------------------------------- #
def rgb_mse(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean((np.asarray(pred) - np.asarray(ref)) ** 2))


def rgb_l1(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(ref))))


def psnr(pred: np.ndarray, ref: np.ndarray, data_range: float = 1.0) -> float:
    mse = rgb_mse(pred, ref)
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(data_range**2 / mse))


def depth_mae(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> float:
    diff = np.abs(np.asarray(pred) - np.asarray(ref))
    if mask is not None:
        diff = diff[mask]
        if diff.size == 0:
            return float("nan")
    return float(np.mean(diff))


def normal_angular_error(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean angular error in degrees between normal buffers."""
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    pn = np.linalg.norm(p, axis=-1)
    rn = np.linalg.norm(r, axis=-1)
    valid = (pn > EPS) & (rn > EPS)
    if mask is not None:
        valid &= mask
    if not np.any(valid):
        return float("nan")
    cos = np.sum(p * r, axis=-1)[valid] / (pn[valid] * rn[valid])
    cos = np.clip(cos, -1.0, 1.0)
    return float(np.degrees(np.mean(np.arccos(cos))))


def transmittance_error(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(ref))))


def alpha_error(pred_T: np.ndarray, ref_T: np.ndarray) -> float:
    """Error of coverage ``alpha = 1 - T``."""
    return float(np.mean(np.abs((1.0 - np.asarray(pred_T)) - (1.0 - np.asarray(ref_T)))))


def popping_score(sequence: Sequence[np.ndarray], mask: Sequence[np.ndarray] | None = None) -> dict[str, float]:
    """Camera-path colour discontinuity between consecutive frames.

    Returns the mean and 95th-percentile per-pixel colour jump and the ``p99``,
    plus the maximum.  Values are ``[0, sqrt(3)]`` for RGB in ``[0, 1]``.
    """
    jumps = []
    for a, b in zip(sequence[:-1], sequence[1:]):
        d = np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1)
        if mask is not None:
            d = d[np.asarray(mask)]
        jumps.append(d.ravel())
    if not jumps:
        return {"mean": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    all_jumps = np.concatenate(jumps)
    return {
        "mean": float(np.mean(all_jumps)),
        "p95": float(np.percentile(all_jumps, 95)),
        "p99": float(np.percentile(all_jumps, 99)),
        "max": float(np.max(all_jumps)),
    }


def chamfer_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric Chamfer distance between two point sets (Euclidean)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 3)
    if a.size == 0 or b.size == 0:
        return float("nan")
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(0.5 * (np.mean(np.min(d, axis=1)) + np.mean(np.min(d, axis=0))))


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def spearman(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean plus percentile bootstrap confidence interval."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    if v.size == 1:
        return float(v[0]), float(v[0]), float(v[0])
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return float(v.mean()), lo, hi


def summarize(
    records: Sequence[dict[str, float]] | pd.DataFrame,
    metric: str,
    group: str | None = None,
) -> pd.DataFrame:
    """Group-wise mean/std/CI summary of one metric."""
    df = records if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    if metric not in df:
        raise KeyError(metric)
    rows = []
    groups = [(None, df)] if group is None else list(df.groupby(group, dropna=False))
    for key, sub in groups:
        values = sub[metric].to_numpy(dtype=float)
        mean, lo, hi = bootstrap_ci(values)
        rows.append(
            {
                group or "all": key,
                "metric": metric,
                "n": int(np.isfinite(values).sum()),
                "mean": mean,
                "std": float(np.nanstd(values)),
                "ci95_lo": lo,
                "ci95_hi": hi,
                "median": float(np.nanmedian(values)),
                "p05": float(np.nanpercentile(values, 5)),
                "p95": float(np.nanpercentile(values, 95)),
            }
        )
    return pd.DataFrame(rows)


def relative_improvement(baseline: np.ndarray, candidate: np.ndarray) -> float:
    """``1 - mean(candidate)/mean(baseline)`` (positive = candidate better)."""
    b = float(np.nanmean(baseline))
    c = float(np.nanmean(candidate))
    if b <= 0:
        return float("nan")
    return float(1.0 - c / b)


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    finite = np.isfinite(a) & np.isfinite(b)
    a, b = a[finite], b[finite]
    if a.size < 5 or np.allclose(a, b):
        return {"statistic": float("nan"), "p_value": float("nan"), "n": int(a.size)}
    res = stats.wilcoxon(a, b)
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "n": int(a.size)}
