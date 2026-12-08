"""Continuity / stability metrics for the v0.4 experiments.

Everything here compares two *adjacent* states of the same scene (``h`` steps,
transition steps or optimisation checkpoints), so the numbers answer "does the
output jump?" rather than "is the output accurate?".
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------- #
# step errors between two renders
# --------------------------------------------------------------------------- #
def _vector_report(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 3) if np.asarray(a).ndim > 1 else np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).reshape(a.shape)
    diff = a - b
    return {
        "max": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "mean": float(np.mean(np.abs(diff))) if diff.size else 0.0,
        "rms": float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0,
        "norm": float(np.linalg.norm(diff)) if diff.size else 0.0,
    }


def color_step_error(results_h: Mapping[str, np.ndarray], results_next: Mapping[str, np.ndarray]) -> dict[str, float]:
    return _vector_report(results_h["color"], results_next["color"])


def alpha_step_error(results_h: Mapping[str, np.ndarray], results_next: Mapping[str, np.ndarray]) -> dict[str, float]:
    alpha_a = 1.0 - np.asarray(results_h["transmittance"], dtype=np.float64)
    alpha_b = 1.0 - np.asarray(results_next["transmittance"], dtype=np.float64)
    return _vector_report(alpha_a, alpha_b)


def depth_step_error(
    results_h: Mapping[str, np.ndarray],
    results_next: Mapping[str, np.ndarray],
    field: str = "depth_emission",
) -> dict[str, float]:
    return _vector_report(np.asarray(results_h[field]), np.asarray(results_next[field]))


def transmittance_step_error(
    results_h: Mapping[str, np.ndarray], results_next: Mapping[str, np.ndarray]
) -> dict[str, float]:
    return _vector_report(np.asarray(results_h["transmittance"]), np.asarray(results_next["transmittance"]))


def normal_step_error(
    results_h: Mapping[str, np.ndarray], results_next: Mapping[str, np.ndarray]
) -> dict[str, float]:
    a = np.asarray(results_h["normal"], dtype=np.float64)
    b = np.asarray(results_next["normal"], dtype=np.float64)
    cos = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    err = np.degrees(np.arccos(cos))
    return {"max_deg": float(np.max(err)) if err.size else 0.0,
            "mean_deg": float(np.mean(err)) if err.size else 0.0}


# --------------------------------------------------------------------------- #
# gradients
# --------------------------------------------------------------------------- #
def gradient_step_error(grads_h: Mapping[str, np.ndarray], grads_next: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Cosine / relative-L2 / norm jump between two gradient dictionaries."""
    keys = [k for k in grads_h if k in grads_next]
    va = np.concatenate([np.asarray(grads_h[k], dtype=np.float64).reshape(-1) for k in keys])
    vb = np.concatenate([np.asarray(grads_next[k], dtype=np.float64).reshape(-1) for k in keys])
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    cosine = float(va @ vb / max(na * nb, EPS))
    rel = float(np.linalg.norm(va - vb) / max(0.5 * (na + nb), EPS))
    return {
        "cosine": cosine, "rel_l2": rel,
        "norm_a": na, "norm_b": nb,
        "norm_jump": float(abs(nb - na) / max(na, EPS)),
    }


def gradient_alignment(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Cosine similarity between two gradient dictionaries (same keys)."""
    keys = [k for k in a if k in b]
    va = np.concatenate([np.asarray(a[k], dtype=np.float64).reshape(-1) for k in keys])
    vb = np.concatenate([np.asarray(b[k], dtype=np.float64).reshape(-1) for k in keys])
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    return {
        "cosine": float(va @ vb / max(na * nb, EPS)),
        "rel_l2": float(np.linalg.norm(va - vb) / max(0.5 * (na + nb), EPS)),
        "norm_a": na, "norm_b": nb,
    }


# --------------------------------------------------------------------------- #
# limit error
# --------------------------------------------------------------------------- #
def limit_error(surface_result: Any, continuous_result: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Difference between a continuous render and a surface reference (one ray)."""
    trans_cont = float(np.asarray(continuous_result["transmittance"], dtype=np.float64).reshape(-1)[0])
    alpha_surface = 1.0 - float(surface_result.transmittance)
    alpha_cont = 1.0 - trans_cont
    color_cont = np.asarray(continuous_result["color"], dtype=np.float64).reshape(-1)[:3]
    normal_cont = np.asarray(continuous_result["normal"], dtype=np.float64).reshape(-1)[:3]
    depth_center_cont = float(np.asarray(continuous_result["depth_center"], dtype=np.float64).reshape(-1)[0])
    depth_emission_cont = float(
        np.asarray(continuous_result["depth_emission"], dtype=np.float64).reshape(-1)[0]
    )
    cos = float(np.clip(normal_cont @ np.asarray(surface_result.normal, dtype=np.float64).reshape(3),
                        -1.0, 1.0))
    return {
        "alpha_error": float(abs(alpha_cont - alpha_surface)),
        "color_error": float(np.linalg.norm(color_cont - np.asarray(surface_result.color, dtype=np.float64).reshape(3))),
        "depth_center_error": float(abs(depth_center_cont - surface_result.depth_center)),
        "depth_emission_error": float(abs(depth_emission_cont - surface_result.depth_emission)),
        "normal_error_deg": float(np.degrees(np.arccos(cos))),
    }


# --------------------------------------------------------------------------- #
# stability of a trajectory
# --------------------------------------------------------------------------- #
def switch_stability(
    trajectory: Sequence[float | Mapping[str, Any]],
    key: str = "h",
) -> dict[str, float]:
    """Flicker / oscillation statistics of a scalar trajectory."""
    if len(trajectory) and isinstance(trajectory[0], Mapping):
        values = np.asarray([float(item[key]) for item in trajectory], dtype=np.float64)
    else:
        values = np.asarray(trajectory, dtype=np.float64)
    if values.size < 2:
        return {"n_steps": int(values.size), "mean_abs_step": 0.0, "max_abs_step": 0.0,
                "oscillation": 0.0, "sign_flips": 0.0, "log_range": 0.0}
    logv = np.log(np.clip(values, 1e-300, None))
    steps = np.diff(values)
    log_steps = np.diff(logv)
    sign_flips = int(np.sum(np.diff(np.sign(log_steps)) != 0)) if log_steps.size > 1 else 0
    return {
        "n_steps": int(values.size),
        "mean_abs_step": float(np.mean(np.abs(steps))),
        "max_abs_step": float(np.max(np.abs(steps))),
        # second-difference energy in log space: high for zig-zag, ~0 for smooth
        "oscillation": float(np.mean(np.abs(np.diff(log_steps)))) if log_steps.size > 1 else 0.0,
        "sign_flips": float(sign_flips),
        "log_range": float(logv.max() - logv.min()),
    }


def flicker_from_series(series: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Mean / max frame-to-frame change of full-image buffers."""
    out: dict[str, float] = {}
    for name, values in series.items():
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape[0] < 2:
            out[f"{name}_flicker_mean"] = 0.0
            out[f"{name}_flicker_max"] = 0.0
            continue
        deltas = np.abs(np.diff(arr, axis=0))
        out[f"{name}_flicker_mean"] = float(np.mean(deltas))
        out[f"{name}_flicker_max"] = float(np.max(deltas))
    return out


def jump_score(values: Sequence[float]) -> dict[str, float]:
    """``max |step| / median |step|``: how isolated the largest jump is."""
    v = np.asarray(values, dtype=np.float64)
    if v.size < 3:
        return {"max_jump": 0.0, "median_jump": 0.0, "jump_ratio": 0.0}
    d = np.abs(np.diff(v))
    med = float(np.median(d))
    return {
        "max_jump": float(np.max(d)),
        "median_jump": med,
        "jump_ratio": float(np.max(d) / max(med, EPS)),
    }


def loglog_slope(x: Sequence[float], y: Sequence[float]) -> float:
    """Slope of ``log y`` vs ``log x`` (convergence order)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    valid = (xa > 0.0) & (ya > 0.0) & np.isfinite(xa) & np.isfinite(ya)
    if valid.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(xa[valid]), np.log(ya[valid]), 1)[0])


def convergence_ratio(errors: Sequence[float], hs: Sequence[float]) -> dict[str, float]:
    """Observed order between consecutive (h, error) samples."""
    hs_a = np.asarray(hs, dtype=np.float64)
    err = np.asarray(errors, dtype=np.float64)
    ratios = []
    for i in range(len(err) - 1):
        if err[i + 1] > 0.0 and err[i] > 0.0:
            ratios.append(float(np.log(err[i + 1] / err[i]) / np.log(hs_a[i + 1] / hs_a[i])))
    return {
        "slope": loglog_slope(hs_a, err),
        "local_order_mean": float(np.mean(ratios)) if ratios else float("nan"),
        "local_order_max": float(np.max(ratios)) if ratios else float("nan"),
    }


__all__ = [
    "color_step_error", "alpha_step_error", "depth_step_error", "transmittance_step_error",
    "normal_step_error", "gradient_step_error", "gradient_alignment", "limit_error",
    "switch_stability", "flicker_from_series", "jump_score", "loglog_slope", "convergence_ratio",
]
