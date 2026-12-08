"""Shared plumbing for the v0.4 (Route B) experiments: Phase 23-29."""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from .common import FIGURES, LOGS, RAW, TABLES, RunContext, plt, save_figure, save_json  # noqa: F401
from .common import load_config

from eggs_proto.continuous_renderer import (
    ContinuousRenderConfig,
    continuous_scene_to_tensors,
    render_rays_continuous,
    render_scene_continuous,
)
from eggs_proto.continuous_types import H_MIN, H_SURFACE, H_VOLUME, ContinuousScene
from eggs_proto.thickness_schedules import H_MAX
from eggs_proto.render_core import RayBatch
from eggs_proto.scene_gen import forward_camera


# --------------------------------------------------------------------------- #
# config plumbing
# --------------------------------------------------------------------------- #
def render_config(cfg: Mapping[str, Any], mode: str | None = None) -> ContinuousRenderConfig:
    """Build a ``ContinuousRenderConfig`` from the YAML ``render:`` block."""
    render = dict(cfg.get("render", {}))
    known = ContinuousRenderConfig.__dataclass_fields__.keys()
    kwargs = {k: v for k, v in render.items() if k in known}
    if mode is not None:
        kwargs["mode"] = mode
    return ContinuousRenderConfig(**kwargs)


def make_camera(res: Sequence[int], distance: float = 2.0, fov: float = 40.0):
    return forward_camera(int(res[1]), int(res[0]), distance=distance, fov_deg=fov)


def seed_list(cfg: Mapping[str, Any]) -> list[int]:
    base = int(cfg.get("seed_base", 0))
    n = int(cfg.get("seeds", 10))
    return [base + i for i in range(n)]


def thickness_values(cfg: Mapping[str, Any]) -> list[float]:
    values = cfg.get("thickness_values", [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4])
    return [float(v) for v in values]


def iterations(cfg: Mapping[str, Any]) -> int:
    return int(cfg.get("iterations", 20))


def iteration_grid(cfg: Mapping[str, Any]) -> list[int]:
    return [int(v) for v in cfg.get("iteration_grid", [iterations(cfg)])]


def resolution_grid(cfg: Mapping[str, Any]) -> list[tuple[int, int]]:
    res = cfg.get("resolution", [16, 16])
    if isinstance(res, (list, tuple)) and len(res) == 2 and not isinstance(res[0], (list, tuple)):
        return [(int(res[0]), int(res[1]))]
    return [(int(r[0]), int(r[1])) for r in res]


def res_label(res: Sequence[int]) -> str:
    return f"{int(res[0])}x{int(res[1])}"


# --------------------------------------------------------------------------- #
# rendering helpers
# --------------------------------------------------------------------------- #
def render_numpy(scene: ContinuousScene, cfg: ContinuousRenderConfig, mode: str = "exact") -> dict[str, np.ndarray]:
    return render_scene_continuous(scene, cfg, mode=mode).to_numpy()


def aggregate_render(out: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Image-level aggregates of one render (per-ray -> scalar summaries)."""
    color = np.asarray(out["color"], dtype=np.float64)
    alpha = 1.0 - np.asarray(out["transmittance"], dtype=np.float64)
    depth_c = np.asarray(out["depth_center"], dtype=np.float64)
    depth_e = np.asarray(out["depth_emission"], dtype=np.float64)
    normal = np.asarray(out["normal"], dtype=np.float64)
    return {
        "color_mean": float(np.mean(color)),
        "color_l2_mean": float(np.mean(np.linalg.norm(color, axis=-1))),
        "alpha_mean": float(np.mean(alpha)),
        "alpha_std": float(np.std(alpha)),
        "transmittance_mean": float(np.mean(1.0 - alpha)),
        "depth_center_mean": float(np.mean(depth_c)),
        "depth_emission_mean": float(np.mean(depth_e)),
        "depth_gap_mean": float(np.mean(np.abs(depth_c - depth_e))),
        "normal_norm_mean": float(np.mean(np.linalg.norm(normal, axis=-1))),
        "n_rays": int(alpha.size),
        "nan_count": int(np.sum(~np.isfinite(color))),
        "quadrature_mean": float(np.mean(np.asarray(out["n_quadrature"], dtype=np.float64))),
    }


def gradient_of_functional(
    scene: ContinuousScene,
    cfg: ContinuousRenderConfig,
    fields: Sequence[str] = ("center", "normal", "scale_u", "scale_v", "thickness",
                             "integrated_density", "color"),
    mode: str = "exact",
) -> dict[str, np.ndarray]:
    """Gradient of a fixed scalar render functional w.r.t. the continuous parameters.

    The functional ``F = sum(color^2) + sum(depth_emission) + sum(1 - T)`` is a
    stand-in for any downstream loss; it is only used to measure how the
    *gradient vector* changes when ``h`` changes.
    """
    st = continuous_scene_to_tensors(scene, cfg)
    for name in fields:
        getattr(st, name).requires_grad_(True)
    batch = RayBatch.from_rays(scene.rays, None)
    out = render_rays_continuous(batch, st, ContinuousRenderConfig(**{**cfg.as_dict(), "mode": mode}))
    functional = out.color.pow(2).sum() + out.depth_emission.sum() + (1.0 - out.transmittance).sum()
    for name in fields:
        getattr(st, name).grad = None
    functional.backward()
    grads: dict[str, np.ndarray] = {}
    for name in fields:
        g = getattr(st, name).grad
        grads[name] = np.zeros(0) if g is None else g.detach().cpu().numpy().copy()
    return grads


def flatten_gradients(grads: Mapping[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([np.asarray(v, dtype=np.float64).reshape(-1) for v in grads.values()])


def max_amplitude(scene: ContinuousScene, k_sigma: float = 6.0) -> float:
    """Largest 1D density amplitude over (ray, primitive) pairs: overflow guard."""
    value = 0.0
    for ray in scene.rays:
        for prim in scene.primitives:
            try:
                params = prim.ray_parameters(ray, k_sigma=k_sigma)
            except ValueError:
                return float("inf")
            if params.footprint <= 0.0:
                continue
            value = max(value, abs(params.amplitude))
    return float(value)


def overflow_count(scene: ContinuousScene, limit: float = 1e100) -> int:
    amp = max_amplitude(scene)
    return int(not np.isfinite(amp) or amp > limit)


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def summarize(
    frame: pd.DataFrame, by: Sequence[str], metrics: Sequence[str]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key, sub in frame.groupby(list(by), dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row: dict[str, Any] = {name: value for name, value in zip(by, key)}
        row["n_repeats"] = int(len(sub))
        for metric in metrics:
            if metric not in sub:
                continue
            values = pd.to_numeric(sub[metric], errors="coerce").dropna().to_numpy()
            if values.size == 0:
                row[f"{metric}_mean"] = float("nan")
                row[f"{metric}_std"] = float("nan")
                continue
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def write_frame(frame: pd.DataFrame, kind: str, name: str) -> None:
    root = {"raw": RAW, "tables": TABLES, "figures": FIGURES, "logs": LOGS}[kind]
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    if path.suffix == ".parquet":
        frame.to_parquet(path, index=False)
    elif path.suffix == ".csv":
        frame.to_csv(path, index=False)
    else:  # pragma: no cover
        raise ValueError(f"unsupported suffix {path.suffix}")
    print(f"wrote {path}", flush=True)


def paired_wilcoxon_rows(
    frame: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    metric: str,
    by: Sequence[str] = ("level", "resolution"),
    min_pairs: int = 5,
) -> pd.DataFrame:
    from eggs_proto.metrics import paired_wilcoxon

    rows: list[dict[str, Any]] = []
    for key, sub in frame.groupby(list(by), dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        for a_name, b_name in pairs:
            a = sub[sub["method"] == a_name].sort_values("seed")[metric].to_numpy(dtype=np.float64)
            b = sub[sub["method"] == b_name].sort_values("seed")[metric].to_numpy(dtype=np.float64)
            n = min(a.size, b.size)
            if n < min_pairs:
                continue
            stats = paired_wilcoxon(a[:n], b[:n])
            row = {name: value for name, value in zip(by, key)}
            row.update({
                "method": a_name, "reference": b_name, "n": int(n),
                "delta": float(np.mean(a[:n]) - np.mean(b[:n])),
                "p_value": float(stats["p_value"]),
                "mean_a": float(np.mean(a[:n])),
                "mean_b": float(np.mean(b[:n])),
            })
            rows.append(row)
    return pd.DataFrame(rows)


def timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


RN = RunContext
