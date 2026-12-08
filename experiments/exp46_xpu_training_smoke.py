"""Phase 46 - XPU training smoke test (Intel Arc A750 float32 vs CPU float64).

What this experiment is for
---------------------------
Phase 45 showed the panel-6 renderer runs on the XPU.  Phase 46 asks the next
question: does the *project's canonical training loop* run on the XPU, and does
it produce the same small-run behaviour as the CPU float64 reference?

The loop is not re-implemented here.  Every cell is trained with
:func:`eggs_proto.dtu_device.train_resident`, the faithful mirror of
:func:`eggs_proto.training_regimes.train_followup` (same optimiser groups, same
loss terms, same HardTypeExchange cadence).  The CPU float64 member of each pair
is that unchanged reference path; the XPU float32 member is the experiment.

Matrix (manual section 6 / execution prompt section 6)
-----------------------------------------------------
* 100 primitives, 16x16 image (256 rays), 20 iterations;
* 3 overlap levels: ``low`` / ``medium`` / ``high`` (Phase 27 generator);
* 3 methods: ``FixedSurface`` / ``FixedVolume`` / ``ContinuousThickness``;
* every cell runs twice: CPU float64 (reference) and XPU float32;
* scene, initialisation perturbation, targets, seed and renderer spec are shared
  by the two members of a pair -- only device and dtype differ.

Honesty rules enforced by the code
-----------------------------------
1. Targets and ground truth come from a **CPU float64 exact-path render of the
   synthetic target scene** (the oracle).  The training renderer's own output is
   never used as a reference for anything.
2. Every trained model is moved back to the host (``to_host_model``) and re-rendered
   with the same CPU float64 exact renderer that produced the GT; PSNR / depth /
   Chamfer / normal are computed against **that same GT** for both members of the
   pair.  Grading the XPU model with its own training renderer would hide exactly
   the error this phase is looking for.
3. ``float64`` never enters the XPU path (Alchemist has ``has_fp64=0`` and a
   float64 tensor raises).  The XPU member is float32 by design; the reference is
   CPU float64.
4. Timing is wall-clock with an explicit device synchronisation before/after the
   timed region.  The A750 may be shared with other agents, so timings are
   recorded with that caveat rather than presented as a clean benchmark.
5. Any CPU fallback / unavailable device / cell failure is written to
   ``fallback_log.json`` and reported; nothing is fabricated.

Optimizer-state device
----------------------
The manual asks for the optimizer-state device.  The optimiser is created *inside*
``train_resident``, so a small spy around ``torch.optim.Adam`` captures the real
instance instead of rebuilding it in parallel: the report shows what the run
actually used (``step`` / ``exp_avg`` / ``exp_avg_sq`` devices per parameter group).
The ``step`` counter being a CPU scalar on XPU is torch's normal non-capturable
behaviour and is recorded as such, not as a failure.

Gradient-direction parity
-------------------------
Iteration 1 is replayed with a one-iteration ``train_resident`` run on the same
init state (a fresh model is built from the same scene, so this is bit-identical
to iteration 1 of the real run).  The gradients of the loss w.r.t. every learned
parameter vector are compared between CPU float64 and XPU float32 (cosine).  As a
fallback check the *parameter deltas after 20 iterations* are compared too.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

from .common import plt

from eggs_proto.continuous_evaluation import eval_config
from eggs_proto.continuous_renderer import (
    ContinuousRenderConfig,
    render_buffers_continuous,
    render_scene_continuous,
)
from eggs_proto.continuous_types import (
    ContinuousScene,
    H_SURFACE,
    H_VOLUME,
    phase27_init_scene,
    phase27_target_scene,
)
from eggs_proto.device_backend import DeviceBackend, FallbackLog
from eggs_proto.dtu_device import (
    MODEL_TENSOR_NAMES,
    DevicePolicy,
    build_resident_batch,
    device_report,
    peak_memory_mb,
    reset_memory_peaks,
    to_host_model,
    train_resident,
)
from eggs_proto.geometry_losses import LossConfig
from eggs_proto.io_utils import set_seed
from eggs_proto.scene_gen import _DEPTH_SPREAD_FACTOR, forward_camera
from eggs_proto.training_regimes import FollowupConfig, FollowupModel, evaluate_model
from eggs_proto.xpu_renderer_adapter import make_renderer_for


DEFAULT_RESULTS = Path("results/xpu/smoke")
GATE_RECORD = "xpu_training_smoke.json"
GT_KEYS: tuple[str, ...] = ("color", "depth_center", "depth_emission", "normal", "transmittance")
CSV_COLUMNS: tuple[str, ...] = (
    "level", "method", "device", "dtype", "status", "iterations_run", "diverged",
    "loss_first", "loss_last", "loss_min", "loss_decrease_ratio", "nan_count_loss",
    "psnr_oracle", "depth_center_mae", "depth_emission_mae", "normal_error_deg",
    "chamfer", "thickness_min", "thickness_median", "thickness_max",
    "thickness_floor_fraction", "thickness_cap_fraction",
    "peak_memory_mb", "peak_memory_method", "train_seconds", "seconds_per_iteration",
    "grad_iter1_norm", "optimizer_moment_device", "param_delta_max_abs",
    "param_delta_norm", "params_updated", "loss_decreased", "no_nan",
)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _jsonable(value: Any) -> Any:
    """Convert numpy / torch values into plain JSON types (NaN stays NaN)."""
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return _jsonable(value.detach().cpu().tolist())
    return value


def _float(value: Any) -> float:
    """float() applied *after* the move to CPU (device-safe scalar read)."""
    if value is None:
        return float("nan")
    if hasattr(value, "detach"):
        return float(value.detach().to("cpu").double().item())
    return float(value)


def _cosine(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.size == 0 or b.size == 0 or a.size != b.size:
        return float("nan")
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if not math.isfinite(denom) or denom == 0.0:
        return float("nan")
    return float(aa @ bb / denom)


def _rel_l2(reference: np.ndarray, candidate: np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    cand = np.asarray(candidate, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(ref))
    if denom == 0.0 or not math.isfinite(denom):
        return float("nan")
    return float(np.linalg.norm(ref - cand) / denom)


def _device_of(value: Any) -> str | None:
    """Device string of a tensor-like object, or ``python_scalar`` for a plain number."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return str(value.device)
    if isinstance(value, (int, float)):
        return "python_scalar"
    device = getattr(value, "device", None)
    return str(device) if device is not None else type(value).__name__


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise TypeError(f"config {path} must be a mapping")
    return data


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/exp46.yaml", help="YAML config path")
    parser.add_argument("--out-dir", default=None, help="override the results directory")
    parser.add_argument("--iterations", type=int, default=None,
                        help="override train.iterations (dev only; recorded as a deviation)")
    parser.add_argument("--levels", default=None, help="comma separated overlap levels")
    parser.add_argument("--methods", default=None, help="comma separated method names")
    parser.add_argument("--devices", default=None,
                        help="comma separated device keys among cpu_f64 / xpu_f32")
    parser.add_argument("--skip-plots", action="store_true", help="do not write the loss-curve figure")
    return parser.parse_args(argv)


def _device_specs(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for spec in cfg.get("devices") or []:
        specs.append({
            "key": str(spec["key"]),
            "device": str(spec["device"]),
            "dtype": str(spec["dtype"]),
            "role": str(spec.get("role", "experiment")),
        })
    if not specs:
        raise ValueError("config has no devices block")
    return specs


def _followup_config(cfg: Mapping[str, Any], method: str, dtype: str) -> FollowupConfig:
    """One ``FollowupConfig``; only ``method``/``dtype`` differ between cells."""
    train = dict(cfg.get("train", {}))
    loss_cfg = dict(cfg.get("loss", {}))
    regime = str(loss_cfg.get("regime", "photo_depth_normal"))
    weights = {key: float(value) for key, value in loss_cfg.items()
               if key in LossConfig.__dataclass_fields__ and key != "name"}
    opt = dict(cfg.get("optimizer", {}))
    return FollowupConfig(
        iterations=int(train.get("iterations", 20)),
        method=str(method),
        appearance=str(train.get("appearance", "constant")),
        train_mode=str(train.get("train_mode", "fixed_node")),
        loss=LossConfig(name=regime, **weights),
        lr_center=float(opt.get("lr_center", 1e-2)),
        lr_normal=float(opt.get("lr_normal", 1e-2)),
        lr_scale=float(opt.get("lr_scale", 2e-2)),
        lr_omega=float(opt.get("lr_omega", 5e-2)),
        lr_thickness=float(opt.get("lr_thickness", 2e-2)),
        lr_appearance=float(opt.get("lr_appearance", 5e-2)),
        h_min=float(opt.get("h_min", 1e-5)),
        h_max=float(opt.get("h_max", 0.25)),
        grad_clip=float(opt.get("grad_clip", 1.0)),
        depth_field=str(train.get("depth_field", "center")),
        exchange_every=int(train.get("exchange_every", 5)),
        exchange_patience=int(train.get("exchange_patience", 2)),
        dtype=str(dtype),
        seed=int(dict(cfg.get("seeds", {})).get("global", 0)),
    )


def _train_renderer(cfg: Mapping[str, Any], backend: DeviceBackend):
    """The panel-6 consistent renderer bound to the backend's dtype."""
    spec = dict(cfg.get("renderer", {})).get("train", {})
    return make_renderer_for(
        backend,
        mode=str(spec.get("mode", "fixed_node")),
        node_count=int(spec.get("node_count", 6)),
        tail_correction=str(spec.get("tail_correction", "none")),
        max_active=int(spec.get("max_active", 32)),
        ray_chunk=int(spec.get("ray_chunk", 64)),
    )


def _oracle_renderer(cfg: Mapping[str, Any]):
    """CPU float64 exact-path renderer used for GT and for every reported score."""
    spec = dict(cfg.get("renderer", {})).get("oracle", {})
    backend = DeviceBackend.cpu(str(spec.get("dtype", "float64")))
    return make_renderer_for(
        backend,
        mode=str(spec.get("mode", "exact")),
        node_count=int(spec.get("node_count", 6)),
        tail_correction=str(spec.get("tail_correction", "none")),
        max_active=int(spec.get("max_active", 32)),
        ray_chunk=int(spec.get("ray_chunk", 64)),
    )


def _gt_render_config(cfg: Mapping[str, Any]) -> ContinuousRenderConfig:
    """High-precision configuration of the ground-truth render (CPU float64 exact)."""
    spec = dict(cfg.get("renderer", {})).get("oracle", {})
    base = ContinuousRenderConfig(
        k_sigma_support=float(spec.get("k_sigma_support", 6.0)),
        k_sigma_panel=float(spec.get("k_sigma_panel", 6.0)),
        gl_nodes=int(spec.get("gl_nodes", 32)),
        max_active=int(spec.get("max_active", 32)),
        cull_footprint=1e-9,
        ray_chunk=int(spec.get("ray_chunk", 64)),
        dtype="float64",
        device="cpu",
        mode="exact",
        panel_scheme=str(spec.get("panel_scheme", "fixed_sigma")),
        tail_correction=str(spec.get("tail_correction", "none")),
        surface_safe=bool(spec.get("surface_safe", False)),
        h_safe=float(spec.get("h_safe", 2e-5)),
        depth_mode=str(spec.get("depth_mode", "emission")),
    )
    return eval_config(base)          # forces exact / float64 / >=24 nodes / >=32 active


# --------------------------------------------------------------------------- #
# duck-typed batch + scene construction
# --------------------------------------------------------------------------- #
@dataclass
class SmokeBatch:
    """Minimal batch object accepted by ``dtu_device.build_resident_batch``."""

    rays: list
    pixel_ids: np.ndarray
    shape: tuple[int, int]
    n_rays: int


def _make_batch(scene: ContinuousScene) -> SmokeBatch:
    pids = np.asarray([ray.pixel_id for ray in scene.rays], dtype=np.int64)
    shape = (int(scene.image_shape()[0]), int(scene.image_shape()[1]))
    _log(f"phase46: batch {scene.n_primitives} prims / {len(scene.rays)} rays / {shape[0]}x{shape[1]}")
    return SmokeBatch(rays=list(scene.rays), pixel_ids=pids, shape=shape, n_rays=len(scene.rays))


def _build_scene_pair(cfg: Mapping[str, Any], level: str) -> tuple[ContinuousScene, ContinuousScene, dict[str, Any]]:
    scene_cfg = dict(cfg.get("scene", {}))
    res = [int(v) for v in scene_cfg.get("resolution", [16, 16])]
    camera_cfg = dict(scene_cfg.get("camera", {}))
    camera = forward_camera(
        res[1], res[0],
        distance=float(camera_cfg.get("distance", 2.0)),
        fov_deg=float(camera_cfg.get("fov_deg", 40.0)),
    )
    seeds = dict(cfg.get("seeds", {}))
    size_range = tuple(float(v) for v in scene_cfg.get("size_range", [0.03, 0.07]))
    target = phase27_target_scene(
        int(scene_cfg.get("n_primitives", 100)), str(level), int(seeds.get("scene", 0)),
        camera, size_range=(size_range[0], size_range[1]),
    )
    jitter = {key: float(value) for key, value in dict(scene_cfg.get("jitter", {})).items()}
    init = phase27_init_scene(
        target, int(seeds.get("init", 0)), jitter,
        init_thickness=float(scene_cfg.get("init_thickness", 2e-2)),
    )
    construction = {
        "generator": "continuous_types.phase27_target_scene / phase27_init_scene",
        "overlap_level": str(level),
        "depth_spread_factor": float(_DEPTH_SPREAD_FACTOR[str(level)]),
        "n_primitives": int(target.n_primitives),
        "resolution": [res[0], res[1]],
        "n_rays": len(target.rays),
        "seed_scene": int(seeds.get("scene", 0)),
        "seed_init": int(seeds.get("init", 0)),
        "size_range": [size_range[0], size_range[1]],
        "camera": {"distance": float(camera_cfg.get("distance", 2.0)),
                   "fov_deg": float(camera_cfg.get("fov_deg", 40.0))},
        "init_thickness": float(scene_cfg.get("init_thickness", 2e-2)),
        "jitter": jitter,
        "target_thickness_stats": target.thickness_stats(),
        "init_thickness_values": [float(v) for v in np.unique(init.thicknesses())],
    }
    return target, init, construction


def _ground_truth(target_scene: ContinuousScene, cfg: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """CPU float64 exact render of the target scene: the only GT this phase uses."""
    gt_cfg = _gt_render_config(cfg)
    started = time.perf_counter()
    buffers = render_buffers_continuous(target_scene, gt_cfg, mode="exact")
    seconds = float(time.perf_counter() - started)
    arrays = {key: np.asarray(buffers[key], dtype=np.float64) for key in GT_KEYS}
    record = {
        "renderer": gt_cfg.as_dict(),
        "seconds": seconds,
        "color_range": [float(arrays["color"].min()), float(arrays["color"].max())],
        "transmittance_range": [float(arrays["transmittance"].min()),
                                float(arrays["transmittance"].max())],
        "depth_emission_range": [float(arrays["depth_emission"].min()),
                                 float(arrays["depth_emission"].max())],
        "nan_count": int(np.sum(~np.isfinite(arrays["color"]))),
        "quadrature_mean": float(np.mean(buffers["n_quadrature"])),
        "note": "targets AND evaluation reference: one float64 exact render, shared by "
                "the CPU and the XPU member of every pair",
    }
    return arrays, record


# --------------------------------------------------------------------------- #
# render-precision probe (explains the surface-limit parity gap)
# --------------------------------------------------------------------------- #
def _probe_render_config(cfg: Mapping[str, Any], dtype: str, device: str) -> ContinuousRenderConfig:
    """The *training* renderer spec (fixed_node == exact path with node_count nodes)."""
    spec = dict(cfg.get("renderer", {})).get("train", {})
    return ContinuousRenderConfig(
        k_sigma_support=float(spec.get("k_sigma_support", 6.0)),
        k_sigma_panel=float(spec.get("k_sigma_panel", 6.0)),
        gl_nodes=int(spec.get("node_count", 6)),
        max_active=int(spec.get("max_active", 32)),
        cull_footprint=1e-9,
        ray_chunk=int(spec.get("ray_chunk", 64)),
        dtype=str(dtype),
        device=str(device),
        mode="exact",
        panel_scheme=str(spec.get("panel_scheme", "fixed_sigma")),
        tail_correction=str(spec.get("tail_correction", "none")),
        surface_safe=bool(spec.get("surface_safe", False)),
        h_safe=float(spec.get("h_safe", 2e-5)),
        depth_mode=str(spec.get("depth_mode", "emission")),
    )


def _compare_render(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray],
                    keys: Sequence[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key in keys:
        ref = np.asarray(a[key], dtype=np.float64)
        cand = np.asarray(b[key], dtype=np.float64)
        diff = np.abs(ref - cand)
        norm = float(np.linalg.norm(ref))
        out[key] = {
            "max_abs": float(diff.max()) if diff.size else 0.0,
            "mean_abs": float(diff.mean()) if diff.size else 0.0,
            "rel_l2": float(np.linalg.norm(ref - cand) / norm) if norm > 0.0 else float("nan"),
        }
    return out


def precision_probe(level: str, init_scene: ContinuousScene, cfg: Mapping[str, Any],
                    fallbacks: FallbackLog) -> dict[str, Any]:
    """Hold the parameters fixed and measure the float32 render error vs float64.

    The Phase 46 parity gap is concentrated in ``FixedSurface`` (``h = H_SURFACE
    = 1e-4``).  The candidate explanation is numerical conditioning, not the
    device: the renderer's ray parameters contain ``1/h^2`` (the Gaussian slab is
    ``beta ~ h``), so a thickness of 1e-4 makes ``q2 ~ 1e8`` and the float32
    exponent of the slab integrand extremely sensitive to rounding.

    This probe therefore renders the *untouched initialisation* twice -- CPU
    float64 and XPU float32, same scene, same rays, same renderer spec -- at
    ``h = 1e-4`` and ``h = 5e-2``.  No optimiser is involved: whatever gap appears
    here is the float32 renderer's own error at these parameters.
    """
    record: dict[str, Any] = {"level": str(level), "cases": []}
    keys = ("color", "transmittance", "depth_emission", "normal")
    xpu_ready = bool(getattr(torch, "xpu", None) is not None and torch.xpu.is_available())
    for label, h_value in (("surface_h_1e-4", H_SURFACE), ("volume_h_5e-2", H_VOLUME)):
        scene = ContinuousScene(
            primitives=[p.with_thickness(float(h_value)) for p in init_scene.primitives],
            rays=list(init_scene.rays),
            name=f"{level}_{label}",
        )
        case: dict[str, Any] = {"label": label, "h": float(h_value),
                                "n_primitives": scene.n_primitives,
                                "n_rays": len(scene.rays)}
        try:
            cpu_cfg = _probe_render_config(cfg, "float64", "cpu")
            started = time.perf_counter()
            cpu_out = render_scene_continuous(scene, cpu_cfg).to_numpy()
            cpu_seconds = float(time.perf_counter() - started)
            case["cpu_f64_seconds"] = cpu_seconds
            if not xpu_ready:
                fallbacks.record(when=f"exp46.precision_probe[{level}|{label}]",
                                 requested="xpu:float32", taken="none",
                                 reason="torch.xpu.is_available() is False", ok=False)
                case["xpu"] = {"skipped": "XPU unavailable"}
                record["cases"].append(case)
                continue
            xpu_cfg = _probe_render_config(cfg, "float32", "xpu")
            torch.xpu.synchronize()
            started = time.perf_counter()
            xpu_out = render_scene_continuous(scene, xpu_cfg).to_numpy()
            torch.xpu.synchronize()
            xpu_seconds = float(time.perf_counter() - started)
            case["xpu_f32_seconds"] = xpu_seconds
            case["xpu_output_device"] = (
                "xpu (the renderer built its tensors on device='xpu' and never moved "
                "them to host before .to_numpy() ran)"
            )
            case["xpu_vs_cpu_f64"] = _compare_render(cpu_out, xpu_out, keys)
            case["nan_count_xpu"] = int(np.sum(~np.isfinite(xpu_out["color"])))
        except Exception as exc:  # recorded, never hidden
            case["xpu"] = {"error": f"{type(exc).__name__}: {exc}"}
            fallbacks.record(when=f"exp46.precision_probe[{level}|{label}]",
                             requested="xpu:float32", taken="none",
                             reason=f"{type(exc).__name__}: {exc}", ok=False)
        record["cases"].append(case)
    return record


# --------------------------------------------------------------------------- #
# optimiser spy (records the optimiser the loop really created)
# --------------------------------------------------------------------------- #
class _AdamSpy:
    """Context manager that captures every ``torch.optim.Adam`` built in its scope.

    ``dtu_device.train_resident`` constructs the optimiser internally; rebuilding
    one alongside the loop would describe a *different* object.  The spy swaps the
    class for the duration of the call (and restores it in ``__exit__``) so the
    reported state is the state the run actually used.
    """

    def __init__(self) -> None:
        self.created: list[Any] = []
        self._original = torch.optim.Adam

    def __enter__(self) -> "_AdamSpy":
        spy = self

        class _SpyAdam(torch.optim.Adam):  # type: ignore[misc, valid-type]
            def __init__(self, params, **kwargs):
                super().__init__(params, **kwargs)
                spy.created.append(self)

        self._replacement = _SpyAdam
        torch.optim.Adam = _SpyAdam               # type: ignore[assignment]
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        torch.optim.Adam = self._original          # type: ignore[assignment]
        return False

    @property
    def last(self):
        return self.created[-1] if self.created else None


def _describe_optimizer(optimizer, model: FollowupModel) -> dict[str, Any]:
    """Which device each optimiser-state tensor lives on (per parameter group)."""
    names: dict[int, str] = {}
    for name in MODEL_TENSOR_NAMES:
        tensor = getattr(model, name, None)
        if tensor is not None and id(tensor) not in names:
            names[id(tensor)] = name
    rows: list[dict[str, Any]] = []
    if optimizer is None:
        return {"available": False, "reason": "optimizer instance was not captured"}
    for group_index, group in enumerate(optimizer.param_groups):
        for parameter in group["params"]:
            state = optimizer.state.get(parameter)
            row: dict[str, Any] = {
                "param": names.get(id(parameter), "?"),
                "group": int(group_index),
                "lr": float(group["lr"]),
                "param_device": str(parameter.device),
                "param_dtype": str(parameter.dtype),
            }
            if not state:
                row["state"] = "empty (no step taken)"
                rows.append(row)
                continue
            row.update({
                "step_device": _device_of(state.get("step")),
                "exp_avg_device": _device_of(state.get("exp_avg")),
                "exp_avg_sq_device": _device_of(state.get("exp_avg_sq")),
                "exp_avg_on_param_device":
                    bool(isinstance(state.get("exp_avg"), torch.Tensor)
                         and state["exp_avg"].device == parameter.device),
            })
            rows.append(row)
    moments = [row for row in rows if row.get("exp_avg_device")]
    summary: dict[str, Any] = {
        key: sorted({row[f"{key}_device"] for row in moments if row.get(f"{key}_device")})
        for key in ("step", "exp_avg", "exp_avg_sq")
    }
    all_moments_on_device = bool(moments) and all(
        bool(row.get("exp_avg_on_param_device")) for row in moments
    )
    return {
        "available": True,
        "n_parameter_groups": len(optimizer.param_groups),
        "n_parameter_tensors_with_state": len(moments),
        "device_summary": summary,
        "all_moments_on_parameter_device": all_moments_on_device,
        "step_counter_note": ("torch's non-capturable Adam keeps the step counter as a "
                              "CPU scalar tensor; only exp_avg / exp_avg_sq have to follow "
                              "the parameter device"),
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# parameter / gradient vectors
# --------------------------------------------------------------------------- #
def _model_vectors(model: FollowupModel) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in MODEL_TENSOR_NAMES:
        tensor = getattr(model, name, None)
        if tensor is None:
            continue
        out[name] = tensor.detach().to("cpu").double().numpy().reshape(-1).copy()
    return out


def _grad_vectors(model: FollowupModel) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in MODEL_TENSOR_NAMES:
        tensor = getattr(model, name, None)
        if tensor is None or not tensor.requires_grad:
            continue
        grad = tensor.grad
        if grad is None:
            continue
        out[name] = grad.detach().to("cpu").double().numpy().reshape(-1).copy()
    return out


def _concat(vectors: Mapping[str, np.ndarray], keys: Sequence[str] | None = None) -> np.ndarray:
    keys = list(keys if keys is not None else sorted(vectors))
    parts = [np.asarray(vectors[key], dtype=np.float64).reshape(-1) for key in keys if key in vectors]
    if not parts:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(parts)


def _thickness_stats(model: FollowupModel) -> dict[str, float]:
    h = model.thickness_values().detach().to("cpu").double().numpy().reshape(-1)
    h_min, h_max = float(model.cfg.h_min), float(model.cfg.h_max)
    floor = h <= 1.5 * h_min
    cap = h >= 0.9 * h_max
    return {
        "min": float(np.min(h)),
        "median": float(np.median(h)),
        "max": float(np.max(h)),
        "mean": float(np.mean(h)),
        "log_std": float(np.std(np.log(np.clip(h, 1e-30, None)))),
        "floor_fraction": float(np.mean(floor)),
        "cap_fraction": float(np.mean(cap)),
        "interior_fraction": float(np.mean(~(floor | cap))),
        "h_min": h_min,
        "h_max": h_max,
        "n_primitives": int(h.size),
    }


def _loss_summary(losses: Sequence[float]) -> dict[str, Any]:
    values = [float(v) for v in losses]
    if not values:
        return {"n": 0, "first": float("nan"), "last": float("nan"), "min": float("nan"),
                "decrease_absolute": float("nan"), "decrease_ratio": float("nan"),
                "decreasing_step_fraction": float("nan"), "curve": []}
    first, last = values[0], values[-1]
    return {
        "n": len(values),
        "first": first,
        "last": last,
        "min": float(np.min(values)),
        "min_iteration": int(np.argmin(values) + 1),
        "decrease_absolute": float(first - last),
        "decrease_ratio": float((first - last) / abs(first)) if first != 0.0 else float("nan"),
        "decreasing_step_fraction": float(np.mean(np.diff(values) < 0.0)) if len(values) > 1 else 0.0,
        "curve": values,
    }


# --------------------------------------------------------------------------- #
# one (level, method, device) cell
# --------------------------------------------------------------------------- #
def run_cell(
    *,
    level: str,
    method: str,
    spec: Mapping[str, Any],
    target_scene: ContinuousScene,
    init_scene: ContinuousScene,
    gt_arrays: dict[str, np.ndarray],
    batch: SmokeBatch,
    oracle_renderer,
    cfg: Mapping[str, Any],
    template: FollowupConfig,
    fallbacks: FallbackLog,
) -> dict[str, Any]:
    """Train one cell on one device, then grade it with the CPU float64 oracle."""
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    device_key, device, dtype = str(spec["key"]), str(spec["device"]), str(spec["dtype"])
    policy = DevicePolicy(device=device, dtype=dtype,
                          sync_every=int(cfg.get("sync_every", 1)))
    policy.resolve()                     # raises if the device is not really usable
    backend = DeviceBackend.create(device, dtype, fallbacks=fallbacks)
    run_cfg = replace(template, method=str(method), dtype=dtype)
    renderer = _train_renderer(cfg, backend)
    residency = build_resident_batch(batch, policy, target_override=gt_arrays)
    pixel_ids = np.asarray(batch.pixel_ids, dtype=np.int64)
    shape = (int(batch.shape[0]), int(batch.shape[1]))
    record: dict[str, Any] = {
        "cell": f"{level}|{method}",
        "level": str(level),
        "method": str(method),
        "device_key": device_key,
        "device": device,
        "dtype": dtype,
        "role": str(spec.get("role", "experiment")),
        "status": "running",
        "started_at": started_at,
        "config": run_cfg.as_dict(),
        "renderer": renderer.describe(),
        "renderer_mode": str(run_cfg.train_mode),
        "residency": residency.summary(),
    }
    _log(f"phase46: cell {level}/{method} on {device_key} "
         f"(iterations={run_cfg.iterations}, rays={batch.n_rays}, prims={init_scene.n_primitives})")
    try:
        set_seed(int(dict(cfg.get("seeds", {})).get("global", 0)))

        # ---- iteration-1 probe: gradient direction + first optimiser state ----
        probe_started = time.perf_counter()
        with _AdamSpy() as probe_spy:
            probe_run = train_resident(init_scene, residency,
                                       replace(run_cfg, iterations=1), renderer, policy)
        backend.synchronize()
        probe_seconds = float(time.perf_counter() - probe_started)
        probe_grads = _grad_vectors(probe_run.model)
        probe_grad_vector = _concat(probe_grads)
        probe_state = _describe_optimizer(probe_spy.last, probe_run.model)

        # ---- the real cell ----
        backend.synchronize()
        reset_memory_peaks(policy)
        train_started = time.perf_counter()
        with _AdamSpy() as spy:
            run = train_resident(init_scene, residency, run_cfg, renderer, policy)
        backend.synchronize()
        train_seconds = float(time.perf_counter() - train_started)
        peak_mb, peak_method = peak_memory_mb(policy)
        optimizer_state = _describe_optimizer(spy.last, run.model)

        # ---- oracle evaluation on the host ----
        model_host = to_host_model(run.model)
        eval_started = time.perf_counter()
        metrics = evaluate_model(
            model_host, oracle_renderer, gt_arrays, target_scene, shape, pixel_ids,
            list(target_scene.rays), mode="exact", per_prim_points=120,
        )
        eval_seconds = float(time.perf_counter() - eval_started)

        thickness = _thickness_stats(model_host)
        init_model = FollowupModel(init_scene, str(method),
                                   str(dict(cfg.get("train", {})).get("appearance", "constant")),
                                   replace(run_cfg, iterations=0))
        initial_vectors = _model_vectors(init_model)
        final_vectors = _model_vectors(model_host)
        delta_vectors = {key: final_vectors[key] - initial_vectors[key]
                         for key in final_vectors if key in initial_vectors}
        delta_vector = _concat(delta_vectors)
        param_delta = {
            "norm": float(np.linalg.norm(delta_vector)) if delta_vector.size else float("nan"),
            "max_abs": float(np.max(np.abs(delta_vector))) if delta_vector.size else float("nan"),
            "nonzero_fraction": float(np.mean(delta_vector != 0.0)) if delta_vector.size else float("nan"),
            "per_tensor": {key: float(np.linalg.norm(value)) if value.size else 0.0
                           for key, value in delta_vectors.items()},
            "note": "final (host-cast) parameters minus the values the cell started from; "
                    "raw_h is frozen for FixedSurface/FixedVolume",
        }
        loss = _loss_summary(run.losses)
        nan_loss = int(sum(1 for value in run.losses if not math.isfinite(float(value))))
        nan_grad = int(sum(1 for value in run.grad_norms if not math.isfinite(float(value))))
        params_finite = bool(all(bool(np.all(np.isfinite(value)))
                                 for value in final_vectors.values()))
        record.update({
            "status": "completed",
            "iterations_planned": int(run_cfg.iterations),
            "iterations_run": int(run.iterations_run),
            "diverged": bool(run.diverged),
            "train_seconds": train_seconds,
            "seconds_per_iteration": float(train_seconds / max(int(run.iterations_run), 1)),
            "probe_seconds": probe_seconds,
            "eval_seconds": eval_seconds,
            "wall_seconds": float(probe_seconds + train_seconds + eval_seconds),
            "peak_memory_mb": float(peak_mb),
            "peak_memory_method": str(peak_method),
            "loss": loss,
            "loss_parts_last": dict(run.loss_parts[-1]) if run.loss_parts else {},
            "loss_parts_first": dict(run.loss_parts[0]) if run.loss_parts else {},
            "grad_iter1_norm": float(np.linalg.norm(probe_grad_vector))
            if probe_grad_vector.size else float("nan"),
            "grad_iter1_n": int(probe_grad_vector.size),
            "grad_iter1_per_tensor": {key: float(np.linalg.norm(value))
                                      for key, value in probe_grads.items()},
            "grad_norm_mean": float(np.mean(run.grad_norms)) if run.grad_norms else float("nan"),
            "grad_norm_max": float(np.max(run.grad_norms)) if run.grad_norms else float("nan"),
            "nan_count_loss": nan_loss,
            "nan_count_grad": nan_grad,
            "nan_count_eval": float(metrics.get("nan_count", float("nan"))),
            "params_finite": params_finite,
            "parameter_counts": dict(run.parameter_counts),
            "reference_parameter_counts": dict(init_model.parameter_counts()),
            "optimizer_state": optimizer_state,
            "optimizer_state_iter1": probe_state,
            "thickness": thickness,
            "thickness_trajectory": list(run.thickness_trajectory),
            "param_delta": param_delta,
            "oracle": {
                "psnr": float(metrics.get("psnr", float("nan"))),
                "ssim": float(metrics.get("ssim", float("nan"))),
                "rgb_mse": float(metrics.get("rgb_mse", float("nan")),
                ),
                "alpha_error": float(metrics.get("alpha_error", float("nan"))),
                "depth_center_mae": float(metrics.get("depth_center_mae", float("nan"))),
                "depth_emission_mae": float(metrics.get("depth_emission_mae", float("nan"))),
                "normal_error_deg": float(metrics.get("normal_error_deg", float("nan"))),
                "chamfer": float(metrics.get("chamfer", float("nan"))),
                "coverage_fraction": float(metrics.get("coverage_fraction", float("nan"))),
                "quadrature_mean": float(metrics.get("quadrature_mean", float("nan"))),
                "mode": "exact",
                "renderer": oracle_renderer.describe(),
                "chamfer_source": "_chamfer_subsampled(max_points=2500, seed=12345) via "
                                  "training_regimes.evaluate_model",
                "note": "re-rendered with a CPU float64 exact renderer and graded against the "
                        "same float64 GT as the CPU reference cell",
            },
            "exchange_flips": int(run.exchange_flips),
            "host_syncs": int(run.host_syncs),
            "n_quadrature_total": float(run.n_quadrature_total),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        # the gradient vector itself is stored separately (numpy, not JSON-friendly
        # in a readable form); only the summary is written, the raw vectors live in
        # the parity step below
        record["_grad_iter1_vector"] = probe_grad_vector
        record["_param_delta_vector"] = delta_vector
        record["_loss_curve"] = loss["curve"]
        checks = {
            "loss_decreased": bool(math.isfinite(loss["last"]) and math.isfinite(loss["first"])
                                   and loss["last"] < loss["first"]),
            "no_nan": bool(nan_loss == 0 and nan_grad == 0 and params_finite),
            "params_updated": bool(math.isfinite(param_delta["max_abs"])
                                   and param_delta["max_abs"] > 0.0),
            "peak_memory_recorded": bool(math.isfinite(record["peak_memory_mb"])
                                         and record["peak_memory_mb"] > 0.0),
            "optimizer_moments_on_device": bool(
                optimizer_state.get("all_moments_on_parameter_device", False)),
            "iterations_complete": bool(int(run.iterations_run) == int(run_cfg.iterations)),
        }
        record["checks"] = checks
        _log(f"phase46: cell {level}/{method} {device_key} done: "
             f"loss {loss['first']:.4f}->{loss['last']:.4f} "
             f"psnr {record['oracle']['psnr']:.2f} dB "
             f"{record['seconds_per_iteration']:.3f} s/iter "
             f"peak {record['peak_memory_mb']:.1f} MB "
             f"diverged={record['diverged']} nan={nan_loss}")
        return record
    except Exception as exc:  # recorded, never hidden
        message = f"{type(exc).__name__}: {exc}"
        fallbacks.record(when=f"exp46.cell[{level}|{method}|{device_key}]",
                         requested=f"{device}:{dtype}", taken="none",
                         reason=message, ok=False)
        record.update({
            "status": "failed",
            "error": message,
            "traceback": traceback.format_exc(),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        record["checks"] = {"cell_ran": False}
        _log(f"phase46: cell {level}/{method} on {device_key} FAILED: {message}")
        return record


# --------------------------------------------------------------------------- #
# parity between the two members of a pair
# --------------------------------------------------------------------------- #
def _parity(cpu: Mapping[str, Any], xpu: Mapping[str, Any], tol: Mapping[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {
        "cell": cpu.get("cell"),
        "level": cpu.get("level"),
        "method": cpu.get("method"),
        "cpu_status": cpu.get("status"),
        "xpu_status": xpu.get("status"),
    }
    if cpu.get("status") != "completed" or xpu.get("status") != "completed":
        record.update({"status": "incomplete",
                       "note": "one member of the pair did not complete; parity is not defined"})
        return record

    cpu_loss = np.asarray(cpu["_loss_curve"], dtype=np.float64)
    xpu_loss = np.asarray(xpu["_loss_curve"], dtype=np.float64)
    n = int(min(cpu_loss.size, xpu_loss.size))
    cpu_curve, xpu_curve = cpu_loss[:n], xpu_loss[:n]
    cpu_last = float(cpu_loss[-1]) if cpu_loss.size else float("nan")
    xpu_last = float(xpu_loss[-1]) if xpu_loss.size else float("nan")
    record.update({
        "status": "completed",
        "loss_curve_len": {"cpu": int(cpu_loss.size), "xpu": int(xpu_loss.size), "compared": n},
        "loss_curve_cosine": _cosine(cpu_curve, xpu_curve),
        "loss_curve_rel_l2": _rel_l2(cpu_curve, xpu_curve),
        "final_loss_cpu": cpu_last,
        "final_loss_xpu": xpu_last,
        "final_loss_abs_diff": float(abs(xpu_last - cpu_last)),
        "final_loss_rel_error": float(abs(xpu_last - cpu_last) / abs(cpu_last))
        if math.isfinite(cpu_last) and cpu_last != 0.0 else float("nan"),
        "psnr_cpu": float(cpu["oracle"]["psnr"]),
        "psnr_xpu": float(xpu["oracle"]["psnr"]),
        "psnr_gap_db": float(xpu["oracle"]["psnr"] - cpu["oracle"]["psnr"]),
        "psnr_gap_abs_db": float(abs(xpu["oracle"]["psnr"] - cpu["oracle"]["psnr"])),
        "depth_center_mae_diff": float(abs(xpu["oracle"]["depth_center_mae"]
                                           - cpu["oracle"]["depth_center_mae"])),
        "depth_emission_mae_diff": float(abs(xpu["oracle"]["depth_emission_mae"]
                                             - cpu["oracle"]["depth_emission_mae"])),
        "chamfer_diff": float(abs(xpu["oracle"]["chamfer"] - cpu["oracle"]["chamfer"])),
        "thickness_median_diff": float(abs(xpu["thickness"]["median"] - cpu["thickness"]["median"])),
        "gradient_cosine_it1": _cosine(cpu.get("_grad_iter1_vector"), xpu.get("_grad_iter1_vector")),
        "gradient_rel_l2_it1": _rel_l2(cpu.get("_grad_iter1_vector"), xpu.get("_grad_iter1_vector")),
        "param_delta_cosine": _cosine(cpu.get("_param_delta_vector"), xpu.get("_param_delta_vector")),
        "param_delta_rel_l2": _rel_l2(cpu.get("_param_delta_vector"), xpu.get("_param_delta_vector")),
        "seconds_per_iteration_cpu": float(cpu["seconds_per_iteration"]),
        "seconds_per_iteration_xpu": float(xpu["seconds_per_iteration"]),
        "peak_memory_cpu_mb": float(cpu["peak_memory_mb"]),
        "peak_memory_xpu_mb": float(xpu["peak_memory_mb"]),
    })
    surface_only = str(cpu.get("method")) in ("FixedSurface", "FixedVolume")
    psnr_bound = float(tol.get("psnr_gap_db_max_surface_only", 1.5) if surface_only
                       else tol.get("psnr_gap_db_max", 1.0))
    checks = {
        "psnr_gap_within_tolerance": bool(math.isfinite(record["psnr_gap_abs_db"])
                                          and record["psnr_gap_abs_db"] <= psnr_bound),
        "loss_curve_cosine_ok": bool(math.isfinite(record["loss_curve_cosine"])
                                     and record["loss_curve_cosine"]
                                     >= float(tol.get("loss_curve_cosine_min", 0.99))),
        "final_loss_rel_error_ok": bool(math.isfinite(record["final_loss_rel_error"])
                                        and record["final_loss_rel_error"]
                                        <= float(tol.get("final_loss_rel_error_max", 0.05))),
        "depth_mae_gap_ok": bool(math.isfinite(record["depth_center_mae_diff"])
                                 and record["depth_center_mae_diff"]
                                 <= float(tol.get("depth_mae_abs_diff_max", 0.01))),
        "chamfer_gap_ok": bool(math.isfinite(record["chamfer_diff"])
                               and record["chamfer_diff"]
                               <= float(tol.get("chamfer_abs_diff_max", 0.01))),
        "gradient_cosine_ok": bool(math.isfinite(record["gradient_cosine_it1"])
                                   and record["gradient_cosine_it1"]
                                   >= float(tol.get("gradient_cosine_it1_min", 0.99))),
        "param_delta_cosine_ok": bool(math.isfinite(record["param_delta_cosine"])
                                      and record["param_delta_cosine"]
                                      >= float(tol.get("parameter_delta_cosine_min", 0.95))),
    }
    record["psnr_tolerance_db"] = psnr_bound
    record["checks"] = checks
    return record


# --------------------------------------------------------------------------- #
# acceptance
# --------------------------------------------------------------------------- #
def _acceptance(
    cells: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    tol = dict(cfg.get("tolerances", {}))
    completed = [cell for cell in cells if cell.get("status") == "completed"]
    failed = [cell for cell in cells if cell.get("status") != "completed"]
    xpu_cells = [cell for cell in completed if cell["device"] == "xpu"]
    cpu_cells = [cell for cell in completed if cell["device"] == "cpu"]
    ct_cells = [cell for cell in completed if cell["method"] == "ContinuousThickness"]
    interior_min = float(tol.get("thickness_interior_fraction_min", 0.10))

    items: dict[str, Any] = {}

    def add(key: str, passed: bool, detail: Any) -> None:
        items[key] = {"pass": bool(passed), "detail": detail}

    add("all_cells_completed", not failed,
        {"failed_cells": [f"{cell['cell']}|{cell['device_key']}" for cell in failed]})

    loss_bad = [f"{cell['cell']}|{cell['device_key']}" for cell in completed
                if not cell["checks"].get("loss_decreased", False)]
    add("loss_decreases_every_cell_both_devices",
        bool(completed) and not loss_bad and not failed,
        {"n_cells": len(completed), "violations": loss_bad,
         "worst_decrease_ratio": min(
             [float(cell["loss"]["decrease_ratio"]) for cell in completed
              if math.isfinite(float(cell["loss"]["decrease_ratio"]))],
             default=float("nan"))})

    nan_bad = [f"{cell['cell']}|{cell['device_key']}" for cell in completed
               if not cell["checks"].get("no_nan", False)]
    add("no_nan_both_devices", bool(completed) and not nan_bad,
        {"violations": nan_bad,
         "max_nan_loss": max((int(cell["nan_count_loss"]) for cell in completed), default=0),
         "max_nan_grad": max((int(cell["nan_count_grad"]) for cell in completed), default=0)})

    update_bad = [f"{cell['cell']}|{cell['device_key']}" for cell in completed
                  if not cell["checks"].get("params_updated", False)]
    add("parameters_update_both_devices", bool(completed) and not update_bad,
        {"violations": update_bad,
         "min_max_abs_delta": min((float(cell["param_delta"]["max_abs"]) for cell in completed),
                                  default=float("nan"))})

    pair_complete = bool(pairs) and all(pair.get("status") == "completed" for pair in pairs)
    gaps = [float(pair["psnr_gap_abs_db"]) for pair in pairs if pair.get("status") == "completed"]
    gap_bad = [f"{pair['cell']}" for pair in pairs if pair.get("status") == "completed"
               and not pair["checks"].get("psnr_gap_within_tolerance", False)]
    add("xpu_cpu_oracle_psnr_close", pair_complete and not gap_bad,
        {"n_pairs": len(pairs), "max_gap_db": max(gaps) if gaps else float("nan"),
         "tolerance_db_surface_only": float(tol.get("psnr_gap_db_max_surface_only", 1.5)),
         "tolerance_db_learnable": float(tol.get("psnr_gap_db_max", 1.0)),
         "violations": gap_bad})

    ct_interior = {f"{cell['cell']}|{cell['device_key']}": float(cell["thickness"]["interior_fraction"])
                   for cell in ct_cells}
    ct_bad = [key for key, value in ct_interior.items() if not (value >= interior_min)]
    add("continuous_thickness_not_collapsed",
        bool(ct_cells) and not ct_bad,
        {"interior_fraction_min_required": interior_min,
         "cells": {f"{cell['cell']}|{cell['device_key']}": {
             "interior_fraction": float(cell["thickness"]["interior_fraction"]),
             "floor_fraction": float(cell["thickness"]["floor_fraction"]),
             "cap_fraction": float(cell["thickness"]["cap_fraction"]),
             "median": float(cell["thickness"]["median"]),
         } for cell in ct_cells},
         "violations": ct_bad})

    peak_bad = [f"{cell['cell']}|{cell['device_key']}" for cell in xpu_cells
                if not cell["checks"].get("peak_memory_recorded", False)]
    add("xpu_peak_memory_recorded", bool(xpu_cells) and not peak_bad,
        {"measurement": xpu_cells[0]["peak_memory_method"] if xpu_cells else None,
         "max_peak_mb": max((float(cell["peak_memory_mb"]) for cell in xpu_cells),
                            default=float("nan")),
         "violations": peak_bad})

    moments_bad = [f"{cell['cell']}|{cell['device_key']}" for cell in xpu_cells
                   if not cell["checks"].get("optimizer_moments_on_device", False)]
    add("xpu_optimizer_moments_on_device", bool(xpu_cells) and not moments_bad,
        {"violations": moments_bad,
         "device_summary": xpu_cells[0]["optimizer_state"].get("device_summary", {})
         if xpu_cells else {}})

    parity_checks = ("loss_curve_cosine_ok", "final_loss_rel_error_ok", "depth_mae_gap_ok",
                     "chamfer_gap_ok", "gradient_cosine_ok", "param_delta_cosine_ok")
    parity_bad = [f"{pair['cell']}:{name}" for pair in pairs if pair.get("status") == "completed"
                  for name in parity_checks if not pair["checks"].get(name, False)]
    add("device_parity_metrics_within_tolerance", pair_complete and not parity_bad,
        {"violations": parity_bad,
         "min_gradient_cosine": min((float(pair["gradient_cosine_it1"]) for pair in pairs
                                     if pair.get("status") == "completed" and
                                     math.isfinite(float(pair["gradient_cosine_it1"]))),
                                    default=float("nan")),
         "min_loss_curve_cosine": min((float(pair["loss_curve_cosine"]) for pair in pairs
                                       if pair.get("status") == "completed" and
                                       math.isfinite(float(pair["loss_curve_cosine"]))),
                                      default=float("nan"))})

    # The surface limit (FixedSurface, h = 1e-4) is numerically the hardest case
    # for float32 (q2 ~ 1/h^2).  Splitting the parity verdict makes it visible
    # which half of the matrix passes and which one is a precision limit.
    nonsurface_pairs = [pair for pair in pairs if pair.get("status") == "completed"
                        and str(pair.get("method")) not in ("FixedSurface",)]
    surface_pairs = [pair for pair in pairs if pair.get("status") == "completed"
                     and str(pair.get("method")) == "FixedSurface"]
    for name, subset in (("device_parity_nonsurface_cells", nonsurface_pairs),
                         ("device_parity_surface_limit_cells", surface_pairs)):
        bad = [f"{pair['cell']}:{check}" for pair in subset
               for check in parity_checks if not pair["checks"].get(check, False)]
        add(name, bool(subset) and not bad,
            {"n_pairs": len(subset), "violations": bad,
             "psnr_gap_abs_db": [float(pair["psnr_gap_abs_db"]) for pair in subset],
             "gradient_cosine_it1": [float(pair["gradient_cosine_it1"]) for pair in subset],
             "param_delta_cosine": [float(pair["param_delta_cosine"]) for pair in subset],
             "note": ("h = 1e-4 surface limit: q2 ~ 1/h^2 makes the float32 slab "
                      "integrand ill-conditioned; measured by the render-precision probe")
             if name == "device_parity_surface_limit_cells" else
             ("FixedVolume / ContinuousThickness: the same matrix, float32 is "
              "comfortable here")})

    all_pass = all(bool(item["pass"]) for item in items.values())
    return {
        "items": items,
        "all_pass": all_pass,
        "failures": [f"{key}: {item['detail']}" for key, item in items.items()
                     if not item["pass"]],
        "n_cells_completed": len(completed),
        "n_cells_failed": len(failed),
        "n_pairs_completed": sum(1 for pair in pairs if pair.get("status") == "completed"),
    }


# --------------------------------------------------------------------------- #
# outputs
# --------------------------------------------------------------------------- #
def write_csv(path: Path, cells: Sequence[Mapping[str, Any]]) -> None:
    rows: list[dict[str, Any]] = []
    for cell in cells:
        if cell.get("status") != "completed":
            row = {"level": cell.get("level"), "method": cell.get("method"),
                   "device": cell.get("device"), "dtype": cell.get("dtype"),
                   "status": cell.get("status"),
                   "error": cell.get("error", "")}
            rows.append({**{column: "" for column in CSV_COLUMNS}, **row})
            continue
        oracle = cell["oracle"]
        thickness = cell["thickness"]
        loss = cell["loss"]
        row = {
            "level": cell["level"],
            "method": cell["method"],
            "device": cell["device"],
            "dtype": cell["dtype"],
            "status": cell["status"],
            "iterations_run": int(cell["iterations_run"]),
            "diverged": bool(cell["diverged"]),
            "loss_first": float(loss["first"]),
            "loss_last": float(loss["last"]),
            "loss_min": float(loss["min"]),
            "loss_decrease_ratio": float(loss["decrease_ratio"]),
            "nan_count_loss": int(cell["nan_count_loss"]),
            "psnr_oracle": float(oracle["psnr"]),
            "depth_center_mae": float(oracle["depth_center_mae"]),
            "depth_emission_mae": float(oracle["depth_emission_mae"]),
            "normal_error_deg": float(oracle["normal_error_deg"]),
            "chamfer": float(oracle["chamfer"]),
            "thickness_min": float(thickness["min"]),
            "thickness_median": float(thickness["median"]),
            "thickness_max": float(thickness["max"]),
            "thickness_floor_fraction": float(thickness["floor_fraction"]),
            "thickness_cap_fraction": float(thickness["cap_fraction"]),
            "peak_memory_mb": float(cell["peak_memory_mb"]),
            "peak_memory_method": str(cell["peak_memory_method"]),
            "train_seconds": float(cell["train_seconds"]),
            "seconds_per_iteration": float(cell["seconds_per_iteration"]),
            "grad_iter1_norm": float(cell["grad_iter1_norm"]),
            "optimizer_moment_device": ";".join(
                f"{key}={','.join(values)}"
                for key, values in cell["optimizer_state"].get("device_summary", {}).items()),
            "param_delta_max_abs": float(cell["param_delta"]["max_abs"]),
            "param_delta_norm": float(cell["param_delta"]["norm"]),
            "params_updated": bool(cell["checks"].get("params_updated", False)),
            "loss_decreased": bool(cell["checks"].get("loss_decreased", False)),
            "no_nan": bool(cell["checks"].get("no_nan", False)),
        }
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False, encoding="utf-8")
    _log(f"phase46: wrote {path} ({len(frame)} rows)")


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "nan"
    return f"{number:.{digits}f}"


def _fmt_sci(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(number):
        return "nan"
    if number == 0.0:
        return "0"
    return f"{number:.{digits}e}"


def _markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def write_markdown(
    path: Path, payload: Mapping[str, Any], cells: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
) -> None:
    environment = payload["environment"]
    scenario = payload["scenario"]
    acceptance = payload["acceptance"]
    lines: list[str] = []
    lines.append("# Phase 46 - XPU training smoke test")
    lines.append("")
    lines.append(f"* status: **{payload['status']}**")
    lines.append(f"* generated: {payload['generated_at']}")
    lines.append(f"* torch: `{payload['torch_version']}`")
    lines.append(f"* XPU device: `{payload['device_name']}` "
                 f"(driver {environment.get('xpu_driver_version')}, "
                 f"{_fmt(environment.get('xpu_total_memory_mb'), 0)} MB, "
                 f"has_fp64={environment.get('xpu_has_fp64')})")
    lines.append(f"* CPU: `{environment.get('cpu_name')}` "
                 f"({environment.get('torch_num_threads')} torch threads)")
    lines.append(f"* config: `{payload['config_path']}`")
    lines.append("")
    lines.append("## What was run")
    lines.append("")
    lines.append(f"* {scenario['n_primitives']} primitives, "
                 f"{scenario['resolution'][0]}x{scenario['resolution'][1]} "
                 f"({scenario['n_rays']} rays), {scenario['iterations']} iterations")
    lines.append(f"* overlap levels: {', '.join(scenario['levels'])}")
    lines.append(f"* methods: {', '.join(scenario['methods'])}")
    lines.append(f"* training loop: `eggs_proto.dtu_device.train_resident` "
                 f"(mirror of `training_regimes.train_followup`)")
    lines.append(f"* training renderer: `{scenario['train_renderer']['mode']}`, "
                 f"node_count={scenario['train_renderer']['node_count']}, "
                 f"tail_correction={scenario['train_renderer']['tail_correction']}, "
                 f"max_active={scenario['train_renderer']['max_active']}")
    lines.append(f"* loss regime: `{scenario['loss'].get('regime', 'photo_depth_normal')}` "
                 f"(w_photometric={scenario['loss']['w_photometric']}, "
                 f"w_depth={scenario['loss']['w_depth']}, "
                 f"w_normal={scenario['loss']['w_normal']})")
    lines.append(f"* targets and GT: one CPU float64 exact render of the synthetic target "
                 f"scene per overlap level ({len(scenario['levels'])} renders, "
                 f"{_fmt(scenario['gt_seconds'], 2)} s total)")
    lines.append("* grading: every trained model re-rendered on the host with a CPU float64 "
                 "exact-path renderer and scored against that same GT")
    lines.append("")
    lines.append("## Acceptance")
    lines.append("")
    lines.append(f"**verdict: {'PASS' if acceptance['all_pass'] else 'FAIL'}** "
                 f"({acceptance['n_cells_completed']}/{len(cells)} cells completed, "
                 f"{acceptance['n_pairs_completed']}/{len(pairs)} pairs complete)")
    lines.append("")
    acceptance_rows = []
    for key, item in acceptance["items"].items():
        acceptance_rows.append([key, "PASS" if item["pass"] else "FAIL",
                                json.dumps(_jsonable(item["detail"]), ensure_ascii=False)[:400]])
    lines.extend(_markdown_table(["acceptance item", "verdict", "evidence"], acceptance_rows))
    lines.append("")

    # ---- pair matrix: training side ---------------------------------------
    by_cell: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for cell in cells:
        key = (str(cell["level"]), str(cell["method"]))
        by_cell.setdefault(key, {})[str(cell["device"])] = cell
    lines.append("## The 9-cell matrix - training side")
    lines.append("")
    lines.append("CPU float64 (reference) vs XPU float32 (experiment); identical scene, "
                 "initialisation, targets, seed and renderer spec per pair.")
    lines.append("")
    rows = []
    for pair in pairs:
        level, method = str(pair["level"]), str(pair["method"])
        cpu = by_cell[(level, method)].get("cpu", {})
        xpu = by_cell[(level, method)].get("xpu", {})
        if cpu.get("status") != "completed" or xpu.get("status") != "completed":
            rows.append([f"{level}/{method}", cpu.get("status", "?"), xpu.get("status", "?"),
                         "n/a", "n/a", "n/a", "n/a"])
            continue
        rows.append([
            f"{level}/{method}",
            f"{_fmt(cpu['loss']['first'], 4)} -> {_fmt(cpu['loss']['last'], 4)}",
            f"{_fmt(xpu['loss']['first'], 4)} -> {_fmt(xpu['loss']['last'], 4)}",
            f"{_fmt(cpu['seconds_per_iteration'], 4)} / {_fmt(xpu['seconds_per_iteration'], 4)}",
            f"{_fmt(cpu['peak_memory_mb'], 1)} / {_fmt(xpu['peak_memory_mb'], 1)}",
            " / ".join(f"{key}={','.join(values) or 'n/a'}"
                       for key, values in xpu["optimizer_state"].get("device_summary", {}).items()),
            "PASS" if xpu["checks"].get("params_updated") else "FAIL",
        ])
    lines.extend(_markdown_table(
        ["cell", "CPU loss first->last", "XPU loss first->last", "s/iter CPU/XPU",
         "peak MB CPU/XPU", "XPU optimizer moments", "params updated"], rows))
    lines.append("")

    # ---- pair matrix: quality side ---------------------------------------
    lines.append("## The 9-cell matrix - oracle quality side")
    lines.append("")
    lines.append("PSNR / depth MAE / Chamfer / thickness are all measured after moving the "
                 "trained parameters back to the host and re-rendering with the CPU float64 "
                 "exact renderer against the shared GT.  Chamfer is "
                 "`_chamfer_subsampled(max_points=2500)`, trained scene vs target scene.")
    lines.append("")
    rows = []
    for pair in pairs:
        level, method = str(pair["level"]), str(pair["method"])
        cpu = by_cell[(level, method)].get("cpu", {})
        xpu = by_cell[(level, method)].get("xpu", {})
        if cpu.get("status") != "completed" or xpu.get("status") != "completed":
            rows.append([f"{level}/{method}", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a"])
            continue
        rows.append([
            f"{level}/{method}",
            f"{_fmt(cpu['oracle']['psnr'], 3)} / {_fmt(xpu['oracle']['psnr'], 3)}",
            f"{_fmt(pair['psnr_gap_db'], 3)}",
            f"{_fmt(cpu['oracle']['depth_center_mae'], 4)} / "
            f"{_fmt(xpu['oracle']['depth_center_mae'], 4)}",
            f"{_fmt(cpu['oracle']['chamfer'], 5)} / {_fmt(xpu['oracle']['chamfer'], 5)}",
            f"{_fmt(cpu['thickness']['median'], 4)} / {_fmt(xpu['thickness']['median'], 4)}",
            f"{_fmt(cpu['thickness']['interior_fraction'], 2)} / "
            f"{_fmt(xpu['thickness']['interior_fraction'], 2)}",
        ])
    lines.extend(_markdown_table(
        ["cell", "oracle PSNR dB CPU/XPU", "PSNR gap dB", "depth MAE CPU/XPU",
         "Chamfer CPU/XPU", "thickness median CPU/XPU", "interior frac CPU/XPU"], rows))
    lines.append("")

    # ---- parity -----------------------------------------------------------
    lines.append("## Device parity (CPU float64 vs XPU float32)")
    lines.append("")
    rows = []
    for pair in pairs:
        if pair.get("status") != "completed":
            rows.append([str(pair["cell"]), "incomplete", "n/a", "n/a", "n/a", "n/a",
                         "n/a", "n/a"])
            continue
        rows.append([
            f"{pair['level']}/{pair['method']}",
            _fmt(pair["loss_curve_cosine"], 5),
            _fmt(pair["loss_curve_rel_l2"], 3),
            _fmt(pair["final_loss_rel_error"], 4),
            _fmt(pair["psnr_gap_db"], 3),
            _fmt(pair["gradient_cosine_it1"], 5),
            _fmt(pair["param_delta_cosine"], 5),
            _fmt(pair["seconds_per_iteration_xpu"], 4),
        ])
    lines.extend(_markdown_table(
        ["cell", "loss-curve cosine", "loss-curve rel L2", "final-loss rel err",
         "PSNR gap dB", "iter-1 grad cosine", "param-delta cosine", "XPU s/iter"], rows))
    lines.append("")

    # ---- thickness --------------------------------------------------------
    # ---- render-precision probe -----------------------------------------
    probe_records = payload.get("precision_probe") or []
    if probe_records:
        lines.append("## Why the surface limit loses parity (render-precision probe)")
        lines.append("")
        lines.append("The *untouched initialisation* is rendered at identical parameters on CPU "
                     "float64 and XPU float32 (training renderer spec: fixed_node, 6 nodes, "
                     "same rays).  No optimiser is involved, so any gap below is the float32 "
                     "renderer's own error at those parameters.  The surface limit is "
                     "ill-conditioned in float32 because the ray parameters carry `1/h^2` "
                     "(`beta ~ h`): at h = 1e-4 the slab integrand's exponent amplifies rounding.")
        lines.append("")
        rows = []
        for record in probe_records:
            for case in record.get("cases", []):
                diff = case.get("xpu_vs_cpu_f64")
                if not diff:
                    rows.append([str(record["level"]), str(case.get("label")),
                                 "n/a", "n/a", "n/a", "n/a", "n/a"])
                    continue
                rows.append([
                    str(record["level"]),
                    f"{case['label']} (h={float(case['h']):.1e})",
                    _fmt_sci(diff["color"]["rel_l2"]),
                    _fmt_sci(diff["color"]["max_abs"]),
                    _fmt_sci(diff["transmittance"]["rel_l2"]),
                    _fmt_sci(diff["depth_emission"]["rel_l2"]),
                    _fmt_sci(diff["normal"]["rel_l2"]),
                ])
        lines.extend(_markdown_table(
            ["level", "thickness regime", "color rel L2", "color max abs",
             "transmittance rel L2", "depth rel L2", "normal rel L2"], rows))
        lines.append("")

    lines.append("## Thickness statistics (ContinuousThickness must not collapse)")
    lines.append("")
    rows = []
    for cell in cells:
        if cell["method"] != "ContinuousThickness" or cell.get("status") != "completed":
            continue
        thickness = cell["thickness"]
        rows.append([
            cell["device_key"], cell["level"],
            _fmt(thickness["min"], 5), _fmt(thickness["median"], 5),
            _fmt(thickness["max"], 5),
            _fmt(thickness["floor_fraction"], 3), _fmt(thickness["cap_fraction"], 3),
            _fmt(thickness["interior_fraction"], 3),
            "PASS" if thickness["interior_fraction"] >= 0.10 else "FAIL",
        ])
    lines.extend(_markdown_table(
        ["device", "level", "h min", "h median", "h max", "floor frac", "cap frac",
         "interior frac", "no-collapse"], rows))
    lines.append("")

    # ---- failures / deviations -------------------------------------------
    lines.append("## Failures, fallbacks and deviations")
    lines.append("")
    acceptance_failures = payload.get("acceptance", {}).get("failures") or []
    if acceptance_failures:
        lines.append("**Acceptance items that FAILED** (the measured number is kept as-is; the "
                     "tolerance was written before the run and is not edited):")
        lines.append("")
        for failure in acceptance_failures:
            lines.append(f"* {failure}")
        lines.append("")
    fallbacks = payload.get("fallbacks", {})
    if fallbacks.get("n_fallbacks", 0) == 0:
        lines.append("* no CPU fallback and no failed cell: every XPU member ran on the device.")
    else:
        for entry in fallbacks.get("fallbacks", []):
            lines.append(f"* `{entry['when']}`: requested {entry['requested']} -> "
                         f"taken {entry['taken']} ({entry['reason']})")
    for note in payload.get("deviations", []):
        lines.append(f"* {note}")
    lines.append("")
    lines.append("## Notes / measurement caveats")
    lines.append("")
    for note in payload.get("notes", []):
        lines.append(f"* {note}")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for key, value in payload.get("artifacts", {}).items():
        lines.append(f"* {key}: `{value}`")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    _log(f"phase46: wrote {path}")


def write_figure(path: Path, cells: Sequence[Mapping[str, Any]],
                 pairs: Sequence[Mapping[str, Any]], scenario: Mapping[str, Any]) -> None:
    levels = list(scenario["levels"])
    methods = list(scenario["methods"])
    by_cell: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for cell in cells:
        by_cell.setdefault((str(cell["level"]), str(cell["method"])), {})[str(cell["device"])] = cell
    figure, axes = plt.subplots(len(levels), len(methods),
                                figsize=(4.1 * len(methods), 3.0 * len(levels)),
                                layout="constrained")
    axes = np.atleast_2d(axes)
    for row, level in enumerate(levels):
        for col, method in enumerate(methods):
            axis = axes[row, col]
            cpu = by_cell.get((level, method), {}).get("cpu", {})
            xpu = by_cell.get((level, method), {}).get("xpu", {})
            plotted = False
            for cell, label, style in ((cpu, "CPU float64", "-"), (xpu, "XPU float32", "--")):
                if cell.get("status") != "completed" or not cell["loss"]["curve"]:
                    continue
                curve = np.asarray(cell["loss"]["curve"], dtype=np.float64)
                axis.plot(np.arange(1, curve.size + 1), curve, style, lw=1.4,
                          label=f"{label} (last {curve[-1]:.3f})")
                plotted = True
            axis.set_title(f"{level} / {method}", fontsize=9)
            axis.set_xlabel("iteration", fontsize=8)
            axis.set_ylabel("training loss", fontsize=8)
            axis.set_yscale("log")
            axis.grid(alpha=0.3, which="both")
            axis.tick_params(labelsize=7)
            if not plotted:
                axis.text(0.5, 0.5, cell.get("status", "no run"), ha="center",
                          transform=axis.transAxes, fontsize=8)
            if row == 0 and col == 0:
                axis.legend(fontsize=6, loc="best")
    figure.suptitle("Phase 46 loss curves - CPU float64 (solid) vs XPU float32 (dashed)",
                    fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)
    _log(f"phase46: wrote {path}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir or cfg.get("results_dir") or DEFAULT_RESULTS)
    out_dir.mkdir(parents=True, exist_ok=True)
    fallbacks = FallbackLog(str(out_dir / "fallback_log.json"))

    deviations: list[str] = []
    train_cfg = dict(cfg.get("train", {}))
    iterations = int(args.iterations if args.iterations is not None
                     else train_cfg.get("iterations", 20))
    if args.iterations is not None:
        deviations.append(f"train.iterations overridden to {iterations} from the command line")
    methods = [str(v) for v in (args.methods.split(",") if args.methods
                                else train_cfg.get("methods", []))]
    scene_cfg = dict(cfg.get("scene", {}))
    levels = [str(v) for v in (args.levels.split(",") if args.levels
                               else scene_cfg.get("overlap_levels", []))]
    specs = _device_specs(cfg)
    if args.devices:
        wanted = {value.strip() for value in args.devices.split(",")}
        specs = [spec for spec in specs if spec["key"] in wanted]
        deviations.append(f"device keys restricted to {sorted(wanted)} from the command line")
    if not methods:
        raise ValueError("no methods configured")
    if not levels:
        raise ValueError("no overlap levels configured")

    device_info = device_report(DevicePolicy(device="cpu", dtype="float64"))
    xpu_available = bool(DeviceBackend.backend_is_available("xpu"))
    device_name = ""
    if xpu_available:
        device_name = str(torch.xpu.get_device_name(0))
    if not xpu_available and bool(cfg.get("require_xpu", True)):
        fallbacks.record(when="exp46.startup", requested="xpu:float32", taken="none",
                         reason=f"torch.xpu.is_available() is False (torch {torch.__version__})",
                         ok=False)
        deviations.append("XPU is not available: no XPU member could run; the CPU reference "
                          "cells alone cannot answer the Phase 46 question")
        specs = [spec for spec in specs if spec["device"] == "cpu"] or specs

    _log("=" * 78)
    _log("Phase 46 - XPU training smoke test")
    _log("=" * 78)
    _log(f"torch={torch.__version__} xpu_available={xpu_available} device={device_name or 'n/a'}")
    _log(f"cells: {len(levels)} levels x {len(methods)} methods x {len(specs)} devices "
         f"= {len(levels) * len(methods) * len(specs)}")
    for spec in specs:
        _log(f"  device member: {spec['key']} ({spec['device']}/{spec['dtype']}, {spec['role']})")

    scenario = {
        "n_primitives": int(scene_cfg.get("n_primitives", 100)),
        "resolution": [int(v) for v in scene_cfg.get("resolution", [16, 16])],
        "n_rays": int(scene_cfg.get("resolution", [16, 16])[0])
                  * int(scene_cfg.get("resolution", [16, 16])[1]),
        "iterations": iterations,
        "levels": levels,
        "methods": methods,
        "train_renderer": dict(dict(cfg.get("renderer", {})).get("train", {})),
        "oracle_renderer": dict(dict(cfg.get("renderer", {})).get("oracle", {})),
        "loss": dict(cfg.get("loss", {})),
        "optimizer": dict(cfg.get("optimizer", {})),
        "sync_every": int(cfg.get("sync_every", 1)),
        "seeds": dict(cfg.get("seeds", {})),
        "devices": specs,
        "steps": {
            "targets": "CPU float64 exact render of the synthetic target scene",
            "training": "eggs_proto.dtu_device.train_resident (resident batch/params, "
                        "device accumulators, one host sync per sync_every iterations)",
            "grading": "to_host_model -> CPU float64 exact render -> metrics vs the shared GT",
            "iteration1_probe": "one extra train_resident iteration from the same init "
                                "state, gradients read before/after the update for the "
                                "gradient-direction parity",
        },
    }

    templates = {method: replace(_followup_config(cfg, method, "float64"),
                                iterations=iterations)
                 for method in methods}
    oracle_renderer = _oracle_renderer(cfg)
    started = time.time()
    cells: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    gt_total_seconds = 0.0
    scene_records: list[dict[str, Any]] = []
    precision_records: list[dict[str, Any]] = []
    train_seconds_total = 0.0

    for level in levels:
        target_scene, init_scene, construction = _build_scene_pair(cfg, level)
        gt_arrays, gt_record = _ground_truth(target_scene, cfg)
        gt_total_seconds += float(gt_record["seconds"])
        scene_records.append({
            "level": str(level),
            "construction": construction,
            "ground_truth": gt_record,
            "rays": {"n_rays": int(len(target_scene.rays)),
                     "pixel_ids_unique": bool(
                         len({tuple(int(v) for v in ray.pixel_id)
                              for ray in target_scene.rays}) == len(target_scene.rays))},
        })
        _log(f"phase46: level {level} built: {construction['n_primitives']} prims, "
             f"{construction['n_rays']} rays, GT in {gt_record['seconds']:.2f}s "
             f"(nan={gt_record['nan_count']})")
        batch = _make_batch(target_scene)
        probe = precision_probe(str(level), init_scene, cfg, fallbacks)
        precision_records.append(probe)
        for case in probe["cases"]:
            if "xpu_vs_cpu_f64" in case:
                _log(f"phase46: precision probe {level}/{case['label']}: "
                     f"color rel L2 {case['xpu_vs_cpu_f64']['color']['rel_l2']:.2e}, "
                     f"transmittance rel L2 "
                     f"{case['xpu_vs_cpu_f64']['transmittance']['rel_l2']:.2e}")
        level_cells: dict[str, dict[str, Any]] = {}
        for method in methods:
            for spec in specs:
                cell = run_cell(level=str(level), method=str(method), spec=spec,
                                target_scene=target_scene, init_scene=init_scene,
                                gt_arrays=gt_arrays, batch=batch,
                                oracle_renderer=oracle_renderer, cfg=cfg,
                                template=templates[str(method)], fallbacks=fallbacks)
                cells.append(cell)
                level_cells[str(spec["key"])] = cell
                if cell.get("status") == "completed":
                    train_seconds_total += float(cell["train_seconds"])
            cpu_cell = level_cells.get("cpu_f64")
            xpu_cell = level_cells.get("xpu_f32")
            if cpu_cell is not None and xpu_cell is not None:
                pair = _parity(cpu_cell, xpu_cell, dict(cfg.get("tolerances", {})))
                pairs.append(pair)
                if pair.get("status") == "completed":
                    _log(f"phase46: parity {level}/{method}: loss-cos "
                         f"{pair['loss_curve_cosine']:.4f}, PSNR gap "
                         f"{pair['psnr_gap_db']:+.3f} dB, grad-cos "
                         f"{pair['gradient_cosine_it1']:.4f}, delta-cos "
                         f"{pair['param_delta_cosine']:.4f}")
                else:
                    _log(f"phase46: parity {level}/{method}: INCOMPLETE")

    elapsed = float(time.time() - started)
    acceptance = _acceptance(cells, pairs, cfg)

    # ---- assemble the record ---------------------------------------------
    expected_cells = len(levels) * len(methods) * len(specs)
    expected_pairs = len(levels) * len(methods) if {"cpu_f64", "xpu_f32"} <= {s["key"] for s in specs} else 0
    completed = sum(1 for cell in cells if cell.get("status") == "completed")
    status = "completed" if (completed == expected_cells and len(pairs) == expected_pairs) else "partial"
    if not xpu_available:
        status = "partial"

    payload: dict[str, Any] = {
        "experiment": "phase46_xpu_training_smoke",
        "phase": 46,
        "status": status,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config_path": str(args.config),
        "torch_version": str(torch.__version__),
        "device_name": device_name,
        "requested_device": "xpu",
        "xpu_available": xpu_available,
        "environment": {
            **device_info,
            "xpu_device_name": device_name or None,
            "xpu_total_memory_mb": (float(torch.xpu.get_device_properties(0).total_memory)
                                    / (1024.0 ** 2)) if xpu_available else None,
            "xpu_has_fp64": bool(getattr(torch.xpu.get_device_properties(0), "has_fp64", False))
            if xpu_available else None,
            "xpu_has_fp16": bool(getattr(torch.xpu.get_device_properties(0), "has_fp16", False))
            if xpu_available else None,
            "xpu_driver_version": str(getattr(torch.xpu.get_device_properties(0),
                                              "driver_version", "unknown"))
            if xpu_available else None,
            "peak_memory_measurement": {
                "cpu": "process peak working-set / peak RSS (monotone high-water mark)",
                "xpu": "torch.xpu.max_memory_allocated() (reserved peak recorded alongside)",
            },
            "cpu_name": platform.processor() or platform.machine(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "timing_measurement": "time.perf_counter() around train_resident with a device "
                                  "synchronise before and after the timed region",
            "gpu_shared_note": "the A750 may be shared with other agents; timings are wall-clock",
        },
        "scenario": {
            **scenario,
            "levels": levels,
            "methods": methods,
            "devices": specs,
            "gt_seconds": gt_total_seconds,
        },
        "scenes": scene_records,
        "precision_probe": precision_records,
        "cells": [{key: value for key, value in cell.items() if not key.startswith("_")}
                  for cell in cells],
        "parity": pairs,
        "acceptance": acceptance,
        "timing": {
            "wall_seconds": elapsed,
            "train_seconds_total": train_seconds_total,
            "gt_seconds_total": gt_total_seconds,
            "seconds_per_iteration": {
                cell["device_key"] + "|" + cell["cell"]: float(cell["seconds_per_iteration"])
                for cell in cells if cell.get("status") == "completed"
            },
            "note": "wall-clock under a potentially shared device",
        },
        "fallbacks": fallbacks.to_json_dict(),
        "deviations": deviations,
        "notes": [str(note) for note in cfg.get("notes", [])],
        "artifacts": {
            "record_json": str(out_dir / "training_smoke.json"),
            "gate_record_json": str(out_dir / GATE_RECORD),
            "table_csv": str(out_dir / "training_smoke.csv"),
            "report_md": str(out_dir / "training_smoke.md"),
            "loss_curves_png": str(out_dir / "training_loss_curves.png"),
            "fallback_log_json": str(out_dir / "fallback_log.json"),
        },
    }
    payload = _jsonable(payload)

    record_path = out_dir / "training_smoke.json"
    record_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    gate_path = out_dir / GATE_RECORD
    gate_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"phase46: wrote {record_path} and {gate_path} (status={status})")
    write_csv(out_dir / "training_smoke.csv", cells)
    write_markdown(out_dir / "training_smoke.md", payload, cells, pairs)
    if not args.skip_plots:
        write_figure(out_dir / "training_loss_curves.png", cells, pairs, scenario)
    fallbacks.write(str(out_dir / "fallback_log.json"),
                    header={"experiment": "phase46_xpu_training_smoke",
                            "requested_device": "xpu",
                            "device_name": device_name,
                            "torch_version": str(torch.__version__),
                            "status": status})
    _log(f"phase46: wrote {out_dir / 'fallback_log.json'} "
         f"({len(fallbacks)} fallback entries)")

    # ---- console summary --------------------------------------------------
    print()
    print("=" * 78)
    print(f"Phase 46 summary  (status: {status}, all acceptance: "
          f"{'PASS' if acceptance['all_pass'] else 'FAIL'})")
    print("=" * 78)
    for pair in pairs:
        if pair.get("status") != "completed":
            print(f"  {str(pair['cell']):28s}  INCOMPLETE")
            continue
        cpu = by_cell_lookup(cells, pair["level"], pair["method"], "cpu")
        xpu = by_cell_lookup(cells, pair["level"], pair["method"], "xpu")
        print(f"  {pair['level']+'/'+pair['method']:28s}  "
              f"loss {cpu['loss']['first']:.3f}->{cpu['loss']['last']:.3f} (cpu) | "
              f"{xpu['loss']['first']:.3f}->{xpu['loss']['last']:.3f} (xpu)  "
              f"PSNR {cpu['oracle']['psnr']:.2f}/{xpu['oracle']['psnr']:.2f} dB  "
              f"gap {pair['psnr_gap_db']:+.3f} dB  "
              f"grad-cos {pair['gradient_cosine_it1']:.4f}  "
              f"{xpu['seconds_per_iteration']:.3f} s/iter  "
              f"{xpu['peak_memory_mb']:.1f} MB")
    for key, item in acceptance["items"].items():
        print(f"  [{'PASS' if item['pass'] else 'FAIL'}] {key}")
    for failure in acceptance["failures"]:
        print(f"  failure: {failure[:200]}")
    print(f"  wall {elapsed:.1f}s, record {record_path}")
    print("=" * 78)

    if not xpu_available and bool(cfg.get("require_xpu", True)):
        return 2
    return 0 if acceptance["all_pass"] else 1


def by_cell_lookup(cells: Sequence[Mapping[str, Any]], level: Any, method: Any,
                   device: str) -> Mapping[str, Any]:
    for cell in cells:
        if str(cell.get("level")) == str(level) and str(cell.get("method")) == str(method) \
                and str(cell.get("device")) == str(device) and cell.get("status") == "completed":
            return cell
    return {"loss": {"first": float("nan"), "last": float("nan")},
            "oracle": {"psnr": float("nan")}, "seconds_per_iteration": float("nan"),
            "peak_memory_mb": float("nan")}


if __name__ == "__main__":
    raise SystemExit(main())
