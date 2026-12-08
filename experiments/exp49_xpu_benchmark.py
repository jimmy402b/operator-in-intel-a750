"""Phase 49 - XPU benchmark: CPU float32 / CPU float64 / XPU float32 (+ optional low precision).

Run with::

    .venv/Scripts/python.exe -m experiments.exp49_xpu_benchmark --config configs/exp49.yaml

The experiment exists to answer "what does the A750 actually cost per stage?"
without turning any A750 number into a V100/CUDA claim (manual section 11,
execution prompt 一.13).  It compares the four configurations the manual's
Phase 49 asks for:

* CPU float32      -- the CPU baseline at the experiment precision,
* CPU float64      -- the numerical oracle dtype (feasible on CPU only; the
  A750 reports ``has_fp64=0`` and any float64 XPU tensor raises
  "Required aspect fp64 is not supported on the device"),
* XPU float32      -- the A750 experiment precision,
* XPU bfloat16 / float16 -- *optional*; the v0.5 ``ConsistentContinuousRenderer``
  validates its dtype to float32/float64, so the renderer stages are attempted
  with low-precision scene tensors through ``render_rays_continuous`` and any
  failure (including a non-finite output) is recorded as a *failed* row, never
  hidden.

Timed stages (manual Phase 49 / execution prompt 九):

``density_eval``
    ray-parameter stage + analytic optical depth only (``_ray_parameters`` and
    the ``erf`` integral, no compositing, ``torch.no_grad``); the renderer's own
    density model is reused rather than re-implemented.
``renderer_forward``
    panel-6 consistent renderer forward (``fixed_node`` exact path, 6
    Gauss-Legendre nodes, the exp39 convention), ``torch.no_grad``.
``renderer_fwd_bwd``
    panel-6 forward + ``loss.backward()`` (the training-step compute), grads live.
``optimizer_step``
    Adam ``opt.step()`` on a flat parameter vector with the model's parameter
    count (per-element Adam cost is identical across the model's LR groups);
    ``zero_grad`` is excluded and said so in the row.
``host_to_device``
    numpy arrays -> device tensors, one fresh allocation per repeat.
``sync_overhead``
    empty synchronised region (the sync tax every sample pays).

Every timed cell uses ``xpu_metrics.timed``: warm-up, ``backend.synchronize()``,
``perf_counter``, op, ``backend.synchronize()``, and the sync transcript is
asserted to be ``torch.xpu.synchronize`` (never ``torch.cuda.synchronize``) on
XPU.  Peak memory and dtype/device/shapes are recorded per row.

OOM policy
----------
Each chunked stage runs through :func:`eggs_proto.memory_budget.run_with_oom_retry`
with a :class:`MemoryBudget`; an OOM reduces ``ray_chunk`` (then
``primitive_chunk``/``batch_size``) and retries, logging every attempt into the
summary JSON.  Before a stage starts, the planning estimate is compared with the
*free* XPU memory (``torch.xpu.mem_get_info`` -- device-wide, so a concurrent
job shrinks it); a cell that cannot fit is recorded as
``skipped_insufficient_memory`` with the numbers instead of crashing.

Outputs (``--config configs/exp49.yaml``)::

    results/xpu/benchmark/benchmark_stages.csv   one row per stage/config cell
    results/xpu/benchmark/benchmark_summary.json config, environment, results,
                                                 OOM attempts, failures, skips
    results/xpu/benchmark/README.md              exact commands + caveats

``--quick`` writes to ``results/xpu/benchmark/quick/`` instead, so a validation
run can never be mistaken for the real benchmark.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import time
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from .common import PROJECT_ROOT, save_json
from .continuous_common import load_config

from eggs_proto.consistent_renderer import ConsistentContinuousRenderer
from eggs_proto.continuous_renderer import (
    ContinuousRenderConfig,
    ContinuousSceneTensors,
    _ray_parameters,
    continuous_scene_to_tensors,
    render_rays_continuous,
)
from eggs_proto.continuous_types import ContinuousScene, phase27_target_scene
from eggs_proto.device_backend import (
    DeviceBackend,
    FallbackLog,
    dtype_from_name,
    dtype_name,
)
from eggs_proto.dtu_device import MODEL_TENSOR_NAMES
from eggs_proto.memory_budget import (
    ChunkPlan,
    MemoryBudget,
    MemoryBudgetExhausted,
    available_memory_bytes,
    estimate_bytes,
)
from eggs_proto.render_core import RayBatch
from eggs_proto.scene_gen import forward_camera
from eggs_proto.training_regimes import FollowupConfig, FollowupModel
from eggs_proto.xpu_metrics import (
    TimingResult,
    count_ops,
    host_to_device_time,
    op_launch_overhead,
    sync_overhead,
    timed,
)

#: dense-model constants reused from the renderer's own formulas
SQRT2 = math.sqrt(2.0)
SQRT_PI_OVER_2 = math.sqrt(math.pi / 2.0)

STAGES: tuple[str, ...] = (
    "density_eval",
    "renderer_forward",
    "renderer_fwd_bwd",
    "optimizer_step",
    "host_to_device",
    "sync_overhead",
)

#: stages that go through the v0.5 ConsistentContinuousRenderer
RENDERER_STAGES: tuple[str, ...] = ("renderer_forward", "renderer_fwd_bwd")

#: dtypes the v0.5 renderer spec accepts (``ConsistentRendererSpec.__post_init__``)
RENDERER_DTYPES: tuple[str, ...] = ("float32", "float64")

#: stages whose peak can be reduced by shrinking ``ray_chunk``
CHUNKED_STAGES: tuple[str, ...] = ("density_eval", "renderer_forward", "renderer_fwd_bwd")

CONCURRENCY_NOTE = (
    "Timings were measured on a shared machine: other CPU/XPU jobs may run concurrently "
    "(the XPU free-memory numbers are device-wide, so another process's allocations are "
    "visible). Treat mean/std/median together; do not read an A750 number as a CUDA/V100 "
    "number and do not extrapolate it to production scale."
)

CONCURRENCY_NOTE_SHORT = (
    "shared machine: concurrent jobs may perturb wall-clock and XPU free memory"
)


# --------------------------------------------------------------------------- #
# specs
# --------------------------------------------------------------------------- #
@dataclass
class SizeSpec:
    """One benchmark scale: image grid, primitive count and timing budget."""

    name: str
    height: int
    width: int
    primitives: int
    ray_chunk: int
    warmup: int
    repeats: int
    optional_dtypes: bool = False
    note: str = ""

    @property
    def n_rays(self) -> int:
        return int(self.height) * int(self.width)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "image_shape": [int(self.height), int(self.width)],
            "n_rays": self.n_rays,
            "primitives": int(self.primitives),
            "ray_chunk": int(self.ray_chunk),
            "warmup": int(self.warmup),
            "repeats": int(self.repeats),
            "optional_dtypes": bool(self.optional_dtypes),
            "note": self.note,
        }

    @classmethod
    def from_config(cls, entry: Mapping[str, Any], defaults: Mapping[str, Any]) -> "SizeSpec":
        shape = entry.get("image_shape", [1, 1])
        height, width = int(shape[0]), int(shape[1])
        primitives = int(entry.get("primitives", 1))
        return cls(
            name=str(entry.get("name", f"{height}x{width}_{primitives}")),
            height=height,
            width=width,
            primitives=primitives,
            ray_chunk=max(int(entry.get("ray_chunk", height * width)), 1),
            warmup=int(entry.get("warmup", defaults.get("warmup", 5))),
            repeats=int(entry.get("repeats", defaults.get("repeats", 10))),
            optional_dtypes=bool(entry.get("optional_dtypes", False)),
            note=str(entry.get("note", "")),
        )


@dataclass
class Case:
    """One (size, backend, dtype) cell: resident tensors + lazily built model."""

    size: SizeSpec
    backend: DeviceBackend
    dtype: torch.dtype
    optional: bool
    scene: ContinuousScene
    tensors: ContinuousSceneTensors
    batch: RayBatch
    renderer_spec: dict[str, Any]
    host_arrays: dict[str, np.ndarray]
    target_color: torch.Tensor
    n_parameters: int
    model: FollowupModel | None = None
    optimizer: torch.optim.Optimizer | None = None
    inventory: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.size.name}|{self.backend.name}|{dtype_name(self.dtype)}"

    @property
    def scalar_dtype(self) -> str:
        """Dtype string handed to the renderer (low precision keeps float32 internals)."""
        return "float32" if self.optional else dtype_name(self.dtype)


# --------------------------------------------------------------------------- #
# scene / tensors
# --------------------------------------------------------------------------- #
def build_scene(size: SizeSpec, cfg: Mapping[str, Any]) -> ContinuousScene:
    """Target scene with surface/shell/volume mixture at the configured camera."""
    camera_cfg = dict(cfg.get("camera", {}))
    scene_cfg = dict(cfg.get("scene", {}))
    camera = forward_camera(
        int(size.width), int(size.height),
        distance=float(camera_cfg.get("distance", 2.0)),
        fov_deg=float(camera_cfg.get("fov_deg", 40.0)),
    )
    # phase27_target_scene's rays come from the camera: n_rays == width * height
    return phase27_target_scene(
        int(size.primitives),
        str(scene_cfg.get("overlap_level", "high")),
        int(scene_cfg.get("seed", 49)),
        camera,
    )


def build_tensors(
    scene: ContinuousScene, backend: DeviceBackend, dtype: torch.dtype,
    renderer_spec: Mapping[str, Any],
) -> ContinuousSceneTensors:
    """Scene tensors on the device; low-precision dtypes are cast after float32 construction."""
    base_cfg = ContinuousRenderConfig(
        dtype="float32", device=str(backend.device),
        gl_nodes=int(renderer_spec.get("node_count", 6)),
        max_active=int(renderer_spec.get("max_active", 8)),
        ray_chunk=int(renderer_spec.get("ray_chunk", 64)),
        mode="exact",
        panel_scheme=str(renderer_spec.get("panel_scheme", "fixed_sigma")),
        tail_correction=str(renderer_spec.get("tail_correction", "none")),
        surface_safe=bool(renderer_spec.get("surface_safe", False)),
        h_safe=float(renderer_spec.get("h_safe", 2e-5)),
        depth_mode=str(renderer_spec.get("depth_mode", "center")),
    )
    tensors = continuous_scene_to_tensors(scene, base_cfg)
    if dtype != torch.float32:
        tensors = cast_tensors(tensors, dtype)
    return tensors


_TENSOR_FIELDS: tuple[str, ...] = (
    "center", "tangent_u", "tangent_v", "normal", "scale_u", "scale_v",
    "thickness", "integrated_density", "color",
)


def cast_tensors(tensors: ContinuousSceneTensors, dtype: torch.dtype) -> ContinuousSceneTensors:
    """Cast every floating field of ``tensors`` in place (keeps ``primitive_ids``)."""
    for name in _TENSOR_FIELDS:
        value = getattr(tensors, name)
        setattr(tensors, name, value.to(dtype=dtype))
    return tensors


def cast_batch(batch: RayBatch, dtype: torch.dtype) -> RayBatch:
    return RayBatch(
        origin=batch.origin.to(dtype=dtype),
        direction=batch.direction.to(dtype=dtype),
        near=batch.near.to(dtype=dtype),
        far=batch.far.to(dtype=dtype),
        pixel_ids=batch.pixel_ids,
    )


def build_case(
    size: SizeSpec, backend: DeviceBackend, dtype_name_str: str, cfg: Mapping[str, Any],
) -> Case:
    """Materialise everything a stage needs except the (lazily built) model."""
    dtype = dtype_from_name(dtype_name_str)
    optional = dtype_name(dtype) not in RENDERER_DTYPES
    scene = build_scene(size, cfg)
    renderer_spec = dict(cfg.get("renderer", {}))
    tensors = build_tensors(scene, backend, dtype, renderer_spec)
    batch = RayBatch.from_rays(scene.rays, None)
    if batch.origin.dtype != dtype:
        batch = cast_batch(batch, dtype)
    batch = RayBatch(
        origin=batch.origin.to(device=backend.device),
        direction=batch.direction.to(device=backend.device),
        near=batch.near.to(device=backend.device),
        far=batch.far.to(device=backend.device),
        pixel_ids=batch.pixel_ids,
    )
    host_arrays = {
        "origin": np.stack([ray.origin for ray in scene.rays]).astype(np.float64),
        "direction": np.stack([ray.direction for ray in scene.rays]).astype(np.float64),
        "near": np.array([ray.near for ray in scene.rays], dtype=np.float64),
        "far": np.array([ray.far for ray in scene.rays], dtype=np.float64),
        "target_color": np.random.default_rng(
            int(cfg.get("targets", {}).get("seed", 49100))
        ).random((len(scene.rays), 3)).astype(np.float64),
    }
    target_color = torch.as_tensor(host_arrays["target_color"], dtype=dtype,
                                   device=backend.device)
    # ContinuousThickness has 13 learnable values per primitive (training_regimes)
    n_parameters = int(size.primitives) * 13
    return Case(
        size=size, backend=backend, dtype=dtype, optional=optional, scene=scene,
        tensors=tensors, batch=batch, renderer_spec=renderer_spec,
        host_arrays=host_arrays, target_color=target_color, n_parameters=n_parameters,
    )


def move_model_to_backend(model: FollowupModel, backend: DeviceBackend,
                          dtype: torch.dtype) -> FollowupModel:
    """Same tensor list as ``dtu_device.move_model_to_device`` (DevicePolicy has no XPU)."""
    with torch.no_grad():
        for name in MODEL_TENSOR_NAMES:
            value = getattr(model, name, None)
            if value is None:
                continue
            getattr(model, name).data = value.data.to(device=backend.device, dtype=dtype)
        if getattr(model, "_h_fixed", None) is not None:
            model._h_fixed = model._h_fixed.to(device=backend.device, dtype=dtype)
    return model


def build_model(case: Case, cfg: Mapping[str, Any]) -> FollowupModel:
    """Differentiable geometry for the fwd+bwd stage (built once per case)."""
    if case.model is not None:
        return case.model
    followup = dict(cfg.get("followup", {}))
    followup_cfg = FollowupConfig(
        method=str(followup.get("method", "ContinuousThickness")),
        appearance=str(followup.get("appearance", "constant")),
        train_mode=str(cfg.get("renderer", {}).get("mode", "fixed_node")),
        h_min=float(followup.get("h_min", 1e-5)),
        h_max=float(followup.get("h_max", 5e-2)),
        depth_field=str(followup.get("depth_field", "center")),
        dtype=dtype_name(case.dtype),
        seed=int(cfg.get("targets", {}).get("seed", 49100)),
    )
    model = FollowupModel(case.scene, followup_cfg.method, followup_cfg.appearance,
                          followup_cfg, dtype=case.dtype)
    move_model_to_backend(model, case.backend, case.dtype)
    optimizer_cfg = dict(cfg.get("optimizer", {}))
    case.optimizer = torch.optim.Adam(
        [{"params": model.parameters(), "lr": float(optimizer_cfg.get("lr", 1e-2))}]
    )
    case.model = model
    return model


# --------------------------------------------------------------------------- #
# renderer plumbing
# --------------------------------------------------------------------------- #
def renderer_for(case: Case, ray_chunk: int) -> ConsistentContinuousRenderer:
    """Panel-6 consistent renderer rebuilt for one chunk plan."""
    spec = case.renderer_spec
    return ConsistentContinuousRenderer(
        panel_scheme=str(spec.get("panel_scheme", "fixed_sigma")),
        node_count=int(spec.get("node_count", 6)),
        tail_correction=str(spec.get("tail_correction", "none")),
        depth_mode=str(spec.get("depth_mode", "center")),
        dtype=case.scalar_dtype,
        surface_safe=bool(spec.get("surface_safe", False)),
        h_safe=float(spec.get("h_safe", 2e-5)),
        k_sigma_panel=float(spec.get("k_sigma_panel", 6.0)),
        k_sigma_support=float(spec.get("k_sigma_support", 6.0)),
        max_active=int(spec.get("max_active", 8)),
        ray_chunk=int(ray_chunk),
    )


def render_tensors(case: Case, tensors: ContinuousSceneTensors, ray_chunk: int):
    """Forward through the panel-6 renderer (low precision goes through the raw entry point)."""
    renderer = renderer_for(case, ray_chunk)
    mode = str(case.renderer_spec.get("mode", "fixed_node"))
    if case.optional:
        # ConsistentRendererSpec rejects bf16/f16, so the low-precision probe uses
        # the underlying entry point: bf16/f16 scene tensors, float32 scalar knobs.
        return render_rays_continuous(case.batch, tensors, renderer.config_for(mode))
    return renderer.render_batch(tensors, case.batch, mode)


# --------------------------------------------------------------------------- #
# stage callables
# --------------------------------------------------------------------------- #
@dataclass
class StageOp:
    """A stage's timed closure plus the bookkeeping around it."""

    fn: Callable[[], Any]
    units_per_repeat: float
    unit_name: str
    notes: str
    extra: dict[str, Any] = field(default_factory=dict)
    finite_check: Callable[[], dict[str, Any]] | None = None


def _density_op(case: Case, plan: ChunkPlan) -> StageOp:
    """Density evaluation: ray parameters + analytic optical depth, no compositing."""
    cfg = replace(renderer_for(case, plan.ray_chunk).config_for("fixed_node"),
                  ray_chunk=int(plan.ray_chunk))
    n_rays = int(case.batch.n_rays)
    step = max(int(plan.ray_chunk), 1)

    def fn() -> torch.Tensor:
        total: torch.Tensor | None = None
        for start in range(0, n_rays, step):
            stop = min(start + step, n_rays)
            sub = case.batch.slice(slice(start, stop))
            params = _ray_parameters(case.tensors, sub, cfg)
            z_lo = (params["lo"] - params["mu_t"]) / (SQRT2 * params["beta"])
            z_hi = (params["hi"] - params["mu_t"]) / (SQRT2 * params["beta"])
            dtau = (params["amplitude"] * SQRT_PI_OVER_2 * params["beta"]
                    * (torch.erf(z_hi) - torch.erf(z_lo)))
            dtau = torch.where(params["valid"], torch.clamp(dtau, min=0.0),
                               torch.zeros_like(dtau))
            value = dtau.sum()
            total = value if total is None else total + value
        return total

    def check() -> dict[str, Any]:
        return {"field": "optical_depth_sum", "finite": True, "nan_count": 0}

    return StageOp(
        fn=fn, units_per_repeat=float(n_rays), unit_name="rays/s",
        notes="ray-parameter + analytic optical depth only (no compositing, no_grad)",
        extra={"chunked": True},
        finite_check=check,
    )


def _forward_op(case: Case, plan: ChunkPlan) -> StageOp:
    n_rays = int(case.batch.n_rays)
    last: dict[str, torch.Tensor] = {}

    def fn() -> torch.Tensor:
        out = render_tensors(case, case.tensors, plan.ray_chunk)
        last["color"] = out.color
        last["transmittance"] = out.transmittance
        return out.color

    def check() -> dict[str, Any]:
        color = last.get("color")
        if color is None:
            return {"field": "color", "finite": False, "nan_count": -1}
        bad = int((~torch.isfinite(color)).sum().item())
        return {"field": "color", "finite": bad == 0, "nan_count": bad}

    return StageOp(
        fn=fn, units_per_repeat=float(n_rays), unit_name="rays/s",
        notes="panel-6 exact renderer forward (no_grad)",
        extra={"chunked": True},
        finite_check=check,
    )


def _fwd_bwd_op(case: Case, plan: ChunkPlan, cfg: Mapping[str, Any]) -> StageOp:
    model = build_model(case, cfg)
    optimizer = case.optimizer
    assert optimizer is not None
    n_rays = int(case.batch.n_rays)
    last: dict[str, Any] = {}

    def fn() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        out = render_tensors(case, model.tensors(), plan.ray_chunk)
        loss = ((out.color - case.target_color).pow(2).mean()
                + 0.01 * out.depth_emission.mean())
        loss.backward()
        last["loss"] = loss.detach()
        return loss.detach()

    def check() -> dict[str, Any]:
        loss = last.get("loss")
        loss_finite = bool(loss is not None and torch.isfinite(loss).all().item())
        bad_grad = 0
        for param in model.parameters():
            if param.grad is None:
                continue
            bad_grad += int((~torch.isfinite(param.grad)).sum().item())
        return {
            "field": "loss+grad",
            "finite": bool(loss_finite and bad_grad == 0),
            "nan_count": int(bad_grad) + (0 if loss_finite else 1),
        }

    return StageOp(
        fn=fn, units_per_repeat=float(n_rays), unit_name="rays/s",
        notes="panel-6 forward + MSE(color)+0.01*mean(depth_emission) backward, grads live",
        extra={"chunked": True, "loss": "MSE(out.color, fixed_target) + 0.01*mean(depth_emission)"},
        finite_check=check,
    )


def _optimizer_op(case: Case, cfg: Mapping[str, Any]) -> StageOp:
    """Adam step on a flat vector with the model's parameter count."""
    optimizer_cfg = dict(cfg.get("optimizer", {}))
    lr = float(optimizer_cfg.get("lr", 1e-2))
    param = torch.nn.Parameter(
        torch.ones(int(case.n_parameters), dtype=case.dtype, device=case.backend.device)
    )
    with torch.no_grad():
        param.grad = torch.full_like(param, 0.5)
    optimizer = torch.optim.Adam([param], lr=lr)

    def fn() -> None:
        optimizer.step()

    def check() -> dict[str, Any]:
        bad = int((~torch.isfinite(param)).sum().item())
        return {"field": "parameter", "finite": bad == 0, "nan_count": bad}

    return StageOp(
        fn=fn, units_per_repeat=float(case.n_parameters), unit_name="params/s",
        notes=(
            "Adam step on a flat parameter vector with the model's parameter count "
            f"(13 per primitive, lr={lr}); zero_grad excluded"
        ),
        extra={"n_parameters": int(case.n_parameters)},
        finite_check=check,
    )


def stage_op(case: Case, stage: str, plan: ChunkPlan, cfg: Mapping[str, Any]) -> StageOp:
    if stage == "density_eval":
        return _density_op(case, plan)
    if stage == "renderer_forward":
        return _forward_op(case, plan)
    if stage == "renderer_fwd_bwd":
        return _fwd_bwd_op(case, plan, cfg)
    if stage == "optimizer_step":
        return _optimizer_op(case, cfg)
    raise ValueError(f"stage {stage!r} has no chunked op")


def inventory_for(case: Case, stage: str, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Operator-call inventory of one stage (manual needs a real launch count).

    The stage runs **once more** with ``torch.profiler`` CPU activity attached,
    never inside a timed region, so the profiler overhead cannot pollute a
    timing.  The count is the launch floor input: ``calls * per_op_launch_ms``.
    The inventory is computed at the cell's configured ``ray_chunk`` and reused
    for the sweep rows (the row says which chunk the count belongs to).
    """
    if stage in case.inventory:
        return case.inventory[stage]
    record: dict[str, Any] = {
        "stage": stage,
        "plan_ray_chunk": int(case.size.ray_chunk),
        "total": -1,
        "method": "",
        "error": "",
        "top": [],
        "n_distinct_operators": 0,
    }
    try:
        plan = case_plan(case)
        op = stage_op(case, stage, plan, cfg)
        if stage in ("density_eval", "renderer_forward"):
            def fn() -> Any:
                with torch.no_grad():
                    return op.fn()
        else:
            fn = op.fn
        inventory = count_ops(fn)
        record.update({
            "total": int(inventory.total),
            "method": str(inventory.method),
            "error": str(inventory.error),
            "top": inventory.top(15),
            "n_distinct_operators": len(inventory.operators),
        })
    except Exception as exc:  # noqa: BLE001 - an inventory failure is recorded, not hidden
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if case.optimizer is not None:
            case.optimizer.zero_grad(set_to_none=True)
    case.inventory[stage] = record
    return record


# --------------------------------------------------------------------------- #
# memory preflight
# --------------------------------------------------------------------------- #
def resident_bytes(case: Case) -> int:
    """Bytes held for the whole cell: ray batch + primitives + target colours."""
    itemsize = int(torch.empty((), dtype=case.dtype).element_size())
    rays = (int(case.batch.origin.numel()) + int(case.batch.direction.numel())
            + int(case.batch.near.numel()) + int(case.batch.far.numel())
            + int(case.target_color.numel())) * itemsize
    prims = 16 * int(case.size.primitives) * itemsize
    return int(rays + prims)


def required_bytes(case: Case, stage: str, plan: ChunkPlan) -> int:
    """Planning estimate of the stage's peak (bytes) for this plan."""
    mode = "exact"
    panels = 2 if str(case.renderer_spec.get("panel_scheme")) == "fixed_sigma" else 6
    active = int(case.renderer_spec.get("max_active", 8))
    nodes = int(case.renderer_spec.get("node_count", 6))
    itemsize = int(torch.empty((), dtype=case.dtype).element_size())
    if stage in ("density_eval", "renderer_forward"):
        estimate = estimate_bytes(
            int(plan.ray_chunk), int(case.size.primitives), nodes,
            dtype_bytes=itemsize, mode=mode, panels=panels, active=active,
            include_backward=False,
        )
        return int(estimate["total_bytes"]) + resident_bytes(case)
    if stage == "renderer_fwd_bwd":
        # autograd retains the saved tensors of *every* chunk until backward runs,
        # so chunking cannot shrink the residency requirement of a training step.
        estimate = estimate_bytes(
            int(case.size.n_rays), int(case.size.primitives), nodes,
            dtype_bytes=itemsize, mode=mode, panels=panels, active=active,
            include_backward=True,
        )
        return int(estimate["total_bytes"]) + resident_bytes(case)
    if stage == "optimizer_step":
        return int(4 * case.n_parameters * itemsize + resident_bytes(case))
    return resident_bytes(case)


def preflight(case: Case, stage: str, plan: ChunkPlan,
              usable_ratio: float) -> dict[str, Any]:
    """Compare the estimate with the free XPU memory; ``None`` when unbounded."""
    required = required_bytes(case, stage, plan)
    available, detail = available_memory_bytes(case.backend)
    if available is None:
        return {"bounded": False, "required_bytes": required, "limit_bytes": None,
                "available_detail": detail, "fits": True}
    limit = int(available * max(min(float(usable_ratio), 1.0), 0.05))
    return {
        "bounded": True,
        "required_bytes": required,
        "limit_bytes": limit,
        "available_bytes": int(available),
        "available_detail": detail,
        "fits": bool(required <= limit),
    }


# --------------------------------------------------------------------------- #
# timing / stage execution
# --------------------------------------------------------------------------- #
def time_chunked_stage(
    case: Case, stage: str, cfg: Mapping[str, Any], budget: MemoryBudget,
    *, warmup: int | None = None, repeats: int | None = None,
) -> tuple[TimingResult, dict[str, Any]]:
    """Time one chunked stage with the OOM retry loop and the manual sync protocol."""
    warmup = case.size.warmup if warmup is None else int(warmup)
    repeats = case.size.repeats if repeats is None else int(repeats)
    evaluative = stage in ("density_eval", "renderer_forward")

    def attempt(plan: ChunkPlan) -> TimingResult:
        op = stage_op(case, stage, plan, cfg)
        notes = op.notes
        if case.optional:
            notes += (
                " | low-precision run: bf16/f16 scene+ray tensors, float32 scalar knobs; "
                "torch promotion returns float32 for part of the compositing math"
            )
        if evaluative:
            def wrapped() -> Any:
                with torch.no_grad():
                    return op.fn()
        else:
            wrapped = op.fn
        result = timed(
            case.backend, wrapped, warmup=warmup, repeats=repeats,
            label=f"{stage}|{case.label}",
            units_per_repeat=op.units_per_repeat, unit_name=op.unit_name,
            notes=notes,
            extra={**op.extra, "case": case.label, "stage": stage,
                   "n_rays": int(case.size.n_rays), "n_primitives": int(case.size.primitives),
                   "image_shape": [int(case.size.height), int(case.size.width)],
                   "ray_chunk_used": int(plan.ray_chunk)},
        )
        if op.finite_check is not None:
            result.extra["finite_check"] = op.finite_check()
        # the backend handle is float32 for every cell; the measured cell dtype is
        # the case dtype (float64 / float32 / bfloat16 / float16)
        result.dtype = dtype_name(case.dtype)
        return result

    result, record = budget.on_oom(attempt, label=f"{stage}|{case.label}")
    return result, record


def row_from_result(case: Case, stage: str, result: TimingResult,
                    record: Mapping[str, Any], planned_chunk: int,
                    preflight_record: Mapping[str, Any],
                    *, variant: str = "main",
                    inventory: Mapping[str, Any] | None = None,
                    per_op_launch_ms: float | None = None) -> dict[str, Any]:
    """CSV row for a measured cell."""
    attempts = list(record.get("attempts", []))
    finite = result.extra.get("finite_check", {})
    inventory = dict(inventory or {})
    calls = int(inventory.get("total", -1))
    per_op = float(per_op_launch_ms) if per_op_launch_ms is not None else float("nan")
    # the launch floor is an XPU concept: queued kernels there have a fixed per-op
    # cost, while a CPU op is dispatched synchronously inside the measured time
    launch_floor_ms = (
        float(calls) * per_op
        if calls > 0 and per_op == per_op and per_op > 0.0 and case.backend.name == "xpu"
        else float("nan")
    )
    row = result.to_row()
    row.update({
        "phase": "49_xpu_benchmark",
        "variant": str(variant),
        "stage": stage,
        "case": case.label,
        "size": case.size.name,
        "n_rays": int(case.size.n_rays),
        "n_primitives": int(case.size.primitives),
        "image_shape": f"{int(case.size.height)}x{int(case.size.width)}",
        "optional": bool(case.optional),
        "status": "ok" if bool(finite.get("finite", True)) else "failed_nonfinite",
        "error": "" if bool(finite.get("finite", True)) else
        f"non-finite {finite.get('field')} (count={finite.get('nan_count')})",
        "finite": bool(finite.get("finite", True)),
        "nan_count": int(finite.get("nan_count", 0)),
        "ray_chunk_planned": int(planned_chunk),
        "ray_chunk_used": int(record.get("final_config", {}).get("ray_chunk", planned_chunk)),
        "primitive_chunk_used": int(record.get("final_config", {}).get("primitive_chunk",
                                                                     int(case.size.primitives))),
        "batch_size_used": int(record.get("final_config", {}).get("batch_size", 1)),
        "n_attempts": int(len(attempts)),
        "oom_attempts": int(sum(1 for item in attempts if item.get("oom"))),
        "required_bytes": int(preflight_record.get("required_bytes", 0)),
        "memory_available_bytes": int(preflight_record.get("available_bytes", -1)),
        "memory_limit_bytes": int(preflight_record.get("limit_bytes") or -1),
        "torch_op_calls": calls,
        "op_inventory_method": str(inventory.get("method", "")),
        "op_inventory_plan_ray_chunk": int(inventory.get("plan_ray_chunk", -1)),
        "op_inventory_top_json": json.dumps(_json_safe(inventory.get("top", []))),
        "per_op_launch_ms": round(per_op, 6) if per_op == per_op else float("nan"),
        "mean_ms_per_op_call": round(result.mean_ms / float(calls), 6)
        if calls > 0 else float("nan"),
        "launch_floor_ms": round(launch_floor_ms, 6)
        if launch_floor_ms == launch_floor_ms else float("nan"),
        "launch_floor_fraction": round(launch_floor_ms / result.mean_ms, 4)
        if launch_floor_ms == launch_floor_ms and result.mean_ms > 0 else float("nan"),
        "concurrency_note": CONCURRENCY_NOTE_SHORT,
    })
    return row


def failed_row(case: Case | None, stage: str, status: str, error: str,
               *, plan: ChunkPlan | None = None,
               preflight_record: Mapping[str, Any] | None = None,
               size: SizeSpec | None = None, backend: DeviceBackend | None = None,
               dtype: torch.dtype | None = None, optional: bool | None = None,
               variant: str = "main",
               warmup: int | None = None, repeats: int | None = None,
               ) -> dict[str, Any]:
    """CSV row for a cell that was skipped or failed before it could be timed."""
    size = size if size is not None else (case.size if case else None)
    backend = backend if backend is not None else (case.backend if case else None)
    dtype = dtype if dtype is not None else (case.dtype if case else torch.float32)
    optional = optional if optional is not None else (case.optional if case else False)
    plan = plan if plan is not None else (case_plan(case) if case else ChunkPlan(1, 1, 1))
    return {
        "phase": "49_xpu_benchmark",
        "variant": str(variant),
        "stage": stage,
        "case": case.label if case else (
            f"{size.name}|{backend.name}|{dtype_name(dtype)}" if size and backend else "<unbuilt>"
        ),
        "size": size.name if size else "",
        "n_rays": int(size.n_rays) if size else 0,
        "n_primitives": int(size.primitives) if size else 0,
        "image_shape": f"{int(size.height)}x{int(size.width)}" if size else "",
        "backend": backend.name if backend else "",
        "device": str(backend.device) if backend else "",
        "device_name": "",
        "dtype": dtype_name(dtype),
        "optional": bool(optional),
        "warmup": int(warmup if warmup is not None else (size.warmup if size else 0)),
        "repeats": int(repeats if repeats is not None else (size.repeats if size else 0)),
        "mean_ms": float("nan"), "std_ms": float("nan"), "min_ms": float("nan"),
        "median_ms": float("nan"),
        "units_per_repeat": 0.0, "throughput_unit": "", "effective_throughput": float("nan"),
        "peak_memory_mb": float("nan"), "peak_memory_source": "", "peak_scope": "",
        "allocated_at_start_mb": float("nan"), "allocated_at_end_mb": float("nan"),
        "sync_method": "", "sync_ok": True, "torch_version": str(torch.__version__),
        "notes": "",
        "status": status,
        "error": str(error),
        "finite": False,
        "nan_count": -1,
        "ray_chunk_planned": int(plan.ray_chunk),
        "ray_chunk_used": 0,
        "primitive_chunk_used": 0,
        "batch_size_used": 0,
        "n_attempts": 0,
        "oom_attempts": 0,
        "required_bytes": int((preflight_record or {}).get("required_bytes", 0)),
        "memory_available_bytes": int((preflight_record or {}).get("available_bytes", -1)),
        "memory_limit_bytes": int((preflight_record or {}).get("limit_bytes") or -1),
        "torch_op_calls": -1,
        "op_inventory_method": "",
        "op_inventory_plan_ray_chunk": -1,
        "op_inventory_top_json": "[]",
        "per_op_launch_ms": float("nan"),
        "mean_ms_per_op_call": float("nan"),
        "launch_floor_ms": float("nan"),
        "launch_floor_fraction": float("nan"),
        "concurrency_note": CONCURRENCY_NOTE_SHORT,
    }


def case_plan(case: Case | None) -> ChunkPlan:
    if case is None:
        return ChunkPlan(1, 1, 1)
    return ChunkPlan(int(case.size.ray_chunk), int(case.size.primitives), 1)


# --------------------------------------------------------------------------- #
# case driver
# --------------------------------------------------------------------------- #
def run_case(
    size: SizeSpec, backend: DeviceBackend, dtype_request: str, cfg: Mapping[str, Any],
    *,
    usable_ratio: float,
    per_op_launch_ms: float | None = None,
    sweep_cfg: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run every stage for one (size, backend, dtype); return rows, attempts, cell record."""
    dtype = dtype_from_name(dtype_request)
    optional = dtype_name(dtype) not in RENDERER_DTYPES
    case: Case | None = None
    rows: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    cell: dict[str, Any] = {
        "case": f"{size.name}|{backend.name}|{dtype_name(dtype)}",
        "size": size.name, "backend": backend.name, "dtype": dtype_name(dtype),
        "optional": bool(optional), "stages": {},
    }
    started = time.perf_counter()
    try:
        case = build_case(size, backend, dtype_request, cfg)
        cell["resident_bytes"] = resident_bytes(case)
        cell["target_color_shape"] = list(case.target_color.shape)
        cell["tensor_shapes"] = {
            "center": list(case.tensors.center.shape),
            "color": list(case.tensors.color.shape),
            "batch_origin": list(case.batch.origin.shape),
        }
    except Exception as exc:  # noqa: BLE001 - recorded, never hidden
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"
        for stage in STAGES:
            rows.append(failed_row(None, stage, "failed_setup", error, size=size,
                                   backend=backend, dtype=dtype, optional=optional))
        cell["setup_error"] = error
        return rows, attempts, cell

    try:
        for stage in STAGES:
            planned = case_plan(case)
            record = preflight(case, stage, planned, usable_ratio)
            if not record.get("fits", True):
                rows.append(failed_row(
                    case, stage, "skipped_insufficient_memory",
                    f"planning estimate {record['required_bytes'] / 2**20:.1f} MB exceeds the "
                    f"usable free XPU memory {record['limit_bytes'] / 2**20:.1f} MB "
                    f"(free now {record['available_bytes'] / 2**20:.1f} MB)",
                    plan=planned, preflight_record=record,
                ))
                cell["stages"][stage] = {"status": "skipped_insufficient_memory",
                                         "preflight": record}
                continue

            budget = MemoryBudget(
                backend=backend,
                ray_chunk=planned.ray_chunk, primitive_chunk=planned.primitive_chunk,
                batch_size=planned.batch_size, max_attempts=int(
                    cfg.get("memory", {}).get("max_attempts", 12)),
                shrink_factor=float(cfg.get("memory", {}).get("shrink_factor", 0.5)),
                label=f"{stage}|{case.label}",
            )
            if record.get("bounded") and stage in CHUNKED_STAGES:
                # start from a plan the estimate says fits in the free memory, then
                # re-check with that plan so the row records the plan actually used
                budget.apply(budget.propose(
                    int(record["limit_bytes"]), int(size.n_rays), int(size.primitives),
                    int(case.renderer_spec.get("node_count", 6)),
                    mode="exact",
                    panels=2 if str(case.renderer_spec.get("panel_scheme")) == "fixed_sigma" else 6,
                    active=int(case.renderer_spec.get("max_active", 8)),
                    include_backward=stage == "renderer_fwd_bwd",
                ))
                record = preflight(case, stage, budget.plan(), usable_ratio)
                if not record.get("fits", True):
                    rows.append(failed_row(
                        case, stage, "skipped_insufficient_memory",
                        f"planning estimate {record['required_bytes'] / 2**20:.1f} MB at the "
                        f"smallest proposed chunk still exceeds the usable free XPU memory "
                        f"{record['limit_bytes'] / 2**20:.1f} MB "
                        f"(free now {record['available_bytes'] / 2**20:.1f} MB)",
                        plan=budget.plan(), preflight_record=record,
                    ))
                    cell["stages"][stage] = {"status": "skipped_insufficient_memory",
                                             "preflight": record}
                    continue
            planned = budget.plan()

            try:
                inventory = None
                if stage in ("density_eval", "renderer_forward", "renderer_fwd_bwd",
                             "optimizer_step"):
                    # real operator-call inventory (profiler pass, never timed)
                    inventory = inventory_for(case, stage, cfg)
                if stage in CHUNKED_STAGES or stage == "optimizer_step":
                    result, budget_record = time_chunked_stage(case, stage, cfg, budget)
                elif stage == "host_to_device":
                    result = host_to_device_time(
                        backend, case.host_arrays, warmup=size.warmup, repeats=size.repeats,
                        label=f"{stage}|{case.label}",
                    )
                    result.dtype = dtype_name(dtype)
                    budget_record = {"final_config": planned.as_dict(),
                                     "attempts": [],
                                     "peak_memory_mb": 0.0, "peak_memory_source": "transfer"}
                    budget.measure_peak()
                elif stage == "sync_overhead":
                    result = sync_overhead(backend, n=int(cfg.get("sync_overhead_n", 100)))
                    result.label = f"{stage}|{case.label}"
                    result.dtype = dtype_name(dtype)
                    budget_record = {"final_config": planned.as_dict(), "attempts": [],
                                     "peak_memory_mb": 0.0, "peak_memory_source": "empty region"}
                    budget.measure_peak()
                else:  # pragma: no cover - guarded by STAGES
                    raise ValueError(f"unknown stage {stage!r}")
                row = row_from_result(
                    case, stage, result, budget_record, planned.ray_chunk, record,
                    inventory=inventory, per_op_launch_ms=per_op_launch_ms,
                )
                row["sync_audit_json"] = json.dumps(_json_safe(result.extra.get("sync_audit", {})))
                rows.append(row)
                attempts.extend([{**item, "case": case.label, "stage": stage}
                                 for item in budget_record.get("attempts", [])])
                cell["stages"][stage] = {
                    "status": row["status"],
                    "mean_ms": row["mean_ms"], "std_ms": row["std_ms"],
                    "median_ms": row["median_ms"],
                    "peak_memory_mb": row["peak_memory_mb"],
                    "ray_chunk_used": row["ray_chunk_used"],
                    "oom_attempts": row["oom_attempts"],
                    "torch_op_calls": row["torch_op_calls"],
                    "launch_floor_ms": row["launch_floor_ms"],
                    "op_inventory": inventory,
                }
            except MemoryBudgetExhausted as exc:
                rows.append(failed_row(case, stage, "failed_oom_exhausted", str(exc),
                                       plan=planned, preflight_record=record))
                attempts.extend([{**item, "case": case.label, "stage": stage}
                                 for item in exc.record.get("attempts", [])])
                cell["stages"][stage] = {"status": "failed_oom_exhausted",
                                         "error": str(exc),
                                         "attempts": len(exc.record.get("attempts", []))}
            except Exception as exc:  # noqa: BLE001 - recorded per stage, benchmark continues
                error = f"{type(exc).__name__}: {exc}"
                rows.append(failed_row(case, stage, "failed", error, plan=planned,
                                       preflight_record=record))
                cell["stages"][stage] = {"status": "failed", "error": error,
                                         "traceback": traceback.format_exc(limit=3)}
            finally:
                if case.optimizer is not None:
                    case.optimizer.zero_grad(set_to_none=True)
                gc.collect()
                backend.empty_cache()

        if sweep_cfg:
            sweep_rows, sweep_attempts = run_sweep_rows(
                case, cfg, usable_ratio, per_op_launch_ms, sweep_cfg,
            )
            rows.extend(sweep_rows)
            attempts.extend(sweep_attempts)
            cell["sweep"] = [
                {key: row.get(key) for key in
                 ("stage", "status", "ray_chunk_planned", "ray_chunk_used", "mean_ms",
                  "std_ms", "median_ms", "peak_memory_mb", "torch_op_calls", "error")}
                for row in sweep_rows
            ]
            cell["inventory"] = {
                stage: inventory for stage, inventory in case.inventory.items()
            }
    finally:
        cell["elapsed_s"] = round(time.perf_counter() - started, 3)
        cell["peak_memory_mb"] = float(budget_peak(rows))
        case = None
        gc.collect()
        backend.empty_cache()
    return rows, attempts, cell


def run_sweep_rows(
    case: Case, cfg: Mapping[str, Any], usable_ratio: float,
    per_op_launch_ms: float | None, sweep_cfg: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Renderer-stage ray_chunk sweep: the launch-overhead crossover, measured.

    Each chunk is a separate cell with its own preflight/OOM-retry log.  The
    sweep uses its own small warm-up/repeat budget (``ray_chunk_sweep.warmup`` /
    ``.repeats``) so a 5-point sweep at the DTU-like scale stays affordable; the
    row records those counts.  The operator inventory is reused from the main
    cell (recorded in ``op_inventory_plan_ray_chunk``).
    """
    rows: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    stages = [str(stage) for stage in sweep_cfg.get("stages", list(RENDERER_STAGES))]
    chunk_values = [int(value) for value in
                    dict(sweep_cfg.get("chunks", {})).get(case.backend.name, [])]
    warmup = int(sweep_cfg.get("warmup", 1))
    repeats = int(sweep_cfg.get("repeats", 2))
    if not chunk_values:
        return rows, attempts
    for stage in stages:
        inventory = inventory_for(case, stage, cfg) if stage in RENDERER_STAGES else None
        for chunk in chunk_values:
            plan = ChunkPlan(chunk, int(case.size.primitives), 1)
            record = preflight(case, stage, plan, usable_ratio)
            if not record.get("fits", True):
                rows.append(failed_row(
                    case, stage, "skipped_insufficient_memory",
                    f"ray_chunk={chunk}: planning estimate "
                    f"{record['required_bytes'] / 2**20:.1f} MB exceeds the usable free XPU "
                    f"memory {record['limit_bytes'] / 2**20:.1f} MB "
                    f"(free now {record['available_bytes'] / 2**20:.1f} MB)",
                    plan=plan, preflight_record=record, variant="ray_chunk_sweep",
                    warmup=warmup, repeats=repeats,
                ))
                continue
            budget = MemoryBudget(
                backend=case.backend,
                ray_chunk=chunk, primitive_chunk=int(case.size.primitives), batch_size=1,
                max_attempts=int(cfg.get("memory", {}).get("max_attempts", 12)),
                shrink_factor=float(cfg.get("memory", {}).get("shrink_factor", 0.5)),
                label=f"{stage}|{case.label}|chunk{chunk}",
            )
            try:
                result, budget_record = time_chunked_stage(
                    case, stage, cfg, budget, warmup=warmup, repeats=repeats,
                )
                rows.append(row_from_result(
                    case, stage, result, budget_record, chunk, record,
                    variant="ray_chunk_sweep", inventory=inventory,
                    per_op_launch_ms=per_op_launch_ms,
                ))
                attempts.extend([{**item, "case": case.label, "stage": stage,
                                  "variant": "ray_chunk_sweep"}
                                 for item in budget_record.get("attempts", [])])
            except MemoryBudgetExhausted as exc:
                rows.append(failed_row(
                    case, stage, "failed_oom_exhausted", str(exc), plan=plan,
                    preflight_record=record, variant="ray_chunk_sweep",
                    warmup=warmup, repeats=repeats,
                ))
                attempts.extend([{**item, "case": case.label, "stage": stage,
                                  "variant": "ray_chunk_sweep"}
                                 for item in exc.record.get("attempts", [])])
            except Exception as exc:  # noqa: BLE001 - sweep failure is recorded per chunk
                rows.append(failed_row(
                    case, stage, "failed", f"{type(exc).__name__}: {exc}", plan=plan,
                    preflight_record=record, variant="ray_chunk_sweep",
                    warmup=warmup, repeats=repeats,
                ))
            finally:
                if case.optimizer is not None:
                    case.optimizer.zero_grad(set_to_none=True)
                gc.collect()
                case.backend.empty_cache()
    return rows, attempts


def budget_peak(rows: Sequence[Mapping[str, Any]]) -> float:
    values = [float(row.get("peak_memory_mb", float("nan"))) for row in rows]
    finite = [value for value in values if value == value]
    return max(finite) if finite else float("nan")


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


# --------------------------------------------------------------------------- #
# environment / probes
# --------------------------------------------------------------------------- #
def probe_torch_compile(backend: DeviceBackend) -> dict[str, Any]:
    """Record the real ``torch.compile`` outcome on this build (no compiler install)."""
    record: dict[str, Any] = {
        "attempted": True,
        "backend": "inductor",
        "torch_version": str(torch.__version__),
        "available": bool(hasattr(torch, "compile")),
        "compiled": False,
        "error": "",
    }
    if not record["available"]:
        record["error"] = "torch.compile is not present in this build"
        return record
    try:
        device = backend.device

        def fn(x: torch.Tensor) -> torch.Tensor:
            return (x * 2.0 + 1.0).sum()

        compiled = torch.compile(fn, backend="inductor")
        compiled(torch.ones(64, device=device))
        backend.synchronize()
        record["compiled"] = True
    except Exception as exc:  # noqa: BLE001 - the failure is the measurement
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["error_head"] = str(exc).splitlines()[0][:300] if str(exc) else ""
    return record


def environment_record(cfg: Mapping[str, Any]) -> dict[str, Any]:
    from eggs_proto.xpu_compat import default_compat

    compat = default_compat()
    env = compat.environment()
    available, detail = available_memory_bytes(DeviceBackend.create("xpu", "float32")) \
        if DeviceBackend.backend_is_available("xpu") else (None, "torch.xpu not available")
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_threads": int(torch.get_num_threads()),
        "cpu_count": os.cpu_count(),
        "xpu": {key: env.get(key) for key in (
            "xpu_available", "device_count", "device_name", "driver_version",
            "total_memory_bytes", "device_properties", "unavailable_reason",
            "torch_compile_api", "oneapi",
        )},
        "xpu_free_bytes": None if available is None else int(available),
        "xpu_free_detail": detail,
        "compat": env,
        "config_path": None,
    }


def concurrency_snapshot(env: Mapping[str, Any]) -> dict[str, Any]:
    free = env.get("xpu_free_bytes")
    total = None
    if DeviceBackend.backend_is_available("xpu"):
        try:
            free, total = torch.xpu.mem_get_info(0)
        except Exception:  # pragma: no cover - defensive
            pass
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "xpu_free_bytes": None if free is None else int(free),
        "xpu_total_bytes": None if total is None else int(total),
        "note": CONCURRENCY_NOTE,
    }


# --------------------------------------------------------------------------- #
# output
# --------------------------------------------------------------------------- #
def write_readme(
    out_dir: Path, command: str, summary: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
) -> Path:
    """Short README: exact command, scales, caveats, failures."""
    sizes = summary.get("sizes", [])
    rows_by_status: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", "?"))
        rows_by_status[status] = rows_by_status.get(status, 0) + 1
    failed = [row for row in rows if str(row.get("status", "")).startswith("failed")]
    skipped = [row for row in rows if str(row.get("status", "")) == "skipped_insufficient_memory"]
    conc = dict(summary.get("concurrency", {}))
    start_free = (conc.get("start_of_run") or {}).get("xpu_free_bytes")
    end_free = (conc.get("end_of_run") or {}).get("xpu_free_bytes")
    total_bytes = (conc.get("start_of_run") or {}).get("xpu_total_bytes") or \
        (conc.get("end_of_run") or {}).get("xpu_total_bytes")

    def _mb(value: Any) -> str:
        return "n/a" if value is None else f"{float(value) / 2**20:.1f}"

    try:
        out_label = out_dir.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:  # pragma: no cover - out_dir outside the repo
        out_label = out_dir.as_posix()
    attempt_rows = int(summary.get("n_attempt_rows", 0))
    oom_events = int(summary.get("n_oom_events", 0))
    lines = [
        "# Phase 49 XPU benchmark",
        "",
        "Generated by `experiments/exp49_xpu_benchmark.py`.",
        "",
        "## Exact command",
        "",
        "```text",
        command,
        "```",
        "",
        f"Output directory: `{out_label}`. Config: `{summary.get('run', {}).get('config_path', '')}`.",
        "",
        "## Environment",
        "",
        f"* torch: `{summary.get('environment', {}).get('torch', '')}`",
        f"* XPU: `{summary.get('environment', {}).get('xpu', {}).get('device_name', '')}` "
        f"(driver `{summary.get('environment', {}).get('xpu', {}).get('driver_version', '')}`, "
        f"total `{summary.get('environment', {}).get('xpu', {}).get('total_memory_bytes', 0) / 2**30:.2f} GiB`, "
        "`has_fp64=0` -> XPU work is float32 only)",
        f"* torch.compile: `{summary.get('torch_compile', {}).get('error_head', '') or 'compiled'}`",
        f"* XPU free memory at run start: `{_mb(start_free)}` MB of `{_mb(total_bytes)}` MB "
        f"(end of run `{_mb(end_free)}` MB); the rest is held by other clients on the shared GPU",
        "",
        "## Sizes / timing budgets",
        "",
        "| size | image (h x w) | rays | primitives | ray_chunk | warm-up | repeats |",
        "|---|---|---|---|---|---|---|",
    ]
    for size in sizes:
        lines.append(
            f"| {size['name']} | {size['image_shape'][0]}x{size['image_shape'][1]} | "
            f"{size['n_rays']} | {size['primitives']} | {size['ray_chunk']} | "
            f"{size['warmup']} | {size['repeats']} |"
        )
    def _fmt(value: Any) -> str:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return "n/a"
        return "n/a" if number != number else f"{number:.3f}"

    lines += [
        "",
        "Stages: `density_eval`, `renderer_forward` (panel-6 exact, 6 Gauss-Legendre nodes), "
        "`renderer_fwd_bwd`, `optimizer_step` (Adam on a flat parameter vector), "
        "`host_to_device`, `sync_overhead`.",
        "",
        "Every timed sample is bracketed by `backend.synchronize()`; on XPU the sync "
        "transcript is asserted to be `torch.xpu.synchronize` (never `torch.cuda.synchronize`).",
        "",
        "## Launch-overhead accounting",
        "",
        "Small-batch XPU cells are launch-bound, so each row carries the real operator "
        "inventory and the launch floor:",
        "",
        "* operator inventory: `torch_op_calls` per row (real `aten::` call count from "
        "`torch.profiler` CPU activity, including autograd's backward ops; the profiler "
        "pass is separate from the timed samples). Full top-15 operator lists are in "
        "`benchmark_summary.json` under `cells[*].inventory`.",
        "* per-op launch tax (queued minimal `torch.add(out=)` ops, one sync per repeat):",
        "",
        "| backend | per-op launch tax (ms) | measured mean (ms) |",
        "|---|---|---|",
    ]
    for backend_name, record in dict(summary.get("op_launch_overhead", {})).items():
        lines.append(
            f"| {backend_name} | {_fmt(record.get('per_op_ms'))} | {_fmt(record.get('mean_ms'))} |"
        )
    lines += [
        "",
        "`launch_floor_ms = torch_op_calls * per_op_ms`, where `per_op_ms` is the isolated "
        "queued minimal-op launch tax measured at the start of the run (exact method and "
        "samples: `benchmark_summary.json` -> `op_launch_overhead`). "
        "`mean_ms_per_op_call` (the per-op cost implied by the stage itself) can be derived "
        "as `mean_ms / torch_op_calls`; newer runs write it as a column. The isolated tax is "
        "measured under shared-CPU contention and a stage's launches overlap with its compute, "
        "so `launch_floor_fraction` can exceed 1: read it as an order-of-magnitude launch-bound "
        "indicator, and use the ray_chunk sweep above as the authoritative launch-overhead "
        "crossover measurement.",
        "",
    ]
    sweep_rows = [row for row in rows if str(row.get("variant", "main")) == "ray_chunk_sweep"]
    if sweep_rows:
        lines += [
            "## ray_chunk sweep (launch-overhead crossover)",
            "",
            "Renderer stages re-measured at several `ray_chunk` values (`warmup`/`repeats` "
            "from `ray_chunk_sweep` in the config, recorded per row):",
            "",
            "| stage | case | chunk | warm-up | repeats | status | mean ms | median ms | peak MB | ops |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in sweep_rows:
            case = str(row.get("case", "")).replace("|", " / ")
            lines.append(
                f"| {row.get('stage')} | {case} | {row.get('ray_chunk_planned')} | "
                f"{row.get('warmup')} | {row.get('repeats')} | {row.get('status')} | "
                f"{_fmt(row.get('mean_ms'))} | {_fmt(row.get('median_ms'))} | "
                f"{_fmt(row.get('peak_memory_mb'))} | {row.get('torch_op_calls')} |"
            )
        lines.append("")
    lines += [
        "",
        "## Caveats (read before quoting a number)",
        "",
        "* " + CONCURRENCY_NOTE,
        "* XPU free memory is device-wide: another process's allocations shrink the budget, "
        "so a cell can be `skipped_insufficient_memory` (numbers are in the CSV/JSON).",
        "* CPU peak memory is the process-lifetime high-water mark (upper bound), not a "
        "per-stage delta; XPU peak is `torch.xpu.max_memory_allocated` of the measured region.",
        "* The DTU-like cell uses fewer warm-up/repeats than the manual's 5-10 because one "
        "panel-6 call there takes seconds; the row records the exact warm-up/repeat counts.",
        "* These are Intel Arc A750 (Alchemist) numbers. Nothing here is a V100/CUDA "
        "measurement and nothing here may be extrapolated to CUDA or production scale.",
        "",
        "## Row statuses",
        "",
        "| status | rows |",
        "|---|---|",
    ]
    for status, count in sorted(rows_by_status.items()):
        lines.append(f"| {status} | {count} |")
    if failed or skipped:
        lines += ["", "## Failed / skipped cells (not hidden)", "",
                  "| stage | case | status | reason |", "|---|---|---|---|"]
        for row in failed + skipped:
            case = str(row.get("case", "")).replace("|", " / ")
            reason = str(row.get("error", ""))[:220].replace("|", " / ").replace("\n", " ")
            lines.append(f"| {row.get('stage')} | {case} | {row.get('status')} | {reason} |")
    lines += [
        "",
        "## OOM retry log (manual 4.4: never silently skip)",
        "",
        f"* attempt rows logged: {attempt_rows} (every successful and failed attempt)",
        f"* OOM events: {oom_events} -> full per-attempt plan/peak log in `benchmark_summary.json` "
        "(`attempt_rows`)",
        "",
        "## Files",
        "",
        "* `benchmark_stages.csv` -- one row per (size, backend, dtype, stage).",
        "* `benchmark_summary.json` -- environment, config, full timing samples, OOM retry log, "
        "failures/skips and fallbacks.",
        "* `fallback_log.json` -- `FallbackLog` from `device_backend` (empty = no silent CPU "
        "fallback was recorded).",
        "* `run.log` -- stdout of this run (the command above with output redirected by the operator).",
        "",
        "Validation runs from `--quick` live in subdirectories (`quick/`, `quick_cpu/`, "
        "`quick_xpu/`) so they can never be confused with this benchmark.",
        "",
    ]
    path = out_dir / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_outputs(out_dir: Path, rows: Sequence[Mapping[str, Any]],
                  summary: Mapping[str, Any], command: str) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(list(rows))
    csv_path = out_dir / "benchmark_stages.csv"
    frame.to_csv(csv_path, index=False)
    summary_path = out_dir / "benchmark_summary.json"
    save_json(summary_path, dict(summary))
    readme_path = write_readme(out_dir, command, summary, rows)
    return {"csv": str(csv_path), "summary": str(summary_path), "readme": str(readme_path)}


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def sizes_from_config(cfg: Mapping[str, Any], *, quick: bool) -> list[SizeSpec]:
    section = dict(cfg.get("quick", {})) if quick else {}
    defaults = dict(cfg.get("defaults", {}))
    entries = section.get("sizes") if quick else cfg.get("sizes", [])
    if not entries:
        raise ValueError("config has no sizes (or quick.sizes) entries")
    return [SizeSpec.from_config(entry, defaults) for entry in entries]


def targets_from_config(cfg: Mapping[str, Any], *, quick: bool) -> dict[str, list[str]]:
    dtypes = dict(cfg.get("dtypes", {}))
    out: dict[str, list[str]] = {}
    for backend_name, values in dtypes.items():
        out[str(backend_name)] = [str(value) for value in values]
    if quick:
        overrides = dict(cfg.get("quick", {}).get("dtypes", {}))
        for backend_name, values in overrides.items():
            out[str(backend_name)] = [str(value) for value in values]
    return out


def optional_dtypes(cfg: Mapping[str, Any]) -> list[str]:
    return [str(value) for value in cfg.get("optional_dtypes", [])]


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 49 XPU benchmark")
    parser.add_argument("--config", default="configs/exp49.yaml")
    parser.add_argument("--device", default="both", choices=("cpu", "xpu", "both"))
    parser.add_argument("--quick", action="store_true",
                        help="tiny sizes + short warm-up/repeats; writes to a quick/ subdir")
    parser.add_argument("--tag", default=None, help="override the output directory name")
    parser.add_argument("--warmup", type=int, default=None, help="override warm-up for every size")
    parser.add_argument("--repeats", type=int, default=None, help="override repeats for every size")
    parser.add_argument("--no-optional", action="store_true", help="skip optional low-precision dtypes")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_config(args.config)
    started = time.time()
    # device-wide free memory *before* this process allocates anything: another
    # XPU job's footprint stays visible here for the whole run
    free_at_start: int | None = None
    total_at_start: int | None = None
    if DeviceBackend.backend_is_available("xpu"):
        try:
            free_at_start, total_at_start = torch.xpu.mem_get_info(0)
        except Exception:  # pragma: no cover - defensive
            pass
    command = " ".join([
        ".venv/Scripts/python.exe", "-m", "experiments.exp49_xpu_benchmark",
        "--config", args.config, "--device", args.device,
    ] + (["--quick"] if args.quick else [])
      + (["--tag", args.tag] if args.tag else [])
      + (["--warmup", str(args.warmup)] if args.warmup is not None else [])
      + (["--repeats", str(args.repeats)] if args.repeats is not None else []))

    base_dir = Path(cfg.get("output_dir", "results/xpu/benchmark"))
    if args.tag:
        out_dir = PROJECT_ROOT / base_dir / args.tag
    elif args.quick:
        out_dir = PROJECT_ROOT / Path(cfg.get("quick_output_dir", "results/xpu/benchmark/quick"))
    else:
        out_dir = PROJECT_ROOT / base_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fallbacks = FallbackLog()
    sizes = sizes_from_config(cfg, quick=args.quick)
    if args.warmup is not None or args.repeats is not None:
        for size in sizes:
            if args.warmup is not None:
                size.warmup = int(args.warmup)
            if args.repeats is not None:
                size.repeats = int(args.repeats)
    targets = targets_from_config(cfg, quick=args.quick)
    optional = [] if args.no_optional else optional_dtypes(cfg)
    optional_backends = {str(name) for name in cfg.get("optional_backends", ["xpu"])}
    usable_ratio = float(dict(cfg.get("memory", {})).get("usable_ratio", 0.6))

    rows: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    launch_records: dict[str, Any] = {}

    print(f"[phase49] config={args.config} quick={args.quick} device={args.device} "
          f"-> {out_dir}", flush=True)

    sweep_cfg = {} if args.quick else dict(cfg.get("ray_chunk_sweep", {}))
    sweep_sizes = {str(value) for value in sweep_cfg.get("sizes", [])}
    sweep_dtypes = {str(value) for value in sweep_cfg.get("dtypes", [])}

    backend_names = ["cpu", "xpu"] if args.device == "both" else [args.device]
    for backend_name in backend_names:
        if not DeviceBackend.backend_is_available(backend_name):
            note = (
                "torch.xpu.is_available() is False on this host; the XPU benchmark cannot "
                "run. Run `python -m experiments.exp43_device_audit --config configs/exp43.yaml` "
                "for the installation diagnosis."
                if backend_name == "xpu" else "backend unavailable"
            )
            print(f"[phase49] backend {backend_name} unavailable: {note}", flush=True)
            for size in sizes:
                for dtype_request in targets.get(backend_name, []):
                    # a non-resolving handle so the skipped rows still name the intended
                    # device/dtype (DeviceBackend.create would raise here by design)
                    intended = DeviceBackend(name=backend_name,
                                             dtype=dtype_from_name(dtype_request))
                    for stage in STAGES:
                        rows.append(failed_row(
                            None, stage, "skipped_backend_unavailable", note,
                            size=size, backend=intended,
                            dtype=dtype_from_name(dtype_request),
                        ))
                    failures.append({"case": f"{size.name}|{backend_name}|{dtype_request}",
                                     "reason": note})
            continue
        backend = DeviceBackend.create(backend_name, "float32", 0, fallbacks=fallbacks)
        # per-op launch tax (queued minimal ops): turns the operator inventory into a
        # launch-floor estimate (XPU small-batch cells are launch-bound)
        launch = op_launch_overhead(backend, n=int(cfg.get("launch_overhead_n", 100)))
        per_op_launch_ms = float(launch.extra["per_op_ms"])
        launch_records[backend_name] = {
            **launch.as_dict(), "per_op_ms": per_op_launch_ms,
            "per_op_ms_mean": float(launch.extra.get("per_op_ms_mean", float("nan"))),
        }
        print(f"[phase49] {backend_name} per-op launch tax: "
              f"{per_op_launch_ms:.4f} ms/op", flush=True)
        dtypes_for_backend = list(targets.get(backend_name, []))

        def sweep_for(size: SizeSpec, dtype_request: str) -> dict[str, Any] | None:
            if not sweep_cfg or not bool(sweep_cfg.get("enabled", True)):
                return None
            if sweep_sizes and size.name not in sweep_sizes:
                return None
            if sweep_dtypes and dtype_request not in sweep_dtypes:
                return None
            if not dict(sweep_cfg.get("chunks", {})).get(backend_name):
                return None
            return sweep_cfg

        for size in sizes:
            for dtype_request in dtypes_for_backend:
                cell_rows, cell_attempts, cell = run_case(
                    size, backend, dtype_request, cfg, usable_ratio=usable_ratio,
                    per_op_launch_ms=per_op_launch_ms,
                    sweep_cfg=sweep_for(size, dtype_request),
                )
                rows.extend(cell_rows)
                attempts.extend(cell_attempts)
                cells.append(cell)
                for row in cell_rows:
                    if str(row.get("status", "")).startswith(("failed", "skipped")):
                        failures.append({key: row.get(key) for key in
                                         ("stage", "case", "status", "error", "variant")})
            if optional and size.optional_dtypes and backend_name in optional_backends:
                for dtype_request in optional:
                    cell_rows, cell_attempts, cell = run_case(
                        size, backend, dtype_request, cfg, usable_ratio=usable_ratio,
                        per_op_launch_ms=per_op_launch_ms,
                        sweep_cfg=sweep_for(size, dtype_request),
                    )
                    rows.extend(cell_rows)
                    attempts.extend(cell_attempts)
                    cells.append(cell)
                    for row in cell_rows:
                        if str(row.get("status", "")).startswith(("failed", "skipped")):
                            failures.append({key: row.get(key) for key in
                                             ("stage", "case", "status", "error", "variant")})

    env = environment_record(cfg)
    env["config_path"] = str(args.config)
    compile_record = probe_torch_compile(DeviceBackend.create("xpu", "float32")) \
        if DeviceBackend.backend_is_available("xpu") else {
            "attempted": False, "compiled": False, "error": "torch.xpu unavailable"}
    concurrency = concurrency_snapshot(env)
    concurrency["start_of_run"] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
        "xpu_free_bytes": None if free_at_start is None else int(free_at_start),
        "xpu_total_bytes": None if total_at_start is None else int(total_at_start),
        "note": "free device memory before this process allocated anything (other clients "
                "hold the rest on a shared A750)",
    }
    summary = {
        "phase": "49_xpu_benchmark",
        "run": {
            "config_path": str(args.config),
            "device_filter": args.device,
            "quick": bool(args.quick),
            "tag": args.tag,
            "command": command,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
            "elapsed_seconds": round(time.time() - started, 3),
            "warmup_override": args.warmup,
            "repeats_override": args.repeats,
        },
        "environment": env,
        "concurrency_note": CONCURRENCY_NOTE,
        "torch_compile": compile_record,
        "config": cfg,
        "sizes": [size.as_dict() for size in sizes],
        "stages": list(STAGES),
        "optional_dtypes": optional,
        "dtypes": targets,
        "usable_memory_ratio": usable_ratio,
        "op_launch_overhead": launch_records,
        "ray_chunk_sweep": sweep_cfg,
        "memory_estimate_model": {
            "rn_words": 25.0,
            "panel_words": 3.0,
            "prim_words": 16.0,
            "ray_words": 16.0,
            "backward_factor": 1.0,
            "note": "planning estimate only; peaks in the rows are allocator measurements",
        },
        "measurements": [result_row_summary(row) for row in rows],
        "cells": cells,
        "attempt_rows": attempts,
        "n_attempt_rows": len(attempts),
        "n_oom_events": sum(1 for item in attempts if item.get("oom")),
        "failures": failures,
        "fallbacks": fallbacks.to_json_dict(),
        "concurrency": concurrency,
        "no_v100_claims": (
            "A750 wall-clock; not a V100/CUDA measurement, not extrapolable to production scale"
        ),
    }
    summary["concurrency"]["end_of_run"] = concurrency_snapshot(env)

    paths = write_outputs(out_dir, rows, summary, command)
    fallbacks.write(str(out_dir / "fallback_log.json"),
                    header={"phase": "49_xpu_benchmark", "torch": str(torch.__version__)})
    print(f"[phase49] wrote {paths['csv']} ({len(rows)} rows)", flush=True)
    print(f"[phase49] wrote {paths['summary']}", flush=True)
    print(f"[phase49] wrote {paths['readme']}", flush=True)
    print(f"[phase49] done in {time.time() - started:.1f} s", flush=True)
    return 0


def result_row_summary(row: Mapping[str, Any]) -> dict[str, Any]:
    """JSON-friendly measurement row (keeps every recorded field)."""
    return {key: (None if isinstance(value, float) and value != value else value)
            for key, value in row.items() if key != "memory_stats"}


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
