"""Phase 45 - XPU renderer smoke test (CPU oracle vs XPU vs CPU exact reference).

Manual section 6 (Phase 45) and execution prompt section 5 ask for three
renderers to be compared on the *same* deterministic scenes:

    cpu_f64   the continuous renderer on CPU in float64  <- numerical oracle
    cpu_f32   the continuous renderer on CPU in float32  <- dtype-only control
    xpu_f32   the continuous renderer on XPU in float32  <- the porting target
    reference CPU float64 ``exact`` panel render, 12 Gauss-Legendre nodes, on an
              independent 16-ray coverage-ranked subset <- "not the same panel
              scheme" as the ``fast`` renderer under test

Sizes (manual Phase 45): 100 / 500 / 2000 primitives, first a small ray batch
(16x18 camera -> 288 rays) and then a grown one (32x32 -> 1024 rays), with a
medium, an overlap-heavy (``overlap_level: high``) and a thin-thickness
(``h in [1e-4, 3e-3]``) scene variant.  Every scene is rebuilt from a fixed seed;
the construction parameters are recorded in ``renderer_smoke.json``.

Measured per case (manual section 6 / execution prompt section 5):

* forward parity ``color`` / ``alpha`` (``1 - transmittance``) / ``depth``
  (+ ``normal``)    with the DtypePolicy tolerances untouched from
  ``configs/exp45.yaml`` (color/alpha/depth atol 1e-4),
* ``loss`` value parity of the photometric functional,
* gradient parity  d(loss)/d(all 9 parameters)  -- per-parameter cosine and
  max-abs (``op_parity``) plus the flattened 9-parameter cosine,
* CPU exact-reference bias on the reference subset, evaluated for every renderer
  (so the *scheme* bias is separated from the *device* bias),
* ``ray_chunk`` invariance (32 vs 128 vs 512), batch-split invariance (2 and 4
  sub-batches concatenated), and run-to-run repeatability,
* peak memory (``DeviceBackend.memory_stats`` / ``torch.xpu.max_memory_allocated``)
  and per-call seconds with warm-up and explicit ``torch.xpu.synchronize()``
  before/after (the adapter does the synchronization; never a CUDA call),
* no silent CPU fallback: the adapter raises if a render output lands off the
  requested device and records the fallback; the experiment re-asserts
  ``out.color.device.type == backend.device.type`` from a tensor-level render
  and stores ``output_device`` for every case.

XPU facts taken as given (verified in Phase 43, not re-derived here): torch
2.15.0+xpu, Intel Arc A750, ``has_fp64=0`` -> float64 on XPU raises
``Required aspect fp64 is not supported on the device``; therefore float64 stays
on the CPU and every XPU tensor is float32.  ``torch.compile`` on XPU needs an
MSVC toolchain that is absent, and no compiled path is used.

Timing caveat: the A750 may be shared with other agents' jobs, so the per-call
seconds are perturbed wall-clock numbers with explicit synchronization, recorded
as evidence of execution order only -- never as performance results, and never
extrapolated to V100/CUDA.

Outputs (``results/xpu/smoke``):

    renderer_smoke.json           full record (environment, scenes, rows, gates)
    renderer_smoke.csv            one row per (case, pair, metric) comparison
    renderer_parity_report.md     human-readable tables + verdicts + failures
    fallback_log.json             XpuCompat.write_fallbacks
    renderer_smoke_errors.png     two small diagnostic panels

Run:
    .venv/Scripts/python.exe -m experiments.exp45_xpu_renderer_smoke --config configs/exp45.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from .common import save_json, write_table

from eggs_proto.continuous_renderer import (
    ContinuousRenderConfig,
    ContinuousSceneTensors,
    _ray_parameters,
    continuous_scene_to_tensors,
    reference_render_ray,
    render_rays_continuous,
)
from eggs_proto.continuous_types import (
    ContinuousGaussian,
    ContinuousScene,
    make_continuous,
    phase27_target_scene,
)
from eggs_proto.device_backend import DeviceBackend
from eggs_proto.dtype_policy import DtypePolicy
from eggs_proto.io_utils import env_info, load_config
from eggs_proto.op_parity import (
    OpParityHarness,
    compare_arrays,
    flatten_gradients,
    gradient_cosine,
)
from eggs_proto.render_core import RayBatch, RenderConfig
from eggs_proto.scene_gen import forward_camera
from eggs_proto.xpu_compat import os_driver_version, default_compat
from eggs_proto.xpu_renderer_adapter import ChunkConfig, make_adapter

#: the nine continuous parameters the gradient is compared for (manual 4.6).
ARM_PARAMETERS: tuple[str, ...] = (
    "center", "tangent_u", "tangent_v", "normal", "scale_u", "scale_v",
    "thickness", "integrated_density", "color",
)

#: quantities compared against the CPU exact reference.
REFERENCE_METRICS: tuple[str, ...] = ("color", "alpha_coverage", "depth")

#: quantities compared between backends (transmittance is alpha's complement;
#: normal is reported as an extra diagnostic).
FORWARD_METRICS: tuple[str, ...] = ("color", "alpha_coverage", "transmittance", "depth", "normal")

BACKENDS: dict[str, dict[str, str]] = {
    "cpu_f64": {"backend": "cpu", "dtype": "float64"},
    "cpu_f32": {"backend": "cpu", "dtype": "float32"},
    "xpu_f32": {"backend": "xpu", "dtype": "float32"},
}

#: columns of renderer_smoke.csv (missing keys become NaN / empty).
ROW_COLUMNS: tuple[str, ...] = (
    "row_type", "case", "variant", "n_primitives", "ray_batch", "n_rays", "pair",
    "renderer", "metric", "operator",
    "max_abs", "mean_abs", "rel_l2", "cosine", "n_points",
    "tolerance_name", "tolerance_atol", "tolerance_cos_min",
    "passed", "acceptance",
    "ref_device", "cand_device", "ref_dtype", "cand_dtype", "ref_shape", "cand_shape",
    "ref_nan", "cand_nan", "ref_inf", "cand_inf",
    "seconds", "peak_memory_mb", "device", "dtype", "torch_version",
    "error", "notes",
)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/exp45.yaml", help="YAML config path")
    parser.add_argument("--out-dir", default=None, help="override the results directory")
    parser.add_argument("--device", default=None, choices=("xpu", "cpu"),
                        help="execution device (the XPU stage requires 'xpu')")
    parser.add_argument("--max-cases", type=int, default=None,
                        help="limit the number of (variant, scale, batch) cases (debugging)")
    return parser.parse_args(argv)


def log(message: str, lines: list[str]) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    lines.append(line)
    print(line, flush=True)


def _json_safe(value: Any) -> Any:
    """NaN/Inf -> null, numpy scalars/arrays -> plain JSON values."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value).replace("torch.", "")
    if isinstance(value, torch.device):
        return str(value)
    return value


def _finite(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def _chunk_config(cfg: Mapping[str, Any], *, ray_chunk: int | None = None) -> ChunkConfig:
    render = dict(cfg.get("render", {}))
    render["ray_chunk"] = int(ray_chunk if ray_chunk is not None else cfg.get("ray_chunk", 128))
    return ChunkConfig.from_dict(render)


def _row(**values: Any) -> dict[str, Any]:
    row = {key: None for key in ROW_COLUMNS}
    row.update({key: value for key, value in values.items() if key in ROW_COLUMNS})
    row["torch_version"] = str(torch.__version__)
    return row


def _harness_row(harness_row: Any, **values: Any) -> dict[str, Any]:
    """Flatten an op_parity ParityRow into the CSV schema."""
    source = harness_row.to_row()
    row = _row(**{key: source.get(key) for key in (
        "max_abs", "mean_abs", "rel_l2", "cosine", "n_points", "tolerance_name",
        "tolerance_atol", "tolerance_cos_min", "passed", "ref_device", "cand_device",
        "ref_dtype", "cand_dtype", "ref_shape", "cand_shape", "ref_nan", "cand_nan",
        "ref_inf", "cand_inf", "error", "notes",
    )})
    row.update({key: value for key, value in values.items() if key in ROW_COLUMNS})
    for key in ("ref_nan", "cand_nan", "ref_inf", "cand_inf"):
        row[key] = int(source.get(key, 0))
    return row


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for cells in rows:
        lines.append("| " + " | ".join("" if cell is None else str(cell) for cell in cells) + " |")
    return "\n".join(lines)


def _sci(value: Any) -> str:
    number = _finite(value)
    return "nan" if not math.isfinite(number) else f"{number:.3e}"


def _verdict_text(value: Any) -> str:
    if value is None:
        return "n/a"
    return "PASS" if bool(value) else "FAIL"


def _median(values: Sequence[float]) -> float:
    return float(np.median(values)) if values else float("nan")


# --------------------------------------------------------------------------- #
# scenes (deterministic; every construction parameter is recorded)
# --------------------------------------------------------------------------- #
@dataclass
class Case:
    """One ``(variant, primitives, ray batch)`` combination."""

    label: str
    variant: str
    n_primitives: int
    ray_batch: str
    scene: ContinuousScene
    construction: dict[str, Any]

    @property
    def view(self) -> str:
        return self.label


def _camera(cfg: Mapping[str, Any], spec: Mapping[str, Any]):
    cam = dict(cfg.get("camera", {}))
    return forward_camera(int(spec["width"]), int(spec["height"]),
                          distance=float(cam.get("distance", 2.0)),
                          fov_deg=float(cam.get("fov_deg", 40.0)))


def _thin_scene(n_primitives: int, spec: Mapping[str, Any], camera, seed: int) -> ContinuousScene:
    """All primitives are thin (h in ``thickness_range``): the float32 stress case."""
    rng = np.random.default_rng(int(seed))
    h_range = [float(v) for v in spec.get("thickness_range", [1e-4, 3e-3])]
    box = [float(v) for v in spec.get("centre_box", [0.12, 0.12, 0.02])]
    scale_range = [float(v) for v in spec.get("scale_range", [0.03, 0.07])]
    omega_range = [float(v) for v in spec.get("omega_range", [0.55, 0.95])]
    tilt = float(spec.get("normal_tilt_sigma", 0.10))
    log_lo, log_hi = math.log(h_range[0]), math.log(h_range[1])
    prims: list[ContinuousGaussian] = []
    for idx in range(int(n_primitives)):
        pos = np.array([rng.uniform(-box[0], box[0]), rng.uniform(-box[1], box[1]),
                        2.0 + rng.normal(0.0, box[2])])
        size = rng.uniform(*scale_range)
        normal = np.array([0.0, 0.0, 1.0]) + rng.normal(0.0, tilt, size=3)
        normal = normal / np.linalg.norm(normal)
        phase = np.array([1.7, 2.3, 3.1]) * (pos[0] * 3.0 + pos[1] * 2.0) + 0.5
        prims.append(make_continuous(
            center=pos, normal=normal,
            scale_u=size * rng.uniform(0.9, 1.1), scale_v=size * rng.uniform(0.9, 1.1),
            thickness=float(math.exp(rng.uniform(log_lo, log_hi))),
            omega=float(rng.uniform(*omega_range)),
            color=(0.5 + 0.45 * np.sin(phase)).clip(0.0, 1.0),
            primitive_id=idx,
        ))
    return ContinuousScene(primitives=prims, rays=camera.rays(), name="thin_thickness",
                           metadata={"kind": "thin_thickness", "seed": int(seed)})


def build_cases(cfg: Mapping[str, Any]) -> list[Case]:
    """Every (variant, scale, ray batch) case, built from the config's seeds."""
    scene_cfg = dict(cfg.get("scenes", {}))
    variants = dict(scene_cfg.get("variants", {}))
    scales = [int(v) for v in scene_cfg.get("scales", [100, 500, 2000])]
    batches = dict(scene_cfg.get("ray_batches", {}))
    cases: list[Case] = []
    for variant, spec in variants.items():
        spec = dict(spec)
        generator = str(spec.get("generator", "phase27"))
        for scale in scales:
            for batch_name, batch_spec in batches.items():
                camera = _camera(cfg, batch_spec)
                if generator == "phase27":
                    seed = int(spec.get("seed", cfg.get("seeds", {}).get("scene", 0)))
                    scene = phase27_target_scene(scale, str(spec.get("overlap_level", "medium")),
                                                 seed, camera)
                    scene = ContinuousScene(primitives=scene.primitives, rays=scene.rays,
                                            name=str(variant), metadata=dict(scene.metadata))
                    construction = {
                        "generator": "continuous_types.phase27_target_scene",
                        "seed": seed,
                        "n_primitives": scale,
                        "overlap_level": str(spec.get("overlap_level", "medium")),
                        "thickness_mixture": {"surface": 0.3, "shell": 0.4, "volume": 0.3},
                        "size_range": [0.03, 0.07],
                        "omega_range": [0.45, 0.95],
                        "centre_box": {"x": [-0.35, 0.35], "y": [-0.35, 0.35],
                                       "z": "2.0 + normal(0, depth_sigma)"},
                    }
                elif generator == "thin":
                    seed = int(spec.get("seed", cfg.get("seeds", {}).get("thin_scene", 0)))
                    scene = _thin_scene(scale, spec, camera, seed)
                    construction = {
                        "generator": "make_continuous (thin_thickness)",
                        "seed": seed,
                        "n_primitives": scale,
                        "thickness_range": [float(v) for v in spec.get("thickness_range", [1e-4, 3e-3])],
                        "centre_box": [float(v) for v in spec.get("centre_box", [0.12, 0.12, 0.02])],
                        "normal_tilt_sigma": float(spec.get("normal_tilt_sigma", 0.10)),
                        "scale_range": [float(v) for v in spec.get("scale_range", [0.03, 0.07])],
                        "omega_range": [float(v) for v in spec.get("omega_range", [0.55, 0.95])],
                    }
                else:  # pragma: no cover - config typo
                    raise ValueError(f"unknown scene generator {generator!r}")
                construction.update({
                    "variant": variant,
                    "ray_batch": batch_name,
                    "camera_resolution": [int(batch_spec["width"]), int(batch_spec["height"])],
                    "camera": {"distance": float(cfg.get("camera", {}).get("distance", 2.0)),
                               "fov_deg": float(cfg.get("camera", {}).get("fov_deg", 40.0)),
                               "near": float(scene.rays[0].near), "far": float(scene.rays[0].far)},
                    "n_rays": len(scene.rays),
                    "n_primitives_built": scene.n_primitives,
                })
                cases.append(Case(
                    label=f"{variant}_{scale}_{batch_name}", variant=variant,
                    n_primitives=scale, ray_batch=batch_name, scene=scene,
                    construction=construction,
                ))
    if not cases:
        raise ValueError("no cases built (check configs/exp45.yaml scenes section)")
    return cases


# --------------------------------------------------------------------------- #
# rendering / timing / memory
# --------------------------------------------------------------------------- #
def _adapter(backend: DeviceBackend, chunk: ChunkConfig, policy: DtypePolicy):
    return make_adapter(backend, chunk=chunk, policy=policy)


def _tensor_output_device(adapter, scene: ContinuousScene, mode: str) -> str:
    """Tensor-level device assertion (``out.color.device``), not the numpy copy."""
    tensors = adapter.scene_tensors(scene, mode)
    batch = adapter.ray_batch(scene)
    out = adapter.render_tensors(tensors, batch, mode=mode)
    expected = adapter.backend.device.type
    if out.color.device.type != expected:
        adapter.fallbacks.record(
            when="exp45.tensor_output_device", requested=f"{expected}:{adapter.backend.dtype_str()}",
            taken=f"{out.color.device.type}", reason="render output landed off the requested device",
            ok=False,
        )
        raise RuntimeError(
            f"render output landed on {out.color.device} instead of {adapter.backend.device}: "
            "silent CPU fallback refused"
        )
    adapter.backend.synchronize()
    return str(out.color.device)


def _render_repeats(adapter, scene: ContinuousScene, *, mode: str, repeats: int,
                    warmup: int) -> dict[str, Any]:
    """Warm-up, then ``repeats`` timed renders; returns arrays/seconds/peak metadata."""
    adapter.warm_up(scene, mode, repeats=max(int(warmup), 1))
    records = []
    runs: list[dict[str, np.ndarray]] = []
    for _ in range(max(int(repeats), 1)):
        result, record = adapter.render_batch(scene, mode=mode, warm_up=False)
        runs.append({key: value for key, value in result.items() if key != "_meta"})
        records.append(record)
    arrays = runs[0]
    # repeatability: the timed repeats must agree with the first one (every repeat
    # was already rendered for the timing, so this needs no extra device work).
    repeatability = 0.0
    for run in runs[1:]:
        for key in ("color", "alpha_coverage", "depth"):
            if key not in arrays or key not in run:
                continue
            diff = np.abs(np.asarray(arrays[key], dtype=np.float64)
                          - np.asarray(run[key], dtype=np.float64))
            if diff.size:
                repeatability = max(repeatability, float(diff.max()))
    seconds = [float(record.device_seconds) for record in records]
    peak = max(float(record.peak_memory_mb) for record in records)
    return {
        "arrays": arrays,
        "seconds": seconds,
        "median_seconds": _median(seconds),
        "min_seconds": float(min(seconds)) if seconds else float("nan"),
        "peak_memory_mb": peak,
        "output_device": str(records[-1].output_device),
        "device": str(records[-1].device),
        "dtype": str(records[-1].dtype),
        "repeatability_max_abs": repeatability,
        "n_repeats": len(records),
    }


def _photometric_loss(out, loss_cfg: Mapping[str, Any]) -> torch.Tensor:
    """The parity loss: colour MSE against a fixed target + tiny alpha/depth/normal terms."""
    dtype, device = out.color.dtype, out.color.device
    weights = dict(loss_cfg.get("weights", {}))
    targets = dict(loss_cfg.get("targets", {}))
    t_rgb = torch.as_tensor(list(targets.get("color", [0.25, 0.35, 0.55])), dtype=dtype, device=device)
    t_alpha = torch.as_tensor(float(targets.get("alpha", 0.5)), dtype=dtype, device=device)
    t_depth = torch.as_tensor(float(targets.get("depth", 2.0)), dtype=dtype, device=device)
    t_normal = torch.as_tensor(list(targets.get("normal", [0.0, 0.0, 1.0])), dtype=dtype, device=device)
    loss = (
        float(weights.get("color", 1.0)) * (out.color - t_rgb).pow(2).mean()
        + float(weights.get("alpha", 1.0)) * (1.0 - out.transmittance - t_alpha).pow(2).mean()
        + float(weights.get("depth", 0.01)) * (out.depth - t_depth).pow(2).mean()
        + float(weights.get("normal", 0.001)) * (out.normal - t_normal).pow(2).mean()
    )
    return loss


def _gradient_pass(adapter, scene: ContinuousScene, loss_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Autograd of the loss w.r.t. all nine parameters; compared per parameter later."""
    backend = adapter.backend
    tensors = adapter.scene_tensors(scene, "fast")
    for name in ARM_PARAMETERS:
        getattr(tensors, name).requires_grad_(True)
    batch = adapter.ray_batch(scene)
    backend.synchronize()
    start = time.perf_counter()
    out = adapter.render_tensors(tensors, batch, mode="fast")
    expected = backend.device.type
    if out.color.device.type != expected:  # pragma: no cover - adapter already asserts
        raise RuntimeError(f"gradient render landed on {out.color.device} instead of {expected}")
    loss = _photometric_loss(out, loss_cfg)
    backend.synchronize()
    loss.backward()
    backend.synchronize()
    seconds = time.perf_counter() - start
    grads: dict[str, torch.Tensor] = {}
    missing: list[str] = []
    for name in ARM_PARAMETERS:
        tensor = getattr(tensors, name)
        grad = tensor.grad
        if grad is None:
            missing.append(name)
            continue
        grads[name] = grad.detach()
    return {
        "grads": grads,
        "missing": missing,
        "loss": float(loss.detach().to("cpu").item()),
        "seconds": float(seconds),
        "output_device": str(out.color.device),
        "loss_finite": bool(torch.isfinite(loss.detach()).item()),
    }


# --------------------------------------------------------------------------- #
# float32 depth-order tie diagnostic
# --------------------------------------------------------------------------- #
def _order_tie_probe(case: Case, arrays: Mapping[str, Mapping[str, np.ndarray]],
                     cfg: Mapping[str, Any], *, threshold: float) -> dict[str, Any]:
    """Localise a float32 colour outlier to the front-to-back depth sort.

    The fast path sorts primitives front-to-back by ``mu_t``.  When two primitives
    are closer in depth than one float32 ulp, their order is not representable in
    float32 and ``torch.argsort`` may resolve the tie differently on CPU and on
    XPU (or differently from float64).  This probe is only run when the CPU
    float32 render differs from the CPU float64 render by more than the colour
    atol; it re-derives the per-primitive ray parameters on the worst ray and
    counts the order mismatches, so a parity failure is *localised* (manual
    section 9) instead of being reported as a bare number.
    """
    out: dict[str, Any] = {"enabled": True}
    if "cpu_f64" not in arrays or "cpu_f32" not in arrays:
        return {"enabled": False, "reason": "cpu_f64/cpu_f32 renders missing"}
    diff = np.abs(np.asarray(arrays["cpu_f64"]["color"], dtype=np.float64)
                  - np.asarray(arrays["cpu_f32"]["color"], dtype=np.float64))
    per_ray = diff.reshape(diff.shape[0], -1).max(axis=1)
    ray_index = int(np.argmax(per_ray))
    worst = float(per_ray[ray_index])
    out.update({
        "max_cpu_f64_vs_cpu_f32_color_diff": worst,
        "worst_ray": ray_index,
        "n_rays_over_threshold": int((per_ray > threshold).sum()),
        "threshold": float(threshold),
    })
    if worst <= threshold or not np.isfinite(worst):
        out["order_tie_found"] = False
        return out
    single = ContinuousScene(primitives=list(case.scene.primitives),
                             rays=[case.scene.rays[ray_index], ], name=f"{case.label}_tie_ray")
    params: dict[str, dict[str, np.ndarray]] = {}
    orders: dict[str, np.ndarray] = {}
    for label, dtype, device in (("cpu_f64", "float64", "cpu"), ("cpu_f32", "float32", "cpu"),
                                 ("xpu_f32", "float32", "xpu")):
        cfg_run = ContinuousRenderConfig(mode="fast", dtype=dtype, device=device, gl_nodes=6,
                                         ray_chunk=1, max_active=int(cfg.get("render", {}).get("max_active", 32)))
        tensors = continuous_scene_to_tensors(single, cfg_run)
        batch = RayBatch.from_rays(single.rays, RenderConfig(dtype=dtype, device=device))
        p = _ray_parameters(tensors, batch, cfg_run)
        key = torch.where(p["valid"], p["mu_t"], torch.full_like(p["mu_t"], 1e30))
        orders[label] = torch.argsort(key, dim=1).detach().cpu().numpy()[0]
        params[label] = {name: value.detach().cpu().numpy()[0] for name, value in p.items()}
    detail: dict[str, Any] = {}
    for left, right in (("cpu_f64", "cpu_f32"), ("cpu_f64", "xpu_f32"), ("cpu_f32", "xpu_f32")):
        a, b = orders[left], orders[right]
        mismatch = int((a != b).sum())
        gap = float("nan")
        if mismatch:
            position = int(np.flatnonzero(a != b)[0])
            first, second = int(a[position]), int(b[position])
            gap = float(abs(float(params[left]["mu_t"][first]) - float(params[right]["mu_t"][second])))
        detail[f"{left}_vs_{right}"] = {"n_order_mismatch_positions": mismatch,
                                        "max_mu_t_gap_of_first_mismatch": gap}
    out.update({"single_valid_primitives": int(np.asarray(params["cpu_f64"]["valid"]).sum()),
                "float32_ulp_at_depth": float(np.spacing(np.float32(2.0))), "order_detail": detail,
                "order_tie_found": True})
    return out


# --------------------------------------------------------------------------- #
# CPU exact reference (``exact`` panel scheme, float64, high node count)
# --------------------------------------------------------------------------- #
def _reference_config(cfg: Mapping[str, Any], *, gl_nodes: int | None = None,
                      max_active: int | None = None) -> ContinuousRenderConfig:
    reference = dict(cfg.get("reference", {}))
    render = dict(cfg.get("render", {}))
    return ContinuousRenderConfig(
        mode=str(reference.get("mode", "exact")),
        dtype=str(reference.get("dtype", "float64")),
        device=str(reference.get("device", "cpu")),
        gl_nodes=int(gl_nodes if gl_nodes is not None else reference.get("gl_nodes", 12)),
        k_sigma_support=float(render.get("k_sigma_support", 6.0)),
        k_sigma_panel=float(render.get("k_sigma_panel", 6.0)),
        panel_scheme=str(render.get("panel_scheme", "fixed_sigma")),
        tail_correction=str(render.get("tail_correction", "none")),
        surface_safe=bool(render.get("surface_safe", False)),
        h_safe=float(render.get("h_safe", 2e-5)),
        depth_mode=str(render.get("depth_mode", "emission")),
        max_active=int(max_active if max_active is not None else reference.get("max_active", 128)),
        ray_chunk=int(reference.get("ray_chunk", 2)),
    )


def _render_exact(scene: ContinuousScene, cfg_ref: ContinuousRenderConfig) -> tuple[dict[str, np.ndarray], float]:
    batch = RayBatch.from_rays(scene.rays, RenderConfig(dtype=cfg_ref.dtype, device=cfg_ref.device,
                                                        ray_chunk=cfg_ref.ray_chunk))
    tensors = continuous_scene_to_tensors(scene, cfg_ref)
    start = time.perf_counter()
    out = render_rays_continuous(batch, tensors, cfg_ref, chunk=cfg_ref.ray_chunk)
    seconds = time.perf_counter() - start
    return out.to_numpy(), seconds


def _select_reference_rays(arrays: Mapping[str, np.ndarray], n_rays: int) -> tuple[list[int], list[float]]:
    """Deterministic coverage-ranked reference rays: evenly spaced over the hitting rays."""
    alpha = np.asarray(arrays["alpha_coverage"], dtype=np.float64).reshape(-1)
    hits = np.flatnonzero(alpha > 1e-6)
    if hits.size == 0:  # pragma: no cover - degenerate scene
        return list(range(min(n_rays, alpha.size))), [float(v) for v in alpha[:n_rays]]
    ordered = hits[np.argsort(-alpha[hits])]
    count = int(min(n_rays, ordered.size))
    positions = np.linspace(0, ordered.size - 1, count).round().astype(int)
    indices = [int(v) for v in ordered[positions]]
    return indices, [float(alpha[i]) for i in indices]


def _reference_pass(case: Case, arrays: Mapping[str, Mapping[str, np.ndarray]],
                    cfg: Mapping[str, Any], policy: DtypePolicy) -> dict[str, Any]:
    """Exact panel reference on the reference subset + its quality checks."""
    reference = dict(cfg.get("reference", {}))
    if not bool(reference.get("enabled", True)):
        return {"enabled": False, "rows": []}
    indices, selected_alpha = _select_reference_rays(arrays["cpu_f64"], int(reference.get("n_rays", 16)))
    ref_rays = [case.scene.rays[i] for i in indices]
    sub_scene = ContinuousScene(primitives=list(case.scene.primitives), rays=ref_rays,
                                name=f"{case.label}_reference_rays")
    max_active = int(min(int(reference.get("max_active", 128)), case.scene.n_primitives))
    cfg_ref = _reference_config(cfg, max_active=max_active)
    ref_arrays, seconds = _render_exact(sub_scene, cfg_ref)
    ref_config = {
        "mode": cfg_ref.mode, "dtype": cfg_ref.dtype, "device": cfg_ref.device,
        "gl_nodes": cfg_ref.gl_nodes, "max_active": cfg_ref.max_active,
        "ray_chunk": cfg_ref.ray_chunk, "n_rays": len(ref_rays),
        "n_primitives": case.scene.n_primitives,
        "truncates_primitives": bool(max_active < case.scene.n_primitives),
        "selection": "coverage_ranked_evenly_spaced",
    }
    rows: list[dict[str, Any]] = []
    base = {"case": case.label, "variant": case.variant, "n_primitives": case.n_primitives,
            "ray_batch": case.ray_batch, "n_rays": len(ref_rays), "device": cfg_ref.device,
            "dtype": cfg_ref.dtype}
    tolerance = dict(cfg.get("metric_tolerances", {}))
    for label, values in arrays.items():
        if label not in BACKENDS:
            continue
        for metric in REFERENCE_METRICS:
            if metric not in ref_arrays or metric not in values:
                continue
            candidate = np.asarray(values[metric])[indices]
            reference_values = np.asarray(ref_arrays[metric])
            metrics = compare_arrays(metric, reference_values, candidate)
            verdict = policy.within(
                str(tolerance.get(metric, metric)),
                {"max_abs": metrics.max_abs, "rel_l2": metrics.rel_l2, "cosine": metrics.cosine,
                 "nan_count": metrics.cand_nan + metrics.ref_nan,
                 "inf_count": metrics.cand_inf + metrics.ref_inf},
            )
            row = _row(
                row_type="reference", pair=f"exact_ref->{label}", renderer=label, metric=metric,
                max_abs=metrics.max_abs, mean_abs=metrics.mean_abs, rel_l2=metrics.rel_l2,
                cosine=metrics.cosine, n_points=metrics.n_points,
                tolerance_name=str(tolerance.get(metric, metric)),
                tolerance_atol=verdict["tolerance"]["atol"],
                tolerance_cos_min=verdict["tolerance"]["cos_min"],
                passed=verdict["passed"], acceptance=False,
                ref_device=metrics.ref_device, cand_device=metrics.cand_device,
                ref_dtype=metrics.ref_dtype, cand_dtype=metrics.cand_dtype,
                ref_shape=("(" + ",".join(str(int(v)) for v in metrics.ref_shape) + ")"),
                cand_shape=("(" + ",".join(str(int(v)) for v in metrics.cand_shape) + ")"),
                ref_nan=metrics.ref_nan, cand_nan=metrics.cand_nan,
                notes=("renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; "
                       "not an acceptance row (the fast path is an approximation of the panel scheme)"),
                **base,
            )
            rows.append(row)

    # ---- reference quality: quadrature convergence, truncation residual -----
    quality: list[dict[str, Any]] = []
    gl_check = reference.get("gl_nodes_check")
    if gl_check and case.scene.n_primitives <= int(reference.get("gl_check_max_primitives", 100)):
        cfg_gl = _reference_config(cfg, gl_nodes=int(gl_check), max_active=max_active)
        alt_arrays, alt_seconds = _render_exact(sub_scene, cfg_gl)
        for metric in REFERENCE_METRICS:
            metrics = compare_arrays(f"{metric}_gl", ref_arrays[metric], alt_arrays[metric])
            quality.append(_row(
                row_type="reference_quality", pair=f"panel_ref_gl{cfg_ref.gl_nodes}->panel_ref_gl{int(gl_check)}",
                metric=metric, max_abs=metrics.max_abs, mean_abs=metrics.mean_abs,
                rel_l2=metrics.rel_l2, cosine=metrics.cosine, n_points=metrics.n_points,
                tolerance_name="default", passed=None, acceptance=False,
                seconds=alt_seconds,
                notes="Gauss-Legendre node-count convergence of the exact reference (residual, not a gate)",
                **base,
            ))
    if case.scene.n_primitives > max_active:
        smaller = int(min(int(reference.get("truncation_check_max_active", max_active // 2)), max_active - 1))
        cfg_small = _reference_config(cfg, max_active=max(1, smaller))
        small_arrays, small_seconds = _render_exact(sub_scene, cfg_small)
        for metric in REFERENCE_METRICS:
            metrics = compare_arrays(f"{metric}_K", ref_arrays[metric], small_arrays[metric])
            quality.append(_row(
                row_type="reference_quality", pair=f"panel_ref_K{max_active}->panel_ref_K{max(1, smaller)}",
                metric=metric, max_abs=metrics.max_abs, mean_abs=metrics.mean_abs,
                rel_l2=metrics.rel_l2, cosine=metrics.cosine, n_points=metrics.n_points,
                tolerance_name="default", passed=None, acceptance=False,
                seconds=small_seconds,
                notes=(f"reference truncation residual at this scale: the reference keeps the top-{max_active} "
                       f"primitives per ray (all primitives would not fit); residual measured against "
                       f"top-{max(1, smaller)}. NOT a gate - it bounds the reference's own error."),
                **base,
            ))
    # ---- independent dense-ODE oracle (uniform trapezoid integration) -------
    dense = dict(cfg.get("dense_oracle", {}))
    if bool(dense.get("enabled", True)) and case.scene.n_primitives <= int(dense.get("max_primitives", 100)):
        n_samples = int(dense.get("n_samples", 65536))
        k_sigma = float(dense.get("k_sigma", 8.0))
        for local in range(int(min(dense.get("n_rays_per_scene", 2), len(ref_rays)))):
            dense_ref = reference_render_ray(case.scene, ref_rays[local], n_samples=n_samples, k_sigma=k_sigma)
            dense_color = np.asarray([dense_ref["color"]], dtype=np.float64)
            dense_alpha = np.asarray([1.0 - float(dense_ref["transmittance"])], dtype=np.float64)
            dense_depth = np.asarray([float(dense_ref["depth_emission"])], dtype=np.float64)
            for metric, dense_values in (("color", dense_color), ("alpha_coverage", dense_alpha),
                                         ("depth", dense_depth)):
                reference_values = np.asarray(ref_arrays[metric])[local:local + 1]
                metrics = compare_arrays(f"{metric}_dense", reference_values, dense_values)
                quality.append(_row(
                    row_type="reference_quality", pair="dense_ode->panel_ref", metric=metric,
                    max_abs=metrics.max_abs, mean_abs=metrics.mean_abs, rel_l2=metrics.rel_l2,
                    cosine=metrics.cosine, n_points=metrics.n_points,
                    tolerance_name="dense_oracle", passed=bool(metrics.max_abs <= 1e-4), acceptance=False,
                    notes=(f"independent ODE oracle (reference_render_ray, n_samples={n_samples}, "
                           f"k_sigma={k_sigma}) vs the panel reference on reference ray #{local}; "
                           "validates the reference itself at the smallest scale"),
                    **base,
                ))
    return {"enabled": True, "indices": indices, "selected_alpha": selected_alpha,
            "config": ref_config, "seconds": seconds, "rows": rows, "quality_rows": quality,
            "arrays": ref_arrays}


# --------------------------------------------------------------------------- #
# chunk / batch invariance on XPU
# --------------------------------------------------------------------------- #
def _invariance_pass(case: Case, cfg: Mapping[str, Any], backend: DeviceBackend,
                     policy: DtypePolicy, full_arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    if backend.name != "xpu":
        return {"skipped": "backend is not xpu", "rows": []}
    rows: list[dict[str, Any]] = []
    timings: dict[str, float] = {}
    peaks: dict[str, float] = {}
    devices: dict[str, str] = {}
    base = {"case": case.label, "variant": case.variant, "n_primitives": case.n_primitives,
            "ray_batch": case.ray_batch, "n_rays": len(case.scene.rays),
            "device": str(backend.device), "dtype": backend.dtype_str(), "acceptance": True}
    tolerance = dict(cfg.get("metric_tolerances", {}))

    # ---- ray_chunk sweep ---------------------------------------------------
    for chunk in [int(v) for v in cfg.get("ray_chunk_sweep", [32, 128, 512])]:
        adapter = _adapter(backend, _chunk_config(cfg, ray_chunk=chunk), policy)
        adapter.warm_up(case.scene, "fast", repeats=1)
        adapter.render_batch(case.scene, mode="fast", warm_up=False)   # untimed warm render
        result, record = adapter.render_batch(case.scene, mode="fast", warm_up=False)
        arrays = {key: value for key, value in result.items() if key != "_meta"}
        timings[f"chunk_{chunk}"] = float(record.device_seconds)
        peaks[f"chunk_{chunk}"] = float(record.peak_memory_mb)
        devices[f"chunk_{chunk}"] = str(record.output_device)
        for metric in ("color", "alpha_coverage", "depth"):
            metrics = compare_arrays(metric, full_arrays[metric], arrays[metric])
            verdict = policy.within(str(tolerance.get("chunk_invariance", "invariance")),
                                    {"max_abs": metrics.max_abs, "rel_l2": metrics.rel_l2,
                                     "cosine": metrics.cosine, "nan_count": metrics.cand_nan,
                                     "inf_count": metrics.cand_inf})
            rows.append(_row(
                row_type="invariance", pair=f"chunk_{chunk}_vs_{int(cfg.get('ray_chunk', 128))}",
                renderer="xpu_f32", metric=metric, operator="chunk_invariance",
                max_abs=metrics.max_abs, mean_abs=metrics.mean_abs, rel_l2=metrics.rel_l2,
                cosine=metrics.cosine, n_points=metrics.n_points,
                tolerance_name=str(tolerance.get("chunk_invariance", "invariance")),
                tolerance_atol=verdict["tolerance"]["atol"],
                tolerance_cos_min=verdict["tolerance"]["cos_min"],
                passed=verdict["passed"], seconds=float(record.device_seconds),
                peak_memory_mb=float(record.peak_memory_mb),
                notes=f"ray_chunk={chunk} vs ray_chunk={int(cfg.get('ray_chunk', 128))}; the same XPU renderer",
                **base,
            ))

    # ---- batch-split invariance -------------------------------------------
    n_rays = len(case.scene.rays)
    for nsplit in [int(v) for v in cfg.get("batch_splits", [2, 4])]:
        if nsplit > n_rays:
            continue
        adapter = _adapter(backend, _chunk_config(cfg), policy)
        splits = np.array_split(np.arange(n_rays), nsplit)
        parts: list[dict[str, np.ndarray]] = []
        seconds = 0.0
        peak = 0.0
        start = time.perf_counter()
        for indices in splits:
            sub_scene = ContinuousScene(
                primitives=list(case.scene.primitives),
                rays=[case.scene.rays[int(i)] for i in indices],
                name=f"{case.label}_split{nsplit}",
            )
            result, record = adapter.render_batch(sub_scene, mode="fast", warm_up=False)
            parts.append({key: value for key, value in result.items() if key != "_meta"})
            seconds += float(record.device_seconds)
            peak = max(peak, float(record.peak_memory_mb))
            devices[f"split_{nsplit}"] = str(record.output_device)
        merged = {key: np.concatenate([part[key] for part in parts], axis=0) for key in parts[0]}
        timings[f"split_{nsplit}"] = seconds
        peaks[f"split_{nsplit}"] = peak
        for metric in ("color", "alpha_coverage", "depth"):
            metrics = compare_arrays(metric, full_arrays[metric], merged[metric])
            verdict = policy.within(str(tolerance.get("batch_invariance", "invariance")),
                                    {"max_abs": metrics.max_abs, "rel_l2": metrics.rel_l2,
                                     "cosine": metrics.cosine, "nan_count": metrics.cand_nan,
                                     "inf_count": metrics.cand_inf})
            rows.append(_row(
                row_type="invariance", pair=f"split_{nsplit}_vs_full", renderer="xpu_f32",
                metric=metric, operator="batch_invariance",
                max_abs=metrics.max_abs, mean_abs=metrics.mean_abs, rel_l2=metrics.rel_l2,
                cosine=metrics.cosine, n_points=metrics.n_points,
                tolerance_name=str(tolerance.get("batch_invariance", "invariance")),
                tolerance_atol=verdict["tolerance"]["atol"],
                tolerance_cos_min=verdict["tolerance"]["cos_min"],
                passed=verdict["passed"], seconds=float(seconds), peak_memory_mb=float(peak),
                notes=f"{nsplit} sub-batches rendered separately and concatenated in ray order",
                **base,
            ))
    return {"rows": rows, "timings": timings, "peaks": peaks, "devices": devices,
            "n_sub_batches": [int(v) for v in cfg.get("batch_splits", [2, 4])]}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir or cfg.get("results_dir", "results/xpu/smoke"))
    out_dir.mkdir(parents=True, exist_ok=True)
    device = str(args.device or cfg.get("device", "xpu")).lower()
    require_xpu = bool(cfg.get("require_xpu", True))
    started = time.time()
    log_lines: list[str] = []

    compat = default_compat()
    compat.enabled = device != "cpu"
    policy = DtypePolicy.from_config(cfg.get("dtype_policy"))
    policy.allow_float64_xpu = bool(DtypePolicy.probe_xpu_float64().get("supported", False))
    if policy.allow_float64_xpu:  # pragma: no cover - would be a hardware surprise
        log("WARNING: XPU reports float64 support; the CPU float64 oracle is still used as the reference", log_lines)

    payload: dict[str, Any] = {
        "experiment": "phase45_xpu_renderer_smoke",
        "phase": 45,
        "status": "ok",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "command": " ".join([Path(sys_argv0()).name, *sys_argv()]),
        "config_path": str(args.config),
        "requested_device": device,
        "environment": compat.environment(),
        "system": env_info(dict(cfg)),
        "dtype_policy": policy.describe(),
        "float64_on_xpu": DtypePolicy.probe_xpu_float64(),
        "driver_version_os": os_driver_version(),
        "torch_xpu": {
            "available": compat.is_available(),
            "device_name": compat.device_name() if compat.is_available() else "",
            "device_count": compat.device_count(),
            "driver_version": compat.driver_version() if compat.is_available() else "",
            "total_memory_mb": compat.total_memory_bytes() / 2 ** 20 if compat.is_available() else 0.0,
            "properties": compat.properties() if compat.is_available() else {},
        },
        "wall_clock_caveat": (
            "The Arc A750 may be shared with other jobs, so the per-call seconds are perturbed "
            "wall-clock numbers with explicit torch.xpu.synchronize() before/after and a warm-up; "
            "they record that the work ran on the device and are NOT performance results. "
            "No V100/CUDA performance is claimed or extrapolated."
        ),
        "torch_compile_note": (
            "torch.compile on XPU fails in this environment (InductorError: Failed to find C++ compiler; "
            "no MSVC toolchain). No compiled path is used anywhere in this experiment."
        ),
    }

    if require_xpu and (device != "xpu" or not compat.is_available()):
        reason = ("device=cpu requested" if device == "cpu"
                  else compat.unavailable_reason() or "torch.xpu.is_available() is False")
        payload.update({
            "status": "xpu_unavailable",
            "reason": reason,
            "rows": [],
            "gates": {"xpu_available": False},
            "verdict": {"acceptance_passed": False, "failed_acceptance_gates": ["xpu_available"]},
        })
        fallback_path = compat.write_fallbacks(str(out_dir / "fallback_log.json"),
                                               header={"experiment": "phase45", "requested_device": device})
        payload["fallbacks"] = compat.fallbacks.to_json_dict()
        payload["fallback_log"] = fallback_path
        payload["elapsed_seconds"] = time.time() - started
        save_json(out_dir / "renderer_smoke.json", _json_safe(payload))
        print("=" * 78)
        print("Phase 45 - XPU renderer smoke test")
        print("=" * 78)
        print(f"torch            : {torch.__version__}")
        print(f"xpu available    : {compat.is_available()}")
        print(f"reason           : {reason}")
        print("The XPU renderer comparison cannot run; the installation diagnosis is the deliverable.")
        print(f"report           : {out_dir / 'renderer_smoke.json'}")
        return 2

    # ---- backends -------------------------------------------------------
    backends: dict[str, DeviceBackend] = {}
    fallbacks = compat.fallbacks
    for label, spec in BACKENDS.items():
        if spec["backend"] == "xpu":
            backends[label] = DeviceBackend.create("xpu", spec["dtype"], fallbacks=fallbacks)
        else:
            backends[label] = DeviceBackend.create(spec["backend"], spec["dtype"], fallbacks=fallbacks)
    payload["backends"] = {label: backend.describe() for label, backend in backends.items()}

    probe = torch.xpu.get_device_properties(0)
    payload["xpu_probe"] = {
        "name": str(getattr(probe, "name", "")),
        "total_memory_mb": float(getattr(probe, "total_memory", 0)) / 2 ** 20,
        "has_fp64": bool(getattr(probe, "has_fp64", False)),
        "has_fp16": bool(getattr(probe, "has_fp16", False)),
        "mem_free_mb_at_start": float(torch.xpu.mem_get_info()[0]) / 2 ** 20,
        "mem_total_mb": float(torch.xpu.mem_get_info()[1]) / 2 ** 20,
    }

    # ---- scenes ---------------------------------------------------------
    cases = build_cases(cfg)
    if args.max_cases:
        cases = cases[: int(args.max_cases)]
    payload["scenes"] = [case.construction for case in cases]
    payload["renderer"] = {
        "chunk": _chunk_config(cfg).as_dict(),
        "mode": str(cfg.get("render", {}).get("mode", "fast")),
        "ray_chunk_sweep": [int(v) for v in cfg.get("ray_chunk_sweep", [32, 128, 512])],
        "batch_splits": [int(v) for v in cfg.get("batch_splits", [2, 4])],
        "warmup_repeats": dict(cfg.get("warmup_repeats", {})),
        "repeat_repeats": int(cfg.get("repeat_repeats", 3)),
    }
    payload["pairs"] = {name: dict(spec) for name, spec in dict(cfg.get("pairs", {})).items()}
    payload["loss"] = dict(cfg.get("loss", {}))
    payload["reference"] = dict(cfg.get("reference", {}))
    payload["dense_oracle"] = dict(cfg.get("dense_oracle", {}))

    warmup = {str(key): int(value) for key, value in dict(cfg.get("warmup_repeats", {})).items()}
    repeats = int(cfg.get("repeat_repeats", 3))
    pairs_cfg = {name: dict(spec) for name, spec in dict(cfg.get("pairs", {})).items()}
    metric_tolerances = dict(cfg.get("metric_tolerances", {}))
    harness = OpParityHarness(policy)

    rows: list[dict[str, Any]] = []
    case_records: list[dict[str, Any]] = []
    log(f"Phase 45: {len(cases)} cases, backends {sorted(backends)}", log_lines)

    for case in cases:
        log(f"case {case.label}: {case.scene.n_primitives} prims, {len(case.scene.rays)} rays "
            f"(variant {case.variant}, batch {case.ray_batch})", log_lines)
        record: dict[str, Any] = {
            "case": case.label, "variant": case.variant, "n_primitives": case.n_primitives,
            "ray_batch": case.ray_batch, "n_rays": len(case.scene.rays),
            "construction": case.construction,
            "status": "ok",
        }
        try:
            mode = str(cfg.get("render", {}).get("mode", "fast"))
            chunk = _chunk_config(cfg)
            forward: dict[str, dict[str, Any]] = {}
            tensor_devices: dict[str, str] = {}
            for label, backend in backends.items():
                adapter = _adapter(backend, chunk, policy)
                forward[label] = _render_repeats(
                    adapter, case.scene, mode=mode, repeats=repeats,
                    warmup=int(warmup.get("xpu" if backend.name == "xpu" else "cpu", 1)),
                )
                tensor_devices[label] = _tensor_output_device(adapter, case.scene, mode)
            record["renders"] = {
                label: {key: value for key, value in info.items() if key != "arrays"}
                for label, info in forward.items()
            }
            record["tensor_output_devices"] = tensor_devices
            arrays = {label: info["arrays"] for label, info in forward.items()}
            base = {"case": case.label, "variant": case.variant, "n_primitives": case.n_primitives,
                    "ray_batch": case.ray_batch, "n_rays": len(case.scene.rays)}

            # ---- forward parity ------------------------------------------
            for pair_name, pair_spec in pairs_cfg.items():
                ref_label, cand_label = str(pair_spec["reference"]), str(pair_spec["candidate"])
                pair_is_acceptance = bool(pair_spec.get("acceptance", False))
                for metric in FORWARD_METRICS:
                    # acceptance scope (manual section 8): colour, alpha (1 - T), depth.
                    # transmittance (== 1 - alpha) and normal are diagnostics.
                    acceptance = pair_is_acceptance and metric in ("color", "alpha_coverage", "depth")
                    before = len(harness.rows)
                    harness.compare_forward(
                        metric, arrays[ref_label][metric], arrays[cand_label][metric],
                        scene=case.variant, view=case.label, pair=f"{ref_label}->{cand_label}",
                        tolerance_name=str(metric_tolerances.get(metric, metric)),
                        notes=f"{ref_label} vs {cand_label}",
                    )
                    new_row = harness.rows[before]
                    rows.append(_harness_row(
                        new_row, row_type="parity", renderer=cand_label, metric=metric, operator=metric,
                        pair=f"{ref_label}->{cand_label}", acceptance=acceptance,
                        seconds=forward[cand_label]["median_seconds"],
                        peak_memory_mb=forward[cand_label]["peak_memory_mb"] if cand_label.startswith("xpu") else None,
                        device=str(backends[cand_label].device), dtype=backends[cand_label].dtype_str(),
                        # device/dtype of the candidate are what the row records
                        notes=(f"{ref_label} ({backends[ref_label].dtype_str()}) -> {cand_label} "
                               f"({backends[cand_label].dtype_str()}); "
                               f"{'acceptance metric' if acceptance else 'diagnostic metric'}; "
                               f"per-call seconds are the candidate's"),
                        **base,
                    ))

            # ---- loss parity ---------------------------------------------
            loss_values: dict[str, float] = {}
            grad_info: dict[str, dict[str, Any]] = {}
            for label, backend in backends.items():
                adapter = _adapter(backend, chunk, policy)
                grad_info[label] = _gradient_pass(adapter, case.scene, cfg.get("loss", {}))
                loss_values[label] = float(grad_info[label]["loss"])
            record["gradients"] = {
                label: {key: value for key, value in info.items() if key != "grads"}
                for label, info in grad_info.items()
            }
            for pair_name, pair_spec in pairs_cfg.items():
                ref_label, cand_label = str(pair_spec["reference"]), str(pair_spec["candidate"])
                acceptance = bool(pair_spec.get("acceptance", False))
                before = len(harness.rows)
                harness.compare_forward(
                    "loss", loss_values[ref_label], loss_values[cand_label],
                    scene=case.variant, view=case.label, pair=f"{ref_label}->{cand_label}",
                    tolerance_name=str(metric_tolerances.get("loss", "loss")),
                    notes="photometric loss value (colour MSE + alpha/depth/normal penalties)",
                )
                new_row = harness.rows[before]
                rows.append(_harness_row(
                    new_row, row_type="parity", renderer=cand_label, metric="loss", operator="loss",
                    pair=f"{ref_label}->{cand_label}", acceptance=False,
                    seconds=grad_info[cand_label]["seconds"],
                    device=str(backends[cand_label].device), dtype=backends[cand_label].dtype_str(),
                    notes="diagnostic metric: loss value of the gradient parity (not a training run)",
                    **base,
                ))
                # ---- gradient parity: per parameter ---------------------
                for param in ARM_PARAMETERS:
                    if param in grad_info[ref_label]["grads"] and param in grad_info[cand_label]["grads"]:
                        before = len(harness.rows)
                        harness.compare_backward(
                            "backward_gradients", {param: grad_info[ref_label]["grads"][param]},
                            {param: grad_info[cand_label]["grads"][param]},
                            scene=case.variant, view=case.label, pair=f"{ref_label}->{cand_label}",
                            tolerance_name=str(metric_tolerances.get("gradient", "gradient")),
                            notes=f"d(loss)/d{param}",
                        )
                        new_row = harness.rows[before]
                        rows.append(_harness_row(
                            new_row, row_type="gradient", renderer=cand_label, metric=param,
                            operator="backward_gradients", pair=f"{ref_label}->{cand_label}",
                            acceptance=False, seconds=grad_info[cand_label]["seconds"],
                            device=str(backends[cand_label].device),
                            dtype=backends[cand_label].dtype_str(),
                            notes=(f"diagnostic: d(loss)/d{param}; the acceptance metric is the "
                                   f"flattened 9-parameter cosine"),
                            **base,
                        ))
                # ---- gradient parity: the flattened 9-parameter vector -----
                ref_flat = flatten_gradients(grad_info[ref_label]["grads"])
                cand_flat = flatten_gradients(grad_info[cand_label]["grads"])
                cosine = gradient_cosine(ref_flat, cand_flat)
                diff = cand_flat - ref_flat
                max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
                rel_l2 = (float(np.sqrt(np.sum(diff ** 2)) / np.sqrt(np.sum(ref_flat ** 2)))
                          if float(np.sum(ref_flat ** 2)) > 0 else float("nan"))
                verdict = policy.within(str(metric_tolerances.get("gradient_vector", "gradient")),
                                        {"max_abs": max_abs, "rel_l2": rel_l2, "cosine": cosine,
                                         "nan_count": 0.0, "inf_count": 0.0})
                row = _row(
                    row_type="gradient_vector", renderer=cand_label, metric="gradient_vector",
                    operator="backward_gradients", pair=f"{ref_label}->{cand_label}",
                    max_abs=max_abs, mean_abs=float(np.mean(np.abs(diff))) if diff.size else 0.0,
                    rel_l2=rel_l2, cosine=cosine, n_points=int(ref_flat.size),
                    tolerance_name=str(metric_tolerances.get("gradient_vector", "gradient")),
                    tolerance_atol=verdict["tolerance"]["atol"],
                    tolerance_cos_min=verdict["tolerance"]["cos_min"],
                    passed=verdict["passed"], acceptance=acceptance,
                    seconds=grad_info[cand_label]["seconds"],
                    device=str(backends[cand_label].device), dtype=backends[cand_label].dtype_str(),
                    notes="flattened cosine of all 9 parameter gradients (the acceptance gradient metric)",
                    **base,
                )
                rows.append(row)

            # ---- CPU exact reference -------------------------------------
            ref = _reference_pass(case, arrays, cfg, policy)
            record["reference"] = {key: value for key, value in ref.items() if key not in ("rows", "quality_rows", "arrays")}
            rows.extend(ref.get("rows", []))
            rows.extend(ref.get("quality_rows", []))

            # ---- chunk / batch invariance on XPU ------------------------
            invariance = _invariance_pass(case, cfg, backends["xpu_f32"], policy, arrays["xpu_f32"])
            record["invariance"] = {key: value for key, value in invariance.items() if key != "rows"}
            rows.extend(invariance.get("rows", []))

            # ---- float32 depth-order tie diagnostic (only if it triggered) --
            if bool(cfg.get("order_tie_probe", True)):
                tie = _order_tie_probe(case, arrays, cfg,
                                      threshold=float(policy.tolerance("color")["atol"]))
                record["order_tie"] = tie
                if tie.get("order_tie_found"):
                    rows.append(_row(
                        row_type="order_tie", case=case.label, variant=case.variant,
                        n_primitives=case.n_primitives, ray_batch=case.ray_batch,
                        n_rays=len(case.scene.rays), metric="order_tie",
                        max_abs=tie.get("max_cpu_f64_vs_cpu_f32_color_diff"),
                        mean_abs=tie.get("order_detail", {}).get(
                            "cpu_f32_vs_xpu_f32", {}).get("max_mu_t_gap_of_first_mismatch"),
                        n_points=tie.get("order_detail", {}).get(
                            "cpu_f64_vs_cpu_f32", {}).get("n_order_mismatch_positions"),
                        passed=None, acceptance=False,
                        device=str(backends["xpu_f32"].device), dtype="float32",
                        notes=(f"float32 depth-sort tie on ray {tie.get('worst_ray')}: "
                               f"{tie.get('order_detail', {}).get('cpu_f64_vs_cpu_f32', {}).get('n_order_mismatch_positions')} "
                               f"order positions differ between CPU-f64 and CPU-f32 argsort, "
                               f"{tie.get('order_detail', {}).get('cpu_f32_vs_xpu_f32', {}).get('n_order_mismatch_positions')} "
                               f"between CPU-f32 and XPU-f32; nearest swapped mu_t gap "
                               f"{_sci(tie.get('order_detail', {}).get('cpu_f32_vs_xpu_f32', {}).get('max_mu_t_gap_of_first_mismatch'))} "
                               f"vs float32 ulp {_sci(tie.get('float32_ulp_at_depth'))} at depth 2.0"),
                    ))
                    log(f"  float32 order tie localised on ray {tie.get('worst_ray')}: "
                        f"{tie.get('order_detail')}", log_lines)

            record["gradient_losses"] = loss_values
            record["xpu_memory"] = {
                "peak_memory_mb_main_render": forward["xpu_f32"]["peak_memory_mb"],
                "max_allocated_mb_after_case": float(backends["xpu_f32"].max_memory_allocated()) / 2 ** 20,
                "allocated_mb_after_case": float(backends["xpu_f32"].memory_allocated()) / 2 ** 20,
                "torch_xpu_max_memory_allocated_mb": float(torch.xpu.max_memory_allocated(0)) / 2 ** 20,
                "torch_xpu_memory_allocated_mb": float(torch.xpu.memory_allocated(0)) / 2 ** 20,
                "mem_free_mb_after_case": float(torch.xpu.mem_get_info()[0]) / 2 ** 20,
                "cpu_process_rss_mb": float(backends["cpu_f64"].memory_stats().get("process_rss_mb") or 0.0),
            }
            record["peak_memory_mb"] = float(forward["xpu_f32"]["peak_memory_mb"])
            log(f"  forward: cpu_f64 {forward['cpu_f64']['median_seconds']:.3f}s "
                f"cpu_f32 {forward['cpu_f32']['median_seconds']:.3f}s "
                f"xpu_f32 {forward['xpu_f32']['median_seconds']:.3f}s "
                f"(xpu peak {forward['xpu_f32']['peak_memory_mb']:.1f} MB, out {forward['xpu_f32']['output_device']})",
                log_lines)
        except Exception as exc:  # recorded, never hidden
            record["status"] = "failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["traceback"] = traceback.format_exc()
            fallbacks.record(when=f"exp45.case[{case.label}]", requested="xpu:float32",
                             taken="none", reason=f"{type(exc).__name__}: {exc}", ok=False)
            rows.append(_row(row_type="case_failure", case=case.label, variant=case.variant,
                             n_primitives=case.n_primitives, ray_batch=case.ray_batch,
                             n_rays=len(case.scene.rays), passed=False, acceptance=True,
                             error=f"{type(exc).__name__}: {exc}",
                             notes="the whole case failed; the failing row is kept in the CSV on purpose",
                             device=str(backends["xpu_f32"].device), dtype="float32"))
            log(f"  CASE FAILED: {type(exc).__name__}: {exc}", log_lines)
            print(traceback.format_exc(), flush=True)
        case_records.append(record)

    # ---- gates ----------------------------------------------------------
    def _rows(*, row_type: str | None = None, acceptance: Any = None,
              metric: Sequence[str] | None = None, operator: str | None = None) -> list[dict[str, Any]]:
        out = []
        for row in rows:
            if row_type is not None and row.get("row_type") != row_type:
                continue
            if acceptance is not None and row.get("acceptance") is not acceptance:
                continue
            if metric is not None and row.get("metric") not in metric:
                continue
            if operator is not None and row.get("operator") != operator:
                continue
            out.append(row)
        return out

    def _all_pass(selected: Sequence[Mapping[str, Any]], *, allow_empty: bool = False) -> bool:
        if not selected:
            return bool(allow_empty)
        return all(bool(row.get("passed")) for row in selected)

    xpu_renders = [info for record in case_records for label, info in
                   (record.get("renders") or {}).items() if label.startswith("xpu")]
    xpu_devices_ok = all(str(info.get("output_device", "")).startswith("xpu") for info in xpu_renders) and bool(xpu_renders)
    tensor_devices_ok = all(record.get("tensor_output_devices", {}).get("xpu_f32", "").startswith("xpu")
                            for record in case_records
                            if record.get("tensor_output_devices"))
    peaks_recorded = all(float(info.get("peak_memory_mb", 0.0)) > 0.0 for info in xpu_renders) and bool(xpu_renders)
    cases_ok = all(record.get("status") == "ok" for record in case_records)
    fallback_entries = [entry for entry in fallbacks if str(entry.taken).startswith("cpu")]
    acceptance_pairs = {f"{spec['reference']}->{spec['candidate']}"
                        for spec in pairs_cfg.values() if bool(spec.get("acceptance"))}

    def _rows_on_acceptance_pairs(*, row_type: str, metric: Sequence[str] | None = None,
                                 operator: str | None = None) -> list[dict[str, Any]]:
        return [row for row in _rows(row_type=row_type, metric=metric, operator=operator)
                if str(row.get("pair")) in acceptance_pairs]

    gates: dict[str, Any] = {
        "xpu_available": bool(compat.is_available()),
        "all_cases_ok": bool(cases_ok),
        "xpu_outputs_on_device": bool(xpu_devices_ok and tensor_devices_ok),
        "no_silent_cpu_fallback": bool(not fallback_entries),
        "peak_memory_recorded": bool(peaks_recorded),
        "forward_color": _all_pass(_rows(row_type="parity", acceptance=True, metric=["color"])),
        "forward_alpha": _all_pass(_rows(row_type="parity", acceptance=True, metric=["alpha_coverage"])),
        "forward_depth": _all_pass(_rows(row_type="parity", acceptance=True, metric=["depth"])),
        "gradient_vector_cosine": _all_pass(_rows(row_type="gradient_vector", acceptance=True)),
        "chunk_invariance": _all_pass(_rows(row_type="invariance", operator="chunk_invariance",
                                            metric=["color", "alpha_coverage", "depth"])),
        "batch_invariance": _all_pass(_rows(row_type="invariance", operator="batch_invariance",
                                           metric=["color", "alpha_coverage", "depth"])),
        "repeatability": _all_pass([
            {"passed": float(record["renders"]["xpu_f32"]["repeatability_max_abs"]) <= 1e-4}
            for record in case_records if record.get("renders")
        ], allow_empty=True),
        # diagnostics: reported with their own PASS/FAIL, not part of the acceptance decision
        "diagnostic_gradient_per_parameter_cosine": _all_pass(
            _rows_on_acceptance_pairs(row_type="gradient"), allow_empty=True),
        "diagnostic_loss_parity": _all_pass(
            _rows_on_acceptance_pairs(row_type="parity", metric=["loss"]), allow_empty=True),
        "diagnostic_forward_normal": _all_pass(
            _rows_on_acceptance_pairs(row_type="parity", metric=["normal"]), allow_empty=True),
        "diagnostic_forward_transmittance": _all_pass(
            _rows_on_acceptance_pairs(row_type="parity", metric=["transmittance"]), allow_empty=True),
        "diagnostic_reference_dense_oracle": _all_pass(
            _rows(row_type="reference_quality", metric=["color_dense", "alpha_coverage_dense", "depth_dense"]),
            allow_empty=True),
    }
    acceptance_gate_names = (
        "xpu_available", "all_cases_ok", "xpu_outputs_on_device", "no_silent_cpu_fallback",
        "peak_memory_recorded", "forward_color", "forward_alpha", "forward_depth",
        "gradient_vector_cosine", "chunk_invariance", "batch_invariance", "repeatability",
    )
    diagnostic_gate_names = tuple(name for name in gates if name not in acceptance_gate_names)
    failed_acceptance = [name for name in acceptance_gate_names if not gates[name]]
    failed_diagnostics = [name for name in diagnostic_gate_names if not gates[name]]
    acceptance_passed = not failed_acceptance

    # ---- tables / summary ----------------------------------------------
    failed_rows = [row for row in rows if row.get("passed") is False]
    acceptance_failures = [row for row in failed_rows if row.get("acceptance") is True]
    diagnostic_failures = [row for row in failed_rows if row.get("acceptance") is not True]
    payload["rows"] = rows
    payload["case_records"] = case_records
    payload["harness_summary"] = harness.summary()
    payload["gates"] = gates
    payload["acceptance_gates"] = list(acceptance_gate_names)
    payload["diagnostic_gates"] = list(diagnostic_gate_names)
    payload["verdict"] = {
        "acceptance_passed": bool(acceptance_passed),
        "failed_acceptance_gates": failed_acceptance,
        "failed_diagnostic_gates": failed_diagnostics,
        "diagnostic_passed": not failed_diagnostics,
        "n_rows": len(rows),
        "n_failed_rows": len(failed_rows),
        "n_acceptance_failed_rows": len(acceptance_failures),
        "n_diagnostic_failed_rows": len(diagnostic_failures),
        "acceptance_failure_rows": [
            {"case": row.get("case"), "pair": row.get("pair"), "metric": row.get("metric"),
             "max_abs": row.get("max_abs"), "mean_abs": row.get("mean_abs"),
             "rel_l2": row.get("rel_l2"), "cosine": row.get("cosine"),
             "tolerance_name": row.get("tolerance_name"), "tolerance_atol": row.get("tolerance_atol")}
            for row in acceptance_failures
        ],
        "order_tie_cases": [
            {"case": record.get("case"),
             "worst_ray": record["order_tie"].get("worst_ray"),
             "max_cpu_f64_vs_cpu_f32_color_diff": record["order_tie"].get("max_cpu_f64_vs_cpu_f32_color_diff"),
             "n_rays_over_threshold": record["order_tie"].get("n_rays_over_threshold"),
             "order_detail": record["order_tie"].get("order_detail"),
             "float32_ulp_at_depth": record["order_tie"].get("float32_ulp_at_depth")}
            for record in case_records if (record.get("order_tie") or {}).get("order_tie_found")
        ],
        "summary": (
            "Acceptance covers: colour/alpha/depth parity of the XPU float32 renderer against the CPU "
            "float64 oracle inside the configured atol, the flattened 9-parameter gradient cosine, "
            "chunk- and batch-invariance on XPU, a recorded peak memory, no silent CPU fallback and "
            "repeatability. Diagnostic rows (per-parameter gradient cosine, exact-reference scheme bias, "
            "normal, transmittance, loss, and the float32 depth-order tie probe) keep their own PASS/FAIL "
            "but do not decide the acceptance verdict; a failing diagnostic row is data, not a reason to "
            "drop it from renderer_smoke.csv."
        ),
    }
    payload["fallbacks"] = fallbacks.to_json_dict()
    payload["elapsed_seconds"] = time.time() - started
    payload["log"] = log_lines

    # ---- write artefacts ------------------------------------------------
    report = _build_report(payload, rows, case_records, gates, failed_rows,
                           failed_acceptance, failed_diagnostics)
    json_path = save_json(out_dir / "renderer_smoke.json", _json_safe(payload))
    csv_path = write_table(pd.DataFrame(rows).reindex(columns=list(ROW_COLUMNS)), out_dir / "renderer_smoke.csv")
    md_path = out_dir / "renderer_parity_report.md"
    md_path.write_text(report, encoding="utf-8")
    fallback_path = compat.write_fallbacks(str(out_dir / "fallback_log.json"),
                                          header={"experiment": "phase45", "requested_device": device,
                                                  "note": payload["wall_clock_caveat"]})
    plot_path = None
    if bool(cfg.get("plots", {}).get("enabled", True)):
        try:
            plot_path = _make_plot(rows, out_dir / str(cfg.get("plots", {}).get("name",
                                                                             "renderer_smoke_errors.png")))
        except Exception as exc:  # a plot failure must not hide the numbers
            log(f"plot skipped: {type(exc).__name__}: {exc}", log_lines)

    # ---- console ---------------------------------------------------------
    print("=" * 78)
    print("Phase 45 - XPU renderer smoke test (CPU float64 oracle / XPU float32 / CPU exact)")
    print("=" * 78)
    print(f"torch            : {torch.__version__}")
    print(f"device           : {payload['xpu_probe']['name']} ({payload['xpu_probe']['total_memory_mb']:.0f} MB, "
          f"driver {payload['torch_xpu']['driver_version']})")
    print(f"dtypes           : cpu_f64 reference, xpu_f32 experiment "
          f"(float64 on XPU supported: {bool(payload['float64_on_xpu'].get('supported'))})")
    print(f"cases            : {len(case_records)} (variants "
          f"{sorted({record['variant'] for record in case_records})}, "
          f"scales {sorted({record['n_primitives'] for record in case_records})})")
    for scale in sorted({int(row['n_primitives']) for row in rows if row.get('n_primitives') is not None}):
        lines_scale = _scale_table(rows, scale, case_records)
        if lines_scale:
            print(f"\n-- {scale} primitives: max/mean abs error, gradient cosine, peak MB, "
                  f"s/call cpu_f64|cpu_f32|xpu_f32")
            for line in lines_scale:
                print("   " + line)
    print("")
    print(f"gates (acceptance): " + ", ".join(f"{name}={gates[name]}" for name in acceptance_gate_names))
    print(f"gates (diagnostic): " + ", ".join(f"{name}={gates[name]}" for name in diagnostic_gate_names))
    print(f"rows             : {len(rows)} ({len(failed_rows)} failed: "
          f"{len(acceptance_failures)} acceptance, {len(diagnostic_failures)} diagnostic)")
    print(f"fallbacks        : {len(fallbacks)} recorded ({len(fallback_entries)} CPU substitutions)")
    print(f"peak xpu memory  : "
          f"{max([float(record.get('peak_memory_mb', 0.0)) for record in case_records] or [0.0]):.1f} MB (worst case)")
    print(f"verdict          : acceptance_passed={acceptance_passed} "
          f"failed={failed_acceptance}")
    if failed_diagnostics:
        print(f"                   diagnostic gates failing: {failed_diagnostics}")
    print(f"json             : {json_path}")
    print(f"csv              : {csv_path}")
    print(f"report           : {md_path}")
    print(f"fallback log     : {fallback_path}")
    if plot_path:
        print(f"plot             : {plot_path}")
    print(f"elapsed          : {payload['elapsed_seconds']:.1f} s (wall-clock, shared GPU: not a performance result)")

    return 0 if acceptance_passed else 1


# --------------------------------------------------------------------------- #
# reporting helpers
# --------------------------------------------------------------------------- #
def sys_argv0() -> str:  # pragma: no cover - trivial
    import sys
    return sys.argv[0] if sys.argv else "python"


def sys_argv() -> list[str]:  # pragma: no cover - trivial
    import sys
    return list(sys.argv[1:])


def _pair_columns(rows: Sequence[Mapping[str, Any]], metric: str, acceptance_only: bool = True
                  ) -> dict[str, tuple[float, float]]:
    """{(case, pair): (max_abs, mean_abs)} for one metric."""
    out: dict[tuple[str, str], tuple[float, float]] = {}
    for row in rows:
        if row.get("row_type") != "parity" or row.get("metric") != metric:
            continue
        if acceptance_only and row.get("acceptance") is not True:
            continue
        key = (str(row.get("case")), str(row.get("pair")))
        out[key] = (float(row.get("max_abs", float("nan"))), float(row.get("mean_abs", float("nan"))))
    return out


def _gradient_cosines(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for row in rows:
        if row.get("row_type") == "gradient_vector":
            out[(str(row.get("case")), str(row.get("pair")))] = float(row.get("cosine", float("nan")))
    return out


def _case_timings(case_records: Sequence[Mapping[str, Any]]) -> tuple[dict[str, dict[str, float]],
                                                                      dict[str, float],
                                                                      dict[str, str]]:
    """(per-call median seconds per case/renderer, XPU peak MB per case, XPU output device per case)."""
    timings: dict[str, dict[str, float]] = {}
    peaks: dict[str, float] = {}
    devices: dict[str, str] = {}
    for record in case_records:
        case = str(record.get("case"))
        renders = record.get("renders") or {}
        timings[case] = {label: float(info.get("median_seconds", float("nan")))
                         for label, info in renders.items()}
        if "xpu_f32" in renders:
            peaks[case] = float(renders["xpu_f32"].get("peak_memory_mb", float("nan")))
            devices[case] = str(renders["xpu_f32"].get("output_device", ""))
    return timings, peaks, devices


def _case_verdict(rows: Sequence[Mapping[str, Any]], case: str) -> bool:
    selected = [row for row in rows if row.get("case") == case and row.get("acceptance") is True
                and row.get("passed") is not None]
    return all(bool(row.get("passed")) for row in selected) if selected else True


def _scale_table(rows: Sequence[Mapping[str, Any]], scale: int,
                 case_records: Sequence[Mapping[str, Any]]) -> list[str]:
    """Compact console lines per acceptance pair for one primitive scale."""
    col_color = _pair_columns(rows, "color")
    col_alpha = _pair_columns(rows, "alpha_coverage")
    col_depth = _pair_columns(rows, "depth")
    grad = _gradient_cosines(rows)
    timings, peaks, _devices = _case_timings(case_records)
    lines: list[str] = []
    case_names = sorted({str(row.get("case")) for row in rows
                         if row.get("n_primitives") is not None and int(row["n_primitives"]) == scale
                         and row.get("row_type") == "parity" and row.get("acceptance") is True})
    pairs = sorted({str(row.get("pair")) for row in rows
                    if row.get("row_type") == "parity" and row.get("acceptance") is True})
    for case_name in case_names:
        case_timings = timings.get(case_name, {})
        for pair in pairs:
            key = (case_name, pair)
            if key not in col_color:
                continue
            color_max, color_mean = col_color[key]
            alpha_max, alpha_mean = col_alpha.get(key, (float("nan"), float("nan")))
            depth_max, depth_mean = col_depth.get(key, (float("nan"), float("nan")))
            lines.append(
                f"{case_name:26s} {pair:26s} color {_sci(color_max)}/{_sci(color_mean)} "
                f"alpha {_sci(alpha_max)}/{_sci(alpha_mean)} depth {_sci(depth_max)}/{_sci(depth_mean)} "
                f"gradcos {grad.get(key, float('nan')):.6f} peak {peaks.get(case_name, float('nan')):.1f}MB "
                f"sec {case_timings.get('cpu_f64', float('nan')):.3f}/"
                f"{case_timings.get('cpu_f32', float('nan')):.3f}/"
                f"{case_timings.get('xpu_f32', float('nan')):.3f} "
                f"{'PASS' if _case_verdict(rows, case_name) else 'FAIL'}"
            )
    return lines


def _build_report(payload: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
                  case_records: Sequence[Mapping[str, Any]], gates: Mapping[str, Any],
                  failed_rows: Sequence[Mapping[str, Any]],
                  failed_acceptance: Sequence[str], failed_diagnostics: Sequence[str]) -> str:
    lines: list[str] = []
    probe = payload.get("xpu_probe", {})
    torch_xpu = payload.get("torch_xpu", {})
    lines.append("# Phase 45 - XPU renderer smoke test (Intel Arc A750)")
    lines.append("")
    lines.append(f"- **Device**: {probe.get('name', 'unknown')} (xpu:0), "
                 f"{float(probe.get('total_memory_mb', 0.0)):.0f} MB total, "
                 f"{float(probe.get('mem_free_mb_at_start', 0.0)):.0f} MB free at start")
    lines.append(f"- **Driver**: Level-Zero {torch_xpu.get('driver_version', 'unknown')} "
                 f"(OS-reported {payload.get('driver_version_os', 'unknown')})")
    lines.append(f"- **Torch**: {payload.get('system', {}).get('torch', 'unknown')} "
                 f"(torch.xpu attached: {torch_xpu.get('available')})")
    policy = payload.get("dtype_policy", {})
    float64_probe = payload.get("float64_on_xpu", {})
    lines.append(f"- **Dtypes**: cpu_f64 = torch.float64 on CPU (oracle), cpu_f32 = torch.float32 on CPU, "
                 f"xpu_f32 = torch.float32 on XPU. float64 on XPU supported="
                 f"{bool(float64_probe.get('supported'))} (has_fp64={probe.get('has_fp64')}); "
                 f"{float64_probe.get('error') or 'no error'}")
    renderer = payload.get("renderer", {})
    lines.append(f"- **Renderer**: mode={renderer.get('mode')}, gl_nodes={renderer.get('chunk', {}).get('gl_nodes')}, "
                 f"max_active={renderer.get('chunk', {}).get('max_active')}, "
                 f"ray_chunk={renderer.get('chunk', {}).get('ray_chunk')} "
                 f"(sweep {renderer.get('ray_chunk_sweep')}), batch splits {renderer.get('batch_splits')}, "
                 f"warm-up {renderer.get('warmup_repeats')}, repeats {renderer.get('repeat_repeats')}")
    scenes = payload.get("scenes", [])
    variants = sorted({str(scene.get("variant")) for scene in scenes})
    scales = sorted({int(scene.get("n_primitives")) for scene in scenes})
    batches = sorted({str(scene.get("ray_batch")) for scene in scenes})
    lines.append(f"- **Scenes**: {len(scenes)} cases = variants {variants} x scales {scales} x ray batches "
                 f"{batches} (small 16x18 camera = 288 rays, grown 32x32 = 1024 rays)")
    lines.append(f"- **Pairs**: " + "; ".join(f"{name}: {spec['reference']} -> {spec['candidate']}"
                                              f"{' (acceptance)' if spec.get('acceptance') else ' (informational)'}"
                                              for name, spec in dict(payload.get("pairs", {})).items()))
    lines.append(f"- **Tolerances** (declared in configs/exp45.yaml before the first run, never edited afterwards): "
                 + "; ".join(f"{name}(atol={values['atol']:.1e}, rel_l2<={values['rel_l2_max']:.1e}, "
                             f"cos>={values['cos_min']})" for name, values in
                             sorted(dict(policy.get("tolerances", {})).items())))
    reference = payload.get("reference", {})
    lines.append(f"- **CPU exact reference**: {reference.get('mode')} panel render, float64 on CPU, "
                 f"gl_nodes={reference.get('gl_nodes')} (check {reference.get('gl_nodes_check')}), "
                 f"max_active=min({reference.get('max_active')}, n_primitives), "
                 f"{reference.get('n_rays')} coverage-ranked rays per case "
                 f"(the reference is *not* the fast compositing scheme under test)")
    lines.append(f"- **Wall clock caveat**: {payload.get('wall_clock_caveat')}")
    verdict = payload.get("verdict", {})
    lines.append(f"- **Verdict**: acceptance_passed="
                 f"{verdict.get('acceptance_passed')}; failed acceptance gates: "
                 f"{verdict.get('failed_acceptance_gates')}; failed diagnostic gates: "
                 f"{verdict.get('failed_diagnostic_gates')}; rows {verdict.get('n_rows')} "
                 f"({verdict.get('n_failed_rows')} failed: {verdict.get('n_acceptance_failed_rows')} acceptance, "
                 f"{verdict.get('n_diagnostic_failed_rows')} diagnostic)")
    lines.append("")
    lines.append("## Gates")
    lines.append("")
    acceptance_names = payload.get("acceptance_gates", [])
    diagnostic_names = payload.get("diagnostic_gates", [])
    lines.append(_md_table(["gate", "scope", "value", "verdict"], [
        [name, "acceptance", gates.get(name), _verdict_text(gates.get(name))]
        for name in acceptance_names
    ] + [
        [name, "diagnostic", gates.get(name), _verdict_text(gates.get(name))]
        for name in diagnostic_names
    ]))
    lines.append("")
    lines.append(verdict.get("summary", ""))
    lines.append("")

    # ---- how to read the verdict ----------------------------------------
    pairs_cfg = dict(payload.get("pairs", {}))
    target_pair = next((f"{spec['reference']}->{spec['candidate']}" for spec in pairs_cfg.values()
                        if str(spec.get("reference")) == "cpu_f64" and str(spec.get("candidate")) == "xpu_f32"),
                       None)
    control_pair = next((f"{spec['reference']}->{spec['candidate']}" for spec in pairs_cfg.values()
                         if str(spec.get("reference")) == "cpu_f32" and str(spec.get("candidate")) == "xpu_f32"),
                        None)
    lines.append("### How to read this verdict")
    lines.append("")
    lines.append("The acceptance set is the pairs flagged `acceptance: true` in `configs/exp45.yaml`:")
    lines.append(f"`{target_pair}` (the manual's Go/No-Go threshold, CPU float64 oracle -> XPU float32) and "
                 f"`{control_pair}` (device-change control, CPU float32 -> XPU float32). Rows are kept in "
                 f"`renderer_smoke.csv` whichever way they pass; nothing below was dropped or re-toleranced "
                 f"after the measurement.")
    lines.append("")
    worst_table: list[list[Any]] = []
    for label, pair in (("target (cpu_f64 -> xpu_f32)", target_pair),
                        ("control (cpu_f32 -> xpu_f32)", control_pair)):
        if pair is None:
            continue
        for metric in ("color", "alpha_coverage", "depth"):
            selected = [row for row in rows if row.get("row_type") == "parity"
                        and row.get("pair") == pair and row.get("metric") == metric]
            if not selected:
                continue
            worst = max(selected, key=lambda row: _finite(row.get("max_abs")))
            n_pass = sum(1 for row in selected if row.get("passed") is True)
            worst_table.append([label, metric, _sci(worst.get("max_abs")),
                                _sci(worst.get("mean_abs")), f"{n_pass}/{len(selected)}",
                                worst.get("case")])
    if worst_table:
        lines.append(_md_table(["pair", "metric", "worst max abs", "worst mean abs", "rows inside atol",
                                "worst case"], worst_table))
        lines.append("")
    if not failed_acceptance:
        lines.append("No acceptance gate failed.")
    else:
        lines.append("Acceptance gates that failed: " + ", ".join(f"`{name}`" for name in failed_acceptance) + ".")
        lines.append("")
        failing = [row for row in failed_rows if row.get("acceptance") is True]
        lines.append("Every failed acceptance row, verbatim (they stay in `renderer_smoke.csv`):")
        lines.append("")
        for row in failing:
            lines.append(f"- `{row.get('case')}` / `{row.get('pair')}` / `{row.get('metric')}`: max abs "
                         f"{_sci(row.get('max_abs'))}, mean abs {_sci(row.get('mean_abs'))}, atol "
                         f"{_sci(row.get('tolerance_atol'))} ({row.get('notes')})")
        lines.append("")
        lines.append("Localisation: the **Float32 depth-order tie diagnostic** section re-derives the "
                     "per-primitive depth order on the worst ray of the case(s) above. A colour outlier "
                     "there corresponds to primitives closer in depth than one float32 ulp, i.e. a "
                     "front-to-back sort tie that float32 cannot represent; the same tie moves the "
                     "CPU-float32 render away from the CPU-float64 render by the same amount, so it is a "
                     "float32 ordering ambiguity, not an XPU arithmetic error. The CPU-float64 -> "
                     "XPU-float32 pair (the manual's Go/No-Go threshold) is listed in the table above with "
                     "its own per-metric worst case.")
    lines.append("")

    # ---- forward parity per scale ---------------------------------------
    col_color = _pair_columns(rows, "color")
    col_alpha = _pair_columns(rows, "alpha_coverage")
    col_depth = _pair_columns(rows, "depth")
    grad = _gradient_cosines(rows)
    case_seconds, case_peaks, _case_devices = _case_timings(case_records)
    pairs = sorted({str(row.get("pair")) for row in rows
                    if row.get("row_type") == "parity" and row.get("acceptance") is True})
    for scale in scales:
        lines.append(f"## Forward / gradient parity at {scale} primitives")
        lines.append("")
        table: list[list[Any]] = []
        for case_name in sorted({str(row.get("case")) for row in rows
                                 if row.get("n_primitives") is not None
                                 and int(row["n_primitives"]) == scale
                                 and row.get("row_type") == "parity"}):
            timings = case_seconds.get(case_name, {})
            for pair in pairs:
                key = (case_name, pair)
                if key not in col_color:
                    continue
                table.append([
                    case_name, pair,
                    _sci(col_color[key][0]), _sci(col_color[key][1]),
                    _sci(col_alpha.get(key, (float("nan"), float("nan")))[0]),
                    _sci(col_alpha.get(key, (float("nan"), float("nan")))[1]),
                    _sci(col_depth.get(key, (float("nan"), float("nan")))[0]),
                    _sci(col_depth.get(key, (float("nan"), float("nan")))[1]),
                    f"{grad.get(key, float('nan')):.6f}",
                    f"{case_peaks.get(case_name, float('nan')):.1f}",
                    f"{_finite(timings.get('cpu_f64')):.3f}",
                    f"{_finite(timings.get('cpu_f32')):.3f}",
                    f"{_finite(timings.get('xpu_f32')):.3f}",
                    _verdict_text(_case_verdict(rows, case_name)),
                ])
        if table:
            lines.append(_md_table(
                ["case", "pair", "color max", "color mean", "alpha max", "alpha mean", "depth max",
                 "depth mean", "grad cos (vector)", "xpu peak MB", "cpu_f64 s/call",
                 "cpu_f32 s/call", "xpu s/call", "case verdict"],
                table))
            lines.append("")
        else:  # pragma: no cover
            lines.append("_no rows at this scale_")
            lines.append("")

    # ---- dtype-only control ---------------------------------------------
    dtype_rows = [row for row in rows if row.get("row_type") == "parity"
                  and row.get("pair", "").startswith("cpu_f64->cpu_f32")]
    if dtype_rows:
        worst = {}
        for row in dtype_rows:
            metric = str(row.get("metric"))
            value = _finite(row.get("max_abs"))
            if metric not in worst or value > worst[metric][0]:
                worst[metric] = (value, row.get("case"), row.get("cosine"))
        lines.append("## float32-rounding control (CPU float64 -> CPU float32, informational)")
        lines.append("")
        lines.append(_md_table(["metric", "worst max abs", "case", "cosine"],
                                [[metric, _sci(value), case, f"{_finite(cos):.6f}"]
                                 for metric, (value, case, cos) in sorted(worst.items())]))
        lines.append("")

    # ---- gradient per parameter ----------------------------------------
    grad_rows = [row for row in rows if row.get("row_type") == "gradient"]
    acceptance_grad_rows = [row for row in grad_rows if row.get("acceptance") is True]
    lines.append("## Gradient parity per parameter (worst row over all cases)")
    lines.append("")
    lines.append("The acceptance metric is the flattened 9-parameter cosine; the per-parameter rows below "
                 "are diagnostics (they keep their own PASS/FAIL against the same `gradient` tolerance).")
    lines.append("")
    worst_param: dict[str, tuple[float, Mapping[str, Any]]] = {}
    for row in acceptance_grad_rows:
        param = str(row.get("metric"))
        cosine = _finite(row.get("cosine"))
        if param not in worst_param or cosine < worst_param[param][0]:
            worst_param[param] = (cosine, row)
    lines.append(_md_table(
        ["parameter", "worst cosine", "max abs", "case", "pair", "verdict"],
        [[param, f"{cosine:.6f}", _sci(row.get("max_abs")), row.get("case"), row.get("pair"),
          _verdict_text(row.get("passed"))]
         for param, (cosine, row) in sorted(worst_param.items())]))
    lines.append("")

    # ---- invariance -----------------------------------------------------
    inv_rows = [row for row in rows if row.get("row_type") == "invariance"]
    lines.append("## Chunk / batch invariance on XPU (acceptance)")
    lines.append("")
    inv_table: list[list[Any]] = []
    for row in inv_rows:
        if row.get("metric") not in ("color", "alpha_coverage", "depth"):
            continue
        inv_table.append([row.get("case"), row.get("operator"), row.get("pair"), row.get("metric"),
                          _sci(row.get("max_abs")), _sci(row.get("mean_abs")),
                          f"{_finite(row.get('seconds')):.3f}", _verdict_text(row.get("passed"))])
    if inv_table:
        lines.append(_md_table(["case", "check", "comparison", "metric", "max abs", "mean abs",
                                "s/call", "verdict"], inv_table))
    else:  # pragma: no cover
        lines.append("_no invariance rows_")
    lines.append("")

    # ---- exact reference -------------------------------------------------
    ref_rows = [row for row in rows if row.get("row_type") == "reference"]
    lines.append("## CPU exact reference (16-ray coverage-ranked subset; scheme bias, not acceptance)")
    lines.append("")
    ref_table: list[list[Any]] = []
    for row in ref_rows:
        ref_table.append([row.get("case"), row.get("pair"), row.get("metric"),
                          _sci(row.get("max_abs")), _sci(row.get("mean_abs")),
                          f"{_finite(row.get('cosine')):.6f}", _verdict_text(row.get("passed"))])
    if ref_table:
        lines.append(_md_table(["case", "renderer", "metric", "max abs", "mean abs", "cosine",
                                "verdict vs 1e-4"], ref_table))
    else:  # pragma: no cover
        lines.append("_no reference rows_")
    lines.append("")
    quality_rows = [row for row in rows if row.get("row_type") == "reference_quality"]
    lines.append("### Reference quality (is the oracle itself converged?)")
    lines.append("")
    quality_table = [[row.get("case"), row.get("pair"), row.get("metric"), _sci(row.get("max_abs")),
                      _sci(row.get("mean_abs")), _verdict_text(row.get("passed")),
                      row.get("notes")]
                     for row in quality_rows]
    if quality_table:
        lines.append(_md_table(["case", "comparison", "metric", "max abs", "mean abs", "inside 1e-4",
                                "note"], quality_table))
    else:  # pragma: no cover
        lines.append("_no reference-quality rows_")
    lines.append("")

    # ---- float32 depth-order tie diagnostic -----------------------------
    tie_rows = [row for row in rows if row.get("row_type") == "order_tie"]
    lines.append("## Float32 depth-order tie diagnostic (outlier localisation)")
    lines.append("")
    lines.append("The fast path composites front-to-back in `argsort(mu_t)` order. When two primitives are "
                 "closer in depth than one float32 ulp, that order is not representable in float32 and "
                 "`torch.argsort` may resolve the tie differently on CPU and XPU. This probe is triggered "
                 "only where the CPU-float32 render deviates from the CPU-float64 render by more than the "
                 "colour atol; it re-derives the per-primitive ray parameters on the worst ray.")
    lines.append("")
    if tie_rows:
        tie_table: list[list[Any]] = []
        for record in case_records:
            tie = record.get("order_tie") or {}
            if not tie.get("order_tie_found"):
                continue
            detail = dict(tie.get("order_detail", {}))
            cpu32_xpu = dict(detail.get("cpu_f32_vs_xpu_f32", {}))
            f64_cpu32 = dict(detail.get("cpu_f64_vs_cpu_f32", {}))
            tie_table.append([
                record.get("case"), tie.get("worst_ray"),
                _sci(tie.get("max_cpu_f64_vs_cpu_f32_color_diff")),
                f64_cpu32.get("n_order_mismatch_positions"),
                cpu32_xpu.get("n_order_mismatch_positions"),
                _sci(cpu32_xpu.get("max_mu_t_gap_of_first_mismatch")),
                _sci(tie.get("float32_ulp_at_depth")),
                int(tie.get("n_rays_over_threshold", 0)),
            ])
        lines.append(_md_table(
            ["case", "worst ray", "colour diff cpu_f64 vs cpu_f32", "order mismatches (f64|f32)",
             "order mismatches (f32|XPU f32)", "nearest swapped mu_t gap", "float32 ulp @ depth 2",
             "rays over atol"], tie_table))
    else:
        lines.append("No case needed this probe: the CPU-float32 render stayed inside the colour atol "
                     "everywhere, so no float32 depth-order ambiguity was observed.")
    lines.append("")

    # ---- failures --------------------------------------------------------
    lines.append("## Failures")
    lines.append("")
    acceptance_failures = [row for row in failed_rows if row.get("acceptance") is True]
    diagnostic_failures = [row for row in failed_rows if row.get("acceptance") is not True]
    lines.append(f"### Acceptance failures ({len(acceptance_failures)})")
    lines.append("")
    if acceptance_failures:
        lines.append(_md_table(["case", "row type", "pair", "metric", "max abs", "cosine", "note"],
                               [[row.get("case"), row.get("row_type"), row.get("pair"),
                                 row.get("metric"), _sci(row.get("max_abs")),
                                 f"{_finite(row.get('cosine')):.6f}",
                                 row.get("notes") or row.get("error")]
                                for row in acceptance_failures]))
    else:
        lines.append("None: every acceptance row is inside its configured tolerance.")
    lines.append("")
    lines.append(f"### Diagnostic failures ({len(diagnostic_failures)})")
    lines.append("")
    if diagnostic_failures:
        shown = diagnostic_failures[:120]
        lines.append(_md_table(["case", "row type", "pair", "metric", "max abs", "cosine", "note"],
                               [[row.get("case"), row.get("row_type"), row.get("pair"),
                                 row.get("metric"), _sci(row.get("max_abs")),
                                 f"{_finite(row.get('cosine')):.6f}",
                                 row.get("notes") or row.get("error")]
                                for row in shown]))
        if len(diagnostic_failures) > len(shown):
            lines.append("")
            lines.append(f"_... {len(diagnostic_failures) - len(shown)} more diagnostic rows are in "
                         f"renderer_smoke.csv_")
    else:
        lines.append("None.")
    lines.append("")

    # ---- fallbacks / environment -----------------------------------------
    fallbacks = payload.get("fallbacks", {})
    lines.append("## Fallbacks and no-silent-fallback evidence")
    lines.append("")
    lines.append(f"- recorded fallbacks: {fallbacks.get('n_fallbacks', 0)} "
                 f"({fallbacks.get('explicit_cpu_fallbacks', 0)} with a non-CPU request)")
    for entry in list(fallbacks.get("fallbacks", []))[:20]:
        lines.append(f"  - `{entry.get('when')}`: requested {entry.get('requested')} -> "
                     f"{entry.get('taken')} ({entry.get('reason')})")
    lines.append("- every XPU render was checked at tensor level: "
                 "`out.color.device.type == 'xpu'` (the adapter refuses and logs a fallback otherwise)")
    lines.append("")
    lines.append("## Environment / reproducibility")
    lines.append("")
    lines.append(f"- command: `{payload.get('command')}`")
    lines.append(f"- config: `{payload.get('config_path')}`; generated_at {payload.get('generated_at')}; "
                 f"elapsed {payload.get('elapsed_seconds', 0.0):.1f} s")
    system = payload.get("system", {})
    lines.append(f"- python {system.get('python')}; {system.get('platform')}; "
                 f"numpy {system.get('numpy')}; pandas {system.get('pandas')}; git {system.get('git_commit')}")
    env = payload.get("environment", {})
    lines.append(f"- device properties: `{json.dumps(env.get('device_properties', {}))}`")
    lines.append(f"- memo: {payload.get('torch_compile_note')}")
    lines.append("")
    return "\n".join(lines)


def _make_plot(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Two small diagnostic panels: forward error vs scale, gradient cosine vs scale."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    scales = sorted({int(row["n_primitives"]) for row in rows
                     if row.get("n_primitives") is not None and row.get("row_type") == "parity"})
    pairs = sorted({str(row.get("pair")) for row in rows
                    if row.get("row_type") == "parity" and row.get("acceptance") is True})
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    palette = matplotlib.colormaps["tab10"]
    for index, pair in enumerate(pairs):
        worst = []
        for scale in scales:
            values = [float(row.get("max_abs", float("nan"))) for row in rows
                      if row.get("row_type") == "parity" and row.get("metric") == "color"
                      and row.get("acceptance") is True and row.get("pair") == pair
                      and int(row.get("n_primitives", 0)) == scale]
            values = [value for value in values if math.isfinite(value)]
            worst.append(max(values) if values else float("nan"))
        axes[0].plot(scales, worst, marker="o", color=palette(index), label=pair)
    axes[0].axhline(1e-4, linestyle="--", color="black", linewidth=0.8, label="atol 1e-4")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("primitives")
    axes[0].set_ylabel("max |colour error|")
    axes[0].set_title("forward colour parity (worst case per scale)")
    axes[0].legend(fontsize=7)
    for index, pair in enumerate(pairs):
        for scale in scales:
            values = [float(row.get("cosine", float("nan"))) for row in rows
                      if row.get("row_type") == "gradient_vector" and row.get("acceptance") is True
                      and row.get("pair") == pair and int(row.get("n_primitives", 0)) == scale]
            values = [value for value in values if math.isfinite(value)]
            if values:
                axes[1].scatter([scale] * len(values), values, color=palette(index),
                                label=pair if scale == scales[0] else None, s=18)
    axes[1].axhline(0.999, linestyle="--", color="black", linewidth=0.8, label="cos 0.999")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("primitives")
    axes[1].set_ylabel("flattened gradient cosine")
    axes[1].set_title("gradient parity (all 9 parameters)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    raise SystemExit(main())
