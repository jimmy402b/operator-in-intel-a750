"""Device-agnostic execution layer for the DTU Phase 40 grid (CPU / V100 CUDA / Intel XPU).

Why this module exists
----------------------
Phase 39 (:mod:`experiments.exp39_dtu_smoke`) runs one ``(scan, method)`` cell on
CPU through :func:`eggs_proto.training_regimes.train_followup`, which is the
reference training loop.  Phase 40 must run the *same* model and loss on two
very different machines with identical numerical conventions:

* a CPU box (this checkout, ``torch`` CPU build, no GPU);
* one V100 GPU (CUDA, ``float64`` kept so the numbers do not need recalibration).

:func:`train_followup` cannot be used unchanged on a GPU for three reasons:

1. ``FollowupModel`` parameters, ``targets``, ``to_images`` index tensors and the
   ``RayBatch`` are all created on the default device (CPU), so a CUDA run would
   fail on the first tensor op;
2. it calls ``float(loss.detach())``, ``float(grad_norm)``, ``float(...)`` for
   every loss part and ``.cpu().numpy()`` for the thickness statistics on *every*
   iteration -- each of those is a device -> host synchronisation, which is
   acceptable on CPU but a stall on a GPU;
3. the per-iteration finite check ``any(not torch.all(torch.isfinite(p)).item()
   ...)`` is one synchronisation per parameter per iteration.

This module therefore provides:

* :class:`DevicePolicy` -- ``device`` (``cpu`` / ``cuda``), ``dtype``
  (``float64`` default), ``sync_every`` (host-sync window), ``batch_runs``
  (reserved), ``deterministic``;
* :func:`prepare_environment` / :func:`configure_determinism` /
  :func:`deterministic_probe` -- the CUDA determinism switches, recorded as JSON;
* :func:`build_resident_batch` -- moves the numpy ray batch / targets to the
  device *once per cell* so no PCIe round trip happens inside the loop;
* :func:`train_resident` -- a faithful mirror of :func:`train_followup` (same
  optimizer groups, same loss terms, same HardTypeExchange cadence) that
  accumulates loss / grad-norm / NaN / thickness statistics in device tensors
  and only copies them to the host every ``sync_every`` iterations and at the
  end of the cell;
* :func:`move_model_to_device` / :func:`to_host_model` -- model residency moves
  (evaluation deliberately runs on the CPU, reusing the reference
  ``evaluate_views`` path unchanged);
* :func:`peak_memory_mb` -- process peak RSS (CPU) or
  ``torch.cuda.max_memory_allocated`` (CUDA), for the hardware record the
  experiment manual (section 9.3) asks for.

XPU (Intel Arc A750, the operator-porting round)
------------------------------------------------
``device="xpu"`` is accepted as a third backend.  Alchemist reports
``has_fp64=0`` and a float64 tensor on the device raises, so XPU cells must use
``dtype="float32"``; the float64 bookkeeping accumulators in
:func:`train_resident` become float32 there (CPU/CUDA keep float64, so their
numbers are bit-identical to Phase 39/40).  Peak memory is read from
``torch.xpu.max_memory_allocated`` and the device record carries name / driver /
total memory / fp64 / fp16 flags.

Equivalence contract
--------------------
The *only* algorithmic differences with :func:`train_followup` are:

* the loss / grad-norm / NaN / thickness values are read back every
  ``sync_every`` iterations instead of every iteration (the stored values are
  bit-identical, the gradient steps are unchanged);
* divergence is *detected* at the end of a sync window instead of inside the
  iteration, but the model is still restored to the last finite state (a
  snapshot is kept for every iteration of the current window);
* the HardTypeExchange probe loss is assembled term by term as tensors instead
  of going through :func:`eggs_proto.geometry_losses.composite_loss` (which
  returns python floats); the summed terms are the same, so the probe gradient
  matches up to float64 addition order.

``experiments.exp40_dtu_main --check-device`` runs both implementations on a
reduced scene and asserts the recorded losses / grad norms / thickness
trajectories agree (this is the regression test for the contract above).

Multi-run batching (``batch_runs``) is *not* implemented: the parameter is
accepted and recorded so a later GPU profile can be added without changing the
manifest schema, but a value > 1 is reported as unsupported instead of silently
doing something different.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import torch

from .consistent_renderer import ConsistentContinuousRenderer
from .continuous_renderer import continuous_scene_to_tensors
from .continuous_types import H_SURFACE, H_VOLUME, ContinuousScene, make_continuous
from .dtu_training import DtuTiledBatch, training_targets
from .geometry_losses import (
    LossConfig,
    appearance_view_consistency_loss,
    depth_loss,
    normal_loss,
    photometric_loss,
    thickness_smoothness_loss,
)
from .render_core import RayBatch, RenderConfig
from .training_regimes import FollowupConfig, FollowupModel, gt_tensors
from .types import Ray

DEVICE_CHOICES: tuple[str, ...] = ("cpu", "cuda", "xpu")
DTYPE_CHOICES: tuple[str, ...] = ("float64", "float32")
#: Devices whose PyTorch build exposes native float64.  Alchemist (Arc A750) does
#: not: ``has_fp64=0`` and a float64 tensor raises, so XPU accumulator buffers use
#: the policy dtype.  CPU/CUDA keep float64 buffers so their numbers do not change.
FLOAT64_NATIVE_DEVICES: tuple[str, ...] = ("cpu", "cuda")


# --------------------------------------------------------------------------- #
# device / dtype policy
# --------------------------------------------------------------------------- #
@dataclass
class DevicePolicy:
    """Where and in which precision a cell runs, plus the sync window."""

    device: str = "cpu"
    dtype: str = "float64"
    sync_every: int = 10
    batch_runs: int = 1
    deterministic: bool = True
    cudnn_benchmark: bool = False

    def __post_init__(self) -> None:
        self.device = str(self.device).lower()
        if self.device not in DEVICE_CHOICES:
            raise ValueError(f"device must be one of {DEVICE_CHOICES}, got {self.device!r}")
        self.dtype = str(self.dtype).lower()
        if self.dtype not in DTYPE_CHOICES:
            raise ValueError(f"dtype must be one of {DTYPE_CHOICES}, got {self.dtype!r}")
        self.sync_every = max(int(self.sync_every), 1)
        self.batch_runs = int(self.batch_runs)

    # ---- resolved handles ---------------------------------------------
    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)

    def torch_dtype(self) -> torch.dtype:
        return torch.float64 if self.dtype == "float64" else torch.float32

    def render_config(self) -> RenderConfig:
        """``RenderConfig`` used to materialise device-resident ray batches."""
        return RenderConfig(dtype=self.dtype, device=self.device)

    def resolve(self) -> dict[str, Any]:
        """Validate the requested device; never silently falls back to CPU."""
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "device='cuda' was requested but torch.cuda.is_available() is False "
                f"(torch {torch.__version__}); install a CUDA build or pass --device cpu"
            )
        if self.device == "xpu":
            xpu = getattr(torch, "xpu", None)
            if xpu is None or not xpu.is_available():
                raise RuntimeError(
                    "device='xpu' was requested but torch.xpu.is_available() is False "
                    f"(torch {torch.__version__}); install the XPU build "
                    "(torch==<ver>+xpu) and an Intel GPU driver, or pass --device cpu"
                )
            try:
                props = xpu.get_device_properties(0)
                if self.dtype == "float64" and not bool(getattr(props, "has_fp64", False)):
                    raise RuntimeError(
                        "device='xpu' with dtype='float64' is not supported by this device "
                        f"({xpu.get_device_name(0)}, has_fp64=0): float64 tensors raise "
                        "'Required aspect fp64 is not supported on the device'. "
                        "Use dtype='float32' on XPU and keep the CPU float64 oracle for reference."
                    )
            except RuntimeError:
                raise
            except Exception:  # pragma: no cover - defensive
                pass
        return {
            "device": self.device,
            "device_resolved": str(self.torch_device),
            "dtype": self.dtype,
            "sync_every": int(self.sync_every),
            "batch_runs": int(self.batch_runs),
            "batch_runs_implemented": False,
            "deterministic_requested": bool(self.deterministic),
            "cudnn_benchmark": bool(self.cudnn_benchmark),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "dtype": self.dtype,
            "sync_every": int(self.sync_every),
            "batch_runs": int(self.batch_runs),
            "batch_runs_implemented": False,
            "deterministic": bool(self.deterministic),
            "cudnn_benchmark": bool(self.cudnn_benchmark),
        }


def policy_from_config(cfg: Mapping[str, Any], overrides: Mapping[str, Any] | None = None
                       ) -> DevicePolicy:
    """Build a :class:`DevicePolicy` from the YAML ``device`` block (or flat keys)."""
    block = dict(cfg.get("device_block", {})) or dict(cfg.get("execution", {}))
    flat = {key: cfg[key] for key in ("device", "dtype", "sync_every", "batch_runs",
                                      "deterministic", "cudnn_benchmark") if key in cfg}
    merged = {**flat, **block}
    if overrides:
        merged.update({k: v for k, v in overrides.items() if v is not None})
    return DevicePolicy(
        device=str(merged.get("device", "cpu")),
        dtype=str(merged.get("dtype", "float64")),
        sync_every=int(merged.get("sync_every", 10)),
        batch_runs=int(merged.get("batch_runs", 1)),
        deterministic=bool(merged.get("deterministic", True)),
        cudnn_benchmark=bool(merged.get("cudnn_benchmark", False)),
    )


# --------------------------------------------------------------------------- #
# CUDA environment / determinism
# --------------------------------------------------------------------------- #
def prepare_environment(policy: DevicePolicy) -> dict[str, Any]:
    """Set the CUDA env variables *before* the first CUDA call.

    ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` is required by
    ``torch.use_deterministic_algorithms(True)`` for cuBLAS determinism; it must
    be present before torch creates a cuBLAS handle, hence this call happens at
    the very beginning of the experiment ``main``.
    """
    record: dict[str, Any] = {
        "cublas_workspace_config": None,
        "cublas_workspace_config_set_here": False,
        "torch_deterministic_algorithms_available": hasattr(
            torch, "use_deterministic_algorithms"),
    }
    if policy.device == "cuda":
        existing = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if existing is None:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            record["cublas_workspace_config_set_here"] = True
        record["cublas_workspace_config"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    return record


def configure_determinism(policy: DevicePolicy) -> dict[str, Any]:
    """Apply the deterministic switches and record exactly what was applied."""
    record: dict[str, Any] = {
        "requested": bool(policy.deterministic),
        "use_deterministic_algorithms": False,
        "warn_only": False,
        "cudnn_deterministic": None,
        "cudnn_benchmark": None,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "fallback_reason": None,
    }
    if policy.device == "cuda":
        try:
            torch.backends.cudnn.deterministic = bool(policy.deterministic)
            torch.backends.cudnn.benchmark = bool(policy.cudnn_benchmark)
            record["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
            record["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
        except Exception as exc:  # pragma: no cover - CUDA only
            record["fallback_reason"] = f"cudnn flags: {type(exc).__name__}: {exc}"
    if not policy.deterministic:
        return record
    try:
        torch.use_deterministic_algorithms(True)
        record["use_deterministic_algorithms"] = True
    except Exception as exc:  # pragma: no cover - depends on the torch build
        torch.use_deterministic_algorithms(True, warn_only=True)
        record["use_deterministic_algorithms"] = True
        record["warn_only"] = True
        record["fallback_reason"] = f"{type(exc).__name__}: {exc}"
    return record


def _probe_scene(policy: DevicePolicy) -> tuple[ContinuousScene, RayBatch]:
    """Tiny 2-primitive / 8-ray scene used to shake out the device path."""
    primitives = [
        make_continuous(center=np.array([0.0, 0.0, 0.0]), normal=np.array([0.0, 0.0, 1.0]),
                        scale_u=0.05, scale_v=0.05, thickness=5e-3, omega=1.5,
                        color=np.array([0.5, 0.4, 0.3]), primitive_id=0),
        make_continuous(center=np.array([0.02, -0.01, 0.01]), normal=np.array([0.1, 0.0, 1.0]),
                        scale_u=0.04, scale_v=0.04, thickness=5e-3, omega=1.2,
                        color=np.array([0.2, 0.7, 0.6]), primitive_id=1),
    ]
    rays = [
        Ray(origin=np.array([0.05 * (i - 3.5), 0.02, 1.0]),
            direction=np.array([0.0, 0.0, -1.0]) / np.linalg.norm([0.0, 0.0, -1.0]),
            near=0.2, far=2.0, pixel_id=(i // 4, i % 4))
        for i in range(8)
    ]
    scene = ContinuousScene(primitives=primitives, rays=rays, name="device_probe")
    batch = RayBatch.from_rays(rays, policy.render_config())
    return scene, batch


def _probe_tensors_to_device(tensors, policy: "DevicePolicy"):
    """Move a ``ContinuousSceneTensors`` bundle onto the policy device/dtype.

    ``continuous_scene_to_tensors`` keeps whatever device the render config
    implies; on CUDA the probe used to mix CPU scene tensors with the (already
    device-resident) ``RayBatch`` and died with "Expected all tensors to be on
    the same device".  Anything non-tensor (e.g. ``primitive_ids`` numpy array)
    is passed through untouched.
    """
    from dataclasses import fields, replace

    device = torch.device(policy.device)
    dtype = torch.float64 if str(policy.dtype) == "float64" else torch.float32

    def move(value):
        if torch.is_tensor(value):
            return value.to(device=device, dtype=dtype)
        return value

    return replace(tensors, **{f.name: move(getattr(tensors, f.name))
                               for f in fields(tensors)})


def deterministic_probe(policy: DevicePolicy, renderer: ConsistentContinuousRenderer,
                        mode: str = "fixed_node") -> dict[str, Any]:
    """Run a representative op set on the target device and report failures.

    ``torch.use_deterministic_algorithms(True)`` raises lazily (at the first op
    without a deterministic kernel), so the switch can only be validated by
    executing code.  This probe renders a two-primitive scene (both the training
    and the evaluation code path live in ``render_rays_continuous``) and reports
    which ops fail, instead of crashing the grid halfway through.
    """
    failures: list[str] = []
    started = time.perf_counter()
    own_flag = bool(policy.deterministic)
    try:
        scene, batch = _probe_scene(policy)
        tensors = _probe_tensors_to_device(
            continuous_scene_to_tensors(scene, renderer.config_for(mode)), policy)
        out = renderer.render_batch(tensors, batch, mode, color_matrix=None)
        _ = out.color.sum() + out.transmittance.sum() + out.depth_center.sum()
        _ = torch.median(out.depth_center)
        _ = torch.sort(out.depth_center).values
        idx = torch.stack([torch.isfinite(out.color).all().reshape(()),
                           torch.isfinite(out.depth_center).all().reshape(())]).all()
        _ = float(idx.to(torch.int64).sum())
    except RuntimeError as exc:
        failures.append(f"{mode}: {type(exc).__name__}: {exc}")
        if own_flag:
            torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as exc:
        failures.append(f"{mode}: {type(exc).__name__}: {exc}")
    return {
        "device": policy.device,
        "dtype": policy.dtype,
        "mode": mode,
        "available": not failures,
        "failures": failures,
        "seconds": float(time.perf_counter() - started),
        "warn_only_after_probe": bool(_warn_only_enabled()),
    }


def _warn_only_enabled() -> bool:
    checker = getattr(torch, "are_deterministic_algorithms_warn_only_enabled", None)
    try:
        return bool(checker()) if checker is not None else False
    except Exception:  # pragma: no cover - defensive
        return False


def device_report(policy: DevicePolicy) -> dict[str, Any]:
    """Hardware / software record required by the manual section 9.3."""
    report: dict[str, Any] = {
        "device_policy": policy.as_dict(),
        "torch": torch.__version__,
        "torch_version_detail": str(torch.__version__),
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "torch_num_threads": int(torch.get_num_threads()),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_version": (int(torch.backends.cudnn.version())
                          if torch.backends.cudnn.is_available() else None),
        "cuda_device_name": None,
        "cuda_device_capability": None,
        "cuda_device_total_memory_MB": None,
    }
    if policy.device == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        report["cuda_device_name"] = str(props.name)
        report["cuda_device_capability"] = [int(props.major), int(props.minor)]
        report["cuda_device_total_memory_MB"] = float(props.total_memory) / (1024.0 ** 2)
        report["cuda_device_count"] = int(torch.cuda.device_count())
    if policy.device == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            props = xpu.get_device_properties(0)
            report["xpu_device_name"] = str(xpu.get_device_name(0))
            report["xpu_device_count"] = int(xpu.device_count())
            report["xpu_total_memory_MB"] = float(getattr(props, "total_memory", 0)) / (1024.0 ** 2)
            report["xpu_driver_version"] = str(getattr(props, "driver_version", "unknown"))
            report["xpu_has_fp64"] = bool(getattr(props, "has_fp64", False))
            report["xpu_has_fp16"] = bool(getattr(props, "has_fp16", False))
            report["xpu_platform_name"] = str(getattr(props, "platform_name", ""))
    return report


#: The V100 is sm_70 (Volta).  cu128+ dropped Volta, and PyTorch stopped shipping
#: cu126 wheels after 2.14, so the server run is expected to be pinned to
#: ``torch==2.14.0+cu126``.  Nothing in this module uses 2.15-only APIs: the
#: device loop only relies on Adam / clip_grad_norm_ / index_put / sort / std /
#: ``torch.cuda.max_memory_allocated`` and torch.cuda, all of which exist in 2.14.
REQUIRED_CAPABILITY_MAJOR = 7
RECOMMENDED_TORCH_CUDA = "torch==2.14.0+cu126"


def assert_torch_cuda_compat(policy: DevicePolicy) -> dict[str, Any]:
    """Validate torch/CUDA/Volta for a ``device="cuda"`` run and print the trio.

    Raises a :class:`RuntimeError` with the exact measured values when CUDA is
    unavailable or the device capability is below 7.0 (i.e. the wheel cannot run
    the kernel set this project was validated against).  A CPU policy is a no-op.
    """
    report: dict[str, Any] = {
        "device": policy.device,
        "torch": str(torch.__version__),
        "torch_cuda": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "capability": None,
        "cuda_device_name": None,
        "recommended_pin": RECOMMENDED_TORCH_CUDA,
        "note": ("Volta (sm_70) is supported by cu126 wheels up to torch 2.14; "
                 "cu128+ and torch >= 2.15 do not ship Volta kernels"),
    }
    if policy.device != "cuda":
        return report
    if not torch.cuda.is_available():
        raise RuntimeError(
            "device='cuda' but torch.cuda.is_available() is False: torch="
            f"{torch.__version__} torch.version.cuda={getattr(torch.version, 'cuda', None)}. "
            f"Install the pinned CUDA build ({RECOMMENDED_TORCH_CUDA}) on the V100 host."
        )
    props = torch.cuda.get_device_properties(0)
    capability = (int(props.major), int(props.minor))
    report["capability"] = [capability[0], capability[1]]
    report["cuda_device_name"] = str(props.name)
    print(f"phase40 cuda: torch={torch.__version__} "
          f"torch.version.cuda={getattr(torch.version, 'cuda', None)} "
          f"capability={capability[0]}.{capability[1]} device={props.name}", flush=True)
    if capability[0] < REQUIRED_CAPABILITY_MAJOR:
        raise RuntimeError(
            f"CUDA device {props.name} reports compute capability "
            f"{capability[0]}.{capability[1]}; this project requires >= "
            f"{REQUIRED_CAPABILITY_MAJOR}.0 (V100 = 7.0).  torch={torch.__version__} "
            f"torch.version.cuda={getattr(torch.version, 'cuda', None)}"
        )
    return report


# --------------------------------------------------------------------------- #
# memory record
# --------------------------------------------------------------------------- #
def _windows_peak_working_set_mb() -> float | None:
    try:  # pragma: no cover - platform branch
        import ctypes
        import ctypes.wintypes as wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        psapi = ctypes.WinDLL("psapi.dll")
        kernel32 = ctypes.WinDLL("kernel32.dll")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p,
                                              ctypes.POINTER(_Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters),
                                      counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 ** 2)
    except Exception:
        return None
    return None


def _unix_peak_rss_mb() -> float | None:
    try:  # pragma: no cover - platform branch
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        value = float(usage)
        return value / (1024.0 ** 2) if value > 1e7 else value / 1024.0
    except Exception:
        return None
    return None


def reset_memory_peaks(policy: DevicePolicy) -> None:
    if policy.device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    elif policy.device == "xpu" and getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        torch.xpu.reset_peak_memory_stats()


def peak_memory_mb(policy: DevicePolicy) -> tuple[float, str]:
    """Return ``(value_MB, measurement)`` for the per-cell hardware record."""
    if policy.device == "cuda" and torch.cuda.is_available():
        allocated = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)
        reserved = float(torch.cuda.max_memory_reserved()) / (1024.0 ** 2)
        return allocated, f"cuda_max_memory_allocated (reserved peak {reserved:.1f} MB)"
    if policy.device == "xpu" and getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        allocated = float(torch.xpu.max_memory_allocated()) / (1024.0 ** 2)
        reserved = float(torch.xpu.memory_reserved()) / (1024.0 ** 2)
        return allocated, f"xpu_max_memory_allocated (reserved peak {reserved:.1f} MB)"
    value = _windows_peak_working_set_mb() if os.name == "nt" else _unix_peak_rss_mb()
    if value is None:
        return float("nan"), "unavailable"
    return float(value), "process_peak_working_set (monotone high-water mark)"


# --------------------------------------------------------------------------- #
# resident (device) batch
# --------------------------------------------------------------------------- #
@dataclass
class ResidentBatch:
    """Ray batch + targets that live on the device for the whole cell."""

    rays: RayBatch
    rows: torch.Tensor
    cols: torch.Tensor
    shape: tuple[int, int]
    targets: dict[str, torch.Tensor]
    pixel_ids: np.ndarray
    n_rays: int
    device: torch.device
    dtype: torch.dtype

    def bytes_resident(self) -> int:
        total = 0
        for tensor in (self.rays.origin, self.rays.direction, self.rays.near, self.rays.far):
            total += int(tensor.numel()) * int(tensor.element_size())
        total += int(self.rows.numel() + self.cols.numel()) * 8
        for tensor in self.targets.values():
            total += int(tensor.numel()) * int(tensor.element_size())
        return total

    def summary(self) -> dict[str, Any]:
        return {
            "n_rays": int(self.n_rays),
            "shape": [int(self.shape[0]), int(self.shape[1])],
            "device": str(self.device),
            "dtype": str(self.dtype),
            "resident_MB": float(self.bytes_resident()) / (1024.0 ** 2),
            "target_keys": sorted(self.targets),
            "note": "rays/targets are materialised on the device once per cell; "
                    "no per-iteration host transfer",
        }


def build_resident_batch(batch: DtuTiledBatch, policy: DevicePolicy,
                         *, target_override: Mapping[str, np.ndarray] | None = None) -> ResidentBatch:
    """numpy -> device tensors, once per cell (the Phase 40 residency contract)."""
    rays = RayBatch.from_rays(list(batch.rays), policy.render_config())
    pixel_ids = np.asarray(batch.pixel_ids, dtype=np.int64)
    rows = torch.as_tensor(pixel_ids[:, 0], dtype=torch.long, device=policy.torch_device)
    cols = torch.as_tensor(pixel_ids[:, 1], dtype=torch.long, device=policy.torch_device)
    source = target_override if target_override is not None else training_targets(batch)
    cpu_targets = gt_tensors({k: v for k, v in dict(source).items() if k != "gt_usage"})
    dtype = policy.torch_dtype()
    device = policy.torch_device
    targets: dict[str, torch.Tensor] = {}
    for key, value in cpu_targets.items():
        if value.is_floating_point():
            targets[key] = value.to(device=device, dtype=dtype, non_blocking=False)
        else:
            targets[key] = value.to(device=device, non_blocking=False)
    return ResidentBatch(
        rays=rays, rows=rows, cols=cols, shape=(int(batch.shape[0]), int(batch.shape[1])),
        targets=targets, pixel_ids=pixel_ids, n_rays=int(batch.n_rays),
        device=device, dtype=dtype,
    )


# --------------------------------------------------------------------------- #
# images from per-ray output (device-safe mirror of training_regimes.to_images)
# --------------------------------------------------------------------------- #
def to_images_resident(out, residency: ResidentBatch) -> dict[str, torch.Tensor]:
    """Same buffers as :func:`eggs_proto.training_regimes.to_images`, on device.

    XPU note: this torch 2.15+xpu build on Windows aborts the Level-Zero runtime
    (``AssertHandler`` + access violation) on *advanced indexing* -- ``img.index_put``,
    ``img[rows, cols]`` and ``img[rows, cols] = values`` all crash, while
    ``torch.gather`` / ``torch.index_select`` / ``Tensor.scatter`` work.  The
    per-ray -> image scatter is therefore done with ``scatter`` on XPU; the CPU/CUDA
    path keeps the original ``index_put`` so Phase 39/40 numbers are untouched.
    """

    h, w = residency.shape

    def image(values: torch.Tensor) -> torch.Tensor:
        if values.device.type == "xpu":
            channels = int(values.shape[-1])
            flat_index = residency.rows * int(w) + residency.cols          # (R,)
            if channels == 1:
                buffer = torch.zeros((h * w, 1), dtype=values.dtype, device=values.device)
                buffer = buffer.scatter(0, flat_index.unsqueeze(-1), values.reshape(-1, 1))
                return buffer.reshape(h, w)
            buffer = torch.zeros((h * w, channels), dtype=values.dtype, device=values.device)
            buffer = buffer.scatter(
                0, flat_index.unsqueeze(-1).expand(-1, channels), values.reshape(-1, channels)
            )
            return buffer.reshape(h, w, channels)
        img = torch.zeros((h, w, values.shape[-1]), dtype=values.dtype, device=values.device)
        return img.index_put((residency.rows, residency.cols), values)

    return {
        "color": image(out.color),
        "depth_center": image(out.depth_center.unsqueeze(-1)).squeeze(-1),
        "depth_emission": image(out.depth_emission.unsqueeze(-1)).squeeze(-1),
        "normal": image(out.normal),
        "transmittance": image(out.transmittance.unsqueeze(-1)).squeeze(-1),
    }


# --------------------------------------------------------------------------- #
# loss as tensors (no host sync; mirrors geometry_losses.composite_loss)
# --------------------------------------------------------------------------- #
PART_NAMES: tuple[str, ...] = ("photometric", "depth", "normal", "thickness_smooth",
                               "view_consistency")


def composite_loss_tensors(
    cfg: LossConfig,
    *,
    pred_color: torch.Tensor,
    gt_color: torch.Tensor,
    pred_depth: torch.Tensor | None = None,
    gt_depth: torch.Tensor | None = None,
    depth_mask: torch.Tensor | None = None,
    pred_normal: torch.Tensor | None = None,
    gt_normal: torch.Tensor | None = None,
    normal_mask: torch.Tensor | None = None,
    thickness: torch.Tensor | None = None,
    colors_per_view: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``composite_loss`` with tensor parts (identical sum, no ``float()`` calls)."""
    parts: dict[str, torch.Tensor] = {}
    zero = torch.zeros((), dtype=pred_color.dtype, device=pred_color.device)
    total = cfg.w_photometric * photometric_loss(pred_color, gt_color)
    parts["photometric"] = total.detach()
    if cfg.w_depth > 0.0 and pred_depth is not None and gt_depth is not None:
        term = depth_loss(pred_depth, gt_depth, depth_mask)
        total = total + cfg.w_depth * term
        parts["depth"] = term.detach()
    else:
        parts["depth"] = zero
    if cfg.w_normal > 0.0 and pred_normal is not None and gt_normal is not None:
        term = normal_loss(pred_normal, gt_normal, normal_mask)
        total = total + cfg.w_normal * term
        parts["normal"] = term.detach()
    else:
        parts["normal"] = zero
    if cfg.w_thickness_smooth > 0.0 and thickness is not None:
        term = thickness_smoothness_loss(thickness)
        total = total + cfg.w_thickness_smooth * term
        parts["thickness_smooth"] = term.detach()
    else:
        parts["thickness_smooth"] = zero
    if cfg.w_view_consistency > 0.0 and colors_per_view is not None:
        term = appearance_view_consistency_loss(colors_per_view)
        total = total + cfg.w_view_consistency * term
        parts["view_consistency"] = term.detach()
    else:
        parts["view_consistency"] = zero
    return total, parts


# --------------------------------------------------------------------------- #
# model residency
# --------------------------------------------------------------------------- #
MODEL_TENSOR_NAMES: tuple[str, ...] = ("center", "normal", "tangent_u", "log_scale_u",
                                       "log_scale_v", "raw_omega", "appearance", "raw_h")


def move_model_to_device(model: FollowupModel, policy: DevicePolicy) -> FollowupModel:
    """Move every parameter / buffer of ``FollowupModel`` onto the device in place.

    Parameter identity is preserved (``param.data`` is replaced), so an optimizer
    created *after* this call optimises the resident tensors.
    """
    device = policy.torch_device
    dtype = policy.torch_dtype()
    with torch.no_grad():
        for name in MODEL_TENSOR_NAMES:
            value = getattr(model, name, None)
            if value is None:
                continue
            getattr(model, name).data = value.data.to(device=device, dtype=dtype)
        if getattr(model, "_h_fixed", None) is not None:
            model._h_fixed = model._h_fixed.to(device=device, dtype=dtype)
    return model


def to_host_model(model: FollowupModel) -> FollowupModel:
    """Move the model back to CPU float64 (evaluation path, reference renderer)."""
    return move_model_to_device(model, DevicePolicy(device="cpu", dtype="float64"))


# --------------------------------------------------------------------------- #
# training loop (faithful mirror of training_regimes.train_followup)
# --------------------------------------------------------------------------- #
def _snapshot(model: FollowupModel) -> dict[str, torch.Tensor]:
    return {name: getattr(model, name).detach().clone()
            for name in MODEL_TENSOR_NAMES if getattr(model, name, None) is not None}


def _restore(model: FollowupModel, snapshot: Mapping[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, value in snapshot.items():
            getattr(model, name).copy_(value)


def _probe_directions(dirs: torch.Tensor, count: int = 8) -> torch.Tensor:
    base = torch.tensor([
        [0.0, 0.0, 1.0], [0.0, 0.3, 1.0], [0.3, 0.0, 1.0], [-0.3, 0.0, 1.0],
        [0.0, -0.3, 1.0], [0.2, 0.2, 1.0], [-0.2, 0.2, 1.0], [0.2, -0.2, 1.0],
    ], dtype=dirs.dtype, device=dirs.device)
    return base / torch.clamp(torch.linalg.norm(base, dim=1, keepdim=True), min=1e-30)


def _numpy_median(values: torch.Tensor) -> torch.Tensor:
    """Median that matches ``np.median`` (mean of the two middle values if even)."""
    flat = values.reshape(-1)
    ordered = torch.sort(flat).values
    n = int(ordered.numel())
    if n == 0:
        return torch.zeros((), dtype=values.dtype, device=values.device)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def exchange_types_device(model: FollowupModel, threshold: float = 0.0,
                          patience: int = 2) -> int:
    """Device-safe mirror of :meth:`FollowupModel.exchange_types`.

    The reference method calls ``bit_volume.numpy()``, which raises on a CUDA
    tensor, and reads one scalar at a time (one device sync per primitive).  This
    version keeps the *same* numpy state (``exchange_history`` / ``exchange_counts``
    / ``exchange_flips``) and the same decision rule, but copies the sign vector
    and the bit vector to the host once per exchange event and writes the new
    ``_h_fixed`` back to the tensor's device.  The result is bit-identical to the
    reference on CPU (verified by ``exp40 --check-device``) and works on CUDA.
    """
    if model.thickness_mode != "discrete" or model._h_fixed is None:
        return 0
    n = int(model.center.shape[0])
    bit_volume = (model._h_fixed.detach() > 0.5 * (H_SURFACE + H_VOLUME))
    bit_host = bit_volume.detach().cpu().numpy().astype(np.float64)
    grad = model.raw_h.grad
    if grad is None:
        sign = torch.zeros(n, dtype=model.dtype, device=model.center.device)
    else:
        sign = torch.sign(grad)
    sign_host = sign.detach().cpu().numpy()
    if model.exchange_history is None:
        model.exchange_history = np.zeros(n, dtype=np.float64)
    flips = 0
    for index in range(n):
        value = float(sign_host[index])
        if value != 0.0 and np.sign(model.exchange_history[index]) == np.sign(value):
            model.exchange_counts[index] += 1
        else:
            model.exchange_counts[index] = 1 if value != 0.0 else 0
        model.exchange_history[index] = value
        if value == 0.0 or abs(value) < float(threshold) \
                or model.exchange_counts[index] < int(patience):
            continue
        if bit_host[index] == 0.0 and value < 0.0:
            bit_host[index] = 1.0
            flips += 1
        elif bit_host[index] == 1.0 and value > 0.0:
            bit_host[index] = 0.0
            flips += 1
    if flips:
        new_h = np.where(bit_host > 0.5, H_VOLUME, H_SURFACE)
        model._h_fixed = torch.as_tensor(new_h, dtype=model.dtype,
                                        device=model.center.device)
        model.exchange_flips += int(flips)
    return int(flips)


@dataclass
class TrainRun:
    """Outcome of :func:`train_resident` (mirror of ``FollowupResult`` + device stats)."""

    iterations_planned: int = 0
    iterations_run: int = 0
    losses: list[float] = field(default_factory=list)
    loss_parts: list[dict[str, float]] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    thickness_trajectory: list[dict[str, float]] = field(default_factory=list)
    n_quadrature_total: float = 0.0
    diverged: bool = False
    exchange_flips: int = 0
    parameter_counts: dict[str, int] = field(default_factory=dict)
    model: FollowupModel | None = None
    final_loss: float = float("nan")
    train_seconds: float = 0.0
    host_syncs: int = 0
    sync_every: int = 10
    sync_free_loss: bool = True
    windowed_divergence_check: bool = True
    device: str = "cpu"
    dtype: str = "float64"

    def loss_range(self) -> dict[str, float]:
        if not self.losses:
            return {"first": float("nan"), "last": float("nan"), "min": float("nan")}
        return {"first": float(self.losses[0]), "last": float(self.losses[-1]),
                "min": float(np.min(self.losses))}

    def to_row(self) -> dict[str, Any]:
        values = self.loss_range()
        return {
            "iterations_planned": int(self.iterations_planned),
            "iterations_run": int(self.iterations_run),
            "train_seconds": float(self.train_seconds),
            "seconds_per_iteration": float(
                self.train_seconds / max(self.iterations_run, 1)),
            "final_loss": float(self.final_loss),
            "loss_first": values["first"],
            "loss_last": values["last"],
            "loss_min": values["min"],
            "n_quadrature_total": float(self.n_quadrature_total),
            "diverged": bool(self.diverged),
            "exchange_flips": int(self.exchange_flips),
            "grad_norm_mean": float(np.mean(self.grad_norms)) if self.grad_norms else float("nan"),
            "grad_norm_max": float(np.max(self.grad_norms)) if self.grad_norms else float("nan"),
            "host_syncs": int(self.host_syncs),
            "sync_every": int(self.sync_every),
            "sync_free_loss": bool(self.sync_free_loss),
            "device": str(self.device),
            "dtype": str(self.dtype),
            **self.parameter_counts,
        }


def train_resident(
    init_scene: ContinuousScene,
    residency: ResidentBatch,
    cfg: FollowupConfig,
    renderer: ConsistentContinuousRenderer,
    policy: DevicePolicy,
    *,
    shape: tuple[int, int] | None = None,
) -> TrainRun:
    """Device-aware mirror of :func:`eggs_proto.training_regimes.train_followup`."""
    device = policy.torch_device
    dtype = policy.torch_dtype()
    # XPU (Alchemist) has no FP64 aspect, so the bookkeeping buffers use the
    # policy dtype there; CPU/CUDA keep float64 buffers (bit-identical behaviour).
    buf_dtype = torch.float64 if policy.device in FLOAT64_NATIVE_DEVICES else policy.torch_dtype()
    image_shape = shape if shape is not None else residency.shape
    model = FollowupModel(init_scene, cfg.method, cfg.appearance, cfg, dtype=dtype)
    model = move_model_to_device(model, policy)
    opt = torch.optim.Adam(
        [
            {"params": [model.center, model.normal], "lr": cfg.lr_center},
            {"params": [model.log_scale_u, model.log_scale_v], "lr": cfg.lr_scale},
            {"params": [model.raw_omega], "lr": cfg.lr_omega},
            {"params": [model.appearance], "lr": cfg.lr_appearance},
        ]
        + ([{"params": [model.raw_h], "lr": cfg.lr_thickness}]
           if model.thickness_mode == "learnable" else [])
    )
    targets = residency.targets
    batch = residency.rays
    iterations = int(cfg.iterations)
    run = TrainRun(
        iterations_planned=iterations, parameter_counts=model.parameter_counts(),
        sync_every=int(policy.sync_every), device=policy.device, dtype=policy.dtype,
    )

    # device-side accumulators: written by kernels, read back once per window
    loss_buf = torch.full((iterations,), float("nan"), dtype=buf_dtype, device=device)
    grad_buf = torch.full((iterations,), float("nan"), dtype=buf_dtype, device=device)
    quad_buf = torch.zeros((iterations,), dtype=buf_dtype, device=device)
    h_buf = torch.full((iterations, 5), float("nan"), dtype=buf_dtype, device=device)
    part_buf = {name: torch.full((iterations,), float("nan"), dtype=buf_dtype, device=device)
                for name in PART_NAMES}
    ok_loss = torch.zeros((iterations,), dtype=torch.bool, device=device)
    ok_params = torch.zeros((iterations,), dtype=torch.bool, device=device)

    start = time.perf_counter()
    window_start = 0
    window_snapshots: list[dict[str, torch.Tensor]] = []
    reached = 0

    def flush(until: int) -> tuple[list[float], list[dict[str, float]], list[float],
                                  list[dict[str, float]], float]:
        """One host transfer per buffer: the only synchronisation in the loop."""
        nonlocal run
        run.host_syncs += 1
        losses = loss_buf[window_start:until].detach().cpu().tolist()
        grads = grad_buf[window_start:until].detach().cpu().tolist()
        quads = quad_buf[window_start:until].detach().cpu().tolist()
        h_values = h_buf[window_start:until].detach().cpu().numpy()
        parts_host = {name: part_buf[name][window_start:until].detach().cpu().tolist()
                      for name in PART_NAMES}
        part_rows: list[dict[str, float]] = []
        for index in range(until - window_start):
            part_rows.append({name: float(parts_host[name][index]) for name in PART_NAMES})
        thickness_rows: list[dict[str, float]] = []
        for index in range(until - window_start):
            row = h_values[index]
            thickness_rows.append({
                "iteration": int(window_start + index + 1),
                "h_mean": float(row[0]), "h_median": float(row[1]),
                "h_log_std": float(row[2]), "h_floor_fraction": float(row[3]),
                "h_cap_fraction": float(row[4]),
            })
        return losses, part_rows, grads, thickness_rows, float(np.sum(quads))

    for it in range(iterations):
        window_snapshots.append(_snapshot(model))
        opt.zero_grad(set_to_none=True)
        st = model.tensors()
        # constant appearance: the renderer reads st.color (see the Phase 39 fix)
        colors = None if cfg.appearance == "constant" else model.color_matrix(batch.direction)
        out = renderer.render_batch(st, batch, cfg.train_mode, color_matrix=colors)
        images = to_images_resident(out, residency)
        pred_depth = images["depth_center"] if cfg.depth_field == "center" else images["depth_emission"]
        gt_depth = targets["depth_center"] if cfg.depth_field == "center" else targets["depth_emission"]
        view_colors = None
        if cfg.loss.w_view_consistency > 0.0:
            view_colors = model.color_matrix(_probe_directions(batch.direction))
        loss, parts = composite_loss_tensors(
            cfg.loss,
            pred_color=images["color"], gt_color=targets["color"],
            pred_depth=pred_depth, gt_depth=gt_depth, depth_mask=targets["mask_depth"],
            pred_normal=images["normal"], gt_normal=targets["normal"],
            normal_mask=targets["mask_normal"], thickness=st.thickness,
            colors_per_view=view_colors,
        )
        loss_buf[it] = loss.detach()
        for name, term in parts.items():
            part_buf[name][it] = term
        ok_loss[it] = torch.isfinite(loss)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        grad_buf[it] = grad_norm.detach()
        opt.step()
        quad_buf[it] = out.n_quadrature.detach().sum()
        with torch.no_grad():
            h_now = model.thickness_values().detach()
            h_buf[it, 0] = h_now.mean()
            h_buf[it, 1] = _numpy_median(h_now)
            h_buf[it, 2] = torch.std(torch.log(torch.clamp(h_now, min=1e-30)), unbiased=False)
            h_buf[it, 3] = (h_now <= 1.5 * cfg.h_min).to(buf_dtype).mean()
            h_buf[it, 4] = (h_now >= 0.9 * cfg.h_max).to(buf_dtype).mean()
            ok_params[it] = torch.stack([
                torch.isfinite(parameter).all().reshape(())
                for parameter in model.parameters()
            ]).all()
        reached = it + 1

        if model.thickness_mode == "discrete" and (it + 1) % max(int(cfg.exchange_every), 1) == 0:
            model.raw_h.requires_grad_(True)
            model.raw_h.grad = None
            st2 = model.tensors()
            colors2 = None if cfg.appearance == "constant" else model.color_matrix(batch.direction)
            out2 = renderer.render_batch(st2, batch, cfg.train_mode, color_matrix=colors2)
            images2 = to_images_resident(out2, residency)
            depth2 = images2["depth_center"] if cfg.depth_field == "center" \
                else images2["depth_emission"]
            gt2 = targets["depth_center"] if cfg.depth_field == "center" else targets["depth_emission"]
            probe_loss, _probe_parts = composite_loss_tensors(
                cfg.loss, pred_color=images2["color"], gt_color=targets["color"],
                pred_depth=depth2, gt_depth=gt2, depth_mask=targets["mask_depth"],
                pred_normal=images2["normal"], gt_normal=targets["normal"],
                normal_mask=targets["mask_normal"], thickness=st2.thickness,
            )
            if torch.isfinite(probe_loss):
                probe_loss.backward()
                # device-safe mirror of FollowupModel.exchange_types (the reference
                # method calls .numpy() on a possibly-CUDA tensor)
                run.exchange_flips += exchange_types_device(model, patience=cfg.exchange_patience)
            model.raw_h.grad = None
            model.raw_h.requires_grad_(False)

        window_end = reached
        if reached % run.sync_every == 0 or reached == iterations:
            bad_loss = not bool(ok_loss[window_start:reached].all())
            bad_params = not bool(ok_params[window_start:reached].all())
            if bad_loss or bad_params:
                flags_host = (ok_loss[window_start:reached] & ok_params[window_start:reached]) \
                    .detach().cpu().tolist()
                first_bad = window_start
                for offset, good in enumerate(flags_host):
                    if not good:
                        first_bad = window_start + offset
                        break
                run.diverged = True
                _restore(model, window_snapshots[first_bad - window_start])
                reached = first_bad
                if first_bad > window_start:
                    _append(run, flush(reached))
                window_snapshots = []
                window_start = reached
                break
            _append(run, flush(window_end))
            window_snapshots = []
            window_start = window_end

    run.iterations_run = int(reached)
    run.train_seconds = float(time.perf_counter() - start)
    run.model = model
    run.final_loss = float(run.losses[-1]) if run.losses else float("nan")
    return run


def exchange_rule_equivalence(scene: ContinuousScene, cfg: FollowupConfig, *,
                              patience: int = 2, steps: int = 3) -> dict[str, Any]:
    """A/B the device exchange rule against ``FollowupModel.exchange_types``.

    The Phase 40 grid uses HardTypeExchange on 60 cells, so the discrete type bit
    has to flip identically on CPU and CUDA.  The training run itself usually
    produces zero flips (the sign of the raw-thickness gradient rarely agrees for
    ``patience`` iterations this early), which would make a plain "flips match"
    comparison vacuous.  This check therefore builds two identical discrete models
    and feeds them a crafted gradient whose sign alternates with the primitive
    index, so the rule is forced: step 1 only counts the agreement, step 2 flips
    every primitive, step 3 must not flip (the bits are now inverted, so the same
    sign no longer asks for a flip).  Both the flip counts and the resulting
    ``_h_fixed`` values are compared.
    """
    reference = FollowupModel(scene, "HardTypeExchange", cfg.appearance, cfg)
    candidate = FollowupModel(scene, "HardTypeExchange", cfg.appearance, cfg)
    n = int(reference.center.shape[0])
    index = np.arange(n, dtype=np.int64)
    h_pattern = np.where(index % 2 == 0, H_VOLUME, H_SURFACE).astype(np.float64)
    for model in (reference, candidate):
        model._h_fixed = torch.as_tensor(h_pattern, dtype=model.dtype)
    sign_pattern = np.where(index % 2 == 0, 1.0, -1.0)     # volume+positive, surface+negative
    reference_flips: list[int] = []
    candidate_flips: list[int] = []
    for _step in range(int(steps)):
        grad = torch.as_tensor(sign_pattern, dtype=reference.dtype)
        reference.raw_h.requires_grad_(True)
        reference.raw_h.grad = grad.clone()
        reference_flips.append(int(reference.exchange_types(patience=patience)))
        candidate.raw_h.requires_grad_(True)
        candidate.raw_h.grad = grad.clone()
        candidate_flips.append(int(exchange_types_device(candidate, patience=patience)))
    reference_h = reference._h_fixed.detach().cpu().numpy()
    candidate_h = candidate._h_fixed.detach().cpu().numpy()
    return {
        "n_primitives": n,
        "patience": int(patience),
        "steps": int(steps),
        "reference_flips": reference_flips,
        "candidate_flips": candidate_flips,
        "flips_match": bool(reference_flips == candidate_flips),
        "h_values_match": bool(np.array_equal(reference_h, candidate_h)),
        "max_h_diff": float(np.max(np.abs(reference_h - candidate_h))) if n else 0.0,
        "pass": bool(reference_flips == candidate_flips
                     and np.array_equal(reference_h, candidate_h)),
    }


def _append(run: TrainRun, values: tuple[list[float], list[dict[str, float]], list[float],
                                         list[dict[str, float]], float]) -> None:
    losses, part_rows, grads, thickness_rows, quadrature = values
    run.losses.extend(losses)
    run.loss_parts.extend(part_rows)
    run.grad_norms.extend(grads)
    run.thickness_trajectory.extend(thickness_rows)
    run.n_quadrature_total += float(quadrature)


__all__ = [
    "DEVICE_CHOICES", "DTYPE_CHOICES", "DevicePolicy", "policy_from_config",
    "prepare_environment", "configure_determinism", "deterministic_probe", "device_report",
    "assert_torch_cuda_compat", "RECOMMENDED_TORCH_CUDA", "REQUIRED_CAPABILITY_MAJOR",
    "reset_memory_peaks", "peak_memory_mb",
    "ResidentBatch", "build_resident_batch", "to_images_resident", "composite_loss_tensors",
    "PART_NAMES", "MODEL_TENSOR_NAMES", "move_model_to_device", "to_host_model",
    "TrainRun", "train_resident", "exchange_types_device", "exchange_rule_equivalence",
]
