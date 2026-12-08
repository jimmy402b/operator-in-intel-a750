"""Intel XPU capability detection (manual section 4.2).

Everything an operator-porting decision needs to know about the ``torch.xpu``
side of the interpreter is collected here *before* any migration code runs:

* ``torch.xpu.is_available()`` and the device identity (name, count, driver
  version, memory) -- Alchemist (Arc A750) has **no native FP64** hardware, so
  ``float64`` support is reported explicitly instead of assumed;
* dtype support (float32 / float64 / float16 / bfloat16) both "can this device
  run it" and "does the PyTorch build expose it";
* autograd support with a real ``x*x`` backward on the device;
* one row per operator the continuous surface-volume renderer actually calls
  (``sort``/``argsort``/``topk``/``gather``/``scatter``/``cumprod``/``cumsum``/
  ``exp``/``expm1``/``erf``/``matmul``/``einsum``/``clamp``/...).  Each row
  records ``supported``/``error``/``fallback`` so a missing kernel is a
  *recorded* CPU fallback, never a silent one;
* ``torch.compile`` availability (the XPU build ships ``triton-xpu``);
* oneAPI / DPC++ availability for the optional SYCL stage (``icpx -fsycl``).

The probe table is what ``experiments/exp43_device_audit`` writes to
``results/xpu/audit/operator_matrix.csv`` and what ``exp44``..``exp50`` re-use
to decide whether a token is allowed to run on XPU at all.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from .device_backend import (
    DeviceBackend,
    FallbackLog,
    _xpu_properties,
    dtype_from_name,
    dtype_name,
)

# --------------------------------------------------------------------------- #
# operator catalogue
# --------------------------------------------------------------------------- #
#: Each entry is ``(name, description, callable)``.  The callables only touch a
#: 1-D/2-D float tensor of the requested dtype and must return a tensor or
#: python float on the *device* the tensor lives on -- no numpy round trip.
OperatorProbe = tuple[str, str, Callable[[torch.Tensor], Any]]


def _probe_unary(fn: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
    return lambda x: fn(x).sum()


def _operator_catalogue() -> list[OperatorProbe]:
    """Operators required by :mod:`eggs_proto.continuous_renderer` etc al."""
    ops: list[OperatorProbe] = [
        # --- array plumbing the renderer relies on ---
        ("sub", "broadcast subtraction (ray origin - centre)", _probe_unary(lambda x: x - 1.0)),
        ("mul", "elementwise multiply", _probe_unary(lambda x: x * 2.0)),
        ("pow", "elementwise square", _probe_unary(lambda x: x**2)),
        ("sqrt", "sqrt (beta = 1/sqrt(q2))", _probe_unary(torch.sqrt)),
        ("rsqrt", "reciprocal sqrt", _probe_unary(torch.rsqrt)),
        ("exp", "exp (footprint / density)", _probe_unary(torch.exp)),
        ("expm1", "expm1 (alpha = -expm1(-tau))", _probe_unary(torch.expm1)),
        ("log", "log (logarithmic parameterisations)", _probe_unary(torch.log)),
        ("erf", "erf (analytic panel optical depth)", _probe_unary(torch.erf)),
        ("clamp", "clamp min/max (stability clamps)", lambda x: torch.clamp(x, min=-1.0, max=1.0).sum()),
        ("where", "where (masked panel / validity terms)",
         lambda x: torch.where(x > 0.0, x, torch.zeros_like(x)).sum()),
        ("maximum", "maximum (interval clipping)", lambda x: torch.maximum(x, torch.zeros_like(x)).sum()),
        ("minimum", "minimum (interval clipping)", lambda x: torch.minimum(x, torch.ones_like(x)).sum()),
        ("abs", "abs (|b_n| cos angle)", _probe_unary(torch.abs)),
        ("isfinite", "isfinite (NaN/Inf accounting)", lambda x: torch.isfinite(x).sum()),
        ("isnan", "isnan (NaN counting)", lambda x: torch.isnan(x).sum()),
        # --- reductions / scans ---
        ("sum", "sum reduction over dim", lambda x: x.sum()),
        ("cumsum", "cumsum over panels (transmittance prefix)", lambda x: x.cumsum(dim=-1).sum()),
        ("cumprod", "cumprod over sorted primitives (fast path T)", lambda x: x.cumprod(dim=-1).sum()),
        ("mean", "mean", lambda x: x.mean()),
        # --- sorting / gathering (order-sensitive compositing) ---
        ("sort", "sort along a dim (panel breakpoints)", lambda x: torch.sort(x, dim=-1).values.sum()),
        ("argsort", "argsort (depth order in fast path)", lambda x: torch.argsort(x, dim=-1).sum()),
        ("topk", "topk (max_active primitive selection)", lambda x: torch.topk(x, k=2, dim=-1).values.sum()),
        ("gather", "gather (sort/gather compositing)",
         lambda x: torch.gather(x, 1, torch.argsort(x, dim=1)).sum()),
        ("scatter", "scatter (per-primitive weight accumulation)",
         lambda x: torch.zeros_like(x).scatter(1, torch.argsort(x, dim=1), x).sum()),
        ("index_select", "index_select", lambda x: torch.index_select(x, 1, torch.arange(x.shape[1], device=x.device)).sum()),
        ("cat", "cat (chunk concatenation)", lambda x: torch.cat([x, x], dim=0).sum()),
        ("stack", "stack (panel breakpoints)", lambda x: torch.stack([x, x], dim=0).sum()),
        ("repeat_interleave", "repeat_interleave (ray/prim tiling)", lambda x: x.repeat_interleave(2, dim=-1).sum()),
        # --- linear algebra / tensor contraction ---
        ("matmul", "matmul (2-D)", lambda x: x @ x.transpose(0, 1) if x.shape[0] == x.shape[1]
         else (x[:, :1] @ x[:, :1].transpose(0, 1))),
        ("einsum", "einsum (rn/rni->ri contractions)", lambda x: torch.einsum("rni,ni->ri", x.unsqueeze(1), x[:1]).sum()),
        ("norm", "linalg.norm (normal renormalisation)", lambda x: torch.linalg.norm(x, dim=-1).sum()),
        # --- src/eggs_proto specific ---
        ("empty_like", "empty_like", lambda x: torch.empty_like(x)),
        ("zeros_like", "zeros_like", lambda x: torch.zeros_like(x).sum()),
        ("full_like", "full_like (BIG sentinel)", lambda x: torch.full_like(x, 1e9).sum()),
        ("ones_like", "ones_like", lambda x: torch.ones_like(x).sum()),
        ("detach", "detach (no_grad paths)", lambda x: x.detach().sum()),
        ("to_dtype", "dtype conversion float32<->float64", lambda x: x.to(torch.float64).to(torch.float32).sum()),
        ("to_device", "host->device copy (round trip)", lambda x: x.cpu().to(x.device).sum()),
    ]
    return ops


OPERATOR_CATALOGUE: list[OperatorProbe] = _operator_catalogue()


# --------------------------------------------------------------------------- #
# compat probe
# --------------------------------------------------------------------------- #
@dataclass
class XpuCompat:
    """XPU capability and fallback state for one process."""

    enabled: bool = True          # False -> everything is recorded as a CPU fallback
    fallbacks: FallbackLog = field(default_factory=FallbackLog, repr=False)
    _rows: list[dict[str, Any]] = field(default_factory=list, repr=False)

    # ---- top level ------------------------------------------------------
    @property
    def xpu_module(self) -> Any:
        return getattr(torch, "xpu", None)

    def is_available(self) -> bool:
        if not self.enabled:
            return False
        xpu = self.xpu_module
        if xpu is None or not hasattr(xpu, "is_available"):
            return False
        try:
            return bool(xpu.is_available())
        except Exception:
            return False

    def require(self) -> None:
        """Raise the diagnostic error used by exp44..exp49 when XPU is absent."""
        if self.is_available():
            return
        report = self.environment()
        raise RuntimeError(
            "torch.xpu.is_available() is False -- the XPU stage cannot start.\n"
            f"torch: {report['torch_version']} (xpu attached: {report['torch_xpu_attached']})\n"
            f"reason: {report.get('unavailable_reason', 'unknown')}\n"
            "Fix the install first (torch <ver>+xpu wheel + Intel GPU driver), then "
            "re-run `python -m experiments.exp43_device_audit --config configs/exp43.yaml`."
        )

    def unavailable_reason(self) -> str:
        if not self.enabled:
            return "XPU disabled by configuration (--device cpu)"
        xpu = self.xpu_module
        if xpu is None:
            return "this torch build has no torch.xpu module (CPU-only wheel)"
        try:
            values = xpu.is_available()
        except Exception as exc:
            return f"torch.xpu.is_available() raised {type(exc).__name__}: {exc}"
        if not values:
            return (
                "torch.xpu.is_available() returned False: no usable Intel GPU device "
                "was found by the XPU runtime (driver missing / too old, wrong wheel, "
                "or GPU not exposed)"
            )
        return ""

    # ---- device facts ---------------------------------------------------
    def device_count(self) -> int:
        if not self.is_available():
            return 0
        return int(self.xpu_module.device_count())

    def device_name(self, index: int = 0) -> str:
        if not self.is_available():
            return ""
        try:
            return str(self.xpu_module.get_device_name(index))
        except Exception as exc:  # pragma: no cover
            return f"<error: {type(exc).__name__}: {exc}>"

    def properties(self, index: int = 0) -> dict[str, Any]:
        if not self.is_available():
            return {}
        return _xpu_properties(index)

    def driver_version(self, index: int = 0) -> str:
        """Driver version as reported by the XPU runtime (falls back to OS query)."""
        props = self.properties(index)
        for key in ("driver_version", "driverVersion"):
            value = props.get(key)
            if value:
                return str(value)
        return os_driver_version() or "unknown"

    def total_memory_bytes(self, index: int = 0) -> int:
        value = self.properties(index).get("total_memory", 0)
        try:
            return int(value)
        except Exception:
            return 0

    def has_fp64(self, index: int = 0) -> bool:
        props = self.properties(index)
        if "has_fp64" in props:
            return bool(props["has_fp64"])
        return bool(self.probe_dtype(torch.float64, index).get("supported", False))

    def current_device(self) -> int:
        if not self.is_available():
            return -1
        return int(self.xpu_module.current_device())

    # ---- dtype / autograd probes ---------------------------------------
    def probe_dtype(self, dtype: torch.dtype | str, index: int = 0) -> dict[str, Any]:
        target = dtype_from_name(dtype)
        row: dict[str, Any] = {"dtype": dtype_name(target), "supported": False, "error": "",
                               "forward": False, "backward": False}
        if not self.is_available():
            row["error"] = self.unavailable_reason()
            return row
        try:
            device = torch.device("xpu", index)
            a = torch.randn((8, 8), dtype=target, device=device)
            b = (a * a + 1.0).sum()
            torch.xpu.synchronize(index)
            row["forward"] = bool(torch.isfinite(b).item())
            x = torch.ones(4, dtype=target, device=device, requires_grad=True)
            y = (x * x).sum()
            y.backward()
            grad = x.grad
            row["backward"] = bool(grad is not None and torch.allclose(
                grad.cpu(), torch.full((4,), 2.0, dtype=target), rtol=1e-6, atol=1e-6))
            row["supported"] = row["forward"] and row["backward"]
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        return row

    def autograd_report(self) -> dict[str, Any]:
        """Autograd on XPU: forward+backward through a tiny analytic graph."""
        out: dict[str, Any] = {"supported": False, "dtype": "float32", "grad_ok": False, "error": ""}
        if not self.is_available():
            out["error"] = self.unavailable_reason()
            return out
        try:
            device = torch.device("xpu", 0)
            x = torch.tensor([1.0, 2.0, 3.0], device=device, requires_grad=True)
            y = (x.sin() ** 2 + x * 3.0).sum()
            y.backward()
            expected = (torch.sin(x.detach()) * torch.cos(x.detach()) * 2.0 + 3.0)
            out["grad_ok"] = bool(torch.allclose(x.grad, expected, atol=2e-6))
            out["supported"] = out["grad_ok"]
            out["grad_norm_error"] = float((x.grad - expected).abs().max().item())
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    def optimizer_report(self) -> dict[str, Any]:
        """Adam one step on XPU, and check the state tensors stayed on the device."""
        out: dict[str, Any] = {"supported": False, "state_on_device": False, "error": "", "dtype": "float32"}
        if not self.is_available():
            out["error"] = self.unavailable_reason()
            return out
        try:
            device = torch.device("xpu", 0)
            param = torch.nn.Parameter(torch.tensor([1.0, -2.0], device=device))
            opt = torch.optim.Adam([param], lr=1e-2)
            loss = (param**2).sum()
            loss.backward()
            opt.step()
            states = opt.state[param]
            # ``Adam`` keeps its per-parameter moment tensors (exp_avg / exp_avg_sq)
            # on the parameter's device; the step counter may legitimately be a
            # CPU scalar tensor, so it is reported but not used as the criterion.
            devices = {key: (str(value.device) if torch.is_tensor(value) else type(value).__name__)
                       for key, value in states.items()}
            out["state_devices"] = devices
            moment_tensors = [value for key, value in states.items()
                              if str(key) != "step" and torch.is_tensor(value)
                              and value.dtype.is_floating_point]
            out["state_on_device"] = bool(moment_tensors) and all(
                value.device.type == "xpu" for value in moment_tensors
            )
            out["supported"] = out["state_on_device"] and bool(torch.isfinite(param).all().item())
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    def torch_compile_report(self, *, full: bool = False) -> dict[str, Any]:
        """``torch.compile`` availability; ``full`` actually compiles a tiny graph."""
        out: dict[str, Any] = {
            "available": bool(hasattr(torch, "compile")),
            "backend": "inductor",
            "triton_installed": importlib.util.find_spec("triton") is not None,
            "full_probe": bool(full),
            "compiled": False,
            "error": "",
        }
        if not self.is_available():
            out["error"] = self.unavailable_reason()
            return out
        if not full or not out["available"]:
            return out
        try:
            device = torch.device("xpu", 0)

            def fn(x: torch.Tensor) -> torch.Tensor:
                return (x * 2.0 + 1.0).sum()

            compiled = torch.compile(fn, backend="inductor")
            value = compiled(torch.ones(64, device=device))
            out["compiled"] = bool(torch.isfinite(value).item())
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    # ---- operator matrix ------------------------------------------------
    def probe_operator(self, name: str, fn: Callable[[torch.Tensor], Any],
                       dtype: torch.dtype | str = "float32", index: int = 0) -> dict[str, Any]:
        target = dtype_from_name(dtype)
        row: dict[str, Any] = {
            "operator": name, "backend": "xpu", "dtype": dtype_name(target),
            "supported": False, "error": "", "fallback": "none",
        }
        if not self.is_available():
            row["error"] = self.unavailable_reason()
            row["fallback"] = "cpu_reference"
            return row
        try:
            device = torch.device("xpu", index)
            # A strictly positive input so that sqrt/rsqrt/log probes measure the
            # *kernel*, not the domain error of a negative randn sample.
            x = torch.rand((4, 4), dtype=target, device=device) + 0.5
            value = fn(x)
            if isinstance(value, torch.Tensor):
                torch.xpu.synchronize(index)
                if value.numel() > 1:
                    finite = bool(torch.isfinite(value).all().item())
                else:
                    finite = bool(torch.isfinite(value).item())
                row["supported"] = finite
                if not finite:
                    row["error"] = "non-finite result"
            elif isinstance(value, bool):
                row["supported"] = True
            else:
                row["supported"] = True
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["fallback"] = "cpu_reference"
        return row

    def operator_matrix(self, dtype: torch.dtype | str = "float32", index: int = 0) -> list[dict[str, Any]]:
        rows = []
        for name, description, fn in OPERATOR_CATALOGUE:
            row = self.probe_operator(name, fn, dtype=dtype, index=index)
            row["description"] = description
            rows.append(row)
        self._rows = rows
        return rows

    def unsupported_operators(self) -> list[str]:
        return [row["operator"] for row in self._rows if not row["supported"]]

    # ---- environment ----------------------------------------------------
    def environment(self) -> dict[str, Any]:
        available = self.is_available()
        props = self.properties() if available else {}
        return {
            "os": platform.platform(),
            "os_release": platform.release(),
            "machine": platform.machine(),
            "python_version": sys.version.split()[0],
            "python_executable": sys.executable,
            "torch_version": torch.__version__,
            "torch_xpu_attached": self.xpu_module is not None,
            "torch_cuda_attached": bool(getattr(torch, "cuda", None) is not None and torch.cuda.is_available()),
            "torch_compile_api": bool(hasattr(torch, "compile")),
            "triton_installed": importlib.util.find_spec("triton") is not None,
            "xpu_available": available,
            "unavailable_reason": "" if available else self.unavailable_reason(),
            "device_count": self.device_count() if available else 0,
            "device_name": self.device_name() if available else "",
            "current_device": self.current_device() if available else -1,
            "driver_version": self.driver_version() if available else "",
            "total_memory_bytes": self.total_memory_bytes() if available else 0,
            "device_properties": props,
            "collective_backends": _xpupg_availability(),
            "oneapi": oneapi_info(),
        }

    # ---- fallback helpers -----------------------------------------------
    def record_fallback(self, when: str, requested: str, taken: str, reason: str,
                        ok: bool = False) -> None:
        self.fallbacks.record(when=when, requested=requested, taken=taken, reason=reason, ok=ok)

    def write_fallbacks(self, path: str, header: dict[str, Any] | None = None) -> str:
        return self.fallbacks.write(path, header=header)


# --------------------------------------------------------------------------- #
# OS-level facts
# --------------------------------------------------------------------------- #
def os_driver_version() -> str | None:
    """Intel display driver version from the OS (Windows CIM, or ``lspci``-free)."""
    try:
        if sys.platform == "win32":
            script = (
                "Get-CimInstance Win32_VideoController | "
                "Where-Object { $_.Name -like '*Intel*' } | "
                "Select-Object -First 1 -ExpandProperty DriverVersion"
            )
            result = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                                    capture_output=True, text=True, timeout=30)
            value = (result.stdout or "").strip().splitlines()
            return value[0].strip() if value else None
    except Exception:
        return None
    return None


def os_video_controllers() -> list[dict[str, Any]]:
    """All display adapters with driver version (recorded in the audit report)."""
    try:
        script = (
            "Get-CimInstance Win32_VideoController | "
            "Select-Object Name,DriverVersion,DriverDate,AdapterRAM,PNPDeviceID | "
            "ConvertTo-Json -Compress"
        )
        result = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                                capture_output=True, text=True, timeout=40)
        raw = (result.stdout or "").strip()
        if not raw:
            return []
        data = json.loads(raw)
        if isinstance(data, dict):
            data = [data]
        return [dict(item) for item in data]
    except Exception:
        return []


def oneapi_info() -> dict[str, Any]:
    """oneAPI / DPC++ availability for the optional SYCL stage (Phase 50)."""
    info: dict[str, Any] = {
        "icpx": shutil.which("icpx"),
        "icx": shutil.which("icx"),
        "dpcpp": shutil.which("dpcpp"),
        "sycl_ls": shutil.which("sycl-ls"),
        "oneapi_root": os.environ.get("ONEAPI_ROOT"),
        "setvars": shutil.which("setvars.bat") or shutil.which("setvars.sh"),
        "icpx_version": None,
        "sycl_ls_output": None,
    }
    icpx = info["icpx"] or info["icx"] or info["dpcpp"]
    if icpx:
        try:
            result = subprocess.run([icpx, "--version"], capture_output=True, text=True, timeout=60)
            info["icpx_version"] = (result.stdout or result.stderr or "").strip()[:2000]
        except Exception as exc:  # pragma: no cover
            info["icpx_version"] = f"<error: {type(exc).__name__}: {exc}>"
    if info["sycl_ls"]:
        try:
            result = subprocess.run([info["sycl_ls"]], capture_output=True, text=True, timeout=60)
            info["sycl_ls_output"] = (result.stdout or result.stderr or "").strip()[:4000]
        except Exception as exc:  # pragma: no cover
            info["sycl_ls_output"] = f"<error: {type(exc).__name__}: {exc}>"
    info["available"] = bool(icpx)
    return info


def _xpupg_availability() -> dict[str, Any]:
    try:
        from torch.distributed import is_available as dist_available  # noqa: F401

        return {"torch_distributed": bool(dist_available())}
    except Exception:
        return {"torch_distributed": False}


# --------------------------------------------------------------------------- #
# process-wide default
# --------------------------------------------------------------------------- #
_DEFAULT: XpuCompat | None = None


def default_compat() -> XpuCompat:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = XpuCompat()
    return _DEFAULT


def reset_compat(enabled: bool = True) -> XpuCompat:
    global _DEFAULT
    _DEFAULT = XpuCompat(enabled=enabled)
    return _DEFAULT


def xpu_backend(dtype: torch.dtype | str = "float32", index: int = 0,
                compat: XpuCompat | None = None) -> DeviceBackend:
    """``DeviceBackend`` for XPU bound to ``compat``'s fallback log."""
    compat = compat or default_compat()
    return DeviceBackend.create("xpu", dtype, index, fallbacks=compat.fallbacks)


def describe_environment() -> dict[str, Any]:
    return default_compat().environment()


def utc_stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")
