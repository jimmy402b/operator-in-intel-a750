"""Single device abstraction for the CPU / Intel XPU / CUDA port.

Rationale (experiment manual ``docs/intel_a750_xpu_operator_porting_experiment_manual.md``
sections 2.3 and 4.1): device selection must live in *one* place.  Modules must not
hard-code ``.cuda()`` or ``"xpu"``; they ask a :class:`DeviceBackend` for the
device handle and move tensors through it.  That way the same code path runs on

* ``cpu``  -- the float64 numerical oracle (and the reference implementation),
* ``xpu``  -- Intel Arc A750 through ``torch.xpu`` (PyTorch XPU build),
* ``cuda`` -- interface only; no CUDA device is required by this round's phase
  plan.  It is implemented and exercised on CPU hosts by *refusing* to resolve
  when ``torch.cuda`` is unavailable, which is the documented placeholder
  behaviour.

Hard rules encoded here
-----------------------
* ``synchronize()`` dispatches to ``torch.xpu.synchronize()`` for XPU and
  ``torch.cuda.synchronize()`` for CUDA.  **Never** call ``torch.cuda.synchronize``
  on an XPU backend -- the two APIs are separate and the CUDA one would either
  raise or (worse) time nothing while the XPU queue keeps running.
* No silent CPU fallback: :meth:`DeviceBackend.create` raises
  :class:`BackendUnavailableError` when the requested backend is not usable.
  Callers that *deliberately* fall back (only the audit / probe tools may) have to
  go through :func:`device_backend_optional`, which records the fallback in a
  :class:`FallbackLog` so it can never be silent.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

import torch

BACKEND_CHOICES: tuple[str, ...] = ("cpu", "xpu", "cuda")

DTYPE_NAMES: dict[str, torch.dtype] = {
    "float64": torch.float64,
    "double": torch.float64,
    "float32": torch.float32,
    "float": torch.float32,
    "float16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
}


def dtype_from_name(name: str | torch.dtype) -> torch.dtype:
    """Resolve ``"float32"`` / ``torch.float32`` to a ``torch.dtype``."""
    if isinstance(name, torch.dtype):
        return name
    key = str(name).lower().replace("torch.", "")
    if key not in DTYPE_NAMES:
        raise ValueError(f"unsupported dtype {name!r}; expected one of {sorted(DTYPE_NAMES)}")
    return DTYPE_NAMES[key]


def dtype_name(dtype: torch.dtype) -> str:
    """Short, JSON-friendly name of a ``torch.dtype``."""
    return str(dtype).replace("torch.", "")


class BackendUnavailableError(RuntimeError):
    """Raised when a backend is requested that this build/machine cannot serve."""


# --------------------------------------------------------------------------- #
# fallback log (shared with xpu_compat)
# --------------------------------------------------------------------------- #
@dataclass
class FallbackEntry:
    when: str
    requested: str
    taken: str
    reason: str
    ok: bool = True

    def to_row(self) -> dict[str, Any]:
        return {
            "when": self.when,
            "requested": self.requested,
            "taken": self.taken,
            "reason": self.reason,
            "ok": bool(self.ok),
        }


class FallbackLog:
    """Append-only record of every place where XPU work was replaced by CPU work.

    The experiment manual forbids *silent* fallback (section 5 of the execution
    prompt: "fallback 到 CPU 时必须写日志和报告").  Every experiment writes
    ``fallback_log.json`` from this object, and the report quotes it verbatim.
    """

    def __init__(self, path: str | None = None) -> None:
        self._entries: list[FallbackEntry] = []
        self.path = path

    def record(self, when: str, requested: str, taken: str, reason: str, ok: bool = True) -> FallbackEntry:
        entry = FallbackEntry(when=str(when), requested=str(requested), taken=str(taken),
                              reason=str(reason), ok=bool(ok))
        self._entries.append(entry)
        return entry

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    @property
    def entries(self) -> list[FallbackEntry]:
        return list(self._entries)

    def empty(self) -> bool:
        return not self._entries

    def to_rows(self) -> list[dict[str, Any]]:
        return [entry.to_row() for entry in self._entries]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "n_fallbacks": len(self._entries),
            "fallbacks": self.to_rows(),
            "explicit_cpu_fallbacks": sum(1 for e in self._entries if e.requested != "cpu"),
        }

    def write(self, path: str, header: dict[str, Any] | None = None) -> str:
        payload = dict(header or {})
        payload.update(self.to_json_dict())
        payload["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        return path

    def reset(self) -> None:
        self._entries.clear()


# --------------------------------------------------------------------------- #
# device backend
# --------------------------------------------------------------------------- #
@dataclass
class DeviceBackend:
    """A resolved ``(name, dtype, device_index)`` execution target.

    ``name`` is one of ``cpu`` / ``xpu`` / ``cuda``; ``device`` is the
    ``torch.device`` handle every tensor must be created on.
    """

    name: str
    dtype: torch.dtype = torch.float32
    device_index: int = 0
    fallbacks: FallbackLog = field(default_factory=FallbackLog, repr=False)

    # ---- construction --------------------------------------------------
    def __post_init__(self) -> None:
        self.name = str(self.name).lower()
        if self.name not in BACKEND_CHOICES:
            raise ValueError(f"backend must be one of {BACKEND_CHOICES}, got {self.name!r}")
        self.dtype = dtype_from_name(self.dtype)
        self.device_index = int(self.device_index)
        if not isinstance(self.fallbacks, FallbackLog):
            raise TypeError("fallbacks must be a FallbackLog")

    @classmethod
    def create(
        cls,
        name: str,
        dtype: torch.dtype | str = "float32",
        device_index: int = 0,
        *,
        fallbacks: FallbackLog | None = None,
    ) -> "DeviceBackend":
        """Resolve a backend or raise; never returns a silent CPU substitute."""
        backend = cls(name=name, dtype=dtype_from_name(dtype), device_index=int(device_index),
                      fallbacks=fallbacks or FallbackLog())
        backend.require()
        return backend

    @classmethod
    def cpu(cls, dtype: torch.dtype | str = "float64", *,
            fallbacks: FallbackLog | None = None) -> "DeviceBackend":
        return cls.create("cpu", dtype, 0, fallbacks=fallbacks)

    @classmethod
    def xpu(cls, dtype: torch.dtype | str = "float32", device_index: int = 0, *,
            fallbacks: FallbackLog | None = None) -> "DeviceBackend":
        return cls.create("xpu", dtype, device_index, fallbacks=fallbacks)

    # ---- availability --------------------------------------------------
    @staticmethod
    def backend_is_available(name: str) -> bool:
        key = str(name).lower()
        if key == "cpu":
            return True
        if key == "xpu":
            return bool(getattr(torch, "xpu", None) is not None and torch.xpu.is_available())
        if key == "cuda":
            return bool(torch.cuda.is_available())
        return False

    @staticmethod
    def availability_report() -> dict[str, Any]:
        """Availability of every backend in this interpreter (never raises)."""
        report: dict[str, Any] = {}
        for name in BACKEND_CHOICES:
            try:
                ok = DeviceBackend.backend_is_available(name)
            except Exception as exc:  # pragma: no cover - defensive
                report[name] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
                continue
            entry: dict[str, Any] = {"available": ok}
            if name == "xpu" and ok:
                entry.update({
                    "device_count": _safe(lambda: int(torch.xpu.device_count())),
                    "current_device": _safe(lambda: int(torch.xpu.current_device())),
                    "device_name": _safe(lambda: str(torch.xpu.get_device_name(0))),
                })
            if name == "cuda" and ok:
                entry.update({
                    "device_count": int(torch.cuda.device_count()),
                    "device_name": str(torch.cuda.get_device_name(0)),
                })
            report[name] = entry
        report["torch_version"] = torch.__version__
        report["torch_xpu_attached"] = bool(getattr(torch, "xpu", None) is not None)
        return report

    def is_available(self) -> bool:
        return self.backend_is_available(self.name)

    def require(self) -> "DeviceBackend":
        """Raise a diagnostic error when this backend cannot run."""
        if not self.is_available():
            detail = {
                "xpu": (
                    "torch.xpu.is_available() is False. This interpreter is "
                    f"torch {torch.__version__}; the XPU build "
                    "(torch==<ver>+xpu from https://download.pytorch.org/whl/xpu) "
                    "and an Intel GPU driver (>= the one shipped with the XPU "
                    "wheel) are both required. Run "
                    "`python -m experiments.exp43_device_audit --config configs/exp43.yaml` "
                    "for the full installation diagnosis."
                ),
                "cuda": (
                    "torch.cuda.is_available() is False; this round keeps CUDA as an "
                    "interface placeholder only for this round (CUDA is a separate stage)."
                ),
                "cpu": "CPU backend should always be available.",
            }.get(self.name, "")
            raise BackendUnavailableError(f"backend {self.name!r} is not available. {detail}")
        return self

    # ---- handles -------------------------------------------------------
    @property
    def device(self) -> torch.device:
        if self.name == "cpu":
            return torch.device("cpu")
        return torch.device(self.name, self.device_index)

    def torch_device(self) -> torch.device:
        return self.device

    def torch_dtype(self) -> torch.dtype:
        return self.dtype

    def dtype_str(self) -> str:
        return dtype_name(self.dtype)

    def supports_dtype(self, dtype: torch.dtype | str) -> bool:
        """Device-level dtype support (``float64`` on Alchemist is *not* native)."""
        target = dtype_from_name(dtype)
        if self.name == "cpu":
            return True
        if self.name == "xpu":
            props = self.properties()
            if target == torch.float64:
                return bool(props.get("has_fp64", True))
            if target == torch.float16:
                return bool(props.get("has_fp16", True))
            if target == torch.bfloat16:
                return bool(props.get("has_bf16", True))
            return True
        if self.name == "cuda":
            major = int(getattr(torch.cuda.get_device_properties(self.device_index), "major", 0))
            if target == torch.bfloat16:
                return major >= 8
            return True
        return False

    # ---- synchronisation / timing --------------------------------------
    def synchronize(self) -> None:
        """Block until all queued work on this backend has completed."""
        if self.name == "cpu":
            return
        if self.name == "xpu":
            torch.xpu.synchronize(self.device_index)
            return
        if self.name == "cuda":
            torch.cuda.synchronize(self.device_index)
            return
        raise BackendUnavailableError(f"cannot synchronize unknown backend {self.name!r}")

    def record_time(self) -> float:
        """``time.perf_counter()`` bounds every timed region; sync is explicit."""
        return time.perf_counter()

    # ---- memory --------------------------------------------------------
    def memory_allocated(self) -> int:
        if self.name == "xpu":
            return int(torch.xpu.memory_allocated(self.device_index))
        if self.name == "cuda":
            return int(torch.cuda.memory_allocated(self.device_index))
        return 0

    def max_memory_allocated(self) -> int:
        if self.name == "xpu":
            return int(torch.xpu.max_memory_allocated(self.device_index))
        if self.name == "cuda":
            return int(torch.cuda.max_memory_allocated(self.device_index))
        return 0

    def memory_reserved(self) -> int:
        if self.name == "xpu":
            return int(torch.xpu.memory_reserved(self.device_index))
        if self.name == "cuda":
            return int(torch.cuda.memory_reserved(self.device_index))
        return 0

    def reset_peak_memory_stats(self) -> None:
        if self.name == "xpu":
            torch.xpu.reset_peak_memory_stats(self.device_index)
        elif self.name == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device_index)

    def empty_cache(self) -> None:
        if self.name == "xpu":
            torch.xpu.empty_cache()
        elif self.name == "cuda":
            torch.cuda.empty_cache()

    def memory_stats(self) -> dict[str, Any]:
        """Snapshot for result JSON: allocated/peak/reserved plus process RSS."""
        import os

        stats: dict[str, Any] = {
            "backend": self.name,
            "allocated_mb": self.memory_allocated() / 2**20,
            "max_allocated_mb": self.max_memory_allocated() / 2**20,
            "reserved_mb": self.memory_reserved() / 2**20,
        }
        stats["process_rss_mb"] = _process_rss_mb()
        props = self.properties()
        if props:
            stats["device_total_memory_mb"] = props.get("total_memory", 0) / 2**20
        return stats

    def properties(self) -> dict[str, Any]:
        """Flattened device properties (empty dict for CPU)."""
        if self.name == "xpu":
            return _xpu_properties(self.device_index)
        if self.name == "cuda":
            props = torch.cuda.get_device_properties(self.device_index)
            return {
                "name": props.name,
                "total_memory": int(props.total_memory),
                "major": int(props.major),
                "minor": int(props.minor),
            }
        return {"name": "cpu", "total_memory": 0}

    # ---- tensor helpers ------------------------------------------------
    def to_device(self, value: Any) -> Any:
        """Move a tensor (or a nested container of tensors) to this backend."""
        return move_to_backend(value, self, dtype=self.dtype, cast=False)

    def cast(self, value: Any) -> Any:
        """Move *and* cast tensors to this backend dtype."""
        return move_to_backend(value, self, dtype=self.dtype, cast=True)

    def tensor(self, data: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.as_tensor(data, dtype=dtype or self.dtype, device=self.device)

    def zeros(self, *size: int, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.zeros(*size, dtype=dtype or self.dtype, device=self.device)

    def randn(self, *size: int, dtype: torch.dtype | None = None,
              seed: int | None = None) -> torch.Tensor:
        if seed is not None:
            torch.manual_seed(int(seed))
        return torch.randn(*size, dtype=dtype or self.dtype, device=self.device)

    # ---- reporting -----------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "device": str(self.device),
            "device_index": self.device_index,
            "dtype": self.dtype_str(),
            "available": self.is_available(),
            "properties": self.properties(),
        }

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"<DeviceBackend {self.name}:{self.device_index} {self.dtype_str()}>"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _safe(fn) -> Any:
    try:
        return fn()
    except Exception as exc:  # pragma: no cover - defensive
        return f"{type(exc).__name__}: {exc}"


def _xpu_properties(index: int) -> dict[str, Any]:
    """Flatten ``torch.xpu.get_device_properties`` into plain JSON-able values."""
    try:
        props = torch.xpu.get_device_properties(index)
    except Exception as exc:  # pragma: no cover - defensive
        return {"error": f"{type(exc).__name__}: {exc}"}
    out: dict[str, Any] = {}
    raw = props if isinstance(props, dict) else None
    if raw is not None:
        for key, value in raw.items():
            out[key] = value if isinstance(value, (int, float, str, bool)) else str(value)
        return out
    for name in dir(props):
        if name.startswith("_"):
            continue
        try:
            value = getattr(props, name)
        except Exception:
            continue
        if callable(value):
            continue
        if isinstance(value, (int, float, str, bool)):
            out[name] = value
        elif isinstance(value, (tuple, list, set)):
            if all(isinstance(item, (int, float, str, bool)) for item in value):
                out[name] = list(value) if not isinstance(value, set) else sorted(value)
        elif value is None:
            out[name] = None
        else:
            out[name] = str(value)
    return out


def _process_rss_mb() -> float | None:
    """Process RSS in MB (Windows working set / POSIX maxrss)."""
    try:
        import psutil  # type: ignore

        return float(psutil.Process().memory_info().rss) / 2**20
    except Exception:
        pass
    try:
        if hasattr(__import__("resource"), "getrusage"):  # POSIX only
            import resource

            return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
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
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        ):
            return float(counters.WorkingSetSize) / 2**20
    except Exception:  # pragma: no cover - platform dependent
        return None
    return None


def move_to_backend(value: Any, backend: DeviceBackend, *, dtype: torch.dtype | str | None = None,
                    cast: bool = True) -> Any:
    """Recursively move tensors inside dict/list/tuple containers to ``backend``."""
    target_dtype = dtype_from_name(dtype) if dtype is not None else backend.dtype
    if isinstance(value, torch.Tensor):
        out = value.to(device=backend.device)
        if cast and (out.dtype.is_floating_point or out.dtype.is_complex):
            if out.dtype != target_dtype:
                out = out.to(dtype=target_dtype)
        return out
    if isinstance(value, dict):
        return {key: move_to_backend(item, backend, dtype=target_dtype, cast=cast)
                for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_backend(item, backend, dtype=target_dtype, cast=cast) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_backend(item, backend, dtype=target_dtype, cast=cast) for item in value)
    return value


def device_backend_optional(
    name: str,
    dtype: torch.dtype | str = "float32",
    device_index: int = 0,
    *,
    fallbacks: FallbackLog,
    when: str,
    fallback: str = "cpu",
    fallback_dtype: torch.dtype | str = "float64",
    require_explicit_record: bool = True,
) -> DeviceBackend:
    """Resolve ``name``, and on failure record *and* switch to ``fallback``.

    Only audit / degradation-tolerant tools may use this; the experiments that
    must prove XPU execution (:mod:`experiments.exp44` ... :mod:`exp49`) call
    :meth:`DeviceBackend.create` so a missing backend is a hard error rather
    than a silently CPU-measured "GPU" result.
    """
    try:
        return DeviceBackend.create(name, dtype, device_index, fallbacks=fallbacks)
    except BackendUnavailableError as exc:
        if not require_explicit_record:
            raise
        fallbacks.record(when=when, requested=str(name), taken=str(fallback),
                         reason=str(exc), ok=False)
        return DeviceBackend.create(fallback, fallback_dtype, 0, fallbacks=fallbacks)


def backend_matrix() -> list[dict[str, Any]]:
    """``(cpu float64, cpu float32, xpu float32, cuda float32)`` availability rows."""
    rows: list[dict[str, Any]] = []
    for name, dtype in (("cpu", "float64"), ("cpu", "float32"), ("xpu", "float32"), ("cuda", "float32")):
        rows.append({
            "backend": name,
            "dtype": dtype,
            "available": DeviceBackend.backend_is_available(name),
        })
    return rows


def iter_backends(names: Iterable[str] = BACKEND_CHOICES) -> list[DeviceBackend]:
    """Every *available* backend at float32 (CPU is additionally given float64)."""
    out: list[DeviceBackend] = []
    for name in names:
        if DeviceBackend.backend_is_available(name):
            out.append(DeviceBackend.create(name, "float32"))
    out.append(DeviceBackend.create("cpu", "float64"))
    return out
