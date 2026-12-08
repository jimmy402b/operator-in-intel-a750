"""Memory budget + OOM retry loop (experiment manual section 4.4).

The porting manual makes four demands of the memory layer:

1. ``MemoryBudget`` owns the three chunk knobs the renderer / DTU trainer expose
   (``ray_chunk`` / ``primitive_chunk`` / ``batch_size``);
2. every stage records its **peak memory**;
3. an OOM must *reduce* the chunks and retry, logging every attempt;
4. an OOM must never be turned into a silent skip (manual 4.4: "禁止捕获 OOM 后
   静默跳过实验").

Design
------
:class:`MemoryBudget` holds the plan and the measurements;
:func:`run_with_oom_retry` is the retry loop.  It is deliberately a plain
``fn(plan) -> result`` wrapper so it is unit-testable without a GPU: a test can
pass a callable that raises ``RuntimeError("... out of memory ...")`` for the
first N plans and assert the attempt log.

* Every attempt -- successful or not -- appends one row to ``budget.attempts``
  *before* control leaves the loop, and is echoed to the log sink (``print`` by
  default).  A reader of the JSON output therefore sees every OOM.
* An OOM is ``torch.OutOfMemoryError`` (the type the XPU/CUDA allocators raise)
  *or* any ``RuntimeError`` whose message contains "out of memory" (older
  torch builds and some XPU paths only raise the generic runtime error).
* The plan is reduced ray chunk first, then primitive chunk, then batch size;
  a plan that cannot be reduced further raises :class:`MemoryBudgetExhausted`
  with the full attempt log attached so the caller writes a *failed* row.
* Non-OOM exceptions are logged and re-raised unchanged.

Peak memory
-----------
* XPU: ``torch.xpu.max_memory_allocated`` after
  ``torch.xpu.reset_peak_memory_stats`` -- the device allocator's own peak
  (``source = "xpu_max_memory_allocated"``).
* CPU: process peak working set (``source = "process_peak_working_set"``).
  ``psutil``'s ``peak_wset`` is preferred; otherwise the Windows
  ``PROCESS_MEMORY_COUNTERS_EX`` peak field; otherwise the current RSS from
  :func:`eggs_proto.device_backend._process_rss_mb` (``source =
  "process_rss_current"``).  This is a **process-lifetime** high-water mark, so
  on CPU the value is an upper bound for the stage rather than a per-stage
  delta -- the source string and the JSON ``note`` both say so.

Chunk size proposal
-------------------
:func:`estimate_bytes` is a transparent word-count model of the panel-6 exact
path (the renderer in ``continuous_renderer``): the ray-parameter stage creates
``(R, N)`` and ``(R, N, 3)`` intermediates, the compositing stage creates
``(R, panels, nodes, active)`` intermediates, and autograd retains roughly twice
the forward working set during a training step.  It is a *planning* estimate,
not a measurement: the measured peak always comes from the allocator.
:func:`propose_chunk_sizes` turns it into a :class:`ChunkPlan` that fits a
given byte budget.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, TypeVar

import torch

from .device_backend import DeviceBackend, dtype_name, _process_rss_mb

T = TypeVar("T")

#: exception types that literally mean "allocator out of memory"
OOM_TYPES: tuple[type[BaseException], ...] = tuple(
    cls for cls in (getattr(torch, "OutOfMemoryError", None),
                    getattr(torch.cuda, "OutOfMemoryError", None))
    if isinstance(cls, type)
)

#: substrings that identify an OOM raised as a generic ``RuntimeError``
OOM_MESSAGES: tuple[str, ...] = ("out of memory", "outofmemory", "cuda oom", "xpu oom")

#: avoid silent skipping when a "number" is not finite
_NAN = float("nan")


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #
class MemoryBudgetExhausted(RuntimeError):
    """Every retry in a :func:`run_with_oom_retry` call ended in an OOM."""

    def __init__(self, record: Mapping[str, Any]) -> None:
        self.record = dict(record)
        last = self.record.get("error", "")
        super().__init__(
            f"memory budget exhausted for {self.record.get('label', '<stage>')!r} after "
            f"{len(self.record.get('attempts', []))} attempt(s); last error: {last}"
        )


def is_oom_error(exc: BaseException) -> bool:
    """True when ``exc`` is an allocator out-of-memory error (never a fallback)."""
    if OOM_TYPES and isinstance(exc, OOM_TYPES):
        return True
    text = str(exc).lower()
    return any(message in text for message in OOM_MESSAGES)


# --------------------------------------------------------------------------- #
# chunk plan
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChunkPlan:
    """The knobs an OOM retry is allowed to change."""

    ray_chunk: int
    primitive_chunk: int
    batch_size: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "ray_chunk", max(int(self.ray_chunk), 1))
        object.__setattr__(self, "primitive_chunk", max(int(self.primitive_chunk), 1))
        object.__setattr__(self, "batch_size", max(int(self.batch_size), 1))

    def as_dict(self) -> dict[str, int]:
        return {
            "ray_chunk": int(self.ray_chunk),
            "primitive_chunk": int(self.primitive_chunk),
            "batch_size": int(self.batch_size),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChunkPlan":
        return cls(
            ray_chunk=int(data.get("ray_chunk", 1)),
            primitive_chunk=int(data.get("primitive_chunk", 1)),
            batch_size=int(data.get("batch_size", 1)),
        )

    def reduced(
        self,
        *,
        min_ray_chunk: int = 1,
        min_primitive_chunk: int = 1,
        min_batch_size: int = 1,
        factor: float = 0.5,
    ) -> "ChunkPlan | None":
        """One step of the retry ladder; ``None`` when nothing can shrink.

        Order (manual 4.4: "在 OOM 时降低 chunk 并重试"): ray chunk is cheap to
        reduce and directly bounds the ``(R, N)`` working set, so it goes first;
        the primitive chunk is reduced only once the ray chunk is at its floor;
        the batch size last.
        """
        ratio = min(max(float(factor), 0.05), 0.9)
        new_ray = max(int(self.ray_chunk * ratio), int(min_ray_chunk))
        if new_ray < self.ray_chunk:
            return ChunkPlan(new_ray, self.primitive_chunk, self.batch_size)
        new_prim = max(int(self.primitive_chunk * ratio), int(min_primitive_chunk))
        if new_prim < self.primitive_chunk:
            return ChunkPlan(self.ray_chunk, new_prim, self.batch_size)
        new_batch = max(int(self.batch_size * ratio), int(min_batch_size))
        if new_batch < self.batch_size:
            return ChunkPlan(self.ray_chunk, self.primitive_chunk, new_batch)
        return None


# --------------------------------------------------------------------------- #
# memory estimate
# --------------------------------------------------------------------------- #
#: floats per ``(ray, primitive)`` pair for the ray-parameter stage:
#: ``m`` (3) + ``a_u/a_v/a_n`` (3) + ``b_u/b_v/b_n`` (3) + ``q1/q2/mu/beta`` (4)
#: + ``u_m/v_m/s_m/q_min/footprint/amplitude/lo/hi/panel_lo/panel_hi`` (10)
#: + ``valid`` (1 bool) + one spare word of slack per tensor promotion.
_RN_WORDS = 25.0
#: floats per ``(ray, panel, node, active primitive)`` for the exact/panel path:
#: ``sigma`` + ``lam`` (2) + the ``(ray, panel, node, 3)`` emission term (3 per
#: active slot is conservative: it charges every active slot a colour triple).
_PANEL_WORDS = 3.0
#: words per primitive for the flat parameterisation (centre/tangents/normal
#: 3x3, scales/thickness/density 3, colour 3, id 1).
_PRIM_WORDS = 16.0
#: words per ray for the ray batch + per-ray outputs (3+3+1+1 + colour 3,
#: transmittance 1, depth 2, normal 3, coverage 1, quadrature 1).
_RAY_WORDS = 16.0
#: fraction of the forward working set that autograd + the backward pass retain
#: (the saved tensors are a subset of the forward intermediates, plus the
#: backward temporaries; 1.0 is a planning upper bound)
_BACKWARD_FACTOR = 1.0


def dtype_itemsize(dtype: torch.dtype | str) -> int:
    """Bytes per element for the dtypes this round uses."""
    if isinstance(dtype, str):
        from .device_backend import dtype_from_name

        dtype = dtype_from_name(dtype)
    try:
        return int(torch.empty((), dtype=dtype).element_size())
    except Exception:  # pragma: no cover - defensive
        return 4


def estimate_bytes(
    rays: int,
    prims: int,
    gl_nodes: int = 8,
    *,
    dtype_bytes: int = 4,
    mode: str = "exact",
    panels: int = 2,
    active: int = 8,
    batch_size: int = 1,
    include_backward: bool = False,
) -> dict[str, Any]:
    """Estimate the working set of one panel-6 renderer call (bytes).

    Parameters mirror the renderer knobs: ``mode="exact"`` charges the
    ``(R, panels, nodes, active)`` compositing tensors (``fixed_sigma`` has two
    panels between its three breakpoints); ``mode="fast"`` only charges the
    ``(R, N)`` ray-parameter tensors.

    Returns a JSON-friendly breakdown so the planning decision can be quoted
    verbatim in a report; ``total_bytes`` is the number to compare with a budget.
    """
    if int(rays) < 1 or int(prims) < 1:
        raise ValueError("rays and prims must be >= 1")
    itemsize = max(int(dtype_bytes), 1)
    effective_rays = int(rays) * max(int(batch_size), 1)
    prims = int(prims)
    nodes = max(int(gl_nodes), 1)
    active_eff = max(1, min(int(active), prims))
    panel_count = max(int(panels), 1) if str(mode) == "exact" else 0

    per_ray_words = _RAY_WORDS
    per_prim_words = _PRIM_WORDS
    per_rn_words = _RN_WORDS
    per_rpana_words = _PANEL_WORDS * nodes * active_eff if panel_count else 0.0

    inputs_bytes = int(
        (effective_rays * per_ray_words + prims * per_prim_words) * itemsize
    )
    forward_working_bytes = int(
        effective_rays * (per_rn_words * prims + panel_count * per_rpana_words) * itemsize
    )
    output_bytes = int(effective_rays * (per_ray_words + prims) * itemsize)
    backward_saved_bytes = int(
        forward_working_bytes * _BACKWARD_FACTOR if include_backward else 0
    )
    total = inputs_bytes + forward_working_bytes + output_bytes + backward_saved_bytes
    return {
        "rays": int(rays),
        "prims": prims,
        "gl_nodes": nodes,
        "mode": str(mode),
        "panels": panel_count,
        "active": active_eff,
        "batch_size": int(batch_size),
        "dtype_bytes": itemsize,
        "include_backward": bool(include_backward),
        "inputs_bytes": inputs_bytes,
        "forward_working_bytes": forward_working_bytes,
        "output_bytes": output_bytes,
        "backward_saved_bytes": backward_saved_bytes,
        "total_bytes": int(total),
        "total_mb": float(total) / 2**20,
        "formula": (
            "inputs + rays*(RN_WORDS*prims + panels*nodes*active*PANEL_WORDS) "
            "+ outputs + BACKWARD_FACTOR*forward_working (when include_backward)"
        ),
        "note": "planning estimate; the measured peak is the allocator's own number",
    }


def propose_chunk_sizes(
    budget_bytes: int,
    rays: int,
    prims: int,
    gl_nodes: int = 8,
    *,
    dtype_bytes: int = 4,
    mode: str = "exact",
    panels: int = 2,
    active: int = 8,
    include_backward: bool = False,
    min_ray_chunk: int = 1,
    min_primitive_chunk: int = 1,
) -> ChunkPlan:
    """Largest plan whose estimate fits ``budget_bytes`` (halving until it does).

    If even the floor plan does not fit, the floor plan is returned; the caller
    compares :func:`estimate_bytes` against the budget again and records the
    shortfall instead of pretending it fits.
    """
    rays = max(int(rays), 1)
    prims = max(int(prims), 1)
    plan = ChunkPlan(ray_chunk=rays, primitive_chunk=prims, batch_size=1)

    def fits(candidate: ChunkPlan) -> bool:
        estimate = estimate_bytes(
            candidate.ray_chunk, candidate.primitive_chunk, gl_nodes,
            dtype_bytes=dtype_bytes, mode=mode, panels=panels, active=active,
            batch_size=candidate.batch_size, include_backward=include_backward,
        )
        return int(estimate["total_bytes"]) <= int(budget_bytes)

    for _ in range(128):
        if fits(plan):
            return plan
        reduced = plan.reduced(min_ray_chunk=min_ray_chunk,
                               min_primitive_chunk=min_primitive_chunk)
        if reduced is None:
            return plan
        plan = reduced
    return plan  # pragma: no cover - the halving loop always terminates


# --------------------------------------------------------------------------- #
# peak memory
# --------------------------------------------------------------------------- #
def _process_peak_rss_mb() -> tuple[float | None, str]:
    """Process peak working set (Windows) / peak RSS (POSIX), plus its source."""
    try:
        import psutil  # type: ignore

        info = psutil.Process().memory_info()
        for name in ("peak_wset", "rss"):
            value = getattr(info, name, None)
            if value:
                return float(value) / 2**20, "process_peak_working_set" if name == "peak_wset" \
                    else "process_rss_current"
    except Exception:
        pass
    try:  # Windows: PeakWorkingSetSize of PROCESS_MEMORY_COUNTERS_EX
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
        # explicit argtypes/restypes: on 64-bit Windows the pseudo-handle must be
        # passed as c_void_p or it is truncated and the call fails silently
        psapi = ctypes.WinDLL("psapi.dll")
        kernel32 = ctypes.WinDLL("kernel32.dll")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return float(counters.PeakWorkingSetSize) / 2**20, "process_peak_working_set"
    except Exception:
        pass
    current = _process_rss_mb()
    if current is None:
        return None, "unavailable"
    return float(current), "process_rss_current"


def measure_peak_memory(backend: DeviceBackend, *, reset: bool = False) -> dict[str, Any]:
    """Peak memory of the *current* backend plus the measurement that produced it.

    ``reset=True`` clears the allocator peak first (XPU/CUDA); on CPU the
    returned number is always the process-lifetime high-water mark and is
    flagged as such in ``bounded`` / ``note``.
    """
    stats = backend.memory_stats()
    if backend.name in ("xpu", "cuda"):
        if reset:
            backend.reset_peak_memory_stats()
        peak = backend.max_memory_allocated() / 2**20
        return {
            "peak_mb": float(peak),
            "source": f"{backend.name}_max_memory_allocated",
            "bounded": True,
            "stats": stats,
            "note": "allocator peak since reset_peak_memory_stats (device-wide, this process)",
        }
    peak, source = _process_peak_rss_mb()
    return {
        "peak_mb": _NAN if peak is None else float(peak),
        "source": source,
        "bounded": False,
        "stats": stats,
        "note": (
            "CPU peak is a process-lifetime high-water mark, not a per-stage delta; "
            "treat it as an upper bound"
        ),
    }


def available_memory_bytes(backend: DeviceBackend) -> tuple[int | None, str]:
    """Free device bytes for a preflight decision (``None`` = not bounded).

    XPU uses ``torch.xpu.mem_get_info`` (free, total), which reflects *other
    processes on the same GPU* as well; a concurrent workload therefore shrinks
    the budget and the benchmark records the shortfall instead of OOM-crashing.
    """
    if backend.name == "xpu":
        try:
            free, total = torch.xpu.mem_get_info(backend.device_index)
            return int(free), f"torch.xpu.mem_get_info free={free} total={total}"
        except Exception as exc:  # pragma: no cover - defensive
            return None, f"torch.xpu.mem_get_info failed: {type(exc).__name__}: {exc}"
    if backend.name == "cuda":
        try:
            free, total = torch.cuda.mem_get_info(backend.device_index)
            return int(free), f"torch.cuda.mem_get_info free={free} total={total}"
        except Exception as exc:  # pragma: no cover - defensive
            return None, f"torch.cuda.mem_get_info failed: {type(exc).__name__}: {exc}"
    return None, "cpu: process memory is not budgeted by this module"


# --------------------------------------------------------------------------- #
# budget
# --------------------------------------------------------------------------- #
@dataclass
class MemoryBudget:
    """Chunk plan + attempt log + peak memory for one benchmark stage.

    The mutable state (``ray_chunk``/``primitive_chunk``/``batch_size``) is the
    *current* plan; :meth:`plan` snapshots it and :meth:`apply` installs the
    reduced plan between retries.
    """

    backend: DeviceBackend
    ray_chunk: int = 1024
    primitive_chunk: int = 2000
    batch_size: int = 1
    min_ray_chunk: int = 1
    min_primitive_chunk: int = 1
    min_batch_size: int = 1
    shrink_factor: float = 0.5
    max_attempts: int = 12
    label: str = ""
    log_sink: Callable[[str], None] | None = field(default=None, repr=False)
    peak_memory_mb: float = _NAN
    peak_memory_source: str = ""
    attempts: list[dict[str, Any]] = field(default_factory=list)
    final_config: ChunkPlan | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backend, DeviceBackend):
            raise TypeError("backend must be a DeviceBackend")
        self.ray_chunk = max(int(self.ray_chunk), 1)
        self.primitive_chunk = max(int(self.primitive_chunk), 1)
        self.batch_size = max(int(self.batch_size), 1)
        self.shrink_factor = min(max(float(self.shrink_factor), 0.05), 0.9)
        self.max_attempts = max(int(self.max_attempts), 1)

    # ---- plan ----------------------------------------------------------
    def plan(self) -> ChunkPlan:
        return ChunkPlan(self.ray_chunk, self.primitive_chunk, self.batch_size)

    def apply(self, plan: ChunkPlan) -> "MemoryBudget":
        self.ray_chunk = int(plan.ray_chunk)
        self.primitive_chunk = int(plan.primitive_chunk)
        self.batch_size = int(plan.batch_size)
        return self

    # ---- logging -------------------------------------------------------
    def _log(self, message: str) -> None:
        if self.log_sink is not None:
            self.log_sink(message)
            return
        print(message, flush=True)

    # ---- measurement ---------------------------------------------------
    def reset_peak(self) -> None:
        self.backend.reset_peak_memory_stats()

    def measure_peak(self) -> dict[str, Any]:
        measured = measure_peak_memory(self.backend, reset=False)
        value = float(measured["peak_mb"])
        self.peak_memory_mb = value
        self.peak_memory_source = str(measured["source"])
        return measured

    def peak_memory(self) -> dict[str, Any]:
        """Last measured peak as ``{peak_mb, source, bounded, note}``."""
        return {
            "peak_mb": float(self.peak_memory_mb),
            "source": self.peak_memory_source,
            "bounded": bool(self.backend.name in ("xpu", "cuda")),
            "note": (
                "allocator peak" if self.backend.name in ("xpu", "cuda")
                else "process-lifetime high-water mark (upper bound)"
            ),
        }

    # ---- estimates ------------------------------------------------------
    def estimate(self, rays: int, prims: int, gl_nodes: int = 8, *,
                 mode: str = "exact", panels: int = 2, active: int = 8,
                 include_backward: bool = False) -> dict[str, Any]:
        return estimate_bytes(
            rays, prims, gl_nodes,
            dtype_bytes=dtype_itemsize(self.backend.dtype), mode=mode,
            panels=panels, active=active, batch_size=self.batch_size,
            include_backward=include_backward,
        )

    def propose(self, budget_bytes: int, rays: int, prims: int, gl_nodes: int = 8, *,
                mode: str = "exact", panels: int = 2, active: int = 8,
                include_backward: bool = False) -> ChunkPlan:
        return propose_chunk_sizes(
            budget_bytes, rays, prims, gl_nodes,
            dtype_bytes=dtype_itemsize(self.backend.dtype), mode=mode,
            panels=panels, active=active, include_backward=include_backward,
            min_ray_chunk=self.min_ray_chunk,
            min_primitive_chunk=self.min_primitive_chunk,
        )

    # ---- retry loop ------------------------------------------------------
    def on_oom(self, fn: Callable[[ChunkPlan], T], *, label: str = "") -> tuple[T, dict[str, Any]]:
        """Manual 4.4 retry loop: run ``fn(plan)``, reduce plan on OOM, log attempts."""
        return run_with_oom_retry(fn, budget=self, label=label)

    # ---- serialisation ---------------------------------------------------
    def to_json_dict(self) -> dict[str, Any]:
        return {
            "label": str(self.label),
            "backend": self.backend.name,
            "device": str(self.backend.device),
            "dtype": self.backend.dtype_str(),
            "plan": self.plan().as_dict(),
            "final_config": None if self.final_config is None else self.final_config.as_dict(),
            "peak_memory_mb": float(self.peak_memory_mb),
            "peak_memory_source": str(self.peak_memory_source),
            "n_attempts": len(self.attempts),
            "attempts": [dict(row) for row in self.attempts],
        }

    def write_json(self, path: str) -> str:
        payload = self.to_json_dict()
        payload["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        return path


# --------------------------------------------------------------------------- #
# OOM retry
# --------------------------------------------------------------------------- #
def run_with_oom_retry(
    fn: Callable[[ChunkPlan], T],
    *,
    budget: MemoryBudget,
    label: str = "",
) -> tuple[T, dict[str, Any]]:
    """Run ``fn`` with the manual's OOM-reduce-retry policy.

    ``fn`` receives the *current* :class:`ChunkPlan` and must rebuild whatever
    it needs from it (for the renderer that means rebuilding the
    ``ContinuousRenderConfig`` / ``ConsistentContinuousRenderer`` with the given
    ``ray_chunk``); a retry is only meaningful if the smaller plan is honoured.

    Returns ``(result, record)`` where ``record`` is the JSON-friendly log:
    ``label``, ``ok``, ``attempts`` (one row per call), ``final_config``,
    ``peak_memory_mb`` / ``peak_memory_source``, ``elapsed_s`` and ``error``.

    Raises :class:`MemoryBudgetExhausted` when every plan OOMs (the exception
    carries the same record), and re-raises any non-OOM exception after
    recording the attempt.  Unit-testable without a GPU: a fake ``fn`` that
    raises ``RuntimeError("... out of memory ...")`` exercises the whole loop.
    """
    attempts: list[dict[str, Any]] = budget.attempts  # append-only log lives on the budget
    peak_mb = _NAN
    peak_source = ""
    started = time.perf_counter()
    last_error = ""
    stage_label = str(label or budget.label or "<stage>")
    budget.label = stage_label

    for attempt_index in range(1, budget.max_attempts + 1):
        plan = budget.plan()
        error = ""
        ok = True
        result: T | None = None
        failure: BaseException | None = None
        budget.reset_peak()
        attempt_started = time.perf_counter()
        try:
            result = fn(plan)
        except Exception as exc:  # noqa: BLE001 - classified below, never swallowed
            ok = False
            error = f"{type(exc).__name__}: {exc}"
            failure = exc
            is_oom = is_oom_error(exc)
        else:
            is_oom = False
        elapsed = time.perf_counter() - attempt_started

        measured = budget.measure_peak()
        if measured["peak_mb"] == measured["peak_mb"]:  # NaN check
            peak_mb = max(peak_mb, float(measured["peak_mb"])) if peak_mb == peak_mb \
                else float(measured["peak_mb"])
        peak_source = str(measured["source"]) or peak_source

        row = {
            "attempt": int(attempt_index),
            "label": stage_label,
            **plan.as_dict(),
            "ok": bool(ok),
            "oom": bool(is_oom),
            "error": error,
            "elapsed_s": round(float(elapsed), 6),
            "peak_memory_mb": round(float(measured["peak_mb"]), 3)
            if measured["peak_mb"] == measured["peak_mb"] else _NAN,
            "peak_memory_source": str(measured["source"]),
            "allocated_mb": round(float(measured["stats"].get("allocated_mb", _NAN)), 3),
            "reserved_mb": round(float(measured["stats"].get("reserved_mb", _NAN)), 3),
        }
        attempts.append(row)
        if ok:
            budget.final_config = plan
            budget._log(
                f"[memory] {stage_label} attempt {attempt_index} OK "
                f"(ray_chunk={plan.ray_chunk}, primitive_chunk={plan.primitive_chunk}, "
                f"batch={plan.batch_size}, peak={row['peak_memory_mb']:.1f} MB "
                f"[{row['peak_memory_source']}])"
            )
        else:
            budget._log(
                f"[memory] {stage_label} attempt {attempt_index} FAILED "
                f"(ray_chunk={plan.ray_chunk}, primitive_chunk={plan.primitive_chunk}, "
                f"batch={plan.batch_size}, oom={is_oom}): {error}"
            )

        if ok:
            return result, {
                "label": stage_label,
                "ok": True,
                "attempts": attempts,
                "final_config": plan.as_dict(),
                "peak_memory_mb": float(peak_mb),
                "peak_memory_source": peak_source,
                "elapsed_s": round(time.perf_counter() - started, 6),
                "error": "",
            }

        last_error = error
        if not is_oom:
            # a genuine bug, not a memory problem: the attempt is logged already
            if failure is not None:
                raise failure
            raise RuntimeError(f"{stage_label} failed without an exception object")
        reduced = plan.reduced(
            min_ray_chunk=budget.min_ray_chunk,
            min_primitive_chunk=budget.min_primitive_chunk,
            min_batch_size=budget.min_batch_size,
            factor=budget.shrink_factor,
        )
        if reduced is None:
            break
        budget.apply(reduced)
        budget._log(
            f"[memory] {stage_label}: OOM -> retry with reduced plan "
            f"(ray_chunk={reduced.ray_chunk}, primitive_chunk={reduced.primitive_chunk}, "
            f"batch={reduced.batch_size})"
        )

    record = {
        "label": stage_label,
        "ok": False,
        "attempts": attempts,
        "final_config": budget.plan().as_dict(),
        "peak_memory_mb": float(peak_mb),
        "peak_memory_source": peak_source,
        "elapsed_s": round(time.perf_counter() - started, 6),
        "error": last_error,
        "exhausted": True,
    }
    raise MemoryBudgetExhausted(record)


__all__ = [
    "ChunkPlan",
    "MemoryBudget",
    "MemoryBudgetExhausted",
    "available_memory_bytes",
    "dtype_itemsize",
    "estimate_bytes",
    "is_oom_error",
    "measure_peak_memory",
    "propose_chunk_sizes",
    "run_with_oom_retry",
]
