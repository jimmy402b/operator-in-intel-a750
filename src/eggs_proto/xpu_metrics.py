"""Timing harness for the CPU / Intel XPU benchmark (experiment manual 5.3).

The manual fixes the measurement protocol, so it lives here once instead of in
each experiment:

1. warm-up 5-10 calls,
2. ``torch.xpu.synchronize()``,
3. start the clock (``time.perf_counter``),
4. run the operation,
5. ``torch.xpu.synchronize()``,
6. stop the clock.

Nothing else counts as an XPU kernel time (manual 5.3: "不允许使用未同步的
Python wall-clock 作为 XPU kernel 时间").  Two guards enforce the rest:

* :class:`SyncAudit` patches ``torch.cuda.synchronize`` and
  ``torch.xpu.synchronize`` for the duration of a measurement, recording every
  call.  :func:`assert_backend_sync` then checks the recorded transcript and
  raises if ``torch.cuda.synchronize`` was used on an XPU backend (manual 4.1 /
  execution prompt 一.8).
* :func:`sync_overhead` measures what an empty synchronised region costs, so a
  reader can tell a 20 us kernel from the sync tax.

``TimingResult`` keeps the raw samples as well as mean / std / min / median, the
effective throughput (units per repeat divided by the mean), the peak memory of
the measured region and the sync transcript; :meth:`TimingResult.to_row`
renders one CSV row.  :func:`host_to_device_time` is the explicit
host->device transfer measurement (numpy arrays -> device, the manual's
"transfer time").

Launch overhead is a first-class number on the A750
----------------------------------------------------
Small-batch XPU stages are *launch-bound*: every queued op has a fixed cost that
is independent of the tensor size, so a benchmark that only runs a 64-ray cell
would wrongly report "XPU is 20x slower than CPU".  Two helpers make the report
honest:

* :func:`count_ops` returns the real operator inventory of a closure
  (``torch.profiler`` CPU activity counts ``aten::`` calls, including those
  issued by autograd in ``backward()``; a ``TorchFunctionMode`` fallback counts
  the python-level ``__torch_function__`` calls when the profiler is unavailable);
* :func:`op_launch_overhead` measures one minimal queued op, i.e. the per-op
  launch tax, so ``op_calls * per_op_ms`` can be quoted next to a timing as the
  launch floor of a stage.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch

from .device_backend import DeviceBackend, dtype_name
from .memory_budget import measure_peak_memory

#: sync function names recorded by :class:`SyncAudit`
CUDA_SYNC = "torch.cuda.synchronize"
XPU_SYNC = "torch.xpu.synchronize"


# --------------------------------------------------------------------------- #
# sync audit
# --------------------------------------------------------------------------- #
class SyncAudit:
    """Context manager that records every ``synchronize`` call inside its block.

    Both ``torch.cuda.synchronize`` and ``torch.xpu.synchronize`` are replaced
    with wrappers that append their name to ``calls`` and forward to the
    original.  On an XPU backend a ``torch.cuda.synchronize`` call is both
    recorded *and* raised as an ``AssertionError``: the two runtimes are
    separate and a CUDA sync would not wait for XPU work (the timing would be
    silently wrong).

    Usage::

        with SyncAudit(backend) as audit:
            backend.synchronize()
        assert_backend_sync(backend, audit)
    """

    def __init__(self, backend: DeviceBackend) -> None:
        self.backend = backend
        self.calls: list[str] = []
        self._originals: dict[str, Any] = {}

    def __enter__(self) -> "SyncAudit":
        cuda = getattr(torch, "cuda", None)
        xpu = getattr(torch, "xpu", None)
        if cuda is not None and hasattr(cuda, "synchronize"):
            self._originals["cuda"] = cuda.synchronize

            def cuda_sync(*args: Any, **kwargs: Any) -> Any:
                self.calls.append(CUDA_SYNC)
                if self.backend.name == "xpu":
                    raise AssertionError(
                        "torch.cuda.synchronize() was called on an XPU backend; "
                        "XPU work must be synchronised with torch.xpu.synchronize()"
                    )
                return self._originals["cuda"](*args, **kwargs)

            cuda.synchronize = cuda_sync  # type: ignore[method-assign]
        if xpu is not None and hasattr(xpu, "synchronize"):
            self._originals["xpu"] = xpu.synchronize

            def xpu_sync(*args: Any, **kwargs: Any) -> Any:
                self.calls.append(XPU_SYNC)
                return self._originals["xpu"](*args, **kwargs)

            xpu.synchronize = xpu_sync  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        cuda = getattr(torch, "cuda", None)
        xpu = getattr(torch, "xpu", None)
        if "cuda" in self._originals and cuda is not None:
            cuda.synchronize = self._originals["cuda"]  # type: ignore[method-assign]
        if "xpu" in self._originals and xpu is not None:
            xpu.synchronize = self._originals["xpu"]  # type: ignore[method-assign]
        self._originals.clear()
        return False

    # ---- transcript -----------------------------------------------------
    def transcript(self) -> dict[str, Any]:
        xpu_calls = sum(1 for call in self.calls if call == XPU_SYNC)
        cuda_calls = sum(1 for call in self.calls if call == CUDA_SYNC)
        return {
            "backend": self.backend.name,
            "calls": list(self.calls),
            "n_calls": len(self.calls),
            "xpu_sync_calls": xpu_calls,
            "cuda_sync_calls": cuda_calls,
        }


def assert_backend_sync(
    backend: DeviceBackend, audit: SyncAudit | None = None
) -> dict[str, Any]:
    """Verify the sync discipline for ``backend`` and return its transcript.

    With ``audit`` given, the checks run against the calls recorded inside that
    audit block.  Without it, a one-shot probe (``with SyncAudit(...):
    backend.synchronize()``) is performed so the helper is usable on its own.

    Raises ``AssertionError`` when an XPU backend used ``torch.cuda.synchronize``.
    Returns ``{backend, device, method, ok, xpu_sync_calls, cuda_sync_calls,
    probe, detail}`` -- ``method`` is the sync that was actually used, which is
    what the timing rows record.
    """
    probe = audit is None
    if audit is None:
        audit = SyncAudit(backend)
        with audit:
            backend.synchronize()
    record = audit.transcript()
    cuda_calls = int(record["cuda_sync_calls"])
    xpu_calls = int(record["xpu_sync_calls"])
    if backend.name == "xpu":
        if cuda_calls:
            raise AssertionError(
                f"torch.cuda.synchronize was called {cuda_calls} time(s) on the XPU backend "
                f"(calls: {record['calls']}); XPU timing must use torch.xpu.synchronize"
            )
        method = XPU_SYNC if xpu_calls else "no sync call recorded"
        ok = bool(xpu_calls)
        detail = "XPU backend: torch.xpu.synchronize is the only accepted sync"
    elif backend.name == "cuda":
        method = CUDA_SYNC if cuda_calls else "no sync call recorded"
        ok = bool(cuda_calls)
        detail = "CUDA backend: torch.cuda.synchronize is the accepted sync"
    else:  # cpu
        method = "no-op (cpu synchronize)"
        ok = True
        detail = "CPU synchronize is a no-op; wall-clock is the measurement"
    return {
        "backend": backend.name,
        "device": str(backend.device),
        "method": method,
        "ok": bool(ok),
        "xpu_sync_calls": xpu_calls,
        "cuda_sync_calls": cuda_calls,
        "probe": bool(probe),
        "detail": detail,
        "calls": list(record["calls"]),
    }


# --------------------------------------------------------------------------- #
# result
# --------------------------------------------------------------------------- #
@dataclass
class TimingResult:
    """One measured stage: samples + statistics + the measurement provenance."""

    label: str = ""
    backend: str = "cpu"
    device: str = "cpu"
    device_name: str = ""
    dtype: str = "float32"
    warmup: int = 0
    repeats: int = 0
    times_s: list[float] = field(default_factory=list)
    mean_s: float = float("nan")
    std_s: float = float("nan")
    min_s: float = float("nan")
    median_s: float = float("nan")
    units_per_repeat: float = 1.0
    unit_name: str = "calls/s"
    effective_throughput: float = float("nan")
    peak_memory_mb: float = float("nan")
    peak_memory_source: str = ""
    peak_scope: str = ""
    allocated_at_start_mb: float = float("nan")
    allocated_at_end_mb: float = float("nan")
    sync_method: str = ""
    sync_ok: bool = True
    torch_version: str = ""
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    _samples: list[float] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        samples = [float(value) for value in self.times_s]
        self._samples = samples
        self.times_s = samples
        if not samples:
            return
        self.repeats = int(self.repeats or len(samples))
        self.mean_s = float(statistics.fmean(samples))
        self.std_s = float(statistics.stdev(samples)) if len(samples) > 1 else 0.0
        self.min_s = float(min(samples))
        self.median_s = float(statistics.median(samples))
        if self.mean_s > 0.0 and self.units_per_repeat:
            self.effective_throughput = float(self.units_per_repeat) / self.mean_s
        if not self.torch_version:
            self.torch_version = str(torch.__version__)

    # ---- derived --------------------------------------------------------
    @property
    def mean_ms(self) -> float:
        return self.mean_s * 1e3

    @property
    def std_ms(self) -> float:
        return self.std_s * 1e3

    @property
    def min_ms(self) -> float:
        return self.min_s * 1e3

    @property
    def median_ms(self) -> float:
        return self.median_s * 1e3

    def to_row(self) -> dict[str, Any]:
        """Flat CSV row for one stage / backend / dtype / size cell."""
        return {
            "label": self.label,
            "backend": self.backend,
            "device": self.device,
            "device_name": self.device_name,
            "dtype": self.dtype,
            "warmup": int(self.warmup),
            "repeats": int(self.repeats),
            "mean_ms": round(self.mean_ms, 6),
            "std_ms": round(self.std_ms, 6),
            "min_ms": round(self.min_ms, 6),
            "median_ms": round(self.median_ms, 6),
            "units_per_repeat": float(self.units_per_repeat),
            "throughput_unit": self.unit_name,
            "effective_throughput": round(self.effective_throughput, 6)
            if self.effective_throughput == self.effective_throughput else float("nan"),
            "peak_memory_mb": round(float(self.peak_memory_mb), 3)
            if self.peak_memory_mb == self.peak_memory_mb else float("nan"),
            "peak_memory_source": self.peak_memory_source,
            "peak_scope": self.peak_scope,
            "allocated_at_start_mb": round(float(self.allocated_at_start_mb), 3)
            if self.allocated_at_start_mb == self.allocated_at_start_mb else float("nan"),
            "allocated_at_end_mb": round(float(self.allocated_at_end_mb), 3)
            if self.allocated_at_end_mb == self.allocated_at_end_mb else float("nan"),
            "sync_method": self.sync_method,
            "sync_ok": bool(self.sync_ok),
            "torch_version": self.torch_version,
            "notes": self.notes,
        }

    def as_dict(self) -> dict[str, Any]:
        """Full JSON form (samples + statistics + provenance)."""
        payload = self.to_row()
        payload.update({
            "times_s": [float(value) for value in self._samples],
            "mean_s": float(self.mean_s),
            "std_s": float(self.std_s),
            "min_s": float(self.min_s),
            "median_s": float(self.median_s),
            "extra": dict(self.extra),
        })
        return payload


# --------------------------------------------------------------------------- #
# timing
# --------------------------------------------------------------------------- #
def _dtype_name(backend: DeviceBackend) -> str:
    return dtype_name(backend.dtype)


def _device_name(backend: DeviceBackend) -> str:
    if backend.name == "xpu":
        try:
            return str(torch.xpu.get_device_name(backend.device_index))
        except Exception:  # pragma: no cover - defensive
            return ""
    if backend.name == "cuda":
        try:
            return str(torch.cuda.get_device_name(backend.device_index))
        except Exception:  # pragma: no cover - defensive
            return ""
    return "cpu"


def timed(
    backend: DeviceBackend,
    fn: Callable[[], Any],
    warmup: int = 5,
    repeats: int = 10,
    *,
    label: str = "",
    units_per_repeat: float = 1.0,
    unit_name: str = "calls/s",
    measure_memory: bool = True,
    notes: str = "",
    extra: Mapping[str, Any] | None = None,
) -> TimingResult:
    """Time ``fn`` with the manual's synchronised protocol.

    Warm-up runs are excluded from the samples; the allocator peak is reset
    *after* warm-up so the recorded peak belongs to the measured region, and
    every sample is bracketed by ``backend.synchronize()`` calls that are
    audited by :func:`assert_backend_sync`.
    """
    warmup = max(int(warmup), 0)
    repeats = max(int(repeats), 1)

    with SyncAudit(backend) as audit:
        for _ in range(warmup):
            fn()
            backend.synchronize()
        backend.synchronize()
        if measure_memory:
            # reset immediately before the measured region (after warm-up) so the
            # allocator peak belongs to the timed samples, not to the warm-up
            backend.reset_peak_memory_stats()
        allocated_start = int(backend.memory_allocated())
        samples: list[float] = []
        for _ in range(repeats):
            backend.synchronize()                 # drain the queue before timing
            started = time.perf_counter()
            fn()
            backend.synchronize()                 # manual 5.3 step 5
            samples.append(time.perf_counter() - started)
        sync_record = assert_backend_sync(backend, audit)
        allocated_end = int(backend.memory_allocated())

    measured = measure_peak_memory(backend) if measure_memory else {
        "peak_mb": float("nan"), "source": "not measured",
    }
    peak_scope = (
        "timed region only: reset_peak_memory_stats after warm-up, max_memory_allocated "
        "read after the final synchronize (allocated_at_start_mb is the resident "
        "case footprint)"
        if measure_memory and backend.name in ("xpu", "cuda")
        else ("process-lifetime peak working set at the end of the timed region (upper "
              "bound, not a per-stage delta)" if measure_memory else "not measured")
    )
    return TimingResult(
        label=str(label),
        backend=backend.name,
        device=str(backend.device),
        device_name=_device_name(backend),
        dtype=_dtype_name(backend),
        warmup=warmup,
        repeats=repeats,
        times_s=samples,
        units_per_repeat=float(units_per_repeat),
        unit_name=str(unit_name),
        peak_memory_mb=float(measured["peak_mb"]),
        peak_memory_source=str(measured["source"]),
        peak_scope=peak_scope,
        allocated_at_start_mb=float(allocated_start) / 2**20,
        allocated_at_end_mb=float(allocated_end) / 2**20,
        sync_method=str(sync_record["method"]),
        sync_ok=bool(sync_record["ok"]),
        torch_version=str(torch.__version__),
        notes=str(notes),
        extra={**dict(extra or {}), "sync_audit": sync_record},
    )


def normalise_arrays(
    arrays: Mapping[str, Any] | Sequence[Any],
) -> tuple[dict[str, np.ndarray], str]:
    """Accept a mapping or a sequence of numpy arrays; return ``(named, label)``."""
    if isinstance(arrays, Mapping):
        named = {str(key): np.asarray(value) for key, value in arrays.items()}
        return named, "mapping"
    named = {f"array_{index}": np.asarray(value) for index, value in enumerate(arrays)}
    return named, "sequence"


def transfer_bytes(backend: DeviceBackend, arrays: Mapping[str, np.ndarray]) -> int:
    """Device bytes written by one host->device transfer of ``arrays``."""
    total = 0
    for value in arrays.values():
        dtype = backend.dtype if value.dtype.kind in ("f", "c") else None
        itemsize = torch.empty((), dtype=dtype).element_size() if dtype is not None \
            else int(value.itemsize)
        total += int(value.size) * int(itemsize)
    return total


def host_to_device_time(
    backend: DeviceBackend,
    arrays: Mapping[str, Any] | Sequence[Any],
    warmup: int = 5,
    repeats: int = 10,
    *,
    label: str = "host_to_device",
    dtype_cast: bool = True,
) -> TimingResult:
    """Measure numpy -> device copies (manual Phase 49 "transfer time").

    Each repeat transfers the *same* host arrays into freshly allocated device
    tensors, so repeated calls do not hit a cached device buffer.  Throughput is
    reported in MB/s with MB = 2^20 bytes.
    """
    named, shape_kind = normalise_arrays(arrays)
    device = backend.device
    target_dtype = backend.dtype if dtype_cast else None
    bytes_per_repeat = transfer_bytes(backend, named)
    mb_per_repeat = bytes_per_repeat / 2**20

    def transfer() -> None:
        for value in named.values():
            if value.dtype.kind in ("f", "c") and target_dtype is not None:
                torch.as_tensor(value, dtype=target_dtype, device=device)
            else:
                torch.as_tensor(value, device=device)

    result = timed(
        backend, transfer, warmup=warmup, repeats=repeats, label=label,
        units_per_repeat=mb_per_repeat, unit_name="MB/s",
        extra={
            "bytes_per_repeat": bytes_per_repeat,
            "mb_per_repeat": round(mb_per_repeat, 6),
            "arrays": {
                key: {"shape": list(value.shape), "dtype": str(value.dtype), "bytes": int(value.nbytes)}
                for key, value in named.items()
            },
            "input_kind": shape_kind,
            "target_dtype": dtype_name(target_dtype) if target_dtype is not None else "preserve",
        },
    )
    return result


def sync_overhead(backend: DeviceBackend, n: int = 100) -> TimingResult:
    """Cost of an empty synchronised region (the sync tax on every sample)."""
    n = max(int(n), 1)
    samples: list[float] = []
    with SyncAudit(backend) as audit:
        backend.synchronize()
        for _ in range(n):
            backend.synchronize()
            started = time.perf_counter()
            backend.synchronize()
            samples.append(time.perf_counter() - started)
        sync_record = assert_backend_sync(backend, audit)
    return TimingResult(
        label="sync_overhead",
        backend=backend.name,
        device=str(backend.device),
        device_name=_device_name(backend),
        dtype=_dtype_name(backend),
        warmup=1,
        repeats=n,
        times_s=samples,
        units_per_repeat=1.0,
        unit_name="syncs/s",
        peak_memory_mb=float("nan"),
        peak_memory_source="not measured (empty region)",
        sync_method=str(sync_record["method"]),
        sync_ok=bool(sync_record["ok"]),
        torch_version=str(torch.__version__),
        notes="empty synchronised region; subtract this from a kernel timing if it is comparable",
        extra={"n_syncs": n, "sync_audit": sync_record},
    )


@dataclass
class OpInventory:
    """Operator-call inventory of one closure (the launch count, not a timing)."""

    total: int = 0
    operators: dict[str, int] = field(default_factory=dict)
    method: str = ""
    error: str = ""

    def top(self, n: int = 12) -> list[dict[str, Any]]:
        ordered = sorted(self.operators.items(), key=lambda item: -item[1])
        return [{"operator": name, "calls": int(count)} for name, count in ordered[:n]]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "total": int(self.total),
            "method": self.method,
            "error": self.error,
            "n_distinct_operators": len(self.operators),
            "top": self.top(),
        }


def _count_torch_function_calls(fn: Callable[[], Any]) -> OpInventory:
    """Fallback counter: python-level ``__torch_function__`` calls."""
    from torch.overrides import TorchFunctionMode

    counters: dict[str, int] = {}

    class _CountingMode(TorchFunctionMode):
        def __torch_function__(self, func: Any, types: Any, args: Any = (),
                               kwargs: Any = None) -> Any:
            name = getattr(func, "__name__", str(func))
            counters[name] = counters.get(name, 0) + 1
            return func(*args, **(kwargs or {}))

    try:
        with _CountingMode():
            fn()
        return OpInventory(total=sum(counters.values()), operators=counters,
                           method="TorchFunctionMode(__torch_function__)")
    except Exception as exc:  # noqa: BLE001 - recorded as an inventory failure
        return OpInventory(method="TorchFunctionMode(__torch_function__)",
                           error=f"{type(exc).__name__}: {exc}")


def count_ops(fn: Callable[[], Any], *, prefer: str = "profiler") -> OpInventory:
    """Count the operator calls ``fn`` makes (including autograd's backward ops).

    ``torch.profiler`` with CPU activity is the primary source: it records the
    ``aten::`` operator *executions* on the host, which is exactly the number of
    queued operations a device backend has to launch (the A750's fixed per-op
    cost is what makes small-batch XPU cells slow).  When the profiler is
    unavailable the ``TorchFunctionMode`` counter is used instead and the
    ``method`` field says which one produced the number.

    This function runs ``fn`` **once more**: it is an inventory pass, never the
    timed measurement, so the profiler overhead cannot leak into a timing row.
    """
    if prefer == "profiler" and hasattr(torch, "profiler"):
        try:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as prof:
                fn()
            events = list(prof.key_averages())
            operators = {str(event.key): int(event.count) for event in events}
            return OpInventory(total=sum(operators.values()), operators=operators,
                               method="torch.profiler(CPU activities): aten operator calls")
        except Exception:  # pragma: no cover - fall through to the counter hook
            pass
    return _count_torch_function_calls(fn)


def op_launch_overhead(
    backend: DeviceBackend, n: int = 20, *, batch: int = 200,
    label: str = "op_launch_overhead",
) -> TimingResult:
    """Cost of one queued minimal op (the per-op launch tax on the device).

    ``batch`` tiny ops are enqueued back-to-back and synchronised once per
    repeat, so the number is the *queue-limited* per-op cost rather than the
    submit-and-wait latency of a single isolated op.  The op writes into a
    pre-allocated 4-element tensor, so it is launch + execution, not allocation.

    ``per_op_ms`` uses the **minimum** sample (least perturbed by concurrent
    jobs on the shared host); ``per_op_ms_mean`` keeps the mean so the reader
    can see the contention.  Multiply by :func:`count_ops`'s total to get a
    stage's launch-time estimate.
    """
    value = torch.zeros(4, dtype=backend.dtype, device=backend.device)
    batch = max(int(batch), 1)

    def queued_ops() -> None:
        for _ in range(batch):
            torch.add(value, 1.0, out=value)

    result = timed(
        backend, queued_ops, warmup=5, repeats=max(int(n), 1), label=label,
        units_per_repeat=float(batch), unit_name="ops/s", measure_memory=False,
        notes=(
            f"{batch} minimal torch.add(out=) ops enqueued per repeat, one sync per "
            "repeat: queue-limited per-op launch tax; per_op_ms uses the minimum sample"
        ),
        extra={"batch_ops_per_repeat": batch},
    )
    result.extra["per_op_ms"] = result.min_s / float(batch) * 1e3
    result.extra["per_op_ms_mean"] = result.mean_s / float(batch) * 1e3
    return result


def summarise_rows(results: Iterable[TimingResult]) -> list[dict[str, Any]]:
    """``to_row()`` for every result (sorted by label) -- the CSV body."""
    return [result.to_row() for result in sorted(results, key=lambda r: r.label)]


__all__ = [
    "CUDA_SYNC",
    "XPU_SYNC",
    "OpInventory",
    "SyncAudit",
    "TimingResult",
    "assert_backend_sync",
    "count_ops",
    "host_to_device_time",
    "normalise_arrays",
    "op_launch_overhead",
    "summarise_rows",
    "sync_overhead",
    "timed",
    "transfer_bytes",
]
