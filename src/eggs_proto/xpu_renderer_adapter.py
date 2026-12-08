"""XPU renderer adapter: the single place where scenes/rays/parameters move to the GPU.

The manual (section 4.5) asks for a thin wrapper around the continuous renderer that

* moves ``scene`` / ``rays`` / parameters to the target device through a
  :class:`~eggs_proto.device_backend.DeviceBackend` (never a hard-coded ``"xpu"``),
* calls the pure-PyTorch renderer with a unified chunk configuration
  (:class:`ChunkConfig` -> ``ContinuousRenderConfig.ray_chunk`` / ``max_active`` /
  ``gl_nodes`` / ``k_sigma_*``),
* returns CPU-serialisable results (numpy dicts) and *self-describing* metadata
  (device, dtype, chunking, peak memory, timings),
* times every device region with ``backend.synchronize()`` before and after,
  which for XPU is ``torch.xpu.synchronize()`` -- never ``torch.cuda.synchronize()``,
* detects a *silent* CPU fallback by asserting the output tensors really live on
  the requested device (a missed ``.to(device)`` would otherwise be invisible).

``train_step`` delegates to the project's canonical training loop
(:func:`eggs_proto.dtu_device.train_resident`, the faithful mirror of
``training_regimes.train_followup``) instead of inventing a second optimiser
loop, so XPU training numbers stay comparable with the CPU Phase 39/40 numbers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from .consistent_renderer import ConsistentContinuousRenderer
from .continuous_renderer import (
    ContinuousRenderConfig,
    ContinuousRenderOutput,
    ContinuousSceneTensors,
    continuous_scene_to_tensors,
    render_rays_continuous,
)
from .continuous_types import ContinuousScene
from .device_backend import DeviceBackend, FallbackLog
from .dtype_policy import DtypePolicy
from .render_core import RayBatch, RenderConfig
from .types import Ray

ALPHA_CAP_FLOAT32_NOTE = (
    "continuous_renderer.ALPHA_CAP = 1 - 1e-12 rounds to 1.0 in float32; the clamp "
    "therefore saturates at exactly 1.0 on XPU. This is numerically harmless (alpha "
    "is a probability) but it is recorded so no reader mistakes it for a bug."
)


# --------------------------------------------------------------------------- #
# chunk configuration
# --------------------------------------------------------------------------- #
@dataclass
class ChunkConfig:
    """Unified chunking knobs shared by every XPU render call."""

    ray_chunk: int = 64
    max_active: int = 32
    gl_nodes: int = 6
    k_sigma_support: float = 6.0
    k_sigma_panel: float = 6.0
    panel_scheme: str = "fixed_sigma"
    tail_correction: str = "none"
    surface_safe: bool = False
    h_safe: float = 2e-5
    depth_mode: str = "emission"
    primitive_chunk: int | None = None   # reserved: the renderer is ray-chunked only
    batch_size: int | None = None        # reserved for batched runs (not used here)

    def render_config(self, backend: DeviceBackend, mode: str) -> ContinuousRenderConfig:
        return ContinuousRenderConfig(
            k_sigma_support=float(self.k_sigma_support),
            k_sigma_panel=float(self.k_sigma_panel),
            gl_nodes=int(self.gl_nodes),
            max_active=int(self.max_active),
            ray_chunk=int(self.ray_chunk),
            dtype=backend.dtype_str(),
            device="cpu" if backend.name == "cpu" else backend.name,
            mode=str(mode),
            panel_scheme=str(self.panel_scheme),
            tail_correction=str(self.tail_correction),
            surface_safe=bool(self.surface_safe),
            h_safe=float(self.h_safe),
            depth_mode=str(self.depth_mode),
        )

    def as_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "ChunkConfig":
        if not data:
            return cls()
        known = {key: value for key, value in dict(data).items()
                 if key in cls.__dataclass_fields__}
        return cls(**known)


# --------------------------------------------------------------------------- #
# adapter
# --------------------------------------------------------------------------- #
@dataclass
class RenderRecord:
    """Metadata of one adapter render call (written next to every result)."""

    backend: str
    dtype: str
    device: str
    mode: str
    chunk: dict[str, Any]
    n_rays: int
    n_primitives: int
    upstream_seconds: float
    device_seconds: float
    host_copy_seconds: float
    peak_memory_mb: float
    allocated_mb: float
    output_device: str
    fallback: bool = False
    notes: list[str] = field(default_factory=list)

    def to_row(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "dtype": self.dtype,
            "device": self.device,
            "mode": self.mode,
            "chunk": self.chunk,
            "n_rays": self.n_rays,
            "n_primitives": self.n_primitives,
            "upstream_seconds": self.upstream_seconds,
            "device_seconds": self.device_seconds,
            "host_copy_seconds": self.host_copy_seconds,
            "peak_memory_mb": self.peak_memory_mb,
            "allocated_mb": self.allocated_mb,
            "output_device": self.output_device,
            "fallback": self.fallback,
            "notes": list(self.notes),
        }


class XpuRendererAdapter:
    """Render / train a :class:`ContinuousScene` on ``backend``.

    ``renderer`` may be a :class:`ConsistentContinuousRenderer` (preferred: it owns
    the panel-6 spec) or ``None``, in which case the module-level
    :func:`~eggs_proto.continuous_renderer.render_rays_continuous` is called with
    ``chunk.mode``.
    """

    def __init__(
        self,
        renderer: ConsistentContinuousRenderer | None,
        backend: DeviceBackend,
        chunk_config: ChunkConfig | Mapping[str, Any] | None = None,
        *,
        policy: DtypePolicy | None = None,
        fallbacks: FallbackLog | None = None,
    ) -> None:
        self.renderer = renderer
        self.backend = backend
        self.chunk = (chunk_config if isinstance(chunk_config, ChunkConfig)
                      else ChunkConfig.from_dict(chunk_config))
        self.policy = policy or DtypePolicy()
        self.fallbacks = fallbacks if fallbacks is not None else backend.fallbacks
        self.records: list[RenderRecord] = []
        self.notes: list[str] = [ALPHA_CAP_FLOAT32_NOTE] if backend.dtype == torch.float32 else []
        self._warmed_up = False

    # ---- device movement -------------------------------------------------
    def scene_tensors(self, scene: ContinuousScene, mode: str) -> ContinuousSceneTensors:
        cfg = self.chunk.render_config(self.backend, mode)
        tensors = continuous_scene_to_tensors(scene, cfg)
        # ``continuous_scene_to_tensors`` already honours cfg.device, but assert it
        # so a future refactor cannot silently render on the CPU.
        self._assert_device(tensors.center, "scene tensor")
        return tensors

    def ray_batch(self, scene: ContinuousScene) -> RayBatch:
        cfg = self.chunk.render_config(self.backend, "fast")
        batch = RayBatch.from_rays(list(scene.rays), RenderConfig(
            dtype=self.backend.dtype_str(),
            device="cpu" if self.backend.name == "cpu" else self.backend.name,
            ray_chunk=self.chunk.ray_chunk,
            k_sigma_support=float(self.chunk.k_sigma_support),
            k_sigma_interval=float(self.chunk.k_sigma_support),
        ))
        self._assert_device(batch.origin, "ray batch")
        return batch

    def _assert_device(self, tensor: torch.Tensor, what: str) -> None:
        expected = self.backend.device.type
        actual = tensor.device.type
        if actual != expected:
            self.fallbacks.record(
                when=f"xpu_renderer_adapter.{what}", requested=f"{expected}:{self.backend.dtype_str()}",
                taken=f"{actual}:{str(tensor.dtype).replace('torch.', '')}",
                reason=f"{what} was created on {tensor.device} but the backend is {expected}",
                ok=False,
            )
            raise RuntimeError(
                f"{what} landed on {tensor.device} instead of {self.backend.device}: "
                "this would be a silent CPU fallback and is refused"
            )

    # ---- timing ---------------------------------------------------------
    def _timed(self, fn: Callable[[], Any]) -> tuple[Any, float]:
        self.backend.synchronize()
        start = time.perf_counter()
        result = fn()
        self.backend.synchronize()
        return result, time.perf_counter() - start

    def warm_up(self, scene: ContinuousScene, mode: str = "fast", repeats: int = 1) -> None:
        """Compile kernels / touch the queues before any measured call."""
        if self._warmed_up:
            return
        tensors = self.scene_tensors(scene, mode)
        batch = self.ray_batch(scene)
        color_matrix = None
        for _ in range(max(int(repeats), 1)):
            render_rays_continuous(batch, tensors, self.chunk.render_config(self.backend, mode),
                                   chunk=self.chunk.ray_chunk, color_matrix=color_matrix)
        self.backend.synchronize()
        self._warmed_up = True

    # ---- rendering -------------------------------------------------------
    def render_batch(self, scene: ContinuousScene, rays: Sequence[Ray] | None = None,
                     *, mode: str | None = None, color_matrix: torch.Tensor | None = None,
                     warm_up: bool = True) -> tuple[dict[str, np.ndarray], RenderRecord]:
        """Render ``rays`` (default: the scene's rays) and return numpy buffers + metadata."""
        mode = str(mode or "fast")
        if rays is not None:
            scene = ContinuousScene(primitives=list(scene.primitives), rays=list(rays),
                                    name=scene.name, metadata=dict(scene.metadata))
        if warm_up:
            self.warm_up(scene, mode if mode in ("fast", "exact") else "fast")
        cfg = self.chunk.render_config(self.backend, mode)
        tensors = self.scene_tensors(scene, mode)
        batch = self.ray_batch(scene)
        if color_matrix is not None:
            color_matrix = self.policy.cast_for_backend(color_matrix, self.backend)
        self.backend.reset_peak_memory_stats()
        out, device_seconds = self._timed(lambda: render_rays_continuous(
            batch, tensors, cfg, chunk=self.chunk.ray_chunk, color_matrix=color_matrix
        ))
        self._assert_device(out.color, "render colour")
        start = time.perf_counter()
        arrays = out.to_numpy()
        host_seconds = time.perf_counter() - start
        stats = self.backend.memory_stats()
        record = RenderRecord(
            backend=self.backend.name, dtype=self.backend.dtype_str(),
            device=str(self.backend.device), mode=mode, chunk=self.chunk.as_dict(),
            n_rays=int(batch.origin.shape[0]), n_primitives=int(tensors.n_primitives),
            upstream_seconds=float(device_seconds), device_seconds=float(device_seconds),
            host_copy_seconds=float(host_seconds),
            peak_memory_mb=float(stats.get("max_allocated_mb", 0.0)),
            allocated_mb=float(stats.get("allocated_mb", 0.0)),
            output_device=str(out.color.device), fallback=False, notes=list(self.notes),
        )
        self.records.append(record)
        arrays["_meta"] = np.array([record.to_row()], dtype=object)
        return arrays, record

    def render_scene(self, scene: ContinuousScene, *, mode: str | None = None,
                     color_matrix: torch.Tensor | None = None) -> tuple[dict[str, np.ndarray], RenderRecord]:
        """Render every ray of the scene (``render_batch`` with the scene's rays)."""
        return self.render_batch(scene, None, mode=mode, color_matrix=color_matrix)

    def render_tensors(self, tensors: ContinuousSceneTensors, batch: RayBatch,
                       *, mode: str | None = None,
                       color_matrix: torch.Tensor | None = None) -> ContinuousRenderOutput:
        """Low-level path used by gradient/parity experiments (keeps autograd alive)."""
        mode = str(mode or "fast")
        cfg = self.chunk.render_config(self.backend, mode)
        return render_rays_continuous(batch, tensors, cfg, chunk=self.chunk.ray_chunk,
                                      color_matrix=color_matrix)

    # ---- training --------------------------------------------------------
    def train_step(self, init_scene: ContinuousScene, residency: Any, cfg: Any,
                   renderer: ConsistentContinuousRenderer | None = None,
                   *, sync_every: int = 1, iterations: int | None = None) -> dict[str, Any]:
        """One faithful training run on the backend (delegates to ``dtu_device``).

        Re-implementing the optimiser loop here would drift from the reference
        Phase 39/40 numbers, so the adapter calls the project's device-agnostic
        implementation instead and only adds timing/memory bookkeeping.  ``cfg``
        is a :class:`~eggs_proto.training_regimes.FollowupConfig`; ``iterations``
        overrides ``cfg.iterations`` for single-step probes.
        """
        from dataclasses import replace

        from .dtu_device import DevicePolicy, train_resident

        if iterations is not None:
            cfg = replace(cfg, iterations=int(iterations))
        policy = DevicePolicy(device=self.backend.name, dtype=self.backend.dtype_str(),
                              sync_every=max(int(sync_every), 1))
        policy.resolve()
        renderer = renderer or self.renderer
        if renderer is None:
            renderer = make_renderer_for(self.backend)
        self.backend.reset_peak_memory_stats()
        out, seconds = self._timed(lambda: train_resident(
            init_scene, residency, cfg, renderer, policy
        ))
        stats = self.backend.memory_stats()
        return {
            "backend": self.backend.name,
            "dtype": self.backend.dtype_str(),
            "device_seconds": float(seconds),
            "seconds_per_iteration": float(seconds / max(int(out.iterations_run), 1)),
            "peak_memory_mb": float(stats.get("max_allocated_mb", 0.0)),
            "run_row": out.to_row(),
            "result": out,
        }

    # ---- reporting -------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        return {
            "backend": self.backend.name,
            "device": str(self.backend.device),
            "dtype": self.backend.dtype_str(),
            "chunk": self.chunk.as_dict(),
            "n_render_calls": len(self.records),
            "notes": list(self.notes),
            "records": [record.to_row() for record in self.records],
        }


# --------------------------------------------------------------------------- #
# convenience constructors used by exp45..exp48
# --------------------------------------------------------------------------- #
def make_adapter(
    backend: DeviceBackend,
    *,
    renderer: ConsistentContinuousRenderer | None = None,
    chunk: ChunkConfig | Mapping[str, Any] | None = None,
    policy: DtypePolicy | None = None,
) -> XpuRendererAdapter:
    return XpuRendererAdapter(renderer=renderer, backend=backend, chunk_config=chunk,
                              policy=policy)


def make_renderer_for(backend: DeviceBackend, *, mode: str = "fast",
                      node_count: int = 6, tail_correction: str = "none",
                      max_active: int | None = None, ray_chunk: int | None = None
                      ) -> ConsistentContinuousRenderer:
    """A panel-6 consistent renderer bound to the backend's dtype.

    The renderer object itself is device-agnostic (it builds a
    ``ContinuousRenderConfig`` per call from the spec), so only ``dtype`` is
    bound here; the adapter injects the device into every render config.
    """
    chunk = ChunkConfig.from_dict({})
    return ConsistentContinuousRenderer(
        panel_scheme="fixed_sigma",
        node_count=int(node_count),
        tail_correction=str(tail_correction),
        dtype=backend.dtype_str(),
        surface_safe=bool(chunk.surface_safe),
        h_safe=float(chunk.h_safe),
        k_sigma_panel=float(chunk.k_sigma_panel),
        k_sigma_support=float(chunk.k_sigma_support),
        max_active=int(max_active if max_active is not None else chunk.max_active),
        ray_chunk=int(ray_chunk if ray_chunk is not None else chunk.ray_chunk),
    )


def parity_arrays(reference: Mapping[str, np.ndarray], candidate: Mapping[str, np.ndarray],
                  keys: Sequence[str] = ("color", "transmittance", "depth", "normal")) -> dict[str, dict[str, float]]:
    """Max/mean absolute difference between two render outputs (quick helper)."""
    out: dict[str, dict[str, float]] = {}
    for key in keys:
        if key not in reference or key not in candidate:
            continue
        ref = np.asarray(reference[key], dtype=np.float64)
        cand = np.asarray(candidate[key], dtype=np.float64)
        if ref.shape != cand.shape:
            out[key] = {"shape_mismatch": float("nan")}
            continue
        diff = np.abs(ref - cand)
        out[key] = {"max_abs": float(diff.max()) if diff.size else 0.0,
                    "mean_abs": float(diff.mean()) if diff.size else 0.0}
    return out
