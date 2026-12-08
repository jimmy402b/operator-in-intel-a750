"""Small-scale optimisation with the continuous surface-volume family (v0.4).

Five methods share the same optimiser, learning rates, loss weights and
iteration budget; the *only* difference is how the thickness is treated:

=============  ==========================  =============================  =========
method         thickness                   renderer                       note
=============  ==========================  =============================  =========
FixedSurface   fixed at ``H_SURFACE``       fast                          2DGS-like
FixedVolume    fixed at ``H_VOLUME``        fast                          3DGS-like
HardTypeExchange discrete bit -> {h_s, h_v} fast (+ exchange probes)       EGGS-like
ContinuousThickness learnable ``softplus``  fast                          v0.4
OracleContinuous    learnable ``softplus``  exact                         reference
=============  ==========================  =============================  =========

``HardTypeExchange`` is a *CPU semantic reproduction* of EGGS's discrete type
exchange, not the official implementation: the type bit is flipped when the
probe gradient ``dL/dh`` has pointed across the boundary for two consecutive
probes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .continuous_evaluation import continuous_loss, continuous_scene_to_tensors
from .continuous_renderer import (
    ContinuousRenderConfig,
    ContinuousSceneTensors,
    primitives_from_tensors,
    render_rays_continuous,
)
from .continuous_types import H_MIN, H_SURFACE, H_VOLUME, ContinuousScene
from .thickness_schedules import thickness_from_raw_torch, raw_from_thickness
from .types import GroundTruth

TWO_PI = 2.0 * np.pi

METHOD_SPECS: dict[str, dict[str, Any]] = {
    "FixedSurface": {"thickness": "fixed", "h": H_SURFACE, "renderer": "fast"},
    "FixedVolume": {"thickness": "fixed", "h": H_VOLUME, "renderer": "fast"},
    "HardTypeExchange": {"thickness": "discrete", "renderer": "fast"},
    "ContinuousThickness": {"thickness": "learnable", "renderer": "fast"},
    "OracleContinuous": {"thickness": "learnable", "renderer": "exact"},
}
METHODS: tuple[str, ...] = tuple(METHOD_SPECS)


@dataclass
class ContinuousOptimConfig:
    iterations: int = 20
    lr_center: float = 1e-2
    lr_normal: float = 1e-2
    lr_scale: float = 2e-2
    lr_omega: float = 5e-2
    lr_thickness: float = 2e-2
    lr_color: float = 5e-2
    w_color: float = 1.0
    w_depth: float = 0.25
    w_normal: float = 0.05
    h_min: float = H_MIN
    h_max: float = 0.25
    thickness_mapping: str = "softplus"   # "softplus" (h_min + softplus) or "identity"
    grad_clip: float = 1.0
    exchange_every: int = 5
    exchange_after: int = 0
    exchange_patience: int = 1
    exchange_threshold: float = 0.0
    dtype: str = "float64"

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


class TorchContinuousScene:
    """Differentiable parameterisation; ``h`` is the only method-dependent part."""

    def __init__(self, scene: ContinuousScene, method: str, cfg: ContinuousOptimConfig,
                 dtype: torch.dtype = torch.float64) -> None:
        if method not in METHOD_SPECS:
            raise ValueError(f"unknown method {method!r}")
        self.method = method
        self.cfg = cfg
        self.dtype = dtype
        n = scene.n_primitives
        prims = scene.primitives

        def t(values: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(np.asarray(values, dtype=np.float64), dtype=dtype)

        self.center = torch.nn.Parameter(t(np.stack([p.center for p in prims])).reshape(n, 3))
        self.normal = torch.nn.Parameter(t(np.stack([p.normal for p in prims])).reshape(n, 3))
        self.tangent_u = t(np.stack([p.tangent_u for p in prims])).reshape(n, 3)   # fixed frame reference
        self.log_scale_u = torch.nn.Parameter(t(np.log([p.scale_u for p in prims])))
        self.log_scale_v = torch.nn.Parameter(t(np.log([p.scale_v for p in prims])))
        omega0 = np.array([p.omega for p in prims], dtype=np.float64)
        self.raw_omega = torch.nn.Parameter(t(_inv_softplus(omega0)))
        self.color = torch.nn.Parameter(t(np.stack([p.color for p in prims])).reshape(n, 3))

        spec = METHOD_SPECS[method]
        self.thickness_mode = spec["thickness"]
        self.renderer_mode = spec["renderer"]
        raw_h = np.array([raw_from_thickness(p.thickness, cfg.h_min) for p in prims], dtype=np.float64)
        if self.thickness_mode == "learnable":
            if cfg.thickness_mapping == "identity":
                raw_h = np.array([p.thickness for p in prims], dtype=np.float64)
            self.raw_h = torch.nn.Parameter(t(raw_h))
            self._h_fixed = None
        elif self.thickness_mode == "fixed":
            self.raw_h = torch.nn.Parameter(t(raw_h), requires_grad=False)
            self._h_fixed = torch.as_tensor(np.full(n, float(spec["h"])), dtype=dtype)
        else:  # discrete: bits map to {H_SURFACE, H_VOLUME}
            # log-space midpoint: the discrete type must be chosen from the
            # *initial* thickness only (no target information is used)
            mid = 0.5 * (np.log(H_SURFACE) + np.log(H_VOLUME))
            bits = np.asarray([np.log(max(p.thickness, 1e-12)) > mid for p in prims])
            h_discrete = np.where(bits, H_VOLUME, H_SURFACE).astype(np.float64)
            self.raw_h = torch.nn.Parameter(t(np.array(
                [raw_from_thickness(v, cfg.h_min) for v in h_discrete], dtype=np.float64,
            )), requires_grad=False)
            self._h_fixed = torch.as_tensor(h_discrete, dtype=dtype)
        self.exchange_history: np.ndarray | None = None
        self.exchange_counts: np.ndarray = np.zeros(n, dtype=np.int64)
        self.exchange_flips = 0
        self.exchange_probes = 0

    # ---- parameterisation -------------------------------------------
    def thickness_values(self) -> torch.Tensor:
        if self.thickness_mode == "learnable":
            if self.cfg.thickness_mapping == "identity":
                # ablation: no softplus floor, just a hard clamp
                return torch.clamp(self.raw_h, self.cfg.h_min, self.cfg.h_max)
            return thickness_from_raw_torch(self.raw_h, self.cfg.h_min, self.cfg.h_max)
        if self._h_fixed is None:
            raise RuntimeError("fixed thickness not initialised")
        if self.thickness_mode == "discrete":
            # straight-through: the value stays discrete, but dL/dh is available
            # so that the type-exchange rule can probe the continuous direction
            return self._h_fixed + (self.raw_h - self.raw_h.detach())
        return self._h_fixed

    def tensors(self) -> ContinuousSceneTensors:
        n = self.center.shape[0]
        su = torch.clamp(torch.exp(self.log_scale_u), 1e-4, 0.5)
        sv = torch.clamp(torch.exp(self.log_scale_v), 1e-4, 0.5)
        omega = torch.nn.functional.softplus(self.raw_omega) + 1e-4
        tau = omega * TWO_PI * su * sv
        h = self.thickness_values()
        # re-orthonormalise the frame around the (learnable) normal
        normal = self.normal / torch.clamp(torch.linalg.norm(self.normal, dim=1, keepdim=True), min=1e-12)
        u = self.tangent_u - (self.tangent_u * normal).sum(dim=1, keepdim=True) * normal
        u = u / torch.clamp(torch.linalg.norm(u, dim=1, keepdim=True), min=1e-12)
        v = torch.cross(normal, u, dim=1)
        v = v / torch.clamp(torch.linalg.norm(v, dim=1, keepdim=True), min=1e-12)
        color = torch.clamp(self.color, 0.0, 1.0)
        return ContinuousSceneTensors(
            center=self.center, tangent_u=u, tangent_v=v, normal=normal,
            scale_u=su, scale_v=sv, thickness=h, integrated_density=tau,
            color=color, primitive_ids=np.arange(n, dtype=np.int64),
        )

    def scene(self, name: str = "trained", rays: list | None = None) -> ContinuousScene:
        return primitives_from_tensors(self.tensors().detach(), name=name, rays=rays)

    def parameters(self) -> list[torch.nn.Parameter]:
        params = [self.center, self.normal, self.log_scale_u, self.log_scale_v,
                  self.raw_omega, self.color]
        if self.thickness_mode == "learnable":
            params.append(self.raw_h)
        return params

    def param_summary(self) -> dict[str, int]:
        return {name: int(getattr(self, name).numel()) for name in
                ("center", "normal", "log_scale_u", "log_scale_v", "raw_omega", "color")
                } | {"thickness": int(self.tensors().thickness.numel())}

    # ---- type exchange (HardTypeExchange only) ----------------------
    def exchange_types(self, threshold: float = 1e-4, patience: int = 1) -> int:
        """Flip discrete type bits whose probe gradient crossed the boundary."""
        if self.thickness_mode != "discrete":
            return 0
        n = self.center.shape[0]
        h = self._h_fixed.detach().clone()
        bit_volume = (h > 0.5 * (H_SURFACE + H_VOLUME)).to(torch.float64)
        sign = torch.sign(self.raw_h.grad if self.raw_h.grad is not None else torch.zeros(n, dtype=self.dtype))
        if self.exchange_history is None:
            self.exchange_history = np.zeros(n, dtype=np.float64)
            self.exchange_counts = np.zeros(n, dtype=np.int64)
        flips = 0
        for i in range(n):
            s = float(sign[i])
            if s != 0.0 and np.sign(self.exchange_history[i]) == np.sign(s):
                self.exchange_counts[i] += 1
            else:
                self.exchange_counts[i] = 1 if s != 0.0 else 0
            self.exchange_history[i] = s
            if s == 0.0 or abs(s) < threshold or self.exchange_counts[i] < int(patience):
                continue
            # surface -> volume when increasing h lowers the loss, and vice versa
            if bit_volume[i] == 0.0 and s < 0.0:
                bit_volume[i] = 1.0
                flips += 1
            elif bit_volume[i] == 1.0 and s > 0.0:
                bit_volume[i] = 0.0
                flips += 1
        if flips:
            new_h = np.where(bit_volume.numpy() > 0.5, H_VOLUME, H_SURFACE)
            self._h_fixed = torch.as_tensor(new_h, dtype=self.dtype)
            self.exchange_flips += int(flips)
        return int(flips)


def _inv_softplus(values: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(values, dtype=np.float64), 1e-12, None)
    return np.where(v > 30.0, v, np.log(np.expm1(v)))


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
@dataclass
class ContinuousTrainResult:
    method: str
    renderer_mode: str
    iterations_planned: int = 0
    iterations_run: int = 0
    wall_seconds: float = 0.0
    losses: list[float] = field(default_factory=list)
    loss_parts: list[dict[str, float]] = field(default_factory=list)
    thickness_trajectory: list[dict[str, Any]] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    n_quadrature_total: float = 0.0
    diverged: bool = False
    exchange_flips: int = 0
    exchange_probes: int = 0
    final_scene: ContinuousScene | None = None
    final_loss: float = float("nan")

    def to_row(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "renderer_mode": self.renderer_mode,
            "iterations_planned": int(self.iterations_planned),
            "iterations_run": int(self.iterations_run),
            "wall_seconds": float(self.wall_seconds),
            "final_loss": float(self.final_loss),
            "loss_first": float(self.losses[0]) if self.losses else float("nan"),
            "loss_min": float(np.min(self.losses)) if self.losses else float("nan"),
            "n_quadrature_total": float(self.n_quadrature_total),
            "diverged": bool(self.diverged),
            "exchange_flips": int(self.exchange_flips),
            "exchange_probes": int(self.exchange_probes),
            "grad_norm_mean": float(np.mean(self.grad_norms)) if self.grad_norms else float("nan"),
            "grad_norm_max": float(np.max(self.grad_norms)) if self.grad_norms else float("nan"),
        }


def train_continuous(
    init_scene: ContinuousScene,
    target_scene: ContinuousScene,
    batch: Any,
    gt_tensors: dict[str, torch.Tensor],
    cfg: ContinuousOptimConfig,
    render_cfg: ContinuousRenderConfig,
    method: str,
    *,
    seed: int = 0,
    shape: tuple[int, int] | None = None,
    eval_every: int = 0,
    verbose: bool = False,
) -> ContinuousTrainResult:
    """Train one method; the optimiser/schedule/loss are identical by construction."""
    params = TorchContinuousScene(init_scene, method, cfg)
    opt = torch.optim.Adam(
        [
            {"params": [p for p in (params.center, params.normal)], "lr": cfg.lr_center},
            {"params": [params.log_scale_u, params.log_scale_v], "lr": cfg.lr_scale},
            {"params": [params.raw_omega], "lr": cfg.lr_omega},
            {"params": [params.color], "lr": cfg.lr_color},
        ]
        + ([{"params": [params.raw_h], "lr": cfg.lr_thickness}]
           if params.thickness_mode == "learnable" else [])
    )
    render_mode = params.renderer_mode
    run_cfg = ContinuousRenderConfig(**{**render_cfg.as_dict(), "mode": render_mode})
    n_iter = int(cfg.iterations)
    result = ContinuousTrainResult(method=method, renderer_mode=render_mode,
                                   iterations_planned=n_iter)
    if shape is None:
        shape = target_scene.image_shape()
    start = time.perf_counter()
    snapshot: dict[str, torch.Tensor] | None = None

    for it in range(n_iter):
        opt.zero_grad(set_to_none=True)
        st = params.tensors()
        out = render_rays_continuous(batch, st, run_cfg)
        loss, parts = continuous_loss(out, gt_tensors, run_cfg, shape=shape,
                                      w_color=cfg.w_color, w_depth=cfg.w_depth,
                                      w_normal=cfg.w_normal)
        if not torch.isfinite(loss):
            result.diverged = True
            if snapshot is not None:
                _restore(params, snapshot)
            break
        snapshot = _snapshot(params)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params.parameters(), cfg.grad_clip)
        opt.step()

        # NaN guard on the *parameters* (the loss can be finite with exploding params)
        with torch.no_grad():
            bad = any(not torch.all(torch.isfinite(p)).item() for p in params.parameters())
        if bad:
            result.diverged = True
            if snapshot is not None:
                _restore(params, snapshot)
            break

        result.losses.append(float(loss.detach()))
        result.loss_parts.append(parts)
        result.grad_norms.append(float(grad_norm))
        result.n_quadrature_total += float(out.n_quadrature.sum())
        h_now = params.thickness_values().detach().cpu().numpy()
        result.thickness_trajectory.append({
            "iteration": it + 1,
            "h_mean": float(h_now.mean()),
            "h_median": float(np.median(h_now)),
            "h_min": float(h_now.min()),
            "h_max": float(h_now.max()),
            "h_log_std": float(np.std(np.log(h_now))),
            "t_floor": float(np.mean(h_now <= 10.0 * cfg.h_min)),
            "t_cap": float(np.mean(h_now >= 0.9 * cfg.h_max)),
        })
        result.iterations_run = it + 1

        # HardTypeExchange: probe dL/dh and flip bits every ``exchange_every`` steps
        if params.thickness_mode == "discrete" and it >= cfg.exchange_after \
                and (it + 1) % max(int(cfg.exchange_every), 1) == 0:
            probe_loss, _ = _probe_thickness_gradient(params, batch, gt_tensors, run_cfg, shape, cfg)
            result.exchange_probes += 1
            if probe_loss is not None:
                result.exchange_flips += params.exchange_types(
                    threshold=float(cfg.exchange_threshold),
                    patience=int(cfg.exchange_patience),
                )
            params.raw_h.grad = None
            params.raw_h.requires_grad_(False)
        if verbose and (it + 1) % 10 == 0:
            print(f"  [{method}] it={it + 1} loss={result.losses[-1]:.4f} "
                  f"h_med={h_now.mean():.4f}", flush=True)

    result.wall_seconds = time.perf_counter() - start
    result.final_scene = params.scene(name=f"{method}_final", rays=list(init_scene.rays))
    result.final_loss = float(result.losses[-1]) if result.losses else float("nan")
    return result


def _snapshot(params: TorchContinuousScene) -> dict[str, torch.Tensor]:
    out = {}
    for name in ("center", "normal", "log_scale_u", "log_scale_v", "raw_omega", "color", "raw_h"):
        out[name] = getattr(params, name).detach().clone()
    return out


def _restore(params: TorchContinuousScene, snapshot: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, value in snapshot.items():
            getattr(params, name).copy_(value)


def _probe_thickness_gradient(
    params: TorchContinuousScene, batch: Any, gt_tensors: dict[str, torch.Tensor],
    run_cfg: ContinuousRenderConfig, shape: tuple[int, int], cfg: ContinuousOptimConfig,
) -> tuple[float | None, torch.Tensor | None]:
    """One extra forward/backward to obtain ``dL/draw_h`` for the exchange rule."""
    if params.exchange_probes >= 10_000:  # pragma: no cover - safety valve
        return None, None
    params.raw_h.requires_grad_(True)
    params.raw_h.grad = None
    st = params.tensors()
    out = render_rays_continuous(batch, st, run_cfg)
    loss, _ = continuous_loss(out, gt_tensors, run_cfg, shape=shape,
                              w_color=cfg.w_color, w_depth=cfg.w_depth, w_normal=cfg.w_normal)
    if not torch.isfinite(loss):
        params.raw_h.requires_grad_(False)
        return None, None
    loss.backward()
    grad = params.raw_h.grad.detach().clone() if params.raw_h.grad is not None else None
    return float(loss.detach()), grad


# --------------------------------------------------------------------------- #
# convenience: ground truth for a target scene
# --------------------------------------------------------------------------- #
def target_ground_truth(target_scene: ContinuousScene, render_cfg: ContinuousRenderConfig) -> GroundTruth:
    from .continuous_renderer import continuous_ground_truth

    return continuous_ground_truth(target_scene, render_cfg)


def gradient_signature(
    scene: ContinuousScene, target_scene: ContinuousScene, render_cfg: ContinuousRenderConfig,
    method: str, cfg: ContinuousOptimConfig, *, seed: int = 0,
) -> dict[str, Any]:
    """Gradient of the training loss at ``scene`` for a given method (Phase 25/26)."""
    from .render_core import RayBatch
    from .continuous_evaluation import continuous_gt_tensors, continuous_ground_truth

    gt = continuous_ground_truth(target_scene, render_cfg)
    gt_tensors = continuous_gt_tensors(gt)
    batch = RayBatch.from_rays(scene.rays, None)
    params = TorchContinuousScene(scene, method, cfg)
    for p in params.parameters():
        p.grad = None
    st = params.tensors()
    run_cfg = ContinuousRenderConfig(**{**render_cfg.as_dict(),
                                        "mode": METHOD_SPECS[method]["renderer"]})
    out = render_rays_continuous(batch, st, run_cfg)
    loss, parts = continuous_loss(out, gt_tensors, render_cfg, shape=scene.image_shape())
    loss.backward()
    grads = {}
    for name in ("center", "normal", "log_scale_u", "log_scale_v", "raw_omega", "color", "raw_h"):
        p = getattr(params, name)
        grads[name] = np.zeros(0) if (p.grad is None) else p.grad.detach().cpu().numpy().copy()
    return {
        "loss": float(loss.detach()),
        "parts": parts,
        "grads": grads,
        "thickness": params.thickness_values().detach().cpu().numpy().copy(),
        "method_rendered_with": METHOD_SPECS[method]["renderer"],
    }


__all__ = [
    "METHOD_SPECS", "METHODS", "ContinuousOptimConfig", "TorchContinuousScene",
    "ContinuousTrainResult", "train_continuous", "target_ground_truth", "gradient_signature",
]
