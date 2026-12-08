"""Small-scale inverse optimisation (Phase 3) with PyTorch CPU autograd.

The same differentiable renderer is used for the fast, oracle and adaptive
paths, so the only difference between the three training runs is the
compositing model itself - not the optimiser, the parameterisation or the
schedule.

Parameters are kept *unconstrained* and mapped to valid primitives in the
forward pass:

===================================  ==========================================
raw parameter                        mapping
===================================  ==========================================
``g_mean``                           identity
``g_log_scale``                      ``cov = diag(exp(2 * log_scale))``
``g_opacity``                        ``sigmoid``
``g_color``                          ``clamp(0, 1)``
``s_center``                         identity
``s_log_scale_u`` / ``s_log_scale_v`` ``exp``
``s_normal``                         ``normalize`` (surfel frame rebuilt)
``s_opacity``                        ``sigmoid``
``s_color``                          ``clamp(0, 1)``
===================================  ==========================================
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch

from .buffers import depth_valid_mask, normal_valid_mask
from .gaussian_math import covariance_from_scale_rotation
from .losses import torch_color_l1, torch_depth_l1, torch_normal_cosine
from .render_core import RayBatch, RenderConfig, SceneTensors, render_rays
from .types import Gaussian3D, GroundTruth, Scene, Surfel2D

EPS = 1e-8


# --------------------------------------------------------------------------- #
@dataclass
class OptimConfig:
    iterations: int = 40
    lr_center: float = 1e-2
    lr_scale: float = 2e-2
    lr_opacity: float = 5e-2
    lr_color: float = 5e-2
    lr_normal: float = 2e-2
    w_color: float = 1.0
    w_depth: float = 0.25
    w_normal: float = 0.05
    reg_scale: float = 1e-3
    reg_opacity: float = 1e-3
    dtype: str = "float64"

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


class TorchScene:
    """Differentiable parameterisation of a scene."""

    def __init__(self, scene: Scene, dtype: str = "float64") -> None:
        self.dtype = torch.float64 if dtype == "float64" else torch.float32
        gs, ss = scene.gaussians_3d, scene.surfels_2d
        self.n_gaussians = len(gs)
        self.n_surfels = len(ss)
        self.n_primitives = self.n_gaussians + self.n_surfels
        t = lambda v: torch.as_tensor(np.asarray(v, dtype=np.float64), dtype=self.dtype)

        if gs:
            self.g_mean = torch.nn.Parameter(t(np.stack([g.mean for g in gs])))
            self.g_log_scale = torch.nn.Parameter(
                t(np.log(np.stack([g.scales for g in gs])))
            )
            self.g_opacity = torch.nn.Parameter(
                t(_inv_sigmoid(np.array([g.opacity for g in gs])))
            )
            self.g_color = torch.nn.Parameter(t(np.stack([g.color[0] for g in gs])))
        else:
            for name, shape in (
                ("g_mean", (0, 3)),
                ("g_log_scale", (0, 3)),
                ("g_opacity", (0,)),
                ("g_color", (0, 3)),
            ):
                setattr(self, name, torch.nn.Parameter(torch.zeros(shape, dtype=self.dtype)))
        if ss:
            self.s_center = torch.nn.Parameter(t(np.stack([s.center for s in ss])))
            self.s_log_scale_u = torch.nn.Parameter(
                t(np.log(np.array([s.scale_u for s in ss])))
            )
            self.s_log_scale_v = torch.nn.Parameter(
                t(np.log(np.array([s.scale_v for s in ss])))
            )
            self.s_normal = torch.nn.Parameter(t(np.stack([s.normal for s in ss])))
            self.s_opacity = torch.nn.Parameter(
                t(_inv_sigmoid(np.array([s.opacity for s in ss])))
            )
            self.s_color = torch.nn.Parameter(t(np.stack([s.color for s in ss])))
        else:
            for name, shape in (
                ("s_center", (0, 3)),
                ("s_log_scale_u", (0,)),
                ("s_log_scale_v", (0,)),
                ("s_normal", (0, 3)),
                ("s_opacity", (0,)),
                ("s_color", (0, 3)),
            ):
                setattr(self, name, torch.nn.Parameter(torch.zeros(shape, dtype=self.dtype)))

    # ------------------------------------------------------------------ #
    def parameters(self) -> list[torch.nn.Parameter]:
        names = (
            "g_mean",
            "g_log_scale",
            "g_opacity",
            "g_color",
            "s_center",
            "s_log_scale_u",
            "s_log_scale_v",
            "s_normal",
            "s_opacity",
            "s_color",
        )
        return [getattr(self, n) for n in names]

    def param_summary(self) -> dict[str, Any]:
        out = {}
        for name in ("g_mean", "g_log_scale", "g_opacity", "g_color",
                     "s_center", "s_log_scale_u", "s_log_scale_v", "s_normal",
                     "s_opacity", "s_color"):
            tensor = getattr(self, name)
            out[name] = tuple(int(v) for v in tensor.shape)
        return out

    def scene_tensors(self) -> SceneTensors:
        n_g, n_s = self.n_gaussians, self.n_surfels
        log_scale = torch.clamp(self.g_log_scale, -6.0, -0.7)
        scale = torch.exp(log_scale)
        sinv = torch.diag_embed(torch.exp(-2.0 * log_scale))
        ref_len = torch.clamp(scale.max(dim=1).values, min=1e-4) if n_g else scale.new_zeros(0)
        opacity_g = torch.sigmoid(torch.clamp(self.g_opacity, -12.0, 6.0))
        color_g = torch.clamp(self.g_color, 0.0, 1.0)
        mean = torch.clamp(self.g_mean, -6.0, 6.0)

        if n_s:
            n = self.s_normal / torch.clamp(
                torch.linalg.norm(self.s_normal, dim=1, keepdim=True), min=EPS
            )
            ref_y = torch.zeros_like(n)
            ref_y[:, 1] = 1.0
            ref_x = torch.zeros_like(n)
            ref_x[:, 0] = 1.0
            use_y = (n[:, 1].abs() < 0.9)[:, None]
            ref = torch.where(use_y, ref_y, ref_x)
            u = torch.cross(n, ref, dim=1)
            u = u / torch.clamp(torch.linalg.norm(u, dim=1, keepdim=True), min=EPS)
            v = torch.cross(n, u, dim=1)
            centers = torch.clamp(self.s_center, -6.0, 6.0)
            su = torch.exp(torch.clamp(self.s_log_scale_u, -6.0, -0.7))
            sv = torch.exp(torch.clamp(self.s_log_scale_v, -6.0, -0.7))
            sop = torch.sigmoid(torch.clamp(self.s_opacity, -12.0, 6.0))
            scol = torch.clamp(self.s_color, 0.0, 1.0)
        else:
            n = u = v = centers = torch.zeros((0, 3), dtype=self.dtype)
            su = sv = sop = scale.new_zeros(0)
            scol = torch.zeros((0, 3), dtype=self.dtype)

        return SceneTensors(
            mu=mean,
            sinv=sinv,
            opacity=opacity_g,
            ref_len=ref_len,
            color=color_g,
            surf_center=centers,
            surf_u=u,
            surf_v=v,
            surf_n=n,
            surf_scale_u=su,
            surf_scale_v=sv,
            surf_opacity=sop,
            surf_color=scol,
            surf_grazing=scale.new_zeros(n_s),
            gaussian_ids=np.arange(n_g),
            surfel_ids=np.arange(n_s) + n_g,
            dtype=self.dtype,
        )

    def to_scene(self, rays: list | None = None, name: str = "") -> Scene:
        """Detached NumPy copy usable with the non-differentiable renderers."""
        with torch.no_grad():
            st = self.scene_tensors()
            scale = torch.exp(torch.clamp(self.g_log_scale, -6.0, -0.7)).numpy()
            mu = st.mu.detach().numpy()
            op = st.opacity.detach().numpy()
            col = st.color.detach().numpy()
            gaussians = [
                Gaussian3D(
                    mean=mu[i],
                    covariance=covariance_from_scale_rotation(scale[i]),
                    opacity=float(op[i]),
                    color=col[i],
                    primitive_id=i,
                )
                for i in range(self.n_gaussians)
            ]
            st = self.scene_tensors()
            sn = st.surf_n.detach().numpy()
            su = st.surf_u.detach().numpy()
            sv = st.surf_v.detach().numpy()
            centers = st.surf_center.detach().numpy()
            s_su = st.surf_scale_u.detach().numpy()
            s_sv = st.surf_scale_v.detach().numpy()
            s_op = st.surf_opacity.detach().numpy()
            s_col = st.surf_color.detach().numpy()
            surfels = [
                Surfel2D(
                    center=centers[i],
                    tangent_u=su[i],
                    tangent_v=sv[i],
                    scale_u=float(s_su[i]),
                    scale_v=float(s_sv[i]),
                    opacity=float(s_op[i]),
                    color=s_col[i],
                    primitive_id=self.n_gaussians + i,
                    normal=sn[i],
                )
                for i in range(self.n_surfels)
            ]
        return Scene(gaussians_3d=gaussians, surfels_2d=surfels, rays=list(rays or []), name=name)

    def displacement(self, reference: "TorchScene") -> dict[str, float]:
        """Mean absolute parameter displacement versus a reference parameterisation."""
        with torch.no_grad():
            return {
                "center": float((self.g_mean - reference.g_mean).abs().mean().item()),
                "gaussian_scale_log": float(
                    (self.g_log_scale - reference.g_log_scale).abs().mean().item()
                ),
                "opacity_logit": float((self.g_opacity - reference.g_opacity).abs().mean().item()),
                "color": float((self.g_color - reference.g_color).abs().mean().item()),
                "surfel_center": float((self.s_center - reference.s_center).abs().mean().item())
                if self.n_surfels
                else 0.0,
                "surfel_normal": float((self.s_normal - reference.s_normal).abs().mean().item())
                if self.n_surfels
                else 0.0,
            }


def _inv_sigmoid(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


# --------------------------------------------------------------------------- #
# image helpers (torch)
# --------------------------------------------------------------------------- #
def _image_from_rays(values: torch.Tensor, pixel_ids: np.ndarray, shape: tuple[int, int]) -> torch.Tensor:
    """Scatter per-ray tensors ``(R, ...)`` into an image ``(H, W, ...)``."""
    h, w = shape
    idx = torch.as_tensor(pixel_ids[:, 0] * w + pixel_ids[:, 1], dtype=torch.long)
    flat = values.reshape(values.shape[0], -1)
    out = flat.new_zeros((h * w, flat.shape[1]))
    out = out.index_copy(0, idx, flat)
    return out.reshape((h, w) + values.shape[1:])


def gt_tensors(gt: GroundTruth, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {
        "color": torch.as_tensor(gt.color, dtype=dtype),
        "depth": torch.as_tensor(gt.depth, dtype=dtype),
        "normal": torch.as_tensor(gt.normal, dtype=dtype),
        "transmittance": torch.as_tensor(gt.transmittance, dtype=dtype),
        "depth_mask": torch.as_tensor(depth_valid_mask(gt), dtype=torch.bool),
        "normal_mask": torch.as_tensor(normal_valid_mask(gt), dtype=torch.bool),
    }


# --------------------------------------------------------------------------- #
# losses / gradients
# --------------------------------------------------------------------------- #
def compute_loss(
    params: TorchScene,
    batch: RayBatch,
    mode: str,
    cfg: RenderConfig,
    gt: dict[str, torch.Tensor],
    ocfg: OptimConfig,
    shape: tuple[int, int],
    *,
    render_fn: Callable[[SceneTensors, RayBatch], Any] | None = None,
    depth_field: str = "native",
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    """Training loss.

    ``render_fn`` lets a caller swap the renderer (used by the budgeted /
    equal-budget experiments); ``depth_field="center"`` trains every renderer
    against the *unified* CENTER_PROXY depth convention instead of each
    renderer's native depth definition.
    """
    st = params.scene_tensors()
    if render_fn is None:
        out = render_rays(Scene(), batch, mode, cfg, tensors=st)  # type: ignore[arg-type]
        depth_tensor = out.depth
    else:
        out = render_fn(st, batch)
        depth_tensor = getattr(out, "depth", None)
    if depth_field == "center":
        depth_center = getattr(out, "depth_center", None)
        if depth_center is not None:
            depth_tensor = depth_center
    color = _image_from_rays(out.color, batch.pixel_ids, shape)
    depth = _image_from_rays(depth_tensor, batch.pixel_ids, shape)
    normal = _image_from_rays(out.normal, batch.pixel_ids, shape)
    l_color = torch_color_l1(color, gt["color"])
    l_depth = torch_depth_l1(depth, gt["depth"], gt["depth_mask"])
    l_normal = torch_normal_cosine(normal, gt["normal"], gt["normal_mask"])
    reg = ocfg.reg_scale * (params.g_log_scale.pow(2).mean() if params.n_gaussians else color.new_zeros(()))
    reg = reg + ocfg.reg_opacity * (params.g_opacity.pow(2).mean() if params.n_gaussians else color.new_zeros(()))
    loss = ocfg.w_color * l_color + ocfg.w_depth * l_depth + ocfg.w_normal * l_normal + reg
    return loss, {
        "loss": float(loss.item()),
        "color": float(l_color.item()),
        "depth": float(l_depth.item()),
        "normal": float(l_normal.item()),
        "reg": float(reg.item()),
    }, color


def gradient_vector(
    params: TorchScene,
    batch: RayBatch,
    mode: str,
    cfg: RenderConfig,
    gt: dict[str, torch.Tensor],
    ocfg: OptimConfig,
    shape: tuple[int, int],
) -> dict[str, torch.Tensor]:
    """Loss gradient w.r.t. every raw parameter block."""
    for p in params.parameters():
        if p.grad is not None:
            p.grad = None
    loss, _, _ = compute_loss(params, batch, mode, cfg, gt, ocfg, shape)
    loss.backward()
    grads = {}
    for name in ("g_mean", "g_log_scale", "g_opacity", "g_color",
                 "s_center", "s_log_scale_u", "s_log_scale_v", "s_normal",
                 "s_opacity", "s_color"):
        tensor = getattr(params, name)
        grads[name] = (
            tensor.grad.detach().reshape(-1).clone()
            if tensor.grad is not None
            else torch.zeros(tensor.numel(), dtype=tensor.dtype)
        )
    return grads


def gradient_cosine(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    fa = torch.cat([a[k] for k in sorted(a)])
    fb = torch.cat([b[k] for k in sorted(b)])
    if fa.numel() == 0:
        return float("nan")
    cos = torch.dot(fa, fb) / (torch.linalg.norm(fa) * torch.linalg.norm(fb) + 1e-20)
    return float(cos.item())


def gradient_norm(grads: dict[str, torch.Tensor]) -> float:
    return float(torch.cat([grads[k] for k in sorted(grads)]).norm().item())


def gradient_dispersion(grads: dict[str, torch.Tensor]) -> float:
    """Variance of the per-primitive opacity gradient (heterogeneity of the signal)."""
    g = grads["g_opacity"]
    if g.numel() < 2:
        return 0.0
    return float(g.var(unbiased=True).item())


# --------------------------------------------------------------------------- #
# training loop
# --------------------------------------------------------------------------- #
@dataclass
class TrainResult:
    history: list[dict[str, float]] = field(default_factory=list)
    final_loss: float = float("nan")
    grad_norm_mean: float = float("nan")
    grad_norm_std: float = float("nan")
    grad_dispersion_mean: float = float("nan")
    grad_oracle_cosine: float = float("nan")
    grad_adaptive_cosine: float = float("nan")
    elapsed: float = 0.0
    iterations_run: int = 0
    wall_seconds: float = 0.0
    diverged: bool = False
    final_params: TorchScene | None = None


def train(
    init_scene: Scene,
    batch: RayBatch,
    mode: str,
    cfg: RenderConfig,
    gt: dict[str, torch.Tensor],
    ocfg: OptimConfig,
    shape: tuple[int, int],
    log_every: int = 0,
    *,
    render_fn: Callable[[SceneTensors, RayBatch], Any] | None = None,
    depth_field: str = "native",
    max_wall_seconds: float | None = None,
    iterations: int | None = None,
) -> TrainResult:
    params = TorchScene(init_scene, dtype=ocfg.dtype)
    opt = torch.optim.Adam(
        [
            {"params": [params.g_mean, params.s_center], "lr": ocfg.lr_center},
            {"params": [params.g_log_scale, params.s_log_scale_u, params.s_log_scale_v], "lr": ocfg.lr_scale},
            {"params": [params.g_opacity, params.s_opacity], "lr": ocfg.lr_opacity},
            {"params": [params.g_color, params.s_color], "lr": ocfg.lr_color},
            {"params": [params.s_normal], "lr": ocfg.lr_normal},
        ]
    )
    result = TrainResult()
    started = time.time()
    n_iterations = int(iterations if iterations is not None else ocfg.iterations)
    for it in range(n_iterations):
        if max_wall_seconds is not None and (time.time() - started) >= float(max_wall_seconds):
            break
        opt.zero_grad(set_to_none=True)
        loss, parts, _ = compute_loss(
            params, batch, mode, cfg, gt, ocfg, shape,
            render_fn=render_fn, depth_field=depth_field,
        )
        if not torch.isfinite(loss):
            result.diverged = True
            break
        loss.backward()
        for p in params.parameters():
            if p.grad is not None:
                torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
        torch.nn.utils.clip_grad_norm_(
            [p for p in params.parameters() if p.grad is not None], max_norm=1.0
        )
        grad_total = torch.cat(
            [p.grad.reshape(-1).clone() for p in params.parameters() if p.grad is not None]
        )
        g_norm = float(grad_total.norm().item())
        g_disp = gradient_dispersion(
            {n: (getattr(params, n).grad if getattr(params, n).grad is not None else torch.zeros(1))
             for n in ("g_opacity",)}
        )
        snapshot = [p.detach().clone() for p in params.parameters()]
        opt.step()
        if not all(torch.isfinite(p).all() for p in params.parameters()):
            with torch.no_grad():
                for p, s in zip(params.parameters(), snapshot):
                    p.copy_(s)
            result.diverged = True
            break
        row = {
            "iteration": it,
            "loss": parts["loss"],
            "color": parts["color"],
            "depth": parts["depth"],
            "normal": parts["normal"],
            "grad_norm": g_norm,
            "grad_dispersion": g_disp,
        }
        result.history.append(row)
        if log_every and it % log_every == 0:
            print(f"    it={it:03d} loss={parts['loss']:.4f} gnorm={g_norm:.3e}", flush=True)
    result.final_loss = result.history[-1]["loss"] if result.history else float("nan")
    norms = np.array([h["grad_norm"] for h in result.history])
    result.grad_norm_mean = float(np.mean(norms))
    result.grad_norm_std = float(np.std(norms))
    disp = np.array([h["grad_dispersion"] for h in result.history])
    result.grad_dispersion_mean = float(np.mean(disp))
    result.elapsed = time.time() - started
    result.iterations_run = int(len(result.history))
    result.wall_seconds = float(result.elapsed)
    result.final_params = params
    return result


def evaluate_scene(
    trained: Scene,
    batch: RayBatch,
    cfg: RenderConfig,
    gt: GroundTruth,
    target: Scene,
    shape: tuple[int, int],
    *,
    depth_convention: str = "emission",
) -> dict[str, float]:
    """Evaluate the *parameters* through the oracle renderer (renderer-independent).

    ``depth_convention="center"`` compares CENTER_PROXY depth (prediction and
    reference both recomputed from oracle weights on the same definition), which
    is the fair cross-renderer depth metric of v0.2.
    """
    from .buffers import render_buffers
    from .depth_conventions import oracle_center_proxy_target
    from .metrics import (
        chamfer_distance,
        depth_mae,
        normal_angular_error,
        psnr,
        rgb_mse,
    )

    bufs = render_buffers(trained, "oracle", cfg)
    covered = (1.0 - gt.transmittance) >= 0.05
    dmask = covered & np.isfinite(gt.depth)
    nmask = np.linalg.norm(gt.normal, axis=-1) > 1e-8
    centers_trained = np.array(
        [p.mean for p in trained.gaussians_3d] + [s.center for s in trained.surfels_2d]
    )
    centers_target = np.array(
        [p.mean for p in target.gaussians_3d] + [s.center for s in target.surfels_2d]
    )
    if depth_convention == "center":
        from .types import Scene as _Scene

        ref_center = oracle_center_proxy_target(target, batch, cfg)
        ref_image = np.zeros(shape, dtype=np.float64)
        pred_image = np.zeros(shape, dtype=np.float64)
        rows = batch.pixel_ids[:, 0]
        cols = batch.pixel_ids[:, 1]
        ref_image[rows, cols] = ref_center
        pred_image[rows, cols] = bufs["depth_center"][rows, cols]
        depth_value = depth_mae(pred_image, ref_image, dmask)
    else:
        depth_value = depth_mae(bufs["depth"], gt.depth, dmask)
    return {
        "psnr": psnr(bufs["color"], gt.color),
        "mse": rgb_mse(bufs["color"], gt.color),
        "depth_mae": depth_value,
        "depth_convention": depth_convention,
        "normal_error_deg": normal_angular_error(bufs["normal"], gt.normal, nmask),
        "chamfer": chamfer_distance(centers_trained, centers_target),
        "transmittance_mae": float(np.mean(np.abs(bufs["transmittance"] - gt.transmittance))),
        "surfel_fraction": trained.surfel_fraction,
    }
