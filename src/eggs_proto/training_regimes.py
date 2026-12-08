"""Training regimes for the v0.5 follow-up experiments (Phases 33-35).

The geometry branch and the appearance branch are separated:

* **geometry**: centre, frame/normal, tangent scales, thickness ``h`` and
  integrated density ``tau`` (the same primitives as v0.4);
* **appearance**: only the per-primitive appearance parameters consumed by
  :class:`~eggs_proto.appearance_branch.AppearanceBranch` (constant / SH1 / SH2).

``FixedSurface`` / ``FixedVolume`` / ``HardTypeExchange`` / ``ContinuousThickness``
/ ``OracleContinuous`` keep their v0.4 meaning; the only new degree of freedom is
the appearance mode, plus the choice of *training renderer profile* from
:mod:`eggs_proto.consistent_renderer`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .appearance_branch import Y0, AppearanceBranch
from .consistent_renderer import ConsistentContinuousRenderer
from .continuous_evaluation import scene_points
from .continuous_optimization import METHOD_SPECS
from .continuous_renderer import (
    ContinuousRenderConfig,
    ContinuousSceneTensors,
    primitives_from_tensors,
    render_rays_continuous,
)
from .continuous_types import H_MIN, H_SURFACE, H_VOLUME, ContinuousScene
from .geometry_losses import LossConfig, composite_loss
from .metrics import chamfer_distance, depth_mae, normal_angular_error, psnr, rgb_mse
from .parameter_budget import total_parameter_count
from .renderer_consistency import lpips_status, ssim_rgb
from .thickness_schedules import raw_from_thickness, thickness_from_raw_torch

TWO_PI = 2.0 * np.pi
GEOMETRY_FIELDS = ("center", "normal", "scale_u", "scale_v", "thickness",
                   "integrated_density", "color")


@dataclass
class FollowupConfig:
    iterations: int = 20
    method: str = "ContinuousThickness"
    appearance: str = "constant"
    train_mode: str = "fast"            # fast | fixed_node | adaptive_node
    loss: LossConfig = field(default_factory=LossConfig)
    lr_center: float = 1e-2
    lr_normal: float = 1e-2
    lr_scale: float = 2e-2
    lr_omega: float = 5e-2
    lr_thickness: float = 2e-2
    lr_appearance: float = 5e-2
    h_min: float = H_MIN
    h_max: float = 0.25
    grad_clip: float = 1.0
    depth_field: str = "center"         # center | emission
    exchange_every: int = 5
    exchange_patience: int = 2
    dtype: str = "float64"
    seed: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            **{k: getattr(self, k) for k in self.__dataclass_fields__ if k != "loss"},
            "loss": self.loss.as_dict(),
        }


class FollowupModel:
    """Differentiable geometry + appearance parameterisation."""

    def __init__(
        self,
        scene: ContinuousScene,
        method: str,
        appearance: str,
        cfg: FollowupConfig,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        if method not in METHOD_SPECS:
            raise ValueError(f"unknown method {method!r}")
        self.method = method
        self.cfg = cfg
        self.dtype = dtype
        self.branch = AppearanceBranch(mode=appearance)
        n = scene.n_primitives
        prims = scene.primitives

        def t(values: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(np.asarray(values, dtype=np.float64), dtype=dtype)

        self.center = torch.nn.Parameter(t(np.stack([p.center for p in prims]).reshape(n, 3)))
        self.normal = torch.nn.Parameter(t(np.stack([p.normal for p in prims]).reshape(n, 3)))
        self.tangent_u = t(np.stack([p.tangent_u for p in prims]).reshape(n, 3))
        self.log_scale_u = torch.nn.Parameter(t(np.log([p.scale_u for p in prims])))
        self.log_scale_v = torch.nn.Parameter(t(np.log([p.scale_v for p in prims])))
        omega0 = np.array([p.omega for p in prims], dtype=np.float64)
        self.raw_omega = torch.nn.Parameter(t(_inv_softplus(omega0)))
        colors = np.stack([p.color for p in prims]).reshape(n, 3)
        self.appearance = torch.nn.Parameter(t(self.branch.init_features(colors)))

        spec = METHOD_SPECS[method]
        self.thickness_mode = spec["thickness"]
        raw_h = np.array([raw_from_thickness(p.thickness, cfg.h_min) for p in prims],
                         dtype=np.float64)
        if self.thickness_mode == "learnable":
            self.raw_h = torch.nn.Parameter(t(raw_h))
            self._h_fixed = None
        elif self.thickness_mode == "fixed":
            self.raw_h = torch.nn.Parameter(t(raw_h), requires_grad=False)
            self._h_fixed = torch.as_tensor(np.full(n, float(spec["h"])), dtype=dtype)
        else:  # discrete type bit
            mid = 0.5 * (np.log(H_SURFACE) + np.log(H_VOLUME))
            bits = np.asarray([np.log(max(p.thickness, 1e-12)) > mid for p in prims])
            h_discrete = np.where(bits, H_VOLUME, H_SURFACE).astype(np.float64)
            self.raw_h = torch.nn.Parameter(
                t(np.array([raw_from_thickness(v, cfg.h_min) for v in h_discrete])),
                requires_grad=False,
            )
            self._h_fixed = torch.as_tensor(h_discrete, dtype=dtype)
        self.exchange_history: np.ndarray | None = None
        self.exchange_counts = np.zeros(n, dtype=np.int64)
        self.exchange_flips = 0

    # ---- geometry / appearance --------------------------------------
    def thickness_values(self) -> torch.Tensor:
        if self.thickness_mode == "learnable":
            return thickness_from_raw_torch(self.raw_h, self.cfg.h_min, self.cfg.h_max)
        if self._h_fixed is None:
            raise RuntimeError("thickness not initialised")
        if self.thickness_mode == "discrete":
            return self._h_fixed + (self.raw_h - self.raw_h.detach())
        return self._h_fixed

    def tensors(self) -> ContinuousSceneTensors:
        n = self.center.shape[0]
        su = torch.clamp(torch.exp(self.log_scale_u), 1e-4, 0.5)
        sv = torch.clamp(torch.exp(self.log_scale_v), 1e-4, 0.5)
        omega = torch.nn.functional.softplus(self.raw_omega) + 1e-4
        tau = omega * TWO_PI * su * sv
        normal = self.normal / torch.clamp(
            torch.linalg.norm(self.normal, dim=1, keepdim=True), min=1e-12)
        u = self.tangent_u - (self.tangent_u * normal).sum(dim=1, keepdim=True) * normal
        u = u / torch.clamp(torch.linalg.norm(u, dim=1, keepdim=True), min=1e-12)
        v = torch.cross(normal, u, dim=1)
        v = v / torch.clamp(torch.linalg.norm(v, dim=1, keepdim=True), min=1e-12)
        return ContinuousSceneTensors(
            center=self.center, tangent_u=u, tangent_v=v, normal=normal,
            scale_u=su, scale_v=sv, thickness=self.thickness_values(),
            integrated_density=tau, color=torch.clamp(self.appearance[:, :3] * Y0, 0.0, 1.0),
            primitive_ids=np.arange(n, dtype=np.int64),
        )

    def color_matrix(self, directions: torch.Tensor) -> torch.Tensor:
        """Per-(ray, primitive) colours used by the renderer's gather path.

        For ``appearance="constant"`` the trainer now skips this materialisation
        and lets the renderer read ``tensors().color`` (which is clamped to
        [0, 1]).  Clamping here too keeps the two paths bit-identical even if the
        colour parameters drift outside [0, 1] during optimisation, so evaluation
        (which still uses this matrix) stays consistent with training.
        """
        colors = self.branch.evaluate(self.appearance, directions)
        if self.branch.mode == "constant":
            colors = torch.clamp(colors, 0.0, 1.0)
        return colors

    def scene(self, name: str = "trained", rays: list | None = None) -> ContinuousScene:
        return primitives_from_tensors(self.tensors().detach(), name=name, rays=rays)

    def parameters(self) -> list[torch.nn.Parameter]:
        params = [self.center, self.normal, self.log_scale_u, self.log_scale_v,
                  self.raw_omega, self.appearance]
        if self.thickness_mode == "learnable":
            params.append(self.raw_h)
        return params

    def parameter_counts(self) -> dict[str, int]:
        n = int(self.center.shape[0])
        return {
            "geometry_parameters": total_parameter_count(self.method, "constant", n),
            "appearance_parameters": self.branch.parameter_count(n),
            "total_parameters": total_parameter_count(self.method, self.branch.mode, n),
        }

    # ---- discrete type exchange -------------------------------------
    def exchange_types(self, threshold: float = 0.0, patience: int = 2) -> int:
        if self.thickness_mode != "discrete":
            return 0
        n = self.center.shape[0]
        h = self._h_fixed.detach().clone()
        bit_volume = (h > 0.5 * (H_SURFACE + H_VOLUME)).to(torch.float64)
        grad = self.raw_h.grad
        sign = torch.sign(grad if grad is not None else torch.zeros(n, dtype=self.dtype))
        if self.exchange_history is None:
            self.exchange_history = np.zeros(n, dtype=np.float64)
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
# image helpers
# --------------------------------------------------------------------------- #
def to_images(
    out, shape: tuple[int, int], pixel_ids: np.ndarray
) -> dict[str, torch.Tensor]:
    h, w = shape
    rows = torch.as_tensor(pixel_ids[:, 0], dtype=torch.long)
    cols = torch.as_tensor(pixel_ids[:, 1], dtype=torch.long)

    def image(values: torch.Tensor) -> torch.Tensor:
        img = torch.zeros((h, w, values.shape[-1]), dtype=values.dtype, device=values.device)
        return img.index_put((rows, cols), values)

    return {
        "color": image(out.color),
        "depth_center": image(out.depth_center.unsqueeze(-1)).squeeze(-1),
        "depth_emission": image(out.depth_emission.unsqueeze(-1)).squeeze(-1),
        "normal": image(out.normal),
        "transmittance": image(out.transmittance.unsqueeze(-1)).squeeze(-1),
    }


def gt_tensors(gt: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    def t(name: str) -> torch.Tensor:
        return torch.as_tensor(np.asarray(gt[name], dtype=np.float64), dtype=torch.float64)

    mask_depth = np.asarray(gt["transmittance"], dtype=np.float64)
    mask_depth = (1.0 - mask_depth) >= 0.05
    mask_normal = np.linalg.norm(np.asarray(gt["normal"], dtype=np.float64), axis=-1) > 1e-8
    return {
        "color": t("color"),
        "depth_center": t("depth_center"),
        "depth_emission": t("depth_emission"),
        "normal": t("normal"),
        "transmittance": t("transmittance"),
        "mask_depth": torch.as_tensor(mask_depth),
        "mask_normal": torch.as_tensor(mask_normal),
    }


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
@dataclass
class FollowupResult:
    method: str
    appearance: str
    train_mode: str
    iterations_planned: int = 0
    iterations_run: int = 0
    wall_seconds: float = 0.0
    losses: list[float] = field(default_factory=list)
    loss_parts: list[dict[str, float]] = field(default_factory=list)
    thickness_trajectory: list[dict[str, float]] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    n_quadrature_total: float = 0.0
    diverged: bool = False
    exchange_flips: int = 0
    parameter_counts: dict[str, int] = field(default_factory=dict)
    model: FollowupModel | None = None
    final_loss: float = float("nan")

    def to_row(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "appearance": self.appearance,
            "train_mode": self.train_mode,
            "iterations_planned": int(self.iterations_planned),
            "iterations_run": int(self.iterations_run),
            "wall_seconds": float(self.wall_seconds),
            "final_loss": float(self.final_loss),
            "loss_first": float(self.losses[0]) if self.losses else float("nan"),
            "loss_min": float(np.min(self.losses)) if self.losses else float("nan"),
            "n_quadrature_total": float(self.n_quadrature_total),
            "diverged": bool(self.diverged),
            "exchange_flips": int(self.exchange_flips),
            "grad_norm_mean": float(np.mean(self.grad_norms)) if self.grad_norms else float("nan"),
            "grad_norm_max": float(np.max(self.grad_norms)) if self.grad_norms else float("nan"),
            **self.parameter_counts,
        }


def train_followup(
    init_scene: ContinuousScene,
    target_scene: ContinuousScene,
    batch,
    gt: dict[str, np.ndarray],
    cfg: FollowupConfig,
    renderer: ConsistentContinuousRenderer,
    *,
    shape: tuple[int, int] | None = None,
    verbose: bool = False,
) -> FollowupResult:
    if shape is None:
        shape = target_scene.image_shape()
    model = FollowupModel(init_scene, cfg.method, cfg.appearance, cfg)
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
    targets = gt_tensors(gt)
    result = FollowupResult(
        method=cfg.method, appearance=cfg.appearance, train_mode=cfg.train_mode,
        iterations_planned=int(cfg.iterations), parameter_counts=model.parameter_counts(),
    )
    pixel_ids = batch.pixel_ids if batch.pixel_ids is not None else np.asarray(
        [(i // shape[1], i % shape[1]) for i in range(batch.n_rays)])
    start = time.perf_counter()
    snapshot: dict[str, torch.Tensor] | None = None

    for it in range(int(cfg.iterations)):
        opt.zero_grad(set_to_none=True)
        st = model.tensors()
        # Phase 39 fix: for the constant appearance branch the (R, N, 3) colour
        # matrix is exactly the per-primitive colour already carried by
        # ``st.color`` (basis = Y0 * ones).  Materialising it makes the renderer's
        # gather backward allocate a fresh R*N*3 tensor for every ray chunk: at
        # 10368 rays x 2000 primitives that is ~500 MB per chunk and 20-23 s per
        # iteration on CPU versus 3-6 s when the renderer reads ``st.color``.
        colors = None if cfg.appearance == "constant" else model.color_matrix(batch.direction)
        out = renderer.render_batch(st, batch, cfg.train_mode, color_matrix=colors)
        images = to_images(out, shape, pixel_ids)
        pred_depth = images["depth_center"] if cfg.depth_field == "center" else images["depth_emission"]
        gt_depth = targets["depth_center"] if cfg.depth_field == "center" else targets["depth_emission"]
        view_colors = None
        if cfg.loss.w_view_consistency > 0.0:
            probe_dirs = _probe_directions(batch.direction)
            view_colors = model.color_matrix(probe_dirs)
        loss, parts = composite_loss(
            cfg.loss,
            pred_color=images["color"], gt_color=targets["color"],
            pred_depth=pred_depth, gt_depth=gt_depth, depth_mask=targets["mask_depth"],
            pred_normal=images["normal"], gt_normal=targets["normal"],
            normal_mask=targets["mask_normal"],
            thickness=st.thickness, colors_per_view=view_colors,
        )
        if not torch.isfinite(loss):
            result.diverged = True
            if snapshot is not None:
                _restore(model, snapshot)
            break
        snapshot = _snapshot(model)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        with torch.no_grad():
            bad = any(not torch.all(torch.isfinite(p)).item() for p in model.parameters())
        if bad:
            result.diverged = True
            if snapshot is not None:
                _restore(model, snapshot)
            break

        result.losses.append(float(loss.detach()))
        result.loss_parts.append(parts)
        result.grad_norms.append(float(grad_norm))
        result.n_quadrature_total += float(out.n_quadrature.sum())
        h_now = model.thickness_values().detach().cpu().numpy()
        result.thickness_trajectory.append({
            "iteration": it + 1,
            "h_mean": float(h_now.mean()), "h_median": float(np.median(h_now)),
            "h_log_std": float(np.std(np.log(h_now)),
            ),
            "h_floor_fraction": float(np.mean(h_now <= 1.5 * cfg.h_min)),
            "h_cap_fraction": float(np.mean(h_now >= 0.9 * cfg.h_max)),
        })
        result.iterations_run = it + 1

        if model.thickness_mode == "discrete" and (it + 1) % max(int(cfg.exchange_every), 1) == 0:
            model.raw_h.requires_grad_(True)
            model.raw_h.grad = None
            st2 = model.tensors()
            colors2 = None if cfg.appearance == "constant" \
                else model.color_matrix(batch.direction)
            out2 = renderer.render_batch(st2, batch, cfg.train_mode, color_matrix=colors2)
            images2 = to_images(out2, shape, pixel_ids)
            depth2 = images2["depth_center"] if cfg.depth_field == "center" else images2["depth_emission"]
            gt2 = targets["depth_center"] if cfg.depth_field == "center" else targets["depth_emission"]
            probe_loss, _ = composite_loss(
                cfg.loss, pred_color=images2["color"], gt_color=targets["color"],
                pred_depth=depth2, gt_depth=gt2, depth_mask=targets["mask_depth"],
                pred_normal=images2["normal"], gt_normal=targets["normal"],
                normal_mask=targets["mask_normal"], thickness=st2.thickness,
            )
            if torch.isfinite(probe_loss):
                probe_loss.backward()
                result.exchange_flips += model.exchange_types(patience=cfg.exchange_patience)
            model.raw_h.grad = None
            model.raw_h.requires_grad_(False)
        if verbose and (it + 1) % 10 == 0:
            print(f"  [{cfg.method}/{cfg.appearance}] it={it + 1} loss={result.losses[-1]:.4f}",
                  flush=True)

    result.wall_seconds = time.perf_counter() - start
    result.model = model
    result.final_loss = float(result.losses[-1]) if result.losses else float("nan")
    return result


def _probe_directions(dirs: torch.Tensor, count: int = 8) -> torch.Tensor:
    """A small fixed set of unit directions used by the view-consistency term."""
    base = torch.tensor([
        [0.0, 0.0, 1.0], [0.0, 0.3, 1.0], [0.3, 0.0, 1.0], [-0.3, 0.0, 1.0],
        [0.0, -0.3, 1.0], [0.2, 0.2, 1.0], [-0.2, 0.2, 1.0], [0.2, -0.2, 1.0],
    ], dtype=dirs.dtype, device=dirs.device)
    return base / torch.clamp(torch.linalg.norm(base, dim=1, keepdim=True), min=1e-30)


def _snapshot(model: FollowupModel) -> dict[str, torch.Tensor]:
    out = {}
    for name in ("center", "normal", "log_scale_u", "log_scale_v", "raw_omega",
                 "appearance", "raw_h"):
        out[name] = getattr(model, name).detach().clone()
    return out


def _restore(model: FollowupModel, snapshot: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, value in snapshot.items():
            getattr(model, name).copy_(value)


# --------------------------------------------------------------------------- #
# evaluation (always with the exact renderer profile)
# --------------------------------------------------------------------------- #
def _to_buffers(data: dict[str, np.ndarray], shape: tuple[int, int],
                pixel_ids: np.ndarray) -> dict[str, np.ndarray]:
    """Reshape per-ray arrays into ``(H, W)`` / ``(H, W, 3)`` buffers."""
    h, w = shape
    rows, cols = np.asarray(pixel_ids)[:, 0], np.asarray(pixel_ids)[:, 1]
    buffers: dict[str, np.ndarray] = {}
    for key in ("color", "normal"):
        buf = np.zeros((h, w, 3), dtype=np.float64)
        buf[rows, cols] = np.asarray(data[key], dtype=np.float64)
        buffers[key] = buf
    for key in ("transmittance", "depth_center", "depth_emission", "alpha_coverage",
                "n_quadrature"):
        buf = np.zeros((h, w), dtype=np.float64)
        buf[rows, cols] = np.asarray(data[key], dtype=np.float64)
        buffers[key] = buf
    return buffers


def _chamfer_subsampled(a: np.ndarray, b: np.ndarray, max_points: int = 2500,
                         seed: int = 12345) -> float:
    """Chamfer on subsampled clouds: the full matrix is O(N^2) and needs GBs."""
    rng = np.random.default_rng(seed)

    def take(points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        if pts.shape[0] <= max_points:
            return pts
        idx = rng.choice(pts.shape[0], size=max_points, replace=False)
        return pts[np.sort(idx)]

    return float(chamfer_distance(take(a), take(b)))


def render_model(
    model: FollowupModel,
    renderer: ConsistentContinuousRenderer,
    mode: str,
    shape: tuple[int, int],
    pixel_ids: np.ndarray,
    rays: list,
) -> dict[str, np.ndarray]:
    """Render the trained model with its appearance branch (no numpy round-trip)."""
    from .render_core import RayBatch

    batch = RayBatch.from_rays(list(rays), None)
    st = model.tensors()
    colors = model.color_matrix(batch.direction)
    out = renderer.render_batch(st, batch, mode, color_matrix=colors)
    buffers = _to_buffers(out.to_numpy(), shape, pixel_ids)
    buffers["depth"] = buffers["depth_center"] if renderer.spec.depth_mode == "center" \
        else buffers["depth_emission"]
    return buffers


def evaluate_model(
    model: FollowupModel,
    renderer: ConsistentContinuousRenderer,
    gt: dict[str, np.ndarray],
    target_scene: ContinuousScene,
    shape: tuple[int, int],
    pixel_ids: np.ndarray,
    rays: list,
    *,
    mode: str = "exact",
    per_prim_points: int = 120,
) -> dict[str, float]:
    """PSNR / SSIM / LPIPS-status / depth / normal / Chamfer / parameter counts."""
    pred = render_model(model, renderer, mode, shape, pixel_ids, rays)
    gt_color = np.asarray(gt["color"], dtype=np.float64)
    mask_depth = (1.0 - np.asarray(gt["transmittance"], dtype=np.float64)) >= 0.05
    mask_normal = np.linalg.norm(np.asarray(gt["normal"], dtype=np.float64), axis=-1) > 1e-8
    lpips = lpips_status()
    metrics: dict[str, float] = {
        "psnr": float(psnr(pred["color"], gt_color)),
        "ssim": float(ssim_rgb(pred["color"], gt_color)),
        "rgb_mse": float(rgb_mse(pred["color"], gt_color)),
        "alpha_error": float(np.mean(np.abs(
            (1.0 - pred["transmittance"]) - (1.0 - np.asarray(gt["transmittance"], dtype=np.float64)))),
        ),
        "depth_center_mae": float(depth_mae(pred["depth_center"], gt["depth_center"], mask_depth)),
        "depth_emission_mae": float(depth_mae(pred["depth_emission"], gt["depth_emission"], mask_depth)),
        "normal_error_deg": float(normal_angular_error(pred["normal"], gt["normal"], mask_normal)),
        "coverage_fraction": float(np.mean(mask_depth)),
        "nan_count": float(np.sum(~np.isfinite(pred["color"]))),
        "quadrature_mean": float(np.mean(pred["n_quadrature"])),
        "lpips_available": float(lpips["available"]),
    }
    trained_scene = model.scene()
    metrics["chamfer"] = _chamfer_subsampled(
        scene_points(trained_scene, per_prim=per_prim_points),
        scene_points(target_scene, per_prim=per_prim_points),
    )
    h = model.thickness_values().detach().cpu().numpy()
    metrics.update({
        "thickness_h_median": float(np.median(h)),
        "thickness_h_mean": float(np.mean(h)),
        "thickness_h_log_std": float(np.std(np.log(h))),
        "thickness_h_floor_fraction": float(np.mean(h <= 1.5 * model.cfg.h_min)),
        "thickness_h_cap_fraction": float(np.mean(h >= 0.9 * model.cfg.h_max)),
        "thickness_surface_fraction": float(np.mean(h <= 1e-4)),
    })
    metrics.update(model.parameter_counts())
    return metrics


__all__ = [
    "GEOMETRY_FIELDS", "FollowupConfig", "FollowupModel", "FollowupResult",
    "train_followup", "evaluate_model", "render_model", "to_images", "gt_tensors",
]
