"""Batched (PyTorch, float64) implementation of the three rendering paths.

Shared analytic model
---------------------
A volume Gaussian with covariance ``S`` and peak density ``A_peak`` gives, on a
unit ray ``x(t) = o + t d``, the 1D density

    sigma_i(t) = A_i * exp(-(t - mu_i)^2 / (2 beta_i^2))

    a = d^T S^-1 d, b = d^T S^-1 (o - mu), c = (o - mu)^T S^-1 (o - mu)
    mu_i = -b/a,  beta_i = 1/sqrt(a),  A_i = A_peak exp(-(c - b^2/a)/2)

Rendering paths
---------------
``fast``  : alpha_i = 1 - exp(-int sigma_i), centre depth mu_i, front-to-back
            alpha blending (EGGS-style primitive compositing)
``oracle``: T(t) = exp(-int_-inf^t sum sigma) * prod_{t_k<t}(1-alpha_k),
            C = int T sum sigma c dt + sum T(t_k) alpha_k c_k, integrated per
            panel with Gauss-Legendre; the only path trusted as ground truth
``adaptive``: routing intervals -> overlap graph -> connected components ->
            low-risk components take the fast path, risky components get a
            local exact integral over their own segment of the ray
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from .types import Ray, Scene

SQRT2 = math.sqrt(2.0)
SQRT2PI = math.sqrt(2.0 * math.pi)
SQRT_PI_2 = math.sqrt(math.pi / 2.0)
EPS = 1e-12
#: finite sentinel used instead of +-inf inside differentiable reductions
BIG = 1e12
RenderMode = Literal["fast", "oracle", "adaptive"]


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass
class RenderConfig:
    """Every numeric knob of the prototype; recorded with each experiment."""

    k_sigma_interval: float = 3.0
    k_sigma_support: float = 5.0
    panel_sigmas: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0)
    gl_nodes: int = 6
    max_panels: int = 4096
    risk_lambda: float = 1.0
    risk_threshold: float = 2e-2
    overlap_threshold: float = 0.15
    max_cheap_members: int = 4
    max_panels_local: int = 48
    max_prims_per_ray: int = 64
    cull_alpha: float = 1e-7
    ray_chunk: int = 128
    dtype: str = "float64"
    device: str = "cpu"

    def torch_dtype(self) -> torch.dtype:
        return torch.float64 if self.dtype in ("float64", "double") else torch.float32

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# --------------------------------------------------------------------------- #
# scene -> tensors
# --------------------------------------------------------------------------- #
@dataclass
class SceneTensors:
    mu: torch.Tensor
    sinv: torch.Tensor
    opacity: torch.Tensor
    ref_len: torch.Tensor
    color: torch.Tensor
    surf_center: torch.Tensor
    surf_u: torch.Tensor
    surf_v: torch.Tensor
    surf_n: torch.Tensor
    surf_scale_u: torch.Tensor
    surf_scale_v: torch.Tensor
    surf_opacity: torch.Tensor
    surf_color: torch.Tensor
    surf_grazing: torch.Tensor
    gaussian_ids: np.ndarray
    surfel_ids: np.ndarray
    dtype: torch.dtype

    @property
    def n_gaussians(self) -> int:
        return int(self.mu.shape[0])

    @property
    def n_surfels(self) -> int:
        return int(self.surf_center.shape[0])

    @property
    def n_primitives(self) -> int:
        return self.n_gaussians + self.n_surfels

    def detach(self) -> "SceneTensors":
        """A detached copy (for routing/risk passes that must not build a graph)."""
        import dataclasses

        values = {
            f.name: (getattr(self, f.name).detach() if isinstance(getattr(self, f.name), torch.Tensor) else getattr(self, f.name))
            for f in dataclasses.fields(self)
        }
        return SceneTensors(**values)

    def peak_density(self) -> torch.Tensor:
        safe = torch.clamp(1.0 - self.opacity, min=1e-12)
        return -torch.log(safe) / (SQRT2PI * self.ref_len)

    def trainable_tensors(self) -> list[torch.Tensor]:
        names = (
            "mu",
            "sinv",
            "opacity",
            "ref_len",
            "color",
            "surf_center",
            "surf_u",
            "surf_v",
            "surf_n",
            "surf_scale_u",
            "surf_scale_v",
            "surf_opacity",
            "surf_color",
        )
        return [getattr(self, n) for n in names]

    def requires_grad_(self, flag: bool = True) -> "SceneTensors":
        for t in self.trainable_tensors():
            t.requires_grad_(flag)
        return self


def _to_tensor(value: Any, dtype: torch.dtype, device: str) -> torch.Tensor:
    return torch.as_tensor(np.asarray(value, dtype=np.float64), dtype=dtype, device=device)


def scene_to_tensors(
    scene: Scene, cfg: RenderConfig | None = None, requires_grad: bool = False
) -> SceneTensors:
    cfg = cfg or RenderConfig()
    dtype, dev = cfg.torch_dtype(), cfg.device
    gs, ss = scene.gaussians_3d, scene.surfels_2d

    if gs:
        mu = _to_tensor([g.mean for g in gs], dtype, dev)
        sinv = _to_tensor([g.covariance_inverse for g in gs], dtype, dev)
        opacity = _to_tensor([g.opacity for g in gs], dtype, dev)
        ref_len = _to_tensor([g.ref_length for g in gs], dtype, dev)
        color = _to_tensor([g.color[0] for g in gs], dtype, dev)
        gids = np.asarray([g.primitive_id for g in gs], dtype=np.int64)
    else:
        mu = torch.zeros((0, 3), dtype=dtype, device=dev)
        sinv = torch.zeros((0, 3, 3), dtype=dtype, device=dev)
        opacity = torch.zeros((0,), dtype=dtype, device=dev)
        ref_len = torch.ones((0,), dtype=dtype, device=dev)
        color = torch.zeros((0, 3), dtype=dtype, device=dev)
        gids = np.zeros((0,), dtype=np.int64)

    if ss:
        center = _to_tensor([s.center for s in ss], dtype, dev)
        u = _to_tensor([s.tangent_u for s in ss], dtype, dev)
        v = _to_tensor([s.tangent_v for s in ss], dtype, dev)
        n = _to_tensor([s.normal for s in ss], dtype, dev)
        su = _to_tensor([s.scale_u for s in ss], dtype, dev)
        sv = _to_tensor([s.scale_v for s in ss], dtype, dev)
        sop = _to_tensor([s.opacity for s in ss], dtype, dev)
        scol = _to_tensor([s.color for s in ss], dtype, dev)
        sgraz = _to_tensor([s.grazing_power for s in ss], dtype, dev)
        sids = np.asarray([s.primitive_id for s in ss], dtype=np.int64)
    else:
        center = torch.zeros((0, 3), dtype=dtype, device=dev)
        u = torch.zeros((0, 3), dtype=dtype, device=dev)
        v = torch.zeros((0, 3), dtype=dtype, device=dev)
        n = torch.zeros((0, 3), dtype=dtype, device=dev)
        su = torch.zeros((0,), dtype=dtype, device=dev)
        sv = torch.zeros((0,), dtype=dtype, device=dev)
        sop = torch.zeros((0,), dtype=dtype, device=dev)
        scol = torch.zeros((0, 3), dtype=dtype, device=dev)
        sgraz = torch.zeros((0,), dtype=dtype, device=dev)
        sids = np.zeros((0,), dtype=np.int64)

    st = SceneTensors(
        mu=mu,
        sinv=sinv,
        opacity=opacity,
        ref_len=ref_len,
        color=color,
        surf_center=center,
        surf_u=u,
        surf_v=v,
        surf_n=n,
        surf_scale_u=su,
        surf_scale_v=sv,
        surf_opacity=sop,
        surf_color=scol,
        surf_grazing=sgraz,
        gaussian_ids=gids,
        surfel_ids=sids,
        dtype=dtype,
    )
    if requires_grad:
        st.requires_grad_(True)
    return st


@dataclass
class RayBatch:
    origin: torch.Tensor
    direction: torch.Tensor
    near: torch.Tensor
    far: torch.Tensor
    pixel_ids: np.ndarray | None = None

    @property
    def n_rays(self) -> int:
        return int(self.origin.shape[0])

    @property
    def device(self) -> torch.device:
        return self.origin.device

    @property
    def dtype(self) -> torch.dtype:
        return self.origin.dtype

    @classmethod
    def from_rays(cls, rays: list[Ray], cfg: RenderConfig | None = None) -> "RayBatch":
        cfg = cfg or RenderConfig()
        if not rays:
            dtype, dev = cfg.torch_dtype(), cfg.device
            z = torch.zeros((0, 3), dtype=dtype, device=dev)
            return cls(z, z.clone(), z[:, 0], z[:, 0].clone(), np.zeros((0, 2), dtype=np.int64))
        origin = np.stack([r.origin for r in rays])
        direction = np.stack([r.direction for r in rays])
        near = np.array([r.near for r in rays], dtype=np.float64)
        far = np.array([r.far for r in rays], dtype=np.float64)
        pids = np.asarray(
            [r.pixel_id if r.pixel_id is not None else (-1, -1) for r in rays], dtype=np.int64
        )
        return cls.from_arrays(origin, direction, near, far, cfg, pids)

    @classmethod
    def from_arrays(
        cls,
        origin: np.ndarray,
        direction: np.ndarray,
        near: float | np.ndarray,
        far: float | np.ndarray,
        cfg: RenderConfig | None = None,
        pixel_ids: np.ndarray | None = None,
    ) -> "RayBatch":
        cfg = cfg or RenderConfig()
        dtype, dev = cfg.torch_dtype(), cfg.device
        origin = np.asarray(origin, dtype=np.float64).reshape(-1, 3)
        direction = np.asarray(direction, dtype=np.float64).reshape(-1, 3)
        n = origin.shape[0]
        near = np.broadcast_to(np.asarray(near, dtype=np.float64), (n,)).copy()
        far = np.broadcast_to(np.asarray(far, dtype=np.float64), (n,)).copy()
        return cls(
            origin=_to_tensor(origin, dtype, dev),
            direction=_to_tensor(direction, dtype, dev),
            near=_to_tensor(near, dtype, dev),
            far=_to_tensor(far, dtype, dev),
            pixel_ids=pixel_ids,
        )

    def slice(self, sl: slice) -> "RayBatch":
        return RayBatch(
            origin=self.origin[sl],
            direction=self.direction[sl],
            near=self.near[sl],
            far=self.far[sl],
            pixel_ids=None if self.pixel_ids is None else self.pixel_ids[sl],
        )

    def index(self, idx: torch.Tensor | np.ndarray) -> "RayBatch":
        """Sub-batch by an index tensor/array (differentiable w.r.t. the tensors)."""
        if not isinstance(idx, torch.Tensor):
            idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
        idx = idx.to(self.origin.device)
        return RayBatch(
            origin=torch.index_select(self.origin, 0, idx),
            direction=torch.index_select(self.direction, 0, idx),
            near=torch.index_select(self.near, 0, idx),
            far=torch.index_select(self.far, 0, idx),
            pixel_ids=None if self.pixel_ids is None else self.pixel_ids[idx.cpu().numpy()],
        )


# --------------------------------------------------------------------------- #
# analytic ray / Gaussian helpers
# --------------------------------------------------------------------------- #
def ray_gaussian_parameters(
    origin: torch.Tensor, direction: torch.Tensor, mu: torch.Tensor, sinv: torch.Tensor, peak: torch.Tensor
) -> dict[str, torch.Tensor]:
    m = origin[:, None, :] - mu[None, :, :]
    a = torch.einsum("ri,gij,rj->rg", direction, sinv, direction)
    b = torch.einsum("ri,gij,rgj->rg", direction, sinv, m)
    c = torch.einsum("rgi,gij,rgj->rg", m, sinv, m)
    mu_t = -b / a
    q_min = torch.clamp(c - b * b / a, min=0.0)
    beta = 1.0 / torch.sqrt(a)
    amp = peak[None, :] * torch.exp(-0.5 * q_min)
    return {"a": a, "mu_t": mu_t, "beta": beta, "amp": amp, "q_min": q_min}


def sigma_at(t: torch.Tensor, mu_t: torch.Tensor, beta: torch.Tensor, amp: torch.Tensor) -> torch.Tensor:
    z = (t - mu_t) / beta
    return amp * torch.exp(-0.5 * z * z)


def cumulative_optical_depth(
    t: torch.Tensor, mu_t: torch.Tensor, beta: torch.Tensor, amp: torch.Tensor
) -> torch.Tensor:
    """``D(t) = int_-inf^t sum_i sigma_i``; ``t`` broadcasts over a trailing ``(G,)`` axis."""
    z = (t - mu_t) / (SQRT2 * beta)
    return torch.sum(amp * beta * SQRT_PI_2 * (1.0 + torch.erf(z)), dim=-1)


def interval_optical_depth(
    lo: torch.Tensor, hi: torch.Tensor, mu_t: torch.Tensor, beta: torch.Tensor, amp: torch.Tensor
) -> torch.Tensor:
    z_hi = (hi - mu_t) / (SQRT2 * beta)
    z_lo = (lo - mu_t) / (SQRT2 * beta)
    return torch.sum(amp * beta * SQRT_PI_2 * (torch.erf(z_hi) - torch.erf(z_lo)), dim=-1)


def tail_below(threshold: torch.Tensor, mu_t: torch.Tensor, beta: torch.Tensor, amp: torch.Tensor) -> torch.Tensor:
    """``int_-inf^threshold sigma``."""
    z = (threshold - mu_t) / (SQRT2 * beta)
    return amp * beta * SQRT_PI_2 * (1.0 + torch.erf(z))


def tail_above(threshold: torch.Tensor, mu_t: torch.Tensor, beta: torch.Tensor, amp: torch.Tensor) -> torch.Tensor:
    """``int_threshold^inf sigma``."""
    z = (threshold - mu_t) / (SQRT2 * beta)
    return amp * beta * SQRT_PI_2 * (1.0 - torch.erf(z))


def tail_moment_below(
    threshold: torch.Tensor, mu_t: torch.Tensor, beta: torch.Tensor, amp: torch.Tensor
) -> torch.Tensor:
    """``int_-inf^threshold t sigma(t) dt`` (analytic)."""
    z = (threshold - mu_t) / (SQRT2 * beta)
    erf_term = SQRT_PI_2 * beta * (1.0 + torch.erf(z))
    edge_term = beta * beta * torch.exp(-0.5 * z * z)
    return amp * (mu_t * erf_term - edge_term)


def tail_moment_above(
    threshold: torch.Tensor, mu_t: torch.Tensor, beta: torch.Tensor, amp: torch.Tensor
) -> torch.Tensor:
    """``int_threshold^inf t sigma(t) dt`` (analytic)."""
    z = (threshold - mu_t) / (SQRT2 * beta)
    erf_term = SQRT_PI_2 * beta * (1.0 - torch.erf(z))
    edge_term = beta * beta * torch.exp(-0.5 * z * z)
    return amp * (mu_t * erf_term + edge_term)


def safe_alpha(optical_depth: torch.Tensor) -> torch.Tensor:
    return -torch.expm1(-torch.clamp(optical_depth, min=0.0))


def gauss_legendre_torch(n_nodes: int, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    nodes, weights = np.polynomial.legendre.leggauss(int(n_nodes))
    return (
        torch.as_tensor(nodes, dtype=torch.float64, device=device).to(dtype),
        torch.as_tensor(weights, dtype=torch.float64, device=device).to(dtype),
    )


# --------------------------------------------------------------------------- #
# surface events
# --------------------------------------------------------------------------- #
_SURF_KEYS = ("t", "alpha", "active", "color", "normal", "footprint", "cos")


def surface_events(
    origin: torch.Tensor,
    direction: torch.Tensor,
    near: torch.Tensor,
    far: torch.Tensor,
    st: SceneTensors,
    cull_alpha: float = 0.0,
) -> dict[str, torch.Tensor]:
    r = origin.shape[0]
    s = st.n_surfels
    dtype = st.dtype
    dev = origin.device
    if s == 0:
        z = torch.zeros((r, 0), dtype=dtype, device=dev)
        return {
            "t": z + 1e9,
            "alpha": z.clone(),
            "active": torch.zeros((r, 0), dtype=torch.bool, device=dev),
            "color": torch.zeros((r, 0, 3), dtype=dtype, device=dev),
            "normal": torch.zeros((r, 0, 3), dtype=dtype, device=dev),
            "footprint": z.clone(),
            "cos": z.clone(),
        }
    denom = direction @ st.surf_n.T
    safe_denom = torch.where(torch.abs(denom) < 1e-10, torch.ones_like(denom), denom)
    rel = st.surf_center[None, :, :] - origin[:, None, :]
    nom = torch.einsum("rgi,gi->rg", rel, st.surf_n)
    t = nom / safe_denom
    parallel = torch.abs(denom) < 1e-10
    hit_pt = origin[:, None, :] + t[:, :, None] * direction[:, None, :]
    delta = hit_pt - st.surf_center[None, :, :]
    du = torch.einsum("rgi,gi->rg", delta, st.surf_u)
    dv = torch.einsum("rgi,gi->rg", delta, st.surf_v)
    r2 = (du / st.surf_scale_u[None, :]) ** 2 + (dv / st.surf_scale_v[None, :]) ** 2
    footprint = torch.exp(-0.5 * r2)
    cos_angle = torch.abs(denom)
    alpha = st.surf_opacity[None, :] * footprint
    if float(st.surf_grazing.abs().max().item()) > 0.0:
        alpha = alpha * torch.clamp(cos_angle, min=0.0) ** st.surf_grazing[None, :]
    alpha = torch.clamp(alpha, 0.0, 1.0)
    active = (~parallel) & (t >= near[:, None]) & (t <= far[:, None]) & (alpha > float(cull_alpha))
    alpha = torch.where(active, alpha, torch.zeros_like(alpha))
    return {
        "t": torch.where(active, t, torch.full_like(t, 1e9)),
        "alpha": alpha,
        "active": active,
        "color": st.surf_color[None, :, :].expand(r, -1, -1),
        "normal": st.surf_n[None, :, :].expand(r, -1, -1),
        "footprint": footprint,
        "cos": cos_angle,
    }


# --------------------------------------------------------------------------- #
# active set / culling
# --------------------------------------------------------------------------- #
@dataclass
class ActiveSet:
    vol_idx: torch.Tensor          # (R, K)
    vol_valid: torch.Tensor        # (R, K)
    mu_t: torch.Tensor
    beta: torch.Tensor
    amp: torch.Tensor
    color: torch.Tensor            # (R, K, 3)
    optical: torch.Tensor          # (R, K) full-line optical depth
    surf: dict[str, torch.Tensor]
    n_vol: int
    n_surf: int

    @property
    def width(self) -> int:
        return self.n_vol + self.n_surf

    def item_mu_t(self) -> torch.Tensor:
        return torch.cat([self.mu_t, self.surf["t"]], dim=1)

    def item_alpha(self) -> torch.Tensor:
        alpha_v = safe_alpha(self.optical)
        return torch.cat([alpha_v, self.surf["alpha"]], dim=1)

    def item_depth(self, near: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.mu_t, torch.clamp(self.surf["t"], min=near[:, None])], dim=1)

    def item_valid(self) -> torch.Tensor:
        return torch.cat([self.vol_valid, self.surf["active"]], dim=1)

    def item_color(self) -> torch.Tensor:
        return torch.cat([self.color, self.surf["color"]], dim=1)

    def item_normal(self) -> torch.Tensor:
        r = self.mu_t.shape[0]
        k = self.n_vol
        z = torch.zeros((r, k, 3), dtype=self.mu_t.dtype, device=self.mu_t.device)
        return torch.cat([z, self.surf["normal"]], dim=1)

    def item_is_surf(self) -> torch.Tensor:
        r = self.mu_t.shape[0]
        return torch.cat(
            [
                torch.zeros((r, self.n_vol), dtype=torch.bool, device=self.mu_t.device),
                torch.ones((r, self.n_surf), dtype=torch.bool, device=self.mu_t.device),
            ],
            dim=1,
        )

    def item_interval(self, cfg: "RenderConfig", k_sigma: float) -> tuple[torch.Tensor, torch.Tensor]:
        ilo = self.mu_t - k_sigma * self.beta
        ihi = self.mu_t + k_sigma * self.beta
        slo = self.mu_t - cfg.k_sigma_support * self.beta
        shi = self.mu_t + cfg.k_sigma_support * self.beta
        r_lo = torch.cat([ilo, self.surf["t"]], dim=1)
        r_hi = torch.cat([ihi, self.surf["t"]], dim=1)
        s_lo = torch.cat([slo, self.surf["t"]], dim=1)
        s_hi = torch.cat([shi, self.surf["t"]], dim=1)
        return (r_lo, r_hi), (s_lo, s_hi)


def build_active_set(st: SceneTensors, batch: RayBatch, cfg: RenderConfig) -> ActiveSet:
    r = batch.n_rays
    g = st.n_gaussians
    dtype = st.dtype
    dev = batch.origin.device
    surf = surface_events(batch.origin, batch.direction, batch.near, batch.far, st, cfg.cull_alpha)

    if g == 0:
        z = torch.zeros((r, 0), dtype=dtype, device=dev)
        z3 = torch.zeros((r, 0, 3), dtype=dtype, device=dev)
        return ActiveSet(
            vol_idx=torch.zeros((r, 0), dtype=torch.long, device=dev),
            vol_valid=torch.zeros((r, 0), dtype=torch.bool, device=dev),
            mu_t=z + 1e9,
            beta=torch.ones((r, 0), dtype=dtype, device=dev),
            amp=z.clone(),
            color=z3,
            optical=z.clone(),
            surf=surf,
            n_vol=0,
            n_surf=int(st.n_surfels),
        )

    params = ray_gaussian_parameters(batch.origin, batch.direction, st.mu, st.sinv, st.peak_density())
    mu_t, beta, amp = params["mu_t"], params["beta"], params["amp"]
    optical = amp * SQRT2PI * beta
    lo = mu_t - cfg.k_sigma_support * beta
    hi = mu_t + cfg.k_sigma_support * beta
    in_range = (hi >= batch.near[:, None]) & (lo <= batch.far[:, None])
    quick_alpha = safe_alpha(optical)
    active = in_range & (quick_alpha > cfg.cull_alpha)

    k = min(int(cfg.max_prims_per_ray), g, max(int(active.sum(dim=1).max().item()), 1))
    score = torch.where(active, quick_alpha, torch.full_like(quick_alpha, -1.0))
    top_scores, top_idx = torch.topk(score, k=k, dim=1, largest=True, sorted=False)
    valid = top_scores > -0.5
    idx = top_idx

    mu_t_k = torch.gather(mu_t, 1, idx)
    beta_k = torch.gather(beta, 1, idx)
    amp_k = torch.gather(amp, 1, idx)
    opt_k = torch.gather(optical, 1, idx)
    color_k = st.color[idx]

    mu_t_k = torch.where(valid, mu_t_k, torch.full_like(mu_t_k, 1e9))
    beta_k = torch.where(valid, beta_k, torch.ones_like(beta_k))
    amp_k = torch.where(valid, amp_k, torch.zeros_like(amp_k))
    opt_k = torch.where(valid, opt_k, torch.zeros_like(opt_k))
    color_k = torch.where(valid[:, :, None], color_k, torch.zeros_like(color_k))

    return ActiveSet(
        vol_idx=idx,
        vol_valid=valid,
        mu_t=mu_t_k,
        beta=beta_k,
        amp=amp_k,
        color=color_k,
        optical=opt_k,
        surf=surf,
        n_vol=k,
        n_surf=int(st.n_surfels),
    )


# --------------------------------------------------------------------------- #
# fast path
# --------------------------------------------------------------------------- #
def _sort_by_depth(depth: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    key = torch.where(valid, depth, torch.full_like(depth, 1e18))
    return torch.argsort(key, dim=1, stable=True)


def _gather_items(x: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    if x.dim() == 3:
        return torch.gather(x, 1, order[:, :, None].expand(-1, -1, x.shape[2]))
    return torch.gather(x, 1, order)


def _cumulative_front_to_back(alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = alpha.shape[1]
    if n == 0:
        return alpha, torch.ones((alpha.shape[0],), dtype=alpha.dtype, device=alpha.device)
    cum = torch.cumprod(1.0 - alpha, dim=1)
    t_before = torch.cat([torch.ones_like(cum[:, :1]), cum[:, :-1]], dim=1)
    return t_before, cum[:, -1]


def render_fast(aset: ActiveSet, batch: RayBatch, cfg: RenderConfig) -> dict[str, torch.Tensor]:
    items = {
        "alpha": aset.item_alpha(),
        "depth": aset.item_depth(batch.near),
        "color": aset.item_color(),
        "normal": aset.item_normal(),
        "is_surf": aset.item_is_surf(),
        "valid": aset.item_valid(),
    }
    order = _sort_by_depth(items["depth"], items["valid"])
    alpha_s = _gather_items(items["alpha"], order)
    color_s = _gather_items(items["color"], order)
    depth_s = _gather_items(items["depth"], order)
    normal_s = _gather_items(items["normal"], order)
    is_surf_s = _gather_items(items["is_surf"], order)

    t_before_s, t_final = _cumulative_front_to_back(alpha_s)
    weights_s = alpha_s * t_before_s
    color = torch.sum(weights_s[:, :, None] * color_s, dim=1)
    wsum = torch.sum(weights_s, dim=1)
    depth = torch.where(
        wsum > EPS, torch.sum(weights_s * depth_s, dim=1) / torch.clamp(wsum, min=EPS), torch.zeros_like(wsum)
    )
    surf_w = torch.where(is_surf_s, weights_s, torch.zeros_like(weights_s))
    normal = torch.sum(surf_w[:, :, None] * normal_s, dim=1)
    normal_mass = torch.sum(surf_w, dim=1)

    n = order.shape[1]
    weights_slot = torch.zeros_like(weights_s).scatter_(1, order, weights_s)
    t_before_slot = torch.zeros_like(t_before_s).scatter_(1, order, t_before_s)

    return {
        "color": color,
        "depth": depth,
        "transmittance": t_final,
        "weights_slot": weights_slot,
        "t_before_slot": t_before_slot,
        "normal": normal,
        "normal_mass": normal_mass,
        "weight_sum": wsum,
        "order": order,
        "n_samples": torch.zeros((batch.n_rays,), dtype=torch.long, device=batch.origin.device),
    }


# --------------------------------------------------------------------------- #
# panels
# --------------------------------------------------------------------------- #
def build_panels(breakpoints: torch.Tensor, cfg: RenderConfig) -> dict[str, torch.Tensor]:
    bp, _ = torch.sort(breakpoints, dim=1)
    lo = bp[:, :-1]
    hi = bp[:, 1:]
    valid = torch.isfinite(hi) & torch.isfinite(lo) & (hi - lo > 1e-12)
    if lo.shape[1] > cfg.max_panels:
        lo, hi, valid = lo[:, : cfg.max_panels], hi[:, : cfg.max_panels], valid[:, : cfg.max_panels]
    # never evaluate inf arithmetic for padded panels: use zeroed copies first
    lo_s = torch.where(valid, lo, torch.zeros_like(lo))
    hi_s = torch.where(valid, hi, torch.zeros_like(hi))
    mid = 0.5 * (lo_s + hi_s)
    half = 0.5 * (hi_s - lo_s)
    return {"lo": lo, "hi": hi, "mid": mid, "half": half, "valid": valid}


def panel_nodes(panels: dict[str, torch.Tensor], cfg: RenderConfig) -> dict[str, torch.Tensor]:
    dtype = panels["lo"].dtype
    dev = panels["lo"].device
    nodes, gweights = gauss_legendre_torch(cfg.gl_nodes, dtype, dev)
    t = panels["mid"][:, :, None] + panels["half"][:, :, None] * nodes[None, None, :]
    w = panels["half"][:, :, None] * gweights[None, None, :]
    w = torch.where(panels["valid"][:, :, None], w, torch.zeros_like(w))
    return {"t": t, "w": w}


def surface_prefix_product(
    t: torch.Tensor,
    alpha: torch.Tensor,
    active: torch.Tensor,
    before: torch.Tensor,
    inclusive: bool = True,
) -> torch.Tensor:
    """``prod_{active & t_k <(=) before} (1 - alpha_k)``, ``before`` broadcasts to ``(...,)``.

    ``inclusive=True`` is used for quadrature panels (a panel that starts at a
    surface event must already include that event's transmittance factor);
    ``inclusive=False`` gives ``T(t_k^-)``, i.e. the transmittance *just before*
    an event, which is what the surface emission term needs.
    """
    eps = 1e-12
    t_e = t[:, None, :] if t.dim() == 2 else t
    a_e = alpha[:, None, :] if alpha.dim() == 2 else alpha
    act_e = active[:, None, :] if active.dim() == 2 else active
    mask = (t_e <= before + eps) & act_e if inclusive else (t_e < before - eps) & act_e
    factors = torch.where(mask, 1.0 - a_e, torch.ones_like(t_e))
    return torch.prod(factors, dim=-1)


def surface_factor_after(t: torch.Tensor, alpha: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    return torch.prod(torch.where(active, 1.0 - alpha, torch.ones_like(alpha)), dim=-1)


# --------------------------------------------------------------------------- #
# oracle
# --------------------------------------------------------------------------- #
def _oracle_breakpoints(aset: ActiveSet, batch: RayBatch, cfg: RenderConfig) -> torch.Tensor:
    inf = float("inf")
    parts = [batch.near[:, None], batch.far[:, None]]
    for k in cfg.panel_sigmas:
        lo = torch.clamp(aset.mu_t - float(k) * aset.beta, min=batch.near[:, None])
        hi = torch.clamp(aset.mu_t + float(k) * aset.beta, max=batch.far[:, None])
        parts.append(torch.where(aset.vol_valid, lo, torch.full_like(lo, inf)))
        parts.append(torch.where(aset.vol_valid, hi, torch.full_like(hi, inf)))
    if aset.n_surf > 0:
        st = torch.clamp(aset.surf["t"], min=batch.near[:, None], max=batch.far[:, None])
        st = torch.where(aset.surf["active"], st, torch.full_like(st, inf))
        parts.append(st)
    return torch.cat(parts, dim=1)


def render_oracle(aset: ActiveSet, batch: RayBatch, cfg: RenderConfig) -> dict[str, torch.Tensor]:
    panels = build_panels(_oracle_breakpoints(aset, batch, cfg), cfg)
    nodes = panel_nodes(panels, cfg)
    t = nodes["t"]                              # (R, P, N)
    w = nodes["w"]
    mu4 = aset.mu_t[:, None, None, :]
    beta4 = aset.beta[:, None, None, :]
    amp4 = aset.amp[:, None, None, :]
    valid4 = aset.vol_valid[:, None, None, :]
    t4 = t[:, :, :, None]
    sigma = sigma_at(t4, mu4, beta4, amp4) * valid4                       # (R,P,N,K)
    d_node = cumulative_optical_depth(t4, mu4, beta4, amp4)               # (R,P,N)
    emit = torch.sum(sigma[..., None] * aset.color[:, None, None, :, :], dim=3)  # (R,P,N,3)
    factor = surface_prefix_product(aset.surf["t"], aset.surf["alpha"], aset.surf["active"], panels["lo"][:, :, None])
    trans = torch.exp(-torch.clamp(d_node, min=0.0)) * factor[:, :, None]  # (R,P,N)
    wT = w * trans
    color_vol = torch.sum(wT[:, :, :, None] * emit, dim=(1, 2))
    weights_vol = torch.sum(wT[:, :, :, None] * sigma, dim=(1, 2))         # (R,K)
    wTK = wT[:, :, :, None]
    dens = torch.sum(sigma, dim=3)                                        # (R,P,N)
    depth_num_vol = torch.sum(wT * dens * t, dim=(1, 2))

    d_at_s = cumulative_optical_depth(
        aset.surf["t"][:, :, None],
        aset.mu_t[:, None, :],
        aset.beta[:, None, :],
        aset.amp[:, None, :],
    )                                                                      # (R,S)
    t_at_s = torch.exp(-torch.clamp(d_at_s, min=0.0)) * surface_prefix_product(
        aset.surf["t"],
        aset.surf["alpha"],
        aset.surf["active"],
        aset.surf["t"][:, :, None],
        inclusive=False,
    )
    sw = torch.where(aset.surf["active"], aset.surf["alpha"] * t_at_s, torch.zeros_like(t_at_s))
    color_s = torch.sum(sw[:, :, None] * aset.surf["color"], dim=1)
    depth_num_s = torch.sum(sw * aset.surf["t"], dim=1)
    normal_s = torch.sum(sw[:, :, None] * aset.surf["normal"], dim=1)

    total_optical = torch.sum(aset.amp * SQRT2PI * aset.beta, dim=1)
    trans_final = torch.exp(-torch.clamp(total_optical, min=0.0)) * surface_factor_after(
        aset.surf["t"], aset.surf["alpha"], aset.surf["active"]
    )
    n_panels = torch.sum(panels["valid"], dim=1)
    n_samples = n_panels * cfg.gl_nodes * aset.n_vol
    weight_sum = torch.sum(weights_vol, dim=1) + torch.sum(sw, dim=1)
    depth = torch.where(
        weight_sum > 1e-12, (depth_num_vol + depth_num_s) / torch.clamp(weight_sum, min=1e-12), torch.zeros_like(weight_sum)
    )
    return {
        "color": color_vol + color_s,
        "depth": depth,
        "depth_num": depth_num_vol + depth_num_s,
        "weight_sum": weight_sum,
        "weights_vol": weights_vol,
        "surface_weights": sw,
        "surface_normal": normal_s,
        "transmittance": trans_final,
        "normal": normal_s,
        "normal_mass": torch.sum(sw, dim=1),
        "n_samples": n_samples,
        "n_panels": n_panels,
        "n_components": torch.ones((batch.n_rays,), dtype=torch.long, device=batch.origin.device),
        "n_expensive_components": torch.ones((batch.n_rays,), dtype=torch.long, device=batch.origin.device),
        "expensive": torch.zeros((batch.n_rays,), dtype=torch.bool, device=batch.origin.device),
    }


# --------------------------------------------------------------------------- #
# overlap graph / components (1-D sweep)
# --------------------------------------------------------------------------- #
@dataclass
class ComponentInfo:
    order: torch.Tensor       # (R,N) component rank per item, N for invalid
    comp_lo: torch.Tensor     # (R,N) min routing-interval lo per component rank
    comp_hi: torch.Tensor
    comp_sup_lo: torch.Tensor  # (R,N) min support lo per component rank
    comp_sup_hi: torch.Tensor
    comp_size: torch.Tensor   # (R,N)
    interval_lo: torch.Tensor  # (R,N)
    interval_hi: torch.Tensor
    support_lo: torch.Tensor
    support_hi: torch.Tensor
    valid: torch.Tensor        # (R,N)
    n_components: torch.Tensor  # (R,)

    @property
    def n_items(self) -> int:
        return int(self.order.shape[1])


def build_components(aset: ActiveSet, batch: RayBatch, cfg: RenderConfig) -> ComponentInfo:
    r = batch.n_rays
    n = aset.width
    dtype = aset.mu_t.dtype
    dev = batch.origin.device
    (ilo, ihi), (slo, shi) = aset.item_interval(cfg, cfg.k_sigma_interval)
    valid = aset.item_valid()

    key = torch.where(valid, ilo, torch.full_like(ilo, float("inf")))
    order_sorted = torch.argsort(key, dim=1, stable=True)
    lo_s = torch.gather(ilo, 1, order_sorted)
    hi_s = torch.gather(ihi, 1, order_sorted)
    valid_s = torch.gather(valid, 1, order_sorted)
    hi_for_cum = torch.where(valid_s, hi_s, torch.full_like(hi_s, float("-inf")))
    run_hi = torch.cummax(hi_for_cum, dim=1).values
    run_hi_excl = torch.cat(
        [torch.full_like(run_hi[:, :1], float("-inf")), run_hi[:, :-1]], dim=1
    )
    starts = (lo_s > run_hi_excl - 1e-9) | (torch.arange(n, device=dev)[None, :] == 0)
    comp_sorted = torch.cumsum(starts.to(torch.long), dim=1) - 1
    comp_sorted = torch.where(valid_s, comp_sorted, torch.full_like(comp_sorted, n))
    comp_for_item = torch.zeros((r, n), dtype=torch.long, device=dev).scatter_(1, order_sorted, comp_sorted.clamp(max=n - 1 if n else 0))
    n_components = torch.sum(starts & valid_s, dim=1)

    def _reduce(src: torch.Tensor, reduce: str) -> torch.Tensor:
        idx = comp_for_item.clamp(max=max(n - 1, 0))
        # finite sentinels keep autograd away from inf arithmetic
        if reduce == "amin":
            init, neutral = BIG, torch.full_like(src, BIG)
        else:
            init, neutral = -BIG, torch.full_like(src, -BIG)
        values = torch.where(valid, src, neutral)
        return torch.scatter_reduce(
            torch.full((r, n), init, dtype=dtype, device=dev), 1, idx, values, reduce=reduce, include_self=True
        )

    comp_lo = _reduce(ilo, "amin")
    comp_hi = _reduce(ihi, "amax")
    comp_sup_lo = _reduce(slo, "amin")
    comp_sup_hi = _reduce(shi, "amax")
    comp_size = torch.zeros((r, n), dtype=dtype, device=dev).scatter_add_(
        1, comp_for_item.clamp(max=max(n - 1, 0)), valid.to(dtype)
    )
    alive = comp_size > 0
    near_c = batch.near[:, None]
    comp_lo = torch.where(alive, comp_lo, near_c)
    comp_hi = torch.where(alive, comp_hi, near_c)
    comp_sup_lo = torch.where(alive, comp_sup_lo, near_c)
    comp_sup_hi = torch.where(alive, comp_sup_hi, near_c)

    return ComponentInfo(
        order=comp_for_item,
        comp_lo=comp_lo,
        comp_hi=comp_hi,
        comp_sup_lo=comp_sup_lo,
        comp_sup_hi=comp_sup_hi,
        comp_size=comp_size,
        interval_lo=ilo,
        interval_hi=ihi,
        support_lo=slo,
        support_hi=shi,
        valid=valid,
        n_components=n_components,
    )


# --------------------------------------------------------------------------- #
# risk certificate
# --------------------------------------------------------------------------- #
def normalised_overlap(info: ComponentInfo) -> torch.Tensor:
    lo, hi = info.interval_lo, info.interval_hi
    inter = torch.minimum(hi[:, :, None], hi[:, None, :]) - torch.maximum(lo[:, :, None], lo[:, None, :])
    widths = hi - lo
    width_min = torch.minimum(widths[:, :, None], widths[:, None, :])
    point_i = (widths[:, :, None] <= 1e-12)
    point_j = (widths[:, None, :] <= 1e-12)
    point_overlap = (inter >= -1e-9).to(lo.dtype)
    norm = torch.where(
        width_min > 1e-12,
        torch.clamp(inter, min=0.0) / torch.clamp(width_min, min=1e-12),
        torch.where(point_i | point_j, point_overlap, torch.zeros_like(inter)),
    )
    return norm


def ray_risk(
    aset: ActiveSet,
    info: ComponentInfo,
    alpha_items: torch.Tensor,
    color_items: torch.Tensor,
    t_before_items: torch.Tensor,
    cfg: RenderConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(ray_risk, component_risk_per_item, component_max_overlap_per_item)``.

    ``B_r = sum_(i,j) |Delta_C_ij| (1 + lambda * normalized_overlap_ij)`` with
    ``Delta_C_ij = T_i alpha_i alpha_j (c_i - c_j)``.  An edge exists only when
    the two effective intervals share a *positive-length* overlap, or when a
    point interval (surfel event) lies inside the other interval.  Intervals
    that merely touch do not create an edge.
    """
    lo, hi = info.interval_lo, info.interval_hi
    inter = torch.minimum(hi[:, :, None], hi[:, None, :]) - torch.maximum(
        lo[:, :, None], lo[:, None, :]
    )
    norm = normalised_overlap(info)
    widths = hi - lo
    point_i = (widths[:, :, None] <= 1e-12)
    point_j = (widths[:, None, :] <= 1e-12)
    containment = (
        (point_i & (inter >= -1e-9)) | (point_j & (inter <= 1e-9) & (inter >= -1e-9))
    )
    has_overlap = (inter > 1e-12) | containment
    pair_valid = info.valid[:, :, None] & info.valid[:, None, :] & has_overlap
    if info.n_items > 0:
        pair_valid = pair_valid & ~torch.eye(info.n_items, dtype=torch.bool, device=inter.device)[None]
    same_comp = info.order[:, :, None] == info.order[:, None, :]
    alpha_i = alpha_items[:, :, None]
    alpha_j = alpha_items[:, None, :]
    dc = torch.norm(color_items[:, :, None, :] - color_items[:, None, :, :], dim=3)
    t_pair = torch.minimum(t_before_items[:, :, None], t_before_items[:, None, :])
    delta = t_pair * alpha_i * alpha_j * dc
    weight = 1.0 + float(cfg.risk_lambda) * norm
    term = torch.where(pair_valid, delta * weight, torch.zeros_like(delta))
    risk_ray = torch.sum(term, dim=(1, 2)) * 0.5
    comp_term = torch.where(pair_valid & same_comp, term, torch.zeros_like(term))
    comp_risk_item = torch.sum(comp_term, dim=2) * 0.5  # risk per item within its component
    comp_overlap_item = torch.max(
        torch.where(pair_valid & same_comp, norm, torch.zeros_like(norm)), dim=2
    ).values
    return risk_ray, comp_risk_item, comp_overlap_item


# --------------------------------------------------------------------------- #
# dispatch
# --------------------------------------------------------------------------- #
def _concat_chunks(chunks: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = chunks[0].keys()
    out = {}
    for k in keys:
        vals = [c[k] for c in chunks]
        if all(isinstance(v, torch.Tensor) for v in vals):
            out[k] = torch.cat(vals, dim=0)
        else:
            out[k] = sum(vals)
    return out


@dataclass
class RenderOutput:
    color: torch.Tensor
    depth: torch.Tensor
    normal: torch.Tensor
    transmittance: torch.Tensor
    weights: torch.Tensor            # (R, G+S) in global primitive order
    risk: torch.Tensor               # (R,)
    n_samples: torch.Tensor          # (R,) quadrature samples / expensive ops
    n_components: torch.Tensor
    n_expensive_components: torch.Tensor
    expensive: torch.Tensor           # (R,) bool
    pixel_ids: np.ndarray | None = None
    #: ``depth`` follows the path's native convention: the fast path reports the
    #: alpha-weighted centroid of centre depths (CENTER_PROXY) while the oracle
    #: and adaptive paths report the emission first moment (EMISSION_MOMENT).
    #: ``depth_center`` is the CENTER_PROXY value for *every* path, so the two
    #: conventions can be compared fairly (see ``depth_conventions.py``).
    depth_center: torch.Tensor | None = None
    depth_native_convention: str = ""

    def to_numpy(self) -> dict[str, np.ndarray]:
        def arr(t: torch.Tensor) -> np.ndarray:
            return t.detach().cpu().numpy()

        payload = {
            "color": arr(self.color),
            "depth": arr(self.depth),
            "normal": arr(self.normal),
            "transmittance": arr(self.transmittance),
            "weights": arr(self.weights),
            "risk": arr(self.risk),
            "n_samples": arr(self.n_samples),
            "n_components": arr(self.n_components),
            "n_expensive_components": arr(self.n_expensive_components),
            "expensive": arr(self.expensive),
            "pixel_ids": None if self.pixel_ids is None else np.asarray(self.pixel_ids),
        }
        if self.depth_center is not None:
            payload["depth_center"] = arr(self.depth_center)
        return payload


def render_rays(
    scene: Scene,
    batch: RayBatch,
    mode: RenderMode,
    cfg: RenderConfig,
    tensors: SceneTensors | None = None,
    chunk: int | None = None,
    weights_global_size: int | None = None,
) -> RenderOutput:
    """Render a batch of rays in the requested mode (chunked over rays)."""
    st = tensors if tensors is not None else scene_to_tensors(scene, cfg)
    chunk = int(chunk or cfg.ray_chunk)
    n = batch.n_rays
    g = st.n_gaussians
    s = st.n_surfels
    total_prims = weights_global_size or (g + s)
    if n == 0:
        z3 = torch.zeros((0, 3), dtype=st.dtype, device=batch.origin.device)
        z1 = torch.zeros((0,), dtype=st.dtype, device=batch.origin.device)
        return RenderOutput(
            color=z3, depth=z1, normal=z3.clone(), transmittance=z1.clone(),
            weights=torch.zeros((0, total_prims), dtype=st.dtype, device=batch.origin.device),
            risk=z1.clone(), n_samples=torch.zeros((0,), dtype=torch.long), n_components=torch.zeros((0,), dtype=torch.long),
            n_expensive_components=torch.zeros((0,), dtype=torch.long), expensive=torch.zeros((0,), dtype=torch.bool),
        )

    chunks = []
    for start in range(0, n, chunk):
        sub = batch.slice(slice(start, min(start + chunk, n)))
        aset = build_active_set(st, sub, cfg)
        if mode == "fast":
            res = render_fast(aset, sub, cfg)
            ops = torch.zeros((sub.n_rays,), dtype=torch.long, device=sub.origin.device)
            risk = torch.zeros((sub.n_rays,), dtype=st.dtype, device=sub.origin.device)
            n_comp = torch.zeros((sub.n_rays,), dtype=torch.long, device=sub.origin.device)
            n_exp = torch.zeros((sub.n_rays,), dtype=torch.long, device=sub.origin.device)
            expensive = torch.zeros((sub.n_rays,), dtype=torch.bool, device=sub.origin.device)
            weights_vol_slot = res["weights_slot"][:, : aset.n_vol]
            surf_w = res["weights_slot"][:, aset.n_vol :]
            depth_out = res["depth"]
        elif mode == "oracle":
            res = render_oracle(aset, sub, cfg)
            ops = res["n_samples"].to(torch.long)
            risk = torch.zeros((sub.n_rays,), dtype=st.dtype, device=sub.origin.device)
            n_comp = res["n_components"]
            n_exp = res["n_expensive_components"]
            expensive = res["expensive"]
            weights_vol_slot = res["weights_vol"]
            surf_w = res["surface_weights"]
            depth_out = res["depth"]
        elif mode == "adaptive":
            from .adaptive_renderer import adaptive_core

            res = adaptive_core(aset, sub, cfg)
            ops = res["n_samples"].to(torch.long)
            risk = res["risk"]
            n_comp = res["n_components"].to(torch.long)
            n_exp = res["n_expensive_components"].to(torch.long)
            expensive = res["expensive"]
            weights_vol_slot = res["weights_vol"]
            surf_w = res["surface_weights"]
            depth_out = res["depth"]
        else:  # pragma: no cover
            raise ValueError(f"unknown render mode {mode!r}")

        weights = _expand_weights(weights_vol_slot, surf_w, aset, st, sub)
        centre = _centre_depth_matrix(aset, st, sub)
        wsum = torch.sum(weights, dim=1)
        depth_center = torch.where(
            wsum > 1e-12, torch.sum(weights * centre, dim=1) / torch.clamp(wsum, min=1e-12),
            torch.zeros_like(wsum),
        )
        chunks.append(
            {
                "color": res["color"],
                "depth": depth_out,
                "depth_center": depth_center,
                "normal": res["normal"],
                "transmittance": res["transmittance"],
                "weights": weights,
                "risk": risk,
                "n_samples": ops,
                "n_components": n_comp,
                "n_expensive_components": n_exp,
                "expensive": expensive,
            }
        )
    out = _concat_chunks(chunks)
    for k in ("n_samples", "n_components", "n_expensive_components"):
        out[k] = out[k].to(torch.long)
    return RenderOutput(
        color=out["color"],
        depth=out["depth"],
        normal=out["normal"],
        transmittance=out["transmittance"],
        weights=out["weights"],
        risk=out["risk"],
        n_samples=out["n_samples"],
        n_components=out["n_components"],
        n_expensive_components=out["n_expensive_components"],
        expensive=out["expensive"],
        pixel_ids=batch.pixel_ids,
        depth_center=out["depth_center"],
        depth_native_convention=("center_proxy" if mode == "fast" else "emission_moment"),
    )


def _centre_depth_matrix(aset: ActiveSet, st: SceneTensors, batch: RayBatch) -> torch.Tensor:
    """Per-ray centre depth ``(R, G+S)`` of every primitive in global order.

    Volumes contribute ``mu_t`` (the ray parameter of the closest approach),
    surfels contribute their event depth; inactive primitives get 0.
    """
    r = batch.n_rays
    g = st.n_gaussians
    s = st.n_surfels
    dtype = aset.mu_t.dtype
    dev = aset.mu_t.device
    d_vol = torch.zeros((r, g), dtype=dtype, device=dev)
    if aset.n_vol > 0 and g > 0:
        d_vol = d_vol.scatter(1, aset.vol_idx, aset.mu_t)
    if s > 0:
        st_t = aset.surf["t"]
        st_t = torch.where(aset.surf["active"], st_t, torch.zeros_like(st_t))
        return torch.cat([d_vol, st_t], dim=1)
    return d_vol


def compute_ray_risk(
    scene: Scene,
    batch: RayBatch,
    cfg: RenderConfig,
    tensors: SceneTensors | None = None,
    chunk: int | None = None,
) -> dict[str, np.ndarray]:
    """Risk-only pass (candidate generation + overlap graph + risk score, no integration).

    This is the routing signal used by the budgeted renderer; it never carries
    gradient information and never evaluates the ray integral.
    """
    st = tensors if tensors is not None else scene_to_tensors(scene, cfg)
    chunk = int(chunk or cfg.ray_chunk)
    risks, n_comp, exp_ratio = [], [], []
    for start in range(0, batch.n_rays, chunk):
        sub = batch.slice(slice(start, min(start + chunk, batch.n_rays)))
        aset = build_active_set(st, sub, cfg)
        info = build_components(aset, batch=sub, cfg=cfg)
        items = {
            "depth": aset.item_depth(sub.near),
            "valid": aset.item_valid(),
            "alpha": aset.item_alpha(),
            "color": aset.item_color(),
        }
        order = _sort_by_depth(items["depth"], items["valid"])
        alpha_sorted = _gather_items(items["alpha"], order)
        t_before_sorted, _ = _cumulative_front_to_back(alpha_sorted)
        t_before_slot = torch.zeros_like(t_before_sorted).scatter_(1, order, t_before_sorted)
        risk_ray, _, _ = ray_risk(aset, info, items["alpha"], items["color"], t_before_slot, cfg)
        risks.append(risk_ray.detach().cpu().numpy())
        n_comp.append(info.n_components.detach().cpu().numpy())
        exp_ratio.append((info.n_components > 0).detach().cpu().numpy())
    return {
        "risk": np.concatenate(risks) if risks else np.zeros(0, dtype=np.float64),
        "n_components": np.concatenate(n_comp) if n_comp else np.zeros(0, dtype=np.int64),
        "has_primitives": np.concatenate(exp_ratio) if exp_ratio else np.zeros(0, dtype=bool),
    }


def _expand_weights(
    weights_vol_slot: torch.Tensor,
    surf_w: torch.Tensor,
    aset: ActiveSet,
    st: SceneTensors,
    batch: RayBatch,
) -> torch.Tensor:
    """Expand culled per-ray weights into global primitive order ``(R, G+S)``."""
    r = batch.n_rays
    g = st.n_gaussians
    s = st.n_surfels
    dtype = weights_vol_slot.dtype
    dev = weights_vol_slot.device
    w_vol = torch.zeros((r, g), dtype=dtype, device=dev)
    if aset.n_vol > 0 and g > 0:
        w_vol = w_vol.scatter_add(1, aset.vol_idx, weights_vol_slot)
    if s > 0:
        w_surf = surf_w if surf_w.shape[1] == s else torch.zeros((r, s), dtype=dtype, device=dev)
        return torch.cat([w_vol, w_surf], dim=1)
    return w_vol
