"""Differentiable renderer for the continuous surface-volume Gaussian family.

Two compositing paths share the *same* density model:

``exact``
    Breakpoints at every active primitive's support ends and peak
    (``mu_t - k beta``, ``mu_t``, ``mu_t + k beta``).  Every panel's optical
    depth is analytic (``erf``), so the transmittance is exact at panel edges;
    the emitted colour inside a panel is Gauss-Legendre quadrature of the smooth
    integrand ``T(t) sigma(t) c``.  This is the ``OracleContinuous`` reference
    and the evaluation renderer.

``fast``
    Front-to-back compositing in depth order with one analytic alpha per
    primitive, ``alpha_i = 1 - exp(-int rho_i dt)``.  This is the training
    renderer; its bias against ``exact`` is measured and reported (it is the
    same approximation the v0.1 "fast" path made for overlapping primitives).

Both paths are differentiable w.r.t. centre, tangents, scales, integrated
density, thickness and colour.  ``h`` only enters as the normal-kernel scale, so
``h -> 0`` cannot overflow: the amplitude always appears multiplied by
``beta ~ h`` inside an integral.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .continuous_types import ContinuousScene
from .render_core import RayBatch, gauss_legendre_torch

SQRT2 = float(np.sqrt(2.0))
SQRT2PI = float(np.sqrt(2.0 * np.pi))
SQRT_PI_OVER_2 = float(np.sqrt(np.pi / 2.0))
THREE_HALVES_PI = float((2.0 * np.pi) ** 1.5)
BIG = 1e30
ALPHA_CAP = 1.0 - 1e-12


# --------------------------------------------------------------------------- #
# config / tensors
# --------------------------------------------------------------------------- #
@dataclass
class ContinuousRenderConfig:
    """Numeric knobs of the continuous renderer (recorded with every run)."""

    k_sigma_support: float = 6.0     # support of a primitive along the ray
    k_sigma_panel: float = 6.0       # breakpoints used by the exact panels
    gl_nodes: int = 24               # Gauss-Legendre nodes per panel
    max_active: int = 32             # top-k primitives per ray (exact path)
    cull_footprint: float = 1e-9     # perpendicular attenuation below this -> ray misses
    ray_chunk: int = 64
    dtype: str = "float64"
    device: str = "cpu"
    mode: str = "fast"
    # --- v0.5 renderer-consistency knobs (defaults reproduce v0.4) ---
    panel_scheme: str = "fixed_sigma"   # fixed_sigma | adaptive_support | quantile_support
    tail_correction: str = "none"       # none | analytic | extended
    surface_safe: bool = False          # clamp h to >= h_safe before integration
    h_safe: float = 2e-5
    depth_mode: str = "emission"        # emission | center

    def torch_dtype(self) -> torch.dtype:
        return torch.float64 if self.dtype in ("float64", "double") else torch.float32

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class ContinuousSceneTensors:
    """Flat, differentiable parameterisation of a :class:`ContinuousScene`."""

    center: torch.Tensor
    tangent_u: torch.Tensor
    tangent_v: torch.Tensor
    normal: torch.Tensor
    scale_u: torch.Tensor
    scale_v: torch.Tensor
    thickness: torch.Tensor
    integrated_density: torch.Tensor
    color: torch.Tensor
    primitive_ids: np.ndarray

    @property
    def n_primitives(self) -> int:
        return int(self.center.shape[0])

    @property
    def dtype(self) -> torch.dtype:
        return self.center.dtype

    @property
    def device(self) -> torch.device:
        return self.center.device

    def detach(self) -> "ContinuousSceneTensors":
        return ContinuousSceneTensors(
            center=self.center.detach(), tangent_u=self.tangent_u.detach(),
            tangent_v=self.tangent_v.detach(), normal=self.normal.detach(),
            scale_u=self.scale_u.detach(), scale_v=self.scale_v.detach(),
            thickness=self.thickness.detach(),
            integrated_density=self.integrated_density.detach(),
            color=self.color.detach(), primitive_ids=self.primitive_ids.copy(),
        )


def continuous_scene_to_tensors(
    scene: ContinuousScene, cfg: ContinuousRenderConfig | None = None
) -> ContinuousSceneTensors:
    cfg = cfg or ContinuousRenderConfig()
    dt, dev = cfg.torch_dtype(), torch.device(cfg.device)
    prims = scene.primitives

    def stack(attr: str, shape: tuple[int, ...]) -> torch.Tensor:
        if not prims:
            return torch.zeros(shape, dtype=dt, device=dev)
        return torch.as_tensor(
            np.stack([np.asarray(getattr(p, attr), dtype=np.float64).reshape(shape) for p in prims]),
            dtype=dt, device=dev,
        )

    return ContinuousSceneTensors(
        center=stack("center", (3,)),
        tangent_u=stack("tangent_u", (3,)),
        tangent_v=stack("tangent_v", (3,)),
        normal=stack("normal", (3,)),
        scale_u=torch.as_tensor([p.scale_u for p in prims], dtype=dt, device=dev),
        scale_v=torch.as_tensor([p.scale_v for p in prims], dtype=dt, device=dev),
        thickness=torch.as_tensor([p.thickness for p in prims], dtype=dt, device=dev),
        integrated_density=torch.as_tensor([p.integrated_density for p in prims], dtype=dt, device=dev),
        color=stack("color", (3,)),
        primitive_ids=np.asarray([p.primitive_id for p in prims], dtype=np.int64),
    )


def primitives_from_tensors(
    st: ContinuousSceneTensors, name: str = "trained", rays: list | None = None
) -> ContinuousScene:
    """Rebuild numpy primitives from tensors (evaluation / serialisation)."""
    from .continuous_types import ContinuousGaussian

    data = {
        "center": st.center, "tangent_u": st.tangent_u, "tangent_v": st.tangent_v,
        "normal": st.normal, "scale_u": st.scale_u, "scale_v": st.scale_v,
        "thickness": st.thickness, "integrated_density": st.integrated_density,
        "color": st.color,
    }
    arr = {key: value.detach().cpu().numpy() for key, value in data.items()}
    prims = []
    for i in range(st.n_primitives):
        prims.append(
            ContinuousGaussian(
                center=arr["center"][i],
                tangent_u=arr["tangent_u"][i],
                tangent_v=arr["tangent_v"][i],
                normal=arr["normal"][i],
                scale_u=float(arr["scale_u"][i]),
                scale_v=float(arr["scale_v"][i]),
                thickness=float(arr["thickness"][i]),
                integrated_density=float(arr["integrated_density"][i]),
                color=arr["color"][i],
                primitive_id=int(st.primitive_ids[i]),
                name=name,
            )
        )
    return ContinuousScene(primitives=prims, name=name,
                           rays=list(rays) if rays is not None else [])


# --------------------------------------------------------------------------- #
# outputs
# --------------------------------------------------------------------------- #
@dataclass
class ContinuousRenderOutput:
    color: torch.Tensor            # (R, 3)
    transmittance: torch.Tensor    # (R,)
    depth_center: torch.Tensor     # (R,) CENTER_PROXY
    depth_emission: torch.Tensor   # (R,) EMISSION_MOMENT (== centre in fast mode)
    normal: torch.Tensor           # (R, 3)
    weights: torch.Tensor          # (R, N) per-primitive emission weights
    n_quadrature: torch.Tensor     # (R,) quadrature samples per ray
    alpha_coverage: torch.Tensor   # (R,)
    mode: str
    emission_exact: bool
    pixel_ids: np.ndarray | None = None
    native_depth: str = "emission"

    @property
    def renderer_mode(self) -> str:
        return self.mode

    @property
    def depth(self) -> torch.Tensor:
        return self.depth_center if self.native_depth == "center" else self.depth_emission

    def to_numpy(self) -> dict[str, np.ndarray]:
        def arr(t: torch.Tensor) -> np.ndarray:
            return t.detach().cpu().numpy()

        return {
            "color": arr(self.color),
            "transmittance": arr(self.transmittance),
            "alpha_coverage": arr(self.alpha_coverage),
            "depth": arr(self.depth),
            "depth_center": arr(self.depth_center),
            "depth_emission": arr(self.depth_emission),
            "normal": arr(self.normal),
            "weights": arr(self.weights),
            "n_quadrature": arr(self.n_quadrature),
        }


# --------------------------------------------------------------------------- #
# ray parameters
# --------------------------------------------------------------------------- #
def _ray_parameters(
    st: ContinuousSceneTensors, batch: RayBatch, cfg: ContinuousRenderConfig
) -> dict[str, torch.Tensor]:
    """Batched closed-form ray parameters, every entry shaped ``(R, N)``."""
    n = st.n_primitives
    m = batch.origin[:, None, :] - st.center[None, :, :]                 # (R, N, 3)
    a_u = torch.einsum("rni,ni->rn", m, st.tangent_u)
    a_v = torch.einsum("rni,ni->rn", m, st.tangent_v)
    a_n = torch.einsum("rni,ni->rn", m, st.normal)
    b_u = torch.einsum("ri,ni->rn", batch.direction, st.tangent_u)
    b_v = torch.einsum("ri,ni->rn", batch.direction, st.tangent_v)
    b_n = torch.einsum("ri,ni->rn", batch.direction, st.normal)

    if cfg.surface_safe:
        h_eff = torch.clamp(st.thickness, min=float(cfg.h_safe))
    else:
        h_eff = st.thickness
    su2 = st.scale_u**2
    sv2 = st.scale_v**2
    h2 = h_eff**2
    q2 = torch.clamp(
        b_u**2 / su2[None, :] + b_v**2 / sv2[None, :] + b_n**2 / h2[None, :], min=1e-30
    )
    q1 = b_u / su2[None, :] * a_u + b_v / sv2[None, :] * a_v + b_n / h2[None, :] * a_n
    mu_t = -q1 / q2
    beta = 1.0 / torch.sqrt(q2)

    # q_min evaluated at t* (stable: no q0 - q1^2/q2 cancellation)
    u_m = a_u + b_u * mu_t
    v_m = a_v + b_v * mu_t
    s_m = a_n + b_n * mu_t
    q_min = torch.clamp(
        (u_m / st.scale_u[None, :]) ** 2
        + (v_m / st.scale_v[None, :]) ** 2
        + (s_m / h_eff[None, :]) ** 2,
        min=0.0,
    )
    footprint = torch.exp(-0.5 * q_min)
    amplitude = (
        st.integrated_density[None, :]
        * footprint
        / (THREE_HALVES_PI * st.scale_u[None, :] * st.scale_v[None, :] * h_eff[None, :])
    )
    cos_angle = torch.abs(b_n)

    widen = 2.0 if cfg.tail_correction == "extended" else 1.0
    span = float(cfg.k_sigma_support) * widen * beta
    lo = torch.maximum(mu_t - span, batch.near[:, None])
    hi = torch.minimum(mu_t + span, batch.far[:, None])
    panel_span = float(cfg.k_sigma_panel) * widen * beta
    panel_lo = torch.maximum(mu_t - panel_span, batch.near[:, None])
    panel_hi = torch.minimum(mu_t + panel_span, batch.far[:, None])
    valid = (hi > lo) & (footprint > float(cfg.cull_footprint))
    mu_t = torch.where(torch.isfinite(mu_t), mu_t, torch.zeros_like(mu_t))
    return {
        "mu_t": mu_t, "beta": beta, "q_min": q_min, "footprint": footprint,
        "amplitude": amplitude, "cos_angle": cos_angle,
        "lo": lo, "hi": hi, "panel_lo": panel_lo, "panel_hi": panel_hi,
        "valid": valid, "q2": q2, "h_eff": h_eff,
    }


def _alpha_from_depth(dtau: torch.Tensor) -> torch.Tensor:
    alpha = -torch.expm1(-torch.clamp(dtau, min=0.0))
    return torch.clamp(alpha, max=ALPHA_CAP)


def _scatter(order: torch.Tensor, values: torch.Tensor, n_prims: int) -> torch.Tensor:
    """``out[r, order[r, j]] = values[r, j]`` (functional, differentiable)."""
    out = torch.zeros((order.shape[0], n_prims), dtype=values.dtype, device=values.device)
    return out.scatter(1, order, values)


def _empty_result(n_rays: int, n_prims: int, cfg: ContinuousRenderConfig, device) -> dict:
    dt = cfg.torch_dtype()
    zero = torch.zeros(n_rays, dtype=dt, device=device)
    z3 = torch.zeros((n_rays, 3), dtype=dt, device=device)
    return {
        "color": z3, "transmittance": zero + 1.0, "depth_center": zero,
        "depth_emission": zero, "normal": z3,
        "weights": torch.zeros((n_rays, n_prims), dtype=dt, device=device),
        "n_quadrature": zero, "nan_count": zero,
    }


# --------------------------------------------------------------------------- #
# fast path: depth-sorted analytic alpha
# --------------------------------------------------------------------------- #
def _render_fast(
    st: ContinuousSceneTensors,
    batch: RayBatch,
    cfg: ContinuousRenderConfig,
    color_matrix: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    n_rays = int(batch.origin.shape[0])
    n_prims = st.n_primitives
    dt, dev = cfg.torch_dtype(), batch.origin.device
    if n_prims == 0 or n_rays == 0:
        return _empty_result(n_rays, n_prims, cfg, dev)

    p = _ray_parameters(st, batch, cfg)
    z_lo = (p["lo"] - p["mu_t"]) / (SQRT2 * p["beta"])
    z_hi = (p["hi"] - p["mu_t"]) / (SQRT2 * p["beta"])
    dtau = p["amplitude"] * SQRT_PI_OVER_2 * p["beta"] * (torch.erf(z_hi) - torch.erf(z_lo))
    zero = torch.zeros_like(dtau)
    dtau = torch.where(p["valid"], torch.clamp(dtau, min=0.0), zero)

    if cfg.tail_correction == "analytic":
        # mass outside the +-k sigma support window, split over the two ends;
        # only added when the window is fully inside the ray range
        k = float(cfg.k_sigma_support)
        outside = 1.0 - float(math.erf(k / SQRT2))
        tail = p["amplitude"] * SQRT2PI * p["beta"] * outside
        unclipped = (p["lo"] > batch.near[:, None]) & (p["hi"] < batch.far[:, None])
        dtau = dtau + torch.where(p["valid"] & unclipped, tail, zero)

    alpha = _alpha_from_depth(dtau)
    key = torch.where(p["valid"], p["mu_t"], torch.full_like(p["mu_t"], BIG))
    order = torch.argsort(key, dim=1)
    alpha_s = torch.gather(alpha, 1, order)
    one_minus = 1.0 - alpha_s
    cum = torch.cumprod(one_minus, dim=1)
    t_before = torch.cat([torch.ones_like(cum[:, :1]), cum[:, :-1]], dim=1)
    w_sorted = t_before * alpha_s

    if color_matrix is None:
        color_src = st.color[None, :, :].expand(n_rays, -1, -1)
    else:
        color_src = color_matrix
    color_sorted = torch.gather(color_src, 1, order[:, :, None].expand(-1, -1, 3))
    color = torch.einsum("rn,rni->ri", w_sorted, color_sorted)
    weights = _scatter(order, w_sorted, n_prims)

    wsum = weights.sum(dim=1)
    center_depth = torch.where(
        wsum > 0.0, (weights * p["mu_t"]).sum(dim=1) / torch.clamp(wsum, min=1e-30),
        torch.zeros_like(wsum),
    )
    normal = torch.einsum("rn,ni->ri", weights, st.normal)
    normal = torch.where(
        wsum[:, None] > 0.0,
        normal / torch.clamp(torch.linalg.norm(normal, dim=1, keepdim=True), min=1e-30),
        torch.zeros_like(normal),
    )
    nan_count = torch.isnan(color).any(dim=1).to(dt) + torch.isnan(center_depth).to(dt)
    return {
        "color": color, "transmittance": cum[:, -1],
        "depth_center": center_depth, "depth_emission": center_depth,
        "normal": normal, "weights": weights,
        "n_quadrature": torch.zeros_like(wsum), "nan_count": nan_count,
    }


# --------------------------------------------------------------------------- #
# exact path: analytic panels + Gauss-Legendre colour integration
# --------------------------------------------------------------------------- #
def _scheme_breakpoints(cfg: ContinuousRenderConfig) -> tuple[float, list[float]]:
    """Return ``(z_max, interior_z)`` for the configured panel scheme."""
    widen = 2.0 if cfg.tail_correction == "extended" else 1.0
    k = float(cfg.k_sigma_panel) * widen
    scheme = str(cfg.panel_scheme)
    if scheme == "fixed_sigma":
        return k, [0.0]
    if scheme == "adaptive_support":
        return k, [-2.0, -1.0, 0.0, 1.0, 2.0]
    if scheme == "quantile_support":
        zmax = min(k, 2.575829)
        return zmax, [-1.644854, 0.0, 1.644854]
    raise ValueError(f"unknown panel_scheme {scheme!r}")


def _render_exact(
    st: ContinuousSceneTensors,
    batch: RayBatch,
    cfg: ContinuousRenderConfig,
    color_matrix: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    n_rays = int(batch.origin.shape[0])
    n_prims = st.n_primitives
    dt, dev = cfg.torch_dtype(), batch.origin.device
    if n_prims == 0 or n_rays == 0:
        return _empty_result(n_rays, n_prims, cfg, dev)

    p = _ray_parameters(st, batch, cfg)
    k = int(min(cfg.max_active, n_prims))
    score = torch.where(p["valid"], p["footprint"], torch.full_like(p["footprint"], -1.0))
    _vals, idx = torch.topk(score, k=k, dim=1)

    def g(name: str) -> torch.Tensor:
        return torch.gather(p[name], 1, idx)

    mu = g("mu_t"); beta = g("beta"); amp = g("amplitude"); sel_valid = g("valid")

    zmax, interior = _scheme_breakpoints(cfg)
    zmax_t = torch.as_tensor(zmax, dtype=dt, device=dev) * beta
    pan_lo = torch.maximum(mu - zmax_t, batch.near[:, None])
    pan_hi = torch.minimum(mu + zmax_t, batch.far[:, None])
    parts = [pan_lo]
    for z in interior:
        parts.append(torch.clamp(mu + float(z) * beta, min=batch.near[:, None], max=batch.far[:, None]))
    parts.append(pan_hi)
    fill = torch.stack(parts, dim=2).reshape(n_rays, k * len(parts))       # (R, K*Z)
    far_col = batch.far[:, None].expand(-1, k * len(parts))
    fill = torch.where(sel_valid.reshape(n_rays, k, 1).expand(-1, -1, len(parts))
                       .reshape(n_rays, k * len(parts)), fill, far_col)
    bps = torch.cat([batch.near[:, None], batch.far[:, None], fill], dim=1)
    bps, _ = torch.sort(bps, dim=1)

    left = bps[:, :-1]
    right = bps[:, 1:]
    width = right - left
    panel_valid = width > 0.0
    mid = 0.5 * (left + right)
    half = 0.5 * torch.clamp(width, min=0.0)

    z_lo = (left[:, :, None] - mu[:, None, :]) / (SQRT2 * beta[:, None, :])
    z_hi = (right[:, :, None] - mu[:, None, :]) / (SQRT2 * beta[:, None, :])
    dtau_k = amp[:, None, :] * SQRT_PI_OVER_2 * beta[:, None, :] * (torch.erf(z_hi) - torch.erf(z_lo))
    mask_k = sel_valid[:, None, :] & panel_valid[:, :, None]
    dtau_k = torch.where(mask_k, torch.clamp(dtau_k, min=0.0), torch.zeros_like(dtau_k))
    dtau_panel = dtau_k.sum(dim=2)                                        # (R, P)

    # NOTE (v0.5): the panel path needs no tail correction - every panel's optical
    # depth is an erf difference, so summing the panels over [near, far] already
    # equals the analytic full-line integral; "analytic" is therefore a no-op here
    # and "extended" only widens the panel extent (colour quadrature resolution).
    cum = torch.cumsum(dtau_panel, dim=1)
    t_left = torch.exp(-(cum - dtau_panel))
    transmittance = torch.exp(-cum[:, -1])

    gl_x, gl_w = gauss_legendre_torch(int(cfg.gl_nodes), dt, dev)
    t_nodes = mid[:, :, None] + half[:, :, None] * gl_x[None, None, :]
    w_nodes = half[:, :, None] * gl_w[None, None, :]
    wn = torch.where(panel_valid[:, :, None], w_nodes, torch.zeros_like(w_nodes))

    tn = t_nodes[:, :, :, None]
    sigma_nodes = amp[:, None, None, :] * torch.exp(
        -((tn - mu[:, None, None, :]) ** 2) / (2.0 * beta[:, None, None, :] ** 2)
    )
    lam_nodes = amp[:, None, None, :] * SQRT_PI_OVER_2 * beta[:, None, None, :] * (
        torch.erf((tn - mu[:, None, None, :]) / (SQRT2 * beta[:, None, None, :]))
        - torch.erf((left[:, :, None, None] - mu[:, None, None, :]) / (SQRT2 * beta[:, None, None, :]))
    )
    mask_nodes = sel_valid[:, None, None, :] & panel_valid[:, :, None, None]
    sigma_nodes = torch.where(mask_nodes, sigma_nodes, torch.zeros_like(sigma_nodes))
    lam_nodes = torch.where(mask_nodes, lam_nodes, torch.zeros_like(lam_nodes))

    sigma_sum = sigma_nodes.sum(dim=3)
    t_node = t_left[:, :, None] * torch.exp(-lam_nodes.sum(dim=3))
    base = wn * t_node

    if color_matrix is None:
        color_src = st.color[None, :, :].expand(n_rays, -1, -1)
    else:
        color_src = color_matrix
    color_sel = torch.gather(color_src, 1, idx[:, :, None].expand(-1, -1, 3))
    emission_rgb = torch.einsum("rpgk,rki->rpgi", sigma_nodes, color_sel)
    color = (base[:, :, :, None] * emission_rgb).sum(dim=(1, 2))

    emission = base * sigma_sum
    den = emission.sum(dim=(1, 2))
    num = (emission * t_nodes).sum(dim=(1, 2))
    depth_emission = torch.where(den > 0.0, num / torch.clamp(den, min=1e-30),
                                 torch.zeros_like(den))

    weights_sel = (base[:, :, :, None] * sigma_nodes).sum(dim=(1, 2))
    weights = _scatter(idx, weights_sel, n_prims)
    wsum = weights.sum(dim=1)
    center_depth = torch.where(
        wsum > 0.0, (weights * p["mu_t"]).sum(dim=1) / torch.clamp(wsum, min=1e-30),
        torch.zeros_like(wsum),
    )
    normal = torch.einsum("rn,ni->ri", weights, st.normal)
    normal = torch.where(
        wsum[:, None] > 0.0,
        normal / torch.clamp(torch.linalg.norm(normal, dim=1, keepdim=True), min=1e-30),
        torch.zeros_like(normal),
    )
    n_quad = torch.full_like(transmittance, float(int(left.shape[1]) * int(cfg.gl_nodes)))
    nan_count = torch.isnan(color).any(dim=1).to(dt) + torch.isnan(depth_emission).to(dt)
    return {
        "color": color, "transmittance": transmittance,
        "depth_center": center_depth, "depth_emission": depth_emission,
        "normal": normal, "weights": weights,
        "n_quadrature": n_quad, "nan_count": nan_count,
    }


# --------------------------------------------------------------------------- #
# public entry points
# --------------------------------------------------------------------------- #
def render_rays_continuous(
    batch: RayBatch,
    tensors: ContinuousSceneTensors,
    cfg: ContinuousRenderConfig | None = None,
    chunk: int | None = None,
    color_matrix: torch.Tensor | None = None,
) -> ContinuousRenderOutput:
    """Render a ray batch through one of the two compositing paths."""
    cfg = cfg or ContinuousRenderConfig()
    mode = str(cfg.mode)
    if mode not in ("fast", "exact"):
        raise ValueError(f"unknown mode {mode!r} (expected 'fast' or 'exact')")
    if tensors.dtype != batch.dtype:
        # float32 renders need a float32 ray batch; keeps every caller dtype-safe
        batch = RayBatch(
            origin=batch.origin.to(tensors.dtype),
            direction=batch.direction.to(tensors.dtype),
            near=batch.near.to(tensors.dtype),
            far=batch.far.to(tensors.dtype),
            pixel_ids=batch.pixel_ids,
        )
    n = int(batch.origin.shape[0])
    if n == 0:
        res = _empty_result(0, tensors.n_primitives, cfg, batch.origin.device)
    else:
        step = int(chunk or cfg.ray_chunk)
        chunks = []
        for start in range(0, n, step):
            stop = min(start + step, n)
            sub = RayBatch(
                origin=batch.origin[start:stop],
                direction=batch.direction[start:stop],
                near=batch.near[start:stop],
                far=batch.far[start:stop],
                pixel_ids=None if batch.pixel_ids is None else batch.pixel_ids[start:stop],
            )
            fn = _render_fast if mode == "fast" else _render_exact
            chunks.append(fn(tensors, sub, cfg, color_matrix))
        res = {key: torch.cat([c[key] for c in chunks], dim=0) for key in chunks[0]}

    return ContinuousRenderOutput(
        color=res["color"],
        transmittance=res["transmittance"],
        depth_center=res["depth_center"],
        depth_emission=res["depth_emission"],
        normal=res["normal"],
        weights=res["weights"],
        n_quadrature=res["n_quadrature"],
        alpha_coverage=1.0 - res["transmittance"],
        mode=mode,
        emission_exact=mode == "exact",
        pixel_ids=batch.pixel_ids,
        native_depth=str(cfg.depth_mode),
    )


def render_scene_continuous(
    scene: ContinuousScene,
    cfg: ContinuousRenderConfig | None = None,
    mode: str | None = None,
) -> ContinuousRenderOutput:
    cfg = cfg or ContinuousRenderConfig()
    mode = mode or cfg.mode
    cfg_run = ContinuousRenderConfig(**{**cfg.as_dict(), "mode": mode})
    st = continuous_scene_to_tensors(scene, cfg_run)
    batch = RayBatch.from_rays(scene.rays, _as_render_config(cfg_run))
    return render_rays_continuous(batch, st, cfg_run)


def _as_render_config(cfg: ContinuousRenderConfig):
    """A ``render_core.RenderConfig`` that only carries dtype / device / chunking."""
    from .render_core import RenderConfig

    return RenderConfig(
        dtype=cfg.dtype, device=cfg.device, ray_chunk=cfg.ray_chunk,
        k_sigma_support=cfg.k_sigma_support, k_sigma_interval=cfg.k_sigma_support,
    )


def render_buffers_continuous(
    scene: ContinuousScene, cfg: ContinuousRenderConfig | None = None, mode: str | None = None
) -> dict[str, np.ndarray]:
    """Render the scene's rays and reshape into ``(H, W)`` / ``(H, W, 3)`` buffers."""
    cfg = cfg or ContinuousRenderConfig()
    out = render_scene_continuous(scene, cfg, mode=mode)
    data = out.to_numpy()
    h, w = scene.image_shape()
    pids = out.pixel_ids
    if pids is None:
        pids = np.asarray([r.pixel_id if r.pixel_id is not None else (-1, -1) for r in scene.rays])
    rows, cols = pids[:, 0], pids[:, 1]
    buffers: dict[str, Any] = {}
    for key in ("color", "normal"):
        buf = np.zeros((h, w, 3), dtype=np.float64)
        buf[rows, cols] = data[key]
        buffers[key] = buf
    for key in ("transmittance", "depth", "depth_center", "depth_emission",
                "alpha_coverage", "n_quadrature"):
        buf = np.zeros((h, w), dtype=np.float64)
        buf[rows, cols] = np.asarray(data[key], dtype=np.float64)
        buffers[key] = buf
    buffers["weights"] = data["weights"]
    buffers["pixel_ids"] = pids
    buffers["n_rays"] = np.array([len(scene.rays)])
    return buffers


def continuous_ground_truth(scene: ContinuousScene, cfg: ContinuousRenderConfig):
    """High-precision reference buffers of a continuous scene."""
    from .types import GroundTruth

    cfg_eval = ContinuousRenderConfig(**{**cfg.as_dict(), "mode": "exact", "dtype": "float64"})
    buf = render_buffers_continuous(scene, cfg_eval, mode="exact")
    return GroundTruth(
        color=buf["color"],
        depth=buf["depth_emission"],
        normal=buf["normal"],
        transmittance=buf["transmittance"],
        alpha_coverage=1.0 - buf["transmittance"],
        num_samples=buf["n_quadrature"],
        resolution=buf["color"].shape[:2],
    )


# --------------------------------------------------------------------------- #
# independent brute-force reference (dense tensors quadrature, numpy)
# --------------------------------------------------------------------------- #
def reference_render_ray(
    scene: ContinuousScene, ray, n_samples: int = 65536, k_sigma: float = 8.0
) -> dict[str, float]:
    """Independent reference: dense trapezoid/midpoint integration of the ODE.

    This is *not* the panel scheme: it samples ``sigma(t)`` on a uniform grid
    covering the union of the primitives' supports and integrates
    ``dT = -sigma T dt``, ``d(emission) = sigma T c dt`` with a cumulative
    trapezoid rule.  Used only for accuracy tests.
    """
    prims = scene.primitives
    if not prims:
        return {"color": np.zeros(3), "transmittance": 1.0,
                "depth_center": 0.0, "depth_emission": 0.0}
    # union support
    lo = np.inf
    hi = -np.inf
    params = []
    for prim in prims:
        p = prim.ray_parameters(ray, k_sigma=k_sigma * 2.0)
        lo = min(lo, p.interval_near)
        hi = max(hi, p.interval_far)
        params.append(p)
    lo = max(lo, ray.near)
    hi = min(hi, ray.far)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return {"color": np.zeros(3), "transmittance": 1.0,
                "depth_center": 0.0, "depth_emission": 0.0}
    t = np.linspace(lo, hi, int(n_samples))
    dt = t[1] - t[0]
    sigma = np.zeros_like(t)
    for prim, p in zip(prims, params):
        sigma += p.amplitude * np.exp(-((t - p.mu_t) ** 2) / (2.0 * p.beta**2))
    colors = np.stack([prim.color for prim in prims])               # (N, 3)
    weighted = np.zeros((t.size, 3))
    for prim, p in zip(prims, params):
        weighted += (p.amplitude * np.exp(-((t - p.mu_t) ** 2) / (2.0 * p.beta**2)))[:, None] * prim.color
    tau_cum = np.concatenate([[0.0], np.cumsum(0.5 * (sigma[1:] + sigma[:-1]) * dt)])
    trans = np.exp(-tau_cum)
    emission = 0.5 * (trans[1:, None] * weighted[1:] + trans[:-1, None] * weighted[:-1])
    emission_sum = emission.sum(axis=0) * dt
    weight_sum = float(0.5 * (trans[1:] * sigma[1:] + trans[:-1] * sigma[:-1]).sum() * dt)
    moment_num = float(0.5 * ((t[1:] * trans[1:] * sigma[1:]) + (t[:-1] * trans[:-1] * sigma[:-1])).sum() * dt)
    depth_emission = moment_num / weight_sum if weight_sum > 1e-300 else 0.0
    # centre proxy: weights per primitive
    w = np.zeros(len(prims))
    for i, p in enumerate(params):
        s_i = p.amplitude * np.exp(-((t - p.mu_t) ** 2) / (2.0 * p.beta**2))
        w[i] = float(0.5 * (trans[1:] * s_i[1:] + trans[:-1] * s_i[:-1]).sum() * dt)
    centers = np.asarray([p.mu_t for p in params])
    depth_center = float(w @ centers / w.sum()) if w.sum() > 1e-300 else 0.0
    return {
        "color": emission_sum,                 # absolute radiance: dimmed by transmittance
        "coverage": float(weight_sum),         # int T sigma dt
        "transmittance": float(trans[-1]),
        "depth_center": depth_center,
        "depth_emission": float(depth_emission),
    }
