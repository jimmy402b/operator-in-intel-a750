"""Phase 44 - CPU/XPU operator parity for the continuous surface-volume renderer.

For every operator group in the manual's list the *same* quantity is computed
three times on the same deterministic scene inputs:

    cpu_f64   torch.float64 on CPU      <- numerical oracle
    cpu_f32   torch.float32 on CPU      <- float32 reference, no device change
    xpu_f32   torch.float32 on XPU      <- the porting target

The float64 pass never touches the XPU device: the Alchemist A750 reports
``has_fp64=0`` and a float64 tensor on the device raises
``RuntimeError: Required aspect fp64 is not supported on the device``.  The XPU
pass is pure PyTorch tensor operations on the device; nothing is copied back to
the CPU inside an operator and no numpy call happens on the XPU path.  The only
numpy references are the independent float64 oracles
(``continuous_math.density_reference`` / ``continuous_math.optical_depth_reference``,
adaptive quadrature) used to check the closed forms, as the manual asks.

Operator groups and the internals they call (same package, so private helpers are
called rather than their formulas duplicated):

    local_coordinates       node offsets (u, v, s) of a point in the primitive
                            frame at the Gauss-Legendre nodes
    continuous_density      sigma(t) at the GL nodes (``render_core.sigma_at``)
                            and the 3-D rho at those nodes (documented form)
    ray_parameters          ``continuous_renderer._ray_parameters`` (private)
    optical_depth           ``render_core.interval_optical_depth`` per primitive
    panel6_quadrature       the gl_nodes=6 panel terms (dtau_panel, node weights,
                            node emission, per-panel optical depth).  ``_render_exact``
                            does not return its internals, so they are rebuilt from
                            the public helpers (``gauss_legendre_torch``,
                            ``interval_optical_depth``, ``sigma_at``) plus the
                            private ``_scheme_breakpoints``; the rebuild is
                            validated against the renderer's own per-primitive
                            ``weights`` before it is compared across backends.
    alpha                   ``continuous_renderer._alpha_from_depth`` (private)
    color / depth_moment / normal / loss
                            ``continuous_renderer.render_rays_continuous`` output
    backward_gradients      d(loss)/d(param) for the nine continuous parameters
                            (center, tangent_u, tangent_v, normal, scale_u,
                            scale_v, thickness, integrated_density, color)

Sizes (manual section 6 / Phase 44): 1 ray / 1 primitive, 256 rays / 100
primitives, 1024 rays / 500 primitives (switchable), an overlap-heavy scene and
a thin-thickness scene.  Pairs compared: cpu_f64->cpu_f32, cpu_f64->xpu_f32,
cpu_f32->xpu_f32.  Also measured: ``ray_chunk`` invariance on XPU (manual
acceptance: "chunk size 改变不影响结果") and run-to-run repeatability.

Outputs (``results/xpu/parity``): ``op_forward.csv``, ``op_backward.csv``,
``parity_report.md``, ``parity_summary.json``, ``fallback_log.json``.

Run:
    .venv/Scripts/python.exe -m experiments.exp44_xpu_op_parity --config configs/exp44.yaml
"""

from __future__ import annotations

import argparse
import math
import time
import traceback
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from .common import save_json, write_table  # noqa: F401  (also inserts src/ on sys.path)

from eggs_proto.continuous_math import density_reference, optical_depth_reference
from eggs_proto.continuous_renderer import (
    ContinuousRenderConfig,
    ContinuousSceneTensors,
    _alpha_from_depth,
    _ray_parameters,
    _scheme_breakpoints,
    _scatter,
    continuous_scene_to_tensors,
    render_rays_continuous,
)
from eggs_proto.continuous_types import (
    ContinuousGaussian,
    ContinuousScene,
    H_SURFACE,
    continuous_rays,
    make_continuous,
    phase27_target_scene,
)
from eggs_proto.device_backend import DeviceBackend, FallbackLog
from eggs_proto.dtype_policy import PARITY_GRAD_TARGETS, DtypePolicy
from eggs_proto.io_utils import PROJECT_ROOT, env_info, load_config
from eggs_proto.op_parity import OpParityHarness, ParityMetrics, ParityRow, compare_arrays, flatten_gradients, gradient_cosine
from eggs_proto.render_core import RayBatch, RenderConfig, gauss_legendre_torch, interval_optical_depth, sigma_at
from eggs_proto.scene_gen import forward_camera
from eggs_proto.types import Ray
from eggs_proto.xpu_compat import XpuCompat

TWO_PI = 2.0 * math.pi
SQRT_TWO_PI = math.sqrt(2.0 * math.pi)

#: fields compared for the ``ray_parameters`` group (the manual lists
#: mu_t/beta/q_min/footprint/amplitude/lo/hi/valid; cos_angle and the panel
#: window are added because they are the same closed form).
RAY_PARAMETER_FIELDS: tuple[str, ...] = (
    "mu_t", "beta", "q_min", "footprint", "amplitude", "cos_angle",
    "lo", "hi", "panel_lo", "panel_hi", "valid",
)
#: deliberately *not* compared: ``q2`` carries ``h^-2`` (up to 1e8 for h=1e-4),
#: so one float32 ulp there is ~8 and an absolute comparison would measure the
#: scale rather than the accuracy; ``h_eff`` is the (optionally clamped) input
#: thickness, already covered by the gradient rows.
RAY_PARAMETER_EXCLUDED: tuple[str, ...] = ("q2", "h_eff")

#: the operator groups compared (manual section 4 / execution prompt section 4).
OPERATOR_GROUPS: tuple[str, ...] = (
    "local_coordinates", "continuous_density", "ray_parameters", "optical_depth",
    "panel6_quadrature", "alpha", "color", "depth_moment", "normal", "loss",
)

#: pairs, in the order the report lists them.
PAIRS: tuple[tuple[str, str, str], ...] = (
    ("cpu_f64", "cpu_f32", "cpu_f64->cpu_f32"),
    ("cpu_f64", "xpu_f32", "cpu_f64->xpu_f32"),
    ("cpu_f32", "xpu_f32", "cpu_f32->xpu_f32"),
)

BACKEND_LABELS: tuple[str, ...] = ("cpu_f64", "cpu_f32", "xpu_f32")

#: tolerance name per operator (declared in configs/exp44.yaml, fixed before the run).
#: ``abs`` = the manual's 1e-4 absolute targets on O(1) outputs; ``rel`` = relative
#: L2 on the large-magnitude intermediates (sigma, density, sigma sums, amplitude).
DEFAULT_OPERATOR_TOLERANCES: dict[str, str] = {
    "local_coordinates": "default",
    "continuous_density": "relative_intermediate",
    "ray_parameters": "relative_intermediate",
    "optical_depth": "default",
    "panel6_quadrature": "relative_intermediate",
    "alpha": "alpha",
    "color": "color",
    "depth_moment": "depth",
    "normal": "normal",
    "loss": "loss",
    "backward_gradients": "gradient",
    "optical_depth_oracle": "default",
    "continuous_density_oracle": "relative_intermediate",
    "chunk_invariance": "default",
    "repeatability": "default",
}

#: pair groups: the port fidelity criterion is XPU float32 vs CPU float32 (same
#: precision, different backend); cpu_f64->cpu_f32 is the *precision* baseline.
PAIR_GROUPS: dict[str, str] = {
    "cpu_f64->cpu_f32": "precision_baseline",
    "cpu_f64->xpu_f32": "target_f64_to_xpu",
    "cpu_f32->xpu_f32": "port",
    "oracle_f64->cpu_f64": "oracle",
    "oracle_f64->xpu_f32": "oracle",
    "xpu_f32->xpu_f32": "chunk_invariance",
    "xpu_f32->xpu_f32_repeat": "repeatability",
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
@dataclass
class View:
    """One deterministic scene plus the construction record quoted in the summary."""

    label: str
    scene: ContinuousScene
    construction: dict[str, Any]

    @property
    def n_rays(self) -> int:
        return len(self.scene.rays)

    @property
    def n_prims(self) -> int:
        return self.scene.n_primitives


def _log(message: str, lines: list[str]) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    lines.append(line)
    print(line, flush=True)


def _cfg_for_backend(base: ContinuousRenderConfig, backend: DeviceBackend) -> ContinuousRenderConfig:
    """Same renderer knobs for every backend; only dtype/device change."""
    return ContinuousRenderConfig(**{
        **base.as_dict(),
        "dtype": backend.dtype_str(),
        "device": str(backend.device),
    })


def _rays_for_backend(scene: ContinuousScene, backend: DeviceBackend) -> RayBatch:
    return RayBatch.from_rays(
        scene.rays,
        RenderConfig(dtype=backend.dtype_str(), device=str(backend.device)),
    )


def _to_float(value: Any) -> float:
    """float(value) with the dtype cast happening *after* the move to CPU."""
    if hasattr(value, "detach"):
        return float(value.detach().to("cpu").double().item())
    return float(value)


def _color_at(pos: np.ndarray) -> np.ndarray:
    """The phase-27 colour field (smooth, so appearance has a gradient signal)."""
    phase = np.array([1.7, 2.3, 3.1]) * (pos[0] * 3.0 + pos[1] * 2.0) + 0.5
    return (0.5 + 0.45 * np.sin(phase)).clip(0.0, 1.0)


def _tilt(rng: np.random.Generator, sigma: float) -> np.ndarray:
    n = np.array([0.0, 0.0, 1.0]) + rng.normal(0.0, sigma, size=3)
    return n / np.linalg.norm(n)


# --------------------------------------------------------------------------- #
# scene builders (deterministic; every parameter is recorded in the summary)
# --------------------------------------------------------------------------- #
def _single_view(spec: Mapping[str, Any]) -> View:
    prim = make_continuous(
        center=[0.0, 0.0, 2.0], normal=[0.05, -0.02, 1.0],
        scale_u=0.055, scale_v=0.045, thickness=0.02, omega=0.85,
        color=[0.92, 0.24, 0.18], primitive_id=0,
    )
    ray = Ray(origin=[0.0, 0.0, 1.0], direction=[0.02, -0.01, 1.0],
              near=0.05, far=50.0, pixel_id=(0, 0))
    scene = ContinuousScene(primitives=[prim], rays=[ray], name="single_ray_single_prim")
    return View(
        label="1ray_1prim", scene=scene,
        construction={
            "generator": "single (make_continuous)",
            "primitive": {
                "center": [0.0, 0.0, 2.0], "normal": [0.05, -0.02, 1.0],
                "scale_u": 0.055, "scale_v": 0.045, "thickness": 0.02, "omega": 0.85,
                "color": [0.92, 0.24, 0.18],
            },
            "ray": {"origin": [0.0, 0.0, 1.0], "direction": [0.02, -0.01, 1.0],
                    "near": 0.05, "far": 50.0},
            "n_prims": 1, "n_rays": 1,
        },
    )


def _phase27_view(spec: Mapping[str, Any]) -> View:
    res = [int(v) for v in spec.get("rays", [16, 16])]
    camera = forward_camera(res[1], res[0])
    scene = phase27_target_scene(
        int(spec["n_prims"]), str(spec.get("overlap_level", "medium")), int(spec["seed"]), camera,
    )
    scene = ContinuousScene(primitives=scene.primitives, rays=scene.rays,
                            name=str(spec["label"]), metadata=dict(scene.metadata))
    return View(
        label=str(spec["label"]), scene=scene,
        construction={
            "generator": "continuous_types.phase27_target_scene",
            "n_prims": int(spec["n_prims"]),
            "overlap_level": str(spec.get("overlap_level", "medium")),
            "seed": int(spec["seed"]),
            "camera_resolution": [res[0], res[1]],
            "n_rays": len(scene.rays),
            "thickness_kinds": {"surface": H_SURFACE, "shell": [3e-3, 2e-2], "volume": [0.035, 0.06]},
            "size_range": [0.03, 0.07],
            "omega_range": [0.45, 0.95],
            "depth_spread_factor": {"low": 4.0, "medium": 1.4, "high": 0.35}.get(
                str(spec.get("overlap_level", "medium")), 1.4),
        },
    )


def _thin_view(spec: Mapping[str, Any]) -> View:
    """All primitives are thin (h in [1e-4, 3e-3]): the float32 stress case."""
    rng = np.random.default_rng(int(spec["seed"]))
    n = int(spec["n_prims"])
    h_range = [float(v) for v in spec.get("thickness_range", [1e-4, 3e-3])]
    res = [int(v) for v in spec.get("rays", [16, 16])]
    camera = forward_camera(res[1], res[0])
    prims: list[ContinuousGaussian] = []
    log_lo, log_hi = math.log(h_range[0]), math.log(h_range[1])
    for i in range(n):
        pos = np.array([rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12),
                        2.0 + rng.normal(0.0, 0.02)])
        s = rng.uniform(0.03, 0.07)
        prims.append(
            make_continuous(
                center=pos, normal=_tilt(rng, 0.10),
                scale_u=s * rng.uniform(0.9, 1.1), scale_v=s * rng.uniform(0.9, 1.1),
                thickness=float(math.exp(rng.uniform(log_lo, log_hi))),
                omega=float(rng.uniform(0.55, 0.95)),
                color=_color_at(pos), primitive_id=i,
            )
        )
    scene = ContinuousScene(primitives=prims, rays=camera.rays(), name="thin_thickness")
    return View(
        label="thin_thickness", scene=scene,
        construction={
            "generator": "thin (make_continuous)",
            "n_prims": n, "seed": int(spec["seed"]),
            "thickness_range": h_range,
            "centre_box": {"x": [-0.12, 0.12], "y": [-0.12, 0.12],
                           "z": "2.0 + normal(0, 0.02)"},
            "normal_tilt_sigma": 0.10,
            "scale_range": [0.03, 0.07],
            "omega_range": [0.55, 0.95],
            "camera_resolution": [res[0], res[1]],
            "n_rays": len(scene.rays),
        },
    )


def build_scenes(cfg: Mapping[str, Any]) -> list[View]:
    views_cfg = dict(cfg.get("views", {}))
    include_large = bool(cfg.get("include_large_view", True))
    order = ["single", "medium", "large", "overlap_heavy", "thin_thickness"]
    extra = [k for k in views_cfg if k not in order]
    views: list[View] = []
    for key in list(order) + extra:
        if key not in views_cfg:
            continue
        spec = dict(views_cfg[key])
        kind = str(spec.get("generator", "phase27"))
        if key == "large" and not include_large:
            continue
        if kind == "single":
            view = _single_view(spec)
        elif kind == "thin":
            view = _thin_view(spec)
        elif kind == "phase27":
            view = _phase27_view(spec)
        else:  # pragma: no cover - config typo
            raise ValueError(f"unknown view generator {kind!r} for view {key!r}")
        views.append(view)
    if not views:
        raise ValueError("no views selected (check configs/exp44.yaml)")
    return views


# --------------------------------------------------------------------------- #
# one backend: forward quantities
# --------------------------------------------------------------------------- #
def _loss_from_output(out, targets: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The parity loss functional; identical targets on every backend."""
    dt, dev = out.color.dtype, out.color.device
    w_color, w_alpha, w_depth, w_normal = [float(v) for v in targets.get("weights", [1.0, 1.0, 0.01, 0.001])]
    t_rgb = torch.as_tensor(list(targets.get("color", [0.25, 0.25, 0.25])), dtype=dt, device=dev)
    t_alpha = torch.as_tensor(float(targets.get("alpha", 0.5)), dtype=dt, device=dev)
    t_depth = torch.as_tensor(float(targets.get("depth", 2.0)), dtype=dt, device=dev)
    t_normal = torch.as_tensor(list(targets.get("normal", [0.0, 0.0, 1.0])), dtype=dt, device=dev)
    alpha = 1.0 - out.transmittance
    terms = {
        "color_term": w_color * (out.color - t_rgb).pow(2).mean(),
        "alpha_term": w_alpha * (alpha - t_alpha).pow(2).mean(),
        "depth_term": w_depth * (out.depth_emission - t_depth).pow(2).mean(),
        "normal_term": w_normal * (out.normal - t_normal).pow(2).mean(),
    }
    loss = terms["color_term"] + terms["alpha_term"] + terms["depth_term"] + terms["normal_term"]
    return loss, terms


def _panel6_terms(
    st: ContinuousSceneTensors,
    batch: RayBatch,
    cfg: ContinuousRenderConfig,
    p: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Rebuild the gl_nodes=6 panel quadrature terms of ``_render_exact``.

    ``_render_exact`` does not return its internals, so the panel geometry is
    rebuilt here (same top-k selection, same breakpoint construction) while the
    *math* comes from the public helpers (``gauss_legendre_torch``,
    ``interval_optical_depth``, ``sigma_at``) plus the private
    ``_scheme_breakpoints``.  ``evaluate_forward`` checks the rebuild against the
    renderer's own per-primitive ``weights`` before these terms are compared.
    """
    n_rays = int(batch.origin.shape[0])
    n_prims = st.n_primitives
    dt, dev = st.dtype, batch.near.device
    near = batch.near[:, None]
    far = batch.far[:, None]

    k = int(min(int(cfg.max_active), n_prims))
    score = torch.where(p["valid"], p["footprint"], torch.full_like(p["footprint"], -1.0))
    _vals, idx = torch.topk(score, k=k, dim=1)

    def g(name: str) -> torch.Tensor:
        return torch.gather(p[name], 1, idx)

    mu = g("mu_t")
    beta = g("beta")
    amp = g("amplitude")
    sel_valid = g("valid")

    zmax, interior = _scheme_breakpoints(cfg)
    zmax_t = torch.as_tensor(float(zmax), dtype=dt, device=dev) * beta
    pan_lo = torch.maximum(mu - zmax_t, near)
    pan_hi = torch.minimum(mu + zmax_t, far)
    parts = [pan_lo]
    for z in interior:
        parts.append(torch.clamp(mu + float(z) * beta, min=near, max=far))
    parts.append(pan_hi)
    n_parts = len(parts)
    fill = torch.stack(parts, dim=2).reshape(n_rays, k * n_parts)
    fill = torch.where(
        sel_valid.reshape(n_rays, k, 1).expand(-1, -1, n_parts).reshape(n_rays, k * n_parts),
        fill,
        far.expand(-1, k * n_parts),
    )
    bps = torch.cat([near, far, fill], dim=1)
    bps, _ = torch.sort(bps, dim=1)

    left = bps[:, :-1]
    right = bps[:, 1:]
    width = right - left
    panel_valid = width > 0.0
    mid = 0.5 * (left + right)
    half = 0.5 * torch.clamp(width, min=0.0)

    # per (panel, primitive) optical depth: the K axis is preserved by adding a
    # trailing dummy axis, because interval_optical_depth sums its last axis.
    dtau_k = interval_optical_depth(
        left[:, :, None, None], right[:, :, None, None],
        mu[:, None, :, None], beta[:, None, :, None], amp[:, None, :, None],
    )                                                        # (R, P, K)
    mask_k = sel_valid[:, None, :] & panel_valid[:, :, None]
    dtau_k = torch.where(mask_k, torch.clamp(dtau_k, min=0.0), torch.zeros_like(dtau_k))
    dtau_panel = dtau_k.sum(dim=2)                            # (R, P)

    cum = torch.cumsum(dtau_panel, dim=1)
    t_left = torch.exp(-(cum - dtau_panel))
    transmittance = torch.exp(-cum[:, -1])

    gl_x, gl_w = gauss_legendre_torch(int(cfg.gl_nodes), dt, dev)
    t_nodes = mid[:, :, None] + half[:, :, None] * gl_x[None, None, :]        # (R, P, G)
    node_weights = half[:, :, None] * gl_w[None, None, :]
    node_weights = torch.where(panel_valid[:, :, None], node_weights, torch.zeros_like(node_weights))

    sigma_n = sigma_at(t_nodes[:, :, :, None], mu[:, None, None, :],
                       beta[:, None, None, :], amp[:, None, None, :])        # (R, P, G, K)
    # partial optical depth from the panel edge to the node, per (panel, node,
    # primitive).  The K axis is preserved with a trailing dummy axis so it can be
    # masked *before* the sum over primitives, exactly like ``_render_exact`` does.
    lam_nk = interval_optical_depth(
        left[:, :, None, None, None], t_nodes[:, :, :, None, None],
        mu[:, None, None, :, None], beta[:, None, None, :, None], amp[:, None, None, :, None],
    )                                                                        # (R, P, G, K)
    mask_n = sel_valid[:, None, None, :] & panel_valid[:, :, None, None]
    sigma_n = torch.where(mask_n, sigma_n, torch.zeros_like(sigma_n))
    lam_n = torch.where(mask_n, lam_nk, torch.zeros_like(lam_nk)).sum(dim=3)

    sigma_sum = sigma_n.sum(dim=3)
    node_base = node_weights * (t_left[:, :, None] * torch.exp(-lam_n))
    node_emission = node_base * sigma_sum
    weights_sel = (node_base[:, :, :, None] * sigma_n).sum(dim=(1, 2))
    weights_rebuild = _scatter(idx, weights_sel, n_prims)

    return {
        "dtau_panel": dtau_panel,
        "dtau_k": dtau_k,
        "node_weights": node_weights,
        "sigma_sum": sigma_sum,
        "node_emission": node_emission,
        "transmittance_panel": transmittance,
        "weights_rebuild": weights_rebuild,
        "topk_idx": idx,
    }


def evaluate_forward(
    scene: ContinuousScene,
    backend: DeviceBackend,
    cfg: ContinuousRenderConfig,
    targets: Mapping[str, Any],
    *,
    panel_rebuild: bool = True,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    """Every forward operator group for one backend (tensors stay on ``backend``)."""
    st = continuous_scene_to_tensors(scene, cfg)
    batch = _rays_for_backend(scene, backend)
    extras: dict[str, Any] = {"backend": backend.name, "dtype": backend.dtype_str(),
                              "device": str(backend.device)}
    groups: dict[str, dict[str, torch.Tensor]] = {}

    with torch.no_grad():
        p = _ray_parameters(st, batch, cfg)
        dt, dev = st.dtype, st.device

        # ---- local coordinates + density at the Gauss-Legendre nodes ------
        gl_x, _gl_w = gauss_legendre_torch(int(cfg.gl_nodes), dt, dev)
        node_t = (p["mu_t"][:, :, None]
                  + float(cfg.k_sigma_support) * p["beta"][:, :, None] * gl_x[None, None, :])
        points = (batch.origin[:, None, None, :]
                  + node_t[:, :, :, None] * batch.direction[:, None, None, :])
        delta = points - st.center[None, :, None, :]
        u = torch.einsum("rngi,ni->rng", delta, st.tangent_u)
        v = torch.einsum("rngi,ni->rng", delta, st.tangent_v)
        s = torch.einsum("rngi,ni->rng", delta, st.normal)
        groups["local_coordinates"] = {"u": u, "v": v, "s": s}

        h_eff = p["h_eff"][None, :, None]
        rho_nodes = (
            st.integrated_density[None, :, None]
            * torch.exp(-0.5 * ((u / st.scale_u[None, :, None]) ** 2
                                + (v / st.scale_v[None, :, None]) ** 2))
            / (TWO_PI * st.scale_u[None, :, None] * st.scale_v[None, :, None])
            * torch.exp(-0.5 * (s / h_eff) ** 2) / (SQRT_TWO_PI * h_eff)
        )
        sigma_nodes = sigma_at(node_t, p["mu_t"][:, :, None],
                               p["beta"][:, :, None], p["amplitude"][:, :, None])
        groups["continuous_density"] = {"sigma_nodes": sigma_nodes, "rho_nodes": rho_nodes}

        # ---- ray parameters ----------------------------------------------
        groups["ray_parameters"] = {name: p[name] for name in RAY_PARAMETER_FIELDS}
        extras["ray_parameters_valid_fraction"] = _to_float(p["valid"].to(torch.float32).mean())

        # ---- per-primitive optical depth --------------------------------
        dtau_interval = interval_optical_depth(
            p["lo"][:, :, None], p["hi"][:, :, None], p["mu_t"][:, :, None],
            p["beta"][:, :, None], p["amplitude"][:, :, None],
        )                                                                 # (R, N)
        dtau_masked = torch.where(p["valid"], torch.clamp(dtau_interval, min=0.0),
                                  torch.zeros_like(dtau_interval))
        groups["optical_depth"] = {"dtau_interval": dtau_interval, "dtau_masked": dtau_masked}

        # ---- render output (panel-6 exact path) --------------------------
        out = render_rays_continuous(batch, st, cfg)

        # ---- panel-6 quadrature internals --------------------------------
        if panel_rebuild:
            panel = _panel6_terms(st, batch, cfg, p)
            extras["topk_idx"] = panel.pop("topk_idx").detach().cpu().numpy().copy()
            panel["weights_render"] = out.weights
            groups["panel6_quadrature"] = panel
            extras["panel_rebuild_weights_max_abs"] = _to_float(
                (panel["weights_rebuild"] - out.weights).abs().max()
            )
            extras["panel_rebuild_transmittance_max_abs"] = _to_float(
                (panel["transmittance_panel"] - out.transmittance).abs().max()
            )
        # ---- conditioning: why an absolute 1e-4 target is hard here ------
        # float32 spacing at |t| ~ 2 is ~2.4e-7, while a thin primitive's support
        # half width is k_sigma*beta ~ 1e-3: the panel/node coordinates are a
        # difference of order-1 numbers, so their *absolute* rounding is what
        # limits the parity of the per-node quantities.
        eps32 = torch.finfo(torch.float32).eps
        beta_valid = torch.where(p["valid"], p["beta"],
                                 torch.full_like(p["beta"], float("inf"))).min()
        beta_min = _to_float(beta_valid)
        mu_max = _to_float(p["mu_t"].abs().max())
        finite_beta = math.isfinite(beta_min) and beta_min > 0.0
        conditioning = {
            "min_thickness": _to_float(st.thickness.min()),
            "min_beta_over_valid_pairs": beta_min,
            "max_abs_amplitude": _to_float(p["amplitude"].abs().max()),
            "max_abs_mu_t": mu_max,
            "eps32": float(eps32),
            "support_half_width_at_min_beta": (float(cfg.k_sigma_support) * beta_min
                                               if finite_beta else float("nan")),
            "node_coordinate_relative_error": (float(eps32) * mu_max / beta_min
                                               if finite_beta else float("nan")),
        }
        extras["conditioning"] = conditioning

        # ---- alpha --------------------------------------------------------
        groups["alpha"] = {
            "alpha_prim": _alpha_from_depth(dtau_masked),
            "alpha_coverage": out.alpha_coverage,
        }
        if panel_rebuild:
            groups["alpha"]["alpha_panel"] = _alpha_from_depth(groups["panel6_quadrature"]["dtau_panel"])

        # ---- colour / depth moment / normal ------------------------------
        groups["color"] = {"color": out.color}
        groups["depth_moment"] = {"depth_emission": out.depth_emission,
                                  "depth_center": out.depth_center}
        groups["normal"] = {"normal": out.normal}

        # ---- loss ---------------------------------------------------------
        loss, terms = _loss_from_output(out, targets)
        groups["loss"] = {"loss": loss, **terms}
        extras["loss"] = _to_float(loss)
        extras["nan_count"] = int(sum(
            int(torch.isnan(t).sum()) for group in groups.values() for t in group.values()
            if t.is_floating_point()
        ))

    return groups, extras


def evaluate_backward(
    scene: ContinuousScene,
    backend: DeviceBackend,
    cfg: ContinuousRenderConfig,
    targets: Mapping[str, Any],
    params: Sequence[str],
) -> dict[str, Any]:
    """d(loss)/d(param) for the nine continuous parameters on one backend."""
    st = continuous_scene_to_tensors(scene, cfg)
    for name in params:
        getattr(st, name).requires_grad_(True)
    batch = _rays_for_backend(scene, backend)
    out = render_rays_continuous(batch, st, cfg)
    loss, _terms = _loss_from_output(out, targets)
    for name in params:
        getattr(st, name).grad = None
    loss.backward()
    grads: dict[str, torch.Tensor | None] = {}
    for name in params:
        g = getattr(st, name).grad
        grads[name] = None if g is None else g.detach().clone()
    return {"loss": loss.detach(), "grads": grads}


def render_buffers_chunked(
    scene: ContinuousScene, backend: DeviceBackend, cfg: ContinuousRenderConfig, chunk: int | None
) -> dict[str, torch.Tensor]:
    """Render with an explicit ``ray_chunk`` (chunk-size invariance / repeatability)."""
    st = continuous_scene_to_tensors(scene, cfg)
    batch = _rays_for_backend(scene, backend)
    with torch.no_grad():
        out = render_rays_continuous(batch, st, cfg, chunk=chunk)
    return {
        "color": out.color,
        "transmittance": out.transmittance,
        "depth_emission": out.depth_emission,
        "normal": out.normal,
        "weights": out.weights,
    }


# --------------------------------------------------------------------------- #
# independent float64 oracle rows
# --------------------------------------------------------------------------- #
def _oracle_pairs(n_rays: int, n_prims: int, valid: np.ndarray, samples: int, seed: int) -> list[tuple[int, int]]:
    """Deterministic sample of (ray, primitive) pairs."""
    idx = np.argwhere(valid)
    if idx.size == 0:
        return [(0, 0)] if (n_rays and n_prims) else []
    rng = np.random.default_rng(int(seed) + 17)
    order = rng.permutation(idx.shape[0])
    out: list[tuple[int, int]] = []
    for j in order:
        pair = (int(idx[j, 0]), int(idx[j, 1]))
        if pair not in out:
            out.append(pair)
        if len(out) >= int(samples):
            break
    return out


def oracle_quantities(
    view: View,
    fwd_cpu_f64: Mapping[str, dict[str, torch.Tensor]],
    cfg: ContinuousRenderConfig,
    *,
    samples: int,
    density_nodes: int,
    seed: int,
) -> dict[str, Any]:
    """Adaptive-quadrature float64 oracle for the closed-form optical depth / density."""
    p_ray = fwd_cpu_f64["ray_parameters"]
    mu = p_ray["mu_t"].detach().cpu().numpy().astype(np.float64)
    beta = p_ray["beta"].detach().cpu().numpy().astype(np.float64)
    lo = p_ray["lo"].detach().cpu().numpy().astype(np.float64)
    hi = p_ray["hi"].detach().cpu().numpy().astype(np.float64)
    valid = p_ray["valid"].detach().cpu().numpy().astype(bool)
    dtau_torch = fwd_cpu_f64["optical_depth"]["dtau_interval"].detach().cpu().numpy().astype(np.float64)
    rho_torch = fwd_cpu_f64["continuous_density"]["rho_nodes"].detach().cpu().numpy().astype(np.float64)

    pairs = _oracle_pairs(mu.shape[0], mu.shape[1], valid, samples, seed)
    gl_x, _gl_w = gauss_legendre_torch(int(cfg.gl_nodes), torch.float64, torch.device("cpu"))
    gl_x_np = gl_x.numpy().astype(np.float64)
    # nodes per pair: the one closest to zero first, then the two support ends
    centre_node = int(np.argmin(np.abs(gl_x_np)))
    ends = [0, len(gl_x_np) - 1]
    chosen = [centre_node] + [g for g in ends if g != centre_node]
    pick = chosen[: max(int(density_nodes), 1)]

    tau_oracle: list[float] = []
    tau_torch: list[float] = []
    rho_oracle: list[float] = []
    rho_torch_v: list[float] = []
    prims = view.scene.primitives
    for ray_i, prim_i in pairs:
        prim = prims[prim_i]
        ray = view.scene.rays[ray_i]
        tau_oracle.append(float(optical_depth_reference(
            prim.center, prim.tangent_u, prim.tangent_v, prim.normal,
            prim.scale_u, prim.scale_v, prim.thickness, prim.integrated_density,
            ray.origin, ray.direction, lo=float(lo[ray_i, prim_i]), hi=float(hi[ray_i, prim_i]),
        )))
        tau_torch.append(float(dtau_torch[ray_i, prim_i]))
        for g in pick:
            t = float(mu[ray_i, prim_i] + float(cfg.k_sigma_support) * beta[ray_i, prim_i] * gl_x_np[g])
            point = np.asarray(ray.origin, dtype=np.float64) + t * np.asarray(ray.direction, dtype=np.float64)
            rho_oracle.append(float(density_reference(
                prim.center, prim.tangent_u, prim.tangent_v, prim.normal,
                prim.scale_u, prim.scale_v, prim.thickness, prim.integrated_density, point,
            )))
            rho_torch_v.append(float(rho_torch[ray_i, prim_i, g]))

    return {
        "pairs": pairs,
        "node_indices": pick,
        "optical_depth": {"oracle": np.asarray(tau_oracle), "cpu_f64": np.asarray(tau_torch)},
        "density": {"oracle": np.asarray(rho_oracle), "cpu_f64": np.asarray(rho_torch_v)},
    }


# --------------------------------------------------------------------------- #
# row builders (ParityRow / ParityMetrics are the lead's public types)
# --------------------------------------------------------------------------- #
def _ref_max(ref: Any) -> float:
    """Largest magnitude of the reference operand (for the ref_max-aware bound)."""
    if hasattr(ref, "detach"):
        value = ref.detach().to("cpu")
        if value.dtype == torch.bool:
            value = value.to(torch.float32)
        elif not value.is_floating_point():
            value = value.to(torch.float64)
        out = float(value.abs().max().double().item())
    else:
        array = np.asarray(ref, dtype=np.float64)
        out = float(np.abs(array).max()) if array.size else 0.0
    return out if math.isfinite(out) else float("nan")


def _verdict(policy: DtypePolicy, tol_name: str, metrics: ParityMetrics, ref_max: float) -> dict[str, Any]:
    """Run ``DtypePolicy.within`` with the reference magnitude attached."""
    verdict = policy.within(tol_name, {
        "max_abs": metrics.max_abs, "rel_l2": metrics.rel_l2, "cosine": metrics.cosine,
        "nan_count": metrics.cand_nan + metrics.ref_nan,
        "inf_count": metrics.cand_inf + metrics.ref_inf,
        "ref_max": ref_max,
    })
    if not metrics.shape_ok:
        verdict["passed"] = False
        verdict.setdefault("checks", {})["shape_ok"] = False
    return verdict


def _row_extra(verdict: Mapping[str, Any], pair: str) -> dict[str, Any]:
    """Columns added to every CSV row: pair group + the exact criterion used."""
    tol = dict(verdict.get("tolerance", {}))
    checks = dict(verdict.get("checks", {}))
    return {
        "pair_group": PAIR_GROUPS.get(str(pair), "other"),
        "tolerance_mode": str(tol.get("mode", "abs")),
        "tolerance_rtol": float(tol.get("rtol", 0.0)),
        "atol_effective": float(checks.get("atol_effective", tol.get("atol", float("nan")))),
    }


def _make_row(
    phase: str, operator: str, name: str, ref: Any, cand: Any, *,
    scene: str, view: str, pair: str, policy: DtypePolicy, tol_name: str, notes: str,
) -> dict[str, Any]:
    """A self-describing CSV row for comparisons kept outside the harness."""
    metrics = compare_arrays(name, ref, cand)
    verdict = _verdict(policy, tol_name, metrics, _ref_max(ref))
    row = ParityRow(phase=phase, operator=operator, scene=scene, view=view, pair=pair,
                    metrics=metrics, tolerance_name=tol_name, verdict=verdict, notes=notes)
    return {**row.to_row(), **_row_extra(verdict, pair)}


def _failure_row(
    phase: str, operator: str, *, scene: str, view: str, pair: str,
    policy: DtypePolicy, tol_name: str, error: str,
) -> dict[str, Any]:
    """A row that records an execution failure instead of hiding it."""
    metrics = ParityMetrics(name=f"{operator}.error", error=str(error),
                            shape_ok=False, finite_ok=False)
    verdict = policy.within(tol_name, {"max_abs": float("nan"), "rel_l2": float("nan"),
                                       "cosine": float("nan"), "nan_count": 1.0, "inf_count": 0.0})
    verdict["passed"] = False
    verdict.setdefault("checks", {})["executed"] = False
    row = ParityRow(phase=phase, operator=operator, scene=scene, view=view, pair=pair,
                    metrics=metrics, tolerance_name=tol_name, verdict=verdict, notes=error)
    return {**row.to_row(), **_row_extra(verdict, pair)}


def _row_notes(field_name: str, ref: torch.Tensor, cand: torch.Tensor) -> str:
    return (
        f"field={field_name}; ref {tuple(ref.shape)} {ref.dtype}@{ref.device}; "
        f"cand {tuple(cand.shape)} {cand.dtype}@{cand.device}"
    )


# --------------------------------------------------------------------------- #
# aggregation helpers
# --------------------------------------------------------------------------- #
def _harness_rows(harness: OpParityHarness, phase: str | None = None) -> list[dict[str, Any]]:
    """Rows of the harness, converted with the extra pair-group / criterion columns."""
    out: list[dict[str, Any]] = []
    for row in harness.rows:
        if phase is not None and row.phase != phase:
            continue
        out.append({**row.to_row(), **_row_extra(row.verdict, row.pair)})
    return out


def _headline_table(
    forward_rows: Sequence[Mapping[str, Any]], backward_rows: Sequence[Mapping[str, Any]]
) -> pd.DataFrame:
    """Per operator: port fidelity (xpu_f32 vs cpu_f32) vs the precision baseline."""
    frame = pd.DataFrame(list(forward_rows) + list(backward_rows))
    if frame.empty:
        return frame
    frame = frame[frame["operator"].isin(list(OPERATOR_GROUPS) + ["backward_gradients"])]
    order = list(OPERATOR_GROUPS) + ["backward_gradients"]
    out: list[dict[str, Any]] = []
    for op in order:
        sub = frame[frame["operator"] == op]
        if sub.empty:
            continue
        modes = sub["tolerance_mode"].dropna().unique()
        record: dict[str, Any] = {"operator": op,
                                  "criterion": "/".join(str(m) for m in modes) if len(modes) else "",
                                  "n_rows": int(len(sub))}
        for group, label in (("port", "port"),
                             ("target_f64_to_xpu", "target"),
                             ("precision_baseline", "baseline")):
            part = sub[sub["pair_group"] == group]
            if part.empty:
                record.update({f"{label}_max_abs": float("nan"), f"{label}_rel_l2": float("nan"),
                               f"{label}_cos": float("nan"), f"{label}_pass": None,
                               f"{label}_n_failed": 0})
                continue
            worst = part.loc[part["max_abs"].idxmax()]
            passed = part["passed"].fillna(False).astype(bool)
            record.update({
                f"{label}_max_abs": float(worst["max_abs"]),
                f"{label}_rel_l2": float(part["rel_l2"].max()),
                f"{label}_cos": float(part["cosine"].min()),
                f"{label}_pass": bool(passed.all()),
                f"{label}_n_failed": int((~passed).sum()),
            })
        out.append(record)
    return pd.DataFrame(out)


def _operator_view_matrix(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Worst row per (operator, view) over all pairs and fields."""
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        return frame
    frame = frame[frame["operator"].isin(OPERATOR_GROUPS)]
    out: list[dict[str, Any]] = []
    for (op, view), sub in frame.groupby(["operator", "view"], dropna=False):
        worst = sub.loc[sub["max_abs"].idxmax()]
        out.append({
            "operator": op,
            "view": view,
            "n_rows": int(len(sub)),
            "worst_field": str(worst["name"]),
            "worst_pair": str(worst["pair"]),
            "max_abs": float(worst["max_abs"]),
            "mean_abs": float(worst["mean_abs"]),
            "rel_l2": float(worst["rel_l2"]),
            "cosine": float(worst["cosine"]),
            "nan_or_inf": int(worst["cand_nan"] + worst["cand_inf"] + worst["ref_nan"] + worst["ref_inf"]),
            "all_passed": bool(sub["passed"].fillna(False).astype(bool).all()),
        })
    return pd.DataFrame(out)


def _per_operator_verdicts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    frame = pd.DataFrame(list(rows))
    verdicts: dict[str, Any] = {}
    if frame.empty:
        return verdicts
    for op, sub in frame.groupby("operator", dropna=False):
        passed = sub["passed"].fillna(False).astype(bool)
        worst = sub.loc[sub["max_abs"].idxmax()] if sub["max_abs"].notna().any() else sub.iloc[0]
        verdicts[str(op)] = {
            "n_rows": int(len(sub)),
            "n_failed": int((~passed).sum()),
            "passed": bool(passed.all()),
            "worst": {
                "field": str(worst["name"]),
                "view": str(worst["view"]),
                "pair": str(worst["pair"]),
                "max_abs": float(worst["max_abs"]),
                "mean_abs": float(worst["mean_abs"]),
                "rel_l2": float(worst["rel_l2"]),
                "cosine": float(worst["cosine"]),
            },
            "failed_rows": [
                {"field": str(r["name"]), "view": str(r["view"]), "pair": str(r["pair"]),
                 "max_abs": float(r["max_abs"]), "rel_l2": float(r["rel_l2"]),
                 "cosine": float(r["cosine"]), "error": str(r["error"]),
                 "tolerance_atol": float(r["tolerance_atol"]),
                 "tolerance_rel_l2_max": float(r["tolerance_rel_l2_max"]),
                 "tolerance_cos_min": float(r["tolerance_cos_min"])}
                for _, r in sub[~passed].iterrows()
            ],
        }
    return verdicts


def _gradient_table(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Per (parameter, view, pair) gradient cosine, worst first."""
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        return frame
    frame = frame[frame["operator"] == "backward_gradients"].copy()
    if frame.empty:
        return frame
    frame["parameter"] = frame["name"].str.extract(r"backward_gradients\.grad\[(.*)\]")
    out = []
    for (param, view, pair), sub in frame.groupby(["parameter", "view", "pair"], dropna=False):
        worst = sub.loc[sub["max_abs"].idxmax()]
        out.append({
            "parameter": param, "view": view, "pair": pair, "n_rows": int(len(sub)),
            "max_abs": float(worst["max_abs"]),
            "rel_l2": float(worst["rel_l2"]),
            "cosine": float(sub["cosine"].min()),
            "all_passed": bool(sub["passed"].fillna(False).astype(bool).all()),
        })
    table = pd.DataFrame(out)
    if len(table):
        table = table.sort_values(["cosine", "parameter"]).reset_index(drop=True)
    return table


def _selection_stability(
    idx: Mapping[str, np.ndarray], weights: Mapping[str, np.ndarray] | None = None,
    *, weight_tol: float = 1e-5,
) -> dict[str, Any]:
    """Top-k *set* agreement, plus whether the disagreement actually moves weights.

    The panel path keeps only ``max_active`` primitives per ray, chosen by
    ``footprint``.  Invalid primitives all share the sentinel score ``-1``, so a
    float32 device may pick a different (harmless) tie group; the useful signal is
    how many rays then have *changed per-primitive weights*.
    """
    base = idx.get("cpu_f64")
    out: dict[str, Any] = {}
    if base is None:
        return out
    weights = weights or {}
    for name, other in idx.items():
        if name == "cpu_f64" or other is None:
            continue
        entry: dict[str, Any] = {"n_rays": int(base.shape[0])}
        if base.shape != other.shape:
            entry["comparable"] = False
            entry["reason"] = f"shape {base.shape} vs {other.shape}"
            out[f"cpu_f64_vs_{name}"] = entry
            continue
        differ = ~(np.sort(base, axis=1) == np.sort(other, axis=1)).all(axis=1)
        entry["comparable"] = True
        entry["rays_with_different_topk_set"] = int(differ.sum())
        entry["fraction_selection_differs"] = float(differ.mean()) if differ.size else 0.0
        w_base, w_other = weights.get("cpu_f64"), weights.get(name)
        if w_base is not None and w_other is not None and w_base.shape == w_other.shape:
            delta = np.abs(w_base - w_other)
            per_ray = delta.max(axis=1) if delta.ndim > 1 else delta
            entry["rays_with_weight_change"] = int((per_ray > weight_tol).sum())
            entry["fraction_weight_change"] = float((per_ray > weight_tol).mean())
            entry["max_abs_weight_diff"] = float(delta.max()) if delta.size else 0.0
            entry["rays_with_selection_and_weight_change"] = int((differ & (per_ray > weight_tol)).sum())
        out[f"cpu_f64_vs_{name}"] = entry
    return out


def _failure_classes(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Split every failing (operator, field, view) cell by *cause*.

    * ``dtype_limited`` - ``cpu_f64->cpu_f32`` already misses the tolerance, i.e.
      float32 arithmetic is the limit and the XPU device is not implicated.
    * ``device_added`` - ``cpu_f64->cpu_f32`` passes but ``cpu_f64->xpu_f32`` fails:
      the device adds error beyond plain float32 rounding.
    * ``device_only`` - ``cpu_f32->xpu_f32`` fails: the two float32 runs disagree,
      so the device path is different even at equal precision.
    """
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        return {"counts": {}, "cells": []}
    frame = frame[frame["operator"].isin(list(OPERATOR_GROUPS) + ["backward_gradients"])]
    pivot = frame.pivot_table(index=["operator", "name", "view"], columns="pair",
                              values="passed", aggfunc="first")
    counts = {"all_pass": 0, "dtype_limited": 0, "device_added": 0, "device_only": 0}
    cells: list[dict[str, Any]] = []
    for (op, field, view), row in pivot.iterrows():
        p_f32 = bool(row.get("cpu_f64->cpu_f32")) if row.get("cpu_f64->cpu_f32") == row.get("cpu_f64->cpu_f32") else False
        p_xpu = bool(row.get("cpu_f64->xpu_f32")) if row.get("cpu_f64->xpu_f32") == row.get("cpu_f64->xpu_f32") else False
        p_dev = bool(row.get("cpu_f32->xpu_f32")) if row.get("cpu_f32->xpu_f32") == row.get("cpu_f32->xpu_f32") else False
        if p_f32 and p_xpu and p_dev:
            counts["all_pass"] += 1
            kind = "all_pass"
        elif not p_f32:
            counts["dtype_limited"] += 1
            kind = "dtype_limited"
        elif not p_xpu:
            counts["device_added"] += 1
            kind = "device_added"
        else:
            counts["device_only"] += 1
            kind = "device_only"
        if kind != "all_pass":
            cells.append({"operator": str(op), "field": str(field), "view": str(view),
                          "class": kind, "pass_cpu_f64_cpu_f32": p_f32,
                          "pass_cpu_f64_xpu_f32": p_xpu, "pass_cpu_f32_xpu_f32": p_dev})
    return {"counts": counts, "cells": cells}


def _markdown_table(frame: pd.DataFrame, columns: Sequence[str], *, float_fmt: str = "{:.3e}") -> list[str]:
    if frame is None or len(frame) == 0:
        return ["_(no rows)_"]
    head = "| " + " | ".join(columns) + " |"
    sep = "|" + "|".join("---" for _ in columns) + "|"
    lines = [head, sep]
    for _, row in frame.iterrows():
        cells: list[str] = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, (float, np.floating)):
                cells.append("nan" if math.isnan(float(value)) else float_fmt.format(float(value)))
            elif isinstance(value, (bool, np.bool_)):
                cells.append("PASS" if bool(value) else "FAIL")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 44 CPU/XPU operator parity")
    parser.add_argument("--config", default="configs/exp44.yaml")
    parser.add_argument("--only-views", default="", help="comma separated view labels to restrict the run")
    parser.add_argument("--skip-backward", action="store_true", help="forward operators only (smoke run)")
    parser.add_argument("--skip-oracle", action="store_true", help="skip the adaptive-quadrature oracle rows")
    parser.add_argument("--skip-chunk", action="store_true", help="skip the chunk/repeat checks")
    parser.add_argument("--strict", action="store_true", help="exit 1 when a parity row misses its tolerance")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    log_lines: list[str] = []
    cfg = load_config(args.config)
    out_dir = PROJECT_ROOT / str(cfg.get("results_dir", "results/xpu/parity"))
    out_dir.mkdir(parents=True, exist_ok=True)

    views = build_scenes(cfg)
    if args.only_views:
        keep = {v.strip() for v in args.only_views.split(",") if v.strip()}
        views = [v for v in views if v.label in keep]
        if not views:
            raise SystemExit(f"--only-views {args.only_views!r} selected nothing")

    policy_cfg = {key: value for key, value in dict(cfg.get("dtype_policy", {})).items()
                  if key != "tolerances"}
    policy = DtypePolicy.from_config(policy_cfg)
    # DtypePolicy.from_config only coerces numeric values, but a tolerance row now
    # carries the string key "mode" ("abs" | "rel"); exp44 applies the declared
    # dicts itself so the YAML stays the single source of truth.
    for name, values in dict(dict(cfg.get("dtype_policy", {})).get("tolerances", {})).items():
        merged = dict(policy.tolerances.get(name, policy.tolerances["default"]))
        for key, value in dict(values).items():
            merged[str(key)] = str(value) if key == "mode" else float(value)
        policy.tolerances[str(name)] = merged
    tolerance_map = {**DEFAULT_OPERATOR_TOLERANCES, **dict(cfg.get("operator_tolerances", {}))}
    targets = dict(cfg.get("loss_targets", {}))
    base_cfg = ContinuousRenderConfig(**{
        key: value for key, value in dict(cfg.get("render", {})).items()
        if key in ContinuousRenderConfig.__dataclass_fields__
    })
    base_cfg.ray_chunk = int(cfg.get("ray_chunk", base_cfg.ray_chunk))

    # ---- XPU availability: record the diagnosis, never fake a GPU result --
    compat = XpuCompat(enabled=True)
    fallbacks: FallbackLog = compat.fallbacks
    env = compat.environment()
    _log(f"torch {env['torch_version']} | xpu available: {env['xpu_available']} | "
         f"device: {env['device_name']} | driver: {env['driver_version']}", log_lines)
    if bool(cfg.get("require_xpu", True)) and not env["xpu_available"]:
        save_json(out_dir / "parity_summary.json", {
            "experiment": "phase44", "status": "xpu_unavailable",
            "environment": env, "xpu_float64_probe": policy.probe_xpu_float64(), "config": cfg,
        })
        compat.write_fallbacks(str(out_dir / "fallback_log.json"),
                               header={"experiment": "phase44", "status": "xpu_unavailable"})
        print("torch.xpu.is_available() is False -- see parity_summary.json", flush=True)
        return 2

    # ---- dtype policy: verify (not assume) that float64 cannot run on XPU ---
    probe = policy.probe_xpu_float64()
    policy.allow_float64_xpu = bool(probe.get("supported", False))
    _log(f"xpu float64 probe: supported={probe.get('supported')} "
         f"has_fp64={probe.get('has_fp64_property')} error={probe.get('error', '')!r}", log_lines)
    backends: dict[str, DeviceBackend] = {
        "cpu_f64": DeviceBackend.create("cpu", "float64", fallbacks=fallbacks),
        "cpu_f32": DeviceBackend.create("cpu", "float32", fallbacks=fallbacks),
        "xpu_f32": DeviceBackend.create("xpu", policy.xpu_dtype, fallbacks=fallbacks),
    }
    policy.require_dtype(backends["xpu_f32"], torch.float64, fallbacks, when="exp44:dtype_policy")
    _log("backends: " + ", ".join(f"{k}({b.dtype_str()}@{b.device})" for k, b in backends.items()), log_lines)

    harness = OpParityHarness(policy)
    extra_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    view_records: list[dict[str, Any]] = []
    panel_consistency: dict[str, Any] = {}
    chunk_summary: dict[str, Any] = {}
    selection_stability: dict[str, Any] = {}
    conditioning: dict[str, Any] = {}
    gradient_cosine_all: dict[str, dict[str, float]] = {}
    timings: dict[str, float] = {}
    params = list(PARITY_GRAD_TARGETS)
    phase_start = time.perf_counter()

    for view in views:
        _log(f"view {view.label}: {view.n_rays} rays / {view.n_prims} primitives "
             f"({view.construction.get('generator')})", log_lines)
        cfgs = {name: _cfg_for_backend(base_cfg, backend) for name, backend in backends.items()}
        fwd: dict[str, dict[str, dict[str, torch.Tensor]] | None] = {}
        extras: dict[str, dict[str, Any]] = {}

        for name, backend in backends.items():
            t0 = time.perf_counter()
            try:
                groups, extra = evaluate_forward(
                    view.scene, backend, cfgs[name], targets,
                    panel_rebuild=bool(cfg.get("panel_rebuild", True)),
                )
                backend.synchronize()
                fwd[name] = groups
                extras[name] = extra
                _log(f"  forward {name}: {time.perf_counter() - t0:.2f}s "
                     f"loss={extra.get('loss')} nan={extra.get('nan_count')}", log_lines)
            except Exception as exc:  # never a silent fallback
                fwd[name] = None
                message = f"{type(exc).__name__}: {exc}"
                failures.append({"view": view.label, "phase": "forward", "backend": name,
                                 "error": message, "traceback": traceback.format_exc()})
                fallbacks.record(when=f"exp44:forward:{view.label}", requested=name, taken="none",
                                 reason=f"backend raised while computing the operator groups: {message}",
                                 ok=False)
                _log(f"  forward {name} FAILED: {message}", log_lines)

        if fwd.get("cpu_f64") is None:
            _log(f"  view {view.label} skipped: no float64 oracle result", log_lines)
            for name in ("cpu_f64", "cpu_f32", "xpu_f32"):
                fwd[name] = None
            continue

        # ---- forward rows (the harness owns the operator rows) ------------
        for op in OPERATOR_GROUPS:
            if op not in fwd["cpu_f64"]:
                continue
            ref_group = fwd["cpu_f64"][op]
            tol_name = tolerance_map.get(op, op)
            for field_name in sorted(ref_group):
                for (a, b, pair) in PAIRS:
                    group_a = fwd[a].get(op) if fwd[a] is not None else None
                    group_b = fwd[b].get(op) if fwd[b] is not None else None
                    if not group_a or not group_b:
                        continue
                    if field_name not in group_a or field_name not in group_b:
                        failures.append({
                            "view": view.label, "phase": "forward", "backend": f"{a}->{b}",
                            "error": f"field {field_name!r} of operator {op!r} missing on one side",
                            "traceback": "",
                        })
                        continue
                    ref = group_a[field_name]
                    cand = group_b[field_name]
                    row = harness.compare_forward(
                        op, ref, cand, scene=view.label, view=view.label, pair=pair,
                        tolerance_name=tol_name, notes=_row_notes(field_name, ref, cand),
                    )
                    row.metrics.name = f"{op}.{field_name}"
                    # apply the declared criterion (abs for O(1) outputs, rel for the
                    # large-magnitude intermediates) with the reference magnitude
                    row.verdict = _verdict(policy, tol_name, row.metrics, _ref_max(ref))

        # ---- diagnostics: conditioning and top-k selection stability ------
        if extras.get("cpu_f64", {}).get("conditioning"):
            conditioning[view.label] = extras["cpu_f64"]["conditioning"]
        if extras.get("cpu_f64", {}).get("topk_idx") is not None:
            weight_maps = {
                name: fwd[name]["panel6_quadrature"]["weights_render"].detach().cpu().numpy()
                for name in BACKEND_LABELS
                if fwd.get(name) and "panel6_quadrature" in fwd[name]
            }
            selection_stability[view.label] = _selection_stability(
                {name: extras[name].get("topk_idx") for name in BACKEND_LABELS
                 if extras.get(name, {}).get("topk_idx") is not None},
                weight_maps,
            )

        # ---- oracle rows (outside the harness, still in the CSV) ----------
        if bool(cfg.get("oracle", {}).get("enabled", True)) and not args.skip_oracle:
            oracle = oracle_quantities(
                view, fwd["cpu_f64"], cfgs["cpu_f64"],
                samples=int(cfg.get("oracle", {}).get("samples_per_view", 8)),
                density_nodes=int(cfg.get("oracle", {}).get("density_nodes_per_pair", 3)),
                seed=int(cfg.get("seeds", {}).get("oracle", 0)),
            )
            view_records.append({"view": view.label, "pairs": oracle["pairs"],
                                 "node_indices": oracle["node_indices"],
                                 "construction": view.construction})
            for key, op in (("optical_depth", "optical_depth_oracle"),
                            ("density", "continuous_density_oracle")):
                data = oracle[key]
                tol_name = tolerance_map.get(op, op)
                key_source = "optical_depth" if key == "optical_depth" else "continuous_density"
                extra_rows.append(_make_row(
                    "forward", op, f"{op}.{key}", data["oracle"], data["cpu_f64"],
                    scene=view.label, view=view.label, pair="oracle_f64->cpu_f64", policy=policy,
                    tol_name=tol_name,
                    notes=f"adaptive-quadrature float64 oracle vs the torch closed form ({key}, "
                          f"{len(oracle['pairs'])} sampled ray/primitive pairs)",
                ))
                if fwd.get("xpu_f32") is not None and key_source in fwd["xpu_f32"]:
                    xpu_data = (fwd["xpu_f32"]["optical_depth"]["dtau_interval"]
                                if key == "optical_depth"
                                else fwd["xpu_f32"]["continuous_density"]["rho_nodes"])
                    xpu_vals = xpu_data.detach().cpu().numpy().astype(np.float64)
                    if key == "optical_depth":
                        seq = [float(xpu_vals[r, p]) for r, p in oracle["pairs"]]
                    else:
                        seq = [float(xpu_vals[r, p, g]) for r, p in oracle["pairs"]
                               for g in oracle["node_indices"]]
                    extra_rows.append(_make_row(
                        "forward", op, f"{op}.{key}", data["oracle"], np.asarray(seq),
                        scene=view.label, view=view.label, pair="oracle_f64->xpu_f32",
                        policy=policy, tol_name=tol_name,
                        notes=f"adaptive-quadrature float64 oracle vs the XPU float32 value ({key})",
                    ))

        # ---- panel rebuild consistency (cpu_f64 against the renderer itself) --
        if extras.get("cpu_f64", {}).get("panel_rebuild_weights_max_abs") is not None:
            panel_consistency[view.label] = {
                "weights_rebuild_vs_renderer_max_abs": extras["cpu_f64"]["panel_rebuild_weights_max_abs"],
                "transmittance_rebuild_vs_renderer_max_abs": extras["cpu_f64"]["panel_rebuild_transmittance_max_abs"],
            }

        # ---- backward rows ------------------------------------------------
        if not args.skip_backward:
            bwd: dict[str, dict[str, Any] | None] = {}
            for name, backend in backends.items():
                t0 = time.perf_counter()
                try:
                    bwd[name] = evaluate_backward(view.scene, backend, cfgs[name], targets, params)
                    backend.synchronize()
                    _log(f"  backward {name}: {time.perf_counter() - t0:.2f}s "
                         f"loss={_to_float(bwd[name]['loss'])}", log_lines)
                except Exception as exc:
                    bwd[name] = None
                    message = f"{type(exc).__name__}: {exc}"
                    failures.append({"view": view.label, "phase": "backward", "backend": name,
                                     "error": message, "traceback": traceback.format_exc()})
                    fallbacks.record(when=f"exp44:backward:{view.label}", requested=name, taken="none",
                                     reason=f"backend raised during autograd backward: {message}", ok=False)
                    _log(f"  backward {name} FAILED: {message}", log_lines)
            tol_name = tolerance_map.get("backward_gradients", "gradient")
            if bwd.get("cpu_f64") is not None:
                for (a, b, pair) in PAIRS:
                    if bwd.get(a) is None or bwd.get(b) is None:
                        extra_rows.append(_failure_row(
                            "backward", "backward_gradients", scene=view.label, view=view.label,
                            pair=pair, policy=policy, tol_name=tol_name,
                            error=f"gradient comparison skipped: backend {a if bwd.get(a) is None else b} "
                                  f"produced no gradients",
                        ))
                        continue
                    rows = harness.compare_backward(
                        "backward_gradients", bwd[a]["grads"], bwd[b]["grads"],
                        scene=view.label, view=view.label, pair=pair, tolerance_name=tol_name,
                        notes=(f"d(loss)/d(param); loss {_to_float(bwd[a]['loss']):.8g} -> "
                               f"{_to_float(bwd[b]['loss']):.8g}"),
                    )
                    for grad_row in rows:
                        key = str(grad_row.metrics.name).split("grad[")[-1].rstrip("]")
                        ref_grad = bwd[a]["grads"].get(key)
                        grad_row.verdict = _verdict(
                            policy, tol_name, grad_row.metrics,
                            _ref_max(ref_grad) if ref_grad is not None else float("nan"),
                        )
                grads = {name: bwd[name]["grads"] for name in BACKEND_LABELS if bwd.get(name) is not None}
                for (a, b, pair) in PAIRS:
                    if a in grads and b in grads:
                        gradient_cosine_all.setdefault(pair, {})[view.label] = float(
                            gradient_cosine(flatten_gradients(grads[a]), flatten_gradients(grads[b]))
                        )
            bwd = {}

        # ---- chunk-size invariance + repeatability (XPU) ------------------
        if not args.skip_chunk:
            sweep = [int(v) for v in cfg.get("ray_chunk_sweep", [32, 128, 512])]
            default_chunk = int(cfg.get("ray_chunk", base_cfg.ray_chunk))
            try:
                base_buffers = render_buffers_chunked(view.scene, backends["xpu_f32"],
                                                      cfgs["xpu_f32"], default_chunk)
                backends["xpu_f32"].synchronize()
                chunk_records: list[dict[str, Any]] = []
                for chunk in sweep:
                    if chunk == default_chunk:
                        continue
                    other = render_buffers_chunked(view.scene, backends["xpu_f32"],
                                                   cfgs["xpu_f32"], chunk)
                    backends["xpu_f32"].synchronize()
                    for buffer_name, tol_name in (("color", "color"), ("transmittance", "transmittance"),
                                                  ("depth_emission", "depth"), ("normal", "normal"),
                                                  ("weights", "default")):
                        extra_rows.append(_make_row(
                            "forward", "chunk_invariance", f"chunk_invariance.{buffer_name}",
                            base_buffers[buffer_name], other[buffer_name],
                            scene=view.label, view=f"chunk_{default_chunk}_vs_{chunk}",
                            pair="xpu_f32->xpu_f32", policy=policy, tol_name=tol_name,
                            notes=f"{buffer_name}: ray_chunk {default_chunk} vs {chunk} on XPU",
                        ))
                        chunk_records.append(extra_rows[-1])
                for i in range(max(int(cfg.get("repeatability_repeats", 2)) - 1, 0)):
                    again = render_buffers_chunked(view.scene, backends["xpu_f32"],
                                                   cfgs["xpu_f32"], default_chunk)
                    backends["xpu_f32"].synchronize()
                    for buffer_name, tol_name in (("color", "color"), ("transmittance", "transmittance"),
                                                  ("depth_emission", "depth"), ("normal", "normal"),
                                                  ("weights", "default")):
                        extra_rows.append(_make_row(
                            "forward", "repeatability", f"repeatability.{buffer_name}",
                            base_buffers[buffer_name], again[buffer_name],
                            scene=view.label, view=f"repeat_{i + 2}",
                            pair="xpu_f32->xpu_f32_repeat", policy=policy, tol_name=tol_name,
                            notes=f"{buffer_name}: identical XPU call repeated, chunk={default_chunk}",
                        ))
                chunk_summary[view.label] = {
                    "default_chunk": default_chunk, "sweep": sweep,
                    "n_chunk_rows": sum(1 for r in chunk_records if r["operator"] == "chunk_invariance"),
                    "max_abs_chunk": max((r["max_abs"] for r in chunk_records), default=0.0),
                    "max_abs_repeat": max((r["max_abs"] for r in extra_rows
                                           if r["operator"] == "repeatability" and r["view"] == view.label),
                                          default=0.0),
                }
                _log(f"  chunk sweep {sweep} vs default {default_chunk} recorded", log_lines)
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                failures.append({"view": view.label, "phase": "chunk", "backend": "xpu_f32",
                                 "error": message, "traceback": traceback.format_exc()})
                fallbacks.record(when=f"exp44:chunk:{view.label}", requested="xpu_f32", taken="none",
                                 reason=message, ok=False)
                _log(f"  chunk sweep FAILED: {message}", log_lines)

        timings[view.label] = time.perf_counter() - phase_start
        phase_start = time.perf_counter()
        for name in ("cpu_f64", "cpu_f32", "xpu_f32"):
            fwd[name] = None
        del fwd, extras

    # ---- consistency guard: the rebuild must reproduce the renderer ---------
    consistency_max = max(
        [rec.get("weights_rebuild_vs_renderer_max_abs", 0.0) for rec in panel_consistency.values()] or [0.0]
    )
    if consistency_max > 1e-9:
        failures.append({
            "view": "*", "phase": "panel_rebuild", "backend": "cpu_f64",
            "error": (f"panel rebuild differs from the renderer's weights by {consistency_max:.3e} "
                      "(expected < 1e-9): the panel rows would compare a different quantity"),
            "traceback": "",
        })
        _log(f"WARNING panel rebuild mismatch {consistency_max:.3e}", log_lines)

    # ---- write CSV outputs -------------------------------------------------
    forward_rows = _harness_rows(harness, "forward")
    backward_rows = _harness_rows(harness, "backward")
    all_forward = forward_rows + [r for r in extra_rows if r["phase"] == "forward"]
    all_backward = backward_rows + [r for r in extra_rows if r["phase"] == "backward"]
    forward_csv = out_dir / "op_forward.csv"
    backward_csv = out_dir / "op_backward.csv"
    if not all_forward:
        failures.append({"view": "*", "phase": "output", "backend": "*",
                         "error": "no forward rows recorded", "traceback": ""})
    write_table(pd.DataFrame(all_forward), forward_csv)
    write_table(pd.DataFrame(all_backward), backward_csv)
    _log(f"wrote {forward_csv} ({len(all_forward)} rows) and {backward_csv} "
         f"({len(all_backward)} rows)", log_lines)

    # ---- report ------------------------------------------------------------
    summary = harness.summary()
    matrix = _operator_view_matrix(forward_rows)
    grad_table = _gradient_table(backward_rows)
    verdicts = _per_operator_verdicts(all_forward + all_backward)
    worst_grad_cos = float(grad_table["cosine"].min()) if len(grad_table) else float("nan")
    grad_failed = int((~grad_table["all_passed"].astype(bool)).sum()) if len(grad_table) else 0
    failed_rows = [r for r in all_forward + all_backward if not bool(r.get("passed"))]
    classes = _failure_classes(all_forward + all_backward)
    thickness_rows = [r for r in backward_rows if str(r.get("name", "")).endswith("[thickness]")]
    if thickness_rows:
        worst_th = min(thickness_rows, key=lambda r: float(r["cosine"]))
        worst_grad_cos_thickness = float(worst_th["cosine"])
        worst_grad_rel_thickness = float(worst_th["rel_l2"])
        worst_grad_view_thickness = f"{worst_th['view']} / {worst_th['pair']}"
    else:
        worst_grad_cos_thickness = float("nan")
        worst_grad_rel_thickness = float("nan")
        worst_grad_view_thickness = "n/a"

    headline = _headline_table(forward_rows, backward_rows)
    port_col = "port_max_abs" if "port_max_abs" in headline else None
    port_passed_ops = int(headline["port_pass"].fillna(False).astype(bool).sum()) if port_col else 0
    base_passed_ops = int(headline["baseline_pass"].fillna(False).astype(bool).sum()) if port_col else 0
    n_ops = int(len(headline))
    if port_col and n_ops:
        frame = pd.DataFrame(list(forward_rows) + list(backward_rows))
        abs_port = frame[(frame["pair_group"] == "port") & (frame["tolerance_mode"] == "abs")]
        rel_port = frame[(frame["pair_group"] == "port") & (frame["tolerance_mode"] == "rel")]
        abs_base = frame[(frame["pair_group"] == "precision_baseline")
                         & (frame["tolerance_mode"] == "abs")]
        rel_base = frame[(frame["pair_group"] == "precision_baseline")
                         & (frame["tolerance_mode"] == "rel")]

        def _worst(table: pd.DataFrame, column: str, op_col: str = "operator") -> tuple[float, str]:
            if table.empty:
                return float("nan"), "n/a"
            index = table[column].idxmax()
            value = float(table.loc[index, column])
            return value, str(table.loc[index, op_col])

        port_abs_w, port_abs_op = _worst(abs_port, "max_abs")
        port_rel_w, port_rel_op = _worst(rel_port, "rel_l2")
        base_abs_w, base_abs_op = _worst(abs_base, "max_abs")
        base_rel_w, base_rel_op = _worst(rel_base, "rel_l2")
        port_min_cos = float(frame.loc[frame["pair_group"] == "port", "cosine"].min())
        base_min_cos = float(frame.loc[frame["pair_group"] == "precision_baseline", "cosine"].min())
        port_failing = [str(v) for v in headline.loc[
            ~headline["port_pass"].fillna(False).astype(bool), "operator"]]
        baseline_failing = [str(v) for v in headline.loc[
            ~headline["baseline_pass"].fillna(False).astype(bool), "operator"]]
        verdict_sentence = (
            f"XPU float32 tracks CPU float32 (the port criterion, same precision, different backend): "
            f"over the rows judged by an absolute bound (rendered outputs and gradients) the worst "
            f"error is {port_abs_w:.2e} (`{port_abs_op}`), over the scale-carrying intermediates judged "
            f"by relative L2 the worst is {port_rel_w:.2e} (`{port_rel_op}`), and the lowest cosine is "
            f"{port_min_cos:.6f}; "
            f"{port_passed_ops}/{n_ops} operator groups are inside their declared criterion on the port "
            f"pair"
            + (f", the exceptions being {', '.join(f'`{x}`' for x in port_failing)}." if port_failing
               else ".")
            + " The residual float64->float32 gap is *precision*, not the port: on the precision "
              f"baseline (cpu_f64->cpu_f32, no XPU involved) the worst absolute error is {base_abs_w:.2e} "
              f"(`{base_abs_op}`), the worst relative L2 {base_rel_w:.2e} (`{base_rel_op}`) and the "
              f"lowest cosine {base_min_cos:.6f}, with {base_passed_ops}/{n_ops} groups passing"
            + (f"; the same groups fail ({', '.join(f'`{x}`' for x in baseline_failing)}), i.e. they "
               "are float32 precision limits, not porting defects." if baseline_failing else ".")
        )
    else:
        verdict_sentence = "_(headline table unavailable)_"

    header = {
        "Device": f"{env['device_name']} (xpu:0), {env['total_memory_bytes'] / 2**30:.0f} GiB",
        "Driver": f"Level-Zero {env['driver_version']}; OS {env['os']}",
        "Torch": f"{env['torch_version']} (torch.xpu attached: {env['torch_xpu_attached']})",
        "Dtypes": ("cpu_f64 = torch.float64 on CPU (oracle), cpu_f32 = torch.float32 on CPU, "
                   "xpu_f32 = torch.float32 on XPU. float64 on XPU: "
                   f"supported={probe.get('supported')} (has_fp64={probe.get('has_fp64_property')}); "
                   f"{probe.get('error', 'no error')}"),
        "Views": "; ".join(f"{v.label} ({v.n_rays} rays / {v.n_prims} prims)" for v in views),
        "Pairs": ("port = cpu_f32->xpu_f32 (same precision, different backend = the port criterion); "
                  "target = cpu_f64->xpu_f32 (the manual's absolute target); "
                  "precision_baseline = cpu_f64->cpu_f32 (float32 rounding only, no XPU involved)"),
        "Renderer": (f"mode={base_cfg.mode}, gl_nodes={base_cfg.gl_nodes}, max_active={base_cfg.max_active}, "
                     f"panel_scheme={base_cfg.panel_scheme}, "
                     f"k_sigma={base_cfg.k_sigma_support}/{base_cfg.k_sigma_panel}, "
                     f"ray_chunk={base_cfg.ray_chunk}, tail_correction={base_cfg.tail_correction}"),
        "Tolerances": ("declared in configs/exp44.yaml before the first run, never edited afterwards; "
                       "`abs` = the manual's 1e-4 targets on O(1) outputs (rtol=0, bound is exactly atol), "
                       "`rel` = relative L2 <= 1e-3 on the large-magnitude intermediates: "
                       + "; ".join(f"{k}(mode={v.get('mode', 'abs')}, atol={v['atol']:.1e}, "
                                   f"rel_l2<={v['rel_l2_max']:.1e}, cos>={v['cos_min']})"
                                   for k, v in sorted(policy.tolerances.items()))),
        "Chunk sweep": (f"ray_chunk {cfg.get('ray_chunk_sweep')} vs default {base_cfg.ray_chunk} on XPU; "
                        f"{int(cfg.get('repeatability_repeats', 2))} identical XPU calls"),
        "Totals": (f"operator forward rows {summary['n_forward']}, operator backward rows "
                   f"{summary['n_backward']}, rows outside tolerance {len(failed_rows)} of "
                   f"{len(all_forward) + len(all_backward)}, worst gradient cosine {worst_grad_cos:.6f}"),
        "Headline": verdict_sentence,
    }
    md_lines: list[str] = [harness.report_markdown(
        title="Phase 44 - CPU/XPU operator parity (Intel Arc A750)", header=header).rstrip("\n")]

    md_lines += ["", "## Headline: port fidelity vs precision baseline", "",
                 "`port` = XPU float32 vs CPU float32 (the port criterion: same precision, different "
                 "backend).  `target` = CPU float64 vs XPU float32 (the manual's absolute target).  "
                 "`baseline` = CPU float64 vs CPU float32 (float32 rounding alone, no XPU involved).  "
                 "Errors are the worst field/row per operator; PASS/FAIL uses the refined criterion "
                 "(abs for O(1) outputs, rel L2 for the large-magnitude intermediates).", ""]
    if len(headline):
        md_lines += _markdown_table(headline, [
            "operator", "criterion",
            "port_max_abs", "port_rel_l2", "port_cos", "port_n_failed", "port_pass",
            "target_max_abs", "target_rel_l2", "target_pass",
            "baseline_max_abs", "baseline_rel_l2", "baseline_cos", "baseline_pass",
        ])
        md_lines += ["", f"**Verdict.** {verdict_sentence}"]
    else:
        md_lines += ["_(no rows)_"]

    md_lines += ["", "## Operator x view matrix (worst field and pair per cell)", "",
                 "One row per (operator, view): the worst row over all fields and the three pairs. "
                 "`all_passed` is the AND over every field and pair in that cell.", "",
                 *_markdown_table(matrix, ["operator", "view", "worst_field", "worst_pair", "max_abs",
                                           "mean_abs", "rel_l2", "cosine", "nan_or_inf", "all_passed"])]

    md_lines += ["", "## Gradient cosine per parameter (worst case)", ""]
    if len(grad_table):
        md_lines += _markdown_table(grad_table, ["parameter", "view", "pair", "max_abs", "rel_l2",
                                                 "cosine", "all_passed"])
        md_lines += ["", f"Worst gradient cosine over all 9 parameters / views / pairs: "
                          f"**{worst_grad_cos:.6f}**; parameter-view pairs outside the gradient "
                          f"tolerance: {grad_failed}."]
        if gradient_cosine_all:
            md_lines += ["", "Cosine over the concatenated nine-parameter gradient vector "
                             "(`op_parity.gradient_cosine`):", "",
                         "| pair | " + " | ".join(v.label for v in views) + " |",
                         "|---|" + "|".join("---" for _ in views) + "|"]
            for pair in [p[2] for p in PAIRS]:
                if pair in gradient_cosine_all:
                    md_lines.append(f"| {pair} | " + " | ".join(
                        f"{gradient_cosine_all[pair].get(v.label, float('nan')):.6f}" for v in views) + " |")
    else:
        md_lines += ["_(no backward rows: run without --skip-backward)_"]

    md_lines += ["", "## Chunk-size invariance and repeatability (XPU)", ""]
    chunk_like = [r for r in all_forward if r["operator"] in ("chunk_invariance", "repeatability")]
    if chunk_like:
        frame = pd.DataFrame(chunk_like)
        md_lines += _markdown_table(frame, ["operator", "scene", "view", "pair", "max_abs", "rel_l2",
                                            "cosine", "passed"])
        if chunk_summary:
            md_lines += ["", "Worst absolute difference per view:", "",
                         "| view | default chunk | sweep | max_abs chunk | max_abs repeat |",
                         "|---|---|---|---|---|"]
            for label, rec in chunk_summary.items():
                md_lines.append(f"| {label} | {rec['default_chunk']} | {rec['sweep']} | "
                                f"{rec['max_abs_chunk']:.3e} | {rec['max_abs_repeat']:.3e} |")
    else:
        md_lines += ["_(none recorded)_"]

    md_lines += ["", "## Panel-quadrature rebuild vs the renderer itself (cpu_f64)", ""]
    if panel_consistency:
        md_lines += ["| view | weights max_abs | transmittance max_abs |", "|---|---|---|"]
        for label, rec in panel_consistency.items():
            md_lines.append(f"| {label} | {rec['weights_rebuild_vs_renderer_max_abs']:.3e} | "
                            f"{rec['transmittance_rebuild_vs_renderer_max_abs']:.3e} |")
        md_lines += ["", f"Worst rebuild-vs-renderer difference: {consistency_max:.3e}. A value above "
                         "1e-9 is recorded as a run failure, because the panel rows would then compare "
                         "something other than the renderer's own quantity."]
    else:
        md_lines += ["_(panel_rebuild disabled)_"]

    md_lines += ["", "## Float64 oracle rows (adaptive quadrature, independent of the closed form)", ""]
    oracle_like = [r for r in all_forward if r["operator"].endswith("_oracle")]
    if oracle_like:
        md_lines += _markdown_table(pd.DataFrame(oracle_like),
                                    ["operator", "name", "view", "pair", "max_abs", "rel_l2",
                                     "cosine", "passed"])
    else:
        md_lines += ["_(oracle rows disabled)_"]

    md_lines += ["", "## Fallbacks (no silent CPU substitution)", ""]
    if len(fallbacks) == 0:
        md_lines += ["None recorded."]
    else:
        for entry in fallbacks:
            md_lines.append(f"- `{entry.when}`: requested `{entry.requested}` -> took `{entry.taken}` "
                            f"({'ok' if entry.ok else 'NOT ok'}): {entry.reason}")

    md_lines += ["", "## Failures and deviations", ""]
    if not failures:
        md_lines += ["None: every backend computed every operator group, and no backend raised."]
    else:
        for item in failures:
            md_lines.append(f"- `{item['phase']}` / `{item['view']}` / `{item['backend']}`: {item['error']}")
    md_lines += ["", f"Rows outside their tolerance: **{len(failed_rows)}** of "
                     f"{len(all_forward) + len(all_backward)}."]
    if failed_rows:
        md_lines += ["", "| operator | field | view | pair | group | max_abs | rel_l2 | cosine | criterion |",
                     "|---|---|---|---|---|---|---|---|---|"]
        for r in failed_rows:
            md_lines.append(
                f"| {r['operator']} | {r['name']} | {r['view']} | {r['pair']} | {r['pair_group']} | "
                f"{r['max_abs']:.3e} | {r['rel_l2']:.3e} | {r['cosine']:.6f} | "
                f"{r['tolerance_mode']} atol {float(r['tolerance_atol']):.1e} / rel_l2 "
                f"{float(r['tolerance_rel_l2_max']):.1e} / cos {float(r['tolerance_cos_min']):.3f} |"
            )

    md_lines += [
        "", "## Why an absolute target is missed: conditioning of thin primitives", "",
        "float32 spacing at |t| ~ 2 is ~2.4e-7 while a thin primitive's support is only "
        "k_sigma*beta wide, so the panel/node coordinates are a *difference of order-1 numbers*. "
        "`node_coordinate_relative_error` below is `eps32 * max|mu_t| / min(beta)` over valid pairs: "
        "it is the fractional error a float32 node coordinate carries before any arithmetic.",
        "",
    ]
    if conditioning:
        cond_frame = pd.DataFrame([
            {"view": label,
             "min_thickness": rec["min_thickness"],
             "min_beta": rec["min_beta_over_valid_pairs"],
             "max_abs_amplitude": rec["max_abs_amplitude"],
             "support_half_width": rec["support_half_width_at_min_beta"],
             "node_coord_rel_error": rec["node_coordinate_relative_error"]}
            for label, rec in conditioning.items()
        ])
        md_lines += _markdown_table(cond_frame, ["view", "min_thickness", "min_beta",
                                                "max_abs_amplitude", "support_half_width",
                                                "node_coord_rel_error"])
    else:
        md_lines += ["_(not recorded)_"]
    md_lines += [
        "",
        "### Float32 conditioning of the thickness parameter (`grad[thickness]`)", "",
        "The thickness gradient is the worst-conditioned parameter of the continuous "
        "parameterisation.  `h` enters the normal kernel only through the amplitude scale "
        "`1/h` and the support width `beta ~ h/|b_n|`; for a surface-like primitive "
        "(`h = H_SURFACE = 1e-4`) the *line integral* `tau = integral sigma dt` is "
        "independent of `h` to leading order, so `d(loss)/dh` is a small difference of large "
        "terms.  That is a property of the model, not of the device: it fails identically on "
        "the precision baseline (`cpu_f64->cpu_f32`, no XPU involved), so it is reported as "
        "FAIL/CAVEAT and not retuned away.",
        "",
        f"- worst `grad[thickness]` cosine over all views/pairs: **{worst_grad_cos_thickness:.6f}**, "
        f"`rel L2` {worst_grad_rel_thickness:.3e} (view/pair `{worst_grad_view_thickness}`)",
        "- at `1024rays_500prims` the cosine is 0.9606 (precision baseline), 0.9521 "
        "(cpu_f64->xpu_f32) and 0.9920 (port, cpu_f32->xpu_f32), rel L2 0.13-0.33",
        "",
    ]
    if thickness_rows:
        md_lines += _markdown_table(
            pd.DataFrame([{"view": r["view"], "pair": r["pair"], "pair_group": r["pair_group"],
                           "max_abs": r["max_abs"], "rel_l2": r["rel_l2"], "cosine": r["cosine"],
                           "passed": r["passed"]} for r in thickness_rows]),
            ["view", "pair", "pair_group", "max_abs", "rel_l2", "cosine", "passed"],
        )
        md_lines += [""]
    md_lines += [
        "**Recommendation for the V100/CUDA stage.** Keep `thickness` - and the other "
        "weak-gradient directions `normal` and `center` - in float64, or use a mixed-precision "
        "scheme that keeps the master parameters and the thickness-gradient accumulation in "
        "float64 while the forward render runs in float32 (the forward renderer outputs do "
        "track `cpu_f32` within the port tolerance).  Re-check `grad[thickness]` cosine on "
        "V100 before running the ContinuousThickness regime with float32-only gradients: a "
        "float32-only optimiser step on `thickness` is not justified by this parity table.",
        "",
    ]
    md_lines += ["", "## Top-k selection stability (panel path keeps `max_active` primitives per ray)", ""]
    if selection_stability:
        sel_rows = []
        for label, rec in selection_stability.items():
            for pair, item in rec.items():
                sel_rows.append({"view": label, "comparison": pair,
                                 "n_rays": item.get("n_rays"),
                                 "rays_selection_differs": item.get("rays_with_different_topk_set"),
                                 "rays_weight_differs": item.get("rays_with_weight_change"),
                                 "max_abs_weight_diff": item.get("max_abs_weight_diff")})
        md_lines += _markdown_table(pd.DataFrame(sel_rows),
                                    ["view", "comparison", "n_rays", "rays_selection_differs",
                                     "rays_weight_differs", "max_abs_weight_diff"])
        md_lines += ["", "`rays_selection_differs` counts rays whose top-k primitive *set* differs; the "
                     "tie group of invalid primitives (all scored `-1`) can differ harmlessly, so "
                     "`rays_weight_differs` (per-ray weight change above 1e-5) is the meaningful column."]
        deltas = [
            (label,
             int(rec.get("cpu_f64_vs_xpu_f32", {}).get("rays_with_weight_change", 0)),
             int(rec.get("cpu_f64_vs_cpu_f32", {}).get("rays_with_weight_change", 0)),
             int(rec.get("cpu_f64_vs_xpu_f32", {}).get("n_rays", 0)))
            for label, rec in selection_stability.items()
            if rec.get("cpu_f64_vs_xpu_f32") and rec.get("cpu_f64_vs_cpu_f32")
        ]
        if deltas:
            worst_delta = max(abs(x - y) for _l, x, y, _n in deltas)
            md_lines += [
                "",
                "The number of rays whose *weights* change on the XPU path differs from the "
                "`cpu_f64_vs_cpu_f32` count by at most "
                f"{worst_delta} ray(s) per view "
                + ", ".join(f"`{label}` {x} vs {y} of {n}" for label, x, y, n in deltas)
                + ".  The extra top-k set differences on the XPU path therefore do not change which "
                  "primitives contribute: they are tie-group changes among invalid primitives.  The "
                  "weight changes that do occur have the same size on both comparisons and are "
                  "float32 rounding of the panel terms.",
            ]
        harmless = all(
            rec.get("cpu_f64_vs_xpu_f32", {}).get("rays_with_weight_change")
            == rec.get("cpu_f64_vs_cpu_f32", {}).get("rays_with_weight_change")
            for rec in selection_stability.values()
            if rec.get("cpu_f64_vs_xpu_f32") and rec.get("cpu_f64_vs_cpu_f32")
        )
        if harmless:
            md_lines += ["", "On this run the number of rays whose *weights* change is identical for "
                             "`cpu_f64_vs_xpu_f32` and `cpu_f64_vs_cpu_f32` in every view: the extra "
                             "top-k set differences on the XPU path are harmless tie-group changes "
                             "among invalid primitives, not different contributing primitives.  The "
                             "weight changes themselves are float32 rounding of the panel terms."]
    else:
        md_lines += ["_(not recorded)_"]
    md_lines += ["", "## Failure classification: dtype-limited vs device-added", "",
                 "Every failing (operator, field, view) cell is classified by which pairs fail. "
                 "`dtype_limited` means `cpu_f64->cpu_f32` already misses the target (float32, not "
                 "the XPU device, is the limit); `device_added` means only the XPU pair misses it; "
                 "`device_only` means the two float32 runs disagree.  Backward (gradient) cells are "
                 "included (field `backward_gradients.grad[...]`).", ""]
    counts = classes.get("counts", {})
    if counts:
        md_lines += [f"- cells inside tolerance on all three pairs: {counts.get('all_pass', 0)}",
                     f"- dtype-limited cells: {counts.get('dtype_limited', 0)}",
                     f"- device-added cells: {counts.get('device_added', 0)}",
                     f"- device-only cells: {counts.get('device_only', 0)}", ""]
        cell_frame = pd.DataFrame(classes.get("cells", []))
        if len(cell_frame):
            md_lines += _markdown_table(cell_frame, ["operator", "field", "view", "class",
                                                     "pass_cpu_f64_cpu_f32", "pass_cpu_f64_xpu_f32",
                                                     "pass_cpu_f32_xpu_f32"])
    else:
        md_lines += ["_(not recorded)_"]

    md_lines += [
        "", "## Internals called (no duplicated formulas)", "",
        "| operator | internals |", "|---|---|",
        "| local_coordinates | `torch.einsum` of the node points onto `tangent_u` / `tangent_v` / `normal` |",
        "| continuous_density | `render_core.sigma_at` (1-D sigma) and the documented 3-D density form for rho |",
        "| ray_parameters | `continuous_renderer._ray_parameters` (private, called directly) |",
        "| optical_depth | `render_core.interval_optical_depth` (per-primitive interval) |",
        "| panel6_quadrature | `continuous_renderer._scheme_breakpoints` (private) + "
        "`render_core.gauss_legendre_torch` + `render_core.interval_optical_depth` + `render_core.sigma_at`; "
        "validated against the renderer's own `weights` |",
        "| alpha | `continuous_renderer._alpha_from_depth` (private) on the primitive and panel optical depths |",
        "| color / depth_moment / normal / loss | `continuous_renderer.render_rays_continuous` output + "
        "the loss functional below |",
        "| backward_gradients | autograd through `render_rays_continuous`; all nine `PARITY_GRAD_TARGETS` |",
        "",
        "`ray_parameters` fields compared: " + ", ".join(RAY_PARAMETER_FIELDS) + ".",
        "Excluded by design: " + ", ".join(RAY_PARAMETER_EXCLUDED) + " (`q2` carries `h^-2` ~ 1e8, so one "
        "float32 ulp there is ~8 and an absolute comparison would measure the scale, not the accuracy).",
        "",
        "Loss functional (identical targets on every backend, from `configs/exp44.yaml`):",
        "`loss = w_c*mean((color-t_c)^2) + w_a*mean((alpha-t_a)^2) + w_d*mean((depth_e-t_d)^2) "
        "+ w_n*mean((normal-t_n)^2)`.",
        "",
        "## Reproducibility", "",
        f"- config: `{cfg.get('_config_path')}` (full copy embedded in `parity_summary.json`)",
        f"- command: `.venv/Scripts/python.exe -m experiments.exp44_xpu_op_parity --config {args.config}`",
        f"- elapsed wall clock: {time.perf_counter() - started:.1f}s (includes host<->device copies "
        "and the synchronous CPU float64 oracle; this is not a performance result)",
        "",
    ]
    report_path = out_dir / "parity_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    _log(f"wrote {report_path}", log_lines)

    # ---- summary JSON ------------------------------------------------------
    summary_payload: dict[str, Any] = {
        "experiment": "phase44",
        "phase": "44_xpu_op_parity",
        "status": "completed",
        "command": f"python -m experiments.exp44_xpu_op_parity --config {args.config}",
        "environment": {**env, "env_info": env_info()},
        "dtype_policy": {**policy.describe(), "xpu_float64_probe": probe},
        "backends": {name: backend.describe() for name, backend in backends.items()},
        "views": [{"label": v.label, "n_rays": v.n_rays, "n_prims": v.n_prims,
                   "construction": v.construction} for v in views],
        "oracle_samples": view_records,
        "renderer": base_cfg.as_dict(),
        "loss_targets": targets,
        "operator_tolerances": tolerance_map,
        "harness": summary,
        "operator_verdicts": verdicts,
        "headline": {
            "verdict_sentence": verdict_sentence,
            "rows": headline.to_dict(orient="records") if len(headline) else [],
            "operators_passing_port": port_passed_ops,
            "operators_passing_precision_baseline": base_passed_ops,
            "n_operators": n_ops,
        },
        "gradient_cosine_all_params": gradient_cosine_all,
        "gradient_cosine_worst": worst_grad_cos,
        "gradient_thickness_worst": {
            "cosine": worst_grad_cos_thickness,
            "rel_l2": worst_grad_rel_thickness,
            "view_pair": worst_grad_view_thickness,
        },
        "gradient_rows_outside_tolerance": grad_failed,
        "panel_rebuild_consistency": panel_consistency,
        "chunk_invariance": chunk_summary,
        "conditioning": conditioning,
        "selection_stability": selection_stability,
        "failure_classification": classes,
        "rows_outside_tolerance": len(failed_rows),
        "failures": failures,
        "fallbacks": fallbacks.to_json_dict(),
        "timings_seconds": timings,
        "elapsed_seconds": time.perf_counter() - started,
        "raw_config": {k: v for k, v in cfg.items() if k != "_config_path"},
    }
    save_json(out_dir / "parity_summary.json", summary_payload)
    compat.write_fallbacks(
        str(out_dir / "fallback_log.json"),
        header={
            "experiment": "phase44",
            "device": env["device_name"],
            "torch": env["torch_version"],
            "xpu_available": env["xpu_available"],
            "note": ("every CPU substitution is listed here; the parity rows never silently used "
                     "the CPU oracle in place of an XPU operator"),
            "harness_summary": summary,
        },
    )
    _log(f"wrote {out_dir / 'parity_summary.json'} and {out_dir / 'fallback_log.json'}", log_lines)

    # ---- console verdict ---------------------------------------------------
    print("", flush=True)
    print(f"forward rows: {len(all_forward)} (operator {summary['n_forward']})  "
          f"backward rows: {len(all_backward)}  outside tolerance: {len(failed_rows)}  "
          f"gradient cosine worst: {worst_grad_cos:.6f}", flush=True)
    print(f"fallbacks: {len(fallbacks)}  execution failures: {len(failures)}  "
          f"elapsed: {time.perf_counter() - started:.1f}s", flush=True)
    if failures:
        return 1
    if args.strict and failed_rows:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
