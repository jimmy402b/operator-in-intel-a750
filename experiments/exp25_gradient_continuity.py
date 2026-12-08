"""Phase 25 - gradient continuity: finite differences vs autograd.

For four thickness treatments (``FixedSurface``, ``FixedVolume``,
``HardTypeExchange``, ``ContinuousThickness``) the gradient of the training loss
is computed twice on the *same* state - once by autograd and once by central
finite differences in the raw parameterisation - and compared (cosine,
relative L2).  A second sweep differentiates with respect to ``h`` at eight
log-spaced thicknesses to show that the gradient vector itself moves
continuously; the discrete type flip is measured separately as an output jump.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd
import torch

from .common import LOGS, plt, save_figure, save_json
from .continuous_common import (
    RunContext,
    load_config,
    render_config,
    resolution_grid,
    seed_list,
    summarize,
    write_frame,
)

from eggs_proto.continuous_evaluation import continuous_gt_tensors, continuous_loss
from eggs_proto.continuous_optimization import (
    METHOD_SPECS,
    METHODS,
    ContinuousOptimConfig,
    TorchContinuousScene,
)
from eggs_proto.continuous_renderer import (
    ContinuousRenderConfig,
    continuous_ground_truth,
    render_rays_continuous,
)
from eggs_proto.continuous_types import (
    H_SURFACE,
    H_VOLUME,
    ContinuousScene,
    continuous_rays,
    hard_type_partition,
    make_continuous,
)
from eggs_proto.continuity_metrics import gradient_step_error
from eggs_proto.render_core import RayBatch

FREE_PARAMS = ("center", "normal", "log_scale_u", "log_scale_v", "raw_omega", "color", "raw_h")
FD_PARAMS = FREE_PARAMS


def _mixed_scene(seed: int, n_rays: int = 16) -> ContinuousScene:
    """A surface, a thin shell and a volume primitive, deliberately overlapping."""
    rng = np.random.default_rng(seed)
    prims = [
        make_continuous([0.0, 0.0, 1.98], [0.10, 0.0, 1.0], 0.055, 0.045, H_SURFACE, 0.75,
                        [0.86, 0.22, 0.14], 0),
        make_continuous([0.02, -0.01, 2.02], [0.0, 0.2, 1.0], 0.05, 0.05, 1e-2, 0.6,
                        [0.15, 0.65, 0.9], 1),
        make_continuous([-0.01, 0.015, 2.06], [0.3, 0.1, 1.0], 0.045, 0.04, H_VOLUME, 0.55,
                        [0.2, 0.85, 0.35], 2),
    ]
    return ContinuousScene(prims, rays=continuous_rays(n_rays, half_angle=0.1, seed=seed))


def _perturbed(scene: ContinuousScene, seed: int) -> ContinuousScene:
    rng = np.random.default_rng(seed + 991)
    prims = []
    for p in scene.primitives:
        n = p.normal + rng.normal(0.0, 0.08, size=3)
        prims.append(make_continuous(
            center=p.center + rng.normal(0.0, 0.02, size=3),
            normal=n,
            scale_u=p.scale_u * np.exp(rng.normal(0.0, 0.08)),
            scale_v=p.scale_v * np.exp(rng.normal(0.0, 0.08)),
            thickness=p.thickness,
            omega=p.omega + rng.normal(0.0, 0.08),
            color=np.clip(p.color + rng.normal(0.0, 0.06, size=3), 0.0, 1.0),
            primitive_id=p.primitive_id,
        ))
    return ContinuousScene(prims, rays=list(scene.rays))


def _loss_at(
    params: TorchContinuousScene,
    batch: RayBatch,
    gt: dict[str, torch.Tensor],
    rc: ContinuousRenderConfig,
    ocfg: ContinuousOptimConfig,
    shape: tuple[int, int],
    mode: str,
) -> float:
    st = params.tensors()
    out = render_rays_continuous(batch, st, ContinuousRenderConfig(**{**rc.as_dict(), "mode": mode}))
    loss, _ = continuous_loss(out, gt, rc, shape=shape,
                              w_color=ocfg.w_color, w_depth=ocfg.w_depth,
                              w_normal=ocfg.w_normal)
    return float(loss.detach())


def _autograd(
    params: TorchContinuousScene,
    batch: RayBatch,
    gt: dict[str, torch.Tensor],
    rc: ContinuousRenderConfig,
    ocfg: ContinuousOptimConfig,
    shape: tuple[int, int],
    mode: str,
) -> dict[str, np.ndarray]:
    free = [p for p in params.parameters() if p.requires_grad]
    for p in free:
        p.grad = None
    st = params.tensors()
    out = render_rays_continuous(batch, st, ContinuousRenderConfig(**{**rc.as_dict(), "mode": mode}))
    loss, _ = continuous_loss(out, gt, rc, shape=shape, w_color=ocfg.w_color,
                              w_depth=ocfg.w_depth, w_normal=ocfg.w_normal)
    loss.backward()
    grads = {}
    for name in FREE_PARAMS:
        p = getattr(params, name)
        grads[name] = np.zeros(0) if p.grad is None else p.grad.detach().cpu().numpy().copy()
    return grads


def _finite_difference(
    params: TorchContinuousScene,
    batch: RayBatch,
    gt: dict[str, torch.Tensor],
    rc: ContinuousRenderConfig,
    ocfg: ContinuousOptimConfig,
    shape: tuple[int, int],
    mode: str,
    eps: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Central differences in raw-parameter space (fixed values are skipped)."""
    out: dict[str, np.ndarray] = {}
    for name in FD_PARAMS:
        p = getattr(params, name)
        if not p.requires_grad:
            out[name] = np.zeros(0)
            continue
        flat = p.detach().reshape(-1)
        grad = np.zeros(flat.numel(), dtype=np.float64)
        for idx in range(flat.numel()):
            original = float(flat[idx])
            flat[idx] = original + eps
            plus = _loss_at(params, batch, gt, rc, ocfg, shape, mode)
            flat[idx] = original - eps
            minus = _loss_at(params, batch, gt, rc, ocfg, shape, mode)
            flat[idx] = original
            grad[idx] = (plus - minus) / (2.0 * eps)
        out[name] = grad.reshape(p.shape)
        p.data.copy_(p.detach())  # restore exact bit pattern after in-place edits
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 25 gradient continuity")
    parser.add_argument("--config", default="configs/exp25.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase25", cfg, run_id="phase25_gradient_continuity")
    ctx.save_config()

    seeds = seed_list(cfg)
    h_grid = [float(v) for v in cfg.get("h_grid", [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4])]
    methods = list(cfg.get("methods", list(METHODS[:4]))
                   )
    n_rays = int(cfg.get("n_rays", 16))
    eps = float(cfg.get("fd_eps", 1e-6))
    res = resolution_grid(cfg)[0]
    rc = render_config(cfg, mode="exact")
    ocfg = ContinuousOptimConfig(iterations=0)

    grad_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    switch_rows: list[dict[str, Any]] = []

    for seed in seeds:
        target = _mixed_scene(seed, n_rays)
        state = _perturbed(target, seed)
        batch = RayBatch.from_rays(state.rays, None)
        gt = continuous_gt_tensors(continuous_ground_truth(target, rc))
        shape = state.image_shape()

        # ---- autograd vs finite differences, per method ----
        for method in methods:
            mode = METHOD_SPECS[method]["renderer"]
            params = TorchContinuousScene(state, method, ocfg)
            ag = _autograd(params, batch, gt, rc, ocfg, shape, mode)
            fd = _finite_difference(params, batch, gt, rc, ocfg, shape, mode, eps=eps)
            for name in FD_PARAMS:
                a = np.asarray(ag[name], dtype=np.float64).reshape(-1)
                b = np.asarray(fd[name], dtype=np.float64).reshape(-1)
                if a.size == 0 or b.size == 0:
                    grad_rows.append({
                        "method": method, "parameter": name, "seed": int(seed),
                        "cosine": float("nan"), "rel_l2": float("nan"),
                        "norm_autograd": 0.0, "norm_fd": 0.0,
                        "status": "fixed_parameter" if a.size == 0 else "missing_fd",
                    })
                    continue
                norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
                cos = float(a @ b / max(norm_a * norm_b, 1e-12))
                rel = float(np.linalg.norm(a - b) / max(0.5 * (norm_a + norm_b), 1e-12))
                grad_rows.append({
                    "method": method, "parameter": name, "seed": int(seed),
                    "cosine": cos, "rel_l2": rel, "norm_autograd": norm_a, "norm_fd": norm_b,
                    "status": "discrete_parameter" if name == "raw_h" and
                    METHOD_SPECS[method]["thickness"] == "discrete" else "ok",
                })
            ctx.log(f"seed={seed} {method}: autograd vs FD done")

        # ---- gradient vector vs h (continuous method) ----
        grads_by_h: dict[float, dict[str, np.ndarray]] = {}
        for h in sorted(h_grid, reverse=True):
            scene_h = state.with_primitives([p.with_thickness(h) for p in state.primitives])
            params = TorchContinuousScene(scene_h, "ContinuousThickness", ocfg)
            grads_by_h[h] = _autograd(params, batch, gt, rc, ocfg, shape, "fast")
        hs = sorted(h_grid, reverse=True)
        for h_a, h_b in zip(hs[:-1], hs[1:]):
            report = gradient_step_error(grads_by_h[h_a], grads_by_h[h_b])
            sweep_rows.append({
                "seed": int(seed), "h_a": float(h_a), "h_b": float(h_b),
                "cosine": report["cosine"], "rel_l2": report["rel_l2"],
                "norm_a": report["norm_a"], "norm_b": report["norm_b"],
                "norm_jump": report["norm_jump"],
            })

        # ---- hard type switch vs continuous thickness step ----
        if "HardTypeExchange" in methods:
            hard, bits = hard_type_partition(state)
            for prim_index in range(state.n_primitives):
                for label, value in (("surface", H_SURFACE), ("volume", H_VOLUME)):
                    prims = list(hard.primitives)
                    prims[prim_index] = prims[prim_index].with_thickness(value)
                    scene_switch = state.with_primitives(prims)
                    out = render_rays_continuous(
                        batch, TorchContinuousScene(scene_switch, "HardTypeExchange", ocfg).tensors(),
                        ContinuousRenderConfig(**{**rc.as_dict(), "mode": "fast"}),
                    ).to_numpy()
                    if label == "surface":
                        base_color = out["color"].copy()
                        base_alpha = 1.0 - out["transmittance"]
                        base_loss = _loss_at(
                            TorchContinuousScene(scene_switch, "HardTypeExchange", ocfg),
                            batch, gt, rc, ocfg, shape, "fast")
                    else:
                        switch_rows.append({
                            "seed": int(seed), "primitive": int(prim_index),
                            "case": "hard_flip",
                            "dloss": float(abs(_loss_at(
                                TorchContinuousScene(scene_switch, "HardTypeExchange", ocfg),
                                batch, gt, rc, ocfg, shape, "fast") - base_loss)),
                            "dcolor_max": float(np.max(np.abs(out["color"] - base_color))),
                            "dalpha_max": float(np.max(np.abs((1.0 - out["transmittance"]) - base_alpha))),
                        })
                # continuous path between the same two thicknesses (10 log steps)
                hs_c = np.geomspace(H_SURFACE, H_VOLUME, 11)
                prev = None
                for h in hs_c:
                    prims = list(state.primitives)
                    prims[prim_index] = prims[prim_index].with_thickness(float(h))
                    scene_c = state.with_primitives(prims)
                    out_c = render_rays_continuous(
                        batch, TorchContinuousScene(scene_c, "ContinuousThickness", ocfg).tensors(),
                        ContinuousRenderConfig(**{**rc.as_dict(), "mode": "fast"}),
                    ).to_numpy()
                    if prev is not None:
                        d_alpha = float(np.max(np.abs(
                            (1.0 - out_c["transmittance"]) - (1.0 - prev["transmittance"])
                        )))
                        switch_rows.append({
                            "seed": int(seed), "primitive": int(prim_index), "case": "continuous_step",
                            "dloss": 0.0,
                            "dcolor_max": float(np.max(np.abs(out_c["color"] - prev["color"]))),
                            "dalpha_max": d_alpha,
                        })
                    prev = out_c

    df_grad = pd.DataFrame(grad_rows)
    df_sweep = pd.DataFrame(sweep_rows)
    df_switch = pd.DataFrame(switch_rows)
    write_frame(df_grad, "raw", "phase25_records.parquet")
    write_frame(df_sweep, "raw", "phase25_h_sweep.parquet")
    write_frame(df_switch, "raw", "phase25_switch_jump.parquet")

    ok = df_grad[df_grad["status"].isin(["ok", "discrete_parameter"])]
    summary_grad = summarize(ok, ("method", "parameter"), ["cosine", "rel_l2", "norm_autograd"])
    write_frame(summary_grad, "tables", "phase25_gradient_continuity.csv")
    summary_sweep = summarize(df_sweep, ("h_a", "h_b"), ["cosine", "rel_l2", "norm_jump"])
    write_frame(summary_sweep, "tables", "phase25_h_sweep.csv")
    summary_switch = summarize(df_switch, ("case",), ["dcolor_max", "dalpha_max", "dloss"])
    write_frame(summary_switch, "tables", "phase25_switch_jump.csv")

    # ---------------- figure ---------------- #
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3))
    param_names = [p for p in FD_PARAMS]
    width = 0.8 / max(len(methods), 1)
    for i, method in enumerate(methods):
        sub = ok[ok["method"] == method]
        ys = [float(sub[sub["parameter"] == p]["cosine"].mean()) if len(sub[sub["parameter"] == p]) else np.nan
              for p in param_names]
        axes[0].bar(np.arange(len(param_names)) + i * width, ys, width=width, label=method)
    axes[0].set_xticks(np.arange(len(param_names)) + 0.4)
    axes[0].set_xticklabels(param_names, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("cos(autograd, finite difference)")
    axes[0].set_title("gradient consistency")
    axes[0].set_ylim(min(0.5, float(ok["cosine"].min()) - 0.05), 1.02)
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3, axis="y")

    grouped = summary_sweep
    axes[1].semilogx(grouped["h_b"], grouped["cosine_mean"], "o-")
    axes[1].set_xlabel("thickness h (smaller side of the step)")
    axes[1].set_ylabel("cos(grad(h), grad(h_next))")
    axes[1].set_title("gradient continuity across h")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].set_ylim(min(0.9, float(grouped["cosine_mean"].min()) - 0.02), 1.005)

    switch = df_switch.groupby("case")[["dcolor_max", "dalpha_max"]].mean()
    axes[2].bar(np.arange(len(switch.index)), switch["dalpha_max"], label="max |d alpha|")
    axes[2].set_xticks(np.arange(len(switch.index)))
    axes[2].set_xticklabels(switch.index, fontsize=8)
    axes[2].set_ylabel("max output jump")
    axes[2].set_title("hard type flip vs continuous h step")
    axes[2].grid(alpha=0.3, axis="y")
    fig.suptitle("Phase 25 - gradient continuity and type-switch jump")
    save_figure(fig, "phase25_gradient_continuity.png")

    payload = {
        "experiment": "phase25",
        "n_records": int(len(df_grad)),
        "seeds": len(seeds),
        "methods": methods,
        "h_grid": hs,
        "fd_eps": eps,
        "gradient_cosine_min": float(ok["cosine"].min()) if len(ok) else float("nan"),
        "gradient_rel_l2_max": float(ok["rel_l2"].max()) if len(ok) else float("nan"),
        "h_sweep_cosine_min": float(df_sweep["cosine"].min()) if len(df_sweep) else float("nan"),
        "hard_flip_dalpha_max": float(df_switch[df_switch["case"] == "hard_flip"]["dalpha_max"].max())
        if len(df_switch) else float("nan"),
        "continuous_step_dalpha_max": float(
            df_switch[df_switch["case"] == "continuous_step"]["dalpha_max"].max()
        ) if len(df_switch) else float("nan"),
    }
    ctx.finish(payload)
    save_json(LOGS / "phase25_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
