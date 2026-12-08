"""Phase 21 - gradient alignment.

At the *same* parameter state, compare the loss gradient produced by:
  * the full oracle,
  * the fast renderer,
  * TopRisk10 (risk-selected 10 % exact),
  * Random10 (budget-matched random 10 %),
and measure cosine similarity, relative L2 error, per-primitive gradient
variance, and the high-risk-vs-low-risk ray gradient difference.  This answers
whether the training gain is a gradient-bias correction rather than luck.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from .common import RAW, TABLES, RunContext, load_config, plt, save_figure, save_json, write_table
from .v03_common import build_render_config, make_camera, make_optim_config, scene_pair

from eggs_proto.buffers import oracle_ground_truth
from eggs_proto.budget_policy import make_policy
from eggs_proto.optimization import TorchScene, compute_loss, gt_tensors
from eggs_proto.render_core import RayBatch, RenderConfig, compute_ray_risk, render_rays
from eggs_proto.types import Scene


def _grad_vector(params: TorchScene, batch: RayBatch, cfg, gt, ocfg, shape, render_fn) -> dict[str, torch.Tensor]:
    for prm in params.parameters():
        prm.grad = None
    loss, _, _ = compute_loss(
        params, batch, "fast", cfg, gt, ocfg, shape, render_fn=render_fn, depth_field="center"
    )
    loss.backward()
    grads = {}
    for name, p in zip(("g_mean", "s_center", "g_log_scale", "s_log_scale_u", "s_log_scale_v",
                       "g_opacity", "s_opacity", "g_color", "s_color", "s_normal"),
                      (params.g_mean, params.s_center, params.g_log_scale, params.s_log_scale_u,
                       params.s_log_scale_v, params.g_opacity, params.s_opacity, params.g_color,
                       params.s_color, params.s_normal)):
        if p.grad is not None:
            grads[name] = p.grad.detach().clone()
    return grads


def _flat(grads: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([v.reshape(-1) for v in grads.values()])


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(a.norm() * b.norm())
    return float(torch.dot(a, b) / denom) if denom > 0 else float("nan")


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm()) if float(b.norm()) > 0 else float("nan")


def _make_forward(mask: np.ndarray, cfg: RenderConfig):
    """A differentiable composite forward with the given exact-ray mask."""
    from eggs_proto.selective_training import MergedOutput

    def forward(st, batch: RayBatch):
        exact_idx = np.where(mask)[0]
        fast_idx = np.where(~mask)[0]
        n = batch.n_rays
        color = torch.zeros((n, 3), dtype=st.dtype)
        depth = torch.zeros((n,), dtype=st.dtype)
        depth_center = torch.zeros((n,), dtype=st.dtype)
        normal = torch.zeros((n, 3), dtype=st.dtype)
        transmittance = torch.ones((n,), dtype=st.dtype)
        weights = torch.zeros((n, st.n_gaussians + st.n_surfels), dtype=st.dtype)
        if fast_idx.size:
            out = render_rays(Scene(), batch.index(fast_idx), "fast", cfg, tensors=st)  # type: ignore[arg-type]
            idx = torch.as_tensor(fast_idx, dtype=torch.long)
            color = color.index_copy(0, idx, out.color)
            depth = depth.index_copy(0, idx, out.depth)
            depth_center = depth_center.index_copy(0, idx, out.depth_center)
            normal = normal.index_copy(0, idx, out.normal)
            transmittance = transmittance.index_copy(0, idx, out.transmittance)
            weights = weights.index_copy(0, idx, out.weights)
        if exact_idx.size:
            out = render_rays(Scene(), batch.index(exact_idx), "oracle", cfg, tensors=st)  # type: ignore[arg-type]
            idx = torch.as_tensor(exact_idx, dtype=torch.long)
            color = color.index_copy(0, idx, out.color)
            depth = depth.index_copy(0, idx, out.depth)
            depth_center = depth_center.index_copy(0, idx, out.depth_center)
            normal = normal.index_copy(0, idx, out.normal)
            transmittance = transmittance.index_copy(0, idx, out.transmittance)
            weights = weights.index_copy(0, idx, out.weights)
        return MergedOutput(color=color, depth=depth, depth_center=depth_center, normal=normal,
                            transmittance=transmittance, weights=weights)

    return forward


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run = RunContext("phase21", cfg, run_id="phase21", seed=int(cfg.get("seed_base", 21000)))
    run.save_config()
    run.log("phase 21 start")

    levels = list(cfg.get("levels", ["low", "medium", "high"]))
    seeds = int(cfg.get("seeds", 5))
    warm_states = [int(w) for w in cfg.get("warm_iterations", [0, 20, 100])]
    budget = float(cfg.get("budget_fraction", 0.10))
    n_prims = int(cfg.get("n_primitives", 100))
    res = tuple(cfg.get("resolution", [16, 16]))
    render_cfg = build_render_config(cfg)
    distance = float(cfg.get("camera_distance", 2.0))
    fov = float(cfg.get("fov_deg", 40.0))
    seed_base = int(cfg.get("seed_base", 21000))
    if args.quick:
        levels, seeds, warm_states = levels[:1], 1, warm_states[:1]

    rows: list[dict[str, Any]] = []
    started = time.time()
    for level in levels:
        for inst in range(seeds):
            seed = seed_base + inst * 131 + {"low": 0, "medium": 1000, "high": 2000}.get(level, 0)
            camera = make_camera(res, distance, fov)
            target, init = scene_pair(n_prims, level, seed, camera, dict(cfg.get("jitter", {})),
                                     float(cfg.get("surfel_fraction", 0.3)))
            batch = RayBatch.from_rays(target.rays, render_cfg)
            gt_object = oracle_ground_truth(target, render_cfg)
            gt = gt_tensors(gt_object, torch.float64)
            ocfg = make_optim_config(cfg, 1)
            shape = res
            params = TorchScene(init, dtype=ocfg.dtype)
            for warm in warm_states:
                if warm > 0:
                    # warm-start with the reference trainer so the state is not the raw init
                    from eggs_proto.selective_training import SelectiveTrainer
                    from eggs_proto.risk_schedule import RiskRefreshSchedule
                    from eggs_proto.training_budget import TrainingBudget

                    trainer = SelectiveTrainer(
                        render_cfg, make_optim_config(cfg, warm), "TopRisk10",
                        schedule=RiskRefreshSchedule(mode="every_step", total_iterations=warm),
                        budget=TrainingBudget(exact_ray_fraction=budget, max_iterations=warm),
                        seed=seed, eval_every=10 ** 6,
                    )
                    warm_run = trainer.run(init, target, batch, gt, shape, gt_object=gt_object)
                    params = warm_run.final_params
                # risk mask at the current params
                st = params.scene_tensors().detach()
                with torch.no_grad():
                    risk = compute_ray_risk(Scene(), batch, render_cfg, tensors=st)["risk"]  # type: ignore[arg-type]
                    fast_now = render_rays(Scene(), batch, "fast", render_cfg, tensors=st)  # type: ignore[arg-type]
                    oracle_now = render_rays(Scene(), batch, "oracle", render_cfg, tensors=st)  # type: ignore[arg-type]
                err = np.linalg.norm(fast_now.color.numpy() - oracle_now.color.numpy(), axis=1)
                policy = make_policy("GlobalTopRisk", budget_fraction=budget, seed=seed)
                mask_top = policy.select_exact_rays(risk, np.ones(risk.size, dtype=bool), budget_fraction=budget,
                                                   depth=fast_now.depth_center.detach().numpy())
                rng = np.random.default_rng(seed)
                mask_rnd = make_policy("RandomBudget", budget_fraction=budget, seed=seed).select_exact_rays(
                    risk, np.ones(risk.size, dtype=bool), budget_fraction=budget, rng=rng)
                mask_all = np.ones(risk.size, dtype=bool)
                mask_none = np.zeros(risk.size, dtype=bool)
                grads = {
                    "oracle": _grad_vector(params, batch, render_cfg, gt, ocfg, shape, _make_forward(mask_all, render_cfg)),
                    "fast": _grad_vector(params, batch, render_cfg, gt, ocfg, shape, _make_forward(mask_none, render_cfg)),
                    "toprisk10": _grad_vector(params, batch, render_cfg, gt, ocfg, shape, _make_forward(mask_top, render_cfg)),
                    "random10": _grad_vector(params, batch, render_cfg, gt, ocfg, shape, _make_forward(mask_rnd, render_cfg)),
                }
                # high-risk vs low-risk ray gradients, both computed exactly
                order = np.argsort(-err)
                k = max(int(round(0.10 * err.size)), 1)
                mask_high = np.zeros(err.size, dtype=bool)
                mask_high[order[:k]] = True
                mask_low = np.zeros(err.size, dtype=bool)
                mask_low[order[k:]] = True
                g_high = _grad_vector(params, batch, render_cfg, gt, ocfg, shape, _make_forward(mask_high, render_cfg))
                g_low = _grad_vector(params, batch, render_cfg, gt, ocfg, shape, _make_forward(mask_low, render_cfg))
                flat = {name: _flat(value) for name, value in grads.items()}
                ref = flat["oracle"]
                row = {
                    "level": level,
                    "seed": seed,
                    "warm_iterations": int(warm),
                    "n_primitives": n_prims,
                    "budget_fraction": budget,
                    "grad_oracle_norm": float(ref.norm()),
                    "grad_fast_cosine": _cos(flat["fast"], ref),
                    "grad_fast_rel_error": _rel(flat["fast"], ref),
                    "grad_toprisk_cosine": _cos(flat["toprisk10"], ref),
                    "grad_toprisk_rel_error": _rel(flat["toprisk10"], ref),
                    "grad_random_cosine": _cos(flat["random10"], ref),
                    "grad_random_rel_error": _rel(flat["random10"], ref),
                    "high_low_gradient_cosine": _cos(_flat(g_high), _flat(g_low)),
                    "high_gradient_cosine_oracle": _cos(_flat(g_high), ref),
                    "low_gradient_cosine_oracle": _cos(_flat(g_low), ref),
                    "high_gradient_share": float(_flat(g_high).norm() / max(float(ref.norm()), 1e-12)),
                    "low_gradient_share": float(_flat(g_low).norm() / max(float(ref.norm()), 1e-12)),
                    "per_primitive_grad_var_oracle": float(torch.var(grads["oracle"]["g_opacity"]).item()) if "g_opacity" in grads["oracle"] else float("nan"),
                    "per_primitive_grad_var_fast": float(torch.var(grads["fast"]["g_opacity"]).item()) if "g_opacity" in grads["fast"] else float("nan"),
                    "per_primitive_grad_var_toprisk": float(torch.var(grads["toprisk10"]["g_opacity"]).item()),
                    "per_primitive_grad_var_random": float(torch.var(grads["random10"]["g_opacity"]).item()),
                    "risk_error_spearman": float(pd.Series(risk).corr(pd.Series(err), method="spearman")),
                }
                rows.append(row)
                run.log(f"{level}/s{seed}/warm{warm}: cos(fast)={row['grad_fast_cosine']:.3f} "
                        f"cos(top)={row['grad_toprisk_cosine']:.3f} ({time.time() - started:.0f}s)")

    write_table(rows, RAW / "phase21_records.parquet")
    df = pd.DataFrame(rows)
    summary = df.groupby(["level", "warm_iterations"]).agg(
        {c: "mean" for c in df.columns if c.startswith(("grad_", "high_", "low_", "per_primitive", "risk_error"))}
    ).reset_index()
    write_table(summary, TABLES / "phase21_gradient_alignment.csv")
    make_figures(df)
    payload = {
        "n_rows": len(rows),
        "levels": levels,
        "warm_states": warm_states,
        "summary": summary.to_dict(orient="records"),
        "elapsed_seconds": time.time() - started,
    }
    save_json(RAW.parent / "logs" / "phase21_summary.json", payload)
    run.finish(payload)
    run.log(f"phase 21 done in {time.time() - started:.1f}s")
    return 0


def make_figures(df: pd.DataFrame) -> None:
    if df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for warm, group in df.groupby("warm_iterations"):
        for metric, marker in (("grad_fast_cosine", "o"), ("grad_toprisk_cosine", "s"), ("grad_random_cosine", "^")):
            curve = group.groupby("level")[metric].mean()
            axes[0].plot(curve.index, curve.values, marker=marker,
                         label=f"{metric.replace('grad_', '').replace('_cosine', '')} @{warm}it")
    axes[0].axhline(1.0, ls=":", color="k", lw=1)
    axes[0].set_ylabel("cosine to full-oracle gradient")
    axes[0].set_title("Phase 21: gradient alignment (1.0 = oracle)", fontsize=9)
    axes[0].legend(fontsize=6, ncol=2)
    for metric, marker in (("grad_fast_rel_error", "o"), ("grad_toprisk_rel_error", "s"), ("grad_random_rel_error", "^")):
        curve = df.groupby("level")[metric].mean()
        axes[1].plot(curve.index, curve.values, marker=marker, label=metric.replace("grad_", "").replace("_rel_error", ""))
    axes[1].set_ylabel("relative L2 error vs oracle gradient")
    axes[1].set_title("Phase 21: relative gradient error", fontsize=9)
    axes[1].legend(fontsize=7)
    save_figure(fig, "phase21_gradient_alignment.png")


if __name__ == "__main__":
    raise SystemExit(main())
