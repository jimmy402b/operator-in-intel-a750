"""Phase 10 - equal-budget optimisation.

Three budget definitions are compared on the same scenes / initialisation / loss:

1. **equal iteration**   - every renderer runs ``iterations`` Adam steps;
2. **equal sample budget** - every renderer spends the same number of *exact
   ray evaluations* (``reference_iterations * base_fraction`` full-image passes);
3. **equal wall-clock**  - every renderer runs for ``seconds`` seconds.

Every final parameter set is scored by an oracle re-render, with depth under the
unified CENTER_PROXY convention.  Nothing here is converted into GPU FPS.

Outputs
-------
``results/raw/phase10_records.parquet``
``results/tables/phase10_summary.csv`` / ``phase10_paired_vs_fast.csv``
``results/figures/phase10_equal_budget.png`` / ``phase10_pareto.png``
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    RAW,
    TABLES,
    RunContext,
    build_render_config,
    load_config,
    plt,
    save_figure,
    save_json,
    write_table,
)
from .v02_optim import build_gt, equal_sample_iterations, make_forward, renderer_label

from eggs_proto.buffers import oracle_ground_truth, render_buffers
from eggs_proto.camera import Camera
from eggs_proto.metrics import paired_wilcoxon, psnr, rgb_mse
from eggs_proto.budget_renderer import BudgetedRenderer
from eggs_proto.optimization import OptimConfig, evaluate_scene, train
from eggs_proto.render_core import RayBatch, render_rays
from eggs_proto.scene_gen import phase3_init_scene, phase3_target_scene

JITTER = {"center": 0.04, "opacity": 0.12, "color": 0.12, "scale": 0.15, "normal": 0.15}


def camera_for(res: tuple[int, int], distance: float, fov: float) -> Camera:
    return Camera(
        position=np.zeros(3),
        target=np.array([0.0, 0.0, distance]),
        width=res[1],
        height=res[0],
        fov_deg=fov,
        near=0.05,
        far=50.0,
    )


def plan_iterations(
    regime: str,
    fraction: float,
    cfg: dict[str, Any],
) -> int | None:
    """Iteration count for a renderer under a budget regime (None = wall-clock)."""
    if regime == "equal_iteration":
        return int(cfg["equal_iteration"]["iterations"])
    if regime == "equal_sample_budget":
        sample = cfg["equal_sample_budget"]
        return equal_sample_iterations(
            base_fraction=float(sample["base_exact_fraction"]),
            reference_iterations=int(sample["reference_iterations"]),
            fraction=fraction,
            max_iterations=int(sample.get("max_iterations", 60)),
        )
    return None


def run_one(
    kind: str,
    regime: str,
    level: str,
    seed: int,
    cfg: Any,
    optim_cfg: OptimConfig,
    plan_cfg: dict[str, Any],
    distance: float,
    fov: float,
) -> list[dict[str, Any]]:
    res = tuple(plan_cfg["resolution"])
    camera = camera_for(res, distance, fov)
    target = phase3_target_scene(int(plan_cfg["n_primitives"]), level, seed, camera,
                                 surfel_fraction=float(plan_cfg.get("surfel_fraction", 0.3)))
    init = phase3_init_scene(target, seed, JITTER, camera)
    batch = RayBatch.from_rays(target.rays, cfg)
    shape = (res[0], res[1])
    gt = build_gt(target, batch, cfg, shape, depth_convention="center")
    forward = make_forward(kind, cfg)
    policy = getattr(forward, "policy", None)
    # the oracle evaluates *every* ray exactly; the fast path evaluates none
    if policy is not None:
        fraction = float(policy.budget_fraction)
    elif kind == "oracle":
        fraction = 1.0
    else:
        fraction = 0.0

    iterations = plan_iterations(regime, fraction, plan_cfg)
    wall_seconds = float(plan_cfg["equal_wall_clock"]["seconds"]) if regime == "equal_wall_clock" else None
    result = train(
        init, batch, "oracle" if kind == "oracle" else "fast", cfg, gt, optim_cfg, shape,
        render_fn=forward, depth_field="center",
        iterations=iterations if iterations is not None else 10_000,
        max_wall_seconds=wall_seconds,
    )
    trained_scene = result.final_params.to_scene(init.rays, name=f"{level}_{regime}_{renderer_label(kind)}_{seed}")
    gt_obj = oracle_ground_truth(target, cfg)
    evaluation = evaluate_scene(trained_scene, batch, cfg, gt_obj, target, shape, depth_convention="center")
    own_fraction = float("nan")
    if policy is None:
        own = render_buffers(trained_scene, "oracle" if kind == "oracle" else "fast", cfg)
        own_psnr = psnr(own["color"], gt_obj.color)
    else:
        # the true self-render of the routed parameters: fast for the complement,
        # oracle for the selected rays
        renderer = BudgetedRenderer(cfg, policy, measure_timings=False)
        own_result = renderer.render_scene(trained_scene)
        own_psnr = psnr(own_result.color.detach().numpy(), gt_obj.color.reshape(-1, 3))
        own_fraction = float(own_result.exact_fraction)

    estimated_exact_passes = float(result.iterations_run * (1.0 if kind == "oracle" else fraction))
    return [{
        "level": level,
        "seed": int(seed),
        "regime": regime,
        "renderer": renderer_label(kind),
        "exact_fraction": fraction,
        "iterations_planned": -1 if iterations is None else int(iterations),
        "iterations_run": int(result.iterations_run),
        "wall_seconds": float(result.elapsed),
        "seconds_per_iteration": float(result.elapsed / max(result.iterations_run, 1)),
        "estimated_exact_passes": estimated_exact_passes,
        "final_loss": float(result.final_loss),
        "grad_norm_mean": float(result.grad_norm_mean),
        "diverged": bool(result.diverged),
        "oracle_psnr": float(evaluation["psnr"]),
        "oracle_mse": float(evaluation["mse"]),
        "own_psnr": float(own_psnr),
        "own_exact_fraction": float(own_fraction) if policy is not None else float("nan"),
        "depth_mae": float(evaluation["depth_mae"]),
        "chamfer": float(evaluation["chamfer"]),
        "normal_error_deg": float(evaluation["normal_error_deg"]),
        "depth_convention": evaluation["depth_convention"],
    }]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seeds", type=int, default=0)
    parser.add_argument("--regimes", default="", help="comma separated subset of regimes to run/redo")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    render_cfg = build_render_config(cfg)
    run = RunContext("phase10", cfg, run_id="phase10", seed=int(cfg.get("seed_base", 10000)))
    run.save_config()
    run.log(f"phase 10 start: {render_cfg.as_dict()}")

    plan_cfg = {
        "resolution": tuple(cfg.get("resolution", [16, 16])),
        "n_primitives": int(cfg.get("n_primitives", 100)),
        "surfel_fraction": float(cfg.get("surfel_fraction", 0.3)),
        "equal_iteration": dict(cfg.get("regimes", {}).get("equal_iteration", {"iterations": 20})),
        "equal_sample_budget": dict(cfg.get("regimes", {}).get("equal_sample_budget", {})),
        "equal_wall_clock": dict(cfg.get("regimes", {}).get("equal_wall_clock", {"seconds": 8.0})),
    }
    plan_cfg["equal_sample_budget"].setdefault("base_exact_fraction", 0.10)
    plan_cfg["equal_sample_budget"].setdefault("reference_iterations", 20)
    plan_cfg["equal_sample_budget"].setdefault("max_iterations", 60)
    seeds = int(args.seeds or cfg.get("seeds", 10))
    levels = list(cfg.get("levels", ["medium", "high"]))
    kinds = list(cfg.get("renderers", ["fast", "oracle", "GlobalTopRisk@0.05", "GlobalTopRisk@0.10", "GlobalTopRisk@0.20"]))
    regimes = ["equal_iteration", "equal_sample_budget", "equal_wall_clock"]
    if args.regimes:
        requested = [r.strip() for r in args.regimes.split(",") if r.strip()]
        regimes = [r for r in regimes if r in requested]
        if not regimes:
            raise SystemExit(f"no known regime in {requested!r}")
    opt_params = dict(cfg.get("optim", {}))
    optim_cfg = OptimConfig(**{k: v for k, v in opt_params.items() if k in OptimConfig.__dataclass_fields__})
    distance = float(cfg.get("camera_distance", 2.0))
    fov = float(cfg.get("fov_deg", 40.0))
    seed_base = int(cfg.get("seed_base", 10000))

    if args.quick:
        seeds, levels, kinds, regimes = 1, levels[:1], kinds[:2], regimes[:1]

    records: list[dict[str, Any]] = []
    started = time.time()
    for regime in regimes:
        for level in levels:
            for inst in range(seeds):
                seed = seed_base + inst * 131
                for kind in kinds:
                    rows = run_one(kind, regime, level, seed, render_cfg, optim_cfg, plan_cfg, distance, fov)
                    records.extend(rows)
                run.log(
                    f"{regime} {level}: seed {seed} done "
                    f"({len(records)} rows, {time.time() - started:.0f}s)"
                )

    # merge with existing records (targeted re-runs must replace only their regimes)
    parquet = RAW / "phase10_records.parquet"
    if args.regimes and parquet.exists():
        old_df = pd.read_parquet(parquet)
        keep = old_df[~old_df["regime"].isin(regimes)]
        df = pd.concat([keep, pd.DataFrame(records)], ignore_index=True)
        write_table(df, parquet)
    else:
        write_table(records, parquet)
        df = pd.DataFrame(records)

    summary_rows: list[dict[str, Any]] = []
    for (regime, level, renderer), sub in df.groupby(["regime", "level", "renderer"]):
        summary_rows.append({
            "regime": regime,
            "level": level,
            "renderer": renderer,
            "n_seeds": int(len(sub)),
            "exact_fraction": float(sub["exact_fraction"].mean()),
            "iterations_run_mean": float(sub["iterations_run"].mean()),
            "wall_seconds_mean": float(sub["wall_seconds"].mean()),
            "estimated_exact_passes_mean": float(sub["estimated_exact_passes"].mean()),
            "oracle_psnr_mean": float(sub["oracle_psnr"].mean()),
            "oracle_psnr_std": float(sub["oracle_psnr"].std()),
            "oracle_mse_mean": float(sub["oracle_mse"].mean()),
            "own_psnr_mean": float(sub["own_psnr"].mean()),
            "depth_mae_mean": float(sub["depth_mae"].mean()),
            "chamfer_mean": float(sub["chamfer"].mean()),
            "normal_error_mean": float(sub["normal_error_deg"].mean()),
            "diverged": int(sub["diverged"].sum()),
            "seconds_per_iteration_mean": float(sub["seconds_per_iteration"].mean()),
        })
    write_table(summary_rows, TABLES / "phase10_summary.csv")

    paired_rows: list[dict[str, Any]] = []
    for (regime, level, renderer), sub in df.groupby(["regime", "level", "renderer"]):
        if renderer == "fast":
            continue
        fast_sub = df[(df["regime"] == regime) & (df["level"] == level) & (df["renderer"] == "fast")]
        fast_psnr = fast_sub.sort_values("seed")["oracle_psnr"].to_numpy()
        psnr_values = sub.sort_values("seed")["oracle_psnr"].to_numpy()
        if len(fast_psnr) != len(psnr_values) or len(psnr_values) < 3:
            continue
        test = paired_wilcoxon(psnr_values, fast_psnr)
        paired_rows.append({
            "regime": regime,
            "level": level,
            "renderer": renderer,
            "delta_psnr": float(np.mean(psnr_values) - np.mean(fast_psnr)),
            "delta_depth_mae": float(sub["depth_mae"].mean() - fast_sub["depth_mae"].mean()),
            "delta_chamfer": float(sub["chamfer"].mean() - fast_sub["chamfer"].mean()),
            "wilcoxon_p": float(test["p_value"]),
            "n": int(len(psnr_values)),
        })
    write_table(paired_rows, TABLES / "phase10_paired_vs_fast.csv")

    make_figures(df)
    summary = {
        "n_records": len(records),
        "seeds": seeds,
        "levels": levels,
        "renderers": kinds,
        "regimes": regimes,
        "summary": summary_rows,
        "paired": paired_rows,
        "render_config": render_cfg.as_dict(),
        "optim": opt_params,
        "elapsed_seconds": time.time() - started,
    }
    save_json(RAW.parent / "logs" / "phase10_summary.json", summary)
    run.finish(summary)
    run.log(f"phase 10 done in {time.time() - started:.1f}s")
    return 0


def make_figures(df: pd.DataFrame) -> None:
    regimes = list(df["regime"].unique())
    fig, axes = plt.subplots(1, len(regimes), figsize=(4.6 * len(regimes), 4.2), squeeze=False)
    for ax, regime in zip(axes[0], regimes):
        sub = df[df["regime"] == regime]
        levels = list(sub["level"].unique())
        width = 0.8 / max(sub["renderer"].nunique(), 1)
        for k, renderer in enumerate(sorted(sub["renderer"].unique())):
            values = [sub[(sub["level"] == level) & (sub["renderer"] == renderer)]["oracle_psnr"].mean()
                      for level in levels]
            ax.bar(np.arange(len(levels)) + (k - (sub["renderer"].nunique() - 1) / 2) * width,
                   values, width=width, label=renderer)
        ax.set_xticks(np.arange(len(levels)))
        ax.set_xticklabels(levels)
        ax.set_ylabel("oracle-evaluated PSNR (dB)")
        ax.set_title(regime.replace("_", " "), fontsize=9)
        ax.legend(fontsize=6)
    save_figure(fig, "phase10_equal_budget.png")

    fig, ax = plt.subplots(figsize=(7, 4.6))
    for level, marker in (("medium", "o"), ("high", "^")):
        sub = df[df["level"] == level]
        for renderer, colour in zip(sorted(sub["renderer"].unique()), ["tab:red", "tab:green", "tab:blue", "tab:cyan", "tab:purple"]):
            rsub = sub[sub["renderer"] == renderer]
            points = rsub.groupby("wall_seconds").agg(
                wall=("wall_seconds", "mean"), psnr=("oracle_psnr", "mean")
            ).sort_values("wall")
            ax.plot(points["wall"], points["psnr"], marker=marker, ms=3, color=colour, alpha=0.8,
                    label=f"{renderer} ({level})")
    ax.set_xlabel("wall-clock seconds per training run (CPU)")
    ax.set_ylabel("oracle-evaluated PSNR (dB)")
    ax.set_title("Phase 10: quality vs CPU wall-clock (not GPU FPS)")
    ax.legend(fontsize=6, ncol=2)
    save_figure(fig, "phase10_pareto.png")


if __name__ == "__main__":
    raise SystemExit(main())
