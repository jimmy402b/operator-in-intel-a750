"""Phase 9 - scale sweep.

Part A (renderer-only): 100 / 500 / 2000 primitives at 32x32 / 64x64 / 128x128
for low / medium / high overlap.  The oracle is evaluated on a fixed 1024-ray
subset (documented in every record) because a full float64 oracle at 128x128
with 2000 primitives is not affordable on CPU; the exact fraction and the
selection itself are computed over the *whole* image.

Part B (reduced optimisation grid): 100 / 500 primitives at 16x16 / 32x32 /
64x64 with 20 / 100 / 500 iterations.  CPU budget forced 2-3 seeds for the
heaviest cells (recorded in ``results/logs/phase9_summary.json``); the core cell
keeps 10 seeds.

Outputs
-------
``results/raw/phase9_renderer_records.parquet`` / ``phase9_optim_records.parquet``
``results/tables/phase9_renderer_summary.csv`` / ``phase9_optim_summary.csv``
``results/figures/phase9_scale_renderer.png`` / ``phase9_scale_optimization.png``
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
from .v02_optim import build_gt, make_forward, renderer_label

from eggs_proto.budget_policy import make_policy
from eggs_proto.camera import Camera
from eggs_proto.depth_conventions import DepthConvention
from eggs_proto.metrics import psnr, rgb_mse, spearman
from eggs_proto.optimization import OptimConfig, evaluate_scene, train
from eggs_proto.render_core import RayBatch, compute_ray_risk, render_rays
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


def run_renderer_cell(
    n_prims: int,
    res: tuple[int, int],
    level: str,
    seed: int,
    cfg: Any,
    eval_rays: int,
    budgets: list[float],
    distance: float,
    fov: float,
) -> dict[str, Any]:
    camera = camera_for(res, distance, fov)
    scene = phase3_target_scene(n_prims, level, seed, camera)
    batch = RayBatch.from_rays(scene.rays, cfg)
    n_rays = batch.n_rays
    t0 = time.perf_counter()
    fast = render_rays(scene, batch, "fast", cfg)
    fast_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    risk_info = compute_ray_risk(scene, batch, cfg)
    risk_seconds = time.perf_counter() - t0
    risk = risk_info["risk"]

    rng = np.random.default_rng(seed + 4242)
    n_eval = int(min(eval_rays, n_rays))
    eval_idx = np.sort(rng.choice(n_rays, size=n_eval, replace=False))
    eval_batch = batch.index(eval_idx)
    t0 = time.perf_counter()
    oracle_eval = render_rays(scene, eval_batch, "oracle", cfg)
    oracle_seconds = time.perf_counter() - t0

    fast_color_eval = fast.color.numpy()[eval_idx]
    oracle_color_eval = oracle_eval.color.numpy()
    true_error_eval = np.linalg.norm(fast_color_eval - oracle_color_eval, axis=1)
    fast_mse = rgb_mse(fast_color_eval, oracle_color_eval)
    record: dict[str, Any] = {
        "part": "renderer",
        "n_primitives": n_prims,
        "resolution": f"{res[0]}x{res[1]}",
        "resolution_area": res[0] * res[1],
        "level": level,
        "seed": seed,
        "n_rays": n_rays,
        "n_eval_rays": n_eval,
        "fast_mse": fast_mse,
        "fast_psnr": psnr(fast_color_eval, oracle_color_eval),
        "risk_mean": float(np.mean(risk)),
        "risk_error_spearman_eval": spearman(risk[eval_idx], true_error_eval),
        "fast_seconds": fast_seconds,
        "risk_seconds": risk_seconds,
        "oracle_eval_seconds": oracle_seconds,
        "oracle_seconds_per_ray": oracle_seconds / max(n_eval, 1),
        "oracle_samples_per_ray": float(oracle_eval.n_samples.float().mean()),
        "fast_samples_per_ray": float(fast.n_samples.float().mean()),
    }
    depth_fast = fast.depth_center.numpy()[eval_idx]
    depth_oracle = oracle_eval.depth_center.numpy()
    record["fast_depth_center_mae"] = float(np.mean(np.abs(depth_fast - depth_oracle)))
    for budget in budgets:
        policy = make_policy("GlobalTopRisk", budget_fraction=budget, seed=seed)
        mask = policy.select_exact_rays(
            risk, np.ones(n_rays, dtype=bool), budget_fraction=budget,
            depth=fast.depth_center.numpy(), rng=np.random.default_rng(seed),
        )
        pred = fast_color_eval.copy()
        exact_in_eval = mask[eval_idx]
        pred[exact_in_eval] = oracle_color_eval[exact_in_eval]
        mse = rgb_mse(pred, oracle_color_eval)
        depth_pred = depth_fast.copy()
        depth_pred[exact_in_eval] = depth_oracle[exact_in_eval]
        record[f"mse_budget_{int(round(budget * 100))}"] = mse
        record[f"psnr_budget_{int(round(budget * 100))}"] = psnr(pred, oracle_color_eval)
        record[f"depth_mae_budget_{int(round(budget * 100))}"] = float(
            np.mean(np.abs(depth_pred - depth_oracle))
        )
        record[f"exact_fraction_{int(round(budget * 100))}"] = float(mask.mean())
        record[f"mse_reduction_{int(round(budget * 100))}"] = float(fast_mse / max(mse, 1e-30))
    return record


def run_optim_cell(
    n_prims: int,
    res: tuple[int, int],
    iterations: int,
    level: str,
    seed: int,
    kind: str,
    cfg: Any,
    optim_cfg: OptimConfig,
    distance: float,
    fov: float,
) -> list[dict[str, Any]]:
    camera = camera_for(res, distance, fov)
    target = phase3_target_scene(n_prims, level, seed, camera)
    init = phase3_init_scene(target, seed, JITTER, camera)
    batch = RayBatch.from_rays(target.rays, cfg)
    shape = (res[0], res[1])
    gt = build_gt(target, batch, cfg, shape, depth_convention="center")
    forward = make_forward(kind, cfg)
    result = train(
        init, batch, "oracle" if kind == "oracle" else "fast", cfg, gt, optim_cfg, shape,
        render_fn=forward, depth_field="center", iterations=iterations,
    )
    from eggs_proto.buffers import oracle_ground_truth

    trained_scene = result.final_params.to_scene(init.rays, name=f"{level}_{renderer_label(kind)}_{seed}")
    evaluation = evaluate_scene(
        trained_scene,
        batch,
        cfg,
        oracle_ground_truth(target, cfg),
        target,
        shape,
        depth_convention="center",
    )
    row = {
        "part": "optimization",
        "n_primitives": n_prims,
        "resolution": f"{res[0]}x{res[1]}",
        "iterations_requested": iterations,
        "iterations_run": result.iterations_run,
        "level": level,
        "seed": int(seed),
        "renderer": renderer_label(kind),
        "train_seconds": result.elapsed,
        "seconds_per_iteration": result.elapsed / max(result.iterations_run, 1),
        "final_loss": result.final_loss,
        "grad_norm_mean": result.grad_norm_mean,
        "diverged": bool(result.diverged),
        **{f"eval_{k}": v for k, v in evaluation.items() if not isinstance(v, str)},
        "eval_depth_convention": evaluation["depth_convention"],
    }
    return [row]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--renderer-only", action="store_true")
    parser.add_argument("--optim-only", action="store_true")
    parser.add_argument("--quick", action="store_true", help="tiny grid for smoke tests")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    render_cfg = build_render_config(cfg)
    run = RunContext("phase9", cfg, run_id="phase9", seed=int(cfg.get("seed_base", 9000)))
    run.save_config()
    run.log(f"phase 9 start: {render_cfg.as_dict()}")
    distance = float(cfg.get("camera_distance", 2.0))
    fov = float(cfg.get("fov_deg", 40.0))
    seed_base = int(cfg.get("seed_base", 9000))

    renderer_cfg = dict(cfg.get("renderer", {}))
    optim_section = dict(cfg.get("optimization", {}))
    started = time.time()

    # ---------------- Part A: renderer-only scale ------------------------- #
    renderer_records: list[dict[str, Any]] = []
    if not args.optim_only:
        prims_list = list(renderer_cfg.get("primitives", [100, 500, 2000]))
        res_list = [tuple(r) for r in renderer_cfg.get("resolutions", [[32, 32], [64, 64], [128, 128]])]
        levels = list(renderer_cfg.get("overlap_levels", ["low", "medium", "high"]))
        instances_cfg = renderer_cfg.get("instances", 5)
        eval_cfg = renderer_cfg.get("eval_rays", 1024)
        per_prims_res = {int(k): [tuple(r) for r in v] for k, v in dict(renderer_cfg.get("resolutions_by_primitives", {})).items()}
        budgets = [float(b) for b in renderer_cfg.get("budgets", [0.05, 0.1, 0.2, 1.0])]
        if args.quick:
            prims_list, res_list, levels, instances = prims_list[:1], res_list[:1], levels[:1], 1
        for n_prims in prims_list:
            inst_count = _per_prims(instances_cfg, n_prims)
            eval_count = _per_prims(eval_cfg, n_prims)
            resolutions = per_prims_res.get(int(n_prims), res_list)
            for res in resolutions:
                for li, level in enumerate(levels):
                    for inst in range(inst_count):
                        seed = seed_base + 1000 * li + inst * 37
                        record = run_renderer_cell(
                            n_prims, res, level, seed, render_cfg, eval_count, budgets, distance, fov
                        )
                        renderer_records.append(record)
                    run.log(
                        f"renderer: {n_prims} prims, {res[0]}x{res[1]}, {level}: "
                        f"{inst_count} seeds, {eval_count} eval rays ({time.time() - started:.0f}s)"
                    )
        write_table(renderer_records, RAW / "phase9_renderer_records.parquet")
        df_r = pd.DataFrame(renderer_records)
        summary = []
        for (n_prims, resolution, level), sub in df_r.groupby(["n_primitives", "resolution", "level"]):
            row = {
                "n_primitives": int(n_prims),
                "resolution": resolution,
                "level": level,
                "n_seeds": int(len(sub)),
                "n_eval_rays": int(sub["n_eval_rays"].mean()),
                "fast_mse": float(sub["fast_mse"].mean()),
                "fast_psnr": float(sub["fast_psnr"].mean()),
                "fast_seconds": float(sub["fast_seconds"].mean()),
                "risk_seconds": float(sub["risk_seconds"].mean()),
                "oracle_eval_seconds": float(sub["oracle_eval_seconds"].mean()),
                "oracle_seconds_per_ray": float(sub["oracle_seconds_per_ray"].mean()),
                "fast_depth_center_mae": float(sub["fast_depth_center_mae"].mean()),
                "risk_error_spearman_eval": float(sub["risk_error_spearman_eval"].mean()),
                "elapsed_rows": int(len(sub)),
            }
            for budget in budgets:
                tag = int(round(budget * 100))
                row[f"mse_budget_{tag}"] = float(sub[f"mse_budget_{tag}"].mean())
                row[f"mse_reduction_{tag}"] = float(sub[f"mse_reduction_{tag}"].mean())
                row[f"depth_mae_budget_{tag}"] = float(sub[f"depth_mae_budget_{tag}"].mean())
                row[f"exact_fraction_{tag}"] = float(sub[f"exact_fraction_{tag}"].mean())
            summary.append(row)
        write_table(summary, TABLES / "phase9_renderer_summary.csv")
        make_renderer_figure(pd.DataFrame(summary), budgets)

    # ---------------- Part B: reduced optimisation grid -------------------- #
    optim_records: list[dict[str, Any]] = []
    if not args.renderer_only:
        seed_counts = {str(k): int(v) for k, v in optim_section.get("seed_counts", {}).items()}
        # keys look like "100/32x32/20" -> (primitives, resolution, iterations)
        dims = {}
        for key in seed_counts:
            n_prims, res_tag, iters = str(key).split("/")
            width, height = res_tag.split("x")
            dims[key] = (int(n_prims), (int(height), int(width)), int(iters))
        if args.quick:
            seed_counts = {"100/16x16/20": 1}
        kinds = list(optim_section.get("renderers", ["fast", "oracle", "budget:GlobalTopRisk:0.10"]))
        levels = list(optim_section.get("levels", ["medium", "high"]))
        opt_params = dict(cfg.get("optim", {}))
        optim_cfg = OptimConfig(**{k: v for k, v in opt_params.items() if k in OptimConfig.__dataclass_fields__})
        for key, n_seeds in seed_counts.items():
            n_prims, res, iterations = dims[key]
            for level in levels:
                for inst in range(n_seeds):
                    seed = seed_base + inst * 131
                    for kind in kinds:
                        rows = run_optim_cell(
                            n_prims, res, iterations, level, seed, kind, render_cfg, optim_cfg, distance, fov
                        )
                        optim_records.extend(rows)
                run.log(
                    f"optim: {key} {level}: {n_seeds} seeds x {len(kinds)} renderers "
                    f"({time.time() - started:.0f}s)"
                )
        write_table(optim_records, RAW / "phase9_optim_records.parquet")
        df_o = pd.DataFrame(optim_records)
        summary = []
        for (n_prims, resolution, iterations, level, renderer), sub in df_o.groupby(
            ["n_primitives", "resolution", "iterations_requested", "level", "renderer"]
        ):
            row = {
                "n_primitives": int(n_prims),
                "resolution": resolution,
                "iterations": int(iterations),
                "level": level,
                "renderer": renderer,
                "n_seeds": int(len(sub)),
                "psnr_mean": float(sub["eval_psnr"].mean()),
                "psnr_std": float(sub["eval_psnr"].std()),
                "depth_mae_mean": float(sub["eval_depth_mae"].mean()),
                "chamfer_mean": float(sub["eval_chamfer"].mean()),
                "normal_error_mean": float(sub["eval_normal_error_deg"].mean()),
                "train_seconds_mean": float(sub["train_seconds"].mean()),
                "seconds_per_iteration_mean": float(sub["seconds_per_iteration"].mean()),
                "diverged": int(sub["diverged"].sum()),
            }
            summary.append(row)
        write_table(summary, TABLES / "phase9_optim_summary.csv")
        make_optim_figure(pd.DataFrame(summary))

    renderer_elapsed = time.time() - started
    summary_json = {
        "renderer_records": len(renderer_records),
        "optim_records": len(optim_records),
        "seed_policy": {
            "renderer_instances": renderer_cfg.get("instances"),
            "optimization": optim_section.get("seed_counts"),
            "reason": optim_section.get("reason"),
        },
        "elapsed_seconds": renderer_elapsed,
        "render_config": render_cfg.as_dict(),
    }
    save_json(RAW.parent / "logs" / "phase9_summary.json", summary_json)
    run.finish(summary_json)
    run.log(f"phase 9 done in {renderer_elapsed:.1f}s")
    return 0


def _per_prims(value: Any, n_prims: int) -> int:
    """Config value may be a scalar or a {primitives: value} mapping."""
    if isinstance(value, dict):
        return int(value.get(int(n_prims), value.get(str(n_prims), min(value.values()))))
    return int(value)


def make_renderer_figure(df: pd.DataFrame, budgets: list[float]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for level, marker in (("low", "o"), ("medium", "s"), ("high", "^")):
        sub = df[(df["level"] == level) & (df["resolution"] == "64x64")]
        if sub.empty:
            continue
        axes[0].plot(sub["n_primitives"], sub["fast_mse"], marker=marker, label=f"fast ({level})")
        for budget in budgets:
            tag = int(round(budget * 100))
            if budget >= 1.0:
                continue
            axes[0].plot(sub["n_primitives"], sub[f"mse_budget_{tag}"], marker=marker, ls="--",
                         label=f"top{tag}% ({level})")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("primitives")
    axes[0].set_ylabel("RGB MSE vs oracle (1024-ray eval)")
    axes[0].set_title("Phase 9: renderer scale sweep (64x64)", fontsize=9)
    axes[0].legend(fontsize=6, ncol=2)
    for budget in budgets:
        if budget >= 1.0:
            continue  # exact oracle: MSE 0, the ratio is undefined
        tag = int(round(budget * 100))
        curve = df.groupby("n_primitives")[f"mse_reduction_{tag}"].mean()
        axes[1].plot(curve.index, curve.values, marker="o", ms=3, label=f"budget {tag}%")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("primitives")
    axes[1].set_ylabel("MSE reduction vs fast")
    axes[1].set_title("Phase 9: budget benefit vs scene size", fontsize=9)
    axes[1].legend(fontsize=7)
    save_figure(fig, "phase9_scale_renderer.png")


def make_optim_figure(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    markers = {"fast": "o", "oracle": "s", "GlobalTopRisk@0.10": "^", "GlobalTopRisk@0.1": "^"}
    grouped = df.groupby(["n_primitives", "resolution", "iterations", "level"])
    for (n_prims, resolution, iterations, level), sub in grouped:
        for renderer, rsub in sub.groupby("renderer"):
            label = f"{n_prims}p {resolution} {iterations}it {level} {renderer}"
            axes[0].scatter(iterations, rsub["psnr_mean"].mean(), marker=markers.get(renderer, "o"),
                            label=label if level == "high" else None)
            axes[1].scatter(n_prims, rsub["depth_mae_mean"].mean(), marker=markers.get(renderer, "o"))
    axes[0].set_xlabel("iterations")
    axes[0].set_ylabel("PSNR (oracle-evaluated)")
    axes[0].set_title("Phase 9: optimisation vs iterations", fontsize=9)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("primitives")
    axes[1].set_ylabel("depth MAE (CENTER_PROXY)")
    axes[1].set_title("Phase 9: optimisation vs scene size", fontsize=9)
    handles, labels = axes[1].get_legend_handles_labels()
    if not labels:
        axes[0].legend(fontsize=5, ncol=2)
    save_figure(fig, "phase9_scale_optimization.png")


if __name__ == "__main__":
    raise SystemExit(main())
