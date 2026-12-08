"""Shared plumbing for the v0.3 experiments (Phase 16-22)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from eggs_proto.budget_policy import make_policy
from eggs_proto.camera import Camera
from eggs_proto.optimization import OptimConfig, gt_tensors
from eggs_proto.render_core import RayBatch, RenderConfig, render_rays
from eggs_proto.risk_schedule import RiskRefreshSchedule
from eggs_proto.scene_gen import phase3_init_scene, phase3_target_scene
from eggs_proto.selective_training import METHOD_SPECS, SelectiveTrainer
from eggs_proto.training_budget import TrainingBudget, equal_exact_sample_budget
from eggs_proto.types import Scene

from eggs_proto.buffers import oracle_ground_truth


def make_camera(res: tuple[int, int], distance: float = 2.0, fov: float = 40.0) -> Camera:
    return Camera(
        position=np.zeros(3),
        target=np.array([0.0, 0.0, distance]),
        width=res[1],
        height=res[0],
        fov_deg=fov,
        near=0.05,
        far=50.0,
    )


def build_render_config(cfg: dict[str, Any]) -> RenderConfig:
    render = dict(cfg.get("render", {}))
    known = RenderConfig.__dataclass_fields__.keys()
    kwargs = {k: v for k, v in render.items() if k in known}
    if "panel_sigmas" in kwargs:
        kwargs["panel_sigmas"] = tuple(float(v) for v in kwargs["panel_sigmas"])
    return RenderConfig(**kwargs)


def make_optim_config(cfg: dict[str, Any], iterations: int) -> OptimConfig:
    params = dict(cfg.get("optim", {}))
    known = OptimConfig.__dataclass_fields__.keys()
    kwargs = {k: v for k, v in params.items() if k in known}
    kwargs["iterations"] = int(iterations)
    return OptimConfig(**kwargs)


def scene_pair(
    n_primitives: int,
    level: str,
    seed: int,
    camera: Camera,
    jitter: dict[str, float],
    surfel_fraction: float = 0.3,
) -> tuple[Scene, Scene]:
    target = phase3_target_scene(n_primitives, level, seed, camera, surfel_fraction=surfel_fraction)
    init = phase3_init_scene(target, seed, jitter, camera)
    return target, init


def iterations_for_method(
    method: str,
    n_rays: int,
    cfg: dict[str, Any],
    regime: str,
    *,
    wall_seconds: float | None = None,
) -> int:
    """Iteration count under a budget regime (``equal_iteration``/``equal_exact_sample``/``equal_wall_clock``)."""
    base_iterations = int(cfg.get("iterations", 20))
    if regime == "equal_wall_clock":
        return int(cfg.get("max_iterations", 100000))
    if regime != "equal_exact_sample":
        return base_iterations
    total = equal_exact_sample_budget(
        n_rays,
        base_fraction=float(cfg.get("base_exact_fraction", 0.10)),
        reference_iterations=int(cfg.get("reference_iterations", base_iterations)),
    )
    fraction = METHOD_SPECS[method][1]
    if fraction <= 0.0:
        # FastFull spends no exact samples; it is given the same iteration count as
        # the reference budgeted run so that wall-clock differences stay visible
        return min(base_iterations, int(cfg.get("max_iterations_cap", 60)))
    k = max(int(round(fraction * n_rays)), 1)
    return int(min(max(total // k, 1), int(cfg.get("max_iterations_cap", 60))))


def run_one(
    method: str,
    level: str,
    seed: int,
    n_primitives: int,
    res: tuple[int, int],
    cfg: dict[str, Any],
    *,
    regime: str = "equal_iteration",
    iterations: int | None = None,
    risk_mode: str = "every_step",
    eval_every: int = 1,
    distance: float = 2.0,
    fov: float = 40.0,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one selective-training run; returns (summary row, trajectory rows, ledger rows)."""
    render_cfg = build_render_config(cfg)
    camera = make_camera(res, distance, fov)
    jitter = dict(cfg.get("jitter", {}))
    target, init = scene_pair(n_primitives, level, seed, camera, jitter, float(cfg.get("surfel_fraction", 0.3)))
    batch = RayBatch.from_rays(target.rays, render_cfg)
    gt_object = oracle_ground_truth(target, render_cfg)
    gt = gt_tensors(gt_object, torch.float64)

    fraction = float(METHOD_SPECS[method][1])
    n_iter = int(iterations if iterations is not None else iterations_for_method(method, batch.n_rays, cfg, regime))
    ocfg = make_optim_config(cfg, n_iter)
    schedule = RiskRefreshSchedule(mode=risk_mode, total_iterations=n_iter)
    budget = TrainingBudget(
        exact_ray_fraction=fraction,
        max_iterations=n_iter,
        max_wall_seconds=float(cfg["wall_seconds"]) if regime == "equal_wall_clock" else None,
        total_exact_ray_evals=None,
    )
    trainer = SelectiveTrainer(
        render_cfg,
        ocfg,
        method,
        schedule=schedule,
        budget=budget,
        seed=int(seed),
        eval_every=int(cfg.get("eval_every", eval_every)),
    )
    run = trainer.run(init, target, batch, gt, res, gt_object=gt_object)

    run_id = f"{method}_L{level}_s{seed}_{n_primitives}p_{res[0]}x{res[1]}"
    row: dict[str, Any] = {
        "run_id": run_id,
        "method": method,
        "level": level,
        "seed": int(seed),
        "n_primitives": int(n_primitives),
        "resolution": f"{res[0]}x{res[1]}",
        "regime": regime,
        "risk_mode": risk_mode,
        "iterations_planned": int(n_iter),
        "iterations_run": int(run.iterations_run),
        "exact_ray_fraction_target": fraction,
        "mask_exact_fraction": float(run.mask_exact_fraction),
        "wall_seconds": float(run.wall_seconds),
        "diverged": bool(run.diverged),
        **{f"eval_{k}": float(v) for k, v in run.evaluation.items()},
        **{f"ledger_{k}": v for k, v in run.ledger_summary.items()},
        **{k: float(v) for k, v in run.selection_metrics.items()},
        **{f"traj_{k}": v for k, v in run.trajectory_summary.items()},
        "budget_total_exact_evals": run.budget["total_exact_ray_evals"],
        "schedule_mode": run.schedule["mode"],
    }
    if extra:
        row.update(extra)
    trajectory_rows = [
        {"run_id": run_id, "method": method, "level": level, "seed": int(seed), "n_primitives": int(n_primitives),
         "resolution": f"{res[0]}x{res[1]}", "regime": regime, **point}
        for point in run.trajectory
    ]
    ledger_rows = [
        {"run_id": run_id, "method": method, "level": level, "seed": int(seed), "n_primitives": int(n_primitives),
         "resolution": f"{res[0]}x{res[1]}", "regime": regime, **record}
        for record in run.ledger_records
    ]
    return row, trajectory_rows, ledger_rows



#: budget-matched random control for every TopRisk budget
MATCHED_RANDOM = {"TopRisk5": "Random5", "TopRisk10": "Random10", "TopRisk20": "Random20",
                  "UniformDepth10": "Random10"}


def paired_table(
    df: pd.DataFrame,
    keys: tuple[str, ...] = ("level",),
    references: tuple[str, ...] = ("FastFull",),
    metric: str = "eval_oracle_psnr",
    min_pairs: int = 3,
) -> pd.DataFrame:
    """Paired Wilcoxon table.

    Every method is compared against (a) the listed references and (b) its
    budget-matched random control (TopRisk k % vs Random k %), which is the
    comparison that matters for the routing claim.
    """
    import numpy as np

    from eggs_proto.metrics import paired_wilcoxon

    rows: list[dict[str, Any]] = []
    for key, sub in df.groupby(list(keys), dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        methods_here = set(sub["method"])
        for method in sorted(methods_here):
            refs = [r for r in references if r in methods_here and r != method]
            matched = MATCHED_RANDOM.get(method)
            if matched and matched in methods_here:
                refs.append(matched)
            for reference in dict.fromkeys(refs):
                a = sub[sub["method"] == method].sort_values("seed")[metric].to_numpy()
                b = sub[sub["method"] == reference].sort_values("seed")[metric].to_numpy()
                n = min(len(a), len(b))
                if n < min_pairs:
                    continue
                paired_w = paired_wilcoxon(a[:n], b[:n])
                row = {name: value for name, value in zip(keys, key)}
                row.update({
                    "method": method,
                    "reference": reference,
                    "n": int(n),
                    "matched_budget": reference == matched,
                    "delta_psnr": float(np.mean(a[:n]) - np.mean(b[:n])),
                    "wilcoxon_p": float(paired_w["p_value"]),
                })
                rows.append(row)
    return pd.DataFrame(rows)

def summarize(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    """Mean/std summary of the recorded metrics per group."""
    rows = []
    for key, sub in df.groupby(by, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = {name: value for name, value in zip(by, key)}
        row["n_seeds"] = int(sub["seed"].nunique())
        for metric in metrics:
            values = pd.to_numeric(sub.get(metric), errors="coerce").dropna().to_numpy()
            if values.size == 0:
                row[f"{metric}_mean"] = float("nan")
                row[f"{metric}_std"] = float("nan")
                continue
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)
