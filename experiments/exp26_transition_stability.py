"""Phase 26 - transition stability of the surface <-> volume transition.

Four thickness paths are applied to the same scene: ``large -> small``,
``small -> large``, a random walk in ``log h`` and a *learnt* ``h`` under the
optimiser.  The discrete counterpart (``HardTypeExchange``) is stepped through
the same number of frames by flipping its type bits, so the frame-to-frame
flicker of the two representations can be compared directly.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd

from .common import LOGS, plt, save_figure, save_json
from .continuous_common import (
    RunContext,
    aggregate_render,
    load_config,
    render_config,
    render_numpy,
    seed_list,
    summarize,
    write_frame,
)
from .exp25_gradient_continuity import _mixed_scene, _perturbed

from eggs_proto.continuous_evaluation import continuous_gt_tensors
from eggs_proto.continuous_optimization import ContinuousOptimConfig, train_continuous
from eggs_proto.continuous_renderer import continuous_ground_truth
from eggs_proto.continuous_types import H_SURFACE, H_VOLUME, ContinuousScene
from eggs_proto.continuity_metrics import (
    alpha_step_error,
    color_step_error,
    depth_step_error,
    jump_score,
    switch_stability,
)
from eggs_proto.render_core import RayBatch
from eggs_proto.thickness_schedules import (
    log_h_sweep,
    random_walk_log_h,
)

PATH_LARGE_SMALL = "large_to_small"
PATH_SMALL_LARGE = "small_to_large"
PATH_RANDOM_WALK = "random_walk_log_h"
PATH_LEARNABLE = "learnable_h_optimization"
PATH_HARD_SWITCH = "hard_type_switch"


def _scene_with_thickness(scene: ContinuousScene, h: float) -> ContinuousScene:
    return scene.with_primitives([p.with_thickness(float(h)) for p in scene.primitives])


def _scene_hard_bits(scene: ContinuousScene, step: int, every: int) -> ContinuousScene:
    prims = []
    for idx, prim in enumerate(scene.primitives):
        bit = (step // max(every, 1) + idx) % 2
        prims.append(prim.with_thickness(H_VOLUME if bit else H_SURFACE))
    return scene.with_primitives(prims)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 26 transition stability")
    parser.add_argument("--config", default="configs/exp26.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase26", cfg, run_id="phase26_transition_stability")
    ctx.save_config()

    seeds = seed_list(cfg)
    steps = int(cfg.get("steps", 40))
    sigma = float(cfg.get("random_walk_sigma", 0.35))
    exchange_every = int(cfg.get("hard_exchange_every", 4))
    learn_it = int(cfg.get("learnable_iterations", 40))
    n_rays = int(cfg.get("n_rays", 16))
    rc = render_config(cfg, mode="exact")
    ocfg_learn = ContinuousOptimConfig(iterations=learn_it)
    ctx.log(f"phase26: {len(seeds)} seeds, {steps} steps, learnable {learn_it} it")

    records: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []

    schedules = {
        PATH_LARGE_SMALL: log_h_sweep(1e-1, 1e-4, steps),
        PATH_SMALL_LARGE: log_h_sweep(1e-4, 1e-1, steps),
        PATH_RANDOM_WALK: random_walk_log_h(2e-2, sigma, steps, seed=0),
    }

    for seed in seeds:
        base = _mixed_scene(seed, n_rays)
        batch = RayBatch.from_rays(base.rays, None)

        # ---------- deterministic thickness paths ----------
        for path, schedule in schedules.items():
            prev_out: dict[str, np.ndarray] | None = None
            series: dict[str, list[float]] = {"alpha": [], "color": [], "depth": []}
            steps_rows = []
            for step in range(steps):
                h = schedule.thickness_at(step) if path != PATH_RANDOM_WALK else \
                    random_walk_log_h(2e-2, sigma, steps, seed=seed).thickness_at(step)
                scene = _scene_with_thickness(base, h)
                out = render_numpy(scene, rc, "exact")
                row = {"path": path, "seed": int(seed), "step": int(step), "h": float(h),
                       **aggregate_render(out)}
                if prev_out is not None:
                    row.update({
                        "dcolor_max": color_step_error(out, prev_out)["max"],
                        "dalpha_max": alpha_step_error(out, prev_out)["max"],
                        "ddepth_max": depth_step_error(out, prev_out, "depth_emission")["max"],
                    })
                else:
                    row.update({"dcolor_max": 0.0, "dalpha_max": 0.0, "ddepth_max": 0.0})
                steps_rows.append(row)
                series["alpha"].append(float(row["alpha_mean"]))
                series["color"].append(float(row["color_mean"]))
                series["depth"].append(float(row["depth_emission_mean"]))
                prev_out = out
                records.append(row)

            traj = [{"h": r["h"]} for r in steps_rows]
            stability = switch_stability(traj)
            stability.update({
                "path": path, "seed": int(seed), "kind": "continuous",
                "alpha_flicker_mean": float(np.mean([r["dalpha_max"] for r in steps_rows[1:]])),
                "alpha_flicker_max": float(np.max([r["dalpha_max"] for r in steps_rows[1:]])),
                "color_flicker_mean": float(np.mean([r["dcolor_max"] for r in steps_rows[1:]])),
                "color_flicker_max": float(np.max([r["dcolor_max"] for r in steps_rows[1:]])),
                "depth_flicker_mean": float(np.mean([r["ddepth_max"] for r in steps_rows[1:]])),
                "depth_flicker_max": float(np.max([r["ddepth_max"] for r in steps_rows[1:]])),
                "alpha_jump_ratio": jump_score(series["alpha"])["jump_ratio"],
                "nan_count": int(np.sum([r["nan_count"] for r in steps_rows])),
            })
            stability_rows.append(stability)

        # ---------- hard type flips ----------
        prev_out = None
        alpha_series = []
        hard_rows = []
        for step in range(steps):
            scene = _scene_hard_bits(base, step, exchange_every)
            h_values = scene.thicknesses()
            out = render_numpy(scene, rc, "exact")
            row = {"path": PATH_HARD_SWITCH, "seed": int(seed), "step": int(step),
                   "h": float(np.mean(h_values)), **aggregate_render(out)}
            if prev_out is not None:
                row.update({
                    "dcolor_max": color_step_error(out, prev_out)["max"],
                    "dalpha_max": alpha_step_error(out, prev_out)["max"],
                    "ddepth_max": depth_step_error(out, prev_out, "depth_emission")["max"],
                })
            else:
                row.update({"dcolor_max": 0.0, "dalpha_max": 0.0, "ddepth_max": 0.0})
            hard_rows.append(row)
            alpha_series.append(float(row["alpha_mean"]))
            prev_out = out
            records.append(row)
        stability = switch_stability([{"h": float(np.mean(_scene_hard_bits(base, s, exchange_every).thicknesses()))}
                                      for s in range(steps)])
        stability.update({
            "path": PATH_HARD_SWITCH, "seed": int(seed), "kind": "discrete",
            "alpha_flicker_mean": float(np.mean([r["dalpha_max"] for r in hard_rows[1:]])),
            "alpha_flicker_max": float(np.max([r["dalpha_max"] for r in hard_rows[1:]])),
            "color_flicker_mean": float(np.mean([r["dcolor_max"] for r in hard_rows[1:]])),
            "color_flicker_max": float(np.max([r["dcolor_max"] for r in hard_rows[1:]])),
            "depth_flicker_mean": float(np.mean([r["ddepth_max"] for r in hard_rows[1:]])),
            "depth_flicker_max": float(np.max([r["ddepth_max"] for r in hard_rows[1:]])),
            "alpha_jump_ratio": jump_score(alpha_series)["jump_ratio"],
            "nan_count": int(np.sum([r["nan_count"] for r in hard_rows])),
        })
        stability_rows.append(stability)

        # ---------- learnt thickness under the optimiser ----------
        target = base
        gt = continuous_gt_tensors(continuous_ground_truth(target, rc))
        init = _perturbed(target, seed)
        result = train_continuous(init, target, batch, gt, ocfg_learn, rc,
                                  "ContinuousThickness", seed=seed)
        traj = [{"h": point["h_mean"]} for point in result.thickness_trajectory]
        stability = switch_stability(traj)
        losses = np.asarray(result.losses, dtype=np.float64)
        flicker = {
            "loss_flicker_mean": float(np.mean(np.abs(np.diff(losses)))) if losses.size > 1 else 0.0,
            "loss_flicker_max": float(np.max(np.abs(np.diff(losses)))) if losses.size > 1 else 0.0,
            "alpha_flicker_mean": float("nan"), "alpha_flicker_max": float("nan"),
            "color_flicker_mean": float("nan"), "color_flicker_max": float("nan"),
            "depth_flicker_mean": float("nan"), "depth_flicker_max": float("nan"),
            "alpha_jump_ratio": float("nan"),
        }
        stability.update(flicker)
        stability.update({
            "path": PATH_LEARNABLE, "seed": int(seed), "kind": "learnable",
            "iterations_run": int(result.iterations_run),
            "loss_first": float(losses[0]) if losses.size else float("nan"),
            "loss_final": float(losses[-1]) if losses.size else float("nan"),
            "diverged": bool(result.diverged),
            "nan_count": int(np.sum(~np.isfinite(losses))),
        })
        stability_rows.append(stability)
        for point in result.thickness_trajectory:
            records.append({
                "path": PATH_LEARNABLE, "seed": int(seed), "step": int(point["iteration"]),
                "h": float(point["h_mean"]), "h_min": float(point["h_min"]),
                "h_max": float(point["h_max"]), "h_log_std": float(point["h_log_std"]),
                "loss": float(result.losses[point["iteration"] - 1]),
                "t_floor": point["t_floor"], "t_cap": point["t_cap"],
                "dcolor_max": float("nan"), "dalpha_max": float("nan"),
                "ddepth_max": float("nan"),
            })

    df = pd.DataFrame(records)
    write_frame(df, "raw", "phase26_records.parquet")
    df_stab = pd.DataFrame(stability_rows)
    write_frame(df_stab, "raw", "phase26_stability.parquet")

    metrics = ["alpha_flicker_mean", "alpha_flicker_max", "color_flicker_mean",
               "color_flicker_max", "depth_flicker_mean", "depth_flicker_max",
               "alpha_jump_ratio", "oscillation", "mean_abs_step", "max_abs_step",
               "loss_flicker_mean", "loss_flicker_max", "nan_count"]
    summary = summarize(df_stab, ("path",), metrics)
    write_frame(summary, "tables", "phase26_transition_stability.csv")

    hard = df_stab[df_stab["path"] == PATH_HARD_SWITCH]
    cont = df_stab[df_stab["path"] == PATH_LARGE_SMALL]
    ratio = float(hard["alpha_flicker_mean"].mean() / max(cont["alpha_flicker_mean"].mean(), 1e-12))

    # ---------------- figure ---------------- #
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), layout="constrained")
    for path in (PATH_LARGE_SMALL, PATH_SMALL_LARGE, PATH_RANDOM_WALK, PATH_HARD_SWITCH):
        sub = df[(df["path"] == path) & (df["seed"] == seeds[0])]
        axes[0, 0].plot(sub["step"], sub["alpha_mean"], "o-", ms=2.5, label=path)
        axes[0, 1].semilogy(sub["step"], np.maximum(sub["dalpha_max"], 1e-12), "o-", ms=2.5, label=path)
    axes[0, 0].set_ylabel("alpha coverage (mean)")
    axes[0, 0].set_xlabel("frame")
    axes[0, 0].set_title("attribute trajectory (seed %d)" % seeds[0])
    axes[0, 0].legend(fontsize=6)
    axes[0, 1].set_ylabel("max |d alpha| per frame")
    axes[0, 1].set_xlabel("frame")
    axes[0, 1].set_title("frame-to-frame flicker")
    axes[0, 1].legend(fontsize=6)

    sub_learn = df[(df["path"] == PATH_LEARNABLE) & (df["seed"] == seeds[0])]
    axes[1, 0].semilogy(sub_learn["step"], sub_learn["h"], label="h mean")
    axes[1, 0].semilogy(sub_learn["step"], sub_learn["h_min"], "--", label="h min")
    axes[1, 0].semilogy(sub_learn["step"], sub_learn["h_max"], ":", label="h max")
    axes[1, 0].set_xlabel("optimisation iteration")
    axes[1, 0].set_ylabel("thickness h")
    axes[1, 0].set_title("learned thickness trajectory")
    axes[1, 0].legend(fontsize=7)
    axes[1, 0].grid(alpha=0.3, which="both")
    axes[1, 1].plot(sub_learn["step"], sub_learn["loss"])
    axes[1, 1].set_xlabel("optimisation iteration")
    axes[1, 1].set_ylabel("training loss")
    axes[1, 1].set_title("optimiser loss (learnable h)")
    axes[1, 1].grid(alpha=0.3)
    for ax in axes.ravel():
        ax.tick_params(labelsize=8)
    fig.suptitle("Phase 26 - transition stability")
    save_figure(fig, "phase26_transition_stability.png")

    payload = {
        "experiment": "phase26",
        "n_records": int(len(df)),
        "seeds": len(seeds),
        "steps": steps,
        "hard_vs_continuous_flicker_ratio": ratio,
        "continuous_alpha_flicker_mean": float(cont["alpha_flicker_mean"].mean()),
        "hard_alpha_flicker_mean": float(hard["alpha_flicker_mean"].mean()),
        "learnable_h_final_mean": float(df_stab[df_stab["path"] == PATH_LEARNABLE]["mean_abs_step"].mean()),
        "learnable_loss_drop": float(
            (df_stab[df_stab["path"] == PATH_LEARNABLE]["loss_first"]
             - df_stab[df_stab["path"] == PATH_LEARNABLE]["loss_final"]).mean()),
        "nan_total": int(df_stab["nan_count"].fillna(0).sum()),
        "diverged_total": int((df_stab.get("diverged", pd.Series(dtype=bool)) == True).sum()),
    }
    ctx.finish(payload)
    save_json(LOGS / "phase26_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
