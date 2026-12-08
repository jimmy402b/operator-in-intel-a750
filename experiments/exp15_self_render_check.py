"""Supplementary check for the Phase 10 self-evaluation claim.

Phase 10 originally scored a budgeted run's "own" PSNR with the *fast* renderer,
which conflates "self-render" and "fast render of the trained parameters".
This script re-measures the fan-out explicitly for one cell (high overlap,
equal-wall-clock 8 s, 3 seeds):

    params trained with X  ->  PSNR evaluated by {fast render, budgeted render at
    20 %, oracle render}

so the report can quote the correct "how much does each renderer over/under-rate
its own parameters".

Output: results/tables/phase10_self_render_check.csv
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from experiments.common import RAW, TABLES, build_render_config, load_config, write_table
from experiments.v02_optim import build_gt, make_forward

from eggs_proto.budget_policy import make_policy
from eggs_proto.budget_renderer import BudgetedRenderer
from eggs_proto.buffers import oracle_ground_truth, render_buffers
from eggs_proto.camera import Camera
from eggs_proto.metrics import psnr
from eggs_proto.optimization import OptimConfig, train
from eggs_proto.render_core import RayBatch
from eggs_proto.scene_gen import phase3_init_scene, phase3_target_scene

JITTER = {"center": 0.04, "opacity": 0.12, "color": 0.12, "scale": 0.15, "normal": 0.15}


def main() -> int:
    cfg_yaml = load_config("configs/exp10.yaml")
    render_cfg = build_render_config(cfg_yaml)
    optim_cfg = OptimConfig(iterations=20, dtype="float64")
    res = (16, 16)
    camera = Camera(np.zeros(3), np.array([0.0, 0.0, 2.0]), res[1], res[0], fov_deg=40.0, near=0.05, far=50.0)
    rows = []
    for seed in (10000, 10131, 10262):
        target = phase3_target_scene(100, "high", seed, camera, surfel_fraction=0.3)
        init = phase3_init_scene(target, seed, JITTER, camera)
        batch = RayBatch.from_rays(target.rays, render_cfg)
        gt = build_gt(target, batch, render_cfg, res, depth_convention="center")
        gt_obj = oracle_ground_truth(target, render_cfg)
        for kind in ("fast", "oracle", "GlobalTopRisk@20"):
            forward = make_forward(kind, render_cfg)
            started = time.time()
            result = train(
                init, batch, "oracle" if kind == "oracle" else "fast", render_cfg, gt,
                optim_cfg, res, render_fn=forward, depth_field="center", max_wall_seconds=8.0,
            )
            trained = result.final_params.to_scene(init.rays, name=f"selfcheck_{kind}_{seed}")
            by_oracle = psnr(render_buffers(trained, "oracle", render_cfg)["color"], gt_obj.color)
            by_fast = psnr(render_buffers(trained, "fast", render_cfg)["color"], gt_obj.color)
            by_budget = psnr(
                BudgetedRenderer(render_cfg, make_policy("GlobalTopRisk", 0.20, seed=seed))
                .render_scene(trained).color.detach().numpy(),
                gt_obj.color.reshape(-1, 3),
            )
            rows.append({
                "seed": seed,
                "trained_with": kind,
                "iterations_run": result.iterations_run,
                "wall_seconds": time.time() - started,
                "psnr_by_oracle": by_oracle,
                "psnr_by_fast": by_fast,
                "psnr_by_budgeted_20": by_budget,
                "fast_minus_oracle": by_fast - by_oracle,
                "budgeted_minus_oracle": by_budget - by_oracle,
            })
            print(rows[-1])
    df = pd.DataFrame(rows)
    write_table(df, TABLES / "phase10_self_render_check.csv")
    summary = df.groupby("trained_with")[["psnr_by_oracle", "psnr_by_fast", "psnr_by_budgeted_20",
                                          "fast_minus_oracle", "budgeted_minus_oracle", "iterations_run"]].mean()
    write_table(summary.reset_index(), TABLES / "phase10_self_render_check_summary.csv")
    print(summary.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
