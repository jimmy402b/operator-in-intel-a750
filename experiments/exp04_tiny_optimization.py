"""Phase 3: tiny inverse optimisation with PyTorch CPU autograd.

Three identical optimiser setups differ only in the renderer used forward:
EGGS-fast, oracle and adaptive.  For every (overlap level, seed, renderer) we
record the training curve, gradient statistics and - most importantly -
the *parameter quality* evaluated independently with the oracle renderer.

Outputs
-------
``results/raw/phase3_records.parquet``
``results/figures/phase3_training_curves.png``
``results/tables/phase3_summary.csv``
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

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

from eggs_proto.buffers import oracle_ground_truth
from eggs_proto.camera import Camera
from eggs_proto.metrics import paired_wilcoxon, psnr
from eggs_proto.optimization import (
    OptimConfig,
    TorchScene,
    evaluate_scene,
    gradient_cosine,
    gradient_vector,
    gt_tensors,
    train,
)
from eggs_proto.render_core import RayBatch, render_rays
from eggs_proto.scene_gen import OVERLAP_LEVELS, phase3_init_scene, phase3_target_scene


def camera_for(res: tuple[int, int], distance: float, fov: float) -> Camera:
    return Camera(
        position=np.zeros(3),
        target=np.array([0.0, 0.0, distance]),
        width=res[0],
        height=res[1],
        fov_deg=fov,
        near=0.05,
        far=50.0,
    )


def renderer_psnr(scene, batch, mode: str, cfg, gt_color: np.ndarray, shape) -> float:
    out = render_rays(scene, batch, mode, cfg)
    h, w = shape
    img = np.zeros((h, w, 3), dtype=np.float64)
    rows = batch.pixel_ids[:, 0]
    cols = batch.pixel_ids[:, 1]
    img[rows, cols] = out.color.detach().cpu().numpy()
    return psnr(img, gt_color)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--levels", default="", help="debug: comma separated levels")
    parser.add_argument("--seeds", type=int, default=0, help="debug: override seed count")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    render_cfg = build_render_config(cfg)
    optim_params = dict(cfg.get("optim", {}))
    known = OptimConfig.__dataclass_fields__.keys()
    ocfg = OptimConfig(**{k: v for k, v in optim_params.items() if k in known})

    levels = [s.strip() for s in args.levels.split(",") if s.strip()] or list(
        cfg.get("levels", list(OVERLAP_LEVELS))
    )
    seeds = int(args.seeds or cfg.get("seeds", 10))
    renderers = list(cfg.get("renderers", ["fast", "oracle", "adaptive"]))
    res = tuple(cfg.get("resolution", [24, 24]))
    distance = float(cfg.get("camera_distance", 2.0))
    fov = float(cfg.get("fov_deg", 40.0))
    n_primitives = int(cfg.get("n_primitives", 100))
    surfel_fraction = float(cfg.get("surfel_fraction", 0.3))
    jitter = dict(cfg.get("jitter", {}))
    seed_base = int(cfg.get("seed_base", 4000))

    run = RunContext("phase3", cfg, run_id="phase3", seed=seed_base)
    run.save_config()
    run.log(f"phase 3 start: {render_cfg.as_dict()} optim={ocfg.as_dict()}")

    camera = camera_for(res, distance, fov)
    shape = (res[1], res[0])
    records: list[dict[str, Any]] = []
    histories: dict[tuple[str, str], list[list[float]]] = {}
    started = time.time()

    for li, level in enumerate(levels):
        for s in range(seeds):
            seed = seed_base + li * 10_000 + s * 337
            target = phase3_target_scene(n_primitives, level, seed, camera, surfel_fraction=surfel_fraction)
            gt = oracle_ground_truth(target, render_cfg)
            init = phase3_init_scene(target, seed, jitter, camera=camera)
            batch = RayBatch.from_rays(init.rays, render_cfg)
            gt_t = gt_tensors(gt, torch.float64 if ocfg.dtype == "float64" else torch.float32)
            target_params = TorchScene(target, dtype=ocfg.dtype)

            # gradient direction at the initialisation (renderer agreement)
            grads = {}
            for mode in renderers:
                params = TorchScene(init, dtype=ocfg.dtype)
                grads[mode] = gradient_vector(params, batch, mode, render_cfg, gt_t, ocfg, shape)
            cos_fast = gradient_cosine(grads.get("fast", grads["oracle"]), grads["oracle"])
            cos_adaptive = gradient_cosine(grads.get("adaptive", grads["oracle"]), grads["oracle"])

            for mode in renderers:
                result = train(init, batch, mode, render_cfg, gt_t, ocfg, shape)
                trained = result.final_params
                trained_scene = trained.to_scene(init.rays, name=f"{level}_{mode}_{seed}")
                evaluation = evaluate_scene(trained_scene, batch, render_cfg, gt, target, shape)
                own_psnr = renderer_psnr(trained_scene, batch, mode, render_cfg, gt.color, shape)
                displacement = trained.displacement(target_params)
                opacities = torch.sigmoid(trained.g_opacity).detach().numpy()
                scales = torch.exp(trained.g_log_scale).detach().numpy()
                record = {
                    "level": level,
                    "seed": int(seed),
                    "seed_index": s,
                    "renderer": mode,
                    "n_primitives": int(target.n_primitives),
                    "resolution": f"{res[0]}x{res[1]}",
                    "iterations": int(ocfg.iterations),
                    "final_train_loss": result.final_loss,
                    "train_seconds": result.elapsed,
                    "grad_norm_mean": result.grad_norm_mean,
                    "grad_norm_std": result.grad_norm_std,
                    "grad_dispersion_mean": result.grad_dispersion_mean,
                    "grad_cos_fast_oracle": cos_fast,
                    "grad_cos_adaptive_oracle": cos_adaptive,
                    "psnr_oracle_eval": evaluation["psnr"],
                    "mse_oracle_eval": evaluation["mse"],
                    "depth_mae_oracle_eval": evaluation["depth_mae"],
                    "normal_error_deg_oracle_eval": evaluation["normal_error_deg"],
                    "chamfer_oracle_eval": evaluation["chamfer"],
                    "transmittance_mae_oracle_eval": evaluation["transmittance_mae"],
                    "psnr_own_renderer": own_psnr,
                    "center_displacement": displacement["center"],
                    "scale_log_displacement": displacement["gaussian_scale_log"],
                    "opacity_logit_displacement": displacement["opacity_logit"],
                    "color_displacement": displacement["color"],
                    "surfel_center_displacement": displacement["surfel_center"],
                    "surfel_normal_displacement": displacement["surfel_normal"],
                    "final_opacity_mean": float(opacities.mean()) if opacities.size else float("nan"),
                    "final_scale_mean": float(scales.mean()) if scales.size else float("nan"),
                    "min_opacity": float(opacities.min()) if opacities.size else float("nan"),
                    "max_opacity": float(opacities.max()) if opacities.size else float("nan"),
                    "surfel_fraction": float(trained_scene.surfel_fraction),
                    "diverged": bool(result.diverged),
                    "iterations_run": int(len(result.history)),
                    "elapsed_total": time.time() - started,
                }
                records.append(record)
                histories.setdefault((level, mode), []).append(
                    [h["loss"] for h in result.history]
                )
                run.log(
                    f"{level} seed {s} {mode}: loss={result.final_loss:.4f} "
                    f"psnr(oracle)={evaluation['psnr']:.2f} depth_mae={evaluation['depth_mae']:.4f} "
                    f"chamfer={evaluation['chamfer']:.4f} ({result.elapsed:.1f}s)"
                )

    parquet_path = write_table(records, RAW / "phase3_records.parquet")
    write_table(records, RAW / "phase3_records.csv")
    df = pd.read_parquet(parquet_path)

    summary_rows = []
    for (level, mode), sub in df.groupby(["level", "renderer"]):
        row = {"level": level, "renderer": mode, "n": int(len(sub))}
        for metric in (
            "psnr_oracle_eval",
            "psnr_own_renderer",
            "depth_mae_oracle_eval",
            "normal_error_deg_oracle_eval",
            "chamfer_oracle_eval",
            "transmittance_mae_oracle_eval",
            "grad_norm_mean",
            "grad_dispersion_mean",
            "final_opacity_mean",
        ):
            row[f"{metric}_mean"] = float(sub[metric].mean())
            row[f"{metric}_std"] = float(sub[metric].std())
        summary_rows.append(row)
    write_table(summary_rows, TABLES / "phase3_summary.csv")

    # paired comparisons fast vs adaptive per level
    paired_rows = []
    for level in levels:
        fast = df[(df["level"] == level) & (df["renderer"] == "fast")]
        adaptive = df[(df["level"] == level) & (df["renderer"] == "adaptive")]
        if len(fast) == 0 or len(adaptive) == 0:
            continue
        for metric in ("psnr_oracle_eval", "depth_mae_oracle_eval", "normal_error_deg_oracle_eval", "chamfer_oracle_eval"):
            a = fast.sort_values("seed")[metric].to_numpy(dtype=float)
            b = adaptive.sort_values("seed")[metric].to_numpy(dtype=float)
            test = paired_wilcoxon(b, a)
            paired_rows.append(
                {
                    "level": level,
                    "metric": metric,
                    "fast_mean": float(np.mean(a)),
                    "adaptive_mean": float(np.mean(b)),
                    "delta": float(np.mean(b) - np.mean(a)),
                    "relative_change": float(np.mean(b) / max(abs(np.mean(a)), 1e-12) - 1.0),
                    "wilcoxon_p": test["p_value"],
                    "n": test["n"],
                }
            )
    if paired_rows:
        write_table(paired_rows, TABLES / "phase3_paired_tests.csv")

    # training curves
    fig, axes = plt.subplots(1, len(levels), figsize=(4.2 * len(levels), 3.6), squeeze=False)
    for ax, level in zip(axes[0], levels):
        for mode, color in (("fast", "tab:red"), ("oracle", "tab:green"), ("adaptive", "tab:blue")):
            if (level, mode) not in histories:
                continue
            curves = np.array(histories[(level, mode)])
            ax.plot(curves.mean(axis=0), color=color, label=mode)
            ax.fill_between(
                np.arange(curves.shape[1]),
                curves.mean(axis=0) - curves.std(axis=0),
                curves.mean(axis=0) + curves.std(axis=0),
                color=color,
                alpha=0.15,
            )
        ax.set_xlabel("iteration")
        ax.set_ylabel("training loss")
        ax.set_title(f"overlap = {level}")
        ax.legend(fontsize=7)
    save_figure(fig, "phase3_training_curves.png")

    summary = {
        "n_records": len(records),
        "levels": levels,
        "seeds": seeds,
        "renderers": renderers,
        "resolution": f"{res[0]}x{res[1]}",
        "n_primitives": n_primitives,
        "optim": ocfg.as_dict(),
        "render_config": render_cfg.as_dict(),
        "renderer_summary": summary_rows,
        "paired": paired_rows,
    }
    save_json(RAW.parent / "logs" / "phase3_summary.json", summary)
    run.finish(summary)
    run.log(f"phase 3 done in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
