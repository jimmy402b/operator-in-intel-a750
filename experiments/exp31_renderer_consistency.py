"""Phase 31 - renderer consistency (fast / fixed-node / exact).

A fixed batch of 100 / 500 / 2000-primitive scenes is rendered with several
consistency profiles and compared against the high-precision reference:
colour, alpha, depth, normal error, gradient cosine / relative L2, quadrature
samples, wall-clock and NaN count.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import LOGS, plt, save_figure, save_json
from .continuous_common import RunContext, load_config, make_camera, write_frame, summarize

from eggs_proto.consistent_renderer import ConsistentContinuousRenderer, ConsistentRendererSpec
from eggs_proto.continuous_types import phase27_target_scene
from eggs_proto.renderer_consistency import (
    compare_gradients,
    compare_outputs,
    functional_gradient,
)

REFERENCE_NODES = 32


def _profiles(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    profiles = list(cfg.get("profiles", []))
    if not profiles:
        profiles = [{"name": "fast", "mode": "fast"}]
    return profiles


def _renderer(profile: dict[str, Any], shared: dict[str, Any]) -> ConsistentContinuousRenderer:
    kwargs = {k: profile[k] for k in ("panel_scheme", "node_count", "tail_correction", "dtype")
              if k in profile}
    kwargs.setdefault("panel_scheme", "fixed_sigma")
    kwargs.setdefault("node_count", 8)
    kwargs.setdefault("tail_correction", shared.get("tail_correction", "analytic"))
    kwargs.setdefault("dtype", shared.get("dtype", "float64"))
    return ConsistentContinuousRenderer(
        **kwargs,
        k_sigma_panel=float(shared.get("k_sigma_panel", 6.0)),
        k_sigma_support=float(shared.get("k_sigma_support", 6.0)),
        max_active=int(shared.get("max_active", 32)),
        ray_chunk=int(shared.get("ray_chunk", 32)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 31 renderer consistency")
    parser.add_argument("--config", default="configs/exp31.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase31", cfg, run_id="phase31_renderer_consistency")
    ctx.save_config()

    sizes = [int(v) for v in cfg.get("sizes", [100, 500, 2000])]
    res = (int(cfg.get("resolution", [32, 32])[0]), int(cfg.get("resolution", [32, 32])[1]))
    level = str(cfg.get("level", "high"))
    seed = int(cfg.get("seed", int(cfg.get("seed_base", 31000))))
    shared = dict(cfg.get("render", {}))
    profiles = _profiles(cfg)
    grad_max = int(cfg.get("with_gradients_max_primitives", 500))
    camera = make_camera(res, distance=float(cfg.get("camera_distance", 2.0)),
                         fov=float(cfg.get("fov_deg", 40.0)))

    rows: list[dict[str, Any]] = []
    for n in sizes:
        target = phase27_target_scene(n, level, seed, camera)
        ctx.log(f"phase31: {n} primitives, {len(target.rays)} rays")
        ref = _renderer({"name": "exact", "mode": "exact", "node_count": REFERENCE_NODES}, shared)
        ref_cfg = ref.config_for("exact")
        t_ref = time.perf_counter()
        ref_out = ref.render_scene(target, "exact")
        ref_wall = time.perf_counter() - t_ref
        ref_grad = functional_gradient(target, ref_cfg) if n <= grad_max else None

        for profile in profiles:
            renderer = _renderer(profile, shared)
            mode = str(profile.get("mode", "fixed_node"))
            cfg_mode = renderer.config_for(mode)
            t0 = time.perf_counter()
            out = renderer.render_scene(target, mode)
            wall = time.perf_counter() - t0
            row: dict[str, Any] = {
                "phase": 31,
                "profile": str(profile.get("name", mode)),
                "mode": mode,
                "panel_scheme": cfg_mode.panel_scheme,
                "node_count": int(cfg_mode.gl_nodes),
                "tail_correction": cfg_mode.tail_correction,
                "dtype": cfg_mode.dtype,
                "n_primitives": int(n),
                "resolution": f"{res[0]}x{res[1]}",
                "n_rays": int(len(target.rays)),
                **compare_outputs(ref_out, out),
                "quadrature_mean": float(np.mean(out.n_quadrature.detach().cpu().numpy())),
                "wall_seconds": float(wall),
                "wall_per_ray_ms": float(1000.0 * wall / max(len(target.rays), 1)),
                "ref_wall_seconds": float(ref_wall),
                "sample_ratio": float(renderer.sample_cost(mode)),
            }
            if ref_grad is not None:
                test_grad = functional_gradient(target, cfg_mode)
                row.update(compare_gradients(ref_grad, test_grad))
            rows.append(row)
            ctx.log(f"  {row['profile']:18s} color={row['color_l1']:.3e} "
                    f"alpha={row['alpha_l1']:.3e} cos={row.get('grad_cosine', float('nan')):.4f} "
                    f"wall={wall:.2f}s")

    df = pd.DataFrame(rows)
    write_frame(df, "raw", "phase31_records.parquet")
    metrics = ["color_l1", "color_max", "alpha_l1", "alpha_max", "transmittance_l1",
               "depth_center_l1", "depth_center_max", "depth_emission_l1", "normal_deg_mean",
               "grad_cosine", "grad_rel_l2", "quadrature_mean", "wall_seconds",
               "wall_per_ray_ms", "sample_ratio", "nan_count"]
    summary = summarize(df, ("n_primitives", "profile"), metrics)
    write_frame(summary, "tables", "phase31_consistency.csv")

    # ---- figure: error and cost by profile, per scene size ----
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), layout="constrained")
    names = [str(p.get("name", p.get("mode"))) for p in profiles]
    colors = plt.cm.tab10(np.linspace(0, 1, len(names)))
    for i, name in enumerate(names):
        sub = df[df["profile"] == name]
        axes[0].loglog(sub["n_primitives"], np.maximum(sub["color_l1"], 1e-16), "o-",
                       color=colors[i], label=name)
        axes[1].plot(sub["n_primitives"], sub.get("grad_cosine", np.nan), "o-",
                     color=colors[i], label=name)
    axes[0].set_xlabel("primitives")
    axes[0].set_ylabel("mean |color error| vs exact")
    axes[0].set_title("Phase 31 - colour gap by renderer profile")
    axes[0].legend(fontsize=6)
    axes[0].grid(alpha=0.3, which="both")
    axes[1].set_xlabel("primitives")
    axes[1].set_ylabel("cos(grad, exact grad)")
    axes[1].set_title("gradient consistency")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(alpha=0.3)
    save_figure(fig, "phase31_gap.png")

    payload = {
        "experiment": "phase31",
        "n_rows": int(len(df)),
        "sizes": sizes,
        "resolution": f"{res[0]}x{res[1]}",
        "profiles": names,
        "reference": f"exact mode, {REFERENCE_NODES} nodes",
        "best_grad_cosine": float(df["grad_cosine"].max()) if "grad_cosine" in df else float("nan"),
        "fast_grad_cosine": float(
            df[(df["profile"] == "fast") & (df["n_primitives"] == sizes[0])]["grad_cosine"].mean()
        ) if "grad_cosine" in df else float("nan"),
        "full_precision_figure": "results/figures/phase31_gap.png",
    }
    ctx.finish(payload)
    save_json(LOGS / "phase31_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
