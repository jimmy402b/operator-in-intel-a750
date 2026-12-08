"""Phase 32 - fast-renderer ablation and quality/cost Pareto.

Scans node count (4/6/8/12/16), panel boundary (fixed_sigma / adaptive_support /
quantile_support), tail correction (none / analytic / extended) and dtype
(float64 / float32) at 100 and 500 primitives, and reports the quality-cost
Pareto together with a recommended training profile.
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 32 fast renderer ablation")
    parser.add_argument("--config", default="configs/exp32.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase32", cfg, run_id="phase32_fast_renderer_ablation")
    ctx.save_config()

    sizes = [int(v) for v in cfg.get("sizes", [100, 500])]
    res = (int(cfg.get("resolution", [32, 32])[0]), int(cfg.get("resolution", [32, 32])[1]))
    level = str(cfg.get("level", "high"))
    seed = int(cfg.get("seed", int(cfg.get("seed_base", 32000))))
    node_counts = [int(v) for v in cfg.get("node_counts", [4, 6, 8, 12, 16])]
    schemes = list(cfg.get("panel_schemes", ["fixed_sigma", "adaptive_support", "quantile_support"]))
    tails = list(cfg.get("tail_modes", ["none", "analytic", "extended"]))
    dtypes = list(cfg.get("dtypes", ["float64", "float32"]))
    grad_sizes = [int(v) for v in cfg.get("gradient_sizes", [100])]
    target_cos = float(cfg.get("target_grad_cosine", 0.99))
    max_cost = float(cfg.get("max_cost_ratio", 12.0))
    camera = make_camera(res, distance=float(cfg.get("camera_distance", 2.0)),
                         fov=float(cfg.get("fov_deg", 40.0)))

    specs: list[ConsistentRendererSpec] = []
    for scheme in schemes:
        for nodes in node_counts:
            for tail in tails:
                for dtype in dtypes:
                    specs.append(ConsistentRendererSpec(
                        panel_scheme=scheme, node_count=nodes, tail_correction=tail, dtype=dtype,
                        ray_chunk=int(cfg.get("render", {}).get("ray_chunk", 32)),
                        max_active=int(cfg.get("render", {}).get("max_active", 32)),
                    ))
    ctx.log(f"phase32: {len(specs)} profiles x {len(sizes)} scenes")

    rows: list[dict[str, Any]] = []
    for n in sizes:
        target = phase27_target_scene(n, level, seed, camera)
        ref = ConsistentContinuousRenderer(node_count=REFERENCE_NODES, tail_correction="analytic",
                                           max_active=32, ray_chunk=32)
        ref_out = ref.render_scene(target, "exact")
        ref_cfg = ref.config_for("exact")
        ref_grad = functional_gradient(target, ref_cfg) if n in grad_sizes else None
        for spec in specs:
            renderer = ConsistentContinuousRenderer(
                panel_scheme=spec.panel_scheme, node_count=spec.node_count,
                tail_correction=spec.tail_correction, dtype=spec.dtype,
                ray_chunk=spec.ray_chunk, max_active=spec.max_active,
            )
            mode = "fixed_node"
            cfg_mode = renderer.config_for(mode)
            t0 = time.perf_counter()
            out = renderer.render_scene(target, mode)
            wall = time.perf_counter() - t0
            row: dict[str, Any] = {
                "phase": 32,
                "n_primitives": int(n),
                "resolution": f"{res[0]}x{res[1]}",
                "n_rays": int(len(target.rays)),
                "panel_scheme": spec.panel_scheme,
                "node_count": int(spec.node_count),
                "tail_correction": spec.tail_correction,
                "dtype": spec.dtype,
                **compare_outputs(ref_out, out),
                "quadrature_mean": float(np.mean(out.n_quadrature.detach().cpu().numpy())),
                "wall_seconds": float(wall),
                "sample_ratio": float(renderer.sample_cost(mode)),
            }
            if ref_grad is not None:
                row.update(compare_gradients(ref_grad, functional_gradient(target, cfg_mode)))
            rows.append(row)
            ctx.log(f"  {spec.panel_scheme:16s} n={spec.node_count:2d} {spec.tail_correction:8s} "
                    f"{spec.dtype:7s} color={row['color_l1']:.2e} cos={row.get('grad_cosine', float('nan')):.5f} "
                    f"wall={wall:.2f}s")

    df = pd.DataFrame(rows)
    write_frame(df, "raw", "phase32_records.parquet")
    metrics = ["color_l1", "color_max", "alpha_l1", "depth_center_l1", "normal_deg_mean",
               "grad_cosine", "grad_rel_l2", "quadrature_mean", "wall_seconds", "sample_ratio"]
    summary = summarize(df, ("n_primitives", "panel_scheme", "node_count", "tail_correction", "dtype"),
                        metrics)
    write_frame(summary, "tables", "phase32_renderer_ablation.csv")

    # ---- recommendation: cheapest profile that clears the consistency bar ----
    usable = df[df["color_l1"] < 1e-3]
    if "grad_cosine" in df:
        usable = usable[usable["grad_cosine"] >= target_cos]
    usable = usable[usable["sample_ratio"] <= max_cost]
    if len(usable):
        best = usable.sort_values(["sample_ratio", "color_l1"]).iloc[0].to_dict()
    else:  # pragma: no cover - fall back to the best available cosine
        best = df.sort_values("grad_cosine", ascending=False).iloc[0].to_dict() if "grad_cosine" in df else {}
    recommended = {
        "panel_scheme": best.get("panel_scheme", "fixed_sigma"),
        "node_count": int(best.get("node_count", 8)),
        "tail_correction": best.get("tail_correction", "analytic"),
        "dtype": best.get("dtype", "float64"),
        "sample_ratio": float(best.get("sample_ratio", float("nan"))),
        "grad_cosine": float(best.get("grad_cosine", float("nan"))),
        "color_l1": float(best.get("color_l1", float("nan"))),
    }
    ctx.log(f"phase32 recommendation: {recommended}")
    save_json(LOGS / "phase32_recommended_profile.json", recommended)

    # ---- Pareto figure ----
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), layout="constrained")
    schemes_present = sorted(df["panel_scheme"].unique())
    cmap = plt.cm.tab10(np.linspace(0, 1, len(schemes_present)))
    for i, scheme in enumerate(schemes_present):
        for n, marker in zip(sorted(df["n_primitives"].unique()), ("o", "s", "^")):
            sub = df[(df["panel_scheme"] == scheme) & (df["n_primitives"] == n)]
            axes[0].scatter(sub["sample_ratio"], np.maximum(sub["color_l1"], 1e-16),
                            s=18, marker=marker, color=cmap[i],
                            label=f"{scheme} ({n}p)" if n == sorted(df["n_primitives"].unique())[0] else None)
            if "grad_cosine" in sub:
                axes[1].scatter(sub["sample_ratio"], sub["grad_cosine"], s=18, marker=marker, color=cmap[i])
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("quadrature samples / ray (relative to fast)")
    axes[0].set_ylabel("mean |color error| vs exact")
    axes[0].set_title("Phase 32 - quality vs cost Pareto")
    axes[0].legend(fontsize=6)
    axes[0].grid(alpha=0.3, which="both")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("quadrature samples / ray (relative to fast)")
    axes[1].set_ylabel("cos(grad, exact grad)")
    axes[1].set_title("gradient consistency vs cost")
    axes[1].axhline(target_cos, color="gray", ls=":", label=f"bar {target_cos}")
    axes[1].legend(fontsize=6)
    axes[1].grid(alpha=0.3, which="both")
    save_figure(fig, "phase32_pareto.png")

    payload = {
        "experiment": "phase32",
        "n_profiles": len(specs),
        "n_rows": int(len(df)),
        "sizes": sizes,
        "node_counts": node_counts,
        "panel_schemes": schemes,
        "tail_modes": tails,
        "dtypes": dtypes,
        "target_grad_cosine": target_cos,
        "max_cost_ratio": max_cost,
        "recommended": recommended,
        "fast_color_l1": float(df[df["sample_ratio"] == 1.0]["color_l1"].mean())
        if (df["sample_ratio"] == 1.0).any() else float("nan"),
    }
    ctx.finish(payload)
    save_json(LOGS / "phase32_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
