"""Phase 1: one-dimensional overlap sweep.

For ladders of 2/4/8 primitives we sweep the interval-overlap ratio, the centre
depth gap, alpha, the colour difference and the primitive composition, and
compare EGGS-fast, oracle and adaptive compositing per ray.

Outputs
-------
``results/raw/phase1_records.parquet``
``results/tables/phase1_summary.csv``
``results/figures/phase1_error_vs_overlap.png``
``results/figures/phase1_certificate_coverage.png``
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
    array_error,
    build_render_config,
    load_config,
    plt,
    save_figure,
    save_json,
    write_table,
)

from eggs_proto.metrics import bootstrap_ci, spearman
from eggs_proto.overlap_graph import build_ray_intervals, overlap_ratio
from eggs_proto.render_core import RayBatch, RenderConfig, render_rays
from eggs_proto.risk_certificate import certificate_report, coverage_by_bin
from eggs_proto.scene_gen import LadderSpec, phase1_scene

RENDERERS = ("fast", "oracle", "adaptive")


APPEARANCE_BLOCKS = ("g_opacity", "g_color", "s_opacity", "s_color")
GEOMETRY_BLOCKS = ("g_mean", "g_log_scale", "s_center", "s_log_scale_u", "s_log_scale_v", "s_normal")


def gradient_cosines(scene, cfg: RenderConfig) -> dict[str, float]:
    """Cosine similarity of the colour+depth+transmittance loss gradient between renderers.

    Reported overall and split into appearance (opacity/colour) and geometry
    (centre/scale/normal) blocks, because the fast path's *depth convention*
    (weighted centroid versus emission first moment) dominates the geometry
    difference even when the colour is exact.
    """
    from eggs_proto.optimization import TorchScene

    batch = RayBatch.from_rays(scene.rays, cfg)
    grads: dict[str, dict[str, np.ndarray]] = {}
    for mode in RENDERERS:
        params = TorchScene(scene, dtype=cfg.dtype)
        out = render_rays(scene, batch, mode, cfg, tensors=params.scene_tensors())
        loss = out.color.sum() + out.depth.sum() + out.transmittance.sum()
        loss.backward()
        grads[mode] = {
            name: (
                getattr(params, name).grad.detach().cpu().numpy().reshape(-1).copy()
                if getattr(params, name).grad is not None
                else np.zeros(1)
            )
            for name in (*APPEARANCE_BLOCKS, *GEOMETRY_BLOCKS)
        }

    def flatten(which: str, blocks: tuple[str, ...]) -> np.ndarray:
        return np.concatenate([grads[which][b] for b in blocks])

    def cos(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-14 or nb < 1e-12:
            return float("nan")
        return float(np.dot(a, b) / (na * nb))

    all_blocks = (*APPEARANCE_BLOCKS, *GEOMETRY_BLOCKS)
    out: dict[str, float] = {}
    for mode in ("fast", "adaptive"):
        out[f"grad_cos_{mode}_oracle"] = cos(
            flatten(mode, all_blocks), flatten("oracle", all_blocks)
        )
        out[f"grad_cos_{mode}_oracle_appearance"] = cos(
            flatten(mode, APPEARANCE_BLOCKS), flatten("oracle", APPEARANCE_BLOCKS)
        )
        out[f"grad_cos_{mode}_oracle_geometry"] = cos(
            flatten(mode, GEOMETRY_BLOCKS), flatten("oracle", GEOMETRY_BLOCKS)
        )
    return out


def run_single(spec: LadderSpec, seed: int, cfg: RenderConfig, with_gradient: bool) -> dict[str, Any]:
    scene = phase1_scene(spec, seed)
    ray = scene.rays[0]
    intervals = build_ray_intervals(scene, ray, k_sigma=float(cfg.k_sigma_interval))
    batch = RayBatch.from_rays(scene.rays, cfg)
    outs = {mode: render_rays(scene, batch, mode, cfg) for mode in RENDERERS}
    oracle, fast, adaptive = outs["oracle"], outs["fast"], outs["adaptive"]

    n_pairs = 0
    for i in range(len(intervals)):
        for j in range(i + 1, len(intervals)):
            if min(intervals[i].hi, intervals[j].hi) > max(intervals[i].lo, intervals[j].lo):
                n_pairs += 1

    record: dict[str, Any] = {
        "n_primitives": spec.n_primitives,
        "composition": spec.composition,
        "overlap_ratio_target": float(spec.overlap_ratio),
        "overlap_ratio_measured": float(overlap_ratio(intervals)),
        "gap_sigma": float(spec.gap_sigma) if spec.gap_sigma is not None else float("nan"),
        "is_gap_sweep": bool(spec.gap_sigma is not None),
        "alpha": float(spec.alpha),
        "color_diff": float(spec.color_diff),
        "beta": float(spec.beta),
        "seed": int(seed),
        "n_overlap_pairs": int(n_pairs),
        "oracle_color_r": float(oracle.color[0, 0]),
        "oracle_color_g": float(oracle.color[0, 1]),
        "oracle_color_b": float(oracle.color[0, 2]),
        "oracle_transmittance": float(oracle.transmittance[0]),
        "oracle_depth": float(oracle.depth[0]),
        "oracle_samples": int(oracle.n_samples[0]),
        "risk_score": float(adaptive.risk[0]),
        "adaptive_expensive": bool(adaptive.expensive[0]),
        "adaptive_samples": int(adaptive.n_samples[0]),
        "adaptive_components": int(adaptive.n_components[0]),
        "adaptive_expensive_components": int(adaptive.n_expensive_components[0]),
        "fast_samples": int(fast.n_samples[0]),
    }
    record.update({f"fast_{k}": v for k, v in array_error(fast, oracle).items()})
    record.update({f"adaptive_{k}": v for k, v in array_error(adaptive, oracle).items()})
    record["error_ratio"] = float(
        record["adaptive_color_l2"] / record["fast_color_l2"]
        if record["fast_color_l2"] > 1e-12
        else float("nan")
    )
    record["risk_over_error"] = float(
        record["risk_score"] / record["fast_color_l2"] if record["fast_color_l2"] > 1e-12 else float("nan")
    )
    if with_gradient:
        record.update(gradient_cosines(scene, cfg))
    return record


def make_figures(records: list[dict[str, Any]]) -> None:
    df = pd.DataFrame(records)
    colours = {"volumes": "tab:red", "mixed": "tab:purple", "surfaces": "tab:gray"}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for comp, colour in colours.items():
        sub = df[df["composition"] == comp]
        agg = sub.groupby("overlap_ratio_target")[["fast_color_l2", "adaptive_color_l2"]].mean()
        axes[0].plot(agg.index, agg["fast_color_l2"], marker="o", color=colour, label=f"fast ({comp})")
        axes[0].plot(
            agg.index, agg["adaptive_color_l2"], marker="x", linestyle="--", color=colour, alpha=0.7,
            label=f"adaptive ({comp})",
        )
        agg_d = sub.groupby("overlap_ratio_target")[["fast_depth", "adaptive_depth"]].mean()
        axes[1].plot(agg_d.index, agg_d["fast_depth"], marker="o", color=colour, label=f"fast ({comp})")
        axes[1].plot(
            agg_d.index, agg_d["adaptive_depth"], marker="x", linestyle="--", color=colour, alpha=0.7,
            label=f"adaptive ({comp})",
        )
    for ax in axes:
        ax.set_xlabel("target interval overlap ratio")
        ax.set_yscale("log")
        ax.legend(fontsize=6, ncol=2)
    axes[0].set_ylabel("colour error L2 vs oracle")
    axes[0].set_title("Phase 1: colour error vs overlap")
    axes[1].set_ylabel("depth error vs oracle")
    axes[1].set_title("Phase 1: depth error vs overlap (floor = convention)")
    fig.subplots_adjust(wspace=0.32)
    save_figure(fig, "phase1_error_vs_overlap.png")

    # ---- certificate coverage (on rays that actually have measurable error) ---- #
    err = df["fast_color_l2"].to_numpy(dtype=float)
    risk = df["risk_score"].to_numpy(dtype=float)
    keep = err > 1e-6
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = coverage_by_bin(risk[keep], err[keep], quantiles=6)
    if bins:
        xs = [b["risk_mean"] for b in bins]
        ys = [b["error_mean"] for b in bins]
        axes[0].plot(xs, ys, marker="o", color="tab:purple")
        for b in bins:
            axes[0].annotate(f"{b['coverage']*100:.0f}%", (b["risk_mean"], b["error_mean"]), fontsize=8)
    axes[0].set_xlabel("mean risk score in bin")
    axes[0].set_ylabel("mean fast-vs-oracle colour error")
    axes[0].set_title("Phase 1: risk bin vs real error (labels = coverage %), error > 1e-6")
    axes[0].set_xscale("symlog", linthresh=1e-4)
    axes[0].set_yscale("symlog", linthresh=1e-6)
    ratio = np.log10(np.clip(risk[keep] / np.maximum(err[keep], 1e-12), 1e-6, 1e6))
    axes[1].hist(ratio, bins=40, color="tab:purple", alpha=0.8)
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1, label="risk == error")
    axes[1].set_xlabel("log10(risk / true error)")
    axes[1].set_ylabel("count")
    axes[1].legend()
    axes[1].set_title(
        f"certificate ratio distribution (error > 1e-6, n={int(keep.sum())}), "
        f"coverage={np.mean(risk[keep] >= err[keep] - 1e-6)*100:.1f}%"
    )
    save_figure(fig, "phase1_certificate_coverage.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=0, help="debug: limit the number of groups")
    parser.add_argument("--figures-only", action="store_true", help="regenerate figures from the saved records")
    args = parser.parse_args(argv)

    if args.figures_only:
        df = pd.read_parquet(RAW / "phase1_records.parquet")
        make_figures(df.to_dict(orient="records"))
        print("figures regenerated from existing records")
        return 0

    cfg = load_config(args.config)
    render_cfg = build_render_config(cfg)
    run = RunContext("phase1", cfg, run_id="phase1", seed=int(cfg.get("seed_base", 1000)))
    run.save_config()
    run.log(f"phase 1 start: {render_cfg.as_dict()}")

    seeds = int(cfg.get("seeds_per_group", 20))
    seed_base = int(cfg.get("seed_base", 1000))
    records: list[dict[str, Any]] = []

    groups: list[LadderSpec] = []
    for n in cfg.get("n_primitives", [2, 4, 8]):
        for overlap in cfg.get("overlap_ratios", [0.0, 0.25, 0.5, 1.0]):
            for alpha in cfg.get("alpha", [0.3, 0.7]):
                for cdiff in cfg.get("color_diff", [0.2, 0.8]):
                    for comp in cfg.get("compositions", ["volumes", "mixed", "surfaces"]):
                        groups.append(
                            LadderSpec(
                                n_primitives=int(n),
                                overlap_ratio=float(overlap),
                                composition=str(comp),
                                alpha=float(alpha),
                                color_diff=float(cdiff),
                                beta=float(cfg.get("beta", 0.12)),
                            )
                        )
    gap_sweep = cfg.get("gap_sweep", {}) or {}
    if gap_sweep.get("enabled", False):
        for n in gap_sweep.get("n_primitives", [2, 8]):
            for gap in gap_sweep.get("gap_sigmas", [1, 2, 3, 4, 6]):
                groups.append(
                    LadderSpec(
                        n_primitives=int(n),
                        overlap_ratio=0.0,
                        composition=str(gap_sweep.get("composition", "mixed")),
                        alpha=float(gap_sweep.get("alpha", 0.5)),
                        color_diff=float(gap_sweep.get("color_diff", 0.6)),
                        beta=float(cfg.get("beta", 0.12)),
                        gap_sigma=float(gap),
                        heterogeneous_beta=bool(gap_sweep.get("heterogeneous_beta", True)),
                    )
                )
    if args.limit:
        groups = groups[: args.limit]

    started = time.time()
    with_gradient = bool(cfg.get("gradient", True))
    for gi, spec in enumerate(groups):
        for s in range(seeds):
            seed = seed_base + s * 7919 + gi * 131
            records.append(run_single(spec, seed, render_cfg, with_gradient))
        if gi % 10 == 0:
            run.log(
                f"group {gi + 1}/{len(groups)} n={spec.n_primitives} comp={spec.composition} "
                f"overlap={spec.overlap_ratio} alpha={spec.alpha} cdiff={spec.color_diff} "
                f"({time.time() - started:.0f}s)"
            )

    parquet_path = write_table(records, RAW / "phase1_records.parquet")
    write_table(records, RAW / "phase1_records.csv")
    df = pd.read_parquet(parquet_path)

    summary_rows = []
    for keys, sub in df.groupby(["n_primitives", "composition", "overlap_ratio_target"]):
        for mode in ("fast", "adaptive"):
            values = sub[f"{mode}_color_l2"].to_numpy(dtype=float)
            mean, lo, hi = bootstrap_ci(values, seed=7)
            summary_rows.append(
                {
                    "n_primitives": keys[0],
                    "composition": keys[1],
                    "overlap_ratio_target": keys[2],
                    "renderer": mode,
                    "n": int(values.size),
                    "color_l2_mean": mean,
                    "color_l2_std": float(np.std(values)),
                    "color_l2_ci95_lo": lo,
                    "color_l2_ci95_hi": hi,
                    "transmittance_mean": float(np.mean(sub[f"{mode}_transmittance"])),
                    "depth_mean": float(np.mean(sub[f"{mode}_depth"])),
                }
            )
    write_table(summary_rows, TABLES / "phase1_summary.csv")

    risk = df["risk_score"].to_numpy(dtype=float)
    err = df["fast_color_l2"].to_numpy(dtype=float)
    cert = certificate_report(risk, err, seed=11)
    nontrivial = err > 1e-6
    cert_nontrivial = certificate_report(risk[nontrivial], err[nontrivial], seed=12)
    ratio = risk / np.maximum(err, 1e-8)

    # bins on the *measured* overlap (the target ratio and the measured ratio
    # disagree when the gap sweep or heterogeneous widths are in play)
    df["overlap_bin"] = pd.cut(
        df["overlap_ratio_measured"].clip(0.0, 1.0),
        bins=[-0.001, 0.10, 0.35, 0.70, 0.95, 1.001],
        labels=["0-0.1", "0.1-0.35", "0.35-0.7", "0.7-0.95", "0.95-1.0"],
    )
    measured_bins = []
    for key, sub in df.groupby("overlap_bin", observed=True):
        measured_bins.append(
            {
                "overlap_bin": str(key),
                "n": int(len(sub)),
                "fast_color_l2_mean": float(sub["fast_color_l2"].mean()),
                "adaptive_color_l2_mean": float(sub["adaptive_color_l2"].mean()),
                "fast_depth_mean": float(sub["fast_depth"].mean()),
                "adaptive_depth_mean": float(sub["adaptive_depth"].mean()),
                "fast_transmittance_mean": float(sub["fast_transmittance"].mean()),
                "adaptive_transmittance_mean": float(sub["adaptive_transmittance"].mean()),
                "expensive_ray_fraction": float(sub["adaptive_expensive"].mean()),
                "certificate_coverage": float(
                    np.mean(sub["risk_score"] >= sub["fast_color_l2"] - 1e-6)
                ),
                "spearman_risk_error": spearman(
                    sub["risk_score"].to_numpy(), sub["fast_color_l2"].to_numpy()
                ),
            }
        )
    write_table(measured_bins, TABLES / "phase1_measured_overlap_bins.csv")

    by_overlap = []
    for key, sub in df.groupby("overlap_ratio_target"):
        by_overlap.append(
            {
                "overlap_ratio_target": float(key),
                "n": int(len(sub)),
                "fast_color_l2_mean": float(sub["fast_color_l2"].mean()),
                "adaptive_color_l2_mean": float(sub["adaptive_color_l2"].mean()),
                "fast_transmittance_mean": float(sub["fast_transmittance"].mean()),
                "adaptive_transmittance_mean": float(sub["adaptive_transmittance"].mean()),
                "fast_depth_mean": float(sub["fast_depth"].mean()),
                "adaptive_depth_mean": float(sub["adaptive_depth"].mean()),
                "expensive_ray_fraction": float(sub["adaptive_expensive"].mean()),
                "spearman_risk_error": spearman(
                    sub["risk_score"].to_numpy(), sub["fast_color_l2"].to_numpy()
                ),
                "adaptive_improvement_l2": float(
                    1.0 - sub["adaptive_color_l2"].mean() / max(sub["fast_color_l2"].mean(), 1e-12)
                ),
            }
        )
    write_table(by_overlap, TABLES / "phase1_overlap_bins.csv")

    by_comp = []
    for key, sub in df.groupby("composition"):
        by_comp.append(
            {
                "composition": key,
                "n": int(len(sub)),
                "fast_color_l2_mean": float(sub["fast_color_l2"].mean()),
                "adaptive_color_l2_mean": float(sub["adaptive_color_l2"].mean()),
                "fast_depth_mean": float(sub["fast_depth"].mean()),
                "adaptive_depth_mean": float(sub["adaptive_depth"].mean()),
                "fast_transmittance_mean": float(sub["fast_transmittance"].mean()),
                "adaptive_transmittance_mean": float(sub["adaptive_transmittance"].mean()),
                "grad_cos_fast_oracle_mean": float(sub["grad_cos_fast_oracle"].mean()),
                "grad_cos_adaptive_oracle_mean": float(sub["grad_cos_adaptive_oracle"].mean()),
                "expensive_ray_fraction": float(sub["adaptive_expensive"].mean()),
            }
        )
    write_table(by_comp, TABLES / "phase1_composition.csv")

    by_n = []
    for key, sub in df.groupby("n_primitives"):
        by_n.append(
            {
                "n_primitives": int(key),
                "n": int(len(sub)),
                "fast_color_l2_mean": float(sub["fast_color_l2"].mean()),
                "adaptive_color_l2_mean": float(sub["adaptive_color_l2"].mean()),
                "spearman_risk_error": spearman(
                    sub["risk_score"].to_numpy(), sub["fast_color_l2"].to_numpy()
                ),
                "overshoot_fraction": float(np.mean(ratio < 1.0)),
                "expensive_ray_fraction": float(sub["adaptive_expensive"].mean()),
            }
        )
    write_table(by_n, TABLES / "phase1_n_primitives.csv")

    make_figures(records)

    summary = {
        "n_records": len(records),
        "n_groups": len(groups),
        "seeds_per_group": seeds,
        "render_config": render_cfg.as_dict(),
        "certificate": cert.to_dict(),
        "certificate_nontrivial": cert_nontrivial.to_dict(),
        "zero_overlap_depth_error": float(
            df[(df["overlap_ratio_measured"] < 1e-9)]["fast_depth"].mean()
        ),
        "fast_color_l2_mean": float(df["fast_color_l2"].mean()),
        "adaptive_color_l2_mean": float(df["adaptive_color_l2"].mean()),
        "fast_transmittance_mean": float(df["fast_transmittance"].mean()),
        "adaptive_transmittance_mean": float(df["adaptive_transmittance"].mean()),
        "fast_depth_mean": float(df["fast_depth"].mean()),
        "adaptive_depth_mean": float(df["adaptive_depth"].mean()),
        "expensive_ray_fraction": float(df["adaptive_expensive"].mean()),
        "grad_cos_fast_oracle_mean": float(df["grad_cos_fast_oracle"].mean()),
        "grad_cos_adaptive_oracle_mean": float(df["grad_cos_adaptive_oracle"].mean()),
        "oracle_samples_mean": float(df["oracle_samples"].mean()),
        "adaptive_improvement_l2_overall": float(
            1.0 - df["adaptive_color_l2"].mean() / max(df["fast_color_l2"].mean(), 1e-12)
        ),
    }
    save_json(RAW.parent / "logs" / "phase1_summary.json", summary)
    run.finish(summary)
    run.log(f"phase 1 done in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
