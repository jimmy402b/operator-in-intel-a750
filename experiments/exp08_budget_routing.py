"""Phase 8 - fixed-budget routing.

For each scene and each policy/budget pair we record the full quality picture
(RGB MSE/PSNR, both depth conventions, alpha error, normal error), the realised
exact-ray fraction, quadrature samples, wall-clock, and the routing precision /
recall against the rays that actually carry error.

Policies:
  ``GlobalTopRisk``       top-k risk over the whole batch (proposed)
  ``PerImageTopRisk``     top-k per image (quota-fair variant)
  ``RandomBudget``        same count, random rays (budget-matched control)
  ``UniformDepthBudget``  rays spread uniformly over the depth range (control)
  ``GlobalThreshold``     the v0.1 threshold router (no count control)
  ``OracleErrorTopRisk``  top-k by the *measured* error (upper bound on any signal)

Outputs
-------
``results/raw/phase8_records.parquet``
``results/tables/phase8_policy_summary.csv`` / ``phase8_by_class_10pct.csv`` /
``phase8_group_routing.csv`` / ``phase8_precision_recall.csv``
``results/figures/phase8_budget_pareto.png`` / ``phase8_top_vs_random.png``
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    FIGURES,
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

from eggs_proto.budget_policy import budgets_from_config, make_policy, selection_stats, target_count
from eggs_proto.budget_renderer import BudgetedRenderer, render_group
from eggs_proto.camera import Camera
from eggs_proto.factor_scenes import FACTOR_CLASSES, factor_scene_2d
from eggs_proto.metrics import alpha_error, normal_angular_error, psnr, rgb_mse
from eggs_proto.render_core import RayBatch, build_active_set, compute_ray_risk, render_rays
from eggs_proto.scene_gen import PHASE2_CLASSES, phase2_scene
from eggs_proto.types import Scene

SCENE_KINDS = {
    **{cls: "factor" for cls in FACTOR_CLASSES},
    **{cls: "phase2" for cls in PHASE2_CLASSES},
}


def build_scene(cls: str, seed: int, res: tuple[int, int], distance: float, fov: float) -> Scene:
    camera = Camera(
        position=np.zeros(3),
        target=np.array([0.0, 0.0, distance]),
        width=res[1],
        height=res[0],
        fov_deg=fov,
        near=0.05,
        far=50.0,
    )
    if SCENE_KINDS.get(cls) == "factor":
        return factor_scene_2d(cls, seed, camera)
    return phase2_scene(cls, seed, camera)


def merge_with_mask(fast: dict[str, np.ndarray], oracle: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """Pixel-space merge: oracle values where ``mask`` is true, fast elsewhere."""
    merged = {key: fast[key].copy() for key in fast if isinstance(fast[key], np.ndarray)}
    for key in ("color", "depth", "depth_center", "normal", "transmittance"):
        if key not in merged or key not in oracle:
            continue
        value = merged[key]
        value[mask] = oracle[key][mask]
        merged[key] = value
    merged["depth_emission"] = np.full_like(fast["depth"], np.nan)
    if "depth_emission" in oracle:
        merged["depth_emission"][mask] = oracle["depth_emission"][mask]
    return merged


def evaluate(merged: dict[str, np.ndarray], oracle: dict[str, np.ndarray], mask_rays: np.ndarray, res: tuple[int, int]) -> dict[str, float]:
    covered = (1.0 - oracle["transmittance"]) >= 0.05
    dmask = covered & np.isfinite(oracle["depth"])
    nmask = np.linalg.norm(oracle["normal"], axis=-1) > 1e-8
    exp_flat = mask_rays.reshape(-1)
    rows = {
        "rgb_mse": rgb_mse(merged["color"], oracle["color"]),
        "psnr": psnr(merged["color"], oracle["color"]),
        "alpha_error": alpha_error(merged["transmittance"], oracle["transmittance"]),
        "normal_error": normal_angular_error(merged["normal"], oracle["normal"], nmask),
        "depth_center_mae": float(
            np.mean(np.abs(merged["depth_center"][dmask] - oracle["depth_center"][dmask]))
        )
        if dmask.any()
        else float("nan"),
    }
    em_mask = dmask & exp_flat
    rows["depth_emission_mae"] = (
        float(np.mean(np.abs(merged["depth_emission"][em_mask] - oracle["depth"][em_mask])))
        if em_mask.any()
        else float("nan")
    )
    rows["n_emission_rays"] = int(em_mask.sum())
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--instances", type=int, default=0)
    parser.add_argument("--no-timing", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    render_cfg = build_render_config(cfg)
    run = RunContext("phase8", cfg, run_id="phase8", seed=int(cfg.get("seed_base", 8000)))
    run.save_config()
    run.log(f"phase 8 start: {render_cfg.as_dict()}")

    classes = list(cfg.get("classes", list(SCENE_KINDS)))
    n_instances = int(args.instances or cfg.get("instances_per_class", 20))
    budgets = budgets_from_config(cfg)
    policy_names = list(cfg.get("policies", ["GlobalTopRisk", "PerImageTopRisk", "RandomBudget", "UniformDepthBudget", "GlobalThreshold"]))
    risk_threshold = float(cfg.get("risk_threshold", 0.02))
    positive_pct = float(cfg.get("positive_percentile", 90.0))
    seed_base = int(cfg.get("seed_base", 8000))
    res = tuple(cfg.get("resolution", [32, 32]))
    distance = float(cfg.get("camera_distance", 2.0))
    fov = float(cfg.get("fov_deg", 40.0))

    records: list[dict[str, Any]] = []
    timings: list[dict[str, Any]] = []
    precision_rows: list[dict[str, Any]] = []
    started = time.time()

    for ci, cls in enumerate(classes):
        n_timing = int(cfg.get("timing_instances", 2)) if not args.no_timing else 0
        for inst in range(n_instances):
            seed = seed_base + ci * 10_000 + inst * 131
            scene = build_scene(cls, seed, res, distance, fov)
            batch = RayBatch.from_rays(scene.rays, render_cfg)
            oracle_out = render_rays(scene, batch, "oracle", render_cfg)
            fast_out = render_rays(scene, batch, "fast", render_cfg)
            risk_info = compute_ray_risk(scene, batch, render_cfg)

            # ray-space buffers (evaluation works per ray)
            fast_rays = {"color": fast_out.color.numpy(), "depth": fast_out.depth.numpy(),
                         "depth_center": fast_out.depth_center.numpy(), "normal": fast_out.normal.numpy(),
                         "transmittance": fast_out.transmittance.numpy()}
            oracle_rays = {"color": oracle_out.color.numpy(), "depth": oracle_out.depth.numpy(),
                           "depth_center": oracle_out.depth_center.numpy(), "normal": oracle_out.normal.numpy(),
                           "transmittance": oracle_out.transmittance.numpy(),
                           "depth_emission": oracle_out.depth.numpy()}
            true_error = np.linalg.norm(fast_rays["color"] - oracle_rays["color"], axis=1)
            positive_threshold = float(np.percentile(true_error, positive_pct))
            positives = true_error >= positive_threshold
            risk = risk_info["risk"]

            # ---- policies x budgets ------------------------------------- #
            for policy_name in policy_names:
                # GlobalThreshold has no count control: one run per scene is enough
                budgets_to_run = [budgets[0]] if policy_name == "GlobalThreshold" else budgets
                for budget in budgets_to_run:
                    policy = make_policy(policy_name, budget, seed=seed, risk_threshold=risk_threshold)
                    mask = policy.select_exact_rays(
                        risk, np.ones(risk.size, dtype=bool), budget_fraction=budget,
                        rng=np.random.default_rng(seed), depth=fast_rays["depth_center"],
                    )
                    merged = merge_with_mask(fast_rays, oracle_rays, mask)
                    metrics = evaluate(merged, oracle_rays, mask, res)
                    stats = selection_stats(mask, positives)
                    record = {
                        "class": cls,
                        "seed": seed,
                        "instance": inst,
                        "policy": policy_name,
                        "budget_requested": budget,
                        "budget_controlled": policy.is_budget_controlled,
                        "exact_rays": int(mask.sum()),
                        "exact_fraction": float(mask.mean()),
                        "n_rays": int(mask.size),
                        "n_samples": int(oracle_out.n_samples.numpy()[mask].sum()),
                        "risk_mean": float(np.mean(risk)),
                        "risk_error_spearman": None,
                        "throughput_rays_per_second": float("nan"),
                        "scene_seconds": float("nan"),
                        **metrics,
                        **{f"sel_{k}": v for k, v in stats.items()},
                    }
                    records.append(record)
                # oracle-error upper bound (one per budget)
                for budget in budgets:
                    policy = make_policy("OracleErrorTopRisk", budget, seed=seed)
                    mask = policy.select_exact_rays(risk, np.ones(risk.size, dtype=bool),
                                                    budget_fraction=budget, error=true_error)
                    merged = merge_with_mask(fast_rays, oracle_rays, mask)
                    metrics = evaluate(merged, oracle_rays, mask, res)
                    records.append({
                        "class": cls, "seed": seed, "instance": inst, "policy": "OracleErrorTopRisk",
                        "budget_requested": budget, "budget_controlled": True,
                        "exact_rays": int(mask.sum()), "exact_fraction": float(mask.mean()),
                        "n_rays": int(mask.size), "n_samples": int(oracle_out.n_samples.numpy()[mask].sum()),
                        "risk_mean": float(np.mean(risk)), "risk_error_spearman": None,
                        "throughput_rays_per_second": float("nan"), "scene_seconds": float("nan"),
                        **metrics,
                        **{f"sel_{k}": v for k, v in selection_stats(mask, positives).items()},
                    })

            precision_rows.append({
                "class": cls, "seed": seed,
                "n_rays": int(risk.size),
                "positive_threshold": positive_threshold,
                "positive_rays": int(positives.sum()),
                "risk_error_spearman": float(
                    pd.Series(risk).corr(pd.Series(true_error), method="spearman")
                ),
                "fast_mse": rgb_mse(fast_rays["color"], oracle_rays["color"]),
                "error_true_positive_fraction": float(positives.mean()),
            })

            # ---- real wall-clock on a subset ----------------------------- #
            if inst < n_timing:
                for policy_name in policy_names:
                    for budget in ([budgets[0]] if policy_name == "GlobalThreshold" else budgets):
                        policy = make_policy(policy_name, budget, seed=seed, risk_threshold=risk_threshold)
                        renderer = BudgetedRenderer(render_cfg, policy, measure_timings=True)
                        t0 = time.perf_counter()
                        result = renderer.render_batch(scene, batch)
                        elapsed = time.perf_counter() - t0
                        timings.append({
                            "class": cls, "seed": seed, "policy": policy_name,
                            "budget_requested": budget,
                            "exact_fraction": result.exact_fraction,
                            "n_samples": int(result.n_samples.sum().item()),
                            "scene_seconds": elapsed,
                            "rays_per_second": float(batch.n_rays / max(elapsed, 1e-9)),
                            **{f"t_{k}": v for k, v in result.timings.items()},
                        })
        run.log(f"{cls}: {n_instances} instances done ({time.time() - started:.0f}s)")

    # ---- group routing (PerImageTopRisk vs GlobalTopRisk) ---------------- #
    group_rows: list[dict[str, Any]] = []
    group_cfg = cfg.get("group", {})
    if group_cfg.get("enabled", False):
        per_group = int(group_cfg.get("images_per_group", 4))
        group_budgets = [float(b) for b in group_cfg.get("budgets", [0.05, 0.1, 0.2])]
        group_policies = list(group_cfg.get("policies", ["GlobalTopRisk", "PerImageTopRisk"]))
        # heterogeneous group: one very-high-risk image + (per_group-1) images with
        # smaller but non-zero error, so per-image quotas actually matter
        high_risk_cls = "near_depth_cluster"
        low_risk_cls = "volume_volume_overlap"
        for gi in range(int(cfg.get("instances_per_class", 20))):
            scenes = [build_scene(high_risk_cls, seed_base + 90_000 + gi * 131, res, distance, fov)]
            scenes += [build_scene(low_risk_cls, seed_base + 91_000 + gi * 131 + k, res, distance, fov)
                       for k in range(per_group - 1)]
            oracle = [render_rays(sc, RayBatch.from_rays(sc.rays, render_cfg), "oracle", render_cfg) for sc in scenes]
            for policy_name in group_policies:
                for budget in group_budgets:
                    policy = make_policy(policy_name, budget, seed=seed_base + gi)
                    results, meta = render_group(scenes, render_cfg, policy, budget_fraction=budget, seed=seed_base + gi)
                    per_image = []
                    for res_i, scene, ora in zip(results, scenes, oracle):
                        mse = float(np.mean((res_i.color.numpy() - ora.color.numpy()) ** 2))
                        per_image.append({
                            "mse": mse,
                            "exact_fraction": res_i.exact_fraction,
                            "class": scene.metadata.get("class", scene.name),
                        })
                    group_rows.append({
                        "group": gi,
                        "policy": policy_name,
                        "budget_requested": budget,
                        "exact_fraction": meta["exact_fraction"],
                        "mean_mse": float(np.mean([r["mse"] for r in per_image])),
                        "max_image_mse": float(np.max([r["mse"] for r in per_image])),
                        "min_image_exact": float(np.min([r["exact_fraction"] for r in per_image])),
                        "max_image_exact": float(np.max([r["exact_fraction"] for r in per_image])),
                        "high_risk_image_exact": per_image[0]["exact_fraction"],
                        "high_risk_image_mse": per_image[0]["mse"],
                        "low_risk_images_mse": float(np.mean([r["mse"] for r in per_image[1:]])),
                    })

    # ---- persist --------------------------------------------------------- #
    write_table(records, RAW / "phase8_records.parquet")
    df = pd.read_parquet(RAW / "phase8_records.parquet")
    if timings:
        write_table(timings, RAW / "phase8_timing_records.parquet")
        timing_df = pd.DataFrame(timings)
        df["scene_seconds"] = df.apply(
            lambda row: _lookup_timing(timing_df, row["class"], row["seed"], row["policy"], row["budget_requested"]),
            axis=1,
        )
        df["throughput_rays_per_second"] = df["n_rays"] / df["scene_seconds"].clip(lower=1e-9)
        write_table(df, RAW / "phase8_records.parquet")
    write_table(precision_rows, RAW / "phase8_precision_records.parquet")

    # ---- summary tables --------------------------------------------------- #
    rows_policy: list[dict[str, Any]] = []
    grouped = df.groupby(["policy", "budget_requested"])
    for (policy_name, budget), sub in grouped:
        rows_policy.append({
            "policy": policy_name,
            "budget_requested": float(budget),
            "budget_actual": float(sub["exact_fraction"].mean()),
            "budget_error_pp": float(100 * (sub["exact_fraction"].mean() - budget)),
            "n_records": int(len(sub)),
            "rgb_mse_mean": float(sub["rgb_mse"].mean()),
            "rgb_mse_median": float(sub["rgb_mse"].median()),
            "fast_mse_reference": float("nan"),
            "psnr_mean": float(sub["psnr"].mean()),
            "depth_center_mae_mean": float(sub["depth_center_mae"].mean()),
            "depth_emission_mae_mean": float(sub["depth_emission_mae"].mean()),
            "alpha_error_mean": float(sub["alpha_error"].mean()),
            "normal_error_mean": float(sub["normal_error"].mean()),
            "precision_mean": float(sub["sel_precision"].mean()),
            "recall_mean": float(sub["sel_recall"].mean()),
            "n_samples_mean": float(sub["n_samples"].mean()),
            "scene_seconds_mean": float(sub["scene_seconds"].mean()),
            "throughput_rays_per_second_mean": float(sub["throughput_rays_per_second"].mean()),
        })
    # fast reference (budget 0, GlobalTopRisk == plain fast)
    fast_ref = df[(df["policy"] == "GlobalTopRisk") & (df["budget_requested"] == 0.0)]["rgb_mse"].mean()
    for row in rows_policy:
        row["mse_reduction_vs_fast"] = float(fast_ref / max(row["rgb_mse_mean"], 1e-30))
    write_table(rows_policy, TABLES / "phase8_policy_summary.csv")

    by_class_rows = []
    for cls, sub in df[df["budget_requested"] == 0.1].groupby("class"):
        # fast reference must come from the zero-budget rows, not from the 10%
        # rows (otherwise every ratio is trivially 1.0 for the top-risk policy)
        fast_rows = df[(df["class"] == cls) & (df["budget_requested"] == 0.0)
                       & (df["policy"] == "GlobalTopRisk")]
        fast_mse = float(fast_rows["rgb_mse"].mean())
        for policy_name, group in sub.groupby("policy"):
            by_class_rows.append({
                "class": cls,
                "policy": policy_name,
                "budget": 0.1,
                "exact_fraction": float(group["exact_fraction"].mean()),
                "rgb_mse": float(group["rgb_mse"].mean()),
                "mse_reduction_vs_fast": float(fast_mse / max(group["rgb_mse"].mean(), 1e-30)),
                "depth_center_mae": float(group["depth_center_mae"].mean()),
                "psnr": float(group["psnr"].mean()),
            })
    write_table(by_class_rows, TABLES / "phase8_by_class_10pct.csv")

    if group_rows:
        write_table(group_rows, TABLES / "phase8_group_routing.csv")
    write_table(precision_rows, TABLES / "phase8_precision_recall.csv")

    make_figures(df, group_rows)
    summary = {
        "n_records": len(records),
        "classes": classes,
        "budgets": budgets,
        "policies": policy_names,
        "fast_mse_reference": float(fast_ref),
        "policy_summary": rows_policy,
        "group_routing": group_rows,
        "precision_recall": {
            "spearman_risk_error_mean": float(np.nanmean([r["risk_error_spearman"] for r in precision_rows])),
            "positives_fraction_mean": float(np.mean([r["error_true_positive_fraction"] for r in precision_rows])),
        },
        "render_config": render_cfg.as_dict(),
        "elapsed_seconds": time.time() - started,
    }
    save_json(RAW.parent / "logs" / "phase8_summary.json", summary)
    run.finish(summary)
    run.log(f"phase 8 done in {time.time() - started:.1f}s")
    return 0


def _lookup_timing(df: pd.DataFrame, cls: str, seed: int, policy: str, budget: float) -> float:
    sub = df[(df["class"] == cls) & (df["seed"] == seed) & (df["policy"] == policy)
             & np.isclose(df["budget_requested"], budget)]
    return float(sub["scene_seconds"].mean()) if len(sub) else float("nan")


def make_figures(df: pd.DataFrame, group_rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.6))
    colours = {"GlobalTopRisk": "tab:blue", "PerImageTopRisk": "tab:cyan", "RandomBudget": "tab:orange",
               "UniformDepthBudget": "tab:green", "GlobalThreshold": "tab:purple", "OracleErrorTopRisk": "tab:gray"}
    for policy_name, group in df.groupby("policy"):
        curve = group.groupby("budget_requested").agg(
            fraction=("exact_fraction", "mean"), mse=("rgb_mse", "mean")
        ).sort_values("fraction")
        mse = np.clip(curve["mse"].values, 1e-12, None)  # 0 would vanish on a log axis
        ax.plot(curve["fraction"] * 100, mse, marker="o", ms=3,
                color=colours.get(policy_name, "black"),
                label=policy_name, ls="--" if policy_name == "OracleErrorTopRisk" else "-")
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-12)
    ax.set_xlabel("exact-ray budget (%)")
    ax.set_ylabel("mean RGB MSE vs oracle")
    ax.set_title("Phase 8: quality vs realised exact-ray budget")
    ax.legend(fontsize=7)
    save_figure(fig, "phase8_budget_pareto.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    budgets_sel = [0.05, 0.1, 0.2, 0.3]
    width = 0.8 / max(len(budgets_sel), 1)
    for k, policy_name in enumerate(["GlobalTopRisk", "RandomBudget", "UniformDepthBudget", "GlobalThreshold"]):
        values = []
        for budget in budgets_sel:
            sub = df[(df["policy"] == policy_name) & np.isclose(df["budget_requested"], budget)]
            values.append(sub["rgb_mse"].mean())
        axes[0].bar(np.arange(len(budgets_sel)) + (k - 1.5) * width, values, width=width,
                    label=policy_name, color=colours.get(policy_name))
    axes[0].set_xticks(np.arange(len(budgets_sel)))
    axes[0].set_xticklabels([f"{int(b*100)}%" for b in budgets_sel])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("mean RGB MSE")
    axes[0].set_title("Phase 8: top-risk vs controls", fontsize=9)
    axes[0].legend(fontsize=7)
    for k, policy_name in enumerate(["GlobalTopRisk", "RandomBudget"]):
        values = []
        for budget in budgets_sel:
            sub = df[(df["policy"] == policy_name) & np.isclose(df["budget_requested"], budget)]
            values.append(sub["sel_precision"].mean())
        axes[1].bar(np.arange(len(budgets_sel)) + (k - 0.5) * 0.35, values, width=0.35,
                    label=policy_name, color=colours.get(policy_name))
    axes[1].set_xticks(np.arange(len(budgets_sel)))
    axes[1].set_xticklabels([f"{int(b*100)}%" for b in budgets_sel])
    axes[1].set_ylabel("selection precision (top-decile error)")
    axes[1].set_title("Phase 8: routing precision", fontsize=9)
    axes[1].legend(fontsize=7)
    save_figure(fig, "phase8_top_vs_random.png")


if __name__ == "__main__":
    raise SystemExit(main())
