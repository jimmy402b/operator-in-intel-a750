"""Cross-phase analysis: headline numbers + the remaining figures.

Reads the raw records produced by exp00..exp05 and writes
``results/tables/headline_numbers.json`` (the numbers quoted in
``reports/preliminary_report.md``) plus two extra figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import RAW, TABLES, load_config, plt, save_figure, save_json, write_table


def _load(name: str) -> pd.DataFrame | None:
    path = RAW / name
    if not path.exists():
        print(f"[skip] {path} missing")
        return None
    return pd.read_parquet(path)


def phase1_headline() -> dict[str, Any]:
    df = _load("phase1_records.parquet")
    if df is None:
        return {}
    out: dict[str, Any] = {}
    bins = pd.cut(
        df["overlap_ratio_measured"].clip(0.0, 1.0),
        bins=[-0.001, 0.10, 0.35, 0.70, 0.95, 1.001],
        labels=["0-0.1", "0.1-0.35", "0.35-0.7", "0.7-0.95", "0.95-1.0"],
    )
    per_bin = {}
    for key, sub in df.groupby(bins, observed=True):
        per_bin[str(key)] = {
            "n": int(len(sub)),
            "fast_color_l2_mean": float(sub["fast_color_l2"].mean()),
            "adaptive_color_l2_mean": float(sub["adaptive_color_l2"].mean()),
            "fast_depth_mean": float(sub["fast_depth"].mean()),
            "adaptive_depth_mean": float(sub["adaptive_depth"].mean()),
            "fast_transmittance_mean": float(sub["fast_transmittance"].mean()),
            "expensive_ray_fraction": float(sub["adaptive_expensive"].mean()),
            "spearman_risk_error": float(
                sub[["risk_score", "fast_color_l2"]].corr(method="spearman").iloc[0, 1]
            ),
        }
    out["per_overlap_bin"] = per_bin
    out["correlations"] = {
        "spearman_risk_vs_fast_error": float(
            df[["risk_score", "fast_color_l2"]].corr(method="spearman").iloc[0, 1]
        ),
        "spearman_risk_vs_depth_error": float(
            df[["risk_score", "fast_depth"]].corr(method="spearman").iloc[0, 1]
        ),
        "spearman_risk_vs_transmittance_error": float(
            df[["risk_score", "fast_transmittance"]].corr(method="spearman").iloc[0, 1]
        ),
    }
    out["gradient_cosines"] = {
        "fast_vs_oracle_overall": float(df["grad_cos_fast_oracle"].mean()),
        "adaptive_vs_oracle_overall": float(df["grad_cos_adaptive_oracle"].mean()),
        "fast_vs_oracle_appearance": float(df["grad_cos_fast_oracle_appearance"].mean()),
        "adaptive_vs_oracle_appearance": float(df["grad_cos_adaptive_oracle_appearance"].mean()),
        "fast_vs_oracle_geometry": float(df["grad_cos_fast_oracle_geometry"].mean()),
        "adaptive_vs_oracle_geometry": float(df["grad_cos_adaptive_oracle_geometry"].mean()),
    }
    out["budget"] = {
        "oracle_samples_per_ray_mean": float(df["oracle_samples"].mean()),
        "adaptive_samples_per_ray_mean": float(df["adaptive_samples"].mean()),
        "expensive_ray_fraction": float(df["adaptive_expensive"].mean()),
    }
    # gap sweep trend
    gap = df[df["is_gap_sweep"]]
    if len(gap):
        by_gap = (
            gap.groupby("gap_sigma")[["fast_color_l2", "adaptive_color_l2", "fast_depth"]]
            .mean()
            .reset_index()
        )
        out["gap_sweep"] = by_gap.round(6).to_dict(orient="records")
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        ax.plot(by_gap["gap_sigma"], by_gap["fast_color_l2"], marker="o", label="fast")
        ax.plot(by_gap["gap_sigma"], by_gap["adaptive_color_l2"], marker="s", label="adaptive")
        ax.set_xlabel("centre depth gap (sigma units)")
        ax.set_ylabel("colour error L2 vs oracle")
        ax.set_yscale("log")
        ax.set_title("Phase 1: error vs depth gap (heterogeneous widths)")
        ax.legend()
        save_figure(fig, "phase1_gap_sweep.png")
    return out


def phase2_headline() -> dict[str, Any]:
    df = _load("phase2_records.parquet")
    if df is None:
        return {}
    out: dict[str, Any] = {}
    by_class = []
    for cls, sub in df.groupby("class"):
        row = {"class": cls, "n_instances": int(sub["seed"].nunique())}
        for mode in ("fast", "adaptive"):
            sm = sub[sub["renderer"] == mode]
            for metric in ("mse", "mse_covered", "psnr_covered", "depth_mae", "normal_error_deg"):
                row[f"{mode}_{metric}_mean"] = float(sm[metric].mean())
        row["adaptive_exp_ratio"] = float(sub["adaptive_expensive_ray_ratio"].mean())
        row["oracle_samples_mean"] = float(sub["oracle_samples_mean"].mean())
        by_class.append(row)
    write_table(by_class, TABLES / "phase2_by_class_mean.csv")
    out["per_class"] = by_class
    out["overall"] = {
        "fast_mse_mean": float(df[df["renderer"] == "fast"]["mse"].mean()),
        "adaptive_mse_mean": float(df[df["renderer"] == "adaptive"]["mse"].mean()),
        "fast_mse_covered_mean": float(df[df["renderer"] == "fast"]["mse_covered"].mean()),
        "adaptive_mse_covered_mean": float(df[df["renderer"] == "adaptive"]["mse_covered"].mean()),
        "fast_depth_mae_mean": float(df[df["renderer"] == "fast"]["depth_mae"].mean()),
        "adaptive_depth_mae_mean": float(df[df["renderer"] == "adaptive"]["depth_mae"].mean()),
        "fast_alpha_error_mean": float(df[df["renderer"] == "fast"]["alpha_error"].mean()),
        "adaptive_alpha_error_mean": float(df[df["renderer"] == "adaptive"]["alpha_error"].mean()),
        "oracle_samples_mean": float(df["oracle_samples_mean"].mean()),
        "adaptive_samples_mean": float(df["adaptive_samples_mean"].mean()),
        "adaptive_expensive_ray_ratio": float(df["adaptive_expensive_ray_ratio"].mean()),
    }
    # figure: paired per-instance MSE fast vs adaptive (covered pixels)
    fast = df[df["renderer"] == "fast"].sort_values(["class", "resolution", "seed"])
    adaptive = df[df["renderer"] == "adaptive"].sort_values(["class", "resolution", "seed"])
    n = min(len(fast), len(adaptive))
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for cls, color in zip(sorted(df["class"].unique()), plt.cm.tab10(np.arange(10))):
        f = fast[fast["class"] == cls]["mse_covered"].to_numpy()[:n]
        a = adaptive[adaptive["class"] == cls]["mse_covered"].to_numpy()[:n]
        ax.scatter(np.maximum(f, 1e-12), np.maximum(a, 1e-12), s=12, alpha=0.6, color=color, label=cls)
    lims = [1e-8, 1e-2]
    ax.plot(lims, lims, "k--", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("fast MSE (covered pixels)")
    ax.set_ylabel("adaptive MSE (covered pixels)")
    ax.set_title("Phase 2: per-instance colour error, fast vs adaptive")
    ax.legend(fontsize=6)
    save_figure(fig, "phase2_paired_mse.png")
    return out


def phase3_headline() -> dict[str, Any]:
    df = _load("phase3_records.parquet")
    if df is None:
        return {}
    out: dict[str, Any] = {}
    per_level = []
    for level, sub in df.groupby("level"):
        row = {"level": level}
        for mode in ("fast", "oracle", "adaptive"):
            sm = sub[sub["renderer"] == mode]
            for metric in ("psnr_oracle_eval", "depth_mae_oracle_eval", "normal_error_deg_oracle_eval", "chamfer_oracle_eval"):
                row[f"{mode}_{metric}_mean"] = float(sm[metric].mean())
                row[f"{mode}_{metric}_std"] = float(sm[metric].std())
        row["diverged_runs"] = int(sub["diverged"].sum()) if "diverged" in sub else 0
        row["adaptive_seconds_mean"] = float(
            sub[sub["renderer"] == "adaptive"]["train_seconds"].mean()
        )
        row["oracle_seconds_mean"] = float(
            sub[sub["renderer"] == "oracle"]["train_seconds"].mean()
        )
        row["fast_seconds_mean"] = float(
            sub[sub["renderer"] == "fast"]["train_seconds"].mean()
        )
        per_level.append(row)
    write_table(per_level, TABLES / "phase3_by_level_mean.csv")
    out["per_level"] = per_level
    paired_path = TABLES / "phase3_paired_tests.csv"
    if paired_path.exists():
        out["paired"] = pd.read_csv(paired_path).round(6).to_dict(orient="records")
    # figure: PSNR distribution per level and renderer
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    levels = sorted(df["level"].unique())
    width = 0.26
    for k, (mode, color) in enumerate((("fast", "tab:red"), ("oracle", "tab:green"), ("adaptive", "tab:blue"))):
        means = [df[(df["level"] == lv) & (df["renderer"] == mode)]["psnr_oracle_eval"].mean() for lv in levels]
        stds = [df[(df["level"] == lv) & (df["renderer"] == mode)]["psnr_oracle_eval"].std() for lv in levels]
        ax.bar(np.arange(len(levels)) + (k - 1) * width, means, width=width, yerr=stds, capsize=3, color=color, label=mode)
    ax.set_xticks(np.arange(len(levels)))
    ax.set_xticklabels(levels)
    ax.set_ylabel("PSNR of optimised scene (oracle-evaluated)")
    ax.set_title("Phase 3: parameter quality by training renderer")
    ax.legend(fontsize=8)
    save_figure(fig, "phase3_psnr_by_level.png")
    return out


def budget_headline() -> dict[str, Any]:
    path = TABLES / "phase5_budget_overall.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return {"overall": df.round(6).to_dict(orient="records")}


def popping_headline() -> dict[str, Any]:
    path = TABLES / "phase3popping_summary.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    out = {"per_class_axis": df.round(6).to_dict(orient="records")}
    merged = df.groupby("renderer")[["popping_ratio_mean", "mse_vs_oracle_mean", "psnr_vs_oracle_mean"]].mean()
    out["overall"] = merged.round(6).to_dict(orient="index")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/tables/headline_numbers.json")
    args = parser.parse_args(argv)

    payload = {
        "phase0": None,
        "phase1": phase1_headline(),
        "phase2": phase2_headline(),
        "popping": popping_headline(),
        "phase3": phase3_headline(),
        "budget": budget_headline(),
    }
    phase0_path = Path("results/logs/phase0_tests.json")
    if phase0_path.exists():
        data = json.loads(phase0_path.read_text(encoding="utf-8"))
        payload["phase0"] = {
            "all_checks_passed": data.get("all_checks_passed"),
            "pytest_passed": (data.get("pytest") or {}).get("passed"),
            "checks": {k: v.get("value") for k, v in data.get("checks", {}).items()},
        }
    out = save_json(Path(args.out), payload)
    print(f"headline numbers written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
