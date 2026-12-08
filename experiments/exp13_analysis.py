"""Phase 13 - cross-phase aggregation for the v0.2 report.

Collects the headline numbers from Phases 7-12 into
``results/tables/headline_numbers_v02.json`` and draws the two cross-phase
figures used by the report (quality vs exact-ray budget, quality vs wall-clock).
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from .common import RAW, TABLES, RunContext, load_config, plt, save_figure, save_json, write_table


def _read(name: str) -> pd.DataFrame | None:
    path = RAW / name
    return pd.read_parquet(path) if path.exists() else None


def _csv(name: str) -> pd.DataFrame | None:
    path = TABLES / name
    return pd.read_csv(path) if path.exists() else None


def headline() -> dict[str, Any]:
    out: dict[str, Any] = {}
    logs = RAW.parent / "logs"

    # ---- Phase 7 -------------------------------------------------------- #
    p7 = logs / "phase7_summary.json"
    if p7.exists():
        q = json.loads(p7.read_text())["questions"]
        t1 = _csv("phase7_by_class_1d.csv")
        t2 = _csv("phase7_by_class_2d.csv")
        out["phase7"] = {
            "questions": q,
            "by_class_1d": t1.to_dict(orient="records") if t1 is not None else [],
            "by_class_2d": t2.to_dict(orient="records") if t2 is not None else [],
        }

    # ---- Phase 8 --------------------------------------------------------- #
    t8 = _csv("phase8_policy_summary.csv")
    if t8 is not None:
        def row(policy: str, budget: float) -> dict[str, Any]:
            sub = t8[(t8["policy"] == policy) & np.isclose(t8["budget_requested"], budget)]
            return sub.iloc[0].to_dict() if len(sub) else {}

        fast_mse = float(row("GlobalTopRisk", 0.0).get("rgb_mse_mean", float("nan")))
        out["phase8"] = {
            "fast_mse": fast_mse,
            "toprisk": {f"{int(b*100)}pct": row("GlobalTopRisk", b) for b in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5)},
            "random": {f"{int(b*100)}pct": row("RandomBudget", b) for b in (0.05, 0.1, 0.2)},
            "uniform": {f"{int(b*100)}pct": row("UniformDepthBudget", b) for b in (0.05, 0.1, 0.2)},
            "threshold": row("GlobalThreshold", 0.0),
            "oracle_error_bound": {f"{int(b*100)}pct": row("OracleErrorTopRisk", b) for b in (0.05, 0.1, 0.2)},
        }
        by_class = _csv("phase8_by_class_10pct.csv")
        out["phase8"]["by_class_10pct"] = by_class.to_dict(orient="records") if by_class is not None else []
        group = _csv("phase8_group_routing.csv")
        if group is not None:
            agg = group.groupby(["policy", "budget_requested"]).agg(
                exact_fraction=("exact_fraction", "mean"),
                mean_mse=("mean_mse", "mean"),
                high_risk_image_exact=("high_risk_image_exact", "mean"),
                min_image_exact=("min_image_exact", "mean"),
                max_image_exact=("max_image_exact", "mean"),
                high_risk_image_mse=("high_risk_image_mse", "mean"),
                low_risk_images_mse=("low_risk_images_mse", "mean"),
            ).reset_index()
            out["phase8"]["group_routing"] = agg.to_dict(orient="records")
        prec = _csv("phase8_precision_recall.csv")
        if prec is not None:
            out["phase8"]["risk_error_spearman"] = float(prec["risk_error_spearman"].mean())

    # ---- Phase 9 ---------------------------------------------------------- #
    r9 = _csv("phase9_renderer_summary.csv")
    if r9 is not None:
        big = r9[r9["n_primitives"] == 500]
        out["phase9_renderer"] = {
            "by_config": r9.to_dict(orient="records"),
            "at_500_primitives_64x64": big[big["resolution"] == "64x64"].to_dict(orient="records"),
        }
    o9 = _csv("phase9_optim_summary.csv")
    if o9 is not None:
        out["phase9_optimization"] = o9.to_dict(orient="records")

    # ---- Phase 10 --------------------------------------------------------- #
    t10 = _csv("phase10_summary.csv")
    if t10 is not None:
        paired = _csv("phase10_paired_vs_fast.csv")
        out["phase10"] = {
            "summary": t10.to_dict(orient="records"),
            "paired": paired.to_dict(orient="records") if paired is not None else [],
        }

    # ---- Phase 11 --------------------------------------------------------- #
    t11 = _csv("phase11_timing.csv")
    if t11 is not None:
        out["phase11"] = t11.to_dict(orient="records")

    # ---- Phase 12 --------------------------------------------------------- #
    p12 = logs / "phase12_summary.json"
    if p12.exists():
        out["phase12"] = json.loads(p12.read_text())

    return out


def cross_phase_figure() -> None:
    t8 = _csv("phase8_policy_summary.csv")
    t11 = _csv("phase11_timing.csv")
    if t8 is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    fast_mse = float(t8[(t8["policy"] == "GlobalTopRisk") & (t8["budget_requested"] == 0.0)]["rgb_mse_mean"].iloc[0])
    for policy, colour in (("GlobalTopRisk", "tab:blue"), ("RandomBudget", "tab:orange"),
                           ("UniformDepthBudget", "tab:green"), ("GlobalThreshold", "tab:purple")):
        sub = t8[t8["policy"] == policy].sort_values("budget_actual")
        axes[0].plot(sub["budget_actual"] * 100, sub["mse_reduction_vs_fast"], marker="o", ms=3,
                     color=colour, label=policy)
    axes[0].axhline(5.0, ls=":", color="k", lw=1)
    axes[0].text(2, 5.4, "5x entry threshold", fontsize=7)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("realised exact-ray fraction (%)")
    axes[0].set_ylabel("RGB MSE reduction vs fast")
    axes[0].set_title("Cross-phase: quality gain vs exact-ray budget", fontsize=9)
    axes[0].legend(fontsize=7)
    if t11 is not None:
        t11 = t11.copy()
        t11["mse_reduction"] = np.nan
        for _, row in t11.iterrows():
            sel = t8[(t8["policy"] == "GlobalTopRisk")
                     & np.isclose(t8["budget_requested"], float(row["exact_fraction_mean"]), atol=0.02)]
            if len(sel) and row["renderer"] == "fast":
                t11.loc[_, "mse_reduction"] = 1.0
            elif len(sel):
                t11.loc[_, "mse_reduction"] = float(sel["mse_reduction_vs_fast"].iloc[0])
        sub = t11.dropna(subset=["mse_reduction"])
        for scene, marker in zip(sub["scene"].unique(), ("o", "s", "^", "D")):
            rows = sub[sub["scene"] == scene].sort_values("total_seconds_mean")
            axes[1].plot(rows["total_seconds_mean"] * 1000, rows["mse_reduction"], marker=marker, ms=4,
                         label=scene)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("wall-clock milliseconds per render (CPU, 32x32)")
    axes[1].set_ylabel("RGB MSE reduction vs fast")
    axes[1].set_title("Cross-phase: quality gain vs CPU wall-clock", fontsize=9)
    axes[1].legend(fontsize=6)
    save_figure(fig, "v02_cross_phase_summary.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=False)
    args = parser.parse_args(argv)
    run = RunContext("phase13", {"experiment": "phase13"}, run_id="phase13", seed=0)
    data = headline()
    save_json(TABLES / "headline_numbers_v02.json", data)
    cross_phase_figure()
    run.finish({"keys": sorted(data.keys())})
    print("headline v0.2 written to results/tables/headline_numbers_v02.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
