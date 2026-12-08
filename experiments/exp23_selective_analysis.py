"""Cross-phase aggregation for the v0.3 selective-exact-training report.

Collects Phase 16-22 headline numbers into
``results/tables/selective_headline_numbers.json`` and draws the cross-regime
figure (oracle PSNR vs exact evaluations per method).
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from .common import RAW, TABLES, RunContext, plt, save_figure, save_json


def _parquet(name: str) -> pd.DataFrame | None:
    path = RAW / name
    return pd.read_parquet(path) if path.exists() else None


def _csv(name: str) -> pd.DataFrame | None:
    path = TABLES / name
    return pd.read_csv(path) if path.exists() else None


def _toprisk_vs_random(df: pd.DataFrame, level: str | None = None) -> dict[str, Any]:
    """Compare TopRisk10 vs Random10 (paired seeds) inside one regime table."""
    if df is None or "method" not in df.columns:
        return {}
    out: dict[str, Any] = {}
    groups = [("all", df)] if level is None else [(level, df[df["level"] == level])]
    for label, sub in groups:
        for top, rnd in (("TopRisk10", "Random10"), ("TopRisk5", "Random5"), ("TopRisk20", "Random20")):
            if top not in set(sub["method"]) or rnd not in set(sub["method"]):
                continue
            a = sub[sub["method"] == top].sort_values("seed")["eval_oracle_psnr"].to_numpy()
            b = sub[sub["method"] == rnd].sort_values("seed")["eval_oracle_psnr"].to_numpy()
            n = min(len(a), len(b))
            if n == 0:
                continue
            out[f"{label}_{top}_minus_{rnd}_psnr"] = float(np.mean(a[:n]) - np.mean(b[:n]))
            out[f"{label}_{top}_n"] = int(n)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=False)
    args = parser.parse_args(argv)
    run = RunContext("phase23", {"experiment": "phase23"}, run_id="phase23", seed=0)
    logs = RAW.parent / "logs"
    data: dict[str, Any] = {}

    # ---- Phase 16 -------------------------------------------------------- #
    p16 = _parquet("phase16_records.parquet")
    s16 = _csv("phase16_summary.csv")
    if p16 is not None:
        data["phase16"] = {
            "n_rows": int(len(p16)),
            "toprisk_vs_random": _toprisk_vs_random(p16),
            "methods": sorted(p16["method"].unique()),
            "summary": s16.to_dict(orient="records") if s16 is not None else [],
            "per_level_psnr": {
                level: {m: float(g["eval_oracle_psnr"].mean()) for m, g in sub.groupby("method")}
                for level, sub in p16.groupby("level")
            },
            "per_level_exact_evals": {
                level: {m: float(g["ledger_total_exact_evals"].mean()) for m, g in sub.groupby("method")}
                for level, sub in p16.groupby("level")
            },
            "per_level_wall": {
                level: {m: float(g["wall_seconds"].mean()) for m, g in sub.groupby("method")}
                for level, sub in p16.groupby("level")
            },
        }

    # ---- Phase 17 -------------------------------------------------------- #
    p17 = _parquet("phase17_records.parquet")
    s17 = _csv("phase17_scale_summary.csv")
    if p17 is not None:
        data["phase17"] = {
            "n_rows": int(len(p17)),
            "cells": (json.loads((logs / "phase17_summary.json").read_text())["cells"]
                      if (logs / "phase17_summary.json").exists() else []),
            "reduction_reason": (json.loads((logs / "phase17_summary.json").read_text()).get("reduction_reason")
                                 if (logs / "phase17_summary.json").exists() else ""),
            "toprisk_vs_random": _toprisk_vs_random(p17),
            "summary": s17.to_dict(orient="records") if s17 is not None else [],
            "by_cell": {
                f"{int(k[0])}p/{k[1]}/{int(k[2])}it/{k[3]}": {
                    m: {
                        "psnr": float(g["eval_oracle_psnr"].mean()),
                        "exact": float(g["ledger_total_exact_evals"].mean()),
                        "wall": float(g["wall_seconds"].mean()),
                        "iters": float(g["iterations_run"].mean()),
                    }
                    for m, g in sub.groupby("method")
                }
                for k, sub in p17.groupby(["n_primitives", "resolution", "iterations_planned", "level"])
            },
        }

    # ---- Phase 18 -------------------------------------------------------- #
    p18 = _parquet("phase18_records.parquet")
    if p18 is not None:
        data["phase18"] = {
            "n_rows": int(len(p18)),
            "summary": (_csv("phase18_refresh_summary.csv").to_dict(orient="records")
                        if _csv("phase18_refresh_summary.csv") is not None else []),
            "by_schedule": {
                f"{int(k[0])}it/{k[1]}": {
                    "psnr": float(g["eval_oracle_psnr"].mean()),
                    "risk_seconds": float(g["ledger_risk_seconds"].mean()),
                    "exact_seconds": float(g["ledger_exact_seconds"].mean()),
                    "total": float(g["wall_seconds"].mean()),
                    "refreshes": float(g["ledger_refreshes"].mean()),
                }
                for k, g in p18.groupby(["iterations_target", "schedule"])
            },
        }

    # ---- Phase 19 -------------------------------------------------------- #
    p19 = _parquet("phase19_records.parquet")
    if p19 is not None:
        data["phase19"] = {
            "n_rows": int(len(p19)),
            "toprisk_vs_random": _toprisk_vs_random(p19),
            "summary": (_csv("phase19_equal_sample_summary.csv").to_dict(orient="records")
                        if _csv("phase19_equal_sample_summary.csv") is not None else []),
            "by_method": {
                f"{k[0]}/{k[1]}": {
                    "psnr": float(g["eval_oracle_psnr"].mean()),
                    "iters": float(g["iterations_run"].mean()),
                    "exact_evals": float(g["ledger_total_exact_evals"].mean()),
                    "wall": float(g["wall_seconds"].mean()),
                }
                for k, g in p19.groupby(["level", "method"])
            },
        }

    # ---- Phase 20 -------------------------------------------------------- #
    p20 = _parquet("phase20_records.parquet")
    if p20 is not None:
        data["phase20"] = {
            "n_rows": int(len(p20)),
            "summary": (_csv("phase20_wallclock_summary.csv").to_dict(orient="records")
                        if _csv("phase20_wallclock_summary.csv") is not None else []),
            "by_method": {
                f"{k[0]}/{k[1]}": {
                    "psnr": float(g["eval_oracle_psnr"].mean()),
                    "iters": float(g["iterations_run"].mean()),
                    "exact_evals": float(g["ledger_total_exact_evals"].mean()),
                    "wall": float(g["wall_seconds"].mean()),
                }
                for k, g in p20.groupby(["level", "method"])
            },
        }

    # ---- Phase 21 -------------------------------------------------------- #
    p21 = _parquet("phase21_records.parquet")
    if p21 is not None:
        data["phase21"] = {
            "n_rows": int(len(p21)),
            "summary": (_csv("phase21_gradient_alignment.csv").to_dict(orient="records")
                        if _csv("phase21_gradient_alignment.csv") is not None else []),
            "by_state": {
                f"{k[0]}/warm{int(k[1])}": {
                    "cos_fast": float(g["grad_fast_cosine"].mean()),
                    "cos_toprisk": float(g["grad_toprisk_cosine"].mean()),
                    "cos_random": float(g["grad_random_cosine"].mean()),
                    "rel_fast": float(g["grad_fast_rel_error"].mean()),
                    "rel_toprisk": float(g["grad_toprisk_rel_error"].mean()),
                    "rel_random": float(g["grad_random_rel_error"].mean()),
                    "high_low_cos": float(g["high_low_gradient_cosine"].mean()),
                    "risk_error_spearman": float(g["risk_error_spearman"].mean()),
                }
                for k, g in p21.groupby(["level", "warm_iterations"])
            },
        }

    # ---- Phase 22 -------------------------------------------------------- #
    if (logs / "phase22_summary.json").exists():
        data["phase22"] = json.loads((logs / "phase22_summary.json").read_text())

    save_json(TABLES / "selective_headline_numbers.json", data)
    cross_regime_figure(p16, p19, p20)
    run.finish({"keys": sorted(data)})
    print("headline v0.3 written to results/tables/selective_headline_numbers.json")
    return 0


def cross_regime_figure(p16: pd.DataFrame | None, p19: pd.DataFrame | None, p20: pd.DataFrame | None) -> None:
    if p16 is None or p16.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    # (1) equal iteration: PSNR vs exact evals
    for level, marker in (("medium", "o"), ("high", "^")):
        sub = p16[p16["level"] == level]
        for method, g in sub.groupby("method"):
            axes[0].scatter(g["ledger_total_exact_evals"].mean(), g["eval_oracle_psnr"].mean(),
                            marker=marker, s=40)
            axes[0].annotate(method, (g["ledger_total_exact_evals"].mean(), g["eval_oracle_psnr"].mean()),
                             fontsize=5, xytext=(3, 3), textcoords="offset points")
    axes[0].set_xlabel("exact ray evaluations (20 iterations)")
    axes[0].set_ylabel("oracle-evaluated PSNR (dB)")
    axes[0].set_title("Phase 16: quality vs exact-eval cost", fontsize=9)
    axes[0].set_xscale("symlog")
    # (2) equal exact-sample
    if p19 is not None and not p19.empty:
        methods = sorted(p19["method"].unique())
        psnr = [p19[p19["method"] == m]["eval_oracle_psnr"].mean() for m in methods]
        ex = [p19[p19["method"] == m]["ledger_total_exact_evals"].mean() for m in methods]
        axes[1].barh(methods, psnr, color="tab:blue")
        for i, (m, e) in enumerate(zip(methods, ex)):
            axes[1].text(psnr[i], i, f"  {e:.0f} evals", va="center", fontsize=6)
        axes[1].set_xlabel("oracle PSNR (dB)")
        axes[1].set_title("Phase 19: equal exact-sample", fontsize=9)
    # (3) equal wall-clock
    if p20 is not None and not p20.empty:
        methods = sorted(p20["method"].unique())
        psnr = [p20[p20["method"] == m]["eval_oracle_psnr"].mean() for m in methods]
        iters = [p20[p20["method"] == m]["iterations_run"].mean() for m in methods]
        axes[2].barh(methods, psnr, color="tab:green")
        for i, (m, it) in enumerate(zip(methods, iters)):
            axes[2].text(psnr[i], i, f"  {it:.0f} it", va="center", fontsize=6)
        axes[2].set_xlabel("oracle PSNR (dB)")
        axes[2].set_title("Phase 20: equal wall-clock (8 s)", fontsize=9)
    for ax in axes[1:]:
        ax.tick_params(labelsize=6)
    save_figure(fig, "v03_cross_regime_summary.png")


if __name__ == "__main__":
    raise SystemExit(main())
