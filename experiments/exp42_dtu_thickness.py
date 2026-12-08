"""Phase 42 - DTU thickness and geometry analysis (read-only Phase 40 consumer).

Reads ``results/dtu/runs/<cell_id>/cell.json`` (plus the optional
``primitive_thickness.npy`` / ``thickness_trace.npz`` artefacts written by the
patched Phase 40) and produces the thickness / geometry analysis described in
manual section 8.42:

* per-scan thickness distribution (aggregate features, true histogram when the
  per-primitive vector exists)
* train-view count vs thickness distribution, grouped by method
* the fixed surface / shell / volume region classification (rule in the config
  and echoed into the JSON)
* thickness vs depth residual correlation (Pearson / Spearman + n + caveats)
* type-switch (``exchange_flips``) accounting per scan / method / views
* ContinuousThickness vs FixedSurface geometry-appearance Pareto front

This script never trains, never evaluates a model and never writes into the
Phase 40 run directories.  When the runs directory does not hold enough full
cells it prints an explicit "insufficient data" report, writes placeholder
tables / figures and exits 0 (a known-answer selftest still runs).

Usage
-----
    python -m experiments.exp42_dtu_thickness --config configs/exp42.yaml
    python -m experiments.exp42_dtu_thickness --config configs/exp42.yaml \\
        --runs-dir C:/path/to/copied/dtu/runs
"""

from __future__ import annotations

import argparse
import math
import textwrap
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .common import LOGS, TABLES, plt, save_json
from .continuous_common import RunContext, load_config, write_frame

from eggs_proto import dtu_thickness as dt

EXPERIMENT = "phase42"

TABLE_SUMMARY = "dtu_thickness_summary.csv"
TABLE_VIEWS = "dtu_thickness_views.csv"
TABLE_PARETO = "dtu_pareto.csv"
FIGURE_HISTOGRAMS = "thickness_histograms.png"
FIGURE_VIEWS = "thickness_vs_views.png"
FIGURE_PARETO = "geometry_appearance_pareto.png"
JSON_FULL = "phase42_thickness.json"
JSON_SUMMARY = "phase42_summary.json"

METHOD_ORDER = ("FixedSurface", "FixedVolume", "HardTypeExchange", "ContinuousThickness")
VIEW_MARKERS = ("o", "s", "^", "D", "v", "P")
_STATUS_COLUMN = "analysis_status"


# --------------------------------------------------------------------------- #
# output plumbing
# --------------------------------------------------------------------------- #
def output_paths(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical output roots, or a prefixed root for verification runs.

    Canonical (``output_root`` empty) writes exactly the required paths
    ``results/dtu/{tables,figures,logs}``, ``results/tables/dtu`` and
    ``results/logs``.  A non-empty ``output_root`` is only meant for synthetic
    verification runs so they can never overwrite the real Phase 42 products.
    """
    root = str(cfg.get("output_root", "") or "").strip()
    base = (dt.PROJECT_ROOT / root) if root else (dt.PROJECT_ROOT / "results")
    return {
        "base": base,
        "canonical": not bool(root),
        "dtu_tables": base / "dtu" / "tables",
        "dtu_figures": base / "dtu" / "figures",
        "dtu_logs": base / "dtu" / "logs",
        "tables_dtu": base / "tables" / "dtu",
        "logs": base / "logs",
    }


def _mkdirs(paths: Mapping[str, Any]) -> None:
    for key in ("dtu_tables", "dtu_figures", "dtu_logs", "tables_dtu", "logs"):
        Path(paths[key]).mkdir(parents=True, exist_ok=True)


def write_csv(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"wrote {path}", flush=True)
    return path


def mirror_table(frame: pd.DataFrame, name: str, paths: Mapping[str, Any]) -> Path | None:
    """Write the ``results/tables/dtu`` copy (via ``write_frame`` when canonical)."""
    if paths["canonical"]:
        (TABLES / "dtu").mkdir(parents=True, exist_ok=True)
        write_frame(frame, "tables", f"dtu/{name}")
        return TABLES / "dtu" / name
    return write_csv(frame, Path(paths["tables_dtu"]) / name)


def _layout(status: str) -> str | None:
    """Constrained layout is fine for OK figures; a banner needs manual margins."""
    return "constrained" if status == "ok" else None


def _banner(figure: plt.Figure, status: str, message: str) -> None:
    """Bottom warning strip; reserves space so it never collides with tick labels."""
    if status == "ok" or not message:
        return
    wrapped = "\n".join(textwrap.wrap(message, 104))
    n_lines = max(1, len(wrapped.splitlines()))
    figure.set_layout_engine("none")
    figure.subplots_adjust(left=0.11, right=0.985, top=0.86,
                           bottom=0.14 + 0.055 * n_lines)
    figure.text(0.5, 0.01, wrapped, ha="center", va="bottom", fontsize=7,
                color="#b00000")


def _note_box(ax, text: str) -> None:
    ax.text(0.01, 0.01, text, transform=ax.transAxes, fontsize=7, va="bottom",
            ha="left", bbox={"facecolor": "#fff6cc", "alpha": 0.9,
                             "edgecolor": "#999999"})


def _method_colors(methods: Sequence[str]) -> dict[str, Any]:
    ordered = [m for m in METHOD_ORDER if m in set(methods)]
    ordered += [m for m in sorted(set(methods)) if m not in ordered]
    palette = plt.cm.tab10(np.linspace(0.0, 1.0, max(len(ordered), 1)))
    return {method: palette[i] for i, method in enumerate(ordered)}


def save_png(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)
    print(f"wrote {path}", flush=True)
    return path


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def figure_thickness_histograms(frame: pd.DataFrame, arrays: Mapping[str, np.ndarray],
                                rule: Mapping[str, Any], *, bins: int, max_scans: int,
                                status: str, banner: str, path: Path) -> Path:
    """One panel per scan: true per-primitive histogram when available."""
    scans = sorted(int(s) for s in frame["scan"].unique()) if "scan" in frame.columns \
        and not frame.empty else []
    scans = scans[:max_scans]
    if not scans:
        fig, ax = plt.subplots(figsize=(7.0, 4.0), layout=_layout(status))
        ax.axis("off")
        ax.text(0.5, 0.5, "no usable Phase 40 cell in this runs directory\n"
                "thickness histograms cannot be drawn", ha="center", va="center",
                fontsize=10)
        ax.set_title("Phase 42 - thickness histograms (empty)")
        _banner(fig, status, banner)
        return save_png(fig, path)

    ncols = 1 if len(scans) == 1 else 2
    nrows = int(math.ceil(len(scans) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 3.4 * nrows),
                             layout=_layout(status), squeeze=False)
    colors = _method_colors(frame["method"].unique())
    floor_ref = float(rule["floor_ref"])
    cap_ref = float(rule["cap_ref"])
    for index, scan in enumerate(scans):
        ax = axes[index // ncols][index % ncols]
        sub = frame[frame["scan"] == scan]
        array_cells = [str(c) for c in sub["cell_id"] if str(c) in arrays]
        if array_cells:
            lo = min(floor_ref, min(float(np.min(arrays[c])) for c in array_cells))
            hi = max(cap_ref, max(float(np.max(arrays[c])) for c in array_cells))
            edges = np.exp(np.linspace(np.log(max(lo, 1e-12)), np.log(hi), bins + 1))
            for method in sorted(sub["method"].unique()):
                pooled = [arrays[str(c)] for _, c in
                          sub[sub["method"] == method]["cell_id"].items()
                          if str(c) in arrays]
                if not pooled:
                    continue
                values = np.concatenate([np.asarray(v, dtype=np.float64) for v in pooled])
                ax.hist(values, bins=edges, histtype="step", linewidth=1.3,
                        color=colors.get(method, "gray"),
                        label=f"{method} (n={values.size})")
            ax.set_xscale("log")
            ax.set_xlabel("per-primitive thickness h (log scale)")
            ax.set_ylabel("count")
            ax.set_title(f"scan {scan}: per-primitive histogram "
                         f"({len(array_cells)}/{len(sub)} cells with arrays)")
            ax.legend(fontsize=6.5)
            ax.grid(alpha=0.3)
        else:
            methods = sorted(sub["method"].unique())
            positions = np.arange(len(methods))
            medians = []
            lower = []
            upper = []
            labels = []
            for method in methods:
                rows = sub[sub["method"] == method]
                median = pd.to_numeric(rows["h_median"], errors="coerce")
                log_std = pd.to_numeric(rows["h_log_std"], errors="coerce")
                medians.append(float(median.median()))
                ls = float(log_std.median()) if log_std.notna().any() else 0.0
                lower.append(medians[-1] * math.exp(-ls))
                upper.append(medians[-1] * math.exp(ls))
                labels.append(f"{method}\nfloor {float(rows['h_floor_fraction'].mean()):.2f}"
                              f"/cap {float(rows['h_cap_fraction'].mean()):.2f}")
            errors = np.vstack([
                np.asarray(medians) - np.asarray(lower),
                np.asarray(upper) - np.asarray(medians),
            ])
            ax.errorbar(positions, medians, yerr=np.abs(errors), fmt="o", capsize=4,
                        color="#333333")
            for i, method in enumerate(methods):
                ax.scatter([positions[i]], [medians[i]], s=48,
                           color=colors.get(method, "gray"), zorder=3)
            ax.set_yscale("log")
            ax.set_xticks(positions)
            ax.set_xticklabels(labels, fontsize=6.5)
            ax.axhline(floor_ref, color="#1f77b4", linestyle="--", linewidth=1.0,
                       label=f"floor_ref {floor_ref:g} (H_SURFACE)")
            ax.axhline(cap_ref, color="#d62728", linestyle="--", linewidth=1.0,
                       label=f"cap_ref {cap_ref:g} (H_VOLUME)")
            ax.set_ylabel("h_median (log scale)")
            ax.set_title(f"scan {scan}: aggregate-only "
                         f"(per-primitive array NOT stored)")
            ax.legend(fontsize=6.5)
            ax.grid(alpha=0.3)
            _note_box(ax, "no true histogram: Phase 40 saved 5 scalars only;\n"
                           "bars are h_median with an exp(+/-h_log_std) band")
    for index in range(len(scans), nrows * ncols):
        axes[index // ncols][index % ncols].axis("off")
    fig.suptitle("Phase 42 - thickness distribution per scan")
    _banner(fig, status, banner)
    return save_png(fig, path)


def figure_thickness_vs_views(frame: pd.DataFrame, rule: Mapping[str, Any], *,
                              status: str, banner: str, path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8), layout=_layout(status))
    if frame.empty:
        for ax in axes:
            ax.axis("off")
        axes[0].text(0.5, 0.5, "no usable cell: nothing to compare", ha="center",
                     va="center", fontsize=10)
        fig.suptitle("Phase 42 - thickness vs train-view count (empty)")
        _banner(fig, status, banner)
        return save_png(fig, path)
    colors = _method_colors(frame["method"].unique())
    views = sorted(int(v) for v in frame["views"].unique())
    specs = [("h_median", "h_median (log scale)", True),
             ("h_cap_fraction", "h_cap_fraction", False),
             ("h_log_std", "h_log_std", False)]
    for ax, (metric, label, logy) in zip(axes, specs):
        for method in sorted(frame["method"].unique()):
            xs, ys, errs = [], [], []
            for views_count in views:
                rows = frame[(frame["method"] == method)
                             & (frame["views"] == views_count)]
                values = pd.to_numeric(rows[metric], errors="coerce").dropna().to_numpy()
                if values.size == 0:
                    continue
                xs.append(views_count)
                ys.append(float(values.mean()))
                errs.append(float(values.std(ddof=1)) if values.size > 1 else 0.0)
            if xs:
                ax.errorbar(xs, ys, yerr=errs, marker="o", capsize=3, linewidth=1.2,
                            color=colors.get(method, "gray"), label=method)
        ax.set_xlabel("train views")
        ax.set_ylabel(label)
        ax.set_xticks(views)
        if logy:
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.set_title(f"{metric} vs views")
    axes[0].legend(fontsize=7)
    axes[0].axhline(rule["floor_ref"], color="#1f77b4", linestyle=":", linewidth=1.0)
    axes[0].axhline(rule["cap_ref"], color="#d62728", linestyle=":", linewidth=1.0)
    fig.suptitle("Phase 42 - thickness distribution vs train-view count (mean +/- std "
                 "over seeds/cells)")
    _banner(fig, status, banner)
    return save_png(fig, path)


def figure_pareto(pareto: pd.DataFrame, frame: pd.DataFrame, *,
                  chamfer_columns: Sequence[str], status: str, banner: str,
                  path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), layout=_layout(status))
    chamfer_col = next((c for c in chamfer_columns if c in frame.columns
                        and pd.to_numeric(frame[c], errors="coerce").notna().any()), None)
    panels = [(axes[0], "depth_mae_mm_test", "depth MAE (mm, test, lower is better)")]
    if chamfer_col is not None:
        panels.append((axes[1], chamfer_col, "Chamfer (mm, Phase 41 table)"))
    else:
        panels.append((axes[1], None, "Chamfer unavailable (Phase 41 table not found)"))

    if pareto.empty or frame.empty:
        for ax in axes:
            ax.axis("off")
        axes[0].text(0.5, 0.5, "no usable cell: no Pareto front", ha="center",
                     va="center", fontsize=10)
        fig.suptitle("Phase 42 - geometry/appearance Pareto (empty)")
        _banner(fig, status, banner)
        return save_png(fig, path)

    colors = _method_colors(frame["method"].unique())
    views = sorted(int(v) for v in frame["views"].unique())
    markers = {v: VIEW_MARKERS[i % len(VIEW_MARKERS)] for i, v in enumerate(views)}
    for ax, metric, label in panels:
        if metric is None:
            ax.axis("off")
            ax.text(0.5, 0.55, label, ha="center", va="center", fontsize=9)
            ax.text(0.5, 0.42,
                    "the geometry axis falls back to depth MAE (left panel);\n"
                    "run Phase 41 to attach real Chamfer values",
                    ha="center", va="center", fontsize=8)
            continue
        sub = pareto[pareto["geometry_metric"] == metric]
        for method in sorted(frame["method"].unique()):
            rows = frame[frame["method"] == method]
            ax.scatter(pd.to_numeric(rows["psnr_test_masked"], errors="coerce"),
                       pd.to_numeric(rows[metric], errors="coerce"),
                       s=40, color=colors.get(method, "gray"), alpha=0.75,
                       label=method, zorder=2)
        for views_count in views:
            rows = frame[frame["views"] == views_count]
            ax.scatter(pd.to_numeric(rows["psnr_test_masked"], errors="coerce"),
                       pd.to_numeric(rows[metric], errors="coerce"),
                       s=40, facecolors="none", edgecolors="#555555",
                       marker=markers[views_count], linewidths=1.0,
                       label=f"{views_count} views", zorder=1)
            front = sub[(sub["views"] == views_count) & (sub["is_pareto"])]
            if len(front) >= 2:
                ordered = front.sort_values("appearance_value")
                ax.plot(ordered["appearance_value"], ordered["geometry_value"],
                        linestyle="-", linewidth=1.4,
                        color=colors.get(str(ordered["method"].iloc[0]), "#333333"),
                        alpha=0.9, zorder=3)
            if len(front) >= 1:
                ax.scatter(front["appearance_value"], front["geometry_value"],
                           s=110, marker=markers[views_count], facecolors="none",
                           edgecolors="#000000", linewidths=1.6, zorder=4)
        ax.set_xlabel("test PSNR (dB, masked; higher is better)")
        ax.set_ylabel(label)
        ax.set_title(f"appearance vs {metric}")
        ax.grid(alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, fontsize=6.5, loc="best")
    fig.suptitle("Phase 42 - geometry/appearance Pareto "
                 "(hollow black markers = Pareto front)")
    _banner(fig, status, banner)
    return save_png(fig, path)


# --------------------------------------------------------------------------- #
# JSON blocks
# --------------------------------------------------------------------------- #
def per_scan_block(frame: pd.DataFrame, rule: Mapping[str, Any]) -> list[dict[str, Any]]:
    if frame.empty or "scan" not in frame.columns:
        return []
    out: list[dict[str, Any]] = []
    for scan, sub in frame.groupby("scan", sort=True):
        entry: dict[str, Any] = {
            "scan": int(scan),
            "n_cells": int(len(sub)),
            "views": sorted(int(v) for v in sub["views"].unique()),
            "methods": sorted(str(m) for m in sub["method"].unique()),
            "thickness_sources": {str(k): int(v) for k, v in
                                  sub["thickness_source"].value_counts().items()},
            "region_labels": {str(k): int(v) for k, v in
                              sub["region_label"].value_counts().items()},
        }
        for metric in dt.THICKNESS_FEATURES + ("depth_mae_mm_test", "psnr_test_masked",
                                               "thickness_log_position"):
            values = pd.to_numeric(sub[metric], errors="coerce").dropna().to_numpy() \
                if metric in sub.columns else np.zeros(0)
            entry[f"{metric}_mean"] = float(values.mean()) if values.size else float("nan")
            entry[f"{metric}_std"] = (float(values.std(ddof=1)) if values.size > 1
                                      else 0.0)
        capacity = math.log(rule["cap_ref"]) - math.log(rule["floor_ref"])
        entry["thickness_log_span_decades"] = float(capacity / math.log(10.0))
        out.append(entry)
    return out


def thickness_source_block(frame: pd.DataFrame, arrays: Mapping[str, np.ndarray],
                           inventory: Mapping[str, Any]) -> dict[str, Any]:
    counts = {str(k): int(v) for k, v in frame["thickness_source"].value_counts().items()} \
        if not frame.empty else {}
    return {
        "counts": counts,
        "n_cells_with_primitive_array": len(arrays),
        "n_cells_with_trace": int(pd.to_numeric(
            frame.get("thickness_trace_n_points", pd.Series(dtype=float)),
            errors="coerce").fillna(0).gt(0).sum()) if not frame.empty else 0,
        "phase40_mode_tags_in_runs_dir": inventory.get("mode_tags", {}),
        "definition": (
            "primitive_array = primitive_thickness.npy present (patched Phase 40); "
            "aggregate_only = only the 5 thickness_final scalars in cell.json; "
            "unavailable = no thickness block"
        ),
    }


def ply_check_block(frame: pd.DataFrame) -> dict[str, Any]:
    """Prove whether per-point thickness is recoverable from prediction.ply."""
    checked: list[dict[str, Any]] = []
    for _, row in frame.head(5).iterrows():
        cell_dir = str(row.get("_cell_dir", "") or "")
        if not cell_dir:
            continue
        ply = Path(cell_dir) / "prediction.ply"
        if not ply.exists():
            checked.append({"cell_id": str(row["cell_id"]), "exists": False})
            continue
        header = dt.read_ply_header(ply)
        checked.append({
            "cell_id": str(row["cell_id"]),
            "exists": True,
            "format": header["format"],
            "vertex_count": header["vertex_count"],
            "properties": header["properties"],
            "thickness_like_properties": header["thickness_like_properties"],
            "recoverable": dt.ply_thickness_recoverable(header),
        })
    any_recoverable = any(item.get("recoverable") for item in checked)
    return {
        "checked_cells": checked,
        "any_ply_carries_thickness": bool(any_recoverable),
        "conclusion": ("per-point thickness is recoverable from the PLY" if any_recoverable
                       else ("per-primitive thickness is NOT recoverable: the PLY holds "
                             "x/y/z/nx/ny/nz only, and the surface-proxy extraction "
                             "voxel-dedupes the lattice offsets so no primitive index "
                             "survives")),
    }


def limitations_block(arrays: Mapping[str, np.ndarray], chamfer_info: Mapping[str, Any],
                      inventory: Mapping[str, Any]) -> list[str]:
    notes: list[str] = []
    n_without = int(inventory.get("n_accepted", 0)) - len(arrays)
    if n_without > 0:
        notes.append(
            f"{n_without} analysed cell(s) store only the 5 aggregate thickness scalars: "
            "the per-primitive histogram cannot be reconstructed (limitation: the Phase 40 "
            "product does not contain the primitive thickness vector; the PLY has no "
            "thickness attribute). Distribution statements for those cells rely on "
            "h_median / h_log_std / h_floor_fraction / h_cap_fraction.")
    notes.append(
        "the training trajectory of thickness is only available when "
        "thickness_trace.npz exists (patched Phase 40); older cells expose "
        "loss.curve_every_10 only, which is not a thickness series.")
    if chamfer_info and not chamfer_info.get("used"):
        notes.append(
            "no real Chamfer merged from the Phase 41 geometry table, so the "
            "geometry axis of the Pareto analysis uses the Phase 40 cell-level "
            "depth MAE (depth_mae_mm_test): "
            f"{chamfer_info.get('reason', '')}")
    notes.append(
        "depth residual is a cell-level mean over the test split; per-view depth "
        "errors from eval_per_view are used where present, but only one "
        "thickness vector exists per cell, so the view-level correlation reuses "
        "the cell-level thickness features.")
    notes.append(
        "cells are read-only inputs: no Phase 40 cell was re-run, re-evaluated or "
        "modified by Phase 42.")
    return notes


# --------------------------------------------------------------------------- #
# analysis driver
# --------------------------------------------------------------------------- #
def run_analysis(cfg: Mapping[str, Any], ctx: RunContext, runs_dir: Path,
                 *, force_selftest: bool | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    paths = output_paths(cfg)
    _mkdirs(paths)
    rule = dt.region_rule(cfg.get("regions"))
    pareto_cfg = {**dt.DEFAULT_PARETO, **dict(cfg.get("pareto", {}))}
    bins = int(dict(cfg.get("figures", {})).get("histogram_bins", 40))
    max_scans = int(dict(cfg.get("figures", {})).get("max_scans_per_figure", 6))
    min_cells = int(cfg.get("min_cells_for_analysis", 6))
    expected_tags = [str(v) for v in cfg.get("expected_mode_tags", [dt.MODE_FULL])]
    include_smoke = bool(cfg.get("include_smoke", False))

    inventory = dt.scan_runs_dir(runs_dir, expected_mode_tags=expected_tags,
                                include_smoke=include_smoke)
    cells, inventory, records = dt.load_runs(
        runs_dir, rule, inventory=inventory, expected_mode_tags=expected_tags,
        include_smoke=include_smoke, bins=bins,
        scans=cfg.get("include_scans") or None)
    chamfer_table = cfg.get("phase41_geometry_table")
    chamfer_path = dt.resolve_dir(chamfer_table) if chamfer_table else None
    # Chamfer is a real, non-synthetic metric: never merge it into a prefixed run
    chamfer_info: dict[str, Any] = {"table": str(chamfer_path) if chamfer_path else None,
                                    "used": False, "n_matched": 0, "reason": ""}
    chamfer_col = str(pareto_cfg.get("chamfer_metric", "chamfer_mean_mm"))
    if paths["canonical"] and chamfer_path is not None:
        cells, chamfer_info = dt.merge_chamfer(cells, chamfer_path, chamfer_col)
    else:
        chamfer_info["reason"] = ("verification output root: real Chamfer values are not "
                                  "merged into synthetic tables" if not paths["canonical"]
                                  else "no phase41_geometry_table configured")
        if chamfer_col not in cells.columns:
            cells[chamfer_col] = float("nan")

    n_full = int(inventory.get("n_full", 0))
    n_smoke = int(inventory.get("mode_tags", {}).get(dt.MODE_SMOKE, 0))
    status = "ok" if n_full >= min_cells else "insufficient_data"
    reason = ""
    if status != "ok":
        reason = (f"full Phase 40 cells in {runs_dir}: {n_full} "
                  f"(min_cells_for_analysis={min_cells}); "
                  f"smoke cells excluded: {n_smoke}; "
                  f"cell dirs seen: {inventory.get('n_cell_dirs', 0)}")
    arrays = dt.load_primitive_arrays(cells)
    summary = dt.summary_frame(cells, analysis_status=status)
    views = dt.views_frame(cells, analysis_status=status)
    exchange = dt.exchange_frame(cells, analysis_status=status)
    pareto_metrics = [str(m) for m in pareto_cfg.get("geometry_metrics",
                                                     ["depth_mae_mm_test"])]
    if chamfer_info.get("used") and chamfer_col not in pareto_metrics:
        pareto_metrics = list(pareto_metrics) + [chamfer_col]
    pareto = dt.pareto_frame(cells, metrics=pareto_metrics,
                             appearance_metric=str(pareto_cfg.get("appearance_metric",
                                                                   "psnr_test_masked")),
                             group_by=[str(c) for c in pareto_cfg.get("group_by", ["views"])],
                             min_group_size=int(pareto_cfg.get("min_group_size", 2)),
                             analysis_status=status)

    pairs = [tuple(p) for p in dict(cfg.get("correlation", {})).get("pairs", [])]
    min_n = int(dict(cfg.get("correlation", {})).get("min_n", 8))
    correlations = dt.correlation_block(
        cells, pairs, min_n=min_n,
        group_cols=[str(c) for c in dict(cfg.get("correlation", {})).get(
            "group_by", ["method"])])
    view_frame = dt.view_level_rows(records, cells)
    view_correlations: list[dict[str, Any]] = []
    if not view_frame.empty:
        view_correlations = dt.correlation_block(
            view_frame, [("h_median", "depth_mae_mm"), ("h_cap_fraction", "depth_mae_mm")],
            min_n=min_n, group_cols=["method", "views"])

    # ---- tables -----------------------------------------------------------
    table_paths: dict[str, str] = {}
    table_paths[TABLE_SUMMARY] = str(write_csv(
        summary, Path(paths["dtu_tables"]) / TABLE_SUMMARY))
    mirror_table(summary, TABLE_SUMMARY, paths)
    table_paths[TABLE_VIEWS] = str(write_csv(
        views, Path(paths["dtu_tables"]) / TABLE_VIEWS))
    mirror_table(views, TABLE_VIEWS, paths)
    table_paths[TABLE_PARETO] = str(write_csv(
        pareto, Path(paths["dtu_tables"]) / TABLE_PARETO))
    mirror_table(pareto, TABLE_PARETO, paths)

    # ---- figures ----------------------------------------------------------
    banner = (f"INSUFFICIENT DATA FOR PHASE 42: {reason} - placeholder / partial figure, "
              f"do NOT quote as a Phase 42 result" if status != "ok" else "")
    figure_paths = {
        FIGURE_HISTOGRAMS: str(Path(paths["dtu_figures"]) / FIGURE_HISTOGRAMS),
        FIGURE_VIEWS: str(Path(paths["dtu_figures"]) / FIGURE_VIEWS),
        FIGURE_PARETO: str(Path(paths["dtu_figures"]) / FIGURE_PARETO),
    }
    figure_thickness_histograms(summary, arrays, rule, bins=bins, max_scans=max_scans,
                               status=status, banner=banner,
                               path=Path(figure_paths[FIGURE_HISTOGRAMS]))
    figure_thickness_vs_views(summary, rule, status=status, banner=banner,
                              path=Path(figure_paths[FIGURE_VIEWS]))
    figure_pareto(pareto, summary, chamfer_columns=(chamfer_col,),
                  status=status, banner=banner,
                  path=Path(figure_paths[FIGURE_PARETO]))

    # ---- selftest ---------------------------------------------------------
    selftest_cfg = bool(cfg.get("selftest_when_insufficient", True))
    do_selftest = (status != "ok" and selftest_cfg) if force_selftest is None \
        else bool(force_selftest)
    selftest = dt.selftest(min_n=min_n) if do_selftest else None
    if selftest is not None:
        ctx.log(f"phase42 selftest: passed={selftest['passed']} "
                f"records={selftest['n_records']}")

    payload: dict[str, Any] = {
        "experiment": EXPERIMENT,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config_path": str(cfg.get("_config_path", "configs/exp42.yaml")),
        "status": status,
        "data_sufficiency": {
            "status": status,
            "n_full_cells": n_full,
            "n_smoke_cells": n_smoke,
            "n_analysed_cells": int(len(cells)),
            "min_cells_for_analysis": min_cells,
            "reason": reason,
            "note": ("Running the real Phase 42 analysis needs the Phase 40 server products "
                     "copied into runs_dir (180 cells: 5 scans x 3 view counts x 4 methods "
                     "x 3 seeds); the local runs directory currently holds only the pilot "
                     "cells." if status != "ok" else
                     "enough full cells: the analysis below is a Phase 42 result"),
        },
        "runs_dir": str(runs_dir),
        "runs_dir_exists": bool(inventory.get("runs_dir_exists", False)),
        "inventory": {k: v for k, v in inventory.items() if k != "cells"},
        "region_rule": rule,
        "thickness_sources": thickness_source_block(cells, arrays, inventory),
        "ply_check": ply_check_block(cells),
        "per_scan": per_scan_block(cells, rule),
        "views_method": views.to_dict("records") if not views.empty else [],
        "correlations": correlations,
        "view_level_correlations": view_correlations,
        "view_level_n_rows": int(len(view_frame)),
        "exchange_flips": {
            "note": ("only HardTypeExchange runs the type-switch rule (discrete thickness "
                     "mode); every other method reports exchange_flips == 0 by construction"),
            "total": int(cells["exchange_flips"].sum()) if not cells.empty else 0,
            "rows": exchange.to_dict("records") if not exchange.empty else [],
        },
        "pareto": {
            "appearance_metric": str(pareto_cfg.get("appearance_metric")),
            "geometry_metrics": pareto_metrics,
            "group_by": [str(c) for c in pareto_cfg.get("group_by", ["views"])],
            "chamfer_source": chamfer_info,
            "summary": dt.pareto_summary(pareto),
        },
        "limitations": limitations_block(arrays, chamfer_info, inventory),
        "tables": table_paths,
        "table_mirrors": {name: str(Path(paths["tables_dtu"]) / name)
                          for name in (TABLE_SUMMARY, TABLE_VIEWS, TABLE_PARETO)},
        "figures": figure_paths,
        "output_root": str(paths["base"]),
        "canonical_paths": bool(paths["canonical"]),
        "selftest": selftest,
        "n_primitives_histogram_cells": int(len(arrays)),
    }
    payload["elapsed_seconds"] = float(time.perf_counter() - started)

    full_json = Path(paths["dtu_logs"]) / JSON_FULL
    save_json(full_json, payload)
    summary_json = Path(paths["logs"]) / JSON_SUMMARY
    save_json(summary_json, {
        "experiment": EXPERIMENT,
        "generated_at": payload["generated_at"],
        "status": status,
        "runs_dir": str(runs_dir),
        "data_sufficiency": payload["data_sufficiency"],
        "headline": {
            "n_cells": int(len(cells)),
            "per_scan": {str(e["scan"]): {"n_cells": e["n_cells"],
                                          "h_median_mean": e["h_median_mean"],
                                          "h_cap_fraction_mean": e["h_cap_fraction_mean"],
                                          "region_labels": e["region_labels"]}
                         for e in payload["per_scan"]},
            "views_method": [
                {k: row.get(k) for k in ("views", "method", "n_cells",
                                         "h_median_mean", "h_cap_fraction_mean",
                                         "region_label", "exchange_flips_sum")}
                for row in payload["views_method"]],
            "exchange_flips_total": payload["exchange_flips"]["total"],
            "pareto": payload["pareto"]["summary"],
            "correlations_status": [
                {k: row.get(k) for k in ("scope", "method", "pair", "n", "status",
                                         "pearson_r", "spearman_r")}
                for row in payload["correlations"]],
        },
        "tables": payload["tables"],
        "figures": payload["figures"],
        "table_mirrors": payload["table_mirrors"],
        "thickness_full_json": str(full_json),
        "thickness_sources": payload["thickness_sources"]["counts"],
        "ply_check_conclusion": payload["ply_check"]["conclusion"],
        "limitations": payload["limitations"],
        "selftest_passed": (None if selftest is None else bool(selftest["passed"])),
        "selftest": selftest,
    })

    ctx.log(f"phase42 status={status} cells={len(cells)} "
            f"arrays={len(arrays)} pareto_rows={len(pareto)} "
            f"tables={len(table_paths)} figures={len(figure_paths)}")
    print(f"phase42 status={status} n_cells={len(cells)} n_full={n_full} "
          f"n_smoke={n_smoke} arrays={len(arrays)}", flush=True)
    if status != "ok":
        print("PHASE 42: INSUFFICIENT DATA FOR PHASE 42 - " + reason, flush=True)
        print("PHASE 42: wrote placeholder tables / figures and the selftest report; "
              "exit 0 (nothing to analyse until the Phase 40 server products are copied "
              "into the runs directory).", flush=True)
    # store the run summary last (RunContext convention)
    ctx.finish({
        "status": status,
        "data_sufficiency": payload["data_sufficiency"],
        "tables": payload["tables"],
        "figures": payload["figures"],
        "thickness_json": str(full_json),
        "summary_json": str(summary_json),
        "selftest_passed": None if selftest is None else bool(selftest["passed"]),
    })
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 42 DTU thickness and geometry analysis (read-only)")
    parser.add_argument("--config", default="configs/exp42.yaml")
    parser.add_argument("--runs-dir", default=None,
                       help="override config runs_dir (read-only input)")
    parser.add_argument("--output-root", default=None,
                       help="prefix for output paths (verification runs only; a non-empty "
                            "value is never a Phase 42 result)")
    parser.add_argument("--selftest", dest="selftest", action="store_true",
                       help="force the known-answer selftest")
    parser.add_argument("--no-selftest", dest="selftest", action="store_false",
                       help="skip the known-answer selftest")
    parser.set_defaults(selftest=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.runs_dir:
        cfg["runs_dir"] = str(args.runs_dir)
    if args.output_root:
        cfg["output_root"] = str(args.output_root)
    ctx = RunContext(EXPERIMENT, cfg, run_id="phase42_dtu_thickness")
    ctx.save_config()
    paths = output_paths(cfg)
    if not paths["canonical"]:
        print(f"phase42: NON-CANONICAL OUTPUT ROOT {paths['base']} - verification run, "
              f"these numbers must not be quoted as Phase 42 results", flush=True)
    runs_dir = dt.resolve_dir(cfg.get("runs_dir", "results/dtu/runs"))
    ctx.log(f"phase42: read-only analysis of {runs_dir}")
    payload = run_analysis(cfg, ctx, runs_dir, force_selftest=args.selftest)
    print(f"phase42: status={payload['status']} "
          f"summary={Path(paths['logs']) / JSON_SUMMARY}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

