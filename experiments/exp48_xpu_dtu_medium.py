"""Phase 48 - DTU medium grid on the Intel Arc A750 (XPU float32), resumable.

Grid (configurable, see ``configs/exp48.yaml``): scans x view counts {6, 12} x
three methods (FixedSurface / FixedVolume / ContinuousThickness) x three seeds.

Cells are executed **one OS process per cell** (``--worker``), so an XPU runtime
assert / access violation / OOM in one cell cannot take down the grid: the parent
records the exit code and the tail of the cell log, marks the cell ``failed`` and
continues with the rest.  ``done.json`` is written by the worker, the runs
manifest
(``results/xpu/dtu/medium/runs_manifest.json``) is rewritten atomically after every
cell, so a kill/restart loses at most the running cell.

Metric block (identical to Phase 47, all evaluation on the CPU float64 reference
renderer): train loss curve, held-out (test split) PSNR/SSIM masked + unmasked,
depth MAE / AbsRel, Chamfer / precision / recall / F-score @1/2/5 mm (unmasked and
obs-masked), predicted cloud size, peak memory, training seconds + seconds per
iteration, NaN count, ``diverged``, thickness statistics.  Initialisation is the
Phase 38 sparse-init npz only; GT data is evaluation only.

Outputs
-------
``results/xpu/dtu/medium/``:
    runs_manifest.json      incremental manifest (atomic rewrite after every cell)
    medium_runs.csv         one row per completed cell
    medium_summary.json     aggregates + acceptance + deviations + cost model
    medium_summary.md       the same, human readable
    crash_oom_log.json      every OOM / retry / crashed process with its mitigation
    fallback_log.json       every explicit CPU stage (by design: evaluation)
    runs/<cell_id>/
        cell.json, done.json, loss_curve.csv, prediction.ply, render_test_*.png,
        depth_test_*.npy, worker.log

Usage
-----
    python -m experiments.exp48_xpu_dtu_medium --config configs/exp48.yaml --dry-run
    python -m experiments.exp48_xpu_dtu_medium --config configs/exp48.yaml --pending-limit 1
    python -m experiments.exp48_xpu_dtu_medium --config configs/exp48.yaml
    python -m experiments.exp48_xpu_dtu_medium --config configs/exp48.yaml --status
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

import experiments.exp47_xpu_dtu_smoke as smoke
from eggs_proto.dtu_metrics import mean_std_ci
from eggs_proto.io_utils import env_info, load_config, save_json, set_seed
from eggs_proto.xpu_compat import XpuCompat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODE_FULL = "PHASE48_XPU_MEDIUM"
MODE_QUICK = "PHASE48_QUICK_REDUCED"
METHOD_ORDER = ["ContinuousThickness", "FixedSurface", "FixedVolume"]


# --------------------------------------------------------------------------- #
# grid
# --------------------------------------------------------------------------- #
def build_grid(cfg: Mapping[str, Any], *, quick: bool = False) -> list[smoke.Cell]:
    grid = dict(cfg.get("grid", {}))
    scans = [int(v) for v in grid.get("scans", [24, 55, 65])]
    views = [int(v) for v in grid.get("view_counts", [6, 12])]
    methods = [str(v) for v in grid.get("methods", METHOD_ORDER)]
    seeds = [int(v) for v in grid.get("seeds", [0, 1, 2])]
    iterations = int(cfg.get("iterations", 40))
    template = str(grid.get("split_template", "{views}views_seed{seed}"))
    cells = [
        smoke.Cell(scan=int(scan), views=int(v), method=str(method), seed=int(seed),
                   iterations=int(iterations),
                   split=template.format(views=int(v), seed=int(seed)))
        for seed in seeds for v in views for method in methods for scan in scans
    ]
    if quick:
        quick_cfg = dict(cfg.get("quick", {}))
        scans = [int(v) for v in quick_cfg.get("scans", scans[:1])]
        cells = [smoke.Cell(scan=c.scan, views=c.views, method=c.method, seed=c.seed,
                            iterations=int(quick_cfg.get("iterations", 3)), split=c.split)
                 for c in cells
                 if c.scan in scans and c.seed == min(seeds)]
        cells = [c for c in cells if c.method == str(quick_cfg.get(
            "method", "ContinuousThickness"))]
    if bool(grid.get("priority_order", True)):
        # Acceptance-first ordering requested by the lead:
        #   0) seed 0 of every (views, method, scan)   -> >=3 scans, 3 methods, 6 & 12 views
        #   1) seeds 1..n of the CORE method (ContinuousThickness)      -> >=3 seeds there
        #   2) seeds 1..n of the remaining methods
        # within each phase: view count, method, scan, seed
        method_rank = {m: i for i, m in enumerate(methods)}
        core = str(grid.get("core_method", METHOD_ORDER[0]))

        def phase_of(cell: smoke.Cell) -> int:
            if int(cell.seed) == min(seeds):
                return 0
            return 1 if cell.method == core else 2

        cells.sort(key=lambda c: (phase_of(c), int(c.views), method_rank.get(c.method, 99),
                                  int(c.scan), int(c.seed)))
    elif bool(grid.get("seed_major", True)):
        method_rank = {m: i for i, m in enumerate(methods)}
        cells.sort(key=lambda c: (int(c.seed), int(c.views), method_rank.get(c.method, 99),
                                  int(c.scan)))
    else:  # pragma: no cover - alternative ordering
        cells.sort(key=lambda c: (int(c.views), int(c.scan), int(c.seed)))
    return cells


def cost_model(cfg: Mapping[str, Any], cells: Sequence[smoke.Cell]) -> dict[str, Any]:
    """Project the grid cost from the *measured* A750 per-iteration cost."""
    model = dict(cfg.get("cost_model", {}))
    measured = dict(model.get("measured_seconds_per_iteration", {}))
    a = float(model.get("a_seconds_per_ray", 0.0))
    b = float(model.get("b_seconds_per_ray_primitive", 0.0))
    per_cell_overhead = float(model.get("per_cell_overhead_seconds", 45.0))
    prims = int(dict(cfg.get("primitives", {})).get("target", 5000))
    stride = int(cfg.get("train_pixel_stride", 2))
    eval_seconds = float(model.get("eval_seconds_per_cell", 25.0))
    rows: list[dict[str, Any]] = []
    total = 0.0
    for views in sorted({c.views for c in cells}):
        rays = int(views * (smoke.TRAIN_SIZE[0] // stride) * (smoke.TRAIN_SIZE[1] // stride))
        key = f"{views}views"
        if key in measured:
            seconds_per_iteration = float(measured[key])
        else:
            seconds_per_iteration = float((a + b * prims) * rays)
        subset = [c for c in cells if c.views == views]
        per_cell = float(np.mean([c.iterations for c in subset]) * seconds_per_iteration
                         + per_cell_overhead + eval_seconds)
        subtotal = per_cell * len(subset)
        total += subtotal
        rows.append({
            "views": int(views), "rays_per_iteration": rays,
            "seconds_per_iteration": round(seconds_per_iteration, 4),
            "per_cell_seconds": round(per_cell, 1), "cells": len(subset),
            "hours": round(subtotal / 3600.0, 3),
        })
    return {
        "form": "per_cell = iterations * measured_s_per_iter(views) + fixed overhead + eval",
        "measured_seconds_per_iteration": measured,
        "a_seconds_per_ray": a, "b_seconds_per_ray_primitive": b,
        "per_cell_overhead_seconds": per_cell_overhead,
        "eval_seconds_per_cell": eval_seconds,
        "primitives": prims, "train_pixel_stride": stride,
        "rows": rows,
        "total_cells": len(cells),
        "projected_hours": round(total / 3600.0, 3),
        "note": ("projection only; the GPU is shared with the other agents of this round, "
                 "so measured per-cell wall-clock can exceed the projection"),
    }


# --------------------------------------------------------------------------- #
# paths / manifest
# --------------------------------------------------------------------------- #
def load_paths(cfg: Mapping[str, Any]) -> dict[str, Path]:
    base = smoke.load_paths(cfg)
    medium = Path(base["out_dir"]) / str(cfg.get("medium_subdir", "medium"))
    paths = dict(base)
    paths.update({
        "medium_dir": medium,
        "runs_dir": Path(cfg.get("runs_dir") or (medium / "runs")),
        "manifest_path": Path(cfg.get("manifest_path") or (medium / "runs_manifest.json")),
        "csv_path": Path(cfg.get("csv_path") or (medium / "medium_runs.csv")),
        "summary_json": Path(cfg.get("summary_path") or (medium / "medium_summary.json")),
        "summary_md": Path(cfg.get("summary_md") or (medium / "medium_summary.md")),
        "crash_log": Path(cfg.get("crash_log") or (medium / "crash_oom_log.json")),
        "fallback_log": Path(cfg.get("medium_fallback_log") or (medium / "fallback_log.json")),
        "oom_log": Path(cfg.get("oom_retry_log") or (medium / "oom_retry_log.json")),
    })
    for key in ("medium_dir", "runs_dir", "runs_dir"):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def _done_path(runs_dir: Path, cell_id: str) -> Path:
    return Path(runs_dir) / str(cell_id) / "done.json"


def load_checkpoints(runs_dir: Path) -> dict[str, dict[str, Any]]:
    return smoke.load_checkpoints(runs_dir)


def _mode_tag(cfg: Mapping[str, Any]) -> str:
    return MODE_QUICK if bool(cfg.get("_quick", False)) else MODE_FULL


def _worker_command(cfg_path: str, cell: smoke.Cell, device: str, dtype: str,
                    ray_chunk: int | None, prims: int | None,
                    iterations: int | None, quick: bool = False) -> list[str]:
    cmd = [sys.executable, "-m", "experiments.exp48_xpu_dtu_medium",
           "--config", str(cfg_path), "--worker",
           "--cell-scan", str(cell.scan), "--cell-views", str(cell.views),
           "--cell-method", str(cell.method), "--cell-seed", str(cell.seed),
           "--cell-iterations", str(cell.iterations), "--cell-split", str(cell.split_name),
           "--device", str(device), "--dtype", str(dtype)]
    if quick:
        cmd += ["--quick"]
    if ray_chunk is not None:
        cmd += ["--ray-chunk", str(int(ray_chunk))]
    if prims is not None:
        cmd += ["--primitives", str(int(prims))]
    if iterations is not None:
        cmd += ["--iterations", str(int(iterations))]
    return cmd


# --------------------------------------------------------------------------- #
# worker: one cell, one process
# --------------------------------------------------------------------------- #
def run_worker(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    cfg["_config_path"] = str(args.config)
    if args.primitives is not None:
        cfg["primitives"] = {**dict(cfg.get("primitives", {})), "target": int(args.primitives)}
    if args.iterations is not None:
        cfg["iterations"] = int(args.iterations)
    if args.ray_chunk is not None:
        cfg["train_renderer"] = {**dict(cfg.get("train_renderer", {})),
                                 "ray_chunk": int(args.ray_chunk)}
    cfg["device_block"] = {**dict(cfg.get("device_block", {})),
                           "device": str(args.device), "dtype": str(args.dtype)}
    if bool(cfg.get("_quick", False)):
        cfg = smoke._apply_quick(cfg)
    paths = load_paths(cfg)
    mode_tag = _mode_tag(cfg)
    cell = smoke.Cell(scan=int(args.cell_scan), views=int(args.cell_views),
                      method=str(args.cell_method), seed=int(args.cell_seed),
                      iterations=int(args.cell_iterations), split=str(args.cell_split))
    log = smoke.Logger(paths["log_dir"] / f"phase48_{cell.cell_id}.worker.log")
    compat = XpuCompat()
    backend = smoke._backend(str(args.device), str(args.dtype), compat.fallbacks)
    eval_renderer = smoke._eval_renderer(dict(cfg.get("eval_renderer", {})))
    log.log(f"phase48 worker: {cell.cell_id} device={args.device}/{args.dtype} "
            f"iterations={cell.iterations} prims={dict(cfg.get('primitives', {})).get('target')} "
            f"ray_chunk={dict(cfg.get('train_renderer', {})).get('ray_chunk')}")
    cache = smoke.ScanCache(maxsize=1)
    gt_cache: dict[int, dict[str, Any]] = {}
    oom_records: list[dict[str, Any]] = []
    try:
        record, done = smoke.run_cell(cell, cfg, backend, paths, log, cache, gt_cache,
                                      eval_renderer, oom_records, mode_tag)
    except Exception as exc:  # noqa: BLE001 - the parent classifies this
        message = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        log.log(f"phase48 worker: {cell.cell_id} FAILED: {message}")
        cell_dir = Path(paths["runs_dir"]) / cell.cell_id
        smoke._atomic_json(cell_dir / "oom_retry.json", {
            "cell_id": cell.cell_id, "mode_tag": mode_tag,
            "records": oom_records + [{"cell_id": cell.cell_id, "stage": "cell", "ok": False,
                                       "oom": bool(smoke.is_oom_error(exc)),
                                       "error": message[:2000]}],
        })
        smoke._atomic_json(cell_dir / "done.json", {
            "cell_id": cell.cell_id, "status": "failed", "mode_tag": mode_tag,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "error": message[:2000], "oom": bool(smoke.is_oom_error(exc)),
            "access_violation": ("access violation" in message.lower()
                                 or "assertion" in message.lower()),
        })
        log.write()
        return 1
    cell_dir = Path(paths["runs_dir"]) / cell.cell_id
    smoke._atomic_json(cell_dir / "oom_retry.json", {
        "cell_id": cell.cell_id, "mode_tag": mode_tag,
        "records": oom_records,
    })
    log.write()
    return 0


# --------------------------------------------------------------------------- #
# parent: orchestration
# --------------------------------------------------------------------------- #
def run_manifest(records: Mapping[str, Mapping[str, Any]], mode_tag: str,
                 paths: Mapping[str, Path], cfg: Mapping[str, Any],
                 extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    runs = []
    for cell_id in sorted(records):
        rec = records[cell_id]
        runs.append({
            "run_id": cell_id,
            "cell_id": cell_id,
            "scan": int(rec.get("scan", 0)), "views": int(rec.get("views", 0)),
            "method": str(rec.get("method", "")), "seed": int(rec.get("seed", 0)),
            "split": str(rec.get("split", "")),
            "status": str(rec.get("status", "unknown")),
            "mode_tag": str(rec.get("mode_tag", "")),
            "device": str(rec.get("device", "")), "dtype": str(rec.get("dtype", "")),
            "iterations_run": int(rec.get("iterations_run", 0)),
            "n_primitives": int(rec.get("n_primitives", 0)),
            "peak_memory_MB": rec.get("peak_memory_MB"),
            "seconds_per_iteration": rec.get("timing", {}).get("seconds_per_iteration"),
            "headline": rec.get("headline", {}),
            "cell_json": smoke._rel(Path(paths["runs_dir"]) / cell_id / "cell.json"),
            "prediction_ply": rec.get("artifacts", {}).get("prediction_ply"),
        })
    payload = {
        "experiment": "phase48_xpu_dtu_medium",
        "phase": "48_dtu_medium",
        "mode_tag": str(mode_tag),
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config_path": str(cfg.get("_config_path", "configs/exp48.yaml")),
        "n_runs": len(runs),
        "runs": runs,
        "note": ("XPU float32 training cells on the A750; geometry/appearance GT is "
                 "evaluation-only and every metric number comes from the CPU float64 "
                 "reference renderer"),
    }
    if extra:
        payload.update(dict(extra))
    return payload


def _status_of(record: Mapping[str, Any] | None) -> str:
    if not record:
        return "pending"
    return str(record.get("status", "unknown"))


def _collect(runs_dir: Path, mode_tag: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Load every cell.json of the current mode; return (records, rows)."""
    records: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(runs_dir).glob("*/cell.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(record.get("mode_tag")) != str(mode_tag):
            continue
        if str(record.get("status")) not in ("ok", "completed_with_checks_failed"):
            continue
        records[str(record["cell_id"])] = record
        rows.append(smoke.flat_row(record, dict(record)))
    return records, rows


def summarise(rows: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any],
              mode_tag: str) -> dict[str, Any]:
    """Aggregates per (views, method) and per views; mean/std/CI over seeds."""
    metrics = ["loss_first", "loss_last", "psnr_test_masked", "psnr_test_unmasked",
               "ssim_test_unmasked", "depth_mae_mm_test", "chamfer_mean_mm",
               "chamfer_median_mm", "fscore_2mm", "fscore_5mm", "seconds_per_iteration",
               "peak_memory_MB", "thickness_h_median", "n_prediction_points"]
    out: list[dict[str, Any]] = []
    for views in sorted({int(r["views"]) for r in rows}):
        for method in [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)] + \
                sorted({str(r["method"]) for r in rows} - set(METHOD_ORDER)):
            subset = [r for r in rows if int(r["views"]) == views and r["method"] == method]
            if not subset:
                continue
            entry: dict[str, Any] = {"views": int(views), "method": str(method),
                                     "cells": len(subset),
                                     "scans": sorted({int(r["scan"]) for r in subset}),
                                     "seeds": sorted({int(r["seed"]) for r in subset})}
            for metric in metrics:
                values = np.asarray([float(r[metric]) for r in subset], dtype=np.float64)
                stats = mean_std_ci(values)
                entry[metric] = {"mean": float(stats["mean"]), "std": float(stats["std"]),
                                 "n": int(stats["n"]), "ci95_lo": float(stats["ci95_lo"]),
                                 "ci95_hi": float(stats["ci95_hi"])}
            out.append(entry)
    by_views: list[dict[str, Any]] = []
    for views in sorted({int(r["views"]) for r in rows}):
        subset = [r for r in rows if int(r["views"]) == views]
        stats = mean_std_ci(np.asarray([float(r["psnr_test_unmasked"]) for r in subset]))
        by_views.append({
            "views": int(views), "cells": len(subset),
            "psnr_test_unmasked_mean": float(stats["mean"]),
            "psnr_test_masked_mean": float(np.nanmean([float(r["psnr_test_masked"])
                                                       for r in subset])),
            "chamfer_mean_mm_mean": float(np.nanmean([float(r["chamfer_mean_mm"])
                                                      for r in subset])),
            "fscore_5mm_mean": float(np.nanmean([float(r["fscore_5mm"]) for r in subset])),
            "seconds_per_iteration_mean": float(np.nanmean(
                [float(r["seconds_per_iteration"]) for r in subset])),
        })
    return {"by_config": out, "by_views": by_views}


def acceptance(rows: Sequence[Mapping[str, Any]], grid_size: int) -> dict[str, Any]:
    scans = sorted({int(r["scan"]) for r in rows})
    views = sorted({int(r["views"]) for r in rows})
    seeds_by_config = {}
    for v in views:
        for m in sorted({str(r["method"]) for r in rows}):
            seeds_by_config[f"{v}views_{m}"] = sorted({int(r["seed"]) for r in rows
                                                       if int(r["views"]) == v
                                                       and r["method"] == m})
    return {
        "cells_completed": len(rows),
        "cells_planned": int(grid_size),
        "cells_pending": int(grid_size - len(rows)),
        "pending_cells_are_marked_pending_never_ok": True,
        "scans_completed": scans,
        "n_scans_completed": len(scans),
        "scans_required_by_manual": 3,
        "scans_ok": bool(len(scans) >= 3),
        "views_completed": views,
        "six_and_twelve_views_present": bool(set(views) >= {6, 12}),
        "seeds_completed_per_config": seeds_by_config,
        "min_seeds_per_config": int(min((len(v) for v in seeds_by_config.values()), default=0)),
        "manual_full_spec_seeds_per_core_config": 3,
        "core_continuous_thickness_seeds": {
            key: value for key, value in seeds_by_config.items() if "ContinuousThickness" in key},
        "three_seeds_reached_on_core_configs": {
            key: len(value) >= 3 for key, value in seeds_by_config.items()
            if "ContinuousThickness" in key},
        "no_nan_cells": int(sum(1 for r in rows if int(r["nan_count_eval"]) == 0)),
        "diverged_cells": int(sum(1 for r in rows if bool(r["diverged"]))),
        "loss_decreased_cells": int(sum(
            1 for r in rows
            if np.isfinite(r["loss_first"]) and np.isfinite(r["loss_last"])
            and r["loss_last"] < r["loss_first"])),
        "xpu_numbers_are_not_v100_estimates": (
            "all timings/peak memory are measured on this A750 only; the report states "
            "explicitly that they must not be extrapolated to V100/CUDA"),
    }


# --------------------------------------------------------------------------- #
# markdown
# --------------------------------------------------------------------------- #
def write_markdown(path: Path, summary: Mapping[str, Any]) -> Path:
    rows = list(summary.get("rows", []))
    agg = dict(summary.get("aggregates", {}))
    dev = dict(summary.get("deviations", {}))
    cost = dict(summary.get("cost_model", {}))
    lines = [
        "# Phase 48 - XPU DTU medium grid (Intel Arc A750)",
        "",
        f"Mode: `{summary.get('mode_tag')}` - {summary.get('note', '')}",
        "",
        "## Grid",
        "",
        f"- planned cells: {summary.get('grid', {}).get('cells')} "
        f"(scans {summary.get('grid', {}).get('scans')}, views "
        f"{summary.get('grid', {}).get('view_counts')}, methods "
        f"{summary.get('grid', {}).get('methods')}, seeds "
        f"{summary.get('grid', {}).get('seeds')}, iterations "
        f"{summary.get('grid', {}).get('iterations')} x 3 methods x 3 seeds)",
        f"- completed cells: {summary.get('acceptance', {}).get('cells_completed')} / "
        f"{summary.get('acceptance', {}).get('cells_planned')}",
        f"- projected grid cost at the measured per-iteration cost: "
        f"{cost.get('projected_hours')} h (see `cost_model` in the JSON)",
        "",
        "## Per-cell results (all evaluation on the CPU float64 reference renderer)",
        "",
        "| scan | views | method | seed | iters | loss first->last | PSNR test masked / "
        "unmasked (dB) | depth MAE (mm) | Chamfer mean / median (mm) | F@2 | F@5 | peak MB | "
        "s/iter | status |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['scan']} | {row['views']} | {row['method']} | {row['seed']} | "
            f"{row['iterations_run']}/{row['iterations_planned']} | "
            f"{row['loss_first']:.4f}->{row['loss_last']:.4f} | "
            f"{row['psnr_test_masked']:.2f} / {row['psnr_test_unmasked']:.2f} | "
            f"{row['depth_mae_mm_test']:.1f} | {row['chamfer_mean_mm']:.3f} / "
            f"{row['chamfer_median_mm']:.3f} | {row['fscore_2mm']:.3f} | "
            f"{row['fscore_5mm']:.3f} | {row['peak_memory_MB']:.0f} | "
            f"{row['seconds_per_iteration']:.3f} | {row['status']} |")
    lines += ["", "## Per configuration (mean +/- std over the seeds/scans)", "",
              "| views | method | cells | PSNR test unmasked | Chamfer mean (mm) | F@5 | s/iter |",
              "|---|---|---|---|---|---|---|"]
    for entry in agg.get("by_config", []):
        lines.append(
            f"| {entry['views']} | {entry['method']} | {entry['cells']} | "
            f"{entry['psnr_test_unmasked']['mean']:.2f} +/- "
            f"{entry['psnr_test_unmasked']['std']:.2f} | "
            f"{entry['chamfer_mean_mm']['mean']:.3f} +/- "
            f"{entry['chamfer_mean_mm']['std']:.3f} | "
            f"{entry['fscore_5mm']['mean']:.3f} +/- {entry['fscore_5mm']['std']:.3f} | "
            f"{entry['seconds_per_iteration']['mean']:.3f} |")
    lines += ["", "## Acceptance", ""]
    for name, value in dict(summary.get("acceptance", {})).items():
        lines.append(f"- {name}: `{value}`")
    lines += ["", "## Deviations from the manual's full Phase 48 specification", ""]
    for name, value in dev.items():
        lines.append(f"- **{name}**: {value}")
    lines += ["", "## Failures / OOM / fallbacks", ""]
    crash = dict(summary.get("failures", {}))
    lines.append(f"- crashed/failed cells: `{crash.get('failed_cells', [])}`")
    lines.append(f"- OOM retries: `{crash.get('oom_attempts', 0)}` (see crash_oom_log.json)")
    lines.append(f"- explicit CPU stages: `{crash.get('fallbacks', [])}` "
                 f"(see fallback_log.json)")
    lines += ["", "## Resume", "",
              "```text",
              ".venv/Scripts/python.exe -m experiments.exp48_xpu_dtu_medium --config configs/exp48.yaml",
              "```",
              "Finished cells (`done.json` with `status: ok`) are skipped; a killed run "
              "loses at most the cell that was running."]
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# summary (written after EVERY cell, so a stop never loses the report)
# --------------------------------------------------------------------------- #
def build_summary(*, cfg: Mapping[str, Any], cells: Sequence[smoke.Cell], device: str,
                  dtype: str, paths: Mapping[str, Path], config_path: str, elapsed: float,
                  ran: Sequence[str], skipped: Sequence[str], failed: Sequence[str],
                  crash_records: Sequence[Mapping[str, Any]], fallbacks: Any, log: Any,
                  cost: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
                  complete: bool) -> dict[str, Any]:
    mode_tag = _mode_tag(cfg)
    rows = sorted(list(rows), key=lambda r: (int(r["views"]), str(r["method"]), int(r["scan"]), int(r["seed"])))
    records_now, _ = _collect(paths["runs_dir"], mode_tag)
    aggregates = summarise(rows, cfg, mode_tag) if rows else {"by_config": [], "by_views": []}
    bad = [r for r in rows if not bool(r["checks_all_pass"])]
    compat = XpuCompat()
    return {
        "experiment": "phase48_xpu_dtu_medium",
        "phase": "48_dtu_medium",
        "mode_tag": mode_tag,
        "note": ("XPU float32 training on the A750 with the Phase 38 initialisation; "
                 "GT depth / STL cloud / ObsMask are evaluation-only; every metric is computed "
                 "on the CPU float64 reference renderer"),
        "config_path": str(config_path),
        "environment": {"python_torch": env_info(dict(cfg)),
                        "xpu": compat.environment(),
                        "device_name": compat.device_name(),
                        "driver_version": compat.driver_version(),
                        "total_memory_MB": compat.total_memory_bytes() / 2**20},
        "grid": {"cells": len(cells),
                 "scans": sorted({c.scan for c in cells}),
                 "view_counts": sorted({c.views for c in cells}),
                 "methods": [m for m in METHOD_ORDER if any(c.method == m for c in cells)],
                 "seeds": sorted({c.seed for c in cells}),
                 "iterations": int(cfg.get("iterations", 100)),
                 "primitives": int(dict(cfg.get("primitives", {})).get("target", 5000)),
                 "train_pixel_stride": int(cfg.get("train_pixel_stride", 2)),
                 "ray_chunk": int(dict(cfg.get("train_renderer", {})).get("ray_chunk", 1024)),
                 "device": str(device), "dtype": str(dtype),
                 "process_per_cell": True},
        "cost_model": dict(cost),
        "timing": {"wall_seconds": float(elapsed),
                   "cells_run_now": len(ran), "skipped": len(skipped),
                   "failed": len(failed),
                   "seconds_per_iteration_mean": (float(np.nanmean(
                       [float(r["seconds_per_iteration"]) for r in rows])) if rows
                       else float("nan")),
                   "peak_memory_MB_max": (float(np.nanmax([float(r["peak_memory_MB"])
                                                           for r in rows])) if rows
                                          else float("nan"))},
        "checkpoints": {"mode_tag": mode_tag, "resume": bool(cfg.get("resume", True)),
                        "completed_in_mode": len(records_now), "planned_in_mode": len(cells),
                        "skipped": list(skipped), "failed": list(failed),
                        "manifest": smoke._rel(paths["manifest_path"])},
        "aggregates": aggregates,
        "acceptance": acceptance(rows, len(cells)),
        "deviations": dict(cfg.get("deviations", {})),
        "failures": {"failed_cells": list(failed),
                     "crash_records": [dict(r) for r in crash_records],
                     "oom_attempts": len(crash_records),
                     "oom_log": smoke._rel(paths["oom_log"]),
                     "fallbacks": fallbacks.to_rows()},
        "checks": {"cells_with_failed_checks": [r["cell_id"] for r in bad],
                   "all_checks_pass": bool(not bad)},
        "complete": bool(complete),
        "rows": rows,
        "artifacts": {"manifest": smoke._rel(paths["manifest_path"]),
                      "csv": smoke._rel(paths["csv_path"]),
                      "summary_json": smoke._rel(paths["summary_json"]),
                      "summary_md": smoke._rel(paths["summary_md"]),
                      "crash_oom_log": smoke._rel(paths["crash_log"]),
                      "fallback_log": smoke._rel(paths["fallback_log"]),
                      "runs_dir": smoke._rel(paths["runs_dir"]),
                      "log": smoke._rel(log.path)},
        "notes": [
            "one OS process per cell: an XPU runtime assert / access violation in one cell "
            "cannot take down the grid",
            "done.json is authoritative for resume; the manifest and this summary are "
            "rewritten atomically after every cell",
            "A750 timings are measured on this device only and are NOT V100/CUDA estimates",
        ],
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 48 XPU DTU medium grid")
    parser.add_argument("--config", default="configs/exp48.yaml")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true")
    parser.add_argument("--status", action="store_true", help="print the grid status and exit")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cell-scan", dest="cell_scan", type=int, default=0)
    parser.add_argument("--cell-views", dest="cell_views", type=int, default=0)
    parser.add_argument("--cell-method", dest="cell_method", default="")
    parser.add_argument("--cell-seed", dest="cell_seed", type=int, default=0)
    parser.add_argument("--cell-iterations", dest="cell_iterations", type=int, default=0)
    parser.add_argument("--cell-split", dest="cell_split", default="")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pending-limit", dest="pending_limit", type=int, default=None)
    parser.add_argument("--cells", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", default=None, choices=["cpu", "xpu"])
    parser.add_argument("--dtype", default=None, choices=["float32", "float64"])
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--primitives", type=int, default=None)
    parser.add_argument("--ray-chunk", dest="ray_chunk", type=int, default=None)
    parser.add_argument("--worker-timeout", dest="worker_timeout", type=float, default=None,
                        help="per-cell subprocess timeout in seconds")
    parser.add_argument("--in-process", dest="in_process", action="store_true",
                        help="run cells in this process (no isolation; debugging only)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    cfg["_config_path"] = str(args.config)
    if args.quick:
        cfg["_quick"] = True
    if args.iterations is not None:
        cfg["iterations"] = int(args.iterations)
    if args.primitives is not None:
        cfg["primitives"] = {**dict(cfg.get("primitives", {})), "target": int(args.primitives)}
    if args.ray_chunk is not None:
        cfg["train_renderer"] = {**dict(cfg.get("train_renderer", {})),
                                 "ray_chunk": int(args.ray_chunk)}
    device = str(args.device or dict(cfg.get("device_block", {})).get("device", "xpu"))
    dtype = str(args.dtype or dict(cfg.get("device_block", {})).get("dtype", "float32"))
    cfg["device_block"] = {**dict(cfg.get("device_block", {})), "device": device,
                           "dtype": dtype}
    paths = load_paths(cfg)
    mode_tag = _mode_tag(cfg)

    if args.worker:
        return run_worker(args)

    compat = XpuCompat()
    cells_all = build_grid(cfg, quick=bool(cfg.get("_quick", False)))
    cells = list(cells_all)
    if args.cells:
        patterns = [p.strip() for p in str(args.cells).split(",") if p.strip()]
        cells = [c for c in cells if any(p in c.cell_id or p == c.cell_id for p in patterns)]
        if not cells:
            raise ValueError(f"--cells {args.cells} matched no cell")
    if args.limit is not None:
        cells = cells[: max(int(args.limit), 0)]
    checkpoints = load_checkpoints(paths["runs_dir"])
    resume = bool(cfg.get("resume", True)) if args.resume is None else bool(args.resume)
    cost = cost_model(cfg, cells_all)

    if args.dry_run:
        payload = {"experiment": "phase48", "mode_tag": mode_tag, "cells": len(cells),
                   "grid": {"scans": sorted({c.scan for c in cells}),
                            "view_counts": sorted({c.views for c in cells}),
                            "methods": [m for m in METHOD_ORDER
                                        if any(c.method == m for c in cells)],
                            "seeds": sorted({c.seed for c in cells}),
                            "iterations": int(cfg.get("iterations", 40))},
                   "primitives": int(dict(cfg.get("primitives", {})).get("target", 5000)),
                   "train_pixel_stride": int(cfg.get("train_pixel_stride", 2)),
                   "device": device, "dtype": dtype,
                   "ray_chunk": int(dict(cfg.get("train_renderer", {})).get("ray_chunk", 1024)),
                   "cell_ids": [c.cell_id for c in cells],
                   "cost_model": cost,
                   "device_status": {"xpu_available": compat.is_available(),
                                     "reason": compat.unavailable_reason()}}
        print(json.dumps({k: v for k, v in payload.items() if k != "cell_ids"}, indent=2))
        out = Path(paths["medium_dir"]) / "exp48_dry_run.json"
        save_json(out, payload)
        print(f"phase48 dry-run: wrote {out}", flush=True)
        return 0

    if args.status:
        done_cells = [c for c in cells if smoke.is_done(checkpoints.get(c.cell_id), mode_tag)]
        pending = [c for c in cells if c not in done_cells]
        print(f"phase48 status: mode={mode_tag} planned={len(cells)} done={len(done_cells)} "
              f"pending={len(pending)}", flush=True)
        for cell in cells:
            rec = checkpoints.get(cell.cell_id)
            print(f"  {cell.cell_id}: {_status_of(rec)}", flush=True)
        return 0

    if not compat.is_available():
        raise RuntimeError("Phase 48 needs the XPU; torch.xpu.is_available() is False "
                           "(no numbers are fabricated)")
    set_seed(int(cfg.get("seed_base", 48000)))
    log = smoke.Logger(paths["log_dir"] / f"phase48_{'quick' if cfg.get('_quick') else 'full'}_parent.log")
    log.log(f"phase48: mode={mode_tag} planned={len(cells)} loaded_checkpoints={len(checkpoints)} "
            f"resume={resume} device={device}/{dtype} "
            f"{compat.device_name()} driver={compat.driver_version()} "
            f"memory={compat.total_memory_bytes() / 2**30:.2f} GiB")
    log.log(f"phase48: projected grid cost {cost['projected_hours']} h "
            f"({cost['rows']})")
    timeout = float(args.worker_timeout if args.worker_timeout is not None
                    else dict(cfg.get("orchestration", {})).get("worker_timeout_seconds", 1800))

    crash_records: list[dict[str, Any]] = []
    fallbacks = compat.fallbacks
    fallbacks.record(
        when="phase48.evaluation", requested=f"{device}:{dtype}",
        taken="cpu:float64",
        reason=("per-cell evaluation (PSNR/SSIM/depth/Chamfer) runs on the CPU float64 "
                "reference renderer by design; the XPU only trains"),
        ok=True)
    started = time.perf_counter()
    ran: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []
    pending_list = []
    for cell in cells:
        rec = checkpoints.get(cell.cell_id)
        if resume and not args.force and smoke.is_done(rec, mode_tag):
            skipped.append(cell.cell_id)
            log.log(f"phase48: skip {cell.cell_id} (done)")
        else:
            pending_list.append(cell)
    if args.pending_limit is not None:
        pending_list = pending_list[: max(int(args.pending_limit), 0)]

    for index, cell in enumerate(pending_list, start=1):
        cell_dir = Path(paths["runs_dir"]) / cell.cell_id
        cell_dir.mkdir(parents=True, exist_ok=True)
        worker_log = cell_dir / "worker.log"
        command = _worker_command(args.config, cell, device, dtype,
                                  args.ray_chunk, args.primitives, args.iterations,
                                  quick=bool(cfg.get("_quick", False)))
        if args.in_process:
            command = None
        log.log(f"phase48: [{index}/{len(pending_list)}] {cell.cell_id} "
                f"(mode={mode_tag})")
        t0 = time.perf_counter()
        with open(worker_log, "w", encoding="utf-8") as handle:
            if command is None:
                rc = run_worker(argparse.Namespace(**{
                    **vars(args), "cell_scan": cell.scan, "cell_views": cell.views,
                    "cell_method": cell.method, "cell_seed": cell.seed,
                    "cell_iterations": cell.iterations, "cell_split": cell.split_name}))
            else:
                try:
                    proc = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT,
                                          cwd=str(PROJECT_ROOT), timeout=timeout)
                    rc = int(proc.returncode)
                except subprocess.TimeoutExpired:
                    rc = -9
                    log.log(f"phase48: {cell.cell_id} timed out after {timeout:.0f}s")
                except Exception as exc:  # pragma: no cover - spawn failure
                    rc = -1
                    log.log(f"phase48: {cell.cell_id} could not be spawned: {exc}")
        elapsed = float(time.perf_counter() - t0)
        status = _status_of(checkpoints.get(cell.cell_id))
        if rc != 0:
            tail = ""
            try:
                tail = "\n".join(worker_log.read_text(encoding="utf-8",
                                                     errors="replace").splitlines()[-25:])
            except Exception:
                pass
            crash_records.append({
                "cell_id": cell.cell_id, "exit_code": int(rc), "seconds": round(elapsed, 2),
                "worker_log": smoke._rel(worker_log),
                "oom": bool("out of memory" in tail.lower()),
                "access_violation": bool("access violation" in tail.lower()
                                         or "assert" in tail.lower()),
                "error_tail": tail[-1500:],
                "mitigation": ("cell is marked failed and the grid continues; re-run the same "
                               "command to retry it (done.json status != ok)"),
            })
            failed.append(cell.cell_id)
            _done = paths["runs_dir"] / cell.cell_id / "done.json"
            if not _done.exists():
                smoke._atomic_json(_done, {
                    "cell_id": cell.cell_id, "status": "failed", "mode_tag": mode_tag,
                    "exit_code": int(rc), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "error": tail[-1000:],
                })
            log.log(f"phase48: {cell.cell_id} FAILED (exit {rc}, {elapsed:.1f}s) -> {worker_log}")
        else:
            ran.append(cell.cell_id)
            try:
                record = json.loads((cell_dir / "cell.json").read_text(encoding="utf-8"))
            except Exception:
                record = {"cell_id": cell.cell_id, "status": "unknown",
                          "scan": cell.scan, "views": cell.views, "method": cell.method,
                          "seed": cell.seed}
            log.log(f"phase48: {cell.cell_id} done in {elapsed:.1f}s status="
                    f"{record.get('status')} s/it="
                    f"{dict(record.get('timing', {})).get('seconds_per_iteration')}")
        # refresh the aggregated artefacts after every cell
        checkpoints = load_checkpoints(paths["runs_dir"])
        records_now, rows_now = _collect(paths["runs_dir"], mode_tag)
        manifest = run_manifest({**checkpoints, **records_now}, mode_tag, paths, cfg,
                                extra={"grid": {"cells": len(cells)},
                                       "last_cell": cell.cell_id,
                                       "completed": len(records_now)})
        smoke._atomic_json(paths["manifest_path"], manifest)
        if rows_now:
            frame = pd.DataFrame(rows_now, columns=smoke.CSV_COLUMNS).sort_values(
                ["views", "method", "scan", "seed"], kind="stable").reset_index(drop=True)
            frame.to_csv(paths["csv_path"], index=False)
        smoke._atomic_json(paths["crash_log"], {
            "experiment": "phase48_xpu_dtu_medium", "mode_tag": mode_tag,
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rule": ("one OS process per cell; a non-zero exit (OOM, XPU runtime assert, access "
                     "violation, timeout) is recorded with the tail of the worker log and the "
                     "cell is retried on the next run - never silently skipped"),
            "n_crashed": len(crash_records),
            "crashed_cells": crash_records,
            "failed_cells": failed,
        })
        _f = Path(paths["runs_dir"])
        per_cell_oom = []
        for oom_path in sorted(_f.glob("*/oom_retry.json")):
            try:
                per_cell_oom.append({"cell": oom_path.parent.name,
                                     **json.loads(oom_path.read_text(encoding="utf-8"))})
            except Exception:
                continue
        smoke._atomic_json(paths["oom_log"], {
            "experiment": "phase48_xpu_dtu_medium", "mode_tag": mode_tag,
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rule": ("manual 4.4: an OOM halves ray_chunk, then the primitive count; every "
                     "attempt (chunk before/after, peak memory, error) is recorded"),
            "records": per_cell_oom,
            "n_attempts": int(sum(len(r.get("records", [])) for r in per_cell_oom)),
            "crashed_cells": crash_records,
        })
        # partial summary after every cell: a stop/kill never loses the report
        partial = build_summary(
            cfg=cfg, cells=cells_all, device=device, dtype=dtype, paths=paths,
            config_path=str(args.config),
            elapsed=float(time.perf_counter() - started), ran=ran, skipped=skipped,
            failed=failed, crash_records=crash_records, fallbacks=fallbacks, log=log,
            cost=cost, rows=rows_now, complete=False)
        smoke._atomic_json(paths["summary_json"], partial)
        write_markdown(paths["summary_md"], partial)

    elapsed = float(time.perf_counter() - started)
    checkpoints = load_checkpoints(paths["runs_dir"])
    records_now, rows_now = _collect(paths["runs_dir"], mode_tag)
    frame = pd.DataFrame(rows_now, columns=smoke.CSV_COLUMNS)
    if not frame.empty:
        frame = frame.sort_values(["views", "method", "scan", "seed"],
                                  kind="stable").reset_index(drop=True)
    frame.to_csv(paths["csv_path"], index=False)
    summary = build_summary(cfg=cfg, cells=cells_all, device=device, dtype=dtype, paths=paths,
                            config_path=str(args.config), elapsed=elapsed, ran=ran,
                            skipped=skipped, failed=failed, crash_records=crash_records,
                            fallbacks=fallbacks, log=log, cost=cost, rows=rows_now,
                            complete=not bool(crash_records))
    smoke._atomic_json(paths["manifest_path"], run_manifest({**checkpoints, **records_now},
                                                           mode_tag, paths, cfg,
                                                           extra={"grid": {"cells": len(cells)},
                                                                  "completed": len(records_now)}))
    smoke._atomic_json(paths["summary_json"], summary)
    write_markdown(paths["summary_md"], summary)
    fallbacks.write(str(paths["fallback_log"]),
                    header={"experiment": "phase48_xpu_dtu_medium", "mode_tag": mode_tag,
                            "note": "by-design CPU stages of the Phase 48 grid"})
    log.write()
    print(f"phase48: mode={mode_tag} completed={len(records_now)}/{len(cells)} "
          f"run_now={len(ran)} skipped={len(skipped)} failed={len(failed)} "
          f"wall={elapsed:.1f}s -> {paths['csv_path']}", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
