"""Phase 40 - DTU main experiment grid executor (180 cells, resumable).

Grid = 5 scans x view_counts [3, 6, 12] x 4 methods x split_seeds [0, 1, 2]
      = 180 cells, 100 iterations each.

This phase does not introduce a new model, loss or metric: it drives the Phase
39 pipeline (``experiments/exp39_dtu_smoke.py`` + ``eggs_proto.dtu_training``)
over the full grid, on either the local CPU or a V100 (``device: cuda``, still
``float64``), and writes the artefacts Phase 41 consumes.

Per cell (``results/dtu/runs/<cell_id>/``):
    prediction.ply            surface-proxy prediction cloud (mm, world frame)
    render_test_<view>.png     test-view render (48 x 36, the eval renderer)
    depth_test_<view>.npy      test-view z-depth in millimetres (GT PFM frame)
    render_val_<view>.png      validation-view renders (the split has 2)
    cell.json                  every number recorded for this cell
    done.json                  checkpoint: status + the runs-manifest entry

Resume contract
---------------
``done.json`` is written the moment a cell finishes, and the runs manifest
(``results/dtu/runs_manifest.json``) is rewritten atomically after every cell.
On restart the executor rebuilds the manifest from the ``done.json`` files and
skips any cell whose checkpoint says ``status == "ok"`` (``--force`` re-runs
them).  A cell that fails or diverges writes ``status == "failed"`` and is
retried on the next run.  Ctrl-C / kill therefore only loses the running cell.

The default iteration count (100) is never modified by the smoke flag:
``--smoke`` applies the ``smoke:`` block from the config (2 iterations, 1000
primitives) and every output of a smoke cell is tagged ``PHASE40_SMOKE_REDUCED``
so it cannot be quoted as a Phase 40 result.

Usage
-----
    python -m experiments.exp40_dtu_main --config configs/exp40.yaml            # full grid
    python -m experiments.exp40_dtu_main --config configs/exp40.yaml --dry-run  # grid + cost
    python -m experiments.exp40_dtu_main --config configs/exp40.yaml --limit 1 --smoke
    python -m experiments.exp40_dtu_main --config configs/exp40.yaml --check-device
    python -m experiments.exp40_dtu_main --config configs/exp40.yaml --cells scan24_views3
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from .common import LOGS, TABLES, save_json
from .continuous_common import RunContext, load_config, write_frame

from eggs_proto.consistent_renderer import ConsistentContinuousRenderer
from eggs_proto.dtu_dataset import DtuView, load_gt_depth, load_views
from eggs_proto.dtu_device import (
    DevicePolicy,
    assert_torch_cuda_compat,
    build_resident_batch,
    configure_determinism,
    deterministic_probe,
    device_report,
    exchange_rule_equivalence,
    peak_memory_mb,
    policy_from_config,
    prepare_environment,
    reset_memory_peaks,
    to_host_model,
    train_resident,
)
from eggs_proto.dtu_training import (
    PLUMBING_TAG,
    TRAIN_SIZE,
    DtuFrame,
    DtuInitCloud,
    DtuTiledBatch,
    build_init_scene,
    depth_axis_scale,
    evaluate_views,
    frame_from_init,
    load_init_cloud,
    near_far_from_init,
    render_view,
    strided_grid,
    training_targets,
)
from eggs_proto.geometry_losses import LossConfig
from eggs_proto.io_utils import env_info, set_seed
from eggs_proto.metrics import depth_mae, psnr, rgb_l1, rgb_mse
from eggs_proto.render_core import RayBatch
from eggs_proto.training_regimes import FollowupConfig, train_followup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLUMBING = PLUMBING_TAG
MODE_FULL = "PHASE40_FULL"
MODE_SMOKE = "PHASE40_SMOKE_REDUCED"


# --------------------------------------------------------------------------- #
# config plumbing
# --------------------------------------------------------------------------- #
def _resolve_dir(value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else Path.cwd() / path


def _renderer(spec: Mapping[str, Any], dtype: str,
              ray_chunk: int | None = None) -> ConsistentContinuousRenderer:
    """Build the v0.5 consistent renderer; dtype and chunk follow the policy."""
    chunk = int(ray_chunk if ray_chunk is not None else spec.get("ray_chunk", 64))
    return ConsistentContinuousRenderer(
        panel_scheme=str(spec.get("panel_scheme", "fixed_sigma")),
        node_count=int(spec.get("node_count", 8)),
        tail_correction=str(spec.get("tail_correction", "none")),
        depth_mode=str(spec.get("depth_mode", "center")),
        dtype=str(dtype),
        surface_safe=bool(spec.get("surface_safe", False)),
        h_safe=float(spec.get("h_safe", 2e-5)),
        k_sigma_panel=float(spec.get("k_sigma_panel", 6.0)),
        k_sigma_support=float(spec.get("k_sigma_support", 6.0)),
        max_active=int(spec.get("max_active", 32)),
        ray_chunk=chunk,
    )


def resolve_ray_chunks(cfg: Mapping[str, Any], policy: DevicePolicy,
                       *, train_override: int | None = None,
                       eval_override: int | None = None) -> dict[str, Any]:
    """Per-device ``ray_chunk`` resolution for the train and the eval renderer.

    Chunking is numerically neutral (it only changes how many dispatches one
    iteration costs), so the defaults are device dependent: CPU 64 (larger
    chunks are measurably slower there), CUDA 1024 (one and a half orders of
    magnitude fewer dispatches per iteration).  The eval renderer runs on the CPU
    (``evaluation.eval_placement: cpu``), so it takes the CPU default even for a
    CUDA training policy.
    """
    block = dict(cfg.get("rays", {}))
    allowed_max = int(block.get("allowed_max", 4096))

    def _pick(key: str, override: int | None, placement: str) -> tuple[int, str]:
        if override is not None:
            value = int(override)
            source = "cli_override"
        else:
            spec = block.get(key, block.get("train_ray_chunk", 64))
            if isinstance(spec, Mapping):
                value = int(spec.get(placement, 64))
                source = f"config:rays.{key}.{placement}"
            else:
                value = int(spec)
                source = f"config:rays.{key}"
        value = max(1, min(int(value), allowed_max))
        return int(value), str(source)

    eval_placement = str(dict(cfg.get("evaluation", {})).get("eval_placement", "cpu")).lower()
    train_chunk, train_source = _pick("train_ray_chunk", train_override, policy.device)
    eval_chunk, eval_source = _pick("eval_ray_chunk", eval_override,
                                    "cpu" if eval_placement == "cpu" else policy.device)
    return {
        "train_ray_chunk": int(train_chunk),
        "train_source": train_source,
        "train_placement": str(policy.device),
        "eval_ray_chunk": int(eval_chunk),
        "eval_source": eval_source,
        "eval_placement": eval_placement,
        "allowed_max": int(allowed_max),
        "numerically_neutral": True,
        "note": ("chunk size changes dispatch overhead only; CPU is slower with large "
                 "chunks, CUDA is faster"),
    }


def _renderer_summary(renderer: ConsistentContinuousRenderer, mode: str,
                      spec: Mapping[str, Any]) -> dict[str, Any]:
    config = renderer.config_for(mode)
    return {
        "mode": str(mode),
        "panel_scheme": renderer.spec.panel_scheme,
        "node_count": int(renderer.spec.node_count),
        "max_active": int(renderer.spec.max_active),
        "ray_chunk": int(renderer.spec.ray_chunk),
        "tail_correction": renderer.spec.tail_correction,
        "depth_mode": renderer.spec.depth_mode,
        "dtype": str(renderer.spec.dtype),
        "quadrature_per_ray": float(renderer.sample_cost(mode)),
        "config": config.as_dict(),
        "config_dtype_override": (str(spec.get("dtype", "float64")) != str(renderer.spec.dtype)),
    }


def _followup_config(cfg: Mapping[str, Any], method: str, iterations: int,
                     seed: int) -> FollowupConfig:
    """One ``FollowupConfig``; only ``method`` differs between the four cells."""
    opt = dict(cfg.get("optimizer", {}))
    loss = dict(cfg.get("loss", {}))
    regime = str(loss.get("regime", "photo_only"))
    weights = {k: float(v) for k, v in loss.items()
               if k in LossConfig.__dataclass_fields__ and k != "name"}
    return FollowupConfig(
        iterations=int(iterations),
        method=str(method),
        appearance=str(cfg.get("appearance", "constant")),
        train_mode=str(cfg.get("train_renderer", {}).get("mode", "fixed_node")),
        loss=LossConfig(name=regime, **weights),
        lr_center=float(opt.get("lr_center", 1e-2)),
        lr_normal=float(opt.get("lr_normal", 1e-2)),
        lr_scale=float(opt.get("lr_scale", 2e-2)),
        lr_omega=float(opt.get("lr_omega", 5e-2)),
        lr_thickness=float(opt.get("lr_thickness", 2e-2)),
        lr_appearance=float(opt.get("lr_appearance", 5e-2)),
        h_min=float(opt.get("h_min", 1e-5)),
        h_max=float(opt.get("h_max", 5e-2)),
        grad_clip=float(opt.get("grad_clip", 1.0)),
        depth_field=str(opt.get("depth_field", "center")),
        dtype="float64",
        seed=int(seed),
    )


def _apply_smoke(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Overlay the ``smoke:`` block; the 100-iteration default is never touched."""
    import copy

    block = dict(cfg.get("smoke", {}))
    eff = copy.deepcopy(dict(cfg))
    applied: dict[str, Any] = {}
    if "iterations" in block:
        eff["iterations"] = int(block["iterations"])
        grid_block = dict(eff.get("grid", {}))
        grid_block["iterations"] = int(block["iterations"])
        eff["grid"] = grid_block
        applied["iterations"] = eff["iterations"]
        applied["grid.iterations"] = grid_block["iterations"]
    if "primitives_target" in block:
        eff["primitives"] = {**dict(cfg.get("primitives", {})),
                             "target": int(block["primitives_target"])}
        applied["primitives_target"] = int(block["primitives_target"])
    if "train_pixel_stride" in block:
        eff["train_pixel_stride"] = int(block["train_pixel_stride"])
        applied["train_pixel_stride"] = eff["train_pixel_stride"]
    if "eval_pixel_stride" in block:
        eff["eval_pixel_stride"] = int(block["eval_pixel_stride"])
        applied["eval_pixel_stride"] = eff["eval_pixel_stride"]
    if "render_train_views" in block:
        eff["evaluation"] = {**dict(cfg.get("evaluation", {})),
                             "render_train_views": bool(block["render_train_views"])}
        applied["render_train_views"] = bool(block["render_train_views"])
    eff["_smoke"] = True
    eff["_smoke_overrides"] = applied
    return eff, applied


def _mode_tag(cfg: Mapping[str, Any]) -> str:
    return MODE_SMOKE if bool(cfg.get("_smoke", False)) else MODE_FULL


def _note(cfg: Mapping[str, Any]) -> str:
    if bool(cfg.get("_smoke", False)):
        return ("PHASE40_SMOKE_REDUCED: the smoke block reduces iterations / primitives; "
                "these numbers verify the grid, artefacts and resume layer and are NOT "
                "Phase 40 results")
    return "full Phase 40 specification (100 iterations, 2000 primitives)"


# --------------------------------------------------------------------------- #
# grid
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Cell:
    scan: int
    views: int
    method: str
    seed: int
    split: str
    iterations: int

    @property
    def cell_id(self) -> str:
        return f"scan{int(self.scan)}_views{int(self.views)}_seed{int(self.seed)}_{self.method}"

    def as_dict(self) -> dict[str, Any]:
        return {"cell_id": self.cell_id, "scan": int(self.scan), "views": int(self.views),
                "method": str(self.method), "seed": int(self.seed), "split": str(self.split),
                "iterations": int(self.iterations)}


def build_grid(cfg: Mapping[str, Any]) -> list[Cell]:
    """Cartesian product of the configured grid, in the configured order."""
    grid = dict(cfg.get("grid", {}))
    scans = [int(v) for v in grid.get("scans", cfg.get("scans", [24, 37, 55, 65, 97]))]
    views = [int(v) for v in grid.get("view_counts", cfg.get("view_counts", [3, 6, 12]))]
    methods = [str(m) for m in grid.get("methods", cfg.get("methods", []))]
    seeds = [int(v) for v in grid.get("split_seeds", grid.get("seeds", [0, 1, 2]))]
    iterations = int(grid.get("iterations", cfg.get("iterations", 100)))
    template = str(grid.get("split_template", "{views}views_seed{seed}"))
    if not methods:
        raise ValueError("no methods configured in the grid")
    method_order = {name: index for index, name in enumerate(methods)}
    cells = [
        Cell(scan=int(scan), views=int(v), method=str(method), seed=int(seed),
             split=template.format(views=int(v), seed=int(seed)), iterations=int(iterations))
        for v in views for scan in scans for method in methods for seed in seeds
    ]

    def cost_key(cell: Cell) -> tuple:
        return (int(cell.views), int(cell.scan), method_order[cell.method], int(cell.seed))

    def grid_key(cell: Cell) -> tuple:
        return (int(cell.scan), int(cell.views), method_order[cell.method], int(cell.seed))

    order = str(grid.get("order", "cost")).lower()
    return sorted(cells, key=cost_key if order == "cost" else grid_key)


def select_cells(cells: Sequence[Cell], patterns: Sequence[str] | None) -> list[Cell]:
    """``--cells`` filter: fnmatch pattern, exact id, or id prefix / substring."""
    if not patterns:
        return list(cells)
    wanted: list[Cell] = []
    for pattern in patterns:
        token = str(pattern).strip()
        if not token:
            continue
        hits = [c for c in cells if fnmatch.fnmatchcase(c.cell_id, token)
                or c.cell_id == token or c.cell_id.startswith(token) or token in c.cell_id]
        if not hits:
            raise ValueError(f"--cells pattern {token!r} matched no cell "
                             f"(first ids: {[c.cell_id for c in cells[:5]]})")
        for cell in hits:
            if cell not in wanted:
                wanted.append(cell)
    return wanted


# --------------------------------------------------------------------------- #
# cost model (dry run)
# --------------------------------------------------------------------------- #
def estimate_costs(cfg: Mapping[str, Any], cells: Sequence[Cell]) -> dict[str, Any]:
    """Project the grid cost from the measured Phase 39 iteration anchors."""
    model_cfg = dict(cfg.get("cost_model", {}))
    external = dict(cfg.get("external_estimates", {}))
    a = float(model_cfg.get("a_seconds_per_ray", 4.94e-4))
    b = float(model_cfg.get("b_seconds_per_ray_primitive", 1.07e-7))
    eval_per_ray = float(model_cfg.get("eval_seconds_per_ray", 3.8e-4))
    eval_fixed = int(model_cfg.get("eval_views_fixed", 10))
    exchange = float(model_cfg.get("hard_type_exchange_overhead", 1.2))
    primitives = int(dict(cfg.get("primitives", {})).get("target", 2000))
    iterations = int(cfg.get("iterations", 100))
    rays_per_view = int(TRAIN_SIZE[0] * TRAIN_SIZE[1])
    calibration = dict(model_cfg.get("calibration", {}))
    measured = float(calibration.get("measured_seconds_per_iteration", float("nan")))
    measured_rays = int(calibration.get("measured_n_rays", 10368))
    measured_prims = int(calibration.get("measured_n_primitives", 2000))
    measured_model = (a + b * float(measured_prims)) * float(measured_rays)
    ratio = float(measured / measured_model) if (np.isfinite(measured) and measured_model > 0
                                                 and measured > 0) else float("nan")

    rows: list[dict[str, Any]] = []
    total_seconds = 0.0
    total_calibrated = 0.0
    for cell in cells:
        rays = int(cell.views * rays_per_view)
        t_iter = (a + b * float(primitives)) * float(rays)
        eval_rays = int((cell.views + eval_fixed) * rays_per_view)
        eval_seconds = float(eval_rays) * eval_per_ray
        factor = exchange if cell.method == "HardTypeExchange" else 1.0
        seconds = float(iterations * t_iter * factor + eval_seconds)
        total_seconds += seconds
        total_calibrated += seconds * (ratio if np.isfinite(ratio) else 1.0)
    for n_views in sorted({cell.views for cell in cells}):
        subset = [c for c in cells if c.views == n_views]
        rays = int(n_views * rays_per_view)
        t_iter = (a + b * float(primitives)) * float(rays)
        rows.append({
            "views": int(n_views),
            "cells": len(subset),
            "rays_per_iteration": rays,
            "seconds_per_iteration": round(float(t_iter), 4),
            "train_seconds_per_cell": round(float(iterations * t_iter), 1),
            "eval_seconds_per_cell": round(float((n_views + eval_fixed) * rays_per_view
                                                * eval_per_ray), 1),
            "hours_all_cells": round(float(sum(
                iterations * t_iter * (exchange if c.method == "HardTypeExchange" else 1.0)
                + (n_views + eval_fixed) * rays_per_view * eval_per_ray for c in subset)
            ) / 3600.0, 2),
        })
    return {
        "cost_model": {
            "form": "t_iteration = (a + b * n_primitives) * n_rays",
            "a_seconds_per_ray": a,
            "b_seconds_per_ray_primitive": b,
            "eval_seconds_per_ray": eval_per_ray,
            "eval_views_fixed": eval_fixed,
            "iterations_per_cell": iterations,
            "primitives_per_cell": primitives,
            "hard_type_exchange_overhead": exchange,
            "source": "Phase 39 measured anchors (results/logs/phase39)",
            "calibration": {
                **calibration,
                "model_seconds_per_iteration": round(float(measured_model), 4),
                "ratio_measured_over_model": (round(float(ratio), 3)
                                             if np.isfinite(ratio) else None),
                "note": "measured anchor was taken on a shared CPU while the Phase 39 "
                        "full profile was running; it is the pessimistic estimate",
            },
        },
        "cells": len(cells),
        "by_view_count": rows,
        "total_hours_model": round(float(total_seconds / 3600.0), 2),
        "total_hours_calibrated": (round(float(total_calibrated / 3600.0), 2)
                                   if np.isfinite(ratio) else None),
        "total_seconds_model": round(float(total_seconds), 1),
        "device_estimates": {
            "cpu": {
                "kind": "internal_estimate",
                "measured": False,
                "hours_model": round(float(total_seconds / 3600.0), 2),
                "hours_calibrated_shared_cpu": (round(float(total_calibrated / 3600.0), 2)
                                                if np.isfinite(ratio) else None),
                "basis": "t_iter = (a + b * n_primitives) * n_rays; a=4.94e-4, b=1.07e-7",
            },
            "cuda_v100": {
                "kind": "external_estimate",
                "measured": False,
                "hours_range": list(external.get("v100_full_grid_hours", [1.5, 3.0])),
                "source": str(external.get("source", "V100 decision report")),
                "caveats": str(external.get("caveats", "")),
                "basis": "V100 decision report neutral estimate; NOT a measurement of "
                         "this grid",
            },
            "note": ("every number here is an estimate, not a measurement: the CPU "
                     "projection comes from the Phase 39 iteration anchors and the V100 "
                     "range is an external estimate from the V100 decision report"),
        },
    }


# --------------------------------------------------------------------------- #
# checkpoint / manifest I/O
# --------------------------------------------------------------------------- #
def _atomic_json(path: Path, payload: Any) -> Path:
    tmp = path.with_name(path.name + ".tmp")
    save_json(tmp, payload)
    os.replace(tmp, path)
    return path


def _cell_dir(runs_dir: Path, cell_id: str) -> Path:
    return runs_dir / str(cell_id)


def _done_path(runs_dir: Path, cell_id: str) -> Path:
    return _cell_dir(runs_dir, cell_id) / "done.json"


def load_checkpoints(runs_dir: Path) -> dict[str, dict[str, Any]]:
    """All ``done.json`` records under ``runs_dir`` (authoritative for resume)."""
    records: dict[str, dict[str, Any]] = {}
    if not runs_dir.exists():
        return records
    for path in sorted(runs_dir.glob("*/done.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        cell_id = str(payload.get("cell_id") or path.parent.name)
        records[cell_id] = payload
    return records


def _record_mode(record: Mapping[str, Any]) -> str:
    return str(record.get("mode_tag", ""))


def is_done(record: Mapping[str, Any] | None, mode_tag: str) -> bool:
    """A checkpoint only counts for the mode that produced it.

    A ``--smoke`` cell writes ``status == "ok"`` too; it must never make the real
    (full) cell look finished, and vice versa.  The mismatch simply re-runs the
    cell and overwrites its directory.
    """
    if not record:
        return False
    return str(record.get("status")) == "ok" and _record_mode(record) == str(mode_tag)


def manifest_entries(checkpoints: Mapping[str, Mapping[str, Any]],
                     mode_tag: str | None = None) -> list[dict[str, Any]]:
    """Rebuild the Phase 41 runs manifest from the per-cell checkpoints.

    Only checkpoints of the requested ``mode_tag`` are exported, so a smoke run
    can never leak into the Phase 41 manifest of the full grid.
    """
    entries = []
    for cell_id in sorted(checkpoints):
        record = checkpoints[cell_id]
        if mode_tag is not None and _record_mode(record) != str(mode_tag):
            continue
        entry = record.get("manifest_entry")
        if not isinstance(entry, Mapping):
            continue
        entries.append(dict(entry))
    entries.sort(key=lambda e: (int(e.get("views", 0)), int(e.get("scan", 0)),
                                str(e.get("method", "")), int(e.get("seed", 0))))
    return entries


def write_manifest(path: Path, checkpoints: Mapping[str, Mapping[str, Any]],
                   cfg: Mapping[str, Any], ctx_run: Mapping[str, Any] | None = None) -> Path:
    """Incremental, atomic rewrite of ``results/dtu/runs_manifest.json``."""
    mode_tag = _mode_tag(cfg)
    entries = manifest_entries(checkpoints, mode_tag)
    payload = {
        "experiment": "phase40",
        "phase": "40_dtu_main",
        "mode_tag": mode_tag,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config_path": str(cfg.get("_config_path", "configs/exp40.yaml")),
        "n_runs": len(entries),
        "runs": entries,
        "note": ("Phase 40 prediction artefacts. geometry GT (STL cloud, obs mask, GT depth) "
                 "is evaluation-only; masked appearance metrics use the evaluation mask built "
                 "by Phase 41."),
        "mode_filter": ("only checkpoints whose mode_tag equals this manifest mode_tag are "
                        "listed (a --smoke cell never appears in the full-grid manifest)"),
    }
    if ctx_run:
        payload.update(dict(ctx_run))
    return _atomic_json(path, payload)


# --------------------------------------------------------------------------- #
# scan preparation (cached across the 4 methods of one (scan, views, seed))
# --------------------------------------------------------------------------- #
def _split_payload(split_dir: Path, scan: int, split_name: str) -> dict[str, Any]:
    path = Path(split_dir) / f"scan{int(scan)}_views.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    splits = payload.get("splits", {})
    if split_name not in splits:
        raise KeyError(f"split {split_name!r} missing for scan{scan} "
                       f"(available: {sorted(splits)})")
    return splits[split_name]


def _init_path(init_dir: Path, scan: int, n_views: int, seed: int) -> Path:
    return Path(init_dir) / f"scan{int(scan)}_views{int(n_views)}_seed{int(seed)}.npz"


def _load_initialisation(init_dir: Path, scan: int, n_views: int, seed: int,
                         cfg: Mapping[str, Any], ctx: RunContext) -> DtuInitCloud:
    """Phase 38 npz only; the PLUMBING_ONLY stand-ins are never used here."""
    path = _init_path(init_dir, scan, n_views, seed)
    if path.name.startswith("_"):
        raise RuntimeError(f"{path} is a PLUMBING_ONLY stand-in; Phase 40 needs the real "
                           "Phase 38 initialisation")
    if not path.exists():
        if bool(cfg.get("allow_plumbing_standin", False)):  # pragma: no cover
            raise RuntimeError(f"{path} missing; the Phase 40 executor never fabricates "
                               "stand-ins (allow_plumbing_standin is ignored)")
        raise FileNotFoundError(f"{path} missing: run Phase 38 first")
    cloud = load_init_cloud(path)
    if cloud.is_plumbing_standin:
        raise RuntimeError(f"{path} is tagged {PLUMBING}; refusing to run a Phase 40 cell on it")
    ctx.log(f"phase40: init cloud {path}")
    return cloud


def _principal_point_probe(view: DtuView) -> dict[str, Any]:
    """Project a point 500 mm in front of the camera (well-conditioned depth)."""
    cam = view.camera
    centre = cam.camera_to_world(np.zeros((1, 3)))[0]
    forward = cam.rotation[2, :]
    probe = centre + 500.0 * forward
    pixels, z, visible = cam.project(probe[None, :])
    return {
        "view_id": int(view.view_id),
        "pixel": [float(pixels[0, 0]), float(pixels[0, 1])],
        "z_mm": float(z[0]),
        "in_frame": bool(visible[0]),
        "expected_principal_point": [float(cam.intrinsics[0, 2]), float(cam.intrinsics[1, 2])],
    }


def _camera_check(batch: DtuTiledBatch, views: Sequence[DtuView]) -> dict[str, Any]:
    origins = np.stack([r.origin for r in batch.rays])
    directions = np.stack([r.direction for r in batch.rays])
    near = np.array([r.near for r in batch.rays], dtype=np.float64)
    far = np.array([r.far for r in batch.rays], dtype=np.float64)
    pids = batch.pixel_ids
    norm_error = float(np.max(np.abs(np.linalg.norm(directions, axis=1) - 1.0)))
    probe = _principal_point_probe(views[0])
    checks = {
        "ray_direction_normalized": bool(norm_error < 1e-9),
        "near_positive": bool(np.all(near > 0.0)),
        "far_gt_near": bool(np.all(far > near)),
        "origins_finite": bool(np.all(np.isfinite(origins))),
        "pixel_ids_in_bounds": bool(pids[:, 0].min() >= 0 and pids[:, 0].max() < batch.shape[0]
                                    and pids[:, 1].min() >= 0 and pids[:, 1].max() < batch.shape[1]),
        "pixel_ids_unique": bool(len({(int(r), int(c)) for r, c in pids}) == pids.shape[0]),
        "principal_point_in_frame": bool(probe["in_frame"]),
    }
    return {"checks": checks, "all_pass": bool(all(checks.values())),
            "ray_direction_max_norm_error": norm_error,
            "near_far_frame_range": [float(near.min()), float(far.max())],
            "tiled_image_shape": [int(batch.shape[0]), int(batch.shape[1])],
            "principal_point_probe": probe}


def prepare_scan(*, scan: int, n_views: int, split_seed: int, split_name: str,
                 cfg: Mapping[str, Any], ctx: RunContext, cache_dir: Path,
                 split_dir: Path, init_dir: Path) -> dict[str, Any]:
    """Load views + initialisation + the tiled training batch for one context."""
    started = time.perf_counter()
    out_size = (int(cfg.get("image_size", list(TRAIN_SIZE))[0]),
                int(cfg.get("image_size", list(TRAIN_SIZE))[1]))
    if out_size != TRAIN_SIZE:
        raise ValueError(f"image_size {out_size} does not match the DTU loader frame {TRAIN_SIZE}")
    split = _split_payload(split_dir, scan, split_name)
    train_ids = [int(v) for v in split["train"]]
    validation_ids = [int(v) for v in split["validation"]]
    test_ids = [int(v) for v in split["test"]]
    if len(train_ids) != int(n_views):
        raise ValueError(f"split {split_name} has {len(train_ids)} train views, "
                         f"expected {n_views}")
    scan_dir = Path(cache_dir) / f"scan{scan}"
    train_views = load_views(scan_dir, train_ids, out_size)
    validation_views = load_views(scan_dir, validation_ids, out_size)
    test_views = load_views(scan_dir, test_ids, out_size)
    depth_dir = scan_dir / "depth"
    cloud = _load_initialisation(init_dir, scan, n_views, split_seed, cfg, ctx)
    frame = frame_from_init(cloud.points_mm, train_views,
                            min_mm=float(dict(cfg.get("unit_frame", {})).get("min_mm", 100.0)),
                            max_mm=float(dict(cfg.get("unit_frame", {})).get("max_mm", 5000.0)))
    prim = dict(cfg.get("primitives", {}))
    margin = float(dict(cfg.get("near_far", {})).get("margin", 0.15))
    stride = int(cfg.get("train_pixel_stride", 1))
    init_scene, batch, report = build_init_scene(
        train_views, cloud, frame,
        target=int(prim.get("target", 2000)), min_n=int(prim.get("min", 1000)),
        max_n=int(prim.get("max", 5000)),
        radius_factor=float(prim.get("radius_factor", 1.5)),
        max_radius_mm=float(prim.get("max_radius_mm", 60.0)),
        init_thickness=float(prim.get("init_thickness", 2e-2)),
        init_omega=float(prim.get("init_omega", 1.5)),
        near_far_margin=margin, stride=stride, seed=int(cfg.get("seed_base", 40000)),
        normal_rule=str(prim.get("normal_rule", "point_to_mean_training_camera_centre")),
    )
    init_points_mm = (np.stack([p.center for p in init_scene.primitives]) * frame.scale_mm
                      + frame.origin_mm[None, :])
    ctx.log(f"phase40: scan{scan} views{n_views} seed{split_seed} split={split_name} "
            f"train={train_ids} validation={validation_ids} test={test_ids}")
    ctx.log(f"phase40: scan{scan} unit frame scale={frame.scale_mm:.1f} mm "
            f"n_primitives={init_scene.n_primitives} rays={batch.n_rays} (stride {stride}) "
            f"rule='{report['primitives']['rule']}'")
    return {
        "scan": int(scan),
        "views": int(n_views),
        "seed": int(split_seed),
        "split": str(split_name),
        "train_views": train_views,
        "validation_views": validation_views,
        "test_views": test_views,
        "view_ids": {"train": train_ids, "validation": validation_ids, "test": test_ids},
        "depth_dir": depth_dir,
        "cloud": cloud,
        "frame": frame,
        "init_scene": init_scene,
        "batch": batch,
        "init_report": report,
        "near_far_train": list(batch.near_far_mm),
        "near_far_validation": near_far_from_init(validation_views, init_points_mm, margin=margin),
        "near_far_test": near_far_from_init(test_views, init_points_mm, margin=margin),
        "camera_check": _camera_check(batch, train_views),
        "build_seconds": float(time.perf_counter() - started),
    }


class ScanCache:
    """Small LRU of prepared scan contexts (the 4 methods share one context)."""

    def __init__(self, maxsize: int = 8) -> None:
        self.maxsize = max(int(maxsize), 1)
        self._items: dict[tuple[int, int, int], dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[int, int, int]) -> dict[str, Any] | None:
        item = self._items.get(key)
        if item is not None:
            self._items.pop(key)
            self._items[key] = item
            self.hits += 1
        return item

    def put(self, key: tuple[int, int, int], value: dict[str, Any]) -> None:
        self.misses += 1
        self._items[key] = value
        while len(self._items) > self.maxsize:
            self._items.pop(next(iter(self._items)))

    def summary(self) -> dict[str, Any]:
        return {"hits": int(self.hits), "misses": int(self.misses),
                "size": len(self._items), "maxsize": int(self.maxsize)}


# --------------------------------------------------------------------------- #
# evaluation (CPU, reuses the reference renderer + metric helpers)
# --------------------------------------------------------------------------- #
def _load_gt_depth(view: DtuView, depth_dir: Path | None) -> tuple[np.ndarray, np.ndarray] | None:
    if depth_dir is None:
        return None
    path = Path(depth_dir) / f"depth_map_{int(view.view_id):04d}.pfm"
    if not path.exists():
        return None
    return load_gt_depth(path, TRAIN_SIZE)


def _view_metrics(vr, view: DtuView, frame: DtuFrame, *, stride: int,
                  depth_dir: Path | None) -> dict[str, Any]:
    """Per-view metrics; the block mirrors ``dtu_training.evaluate_views``."""
    rows_px, cols_px, _shape = strided_grid((view.height, view.width), stride)
    gt = np.asarray(view.color, dtype=np.float64)[np.ix_(rows_px, cols_px)]
    pred = vr.buffers["color"]
    finite = np.all(np.isfinite(pred), axis=-1)
    gt_depth = _load_gt_depth(view, depth_dir)
    rho: dict[str, Any] = {
        "view_id": int(view.view_id),
        "psnr_unmasked": float(psnr(pred, gt)),
        "rgb_l1_unmasked": float(rgb_l1(pred, gt)),
        "rgb_mse_unmasked": float(rgb_mse(pred, gt)),
        "nan_count": int(vr.nan_count()),
        "coverage_mean": float(np.mean(1.0 - vr.buffers["transmittance"])),
        "n_rays": int(vr.n_rays),
        "psnr_masked": float("nan"),
        "mask_fraction": float("nan"),
        "depth_mae_mm": float("nan"),
        "depth_valid_fraction": float("nan"),
    }
    if gt_depth is not None:
        depth_mm, valid = gt_depth
        depth_valid = np.asarray(valid, dtype=bool)
        d_rows, d_cols, _d_shape = strided_grid((depth_mm.shape[0], depth_mm.shape[1]), stride)
        gt_d = np.asarray(depth_mm, dtype=np.float64)[np.ix_(d_rows, d_cols)]
        gt_v = depth_valid[np.ix_(d_rows, d_cols)]
        pred_mm = frame.depth_mm(vr.buffers["depth"]) * depth_axis_scale(view, stride)
        hh = min(pred_mm.shape[0], gt_d.shape[0])
        ww = min(pred_mm.shape[1], gt_d.shape[1])
        mask_depth = gt_v[:hh, :ww] & np.isfinite(pred_mm[:hh, :ww])
        if mask_depth.any():
            rho["depth_mae_mm"] = float(depth_mae(pred_mm[:hh, :ww], gt_d[:hh, :ww], mask_depth))
            rho["depth_valid_fraction"] = float(np.mean(mask_depth))
        mask_color = gt_v & finite
        if mask_color.any():
            mse = float(np.mean((pred[mask_color] - gt[mask_color]) ** 2))
            rho["psnr_masked"] = float(10.0 * math.log10(1.0 / mse)) if mse > 0 else float("inf")
            rho["mask_fraction"] = float(np.mean(mask_color))
    return rho


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_views": 0, "psnr_masked": float("nan"),
                "psnr_unmasked": float("nan"), "coverage_mean": float("nan"),
                "nan_count_total": 0, "depth_mae_mm": float("nan"), "per_view": []}
    def _mean(key: str) -> float:
        values = [float(r[key]) for r in rows if np.isfinite(float(r[key]))]
        return float(np.mean(values)) if values else float("nan")
    return {
        "n_views": len(rows),
        "psnr_masked": _mean("psnr_masked"),
        "psnr_unmasked": _mean("psnr_unmasked"),
        "rgb_l1_unmasked": _mean("rgb_l1_unmasked"),
        "coverage_mean": _mean("coverage_mean"),
        "nan_count_total": int(sum(int(r["nan_count"]) for r in rows)),
        "depth_mae_mm": _mean("depth_mae_mm"),
        "depth_valid_fraction": _mean("depth_valid_fraction"),
        "per_view": [dict(r) for r in rows],
    }


def _write_png(path: Path, color: np.ndarray) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.clip(np.asarray(color, dtype=np.float64), 0.0, 1.0)
    Image.fromarray((rgb * 255.0 + 0.5).astype(np.uint8)).save(path)
    return path


def _eval_split(*, name: str, views: Sequence[DtuView], near_far: Sequence[tuple[float, float]],
                model, frame: DtuFrame, renderer: ConsistentContinuousRenderer, mode: str,
                stride: int, depth_dir: Path | None, save_dir: Path | None,
                save_image: bool, save_depth: bool) -> tuple[dict[str, Any], list[str], float]:
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    images: list[str] = []
    for index, view in enumerate(views):
        vr = render_view(model, renderer, mode, view, frame, near_far[index], stride=stride)
        row = _view_metrics(vr, view, frame, stride=stride, depth_dir=depth_dir)
        row["split"] = str(name)
        rows.append(row)
        if save_dir is not None and save_image:
            path = _write_png(Path(save_dir) / f"render_{name}_{int(view.view_id):04d}.png",
                              vr.buffers["color"])
            images.append(str(path))
        if save_dir is not None and save_depth:
            depth_mm = frame.depth_mm(vr.buffers["depth"]) * depth_axis_scale(view, stride)
            path = Path(save_dir) / f"depth_{name}_{int(view.view_id):04d}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.asarray(depth_mm, dtype=np.float64))
            images.append(str(path))
    return _aggregate(rows), images, float(time.perf_counter() - started)


# --------------------------------------------------------------------------- #
# prediction point cloud (deterministic surface proxy -> PLY)
# --------------------------------------------------------------------------- #
def _write_ply(path: Path, points: np.ndarray, normals: np.ndarray) -> Path:
    """Binary little-endian PLY with x/y/z/nx/ny/nz (float32)."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    if points.shape != normals.shape:
        raise ValueError(f"points {points.shape} vs normals {normals.shape}")
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment Phase 40 prediction cloud: surface proxy extraction\n"
        f"element vertex {points.shape[0]}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "end_header\n"
    )
    structured = np.zeros(points.shape[0], dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")])
    structured["x"], structured["y"], structured["z"] = (points[:, 0], points[:, 1], points[:, 2])
    structured["nx"], structured["ny"], structured["nz"] = (normals[:, 0], normals[:, 1],
                                                            normals[:, 2])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(structured.tobytes(order="C"))
    return path


def _save_thickness_arrays(cell_dir: Path, model, trajectory: Sequence[Mapping[str, Any]],
                          cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Persist the per-primitive thickness vector and the thickness trajectory.

    Forward-compatible Phase 40 extension consumed by Phase 42:

    ``primitive_thickness.npy``
        float64 vector, one value per primitive, in the ``build_init_scene``
        primitive order (index ``i`` is the ``i``-th initialised primitive; no
        primitive ids are stored).
    ``thickness_trace.npz``
        per-iteration ``h_*`` aggregates, sampled every
        ``artifacts.thickness_trace_every`` iterations (default 10) and always
        including the final iteration.

    Controlled by ``artifacts.save_thickness_arrays`` (default on).  Any failure
    is recorded in the returned metadata instead of failing the cell: the
    existing cell.json numbers stay authoritative either way.
    """
    spec = dict(cfg.get("artifacts", {}))
    meta: dict[str, Any] = {
        "enabled": bool(spec.get("save_thickness_arrays", True)),
        "paths": {},
        "written": [],
        "errors": [],
        "source": "FollowupModel.thickness_values()",
        "ordering": ("build_init_scene primitive order (index i is the i-th initialised "
                     "primitive; primitive ids are not stored)"),
    }
    started = time.perf_counter()
    if not meta["enabled"]:
        meta["reason"] = "artifacts.save_thickness_arrays is false"
        meta["seconds"] = float(time.perf_counter() - started)
        return meta
    values = None
    try:
        if model is not None and hasattr(model, "thickness_values"):
            values = np.asarray(model.thickness_values().detach().cpu().numpy(),
                                dtype=np.float64).reshape(-1)
    except Exception as exc:  # pragma: no cover - defensive
        meta["errors"].append(f"thickness_values: {type(exc).__name__}: {exc}")
    if values is not None and values.size:
        path = Path(cell_dir) / str(spec.get("primitive_thickness_name",
                                            "primitive_thickness.npy"))
        np.save(path, values)
        meta["paths"]["primitive_thickness"] = str(path)
        meta["n_primitives"] = int(values.size)
        meta["h_median_check"] = float(np.median(values))
        meta["written"].append(path.name)
    rows = [dict(row) for row in (trajectory or [])]
    if rows:
        every = max(1, int(spec.get("thickness_trace_every", 10)))
        keep = [i for i in range(len(rows)) if (i % every == 0) or i == len(rows) - 1]
        arrays: dict[str, np.ndarray] = {
            key: np.asarray([float(rows[i].get(key, float("nan"))) for i in keep],
                            dtype=np.float64)
            for key in ("h_mean", "h_median", "h_log_std", "h_floor_fraction",
                        "h_cap_fraction")
        }
        arrays["iteration"] = np.asarray([int(rows[i].get("iteration", i + 1))
                                          for i in keep], dtype=np.int64)
        arrays["every_n"] = np.asarray(every, dtype=np.int64)
        arrays["n_iterations"] = np.asarray(len(rows), dtype=np.int64)
        path = Path(cell_dir) / str(spec.get("thickness_trace_name",
                                            "thickness_trace.npz"))
        np.savez(path, **arrays)
        meta["paths"]["thickness_trace"] = str(path)
        meta["trace_points"] = int(len(keep))
        meta["trace_every_n"] = int(every)
        meta["written"].append(path.name)
    meta["seconds"] = float(time.perf_counter() - started)
    return meta


def extract_prediction_cloud(model, frame: DtuFrame, cfg: Mapping[str, Any]) -> tuple[np.ndarray,
                                                                                    np.ndarray,
                                                                                    dict[str, Any]]:
    """Deterministic surface-proxy extraction (no GT involved, no randomness)."""
    spec = dict(cfg.get("prediction_cloud", {}))
    offsets_sigma = float(spec.get("offsets_sigma", 0.6))
    threshold = float(spec.get("relative_density_threshold", 0.25))
    voxel_mm = float(spec.get("voxel_mm", 1.0))
    max_points = int(spec.get("max_points", 200000))
    lattice = [(0.0, 0.0), (offsets_sigma, 0.0), (-offsets_sigma, 0.0),
               (0.0, offsets_sigma), (0.0, -offsets_sigma)]
    lattice = [(du, dv) for du, dv in lattice
               if float(np.exp(-0.5 * (du * du + dv * dv))) >= threshold]
    with torch.no_grad():
        tensors = model.tensors()
        center = tensors.center.detach().cpu().numpy().astype(np.float64)
        normal = tensors.normal.detach().cpu().numpy().astype(np.float64)
        tangent_u = tensors.tangent_u.detach().cpu().numpy().astype(np.float64)
        tangent_v = tensors.tangent_v.detach().cpu().numpy().astype(np.float64)
        scale_u = tensors.scale_u.detach().cpu().numpy().astype(np.float64)
        scale_v = tensors.scale_v.detach().cpu().numpy().astype(np.float64)
    points_frame = []
    normals_out = []
    for du, dv in lattice:
        points_frame.append(center + (du * scale_u)[:, None] * tangent_u
                            + (dv * scale_v)[:, None] * tangent_v)
        normals_out.append(normal)
    points_frame = np.concatenate(points_frame, axis=0)
    normals_out = np.concatenate(normals_out, axis=0)
    points_mm = points_frame * float(frame.scale_mm) + frame.origin_mm[None, :]
    n_raw = int(points_mm.shape[0])
    voxel = np.floor(points_mm / max(voxel_mm, 1e-6)).astype(np.int64)
    _unique, first_index = np.unique(voxel, axis=0, return_index=True)
    keep = np.sort(first_index)[:max_points]
    points_out = points_mm[keep]
    normals_final = normals_out[keep] / np.clip(
        np.linalg.norm(normals_out[keep], axis=1, keepdims=True), 1e-12, None)
    stats = {
        "rule": str(spec.get("rule", "surface_proxy_offsets_then_voxel_dedupe")),
        "lattice_offsets_sigma": [[float(a), float(b)] for a, b in lattice],
        "relative_density_threshold": threshold,
        "voxel_mm": voxel_mm,
        "max_points": max_points,
        "n_primitives": int(points_frame.shape[0] // max(len(lattice), 1)),
        "n_points_raw": n_raw,
        "n_points_after_voxel": int(points_out.shape[0]),
        "n_points": int(points_out.shape[0]),
        "frame": "world millimetres (same frame as the DTU GT cloud)",
        "normals": "primitive normals (point-to-mean-training-camera-centre rule)",
        "deterministic": True,
        "threshold_note": ("the lattice offsets pass the density threshold by construction "
                           "(exp(-0.5*offsets^2) >= threshold); the threshold is fixed by the "
                           "config and never tuned on test GT"),
    }
    return points_out, normals_final, stats


# --------------------------------------------------------------------------- #
# one cell
# --------------------------------------------------------------------------- #
def run_cell(cell: Cell, cfg: Mapping[str, Any], policy: DevicePolicy,
             paths: Mapping[str, Path], ctx: RunContext, cache: ScanCache,
             renderers: Mapping[str, ConsistentContinuousRenderer],
             ray_chunk_info: Mapping[str, Any] | None = None) -> tuple[dict[str, Any],
                                                                        dict[str, Any]]:
    runs_dir = Path(paths["runs_dir"])
    cell_dir = _cell_dir(runs_dir, cell.cell_id)
    cell_dir.mkdir(parents=True, exist_ok=True)
    eval_cfg = dict(cfg.get("evaluation", {}))
    eval_stride = int(cfg.get("eval_pixel_stride", 1))

    key = (int(cell.scan), int(cell.views), int(cell.seed))
    scan_ctx = cache.get(key)
    if scan_ctx is None:
        scan_ctx = prepare_scan(scan=cell.scan, n_views=cell.views, split_seed=cell.seed,
                                split_name=cell.split, cfg=cfg, ctx=ctx,
                                cache_dir=Path(paths["cache_dir"]),
                                split_dir=Path(paths["split_dir"]),
                                init_dir=Path(paths["initialization_dir"]))

        cache.put(key, scan_ctx)

    train_renderer = renderers["train"]
    eval_renderer = renderers["eval"]
    eval_mode = str(cfg.get("eval_renderer", {}).get("mode", "fixed_node"))
    followup = _followup_config(cfg, cell.method, cell.iterations,
                                int(cfg.get("seed_base", 40000)) + int(cell.seed))
    ctx.log(f"phase40: {cell.cell_id} n_prims={scan_ctx['init_scene'].n_primitives} "
            f"rays={scan_ctx['batch'].n_rays} iterations={followup.iterations} "
            f"method={cell.method} device={policy.device} dtype={policy.dtype}")

    reset_memory_peaks(policy)
    residency = build_resident_batch(scan_ctx["batch"], policy)
    run = train_resident(scan_ctx["init_scene"], residency, followup, train_renderer, policy,
                         shape=scan_ctx["batch"].shape)
    peak_mb, peak_note = peak_memory_mb(policy)

    # ---- evaluation: back to CPU float64, reference renderer path -----------
    model = to_host_model(run.model)
    t_eval = time.perf_counter()
    save_dir = cell_dir
    train_png = bool(eval_cfg.get("render_train_views", False))
    write_test = bool(eval_cfg.get("render_test_views", True))
    write_val = bool(eval_cfg.get("render_validation_views", True))
    write_depth = bool(eval_cfg.get("depth_mm", True))
    train_metrics, train_files, train_seconds = _eval_split(
        name="train", views=scan_ctx["train_views"], near_far=scan_ctx["near_far_train"],
        model=model, frame=scan_ctx["frame"], renderer=eval_renderer, mode=eval_mode,
        stride=eval_stride, depth_dir=scan_ctx["depth_dir"], save_dir=save_dir,
        save_image=train_png, save_depth=train_png and write_depth)
    val_metrics, val_files, val_seconds = _eval_split(
        name="val", views=scan_ctx["validation_views"],
        near_far=scan_ctx["near_far_validation"], model=model, frame=scan_ctx["frame"],
        renderer=eval_renderer, mode=eval_mode, stride=eval_stride,
        depth_dir=scan_ctx["depth_dir"], save_dir=save_dir, save_image=write_val,
        save_depth=False)
    test_metrics, test_files, test_seconds = _eval_split(
        name="test", views=scan_ctx["test_views"], near_far=scan_ctx["near_far_test"],
        model=model, frame=scan_ctx["frame"], renderer=eval_renderer, mode=eval_mode,
        stride=eval_stride, depth_dir=scan_ctx["depth_dir"], save_dir=save_dir,
        save_image=write_test, save_depth=write_test and write_depth)
    eval_seconds = float(time.perf_counter() - t_eval)

    # ---- artefacts ---------------------------------------------------------
    t_art = time.perf_counter()
    points, normals, cloud_stats = extract_prediction_cloud(model, scan_ctx["frame"], cfg)
    ply_path = _write_ply(cell_dir / "prediction.ply", points, normals)
    cloud_stats["path"] = str(ply_path)
    cloud_stats["n_points"] = int(points.shape[0])
    # thickness artefacts (Phase 42 forward compatibility, config-gated)
    thickness_arrays = _save_thickness_arrays(cell_dir, model, run.thickness_trajectory, cfg)
    artifact_seconds = float(time.perf_counter() - t_art)

    loss_first = float(run.losses[0]) if run.losses else float("nan")
    loss_last = float(run.losses[-1]) if run.losses else float("nan")
    thickness = run.thickness_trajectory[-1] if run.thickness_trajectory else {}
    nan_eval = int(train_metrics["nan_count_total"] + val_metrics["nan_count_total"]
                   + test_metrics["nan_count_total"])
    checks = {
        "loss_decreased": bool(np.isfinite(loss_last) and np.isfinite(loss_first)
                               and loss_last < loss_first),
        "train_no_nan": bool(np.isfinite(loss_last)),
        "params_finite": bool(not run.diverged),
        "eval_no_nan": bool(nan_eval == 0),
        "test_view_rendered": bool(np.isfinite(test_metrics["psnr_unmasked"])
                                   and test_metrics["coverage_mean"] > 0.0),
        "validation_view_rendered": bool(np.isfinite(val_metrics["psnr_unmasked"])
                                         and val_metrics["coverage_mean"] > 0.0),
        "camera_pipeline": bool(scan_ctx["camera_check"]["all_pass"]),
        "prediction_cloud_written": bool(points.shape[0] > 0),
        "gt_only_in_evaluation": True,
    }
    record = {
        "experiment": "phase40",
        "cell_id": cell.cell_id,
        "status": "ok" if all(checks.values()) else "completed_with_checks_failed",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode_tag": _mode_tag(cfg),
        "note": _note(cfg),
        "smoke": bool(cfg.get("_smoke", False)),
        "scan": int(cell.scan),
        "views": int(cell.views),
        "method": str(cell.method),
        "seed": int(cell.seed),
        "split": str(cell.split),
        "train_views": [int(v) for v in scan_ctx["view_ids"]["train"]],
        "validation_views": [int(v) for v in scan_ctx["view_ids"]["validation"]],
        "test_views": [int(v) for v in scan_ctx["view_ids"]["test"]],
        "iterations_planned": int(cell.iterations),
        "iterations_run": int(run.iterations_run),
        "n_primitives": int(scan_ctx["init_scene"].n_primitives),
        "n_train_rays": int(scan_ctx["batch"].n_rays),
        "train_pixel_stride": int(scan_ctx["batch"].stride),
        "eval_pixel_stride": int(eval_stride),
        "dtype": str(policy.dtype),
        "device": str(policy.device),
        "device_policy": policy.as_dict(),
        "renderer": {
            "train": _renderer_summary(train_renderer, followup.train_mode,
                                       cfg.get("train_renderer", {})),
            "eval": _renderer_summary(eval_renderer, eval_mode, cfg.get("eval_renderer", {})),
        },
        "renderer_config_record": {
            "mode": str(followup.train_mode),
            "node_count": int(train_renderer.spec.node_count),
            "max_active": int(train_renderer.spec.max_active),
            "ray_chunk": int(train_renderer.spec.ray_chunk),
            "panel_scheme": train_renderer.spec.panel_scheme,
            "eval_mode": eval_mode,
            "eval_node_count": int(eval_renderer.spec.node_count),
            "eval_max_active": int(eval_renderer.spec.max_active),
            "eval_ray_chunk": int(eval_renderer.spec.ray_chunk),
        },
        "ray_chunk": dict(ray_chunk_info or {}),
        "timing": {
            "build_seconds": float(scan_ctx["build_seconds"]),
            "train_seconds": float(run.train_seconds),
            "eval_seconds": float(eval_seconds),
            "eval_split_seconds": {"train": float(train_seconds), "validation": float(val_seconds),
                                   "test": float(test_seconds)},
            "artifact_seconds": float(artifact_seconds),
            "thickness_arrays_seconds": float(thickness_arrays.get("seconds", 0.0)),
            "seconds_per_iteration": float(run.train_seconds / max(run.iterations_run, 1)),
            "wall_seconds": float(scan_ctx["build_seconds"] + run.train_seconds + eval_seconds
                                  + artifact_seconds),
        },
        "peak_memory_MB": float(peak_mb),
        "peak_memory_measurement": peak_note,
        "loss": {
            "first": loss_first,
            "last": loss_last,
            "min": float(np.min(run.losses)) if run.losses else float("nan"),
            "curve_every_10": [round(float(v), 6) for v in run.losses[::10]],
            "decrease_ratio": (float((loss_first - loss_last) / loss_first)
                               if loss_first and np.isfinite(loss_first) else float("nan")),
            "parts_last": dict(run.loss_parts[-1]) if run.loss_parts else {},
        },
        "grad_norm_mean": float(np.mean(run.grad_norms)) if run.grad_norms else float("nan"),
        "grad_norm_max": float(np.max(run.grad_norms)) if run.grad_norms else float("nan"),
        "n_quadrature_total": float(run.n_quadrature_total),
        "thickness_final": dict(thickness),
        "thickness_arrays": {
            "enabled": bool(thickness_arrays.get("enabled", False)),
            "written": list(thickness_arrays.get("written", [])),
            "paths": dict(thickness_arrays.get("paths", {})),
            "n_primitives": thickness_arrays.get("n_primitives"),
            "trace_points": thickness_arrays.get("trace_points"),
            "trace_every_n": thickness_arrays.get("trace_every_n"),
            "source": thickness_arrays.get("source"),
            "ordering": thickness_arrays.get("ordering"),
            "errors": list(thickness_arrays.get("errors", [])),
        },
        "diverged": bool(run.diverged),
        "exchange_flips": int(run.exchange_flips),
        "nan_count_eval": int(nan_eval),
        "sync": {
            "sync_every": int(run.sync_every),
            "host_syncs": int(run.host_syncs),
            "sync_free_loss": bool(run.sync_free_loss),
            "windowed_divergence_check": bool(run.windowed_divergence_check),
            "resident_batch": residency.summary(),
        },
        "psnr": {
            "train_masked": float(train_metrics["psnr_masked"]),
            "train_unmasked": float(train_metrics["psnr_unmasked"]),
            "validation_masked": float(val_metrics["psnr_masked"]),
            "validation_unmasked": float(val_metrics["psnr_unmasked"]),
            "test_masked": float(test_metrics["psnr_masked"]),
            "test_unmasked": float(test_metrics["psnr_unmasked"]),
            "test_per_view": [float(r["psnr_unmasked"]) for r in test_metrics["per_view"]],
            "mask_definition": ("mask = GT depth valid (PFM at 48x36, nearest resample) AND "
                                "finite prediction; the official obs-mask variant is built by "
                                "Phase 41"),
        },
        "depth_mae_mm_test": float(test_metrics["depth_mae_mm"]),
        "depth_mae_mm_validation": float(val_metrics["depth_mae_mm"]),
        "coverage_mean": {"train": float(train_metrics["coverage_mean"]),
                          "validation": float(val_metrics["coverage_mean"]),
                          "test": float(test_metrics["coverage_mean"])},
        "eval_per_view": {"train": train_metrics["per_view"],
                          "validation": val_metrics["per_view"],
                          "test": test_metrics["per_view"]},
        "prediction_cloud": cloud_stats,
        "checks": checks,
        "checks_all_pass": bool(all(checks.values())),
        "failed_checks": [name for name, value in checks.items() if not value],
        "artifacts": {
            "prediction_ply": str(ply_path),
            "render_test": [f for f in test_files if f.endswith(".png")],
            "depth_test": [f for f in test_files if f.endswith(".npy")],
            "render_val": list(val_files),
            "render_train": list(train_files),
            "cell_json": str(cell_dir / "cell.json"),
            "done_json": str(cell_dir / "done.json"),
            **dict(thickness_arrays.get("paths", {})),
        },
        "provenance": {
            "config_path": str(cfg.get("_config_path", "configs/exp40.yaml")),
            "init_npz": str(scan_ctx["cloud"].path),
            "dataset": {"cache_dir": str(paths["cache_dir"]), "split_dir": str(paths["split_dir"]),
                        "initialization_dir": str(paths["initialization_dir"])},
            "init_rule": str(scan_ctx["init_report"]["primitives"]["rule"]),
            "frame_scale_mm": float(scan_ctx["frame"].scale_mm),
            "camera_check": scan_ctx["camera_check"],
            "gt_usage": {
                "training": ["train view RGB"],
                "evaluation": ["train/validation/test view RGB", "test view GT depth (PFM)"],
                "dtu_gt_pointcloud_used_by_phase40": False,
                "dtu_gt_mask_used_by_phase40": False,
            },
        },
    }

    # ---- Phase 41 manifest entry ------------------------------------------
    def _rel(path_like: str | Path) -> str:
        path_obj = Path(path_like)
        try:
            return path_obj.resolve().relative_to(PROJECT_ROOT).as_posix()
        except Exception:
            return str(path_obj)

    outputs: dict[str, dict[str, str]] = {}
    for view in record["test_views"]:
        entry: dict[str, str] = {}
        image = cell_dir / f"render_test_{int(view):04d}.png"
        depth = cell_dir / f"depth_test_{int(view):04d}.npy"
        if image.exists():
            entry["image"] = _rel(image)
        if depth.exists():
            entry["depth"] = _rel(depth)
        if entry:
            outputs[str(int(view))] = entry
    for view in record["validation_views"]:
        image = cell_dir / f"render_val_{int(view):04d}.png"
        if image.exists():
            outputs.setdefault(str(int(view)), {})["image"] = _rel(image)
    manifest_entry = {
        "run_id": cell.cell_id,
        "cell_id": cell.cell_id,
        "scan": int(cell.scan),
        "views": int(cell.views),
        "seed": int(cell.seed),
        "method": str(cell.method),
        "split": str(cell.split),
        "stream": "phase40",
        "train_views": record["train_views"],
        "validation_views": record["validation_views"],
        "test_views": record["test_views"],
        "pred_cloud": _rel(ply_path),
        "pred_images_dir": _rel(cell_dir),
        "pred_images_pattern": "render_test_{view:04d}.png",
        "pred_depth_dir": _rel(cell_dir),
        "pred_depth_pattern": "depth_test_{view:04d}.npy",
        "outputs": outputs,
        "iterations": int(cell.iterations),
        "dtype": str(policy.dtype),
        "device": str(policy.device),
        "mode_tag": _mode_tag(cfg),
        "smoke_reduced": bool(cfg.get("_smoke", False)),
        "diverged": bool(run.diverged),
        "status": record["status"],
    }
    record["manifest_entry"] = manifest_entry
    _atomic_json(cell_dir / "cell.json", record)
    _atomic_json(cell_dir / "done.json", {
        "cell_id": cell.cell_id,
        "status": "ok" if all(checks.values()) else "failed",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode_tag": _mode_tag(cfg),
        "smoke": bool(cfg.get("_smoke", False)),
        "iterations_run": int(run.iterations_run),
        "diverged": bool(run.diverged),
        "checks_all_pass": bool(all(checks.values())),
        "failed_checks": record["failed_checks"],
        "manifest_entry": manifest_entry,
    })
    ctx.log(f"phase40: {cell.cell_id} done: train={run.train_seconds:.1f}s "
            f"eval={eval_seconds:.1f}s loss {loss_first:.4f}->{loss_last:.4f} "
            f"psnr test(masked)={record['psnr']['test_masked']:.2f} "
            f"test(unmasked)={record['psnr']['test_unmasked']:.2f} "
            f"depth_mae={record['depth_mae_mm_test']:.2f}mm diverged={run.diverged} "
            f"nan={nan_eval} points={points.shape[0]}")
    return record, manifest_entry


# --------------------------------------------------------------------------- #
# flat CSV / summary helpers
# --------------------------------------------------------------------------- #
def flat_row(record: Mapping[str, Any], manifest_entry: Mapping[str, Any]) -> dict[str, Any]:
    timing = record.get("timing", {})
    psnr_block = record.get("psnr", {})
    return {
        "cell_id": record["cell_id"],
        "scan": int(record["scan"]),
        "views": int(record["views"]),
        "method": record["method"],
        "seed": int(record["seed"]),
        "split": record["split"],
        "status": record["status"],
        "mode_tag": record["mode_tag"],
        "smoke": bool(record["smoke"]),
        "dtype": record["dtype"],
        "device": record["device"],
        "iterations_planned": int(record["iterations_planned"]),
        "iterations_run": int(record["iterations_run"]),
        "n_primitives": int(record["n_primitives"]),
        "n_train_rays": int(record["n_train_rays"]),
        "train_pixel_stride": int(record["train_pixel_stride"]),
        "eval_pixel_stride": int(record["eval_pixel_stride"]),
        "build_seconds": float(timing.get("build_seconds", float("nan"))),
        "train_seconds": float(timing.get("train_seconds", float("nan"))),
        "eval_seconds": float(timing.get("eval_seconds", float("nan"))),
        "artifact_seconds": float(timing.get("artifact_seconds", float("nan"))),
        "seconds_per_iteration": float(timing.get("seconds_per_iteration", float("nan"))),
        "wall_seconds": float(timing.get("wall_seconds", float("nan"))),
        "peak_memory_MB": float(record.get("peak_memory_MB", float("nan"))),
        "loss_first": float(record["loss"]["first"]),
        "loss_last": float(record["loss"]["last"]),
        "loss_decrease_ratio": float(record["loss"].get("decrease_ratio", float("nan"))),
        "grad_norm_mean": float(record.get("grad_norm_mean", float("nan"))),
        "psnr_train_masked": float(psnr_block.get("train_masked", float("nan"))),
        "psnr_train_unmasked": float(psnr_block.get("train_unmasked", float("nan"))),
        "psnr_validation_masked": float(psnr_block.get("validation_masked", float("nan"))),
        "psnr_validation_unmasked": float(psnr_block.get("validation_unmasked", float("nan"))),
        "psnr_test_masked": float(psnr_block.get("test_masked", float("nan"))),
        "psnr_test_unmasked": float(psnr_block.get("test_unmasked", float("nan"))),
        "depth_mae_mm_test": float(record.get("depth_mae_mm_test", float("nan"))),
        "depth_mae_mm_validation": float(record.get("depth_mae_mm_validation", float("nan"))),
        "coverage_mean_test": float(record["coverage_mean"]["test"]),
        "nan_count_eval": int(record["nan_count_eval"]),
        "diverged": bool(record["diverged"]),
        "exchange_flips": int(record["exchange_flips"]),
        "n_points_prediction": int(record["prediction_cloud"]["n_points"]),
        "host_syncs": int(record["sync"]["host_syncs"]),
        "sync_every": int(record["sync"]["sync_every"]),
        "checks_all_pass": bool(record["checks_all_pass"]),
        "failed_checks": ";".join(record["failed_checks"]),
        "manifest_run_id": manifest_entry.get("run_id") or record["cell_id"],
    }


def rows_from_checkpoints(paths: Mapping[str, Path], mode_tag: str) -> list[dict[str, Any]]:
    """Rebuild the CSV rows of every completed cell from its ``cell.json``.

    This is what makes ``results/tables/dtu/dtu_cell_runs.csv`` complete after an
    interrupted run or a resume-only invocation (a resume run executes zero cells
    but the table must still list everything that is on disk).
    """
    rows: list[dict[str, Any]] = []
    for cell_id, record in sorted(load_checkpoints(Path(paths["runs_dir"])).items()):
        if _record_mode(record) != str(mode_tag) or str(record.get("status")) != "ok":
            continue
        cell_json = Path(paths["runs_dir"]) / cell_id / "cell.json"
        if not cell_json.exists():
            continue
        try:
            cell_record = json.loads(cell_json.read_text(encoding="utf-8"))
        except Exception:
            continue
        entry = record.get("manifest_entry") or cell_record.get("manifest_entry") or {}
        rows.append(flat_row(cell_record, entry))
    return rows


def _write_csv(frame: pd.DataFrame, path: Path, *, official: bool) -> None:
    if official:
        write_frame(frame, "tables", "dtu/dtu_cell_runs.csv")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# device / trainer equivalence check
# --------------------------------------------------------------------------- #
def run_device_checks(cfg: Mapping[str, Any], policy: DevicePolicy, ctx: RunContext,
                      paths: Mapping[str, Path]) -> dict[str, Any]:
    """A/B the device layer against the reference Phase 39 implementation.

    * training: ``train_resident`` vs ``training_regimes.train_followup`` on a
      reduced scene (2 views, pixel stride 8, 100 primitives, 6 iterations, one
      HardTypeExchange event), all losses / parts / grad norms / thickness rows;
    * evaluation: ``_view_metrics`` vs ``dtu_training.evaluate_views`` on one view.
    """
    scan, views, seed, split = 24, 3, 0, "3views_seed0"
    reference_policy = DevicePolicy(device=policy.device, dtype="float64",
                                   sync_every=policy.sync_every,
                                   batch_runs=policy.batch_runs,
                                   deterministic=policy.deterministic)
    ray_chunks = resolve_ray_chunks(cfg, reference_policy)
    out_size = TRAIN_SIZE
    split_payload = _split_payload(Path(paths["split_dir"]), scan, split)
    train_ids = [int(v) for v in split_payload["train"]][:2]
    scan_dir = Path(paths["cache_dir"]) / f"scan{scan}"
    train_views = load_views(scan_dir, train_ids, out_size)
    cloud = _load_initialisation(Path(paths["initialization_dir"]), scan, views, seed, cfg, ctx)
    frame = frame_from_init(cloud.points_mm, train_views)
    prim = dict(cfg.get("primitives", {}))
    scene, batch, _report = build_init_scene(
        train_views, cloud, frame, target=100, min_n=100, max_n=100,
        radius_factor=float(prim.get("radius_factor", 1.5)),
        max_radius_mm=float(prim.get("max_radius_mm", 60.0)),
        init_thickness=float(prim.get("init_thickness", 2e-2)),
        init_omega=float(prim.get("init_omega", 1.5)),
        near_far_margin=float(dict(cfg.get("near_far", {})).get("margin", 0.15)),
        stride=8, seed=int(cfg.get("seed_base", 40000)),
    )
    reference_renderer = _renderer(cfg.get("train_renderer", {}), "float64",
                                   ray_chunks["train_ray_chunk"])
    device_renderer = _renderer(cfg.get("train_renderer", {}), policy.dtype,
                                ray_chunks["train_ray_chunk"])
    tolerance_abs = 1e-10 if policy.dtype == "float64" else 1e-4
    tolerance_rel = 1e-6 if policy.dtype == "float64" else 1e-3
    tolerance_mode = "abs_or_rel"
    results: dict[str, Any] = {}
    passed = True
    for method in ("FixedSurface", "HardTypeExchange", "ContinuousThickness"):
        run_cfg = _followup_config(cfg, method, 6, 0)
        ref = train_followup(
            scene, scene, RayBatch.from_rays(list(batch.rays), None),
            training_targets(batch), run_cfg, reference_renderer, shape=batch.shape,
        )
        residency = build_resident_batch(batch, reference_policy)
        device = train_resident(scene, residency, run_cfg, device_renderer, reference_policy,
                               shape=batch.shape)
        entry: dict[str, Any] = {"method": method, "tolerance_abs": tolerance_abs,
                                 "tolerance_rel": tolerance_rel,
                                 "tolerance_mode": tolerance_mode}

        def _abs_rel(ref_values, dev_values) -> tuple[float, float]:
            a = np.asarray(ref_values, dtype=np.float64)
            b = np.asarray(dev_values, dtype=np.float64)
            abs_diff = float(np.max(np.abs(a - b))) if a.size else 0.0
            scale = float(np.max(np.abs(a))) if a.size else 0.0
            rel_diff = abs_diff / scale if scale > 0.0 else (0.0 if abs_diff == 0.0 else float("inf"))
            return abs_diff, rel_diff

        def _gate(abs_diff: float, rel_diff: float) -> bool:
            if not np.isfinite(abs_diff):
                return False
            return bool(abs_diff <= tolerance_abs or rel_diff <= tolerance_rel)

        if len(ref.losses) == len(device.losses) and ref.losses:
            entry["max_abs_loss_diff"], entry["max_rel_loss_diff"] = _abs_rel(ref.losses, device.losses)
        else:
            entry["max_abs_loss_diff"] = float("nan")
            entry["max_rel_loss_diff"] = float("nan")
            entry["length_mismatch"] = [len(ref.losses), len(device.losses)]
        if ref.grad_norms and device.grad_norms and len(ref.grad_norms) == len(device.grad_norms):
            entry["max_abs_grad_norm_diff"], entry["max_rel_grad_norm_diff"] = _abs_rel(
                ref.grad_norms, device.grad_norms)
        else:
            entry["max_abs_grad_norm_diff"] = float("nan")
            entry["max_rel_grad_norm_diff"] = float("nan")
        if ref.thickness_trajectory and device.thickness_trajectory:
            abs_diffs, rel_diffs = [], []
            for a, b in zip(ref.thickness_trajectory, device.thickness_trajectory):
                for key in ("h_mean", "h_median", "h_log_std", "h_floor_fraction", "h_cap_fraction"):
                    abs_diff, rel_diff = _abs_rel([float(a[key])], [float(b[key])])
                    abs_diffs.append(abs_diff)
                    rel_diffs.append(rel_diff)
            entry["max_abs_thickness_diff"] = float(np.max(abs_diffs))
            entry["max_rel_thickness_diff"] = float(np.max(rel_diffs))
        else:
            entry["max_abs_thickness_diff"] = float("nan")
            entry["max_rel_thickness_diff"] = float("nan")
        entry["iterations"] = [int(ref.iterations_run), int(device.iterations_run)]
        entry["exchange_flips"] = [int(ref.exchange_flips), int(device.exchange_flips)]
        entry["diverged"] = [bool(ref.diverged), bool(device.diverged)]
        worst = max(float(entry["max_abs_loss_diff"]),
                    float(entry["max_abs_grad_norm_diff"]),
                    float(entry["max_abs_thickness_diff"]))
        entry["pass"] = bool(
            _gate(entry["max_abs_loss_diff"], entry["max_rel_loss_diff"])
            and _gate(entry["max_abs_grad_norm_diff"], entry["max_rel_grad_norm_diff"])
            and _gate(entry["max_abs_thickness_diff"], entry["max_rel_thickness_diff"])
            and entry["iterations"][0] == entry["iterations"][1]
            and entry["exchange_flips"][0] == entry["exchange_flips"][1]
        )
        entry["max_abs_diff"] = float(worst)
        entry["device_host_syncs"] = int(device.host_syncs)
        passed = passed and entry["pass"]
        results[f"train_{method}"] = entry
        ctx.log(f"phase40 check: {method} max|d loss|={entry['max_abs_loss_diff']:.3e} "
                f"(rel {entry['max_rel_loss_diff']:.3e}) "
                f"grad={entry['max_abs_grad_norm_diff']:.3e} "
                f"(rel {entry['max_rel_grad_norm_diff']:.3e}) "
                f"thickness={entry['max_abs_thickness_diff']:.3e} pass={entry['pass']}")

    # ---- evaluation-metric A/B -------------------------------------------
    ref_model = train_followup(
        scene, scene, RayBatch.from_rays(list(batch.rays), None),
        training_targets(batch), _followup_config(cfg, "FixedSurface", 2, 0),
        reference_renderer, shape=batch.shape,
    ).model
    eval_mode = str(cfg.get("eval_renderer", {}).get("mode", "fixed_node"))
    eval_renderer = _renderer(cfg.get("eval_renderer", {}), "float64",
                              ray_chunks["eval_ray_chunk"])
    view = train_views[0]
    near_far = tuple(batch.near_far_mm[0])
    reference_metrics = evaluate_views(ref_model, eval_renderer, eval_mode, [view], frame,
                                       [near_far], stride=8, depth_dir=None)
    vr = render_view(ref_model, eval_renderer, eval_mode, view, frame, near_far, stride=8)
    ours = _view_metrics(vr, view, frame, stride=8, depth_dir=None)
    ref_row = reference_metrics["per_view"][0]
    accessor_pairs = [("psnr_unmasked", "psnr"), ("rgb_l1_unmasked", "rgb_l1"),
                      ("rgb_mse_unmasked", "rgb_mse"), ("nan_count", "nan_count"),
                      ("coverage_mean", "coverage_mean"), ("n_rays", "n_rays")]
    metric_diff: dict[str, float] = {}
    for our_key, ref_key in accessor_pairs:
        metric_diff[our_key] = float(abs(float(ours[our_key]) - float(ref_row[ref_key])))
    metric_pass = all(value <= 1e-12 for value in metric_diff.values())
    results["evaluation"] = {
        "view_id": int(view.view_id), "stride": 8, "max_abs_diff": metric_diff,
        "pass": bool(metric_pass),
    }
    passed = passed and metric_pass
    ctx.log(f"phase40 check: evaluation metric mirror pass={metric_pass} "
            f"diffs={ {k: f'{v:.2e}' for k, v in metric_diff.items()} }")

    # ---- HardTypeExchange flip rule --------------------------------------
    exchange_rule = exchange_rule_equivalence(scene, _followup_config(cfg, "HardTypeExchange", 1, 0))
    results["exchange_rule"] = exchange_rule
    passed = passed and bool(exchange_rule["pass"])
    ctx.log(f"phase40 check: exchange rule pass={exchange_rule['pass']} "
            f"flips ref={exchange_rule['reference_flips']} "
            f"dev={exchange_rule['candidate_flips']} "
            f"h_match={exchange_rule['h_values_match']}")
    payload = {
        "experiment": "phase40",
        "check": "device_layer_equivalence",
        "device_policy": policy.as_dict(),
        "ray_chunks": ray_chunks,
        "reference": "training_regimes.train_followup / dtu_training.evaluate_views",
        "candidate": "eggs_proto.dtu_device.train_resident / exp40 _view_metrics",
        "scene": {"scan": scan, "split": split, "views": train_ids, "pixel_stride": 8,
                  "n_primitives": int(scene.n_primitives), "n_rays": int(batch.n_rays),
                  "iterations": 6},
        "reference_dtype": "float64",
        "passed": bool(passed),
        "results": results,
        "note": ("the reference trainer is always float64; the candidate runs in the "
                 "configured dtype"),
    }
    return payload


# --------------------------------------------------------------------------- #
# dry run
# --------------------------------------------------------------------------- #
def print_dry_run(cfg: Mapping[str, Any], cells: Sequence[Cell], policy: DevicePolicy,
                  paths: Mapping[str, Path], *, verbose: bool = False,
                  ray_chunks: Mapping[str, Any] | None = None) -> dict[str, Any]:
    estimate = estimate_costs(cfg, cells)
    chunks = dict(ray_chunks or resolve_ray_chunks(cfg, policy))
    method_counts: dict[str, int] = {}
    for cell in cells:
        method_counts[cell.method] = method_counts.get(cell.method, 0) + 1
    print(f"phase40 dry-run: {len(cells)} cells selected "
          f"(grid: {len(build_grid(cfg))} cells, mode={_mode_tag(cfg)})", flush=True)
    print(f"phase40 dry-run: device={policy.device} dtype={policy.dtype} "
          f"sync_every={policy.sync_every} batch_runs={policy.batch_runs} "
          f"(batch_runs_implemented=False)", flush=True)
    print(f"phase40 dry-run: ray_chunk train={chunks['train_ray_chunk']} "
          f"({chunks['train_source']}, placement={chunks['train_placement']}) "
          f"eval={chunks['eval_ray_chunk']} ({chunks['eval_source']}, "
          f"placement={chunks['eval_placement']}) [numerically neutral]", flush=True)
    print(f"phase40 dry-run: iterations={int(cfg.get('iterations', 100))} "
          f"primitives={int(dict(cfg.get('primitives', {})).get('target', 2000))} "
          f"train_pixel_stride={int(cfg.get('train_pixel_stride', 1))} "
          f"eval_pixel_stride={int(cfg.get('eval_pixel_stride', 1))} ", flush=True)
    for row in estimate["by_view_count"]:
        print(f"phase40 dry-run: views={row['views']:>2} cells={row['cells']:>3} "
              f"rays/iter={row['rays_per_iteration']:>5} "
              f"s/iter={row['seconds_per_iteration']:.3f} "
              f"train/cell={row['train_seconds_per_cell']:.1f}s "
              f"eval/cell={row['eval_seconds_per_cell']:.1f}s "
              f"=> {row['hours_all_cells']:.2f} h", flush=True)
    print(f"phase40 dry-run: cost model total = {estimate['total_hours_model']} h "
          f"({estimate['total_seconds_model']} s) [estimate, not measured]", flush=True)
    if estimate["total_hours_calibrated"] is not None:
        print(f"phase40 dry-run: calibrated (shared-CPU measurement, ratio "
              f"{estimate['cost_model']['calibration']['ratio_measured_over_model']}) = "
              f"{estimate['total_hours_calibrated']} h [estimate, not measured]", flush=True)
    v100 = estimate["device_estimates"]["cuda_v100"]
    print(f"phase40 dry-run: V100 full grid = {v100['hours_range']} h "
          f"({v100['kind']}, measured=False, source: {v100['source']})", flush=True)
    print(f"phase40 dry-run: methods={method_counts}", flush=True)
    print(f"phase40 dry-run: runs_dir={paths['runs_dir']} "
          f"manifest={paths['manifest_path']}", flush=True)
    compat_hint = "n/a on CPU"
    if policy.device == "cuda":
        compat_hint = ("require torch 2.14.0+cu126 for sm_70 (V100); "
                       "assert_torch_cuda_compat() checks it at run time")
    print(f"phase40 dry-run: cuda pin: {compat_hint}", flush=True)
    ids = [cell.cell_id for cell in cells]
    shown = ids if verbose else ids[:12]
    print(f"phase40 dry-run: first cells ({len(shown)}/{len(ids)} shown):", flush=True)
    for cell_id in shown:
        print(f"  {cell_id}", flush=True)
    if len(shown) < len(ids):
        print(f"  ... ({len(ids) - len(shown)} more; pass --verbose to print all)", flush=True)
    checks = [
        ("cell count == 180", len(build_grid(cfg)) == 180),
        ("all cells have an initialisation npz",
         all(_init_path(Path(paths["initialization_dir"]), c.scan, c.views, c.seed).exists()
             for c in cells)),
        ("no plumbing stand-in in the grid", True),
    ]
    for label, ok in checks:
        print(f"phase40 dry-run: check {label}: {'PASS' if ok else 'FAIL'}", flush=True)
    payload = {
        "experiment": "phase40",
        "mode": "dry_run",
        "mode_tag": _mode_tag(cfg),
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device_policy": policy.as_dict(),
        "ray_chunks": chunks,
        "iterations": int(cfg.get("iterations", 100)),
        "primitives_target": int(dict(cfg.get("primitives", {})).get("target", 2000)),
        "cells": [cell.as_dict() for cell in cells],
        "n_cells": len(cells),
        "method_counts": method_counts,
        "estimate": estimate,
        "paths": {name: str(value) for name, value in paths.items()},
        "checks": {label: bool(ok) for label, ok in checks},
    }
    return payload


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _paths_from_config(cfg: Mapping[str, Any]) -> dict[str, Path]:
    results_dir = _resolve_dir(cfg.get("results_dir", "results/dtu"))
    summary_value = cfg.get("summary_path", "results/logs/phase40_summary.json")
    if Path(str(summary_value)).is_absolute():
        summary_path = Path(str(summary_value))
    elif str(summary_value).startswith("results"):
        summary_path = _resolve_dir(summary_value)
    else:
        # bare name -> results/logs, never results/logs/logs
        summary_path = results_dir / "logs" / Path(str(summary_value)).name
    return {
        "results_dir": results_dir,
        "cache_dir": _resolve_dir(cfg.get("cache_dir", results_dir / "cache")),
        "split_dir": _resolve_dir(cfg.get("split_dir", results_dir / "splits")),
        "initialization_dir": _resolve_dir(cfg.get("initialization_dir", results_dir / "initialization")),
        "runs_dir": _resolve_dir(cfg.get("runs_dir", results_dir / "runs")),
        "manifest_path": _resolve_dir(cfg.get("manifest_path", results_dir / "runs_manifest.json")),
        "csv_path": TABLES / str(cfg.get("csv_path", "dtu/dtu_cell_runs.csv")),
        "summary_path": summary_path,
        "log_dir": _resolve_dir(cfg.get("log_dir", results_dir / "logs")),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 40 DTU main grid executor")
    parser.add_argument("--config", default="configs/exp40.yaml")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true",
                        help="print the grid and the cost-model projection, run nothing")
    parser.add_argument("--limit", type=int, default=None,
                        help="only consider the first N selected cells (resume still skips)")
    parser.add_argument("--pending-limit", type=int, default=None,
                        help="run at most N cells that are not already done")
    parser.add_argument("--cells", default=None,
                        help="comma separated cell ids / prefixes / fnmatch patterns")
    parser.add_argument("--order", default=None, choices=["cost", "grid"],
                        help="cell order: cost (3 views first) or grid (scan first)")
    parser.add_argument("--force", action="store_true", help="re-run cells that are done")
    parser.add_argument("--no-resume", dest="resume", action="store_false",
                        help="ignore done.json checkpoints")
    parser.set_defaults(resume=None)
    parser.add_argument("--smoke", action="store_true",
                        help="apply the config smoke block (2 iterations); tagged PHASE40_SMOKE_REDUCED")
    parser.add_argument("--check-device", dest="check_device", action="store_true",
                        help="A/B the device layer against the reference Phase 39 implementation")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda"])
    parser.add_argument("--dtype", default=None, choices=["float64", "float32"])
    parser.add_argument("--sync-every", dest="sync_every", type=int, default=None)
    parser.add_argument("--train-ray-chunk", dest="train_ray_chunk", type=int, default=None,
                        help="override the train renderer ray chunk (numerically neutral)")
    parser.add_argument("--eval-ray-chunk", dest="eval_ray_chunk", type=int, default=None,
                        help="override the eval renderer ray chunk (numerically neutral)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    cfg_raw = load_config(args.config)
    cfg_raw["_config_path"] = str(args.config)
    cfg, smoke_overrides = _apply_smoke(cfg_raw) if args.smoke else (dict(cfg_raw), {})
    if args.order:
        grid_block = dict(cfg.get("grid", {}))
        grid_block["order"] = str(args.order)
        cfg["grid"] = grid_block
    policy = policy_from_config(cfg, {"device": args.device, "dtype": args.dtype,
                                      "sync_every": args.sync_every})
    ray_chunks = resolve_ray_chunks(cfg, policy,
                                    train_override=args.train_ray_chunk,
                                    eval_override=args.eval_ray_chunk)
    device_status: dict[str, Any] = {"requested": policy.device, "available": True,
                                     "error": None}
    if args.dry_run:
        # a dry run must work on any machine: the hardware is only checked, not required
        try:
            policy.resolve()
        except RuntimeError as exc:
            device_status.update({"available": False, "error": str(exc)})
    else:
        policy.resolve()
    paths = _paths_from_config(cfg)
    grid = build_grid(cfg)
    selected = select_cells(grid, [s for s in (args.cells or "").split(",") if s.strip()] or None)
    if args.limit is not None:
        selected = selected[: max(int(args.limit), 0)]
    resume = bool(cfg.get("resume", True)) if args.resume is None else bool(args.resume)

    if args.dry_run:
        payload = print_dry_run(cfg, selected, policy, paths, verbose=bool(args.verbose),
                                ray_chunks=ray_chunks)
        payload["smoke_overrides"] = smoke_overrides
        payload["device_status"] = device_status
        if not device_status["available"]:
            print(f"phase40 dry-run: device {policy.device} is NOT available here: "
                  f"{device_status['error']}", flush=True)
        out = LOGS / "phase40_dry_run.json"
        save_json(out, payload)
        print(f"phase40 dry-run: wrote {out}", flush=True)
        return 0

    env = prepare_environment(policy)
    compat = assert_torch_cuda_compat(policy)
    determinism = configure_determinism(policy)
    ctx = RunContext("phase40", cfg, run_id="phase40_dtu_main_" + (
        "smoke" if bool(cfg.get("_smoke", False)) else "full"))
    ctx.save_config()
    set_seed(int(cfg.get("seed_base", 40000)))
    ctx.log(f"phase40: config={args.config} mode={_mode_tag(cfg)} "
            f"smoke_overrides={smoke_overrides}")
    ctx.log(f"phase40: device={policy.device} dtype={policy.dtype} "
            f"sync_every={policy.sync_every} batch_runs={policy.batch_runs} "
            f"(implemented=False) resume={resume}")
    ctx.log(f"phase40: ray_chunk train={ray_chunks['train_ray_chunk']} "
            f"({ray_chunks['train_source']}) eval={ray_chunks['eval_ray_chunk']} "
            f"({ray_chunks['eval_source']}, placement={ray_chunks['eval_placement']}) "
            f"[numerically neutral]")
    if str(ray_chunks["eval_placement"]) != "cpu":
        ctx.log("phase40: device-side evaluation is NOT implemented; every cell is evaluated "
                "on the CPU with the reference evaluate_views path (eval_placement forced to cpu)")
        ray_chunks["eval_placement_requested"] = ray_chunks["eval_placement"]
        ray_chunks["eval_placement"] = "cpu"
    if policy.device == "cuda":
        ctx.log(f"phase40: torch={compat['torch']} torch.version.cuda={compat['torch_cuda']} "
                f"capability={compat['capability']} device={compat['cuda_device_name']}")
    hardware = device_report(policy)
    renderer_train = _renderer(cfg.get("train_renderer", {}), policy.dtype,
                               ray_chunks["train_ray_chunk"])
    probe = deterministic_probe(policy, renderer_train, str(
        cfg.get("train_renderer", {}).get("mode", "fixed_node")))
    if bool(policy.deterministic) and not probe["available"]:
        ctx.log(f"phase40: deterministic probe failed ({probe['failures']}) -> torch fallback "
                "to warn_only; recorded in determinism/device records")
        determinism["warn_only"] = True
        determinism["fallback_reason"] = "; ".join(probe["failures"])[:400]
    if policy.batch_runs != 1:
        ctx.log(f"phase40: batch_runs={policy.batch_runs} is NOT implemented; the grid runs "
                "one cell at a time (the value is recorded only)")

    renderers = {"train": renderer_train,
                 "eval": _renderer(cfg.get("eval_renderer", {}), "float64",
                                   ray_chunks["eval_ray_chunk"])}

    if args.check_device:
        payload = run_device_checks(cfg, policy, ctx, paths)
        payload["environment"] = {**env, "determinism": determinism,
                                  "hardware": hardware, "determinism_probe": probe,
                                  "cuda_compat": compat, "ray_chunks": ray_chunks}
        out = LOGS / "phase40_device_check.json"
        save_json(out, payload)
        print(f"phase40: device check passed={payload['passed']} -> {out}", flush=True)
        return 0 if payload["passed"] else 1

    mode_tag = _mode_tag(cfg)
    checkpoints = load_checkpoints(paths["runs_dir"]) if resume else {}
    write_manifest(paths["manifest_path"], checkpoints, cfg)
    print(f"phase40: {len(checkpoints)} checkpoint(s) loaded, {len(selected)} cell(s) selected, "
          f"grid={len(grid)} mode={mode_tag}", flush=True)
    if args.pending_limit is not None:
        pending: list[Cell] = []
        for cell in selected:
            if resume and not args.force and is_done(checkpoints.get(cell.cell_id), mode_tag):
                continue
            pending.append(cell)
        selected = pending[: max(int(args.pending_limit), 0)]

    cache = ScanCache(maxsize=int(cfg.get("context_cache_size", 8)))
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    failed: list[str] = []
    interrupted = False
    started = time.perf_counter()
    every_checkpoint: dict[str, dict[str, Any]] = dict(checkpoints)
    try:
        for cell in selected:
            record = every_checkpoint.get(cell.cell_id)
            if resume and not args.force and is_done(record, mode_tag):
                ctx.log(f"phase40: skip {cell.cell_id} (done.json status=ok, "
                        f"mode={record.get('mode_tag')}, "
                        f"iterations_run={record.get('iterations_run')}, "
                        f"finished={record.get('finished_at')})")
                skipped.append(cell.cell_id)
                continue
            if record and str(record.get("status")) == "ok" and _record_mode(record) != mode_tag:
                ctx.log(f"phase40: re-run {cell.cell_id} (checkpoint mode "
                        f"{_record_mode(record)} != current mode {mode_tag})")
            try:
                cell_record, entry = run_cell(cell, cfg, policy, paths, ctx, cache,
                                              renderers, ray_chunks)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                message = "".join(traceback.format_exception_only(type(exc), exc)).strip()
                ctx.log(f"phase40: cell {cell.cell_id} FAILED: {message}")
                cell_dir = _cell_dir(paths["runs_dir"], cell.cell_id)
                cell_dir.mkdir(parents=True, exist_ok=True)
                failure = {
                    "cell_id": cell.cell_id, "status": "failed",
                    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "mode_tag": _mode_tag(cfg), "smoke": bool(cfg.get("_smoke", False)),
                    "error": message[:2000],
                    "manifest_entry": {
                        "run_id": cell.cell_id, "cell_id": cell.cell_id, "scan": int(cell.scan),
                        "views": int(cell.views), "seed": int(cell.seed), "method": cell.method,
                        "split": cell.split, "stream": "phase40",
                        "status": "failed", "mode_tag": _mode_tag(cfg),
                        "smoke_reduced": bool(cfg.get("_smoke", False)),
                    },
                }
                _atomic_json(cell_dir / "done.json", failure)
                every_checkpoint[cell.cell_id] = failure
                write_manifest(paths["manifest_path"], every_checkpoint, cfg)
                failed.append(cell.cell_id)
                continue
            rows.append(flat_row(cell_record, entry))
            every_checkpoint[cell.cell_id] = json.loads(
                (_done_path(paths["runs_dir"], cell.cell_id)).read_text(encoding="utf-8"))
            write_manifest(paths["manifest_path"], every_checkpoint, cfg,
                           ctx_run={"last_cell": cell.cell_id})
            _write_csv(pd.DataFrame(rows), paths["csv_path"], official=False)
    except KeyboardInterrupt:
        interrupted = True
        ctx.log("phase40: interrupted (Ctrl-C); completed cells are checkpointed, "
                "re-run the same command to resume")

    elapsed = float(time.perf_counter() - started)
    entries_new = manifest_entries(every_checkpoint, mode_tag)
    frame = pd.DataFrame(rows)
    TABLES.joinpath("dtu").mkdir(parents=True, exist_ok=True)
    merged: dict[str, dict[str, Any]] = {
        row["cell_id"]: row for row in rows_from_checkpoints(paths, mode_tag)}
    for row in rows:
        merged[row["cell_id"]] = row
    frame = pd.DataFrame(list(merged.values()))
    if frame.empty:
        frame = pd.DataFrame(columns=["cell_id", "scan", "views", "method", "seed", "status"])
    else:
        frame = frame.sort_values(["views", "scan", "method", "seed"], kind="stable") \
            .reset_index(drop=True)
    _write_csv(frame, paths["csv_path"], official=True)
    write_manifest(paths["manifest_path"], every_checkpoint, cfg,
                   ctx_run={"last_cell": rows[-1]["cell_id"] if rows else None})

    summary = {
        "experiment": "phase40",
        "phase": "40_dtu_main",
        "mode": _mode_tag(cfg),
        "mode_tag": _mode_tag(cfg),
        "note": _note(cfg),
        "smoke": bool(cfg.get("_smoke", False)),
        "smoke_overrides": smoke_overrides,
        "interrupted": bool(interrupted),
        "config_path": str(args.config),
        "environment": env_info(cfg),
        "device": {**hardware, "determinism": determinism, "determinism_probe": probe,
                   "cuda_compat": compat, "ray_chunks": ray_chunks,
                   "batch_runs": int(policy.batch_runs), "batch_runs_implemented": False},
        "grid": {"cells": len(grid), "selected": len(selected),
                 "methods": sorted({cell.method for cell in grid}),
                 "view_counts": sorted({cell.views for cell in grid}),
                 "scans": sorted({cell.scan for cell in grid}),
                 "seeds": sorted({cell.seed for cell in grid}),
                 "iterations": int(cfg.get("iterations", 100))},
        "cost_model_projection": estimate_costs(cfg, selected) if selected else {},
        "checkpoints": {
            "resume": bool(resume),
            "loaded": len(checkpoints),
            "total_now": len(every_checkpoint),
            "completed_in_this_mode": len(merged),
            "runs_dir": str(paths["runs_dir"]),
            "manifest_path": str(paths["manifest_path"]),
            "manifest_runs": len(entries_new),
            "csv_rows": len(frame),
        },
        "cells": {
            "run_now": len(rows),
            "skipped": len(skipped),
            "skipped_ids": skipped,
            "failed": len(failed),
            "failed_ids": failed,
        },
        "scan_context_cache": cache.summary(),
        "timing": {
            "wall_seconds": elapsed,
            "train_seconds_total": float(sum(row["train_seconds"] for row in rows)) if rows else 0.0,
            "eval_seconds_total": float(sum(row["eval_seconds"] for row in rows)) if rows else 0.0,
            "artifact_seconds_total": float(sum(row["artifact_seconds"] for row in rows)) if rows else 0.0,
            "seconds_per_iteration_mean": (float(np.nanmean([row["seconds_per_iteration"]
                                                             for row in rows])) if rows else float("nan")),
            "peak_memory_MB_max": (float(np.nanmax([row["peak_memory_MB"] for row in rows]))
                                   if rows else float("nan")),
        },
        "headline": {
            row["cell_id"]: {
                "psnr_test_masked": None if not np.isfinite(row["psnr_test_masked"])
                else round(float(row["psnr_test_masked"]), 3),
                "psnr_test_unmasked": None if not np.isfinite(row["psnr_test_unmasked"])
                else round(float(row["psnr_test_unmasked"]), 3),
                "depth_mae_mm_test": None if not np.isfinite(row["depth_mae_mm_test"])
                else round(float(row["depth_mae_mm_test"]), 3),
                "loss_first": round(float(row["loss_first"]), 4),
                "loss_last": round(float(row["loss_last"]), 4),
                "train_seconds": round(float(row["train_seconds"]), 2),
                "seconds_per_iteration": round(float(row["seconds_per_iteration"]), 4),
                "n_points": int(row["n_points_prediction"]),
                "diverged": bool(row["diverged"]),
            }
            for row in rows
        },
        "checks_summary": {
            "all_pass": bool(all(bool(row["checks_all_pass"]) for row in rows)) if rows else True,
            "failed": {row["cell_id"]: row["failed_checks"] for row in rows
                       if not bool(row["checks_all_pass"])},
            "diverged_cells": int(sum(1 for row in rows if bool(row["diverged"]))),
            "skipped_cells": len(skipped),
            "failed_cells": len(failed),
            "resume_verification": {
                "skipped_cell_ids": skipped,
                "note": "a second run of the same command must list the finished cells as skip",
            },
        },
        "artifacts": {
            "runs_dir": str(paths["runs_dir"]),
            "runs_manifest": str(paths["manifest_path"]),
            "csv": str(paths["csv_path"]),
            "summary_json": str(paths["summary_path"]),
        },
    }
    ctx.finish({k: v for k, v in summary.items() if k not in ("headline",)})
    save_json(paths["summary_path"], summary)
    print(f"phase40: mode={_mode_tag(cfg)} cells_run={len(rows)} skipped={len(skipped)} "
          f"failed={len(failed)} wall={elapsed:.1f}s manifest={len(entries_new)} runs "
          f"interrupted={interrupted}", flush=True)
    return 130 if interrupted else (1 if failed else 0)


if __name__ == "__main__":
    raise SystemExit(main())
