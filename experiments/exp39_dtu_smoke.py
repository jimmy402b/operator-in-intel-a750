"""Phase 39 - DTU smoke test (RGB / camera / continuous-stack plumbing check).

This experiment is a *plumbing* test, not a result.  It proves that the DTU data
path (Phase 37 cache + splits, Phase 38 initialisation) can drive the v0.5
continuous surface-volume trainer end to end on CPU:

* camera / RGB pipeline: intrinsics rescaled to 48x36, unit-length rays,
  near/far brackets the object, pixel ids unique and in bounds;
* the three Phase 39 methods (``FixedSurface``, ``FixedVolume``,
  ``ContinuousThickness``) train with the panel-6 consistent renderer
  (``fixed_node``, 6 nodes) and the constant appearance branch;
* renders contain no NaN and the loss decreases over 100 iterations;
* the held-out ``test`` / ``validation`` views render *after* training, and DTU
  GT depth is read only in that evaluation step;
* per scan: one flat JSON record, one CSV row per (scan, method), one
  train/test figure.

If ``results/dtu/initialization/scan{N}_views6_seed0.npz`` is missing (Phase 38
still running), a PLUMBING-ONLY stand-in is generated instead and *every* number
in the outputs is tagged ``PLUMBING_ONLY``: those numbers are a wiring check and
must not be quoted as Phase 39 results.  See ``configs/exp39.yaml``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .common import LOGS, TABLES, plt, save_json
from .continuous_common import RunContext, load_config, write_frame

from eggs_proto.consistent_renderer import ConsistentContinuousRenderer
from eggs_proto.dtu_dataset import DtuView, load_views
from eggs_proto.dtu_training import (
    PLUMBING_TAG,
    TRAIN_SIZE,
    DtuFrame,
    DtuInitCloud,
    DtuTiledBatch,
    build_init_scene,
    build_plumbing_standin,
    evaluate_views,
    frame_from_init,
    load_init_cloud,
    near_far_from_init,
    plumbing_standin_path,
    render_view,
    tiled_view_batch,
    training_targets,
)
from eggs_proto.geometry_losses import LossConfig
from eggs_proto.io_utils import env_info, set_seed
from eggs_proto.render_core import RayBatch
from eggs_proto.training_regimes import FollowupConfig, train_followup

DTU_ROOT = LOGS.parent / "dtu"
PLUMBING = PLUMBING_TAG


# --------------------------------------------------------------------------- #
# config plumbing
# --------------------------------------------------------------------------- #
def _renderer(spec: Mapping[str, Any]) -> ConsistentContinuousRenderer:
    """Build the v0.5 consistent renderer from a YAML block (all knobs explicit)."""
    return ConsistentContinuousRenderer(
        panel_scheme=str(spec.get("panel_scheme", "fixed_sigma")),
        node_count=int(spec.get("node_count", 8)),
        tail_correction=str(spec.get("tail_correction", "none")),
        depth_mode=str(spec.get("depth_mode", "center")),
        dtype=str(spec.get("dtype", "float64")),
        surface_safe=bool(spec.get("surface_safe", False)),
        h_safe=float(spec.get("h_safe", 2e-5)),
        k_sigma_panel=float(spec.get("k_sigma_panel", 6.0)),
        k_sigma_support=float(spec.get("k_sigma_support", 6.0)),
        max_active=int(spec.get("max_active", 32)),
        ray_chunk=int(spec.get("ray_chunk", 64)),
    )


def _renderer_summary(renderer: ConsistentContinuousRenderer, mode: str) -> dict[str, Any]:
    return {
        "mode": str(mode),
        "panel_scheme": renderer.spec.panel_scheme,
        "node_count": int(renderer.spec.node_count),
        "max_active": int(renderer.spec.max_active),
        "tail_correction": renderer.spec.tail_correction,
        "depth_mode": renderer.spec.depth_mode,
        "quadrature_per_ray": float(renderer.sample_cost(mode)),
        "config": renderer.config_for(mode).as_dict(),
    }


def _followup_config(cfg: Mapping[str, Any], method: str, iterations: int,
                     seed: int) -> FollowupConfig:
    """One ``FollowupConfig``; only ``method`` differs between the three cells."""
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
        dtype=str(opt.get("dtype", "float64")),
        seed=int(seed),
    )


def _resolve_dir(value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else Path.cwd() / path


def _apply_profile(cfg: Mapping[str, Any], name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Overlay ``run.profiles.<name>`` on the base (full-specification) config."""
    import copy

    profiles = dict(dict(cfg.get("run", {})).get("profiles", {}))
    if name not in profiles and not (name == "full" or not profiles):
        raise KeyError(f"unknown run profile {name!r} (available: {sorted(profiles)})")
    override = dict(profiles.get(name) or {})
    eff = copy.deepcopy(dict(cfg))
    if "scans" in override:
        eff["scans"] = [int(v) for v in override["scans"]]
    if "iterations" in override:
        eff["iterations"] = int(override["iterations"])
    if "train_pixel_stride" in override:
        eff["train_pixel_stride"] = int(override["train_pixel_stride"])
    if "eval_pixel_stride" in override:
        eff["eval_pixel_stride"] = int(override["eval_pixel_stride"])
    if "primitives_target" in override:
        eff["primitives"] = {**dict(cfg.get("primitives", {})),
                             "target": int(override["primitives_target"])}
    eff["_profile"] = str(name)
    eff["_profile_overrides"] = override
    return eff, override


def _mode_tag(*, plumbing_only: bool, profile: str) -> str:
    """Explicit provenance tag; a reduced run can never look like a full one."""
    tags: list[str] = []
    if plumbing_only:
        tags.append(PLUMBING)
    if str(profile) != "full":
        tags.append("SMOKE_REDUCED")
    return "+".join(tags) if tags else "PHASE39_FULL"


def _note_parts(*, plumbing_only: bool, profile: str) -> list[str]:
    parts: list[str] = []
    if plumbing_only:
        parts.append("PLUMBING_ONLY: initialisation stand-ins were substituted")
    if str(profile) != "full":
        parts.append(f"SMOKE_REDUCED: profile '{profile}' reduces iterations/rays/primitives")
    if plumbing_only or str(profile) != "full":
        parts.append("these numbers verify the pipeline and are NOT Phase 39 results")
    else:
        parts.append("full Phase 39 specification")
    return parts


def _split_payload(split_dir: Path, scan: int, split_name: str) -> dict[str, Any]:
    payload = json.loads((split_dir / f"scan{int(scan)}_views.json").read_text(encoding="utf-8"))
    splits = payload.get("splits", {})
    if split_name not in splits:
        raise KeyError(f"split {split_name!r} missing for scan{scan} "
                       f"(available: {sorted(splits)})")
    return splits[split_name]


# --------------------------------------------------------------------------- #
# initialisation (Phase 38 npz, or a PLUMBING-ONLY stand-in)
# --------------------------------------------------------------------------- #
def _resolve_init(init_dir: Path, scan: int, n_views: int, seed: int,
                  cfg: Mapping[str, Any], train_views: Sequence[DtuView],
                  ctx: RunContext) -> tuple[DtuInitCloud, bool]:
    """Return (cloud, plumbing_only); generate the stand-in only if allowed."""
    real = init_dir / f"scan{int(scan)}_views{int(n_views)}_seed{int(seed)}.npz"
    if real.exists():
        ctx.log(f"phase39: init cloud {real}")
        return load_init_cloud(real), False
    if not bool(cfg.get("allow_plumbing_standin", False)):
        raise FileNotFoundError(f"{real} missing and allow_plumbing_standin is false")
    spec = dict(cfg.get("plumbing_standin", {}))
    out = plumbing_standin_path(init_dir, scan, n_views, seed)
    if not out.exists():
        ctx.log(f"phase39: {real} missing -> generating {PLUMBING} stand-in {out}")
        build_plumbing_standin(
            train_views, scan, out,
            n_points=int(spec.get("n_points", 1000)),
            depth_span_mm=float(spec.get("depth_span_mm", 400.0)),
            lateral_jitter_mm=float(spec.get("lateral_jitter_mm", 65.0)),
            seed=int(spec.get("seed", 39100)),
        )
    else:
        ctx.log(f"phase39: reusing {PLUMBING} stand-in {out}")
    return load_init_cloud(out), True


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #
def _principal_point_probe(view: DtuView) -> dict[str, Any]:
    """Project a point 500 mm in front of the camera centre; must land on (cx, cy).

    ``DtuCamera.validation_report()`` projects the camera centre itself, where
    the depth is ~0 and float round-off dominates the projection (it can report
    a pixel far outside the image for a perfectly valid camera).  This probe
    uses a point with a well-conditioned depth instead.
    """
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
        "image_size_wh": [int(cam.image_width), int(cam.image_height)],
        "note": "validation_report().principal_point_in_frame is evaluated at z ~ 0 and is "
                "not a usable camera check; this 500 mm probe is.",
    }


def _camera_check(batch: DtuTiledBatch, views: Sequence[DtuView]) -> dict[str, Any]:
    """RGB / camera pipeline assertions (must all hold before any training)."""
    origins = np.stack([r.origin for r in batch.rays])
    directions = np.stack([r.direction for r in batch.rays])
    near = np.array([r.near for r in batch.rays], dtype=np.float64)
    far = np.array([r.far for r in batch.rays], dtype=np.float64)
    pids = batch.pixel_ids
    unique_ids = len({(int(r), int(c)) for r, c in pids})
    colours = np.stack([v.color for v in views])
    directions_norm = np.linalg.norm(directions, axis=1)
    norm_error = float(np.max(np.abs(directions_norm - 1.0)))
    return {
        "ray_direction_max_norm_error": norm_error,
        "ray_direction_normalized": bool(norm_error < 1e-9),
        "near_positive": bool(np.all(near > 0.0)),
        "far_gt_near": bool(np.all(far > near)),
        "near_far_frame_range": [float(near.min()), float(far.max())],
        "origins_finite": bool(np.all(np.isfinite(origins))),
        "pixel_ids_in_bounds": bool(
            pids[:, 0].min() >= 0 and pids[:, 0].max() < batch.shape[0]
            and pids[:, 1].min() >= 0 and pids[:, 1].max() < batch.shape[1]),
        "pixel_ids_unique": bool(unique_ids == pids.shape[0]),
        "tiled_image_shape": [int(batch.shape[0]), int(batch.shape[1])],
        "color_range": [float(colours.min()), float(colours.max())],
        "color_finite": bool(np.all(np.isfinite(colours))),
        "principal_point_probe": _principal_point_probe(views[0]),
        "camera_validation": views[0].camera.validation_report(),
    }


def _loss_summary(losses: Sequence[float]) -> dict[str, Any]:
    values = [float(v) for v in losses]
    if not values:
        return {"n": 0, "first": float("nan"), "min": float("nan"),
                "last": float("nan"), "curve_every_10": []}
    first, last = values[0], values[-1]
    head = float(np.mean(values[:10])) if len(values) >= 10 else float(np.mean(values))
    tail = float(np.mean(values[-10:])) if len(values) >= 10 else float(np.mean(values))
    curve = [round(float(values[i]), 6) for i in range(0, len(values), 10)]
    if (len(values) - 1) % 10:
        curve.append(round(float(last), 6))
    return {
        "n": len(values),
        "first": first,
        "min": float(np.min(values)),
        "min_iteration": int(np.argmin(values) + 1),
        "last": last,
        "head_mean_first_10": head,
        "tail_mean_last_10": tail,
        "decrease_absolute": float(first - last),
        "decrease_ratio": float((first - last) / first) if first > 0.0 else float("nan"),
        "curve_every_10": curve,
        "decreasing_step_fraction": float(np.mean(np.diff(values) < 0.0)) if len(values) > 1 else 0.0,
    }


# --------------------------------------------------------------------------- #
# per-scan preparation
# --------------------------------------------------------------------------- #
def _prepare_scan(*, scan: int, cfg: Mapping[str, Any], ctx: RunContext,
                  cache_dir: Path, split_dir: Path, init_dir: Path,
                  view_split: str, n_views: int, split_seed: int,
                  ) -> dict[str, Any]:
    split = _split_payload(split_dir, scan, view_split)
    train_ids = [int(v) for v in split["train"]]
    validation_ids = [int(v) for v in split["validation"]]
    test_ids = [int(v) for v in split["test"]]
    if len(train_ids) != int(n_views):
        raise ValueError(f"split {view_split} has {len(train_ids)} train views, "
                         f"expected {n_views}")
    ctx.log(f"phase39: scan{scan} split={view_split} train={train_ids} "
            f"validation={validation_ids} test={test_ids}")
    train_views = load_views(cache_dir / f"scan{scan}", train_ids, TRAIN_SIZE)
    validation_views = load_views(cache_dir / f"scan{scan}", validation_ids, TRAIN_SIZE)
    test_views = load_views(cache_dir / f"scan{scan}", test_ids, TRAIN_SIZE)
    depth_dir = cache_dir / f"scan{scan}" / "depth"

    cloud, plumbing_only = _resolve_init(init_dir, scan, n_views, split_seed, cfg,
                                        train_views, ctx)
    if cloud.is_plumbing_standin:
        plumbing_only = True
    reductions = dict(cfg.get("plumbing_reductions", {})) if plumbing_only else {}
    reductions.setdefault("train_pixel_stride", int(cfg.get("train_pixel_stride", 1)))
    reductions.setdefault("eval_pixel_stride", int(cfg.get("eval_pixel_stride", 1)))
    reductions.setdefault("figure_pixel_stride", int(cfg.get("figure_pixel_stride", 1)))

    frame = frame_from_init(cloud.points_mm, train_views,
                            min_mm=float(cfg.get("unit_frame", {}).get("min_mm", 100.0)),
                            max_mm=float(cfg.get("unit_frame", {}).get("max_mm", 5000.0)))
    ctx.log(f"phase39: scan{scan} unit frame scale={frame.scale_mm:.1f} mm "
            f"origin={frame.origin_mm.round(2).tolist()}"
            + (f" [{PLUMBING}: reductions={reductions}]" if plumbing_only else ""))

    prim_cfg = dict(cfg.get("primitives", {}))
    margin = float(cfg.get("near_far", {}).get("margin", 0.15))
    t0 = time.perf_counter()
    init_scene, batch, report = build_init_scene(
        train_views, cloud, frame,
        target=int(prim_cfg.get("target", 2000)),
        min_n=int(prim_cfg.get("min", 1000)),
        max_n=int(prim_cfg.get("max", 5000)),
        radius_factor=float(prim_cfg.get("radius_factor", 1.5)),
        max_radius_mm=float(prim_cfg.get("max_radius_mm", 60.0)),
        init_thickness=float(prim_cfg.get("init_thickness", 2e-2)),
        init_omega=float(prim_cfg.get("init_omega", 1.5)),
        near_far_margin=margin,
        stride=int(reductions["train_pixel_stride"]),
        seed=int(cfg.get("seed_base", 39000)),
        normal_rule=str(prim_cfg.get("normal_rule", "point_to_mean_training_camera_centre")),
    )
    build_seconds = float(time.perf_counter() - t0)
    camera_check = _camera_check(batch, train_views)
    n_primitives = int(init_scene.n_primitives)

    # near/far of the evaluation views, from the initialisation cloud only
    init_points_mm = (np.stack([p.center for p in init_scene.primitives]) * frame.scale_mm
                      + frame.origin_mm[None, :])
    near_far_train = list(batch.near_far_mm)
    near_far_validation = near_far_from_init(validation_views, init_points_mm, margin=margin)
    near_far_test = near_far_from_init(test_views, init_points_mm, margin=margin)

    ctx.log(f"phase39: scan{scan} n_primitives={n_primitives} "
            f"ray_batch={batch.n_rays} (stride {batch.stride}) "
            f"rule='{report['primitives']['rule']}' build={build_seconds:.1f}s")
    return {
        "scan": int(scan),
        "train_views": train_views,
        "validation_views": validation_views,
        "test_views": test_views,
        "depth_dir": depth_dir,
        "cloud": cloud,
        "frame": frame,
        "plumbing_only": bool(plumbing_only),
        "reductions": dict(reductions),
        "init_scene": init_scene,
        "batch": batch,
        "init_report": report,
        "camera_check": camera_check,
        "near_far_train": near_far_train,
        "near_far_validation": near_far_validation,
        "near_far_test": near_far_test,
        "build_seconds": build_seconds,
    }


# --------------------------------------------------------------------------- #
# timing probe (one full-resolution iteration = the Phase 40 cost anchor)
# --------------------------------------------------------------------------- #
def _warmup_run(scan_ctx: Mapping[str, Any], cfg: Mapping[str, Any]) -> float:
    """Absorb the first-call cost (torch allocation/kernel setup) on a tiny cell."""
    t0 = time.perf_counter()
    warm_scene, warm_batch, _report = build_init_scene(
        scan_ctx["train_views"], scan_ctx["cloud"], scan_ctx["frame"],
        target=100, min_n=100, max_n=100,
        radius_factor=float(dict(cfg.get("primitives", {})).get("radius_factor", 1.5)),
        max_radius_mm=float(dict(cfg.get("primitives", {})).get("max_radius_mm", 60.0)),
        init_thickness=float(dict(cfg.get("primitives", {})).get("init_thickness", 2e-2)),
        init_omega=float(dict(cfg.get("primitives", {})).get("init_omega", 1.5)),
        near_far_margin=float(cfg.get("near_far", {}).get("margin", 0.15)),
        stride=8,
        seed=int(cfg.get("seed_base", 39000)),
    )
    run_cfg = _followup_config(cfg, "ContinuousThickness", 1, int(cfg.get("seed_base", 39000)))
    train_followup(warm_scene, warm_scene, RayBatch.from_rays(list(warm_batch.rays), None),
                   training_targets(warm_batch), run_cfg,
                   _renderer(cfg.get("train_renderer", {})), shape=warm_batch.shape)
    return float(time.perf_counter() - t0)


def _timing_probe(scan_ctx: Mapping[str, Any], cfg: Mapping[str, Any],
                  ctx: RunContext) -> dict[str, Any]:
    spec = dict(cfg.get("timing_probe", {}))
    if not bool(spec.get("enabled", True)):
        return {"enabled": False}
    warm_seconds = _warmup_run(scan_ctx, cfg)
    t0 = time.perf_counter()
    probe_scene, probe_batch, _report = build_init_scene(
        scan_ctx["train_views"], scan_ctx["cloud"], scan_ctx["frame"],
        target=int(spec.get("primitives", 2000)),
        min_n=int(spec.get("primitives", 2000)),
        max_n=int(spec.get("max_primitives", 5000)),
        radius_factor=float(dict(cfg.get("primitives", {})).get("radius_factor", 1.5)),
        max_radius_mm=float(dict(cfg.get("primitives", {})).get("max_radius_mm", 60.0)),
        init_thickness=float(dict(cfg.get("primitives", {})).get("init_thickness", 2e-2)),
        init_omega=float(dict(cfg.get("primitives", {})).get("init_omega", 1.5)),
        near_far_margin=float(cfg.get("near_far", {}).get("margin", 0.15)),
        stride=1,
        seed=int(cfg.get("seed_base", 39000)),
    )
    method = str(spec.get("method", "ContinuousThickness"))
    renderer = _renderer(cfg.get("train_renderer", {}))
    run_cfg = _followup_config(cfg, method, int(spec.get("iterations", 1)),
                               int(cfg.get("seed_base", 39000)))
    ray_batch = RayBatch.from_rays(list(probe_batch.rays), None)
    targets = training_targets(probe_batch)
    t_train = time.perf_counter()
    result = train_followup(probe_scene, probe_scene, ray_batch, targets, run_cfg, renderer,
                            shape=probe_batch.shape)
    seconds = float(time.perf_counter() - t_train)
    total = float(time.perf_counter() - t0)
    record = {
        "enabled": True,
        "scan": int(scan_ctx["scan"]),
        "method": method,
        "iterations": int(result.iterations_run),
        "n_rays": int(probe_batch.n_rays),
        "n_primitives": int(probe_scene.n_primitives),
        "train_mode": str(run_cfg.train_mode),
        "warmup_seconds": float(warm_seconds),
        "build_seconds": float(total - seconds),
        "train_seconds": float(seconds),
        "seconds_per_iteration": float(seconds / max(result.iterations_run, 1)),
        "plumbing_only": bool(scan_ctx["plumbing_only"]),
    }
    ctx.log(f"phase39: scan{scan_ctx['scan']} timing probe {record['n_rays']} rays "
            f"{record['n_primitives']} prims -> {record['seconds_per_iteration']:.2f} s/iteration "
            f"(warm-up {warm_seconds:.1f}s)")
    return record


# --------------------------------------------------------------------------- #
# one (scan, method) cell
# --------------------------------------------------------------------------- #
def _run_cell(scan_ctx: Mapping[str, Any], method: str, cfg: Mapping[str, Any],
              ctx: RunContext) -> tuple[dict[str, Any], dict[str, Any]]:
    iterations = int(cfg.get("iterations", 100))
    eval_mode = str(cfg.get("eval_renderer", {}).get("mode", "fixed_node"))
    eval_stride = int(scan_ctx["reductions"]["eval_pixel_stride"])
    renderer = _renderer(cfg.get("train_renderer", {}))
    eval_renderer = _renderer(cfg.get("eval_renderer", {}))
    cfg_run = _followup_config(cfg, method, iterations, int(cfg.get("seed_base", 39000)))
    ray_batch = RayBatch.from_rays(list(scan_ctx["batch"].rays), None)
    targets = training_targets(scan_ctx["batch"])

    ctx.log(f"phase39: scan{scan_ctx['scan']} {method} "
            f"n_prims={scan_ctx['init_scene'].n_primitives} "
            f"rays={scan_ctx['batch'].n_rays} iterations={iterations} "
            f"train_mode={cfg_run.train_mode}")
    t0 = time.perf_counter()
    result = train_followup(scan_ctx["init_scene"], scan_ctx["init_scene"], ray_batch,
                            targets, cfg_run, renderer, shape=scan_ctx["batch"].shape)
    train_seconds = float(time.perf_counter() - t0)

    t1 = time.perf_counter()
    train_metrics = evaluate_views(result.model, eval_renderer, eval_mode,
                                   scan_ctx["train_views"], scan_ctx["frame"],
                                   scan_ctx["near_far_train"], stride=eval_stride,
                                   depth_dir=None)
    validation_metrics = evaluate_views(result.model, eval_renderer, eval_mode,
                                        scan_ctx["validation_views"], scan_ctx["frame"],
                                        scan_ctx["near_far_validation"], stride=eval_stride,
                                        depth_dir=None)
    test_metrics = evaluate_views(result.model, eval_renderer, eval_mode,
                                  scan_ctx["test_views"], scan_ctx["frame"],
                                  scan_ctx["near_far_test"], stride=eval_stride,
                                  depth_dir=scan_ctx["depth_dir"])
    eval_seconds = float(time.perf_counter() - t1)
    eval_rays = int(sum(r["n_rays"] for split in (train_metrics, validation_metrics, test_metrics)
                    for r in split["per_view"]))

    loss = _loss_summary(result.losses)
    thickness = result.model.thickness_values().detach().cpu().numpy()
    checks = {
        "loss_decreased": bool(loss["last"] < loss["first"]),
        "loss_min_below_first": bool(loss["min"] < loss["first"]),
        "train_no_nan": bool(all(np.isfinite(v) for v in result.losses)),
        "params_finite": bool(not result.diverged),
        "eval_no_nan": bool(test_metrics["nan_count_total"] == 0
                            and train_metrics["nan_count_total"] == 0),
        "test_view_rendered": bool(np.isfinite(test_metrics["psnr_mean"])
                                   and test_metrics["coverage_mean"] > 0.0),
        "train_view_rendered": bool(np.isfinite(train_metrics["psnr_mean"])
                                    and train_metrics["coverage_mean"] > 0.0),
        "camera_pipeline": bool(
            scan_ctx["camera_check"]["ray_direction_normalized"]
            and scan_ctx["camera_check"]["near_positive"]
            and scan_ctx["camera_check"]["far_gt_near"]
            and scan_ctx["camera_check"]["pixel_ids_in_bounds"]
            and scan_ctx["camera_check"]["pixel_ids_unique"]
            and scan_ctx["camera_check"]["color_finite"]
            and scan_ctx["camera_check"]["principal_point_probe"]["in_frame"]),
        "gt_only_in_evaluation": True,
    }
    row = {
        "scan": int(scan_ctx["scan"]),
        "method": str(method),
        "appearance": str(cfg.get("appearance", "constant")),
        "train_mode": str(cfg_run.train_mode),
        "train_renderer": _renderer_summary(renderer, cfg_run.train_mode),
        "eval_renderer": _renderer_summary(eval_renderer, eval_mode),
        "n_primitives": int(scan_ctx["init_scene"].n_primitives),
        "iterations_planned": int(iterations),
        "iterations_run": int(result.iterations_run),
        "wall_seconds": float(train_seconds + eval_seconds),
        "train_seconds": float(train_seconds),
        "eval_seconds": float(eval_seconds),
        "seconds_per_iteration": float(train_seconds / max(result.iterations_run, 1)),
        "eval_rays": eval_rays,
        "eval_seconds_per_ray": float(eval_seconds / max(eval_rays, 1)),
        "diverged": bool(result.diverged),
        "loss": loss,
        "loss_parts_last": dict(result.loss_parts[-1]) if result.loss_parts else {},
        "grad_norm_mean": float(np.mean(result.grad_norms)) if result.grad_norms else float("nan"),
        "grad_norm_max": float(np.max(result.grad_norms)) if result.grad_norms else float("nan"),
        "n_quadrature_total": float(result.n_quadrature_total),
        "parameter_counts": dict(result.parameter_counts),
        "psnr_train_mean": float(train_metrics["psnr_mean"]),
        "psnr_train_min": float(train_metrics["psnr_min"]),
        "psnr_validation_mean": float(validation_metrics["psnr_mean"]),
        "psnr_test_mean": float(test_metrics["psnr_mean"]),
        "psnr_test_min": float(test_metrics["psnr_min"]),
        "psnr_test_per_view": [float(r["psnr"]) for r in test_metrics["per_view"]],
        "depth_mae_mm_test": float(test_metrics.get("depth_mae_mm_mean", float("nan"))),
        "coverage_mean_train": float(train_metrics["coverage_mean"]),
        "coverage_mean_test": float(test_metrics["coverage_mean"]),
        "nan_count_eval": int(test_metrics["nan_count_total"]
                              + validation_metrics["nan_count_total"]
                              + train_metrics["nan_count_total"]),
        "thickness_h_median_final": float(np.median(thickness)),
        "thickness_h_min_final": float(np.min(thickness)),
        "thickness_h_max_final": float(np.max(thickness)),
        "frame_scale_mm": float(scan_ctx["frame"].scale_mm),
        "init_rule": str(scan_ctx["init_report"]["primitives"]["rule"]),
        "init_n_cloud": int(scan_ctx["init_report"]["primitives"]["n_cloud"]),
        "init_n_used": int(scan_ctx["init_report"]["primitives"]["n_used"]),
        "init_n_duplicated": int(scan_ctx["init_report"]["primitives"]["n_duplicated"]),
        "train_pixel_stride": int(scan_ctx["batch"].stride),
        "n_train_rays": int(scan_ctx["batch"].n_rays),
        "mode_tag": _mode_tag(plumbing_only=bool(scan_ctx["plumbing_only"]),
                              profile=str(cfg.get("_profile", "full"))),
        "plumbing_only": bool(scan_ctx["plumbing_only"]),
        "checks": checks,
    }
    artifacts = {
        "model": result.model,
        "losses": [float(v) for v in result.losses],
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "eval_rays": eval_rays,
        "eval_seconds": eval_seconds,
    }
    ctx.log(f"phase39: scan{scan_ctx['scan']} {method} done: train={train_seconds:.1f}s "
            f"eval={eval_seconds:.1f}s loss {loss['first']:.4f}->{loss['last']:.4f} "
            f"psnr train={row['psnr_train_mean']:.2f} test={row['psnr_test_mean']:.2f} "
            f"diverged={result.diverged} nan={row['nan_count_eval']}")
    return row, artifacts


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def _scan_figure(*, scan_ctx: Mapping[str, Any], cfg: Mapping[str, Any],
                 eval_renderer: ConsistentContinuousRenderer, eval_mode: str,
                 artifacts: Mapping[str, Mapping[str, Any]], methods: Sequence[str],
                 mode_tag: str,
                 ) -> Path:
    stride = int(scan_ctx["reductions"].get("figure_pixel_stride", 1))
    show_train = int(cfg.get("figure_train_view", 0))
    show_test = int(cfg.get("figure_test_view", 0))
    train_view = scan_ctx["train_views"][show_train]
    test_view = scan_ctx["test_views"][show_test]
    frame = scan_ctx["frame"]
    th = int(cfg.get("figure_method_index", len(methods) - 1))
    th = int(np.clip(th, 0, len(methods) - 1))
    method = str(methods[th])
    model = artifacts[method]["model"]

    pred_train = render_view(model, eval_renderer, eval_mode, train_view, frame,
                             scan_ctx["near_far_train"][show_train], stride=stride)
    pred_test = render_view(model, eval_renderer, eval_mode, test_view, frame,
                            scan_ctx["near_far_test"][show_test], stride=stride)

    fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.6), layout="constrained")
    axes[0, 0].imshow(np.clip(train_view.color, 0.0, 1.0))
    axes[0, 0].set_title(f"GT train view {train_view.view_id}")
    axes[0, 1].imshow(np.clip(pred_train.buffers["color"], 0.0, 1.0))
    axes[0, 1].set_title(f"pred train view {train_view.view_id} ({method})")
    axes[0, 2].imshow(np.clip(test_view.color, 0.0, 1.0))
    axes[0, 2].set_title(f"GT test view {test_view.view_id}")
    axes[0, 3].imshow(np.clip(pred_test.buffers["color"], 0.0, 1.0))
    axes[0, 3].set_title(f"pred test view {test_view.view_id} ({method})")
    for k, name in enumerate(methods):
        axes[1, 0].plot(np.arange(1, len(artifacts[name]["losses"]) + 1),
                        artifacts[name]["losses"], label=name, lw=1.2)
    axes[1, 0].set_title("training loss (photometric L1)")
    axes[1, 0].set_xlabel("iteration")
    axes[1, 0].set_yscale("log")
    axes[1, 0].legend(fontsize=7)
    axes[1, 0].grid(alpha=0.3, which="both")
    width = 0.8 / max(len(methods), 1)
    for k, name in enumerate(methods):
        p = np.asarray([float(r["psnr"]) for r in artifacts[name]["test_metrics"]["per_view"]],
                       dtype=np.float64)
        axes[1, 1].bar(np.arange(p.size) + (k - 0.5) * width, p, width=width, label=name)
    ids = [int(r["view_id"]) for r in artifacts[method]["test_metrics"]["per_view"]]
    axes[1, 1].set_xticks(np.arange(len(ids)))
    axes[1, 1].set_xticklabels([str(v) for v in ids], fontsize=7, rotation=60)
    axes[1, 1].set_title("test-view PSNR (eval renderer)")
    axes[1, 1].set_ylabel("dB")
    axes[1, 1].legend(fontsize=6)
    axes[1, 1].grid(alpha=0.3, axis="y")
    axes[1, 2].imshow(1.0 - pred_test.buffers["transmittance"], vmin=0.0, vmax=1.0,
                      cmap="magma")
    axes[1, 2].set_title("test coverage 1 - T")
    axes[1, 3].axis("off")
    info = [
        f"scan {scan_ctx['scan']}, 6 views, split {cfg.get('view_split')}",
        f"methods: {', '.join(methods)}",
        f"train renderer: {cfg.get('train_renderer', {}).get('mode')}"
        f" node_count {cfg.get('train_renderer', {}).get('node_count')}"
        f" max_active {cfg.get('train_renderer', {}).get('max_active')}",
        f"eval renderer: {eval_mode} node_count {eval_renderer.spec.node_count}"
        f" max_active {eval_renderer.spec.max_active}",
        f"primitives {scan_ctx['init_scene'].n_primitives}"
        f" (stride {scan_ctx['batch'].stride}, rays {scan_ctx['batch'].n_rays})",
        f"unit frame {scan_ctx['frame'].scale_mm:.1f} mm",
        f"mode: {mode_tag}",
    ]
    axes[1, 3].text(0.0, 0.98, "\n".join(info), fontsize=7, va="top", family="monospace")
    for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[0, 3], axes[1, 2]):
        ax.set_xticks([])
        ax.set_yticks([])
    title = f"Phase 39 DTU smoke - scan{scan_ctx['scan']}, 6 views"
    if mode_tag != "PHASE39_FULL":
        title = f"{title} - {mode_tag}"
    fig.suptitle(title)
    out = DTU_ROOT / "figures" / f"smoke_scan{int(scan_ctx['scan'])}_views6.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Phase 40 projection (uses only the measured cost anchors)
# --------------------------------------------------------------------------- #
def _fit_cost_model(samples: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Least-squares fit of ``t_iteration = (a + b * n_primitives) * n_rays``.

    The measured iteration cost is *not* proportional to rays*primitives: the
    panel-6 exact path pays a per-ray, per-panel, per-node cost that is almost
    independent of the primitive count.  Two anchors (the full-resolution probe
    and the reduced cells) identify the per-ray and per-primitive slopes.
    """
    usable = [s for s in samples
              if int(s.get("n_rays", 0)) > 0 and int(s.get("n_primitives", 0)) > 0
              and np.isfinite(float(s.get("seconds_per_iteration", float("nan"))))]
    if len(usable) < 2:
        return {"available": False, "reason": "need at least two measured anchors"}
    rays = np.asarray([float(s["n_rays"]) for s in usable], dtype=np.float64)
    prims = np.asarray([float(s["n_primitives"]) for s in usable], dtype=np.float64)
    times = np.asarray([float(s["seconds_per_iteration"]) for s in usable], dtype=np.float64)
    design = np.stack([rays, rays * prims], axis=1)
    coef, residuals, _rank, _sv = np.linalg.lstsq(design, times, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    detail = [
        {"n_rays": int(s["n_rays"]), "n_primitives": int(s["n_primitives"]),
         "seconds_per_iteration": round(float(s["seconds_per_iteration"]), 3),
         "predicted": round(float((a + b * float(s["n_primitives"])) * float(s["n_rays"])), 3)}
        for s in usable
    ]
    return {
        "available": True,
        "form": "t_iteration = (a + b * n_primitives) * n_rays",
        "a_seconds_per_ray": a,
        "b_seconds_per_ray_primitive": b,
        "per_1k_primitives_seconds_per_ray": b * 1000.0,
        "anchors": detail,
        "residual_rms_seconds": float(np.sqrt(np.mean((design @ coef - times) ** 2))),
    }


def _phase40_projection(cfg: Mapping[str, Any], *, probes: Sequence[Mapping[str, Any]],
                        cells: Sequence[Mapping[str, Any]],
                        eval_seconds_per_ray: float, rays_per_view: int,
                        ) -> dict[str, Any]:
    grid = dict(cfg.get("phase40_grid", {}))
    iters = int(grid.get("iterations", 100))
    methods = list(grid.get("methods", ["FixedSurface", "FixedVolume",
                                        "ContinuousThickness", "HardTypeExchange"]))
    view_counts = [int(v) for v in grid.get("view_counts", [3, 6, 12])]
    scans = int(grid.get("scans", 5))
    seeds = int(grid.get("seeds", 3))
    exchange = float(grid.get("exchange_overhead", 1.2))
    prims = int(dict(cfg.get("primitives", {})).get("target", 2000))
    samples = [{"n_rays": p.get("n_rays"), "n_primitives": p.get("n_primitives"),
                "seconds_per_iteration": p.get("seconds_per_iteration")}
               for p in probes if bool(p.get("enabled", False))]
    samples += [{"n_rays": c.get("n_train_rays"), "n_primitives": c.get("n_primitives"),
                 "seconds_per_iteration": c.get("seconds_per_iteration")} for c in cells]
    model = _fit_cost_model(samples)
    if not model.get("available", False):
        return {"available": False, "reason": model.get("reason"),
                "cost_model": model}
    a = float(model["a_seconds_per_ray"])
    b = float(model["b_seconds_per_ray_primitive"])
    eval_views_fixed = 2 + 8          # validation + test views per cell
    per_method_factor = {m: (exchange if m == "HardTypeExchange" else 1.0) for m in methods}
    rows: list[dict[str, Any]] = []
    total_seconds = 0.0
    for n_views in view_counts:
        rays = n_views * rays_per_view
        t_iter = (a + b * float(prims)) * float(rays)
        eval_rays = int((n_views + eval_views_fixed) * rays_per_view)
        eval_seconds_cell = float(eval_rays) * float(eval_seconds_per_ray)
        cell_seconds = {m: float(iters * t_iter * per_method_factor[m] + eval_seconds_cell)
                        for m in methods}
        cell_total = float(sum(cell_seconds[m] for m in methods)) * scans * seeds
        total_seconds += cell_total
        rows.append({
            "n_views": int(n_views),
            "n_rays_per_iteration": int(rays),
            "seconds_per_iteration": round(t_iter, 3),
            "eval_seconds_per_cell": round(eval_seconds_cell, 2),
            "seconds_per_cell": {m: round(cell_seconds[m], 1) for m in methods},
            "cells": int(scans * len(methods) * seeds),
            "hours": round(cell_total / 3600.0, 2),
        })
    total_hours = float(total_seconds / 3600.0)
    # reduction scenarios re-evaluate the *same* cost model, never a hand factor
    scenarios: dict[str, float] = {}
    for stride, prim_setting in ((2, prims), (3, prims), (1, 1000), (2, 1000)):
        scenario_seconds = 0.0
        for n_views in view_counts:
            rays = int(n_views * rays_per_view / stride)
            t_iter = (a + b * float(prim_setting)) * float(rays)
            eval_rays = int((n_views + eval_views_fixed) * rays_per_view)
            eval_seconds_cell = float(eval_rays) * float(eval_seconds_per_ray)
            for m in methods:
                scenario_seconds += float(iters * t_iter * per_method_factor[m]
                                          + eval_seconds_cell) * scans * seeds
        scenarios[f"train_stride_{stride}_primitives_{prim_setting}"] = \
            round(scenario_seconds / 3600.0, 2)
    return {
        "available": True,
        "cost_model": {
            **model,
            "eval_seconds_per_ray": float(eval_seconds_per_ray),
            "eval_views_per_cell": int(eval_views_fixed),
            "iterations_per_cell": iters,
            "primitives_per_cell": prims,
            "hard_type_exchange_overhead": exchange,
        },
        "grid": {"scans": scans, "view_counts": view_counts, "methods": methods,
                 "seeds": seeds,
                 "cells": int(scans * len(methods) * seeds)},
        "projections": rows,
        "total_hours_full_resolution": round(total_hours, 2),
        "scenarios_hours": scenarios,
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 39 DTU smoke test")
    parser.add_argument("--config", default="configs/exp39.yaml")
    parser.add_argument("--profile", default=None,
                        help="run profile from the config (smoke | full); "
                             "default: run.profile in the config")
    args = parser.parse_args(argv)
    cfg_raw = load_config(args.config)
    profile = str(args.profile or dict(cfg_raw.get("run", {})).get("profile", "full"))
    cfg, profile_overrides = _apply_profile(cfg_raw, profile)
    ctx = RunContext("phase39", cfg, run_id=f"phase39_dtu_smoke_{profile}")
    ctx.save_config()
    set_seed(int(cfg.get("seed_base", 39000)))
    ctx.log(f"phase39: config={args.config} profile={profile} overrides={profile_overrides}")

    results_dir = Path(cfg.get("results_dir", "results/dtu"))
    cache_dir = _resolve_dir(cfg.get("cache_dir", results_dir / "cache"))
    split_dir = _resolve_dir(cfg.get("split_dir", results_dir / "splits"))
    init_dir = _resolve_dir(cfg.get("initialization_dir", results_dir / "initialization"))
    scans = [int(v) for v in cfg.get("scans", [24, 65])]
    view_split = str(cfg.get("view_split", "6views_seed0"))
    n_views = int(cfg.get("view_count", 6))
    split_seed = int(str(view_split).split("seed")[-1]) if "seed" in str(view_split) else 0
    methods = [str(m) for m in cfg.get("methods", [])]
    if not methods:
        raise ValueError("no methods configured")
    eval_mode = str(cfg.get("eval_renderer", {}).get("mode", "fixed_node"))
    eval_renderer = _renderer(cfg.get("eval_renderer", {}))

    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    scan_payloads: list[dict[str, Any]] = []
    scan_artifacts: dict[int, dict[str, Any]] = {}
    figures: list[str] = []
    probes: list[dict[str, Any]] = []
    plumbing_scans: list[int] = []
    init_source: dict[int, dict[str, Any]] = {}
    total_eval_seconds = 0.0
    total_eval_rays = 0
    total_figure_seconds = 0.0
    total_build_seconds = 0.0

    for scan in scans:
        scan_ctx = _prepare_scan(scan=scan, cfg=cfg, ctx=ctx, cache_dir=cache_dir,
                                 split_dir=split_dir, init_dir=init_dir,
                                 view_split=view_split, n_views=n_views,
                                 split_seed=split_seed)
        if scan_ctx["plumbing_only"]:
            plumbing_scans.append(int(scan))
        total_build_seconds += float(scan_ctx["build_seconds"])
        init_source[int(scan)] = {
            "path": str(scan_ctx["cloud"].path),
            "source": PLUMBING if scan_ctx["plumbing_only"] else "phase38_initialization",
            "n_points": int(scan_ctx["cloud"].n_points),
            "is_plumbing_standin": bool(scan_ctx["cloud"].is_plumbing_standin),
            "frame_scale_mm": float(scan_ctx["frame"].scale_mm),
            "reductions": dict(scan_ctx["reductions"]),
        }
        probe = _timing_probe(scan_ctx, cfg, ctx)
        probes.append(probe)

        artifacts_scan: dict[str, Any] = {}
        for method in methods:
            row, artifacts = _run_cell(scan_ctx, method, cfg, ctx)
            rows.append(row)
            artifacts_scan[method] = artifacts
            total_eval_seconds += float(artifacts["eval_seconds"])
            total_eval_rays += int(artifacts["eval_rays"])
        t_fig = time.perf_counter()
        figure = _scan_figure(scan_ctx=scan_ctx, cfg=cfg, eval_renderer=eval_renderer,
                              eval_mode=eval_mode, artifacts=artifacts_scan, methods=methods,
                              mode_tag=_mode_tag(plumbing_only=bool(scan_ctx["plumbing_only"]),
                                                 profile=profile))
        total_figure_seconds += float(time.perf_counter() - t_fig)
        figures.append(str(figure))
        ctx.log(f"phase39: wrote figure {figure}")
        scan_artifacts[int(scan)] = {
            "ctx": scan_ctx, "artifacts": artifacts_scan,
            "probe": probe,
            "rows": [r for r in rows if int(r["scan"]) == int(scan)],
        }
        scan_payloads.append({
            "scan": int(scan),
            "split": view_split,
            "view_ids": {"train": [int(v.view_id) for v in scan_ctx["train_views"]],
                         "validation": [int(v.view_id) for v in scan_ctx["validation_views"]],
                         "test": [int(v.view_id) for v in scan_ctx["test_views"]]},
            "initialization": init_source[int(scan)],
            "init_report": scan_ctx["init_report"],
            "camera_check": scan_ctx["camera_check"],
            "timing_probe": probe,
            "runs": [r for r in rows if int(r["scan"]) == int(scan)],
        })

    elapsed = float(time.perf_counter() - started)
    plumbing_only = bool(plumbing_scans)

    # ---- CSV: one row per (scan, method) ------------------------------------
    flat_rows = []
    for row in rows:
        flat = {}
        for key, value in row.items():
            if key in ("loss", "checks", "train_renderer", "eval_renderer",
                       "parameter_counts", "loss_parts_last"):
                continue
            if isinstance(value, (int, float, str, bool, np.integer, np.floating)):
                flat[key] = value
        flat["loss_first"] = row["loss"]["first"]
        flat["loss_min"] = row["loss"]["min"]
        flat["loss_last"] = row["loss"]["last"]
        flat["loss_decrease_ratio"] = row["loss"]["decrease_ratio"]
        flat["loss_decreasing_step_fraction"] = row["loss"]["decreasing_step_fraction"]
        flat["checks_all_pass"] = bool(all(bool(v) for v in row["checks"].values()))
        flat["failed_checks"] = ";".join(k for k, v in row["checks"].items() if not bool(v))
        flat_rows.append(flat)
    df = pd.DataFrame(flat_rows)
    (TABLES / "dtu").mkdir(parents=True, exist_ok=True)
    write_frame(df, "tables", "dtu/dtu_smoke_summary.csv")

    # ---- Phase 40 projection ------------------------------------------------
    rays_per_view = int(TRAIN_SIZE[0] * TRAIN_SIZE[1])
    eval_per_ray = float(total_eval_seconds / max(total_eval_rays, 1))
    projection = _phase40_projection(cfg_raw, probes=probes,
                                     cells=rows,
                                     eval_seconds_per_ray=eval_per_ray,
                                     rays_per_view=rays_per_view)

    # ---- flat smoke JSON ----------------------------------------------------
    train_seconds_total = float(sum(r["train_seconds"] for r in rows))
    mode_tag = _mode_tag(plumbing_only=plumbing_only, profile=profile)
    smoke = {
        "experiment": "phase39",
        "phase": "39_dtu_smoke",
        "mode": mode_tag,
        "mode_tag": mode_tag,
        "profile": str(profile),
        "profile_overrides": dict(profile_overrides),
        "plumbing_only": bool(plumbing_only),
        "plumbing_scans": [int(s) for s in plumbing_scans],
        "note": " | ".join(_note_parts(plumbing_only=plumbing_only, profile=profile)),
        "config_path": str(cfg.get("_config_path", args.config)),
        "environment": env_info(cfg),
        "dataset": {
            "cache_dir": str(cache_dir), "split_dir": str(split_dir),
            "initialization_dir": str(init_dir),
            "scans": [int(s) for s in scans], "view_split": view_split,
            "view_count": int(n_views), "image_size": [int(TRAIN_SIZE[0]), int(TRAIN_SIZE[1])],
            "depth_dir_note": "DTU GT depth read only in the test-view evaluation",
        },
        "methods": methods,
        "appearance": str(cfg.get("appearance", "constant")),
        "iterations": int(cfg.get("iterations", 100)),
        "train_pixel_stride": {int(p["scan"]): int(p["initialization"]["reductions"][
            "train_pixel_stride"]) for p in scan_payloads},
        "eval_pixel_stride": {int(p["scan"]): int(p["initialization"]["reductions"][
            "eval_pixel_stride"]) for p in scan_payloads},
        "loss_regime": dict(cfg.get("loss", {})),
        "gt_usage": {
            "training": ["train view RGB"],
            "training_placeholders_unused": ["depth_center", "depth_emission", "normal",
                                             "transmittance(=1, mask all False)"],
            "evaluation": ["train / validation / test view RGB", "test-view GT depth (PFM)"],
            "dtu_gt_pointcloud_used": False,
            "dtu_gt_mask_used": False,
        },
        "scans": scan_payloads,
        "runs": rows,
        "timing": {
            "wall_seconds_total": elapsed,
            "train_seconds_total": train_seconds_total,
            "eval_seconds_total": total_eval_seconds,
            "figure_seconds_total": total_figure_seconds,
            "build_seconds_total": float(total_build_seconds),
            "train_seconds_mean_per_cell": float(np.mean([r["train_seconds"] for r in rows])),
            "eval_seconds_mean_per_cell": float(np.mean([r["eval_seconds"] for r in rows])),
            "seconds_per_iteration_mean": float(np.mean([r["seconds_per_iteration"] for r in rows])),
            "timing_probes": probes,
            "eval_seconds_per_ray": eval_per_ray,
        },
        "checks_summary": {
            "all_pass": bool(all(all(bool(v) for v in r["checks"].values()) for r in rows)),
            "failed": {f"scan{r['scan']}|{r['method']}": [k for k, v in r["checks"].items()
                                                           if not bool(v)]
                       for r in rows if not all(bool(v) for v in r["checks"].values())},
            "loss_decreased": bool(all(r["checks"]["loss_decreased"] for r in rows)),
            "no_nan": bool(all(r["checks"]["eval_no_nan"] and r["checks"]["train_no_nan"]
                               for r in rows)),
            "test_view_rendered": bool(all(r["checks"]["test_view_rendered"] for r in rows)),
            "camera_pipeline": bool(all(r["checks"]["camera_pipeline"] for r in rows)),
            "diverged_cells": int(sum(1 for r in rows if r["diverged"])),
        },
        "phase40_projection": projection,
        "artifacts": {"smoke_json": str(DTU_ROOT / "logs" / "phase39_smoke.json"),
                      "table": str(TABLES / "dtu" / "dtu_smoke_summary.csv"),
                      "figures": figures},
    }
    smoke_path = DTU_ROOT / "logs" / "phase39_smoke.json"
    save_json(smoke_path, smoke)
    ctx.log(f"phase39: wrote {smoke_path}")

    summary = {
        "experiment": "phase39",
        "mode": smoke["mode"],
        "mode_tag": mode_tag,
        "profile": str(profile),
        "profile_overrides": dict(profile_overrides),
        "plumbing_only": bool(plumbing_only),
        "n_cells": int(len(rows)),
        "scans": [int(s) for s in scans],
        "methods": methods,
        "headline": {
            f"scan{r['scan']}|{r['method']}": {
                "loss_first": round(float(r["loss"]["first"]), 4),
                "loss_last": round(float(r["loss"]["last"]), 4),
                "loss_decrease_ratio": round(float(r["loss"]["decrease_ratio"]), 4),
                "psnr_train": round(float(r["psnr_train_mean"]), 2),
                "psnr_test": round(float(r["psnr_test_mean"]), 2),
                "depth_mae_mm_test": round(float(r["depth_mae_mm_test"]), 3),
                "train_seconds": round(float(r["train_seconds"]), 1),
                "seconds_per_iteration": round(float(r["seconds_per_iteration"]), 3),
                "n_primitives": int(r["n_primitives"]),
                "diverged": bool(r["diverged"]),
            }
            for r in rows
        },
        "checks_summary": smoke["checks_summary"],
        "timing": smoke["timing"],
        "phase40_projection": projection,
        "artifacts": {"smoke_json": str(smoke_path),
                      "table": str(TABLES / "dtu" / "dtu_smoke_summary.csv"),
                      "figures": figures,
                      "summary_json": str(LOGS / "phase39_summary.json")},
    }
    ctx.finish(summary)
    save_json(LOGS / "phase39_summary.json", summary)
    print(f"phase39: mode={smoke['mode']} cells={len(rows)} wall={elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
