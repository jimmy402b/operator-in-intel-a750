"""Phase 12 - real primitive replay.

Requires an external primitive dump (EGGS / 2DGS / 3DGS export).  **None is
available in this workspace**, so this experiment does exactly what the manual
demands: it defines the unified ``.npz`` schema, writes a *schema template* (zero
primitives - explicitly not a toy replay), validates that the loader works, and
records ``Phase 12 not completed`` with the scanned paths.

If a dump appears later, drop its path into ``configs/exp12.yaml`` (or put a
``.npz`` under ``data/``) and rerun; the replay then compares fast / oracle /
budgeted routing on real primitives.

Outputs
-------
``results/replay/replay_schema.md`` / ``replay_template.npz``
``results/raw/phase12_records.parquet``
``results/logs/phase12_summary.json``
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from .common import RAW, RunContext, build_render_config, load_config, save_json, write_table

from eggs_proto.budget_policy import make_policy
from eggs_proto.metrics import rgb_mse, spearman
from eggs_proto.render_core import RayBatch, compute_ray_risk, render_rays
from eggs_proto.replay_io import (
    REQUIRED_KEYS,
    find_available_dumps,
    load_replay_as_scene,
    save_replay,
    schema_documentation,
    validate_replay,
)


def schema_template() -> dict[str, np.ndarray]:
    """A schema-valid, genuinely empty template (no toy scene pretending to be real)."""
    directions = np.tile(np.array([0.0, 0.0, 1.0]), (1, 2, 2, 1))
    return {
        "means": np.zeros((0, 3)),
        "covariances": np.zeros((0, 3, 3)),
        "opacities": np.zeros((0,)),
        "colors": np.zeros((0, 3)),
        "camera_origins": np.zeros((1, 3)),
        "camera_directions": directions,
        "camera_near": np.array([0.05]),
        "camera_far": np.array([1e4]),
        "meta": np.array('{"provenance": "schema template only - NO real primitives"}'),
    }


def replay_evaluation(
    scene: Any,
    cfg: Any,
    budgets: list[float],
    policies: list[str],
    seed: int,
) -> list[dict[str, Any]]:
    """fast / oracle / budgeted routing on one replay camera."""
    batch = RayBatch.from_rays(scene.rays, cfg)
    fast = render_rays(scene, batch, "fast", cfg)
    oracle = render_rays(scene, batch, "oracle", cfg)
    risk_info = compute_ray_risk(scene, batch, cfg)
    risk = risk_info["risk"]
    true_error = np.linalg.norm(fast.color.numpy() - oracle.color.numpy(), axis=1)
    rows: list[dict[str, Any]] = [
        {
            "policy": "fast",
            "budget_requested": 0.0,
            "exact_fraction": 0.0,
            "rgb_mse": rgb_mse(fast.color.numpy(), oracle.color.numpy()),
            "n_rays": int(batch.n_rays),
            "risk_error_spearman": spearman(risk, true_error),
            "n_gaussians": len(scene.gaussians_3d),
            "n_surfels": len(scene.surfels_2d),
            "seed": int(seed),
        },
        {
            "policy": "oracle",
            "budget_requested": 1.0,
            "exact_fraction": 1.0,
            "rgb_mse": 0.0,
            "n_rays": int(batch.n_rays),
            "risk_error_spearman": spearman(risk, true_error),
            "n_gaussians": len(scene.gaussians_3d),
            "n_surfels": len(scene.surfels_2d),
            "seed": int(seed),
        },
    ]
    for policy_name in policies:
        for budget in budgets:
            policy = make_policy(policy_name, budget_fraction=budget, seed=seed)
            mask = policy.select_exact_rays(
                risk, np.ones(risk.size, dtype=bool), budget_fraction=budget,
                depth=fast.depth_center.numpy(), rng=np.random.default_rng(seed),
            )
            pred = fast.color.numpy().copy()
            pred[mask] = oracle.color.numpy()[mask]
            rows.append({
                "policy": policy_name,
                "budget_requested": float(budget),
                "exact_fraction": float(mask.mean()),
                "rgb_mse": rgb_mse(pred, oracle.color.numpy()),
                "n_rays": int(batch.n_rays),
                "risk_error_spearman": spearman(risk, true_error),
                "n_gaussians": len(scene.gaussians_3d),
                "n_surfels": len(scene.surfels_2d),
                "seed": int(seed),
            })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dump", default="", help="explicit path to a replay .npz")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    render_cfg = build_render_config(cfg)
    run = RunContext("phase12", cfg, run_id="phase12", seed=0)
    run.save_config()
    started = time.perf_counter()

    schema_path = Path(cfg.get("schema_output", "results/replay/replay_schema.md"))
    template_path = Path(cfg.get("template_output", "results/replay/replay_template.npz"))
    schema_path = schema_path if schema_path.is_absolute() else Path.cwd() / schema_path
    template_path = template_path if template_path.is_absolute() else Path.cwd() / template_path
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    template_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.write_text(schema_documentation(), encoding="utf-8")
    template = schema_template()
    save_replay(template_path, template, meta={"purpose": "schema template; zero primitives"})
    summary_tpl = validate_replay(template)
    run.log(f"wrote replay schema to {schema_path} and template to {template_path}: {summary_tpl}")

    dump_candidates: list[Path] = []
    if args.dump:
        dump_candidates.append(Path(args.dump))
    dump_candidates.extend(Path(p) for p in cfg.get("dump_paths", []))
    scanned = find_available_dumps(list(cfg.get("candidate_dirs", [])) or None)
    candidates = [p for p in dump_candidates if p.exists()] + [p for p in scanned if p not in dump_candidates]
    template_resolved = template_path.resolve()
    candidates = [p for p in candidates if p.resolve() != template_resolved]

    records: list[dict[str, Any]] = []
    status = "not_completed"
    reason = "no real primitive dump available (EGGS/2DGS/3DGS export is not released in this workspace)"
    if candidates:
        budgets = [float(b) for b in cfg.get("budgets", [0.05, 0.1, 0.2, 1.0])]
        policies = list(cfg.get("policies", ["GlobalTopRisk", "RandomBudget"]))
        for path in candidates:
            try:
                scene, meta = load_replay_as_scene(path)
                if scene.n_primitives == 0:
                    raise ValueError("replay contains zero primitives (schema template?)")
            except Exception as exc:  # schema/loading problem is a *recorded* failure
                records.append({"status": "failed", "path": str(path), "error": repr(exc)})
                continue
            try:
                rows = replay_evaluation(scene, render_cfg, budgets, policies, seed=0)
            except Exception as exc:
                records.append({"status": "failed", "path": str(path), "error": repr(exc)})
                continue
            for row in rows:
                row["status"] = "completed"
                row["path"] = str(path)
                records.append(row)
        status = "completed" if any(r.get("status") == "completed" for r in records) else "failed"
        reason = ""
    else:
        records.append({
            "status": status,
            "reason": reason,
            "schema_path": str(schema_path),
            "template_path": str(template_path),
            "template_summary": str(summary_tpl),
            "scanned_dump_paths": ";".join(str(p) for p in scanned) or "",
            "required_keys": ";".join(REQUIRED_KEYS),
        })

    write_table(records, RAW / "phase12_records.parquet")
    payload = {
        "status": status,
        "reason": reason,
        "records": len(records),
        "n_candidates": len(candidates),
        "candidates": [str(p) for p in candidates],
        "schema_path": str(schema_path),
        "template_path": str(template_path),
        "template_summary": summary_tpl,
        "elapsed_seconds": time.perf_counter() - started,
        "note": "a toy scene is never used as a stand-in for a real replay",
    }
    save_json(RAW.parent / "logs" / "phase12_summary.json", payload)
    run.finish(payload)
    run.log(f"phase 12 status: {status} ({reason})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
