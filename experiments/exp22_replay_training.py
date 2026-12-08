"""Phase 22 - replay training on real primitives.

Requires a real Gaussian primitive dump (EGGS / 2DGS / 3DGS export).  None exists
in this workspace, so the deliverable is the *training* replay schema, a
schema-valid zero-primitive template and a loader that already works; the phase
records ``not_completed`` with the scanned paths.  No toy scene is substituted.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from .common import RAW, RunContext, load_config, save_json, write_table
from .v03_common import build_render_config

from eggs_proto.replay_io import (
    REQUIRED_KEYS,
    find_available_dumps,
    load_replay_as_scene,
    save_replay,
    schema_documentation,
    validate_replay,
)


TRAINING_SCHEMA_NOTE = """

Training-replay extension (Phase 22)
------------------------------------
In addition to the rendering keys, a *training* replay must provide the target
images that the optimisation regresses towards:

``target_images``   [M, H, W, 3]   ground truth per camera (required for training)

The loader converts one camera into a ``Scene`` (``load_replay_as_scene``); the
trainer then optimises the initialised primitives towards ``target_images`` with
the same selective-exact machinery as the synthetic phases.
"""


def template() -> dict[str, np.ndarray]:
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
        "target_images": np.zeros((1, 2, 2, 3)),
        "meta": np.array('{"provenance": "training schema template only - NO real primitives"}'),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dump", default="")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run = RunContext("phase22", cfg, run_id="phase22", seed=int(cfg.get("seed_base", 22000)))
    run.save_config()
    started = time.perf_counter()

    schema_path = Path(cfg.get("schema_output", "results/replay/replay_training_schema.md"))
    template_path = Path(cfg.get("template_output", "results/replay/replay_training_template.npz"))
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    template_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.write_text(schema_documentation() + TRAINING_SCHEMA_NOTE, encoding="utf-8")
    payload = template()
    save_replay(template_path, payload, meta={"purpose": "training schema template; zero primitives"})
    summary = validate_replay(payload)
    run.log(f"training replay schema written: {schema_path} / {template_path} ({summary})")

    candidates: list[Path] = []
    if args.dump:
        candidates.append(Path(args.dump))
    candidates.extend(Path(p) for p in cfg.get("dump_paths", []))
    candidates.extend(find_available_dumps(list(cfg.get("candidate_dirs", [])) or None))
    template_resolved = template_path.resolve()
    candidates = [p for p in candidates if p.exists() and p.resolve() != template_resolved]

    records: list[dict[str, Any]] = []
    status = "not_completed"
    reason = "no real Gaussian primitive dump available (EGGS/2DGS/3DGS export not released in this workspace)"
    if candidates:
        from .v03_common import run_one  # only needed if a dump exists

        status = "failed"
        reason = "replay found but the training path could not be completed"
        for path in candidates:
            try:
                scene, meta = load_replay_as_scene(path)
                records.append({
                    "status": "found",
                    "path": str(path),
                    "n_gaussians": meta["n_gaussians"],
                    "n_surfels": meta["n_surfels"],
                    "n_cameras": meta["n_cameras"],
                    "note": "training-replay conversion available via replay_io.load_replay_as_scene",
                })
            except Exception as exc:  # recorded, not hidden
                records.append({"status": "failed", "path": str(path), "error": repr(exc)})
    else:
        records.append({
            "status": status,
            "reason": reason,
            "schema_path": str(schema_path),
            "template_path": str(template_path),
            "template_summary": str(summary),
            "required_keys": ";".join(REQUIRED_KEYS),
        })

    write_table(records, RAW / "phase22_records.parquet")
    payload_out = {
        "status": status,
        "reason": reason,
        "schema_path": str(schema_path),
        "template_path": str(template_path),
        "template_summary": summary,
        "n_candidates": len(candidates),
        "elapsed_seconds": time.perf_counter() - started,
        "note": "no toy scene was used as a substitute for a real replay",
    }
    save_json(RAW.parent / "logs" / "phase22_summary.json", payload_out)
    run.finish(payload_out)
    run.log(f"phase 22 status: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
