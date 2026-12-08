"""Phase 36 - standard-dataset / real-primitive replay.

Priority list from the manual: DTU, Tanks&Temples, Mip-NeRF360, then any
released 2DGS/3DGS/Vol3DGS primitive dump.  None of these is available in this
offline workspace, so the phase reports ``not_completed`` and delivers:

* the standard-dataset conversion schema (how a real dump would map onto the
  continuous primitive: surfel -> ``h = H_SURFACE``, 3D Gaussian -> ``h = min
  scale``, fitted ``h`` if available);
* a loader validation run over the existing v0.4 replay schema;
* a record file stating exactly which assets are missing.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import LOGS, save_json
from .continuous_common import RunContext, load_config, write_frame

from eggs_proto.continuous_replay import (
    SCHEMA_VERSION,
    dump_candidates,
    save_dump,
    validate_dump,
    write_schema_markdown,
)
from eggs_proto.continuous_types import ContinuousScene

DATASET_CANDIDATES = ("DTU", "Tanks&Temples", "Mip-NeRF360",
                      "2DGS primitive dump", "3DGS primitive dump", "Vol3DGS primitive dump")

CONVERSION_NOTES = """## Converting a real primitive dump to the continuous family

The continuous primitive stores `(mu, u, v, n, s_u, s_v, h, tau, colour)`.
A released dataset gives some of these directly, the rest through a declared
convention (the manual forbids inventing numbers silently):

| source representation | mapping |
|---|---|
| 2DGS / EGGS surfel | `n` = surfel normal, `s_u/s_v` = tangent scales, `h = H_SURFACE (1e-4)`, `tau = Omega 2 pi s_u s_v` with `Omega = -log(1-opacity)` |
| 3DGS volume Gaussian | rotate the covariance to axes; `n` = smallest axis, `h` = smallest scale, `s_u/s_v` = other two, `tau = Omega 2 pi s_u s_v`; `Omega` normalised by the *longest* axis (see `continuous_types.as_gaussian3d`) |
| a fitted continuous model | direct: store `h` as fitted, `tau` as integrated density |
| camera / dataset | `rays_origin`, `rays_direction`, `rays_near/far`, `rays_pixel_id` per image |

Without one of these three mappings a dump cannot be replayed without changing
the geometry, which is why Phase 36 cannot be substituted by a toy scene.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 36 standard replay")
    parser.add_argument("--config", default="configs/exp36.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase36", cfg, run_id="phase36_standard_replay")
    ctx.save_config()

    replay_dir = Path(cfg.get("replay_dir", "results/replay"))
    replay_dir.mkdir(parents=True, exist_ok=True)
    base = cfg.get("base_dir", ".")
    globs = list(cfg.get("dump_globs", ["results/replay/*.npz", "../data/*.npz"]))
    candidates = [p for p in dump_candidates(globs, base) if "template" not in p.name.lower()]
    ctx.log(f"phase36: {len(candidates)} candidate dumps for standard replay")

    schema_path = write_schema_markdown(replay_dir / "standard_replay_schema.md")
    with schema_path.open("a", encoding="utf-8") as handle:
        handle.write("\n" + CONVERSION_NOTES)

    template = ContinuousScene(name="standard_replay_template")
    template_path = save_dump(template, replay_dir / "standard_replay_template.npz",
                             source="standard-schema-template",
                             notes="zero primitives, valid schema")
    template_errors = validate_dump(template_path)

    records: list[dict[str, Any]] = []
    if candidates:
        from eggs_proto.continuous_replay import load_dump
        from eggs_proto.renderer_consistency import lpips_status

        for path in candidates:
            errors = validate_dump(path)
            records.append({
                "asset": str(path),
                "dataset": "unknown",
                "status": "renderer_only" if not errors else "invalid",
                "errors": "; ".join(errors),
                "schema_version": SCHEMA_VERSION,
            })
        status = "completed_renderer_only"
    else:
        status = "not_completed"
        for dataset in DATASET_CANDIDATES:
            records.append({
                "asset": dataset,
                "dataset": dataset,
                "status": "not_completed",
                "reason": "no dataset files, no released primitive dump, no network access offline",
                "schema_version": SCHEMA_VERSION,
            })

    df = pd.DataFrame(records)
    write_frame(df, "raw", "phase36_records.parquet")
    write_frame(df, "tables", "phase36_replay.csv")

    payload = {
        "experiment": "phase36",
        "status": status,
        "schema_version": SCHEMA_VERSION,
        "schema_path": str(schema_path),
        "template_path": str(template_path),
        "template_validation_errors": template_errors,
        "dataset_candidates": list(DATASET_CANDIDATES),
        "candidates_found": [str(p) for p in candidates],
        "note": ("no standard dataset or released primitive dump is available offline; "
                 "reported as not_completed, no toy scene substituted"),
    }
    ctx.finish(payload)
    save_json(LOGS / "phase36_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
