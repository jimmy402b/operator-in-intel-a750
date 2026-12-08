"""Phase 29 - real primitive replay.

No real Gaussian primitive dump is available for this prototype (no EGGS / 2DGS /
3DGS / Vol3DGS export was provided).  The phase therefore delivers the unified
schema, the loader and its validation, reports ``not_completed`` and does **not**
substitute a toy scene for the real replay.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd

from .common import LOGS, save_json
from .continuous_common import RunContext, load_config, render_config, write_frame

from eggs_proto.continuous_replay import (
    SCHEMA_VERSION,
    dump_candidates,
    load_dump,
    save_dump,
    validate_dump,
    write_schema_markdown,
)
from eggs_proto.continuous_renderer import render_buffers_continuous
from eggs_proto.continuous_types import ContinuousScene


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 29 real replay")
    parser.add_argument("--config", default="configs/exp29.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    ctx = RunContext("phase29", cfg, run_id="phase29_real_replay")
    ctx.save_config()

    replay_dir = cfg.get("replay_dir", "results/replay")
    globs = list(cfg.get("dump_globs", ["*.npz", "dumps/*.npz", "../data/*.npz"]))
    base = cfg.get("base_dir", ".")
    candidates = [p for p in dump_candidates(globs, base) if "template" not in p.name.lower()]
    ctx.log(f"phase29: {len(candidates)} candidate dump files")

    # always deliver the schema + a zero-primitive template + validation
    schema_path = write_schema_markdown(f"{replay_dir}/continuous_replay_schema.md")
    template_scene = ContinuousScene(name="zero_primitive_template")
    template_path = save_dump(template_scene, f"{replay_dir}/continuous_replay_template.npz",
                             source="schema-template", notes="zero primitives, valid schema")
    template_errors = validate_dump(template_path)

    records: list[dict[str, Any]] = []
    status = "not_completed"
    if candidates:
        rc = render_config(cfg, mode="exact")
        for path in candidates:
            errors = validate_dump(path)
            if errors:
                records.append({"dump": str(path), "status": "invalid", "errors": "; ".join(errors)})
                continue
            scene = load_dump(path)
            buf = render_buffers_continuous(scene, rc, mode="exact")
            records.append({
                "dump": str(path), "status": "renderer_only",
                "n_primitives": int(scene.n_primitives),
                "n_rays": int(len(scene.rays)),
                "h_min": float(scene.thicknesses().min()) if scene.n_primitives else float("nan"),
                "h_max": float(scene.thicknesses().max()) if scene.n_primitives else float("nan"),
                "h_median": float(np.median(scene.thicknesses())) if scene.n_primitives else float("nan"),
                "alpha_mean": float(np.mean(1.0 - buf["transmittance"])) if len(scene.rays) else float("nan"),
                "quadrature_mean": float(np.mean(buf["n_quadrature"])) if len(scene.rays) else float("nan"),
                "nan_count": int(np.sum(~np.isfinite(buf["color"]))),
                "ground_truth": "absent",
            })
        status = "completed_renderer_only"

    df = pd.DataFrame(records) if records else pd.DataFrame([{
        "dump": "(none)", "status": "not_completed",
        "reason": "no real Gaussian primitive dump was provided",
    }])
    write_frame(df, "raw", "phase29_records.parquet")

    payload = {
        "experiment": "phase29",
        "status": status,
        "schema_version": SCHEMA_VERSION,
        "schema_path": str(schema_path),
        "template_path": str(template_path),
        "template_validation_errors": template_errors,
        "candidates": [str(p) for p in candidates],
        "n_records": int(len(df)),
        "note": ("no real primitive dump -> not_completed; schema, loader and "
                 "validation tests delivered; no toy scene was used as a substitute"),
    }
    ctx.finish(payload)
    save_json(LOGS / "phase29_summary.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
