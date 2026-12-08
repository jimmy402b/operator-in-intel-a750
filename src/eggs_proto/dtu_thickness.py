"""Phase 42 - DTU thickness and geometry analysis (read-only consumer).

This module only *reads* Phase 40 products (``results/dtu/runs/<cell_id>/``).
It never trains, never touches the DTU dataset assets and never re-runs a cell.

What Phase 40 stores about thickness
------------------------------------
Per cell, ``cell.json`` carries ``thickness_final``: five scalars recorded at the
last iteration by ``eggs_proto.dtu_device.train_resident`` (``h_buf[it, 0:5]``)::

    h_mean, h_median, h_log_std, h_floor_fraction, h_cap_fraction

with the exact harness definitions

* ``h_floor_fraction = mean(h <= 1.5 * optimizer.h_min)``      (dtu_device.py)
* ``h_cap_fraction   = mean(h >= 0.9 * optimizer.h_max)``      (dtu_device.py)

The per-primitive thickness vector itself is *not* part of the original Phase 40
product, and it cannot be recovered from ``prediction.ply``: the PLY written by
``exp40_dtu_main._write_ply`` only carries ``x, y, z, nx, ny, nz`` and the
surface-proxy extraction voxel-dedupes the lattice offsets, so there is no
primitive index and no thickness attribute to map back.  Cells produced by the
patched Phase 40 (``artifacts.save_thickness_arrays: true``) additionally ship:

* ``primitive_thickness.npy`` - float64 vector, one value per primitive
* ``thickness_trace.npz``    - per-iteration ``h_*`` aggregates every N steps

This module detects both layouts (``thickness_source`` column) and never assumes
the arrays exist, so old and new cells are analysed by the same code.

Region rule (must stay in sync with ``configs/exp42.yaml``)
-----------------------------------------------------------
Given ``h_median`` and the two reference levels (``floor_ref = 1e-4`` = the
FixedSurface harness level, ``cap_ref = 5e-2`` = the FixedVolume harness level)::

    t = (log(h_median) - log(floor_ref)) / (log(cap_ref) - log(floor_ref))    clipped to [0, 1]

* ``t < t0``                    -> ``surface_like``
* ``t0 <= t <= t1``             -> ``shell_like``
* ``t > t1``                    -> ``volume_like``   (t0/t1 = median_thirds)

and, independently, a dominance label from the *fractions*::

    h_cap_fraction >= dominance_threshold    -> volume_dominant
    h_floor_fraction >= dominance_threshold  -> surface_dominant
    otherwise                                -> mixed_shell

The reported ``region_label`` is the dominance label when one applies, else the
median-position label.  Both parts are reported separately so the rule can be
audited without recomputation.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODE_FULL = "PHASE40_FULL"
MODE_SMOKE = "PHASE40_SMOKE_REDUCED"

# Harness constants (eggs_proto.continuous_types / thickness_schedules).
H_SURFACE = 1.0e-4
H_VOLUME = 5.0e-2
H_MIN_DEFAULT = 1.0e-5
H_MAX_DEFAULT = 5.0e-2
FLOOR_FRACTION_MULTIPLIER = 1.5
CAP_FRACTION_MULTIPLIER = 0.9

THICKNESS_FEATURES: tuple[str, ...] = (
    "h_mean", "h_median", "h_log_std", "h_floor_fraction", "h_cap_fraction",
)

EXCHANGE_METHOD = "HardTypeExchange"

# Properties that would make per-point thickness recoverable from the PLY.
PLY_THICKNESS_NAME_HINTS: tuple[str, ...] = (
    "thickness", "h", "h_mean", "h_median", "scale_h", "sigma_h", "primitive",
)

DEFAULT_REGIONS: dict[str, Any] = {
    "floor_ref": H_SURFACE,
    "cap_ref": H_VOLUME,
    "h_min": H_MIN_DEFAULT,
    "h_max": H_MAX_DEFAULT,
    "median_thirds": [0.34, 0.66],
    "labels": ["surface_like", "shell_like", "volume_like"],
    "dominance_threshold": 0.5,
    "dominant_floor_label": "surface_dominant",
    "dominant_cap_label": "volume_dominant",
    "mixed_label": "mixed_shell",
    "mixed_log_std_threshold": 0.5,
}

DEFAULT_PARETO: dict[str, Any] = {
    "appearance_metric": "psnr_test_masked",
    "geometry_metrics": ["depth_mae_mm_test"],
    "chamfer_metric": "chamfer_mean_mm",
    "group_by": ["views"],
    "min_group_size": 2,
    "chamfer_source_note": (
        "chamfer values are merged from the Phase 41 geometry table when that table "
        "exists; otherwise the geometry axis falls back to the Phase 40 cell-level "
        "depth MAE (depth_mae_mm_test)"
    ),
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def resolve_dir(value: Any) -> Path:
    """Resolve a config path relative to the project root."""
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_ROOT / path


def _num(mapping: Mapping[str, Any], key: str, default: float = float("nan")) -> float:
    value = mapping.get(key, default)
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _get(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if isinstance(mapping, Mapping) and key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# PLY inspection (used to *prove* whether thickness is recoverable)
# --------------------------------------------------------------------------- #
def read_ply_header(path: str | Path, max_bytes: int = 8192) -> dict[str, Any]:
    """Parse the ASCII header of a binary PLY without reading the payload."""
    path = Path(path)
    header_lines: list[str] = []
    with path.open("rb") as handle:
        for _ in range(200):
            raw = handle.readline()
            if not raw:
                break
            line = raw.decode("ascii", "replace").strip()
            header_lines.append(line)
            if line == "end_header":
                break
    properties: list[str] = []
    comments: list[str] = []
    elements: list[dict[str, Any]] = []
    fmt = ""
    for line in header_lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = " ".join(parts[1:])
        elif parts[0] == "comment":
            comments.append(" ".join(parts[1:]))
        elif parts[0] == "element":
            elements.append({"name": parts[1], "count": int(parts[2])})
        elif parts[0] == "property":
            properties.append(parts[-1])
    vertex = next((e for e in elements if e["name"] == "vertex"), None)
    return {
        "format": fmt,
        "comments": comments,
        "elements": elements,
        "vertex_count": int(vertex["count"]) if vertex else None,
        "properties": properties,
        "thickness_like_properties": [p for p in properties
                                      if any(h in p.lower() for h in
                                             PLY_THICKNESS_NAME_HINTS)],
    }


def ply_thickness_recoverable(header: Mapping[str, Any]) -> bool:
    """True only if the PLY carries a per-vertex thickness-like attribute."""
    return bool(header.get("thickness_like_properties"))


# --------------------------------------------------------------------------- #
# Phase 40 cell loading
# --------------------------------------------------------------------------- #
_CELL_ID = re.compile(
    r"scan(\d+)_views(\d+)_seed(\d+)_(\w+)$", re.IGNORECASE)


def parse_cell_id(cell_id: str) -> dict[str, Any]:
    """Parse ``scan<scan>_views<views>_seed<seed>_<method>``; fields stay None if absent."""
    match = _CELL_ID.match(str(cell_id))
    if not match:
        return {"scan": None, "views": None, "seed": None, "method_from_id": None}
    return {
        "scan": int(match.group(1)),
        "views": int(match.group(2)),
        "seed": int(match.group(3)),
        "method_from_id": match.group(4),
    }


def iter_cell_dirs(runs_dir: str | Path) -> list[Path]:
    path = Path(runs_dir)
    if not path.exists():
        return []
    return sorted(p for p in path.iterdir() if p.is_dir())


def thickness_artifact_paths(cell_dir: str | Path) -> dict[str, Path | None]:
    """Locate the (optional) per-primitive / per-iteration thickness artefacts."""
    cell_dir = Path(cell_dir)
    return {
        "primitive_thickness": (cell_dir / "primitive_thickness.npy")
        if (cell_dir / "primitive_thickness.npy").exists() else None,
        "thickness_trace": (cell_dir / "thickness_trace.npz")
        if (cell_dir / "thickness_trace.npz").exists() else None,
    }


def load_primitive_thickness(cell_dir: str | Path) -> np.ndarray | None:
    """Load ``primitive_thickness.npy`` (float64 vector) if the patched Phase 40 wrote it."""
    path = thickness_artifact_paths(cell_dir)["primitive_thickness"]
    if path is None:
        return None
    try:
        values = np.asarray(np.load(path), dtype=np.float64).reshape(-1)
    except Exception:  # pragma: no cover - corrupt artefact
        return None
    return values if values.size else None


def load_thickness_trace(cell_dir: str | Path) -> dict[str, np.ndarray] | None:
    """Load ``thickness_trace.npz`` (per-iteration h_* aggregates) if present."""
    path = thickness_artifact_paths(cell_dir)["thickness_trace"]
    if path is None:
        return None
    try:
        with np.load(path) as payload:
            return {key: np.asarray(payload[key]) for key in payload.files}
    except Exception:  # pragma: no cover - corrupt artefact
        return None


def load_cell_record(cell_dir: str | Path) -> dict[str, Any] | None:
    """Read ``cell.json``; returns None when the file is missing or unreadable."""
    path = Path(cell_dir) / "cell.json"
    if not path.exists():
        return None
    try:
        payload = read_json(path)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def scan_runs_dir(runs_dir: str | Path, *, expected_mode_tags: Sequence[str],
                  include_smoke: bool) -> dict[str, Any]:
    """Inventory every cell directory without any analysis."""
    dirs = iter_cell_dirs(runs_dir)
    expected = {str(tag) for tag in expected_mode_tags} or {MODE_FULL}
    inventory: dict[str, Any] = {
        "runs_dir": str(runs_dir),
        "runs_dir_exists": Path(runs_dir).exists(),
        "n_cell_dirs": len(dirs),
        "n_with_cell_json": 0,
        "n_with_done_json": 0,
        "n_with_prediction_ply": 0,
        "n_unreadable": 0,
        "mode_tags": {},
        "cells": [],
        "excluded": [],
        "expected_mode_tags": sorted(expected),
        "include_smoke": bool(include_smoke),
    }
    accepted: list[Path] = []
    for cell_dir in dirs:
        record = load_cell_record(cell_dir)
        if record is None:
            inventory["n_unreadable"] += 1
            inventory["excluded"].append({"cell_id": cell_dir.name,
                                          "reason": "cell.json missing or unreadable"})
            continue
        inventory["n_with_cell_json"] += 1
        mode_tag = str(record.get("mode_tag", "UNKNOWN"))
        inventory["mode_tags"][mode_tag] = int(inventory["mode_tags"].get(mode_tag, 0)) + 1
        if (cell_dir / "done.json").exists():
            inventory["n_with_done_json"] += 1
        if (cell_dir / "prediction.ply").exists():
            inventory["n_with_prediction_ply"] += 1
        smoke = bool(record.get("smoke", False)) or mode_tag == MODE_SMOKE
        if mode_tag not in expected:
            inventory["excluded"].append({
                "cell_id": cell_dir.name, "mode_tag": mode_tag,
                "reason": f"mode_tag not in {sorted(expected)}"})
            continue
        if smoke and not include_smoke:
            inventory["excluded"].append({
                "cell_id": cell_dir.name, "mode_tag": mode_tag,
                "reason": "smoke cell (PHASE40_SMOKE_REDUCED) excluded by config"})
            continue
        accepted.append(cell_dir)
        inventory["cells"].append({
            "cell_id": str(record.get("cell_id", cell_dir.name)),
            "dir": str(cell_dir),
            "mode_tag": mode_tag,
            "smoke": smoke,
            "scan": _get(record, "scan"),
            "views": _get(record, "views"),
            "method": _get(record, "method"),
            "seed": _get(record, "seed"),
            "status": _get(record, "status"),
        })
    inventory["n_accepted"] = len(accepted)
    inventory["n_full"] = int(sum(1 for c in inventory["cells"] if not c["smoke"]))
    inventory["accepted_dirs"] = accepted
    return inventory


# --------------------------------------------------------------------------- #
# region rule
# --------------------------------------------------------------------------- #
def region_rule(regions: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Normalise the region rule from the config and add an audit description."""
    spec = dict(DEFAULT_REGIONS)
    if regions:
        spec.update({k: v for k, v in dict(regions).items() if v is not None})
    thirds = [float(v) for v in list(spec.get("median_thirds", [0.34, 0.66]))[:2]]
    if len(thirds) != 2:
        thirds = [0.34, 0.66]
    labels = [str(v) for v in list(spec.get("labels", DEFAULT_REGIONS["labels"]))[:3]]
    if len(labels) != 3:
        labels = list(DEFAULT_REGIONS["labels"])
    out = {
        "floor_ref": float(spec["floor_ref"]),
        "cap_ref": float(spec["cap_ref"]),
        "h_min": float(spec.get("h_min", H_MIN_DEFAULT)),
        "h_max": float(spec.get("h_max", H_MAX_DEFAULT)),
        "median_thirds": thirds,
        "labels": labels,
        "dominance_threshold": float(spec["dominance_threshold"]),
        "dominant_floor_label": str(spec["dominant_floor_label"]),
        "dominant_cap_label": str(spec["dominant_cap_label"]),
        "mixed_label": str(spec["mixed_label"]),
        "mixed_log_std_threshold": float(spec.get("mixed_log_std_threshold", 0.5)),
    }
    out["description"] = (
        "t = (log(h_median) - log(floor_ref)) / (log(cap_ref) - log(floor_ref)), "
        "clipped to [0, 1]; h_median below floor_ref clamps to t=0 and h_median above "
        "cap_ref clamps to t=1. labels by position: t < thirds[0] -> labels[0], "
        "thirds[0] <= t <= thirds[1] -> labels[1], t > thirds[1] -> labels[2]. "
        "dominance labels: h_cap_fraction >= dominance_threshold -> "
        "dominant_cap_label, h_floor_fraction >= dominance_threshold -> "
        "dominant_floor_label. A cell without a dominant fraction but with "
        "h_log_std >= mixed_log_std_threshold is labelled mixed_label (its "
        "distribution spans the surface and volume levels at once). Otherwise "
        "region_label = the position label."
    )
    out["floor_fraction_definition"] = (
        f"h_floor_fraction = fraction of primitives with h <= "
        f"{FLOOR_FRACTION_MULTIPLIER} * h_min, with h_min = {out['h_min']} "
        f"(Phase 40 harness: optimizer.h_min, dtu_device.py train_resident)"
    )
    out["cap_fraction_definition"] = (
        f"h_cap_fraction = fraction of primitives with h >= "
        f"{CAP_FRACTION_MULTIPLIER} * h_max, with h_max = {out['h_max']} "
        f"(Phase 40 harness: optimizer.h_max, dtu_device.py train_resident)"
    )
    out["reference_levels"] = {
        "floor_ref": {"value": out["floor_ref"],
                      "meaning": "FixedSurface harness level H_SURFACE"},
        "cap_ref": {"value": out["cap_ref"],
                    "meaning": "FixedVolume harness level H_VOLUME"},
    }
    return out


def thickness_log_position(h_median: float, floor_ref: float, cap_ref: float) -> float:
    """Log-normalised position of h_median between the two reference levels."""
    if not (math.isfinite(h_median) and h_median > 0.0):
        return float("nan")
    span = math.log(cap_ref) - math.log(floor_ref)
    if span <= 0.0:  # pragma: no cover - guard
        return float("nan")
    t = (math.log(h_median) - math.log(floor_ref)) / span
    return float(min(1.0, max(0.0, t)))


def classify_region_by_median(position: float, thirds: Sequence[float],
                              labels: Sequence[str]) -> str:
    if not math.isfinite(position):
        return "unavailable"
    if position < float(thirds[0]):
        return str(labels[0])
    if position > float(thirds[1]):
        return str(labels[2])
    return str(labels[1])


def classify_region_by_fraction(cap_fraction: float, floor_fraction: float,
                                rule: Mapping[str, Any]) -> str:
    threshold = float(rule["dominance_threshold"])
    if math.isfinite(cap_fraction) and cap_fraction >= threshold:
        return str(rule["dominant_cap_label"])
    if math.isfinite(floor_fraction) and floor_fraction >= threshold:
        return str(rule["dominant_floor_label"])
    return str(rule["mixed_label"])


def classify_region_combined(by_median: str, by_fraction: str, h_log_std: float,
                             mixed_label: str, mixed_log_std_threshold: float) -> str:
    """Combine the dominance / wide-distribution / median-position labels."""
    if "dominant" in str(by_fraction):
        return str(by_fraction)
    if math.isfinite(h_log_std) and h_log_std >= float(mixed_log_std_threshold):
        return str(mixed_label)
    return str(by_median)


# --------------------------------------------------------------------------- #
# thickness features from a primitive vector (new-layout cells only)
# --------------------------------------------------------------------------- #
def thickness_array_stats(values: np.ndarray, rule: Mapping[str, Any],
                          *, bins: int = 40) -> dict[str, Any]:
    """Distribution descriptors of a per-primitive thickness vector."""
    h = np.asarray(values, dtype=np.float64).reshape(-1)
    h = h[np.isfinite(h)]
    if h.size == 0:
        return {"n_primitives_array": 0}
    positive = np.clip(h, 1e-30, None)
    logs = np.log(positive)
    h_min = float(rule.get("h_min", H_MIN_DEFAULT))
    h_max = float(rule.get("h_max", H_MAX_DEFAULT))
    quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
    out: dict[str, Any] = {
        "n_primitives_array": int(h.size),
        "h_min_array": float(h.min()),
        "h_max_array": float(h.max()),
        "h_mean_array": float(h.mean()),
        "h_median_array": float(np.median(h)),
        "h_log_std_array": float(np.std(logs)),
        "h_floor_fraction_array": float(np.mean(
            h <= FLOOR_FRACTION_MULTIPLIER * h_min)),
        "h_cap_fraction_array": float(np.mean(
            h >= CAP_FRACTION_MULTIPLIER * h_max)),
    }
    for q in quantiles:
        out[f"h_p{int(round(q * 100)):02d}_array"] = float(np.quantile(h, q))
    # log-spaced histogram over [floor_ref, cap_ref] extended to the observed range
    lo = min(float(rule["floor_ref"]), float(h.min()))
    hi = max(float(rule["cap_ref"]), float(h.max()))
    if lo <= 0.0:
        lo = float(np.min(positive))
    hi = max(hi, lo * 1.0001)
    edges = np.exp(np.linspace(np.log(lo), np.log(hi), int(bins) + 1))
    counts, _ = np.histogram(h, bins=edges)
    out["histogram_log_edges"] = [float(v) for v in edges]
    out["histogram_counts"] = [int(v) for v in counts]
    return out


# --------------------------------------------------------------------------- #
# one cell -> one flat row
# --------------------------------------------------------------------------- #
def _coverage_test(record: Mapping[str, Any]) -> float:
    coverage = _get(record, "coverage_mean", default={})
    if isinstance(coverage, Mapping):
        return _num(coverage, "test")
    return _num(record, "coverage_mean")


def _primitive_values(record: Mapping[str, Any], cell_dir: Path | None) -> np.ndarray | None:
    """Per-primitive thickness vector: on-disk artefact, else an in-memory injection.

    The ``primitive_thickness_values`` key is only used by the module's own
    selftest (no Phase 40 product ever writes it into ``cell.json``).
    """
    injected = record.get("primitive_thickness_values")
    if injected is not None:
        return np.asarray(injected, dtype=np.float64).reshape(-1)
    if cell_dir is None:
        return None
    return load_primitive_thickness(cell_dir)


def thickness_source_label(record: Mapping[str, Any], cell_dir: Path | None,
                           values: np.ndarray | None) -> str:
    """Which thickness product this cell exposes: aggregate only, or the full vector."""
    has_aggregate = isinstance(record.get("thickness_final"), Mapping) and bool(
        record.get("thickness_final"))
    trace = None
    if isinstance(record.get("thickness_trace"), Mapping):
        trace = record["thickness_trace"]
    elif cell_dir is not None:
        trace = load_thickness_trace(cell_dir)
    if values is not None:
        return "primitive_array" if trace is None else "primitive_array+trace"
    if has_aggregate:
        return "aggregate_only+trace" if trace is not None else "aggregate_only"
    return "unavailable"


def cell_thickness_row(record: Mapping[str, Any], cell_dir: Path | None,
                       rule: Mapping[str, Any], *, bins: int = 40) -> dict[str, Any]:
    """Flatten one Phase 40 ``cell.json`` (plus optional artefacts) into an analysis row."""
    cell_id = str(_get(record, "cell_id", default=(cell_dir.name if cell_dir else "unknown")))
    parsed = parse_cell_id(cell_id)
    scan = _get(record, "scan")
    views = _get(record, "views")
    seed = _get(record, "seed")
    method = _get(record, "method")
    scan = int(scan) if scan is not None else (parsed["scan"] if parsed["scan"] is not None
                                               else -1)
    views = int(views) if views is not None else (parsed["views"] if parsed["views"]
                                                  is not None else -1)
    seed = int(seed) if seed is not None else (parsed["seed"] if parsed["seed"] is not None
                                               else -1)
    method = str(method) if method is not None else str(parsed["method_from_id"] or "unknown")

    thickness = _get(record, "thickness_final", default={})
    thickness = thickness if isinstance(thickness, Mapping) else {}
    values = _primitive_values(record, cell_dir)
    trace: dict[str, Any] | None = None
    if isinstance(record.get("thickness_trace"), Mapping):
        trace = dict(record["thickness_trace"])
    elif cell_dir is not None:
        trace = load_thickness_trace(cell_dir)
    source = thickness_source_label(record, cell_dir, values)

    features = {name: _num(thickness, name) for name in THICKNESS_FEATURES}
    position = thickness_log_position(features["h_median"], rule["floor_ref"],
                                      rule["cap_ref"])
    by_median = classify_region_by_median(position, rule["median_thirds"], rule["labels"])
    by_fraction = classify_region_by_fraction(features["h_cap_fraction"],
                                              features["h_floor_fraction"], rule)
    label = classify_region_combined(by_median, by_fraction, features["h_log_std"],
                                     str(rule["mixed_label"]),
                                     float(rule.get("mixed_log_std_threshold", 0.5)))
    iteration_value = _num(thickness, "iteration")

    row: dict[str, Any] = {
        "cell_id": cell_id,
        "scan": scan,
        "views": views,
        "method": method,
        "seed": seed,
        "split": str(_get(record, "split", default="unknown")),
        "mode_tag": str(_get(record, "mode_tag", default="UNKNOWN")),
        "smoke": bool(_get(record, "smoke", default=False)),
        "status": str(_get(record, "status", default="unknown")),
        "iterations_planned": int(_get(record, "iterations_planned", default=-1) or -1),
        "iterations_run": int(_get(record, "iterations_run", default=-1) or -1),
        "n_primitives": int(_get(record, "n_primitives", default=0) or 0),
        "thickness_iteration": int(iteration_value) if math.isfinite(iteration_value) else -1,
        **features,
        "thickness_log_position": position,
        "region_by_median": by_median,
        "region_by_fraction": by_fraction,
        "region_label": label,
        "thickness_source": source,
        "thickness_trace_points": int(len(trace.get("iteration", []))) if trace else 0,
        "psnr_test_masked": _num(_get(record, "psnr", default={}), "test_masked"),
        "psnr_test_unmasked": _num(_get(record, "psnr", default={}), "test_unmasked"),
        "psnr_validation_masked": _num(_get(record, "psnr", default={}),
                                       "validation_masked"),
        "depth_mae_mm_test": _num(record, "depth_mae_mm_test"),
        "depth_mae_mm_validation": _num(record, "depth_mae_mm_validation"),
        "coverage_mean_test": _coverage_test(record),
        "exchange_flips": int(_num(record, "exchange_flips", default=0.0)) if
        math.isfinite(_num(record, "exchange_flips", default=0.0)) else 0,
        "flip_capable_method": method == EXCHANGE_METHOD,
        "diverged": bool(_get(record, "diverged", default=False)),
        "nan_count_eval": int(_num(record, "nan_count_eval", default=0.0)),
        "n_points_prediction": int(_num(_get(record, "prediction_cloud", default={}),
                                        "n_points", default=0.0)),
        "chamfer_mean_mm": float("nan"),
        "_cell_dir": str(cell_dir) if cell_dir else "",
    }
    if values is not None:
        row.update(thickness_array_stats(values, rule, bins=bins))
    if trace:
        h_median_trace = np.asarray(trace.get("h_median", []), dtype=np.float64)
        row["thickness_trace_n_points"] = int(h_median_trace.size)
        if h_median_trace.size:
            row["h_median_trace_first"] = float(h_median_trace[0])
            row["h_median_trace_last"] = float(h_median_trace[-1])
            row["h_median_trace_max"] = float(np.max(h_median_trace))
    return row


def load_runs(runs_dir: str | Path, rule: Mapping[str, Any], *,
              inventory: Mapping[str, Any] | None = None,
              expected_mode_tags: Sequence[str] = (MODE_FULL,),
              include_smoke: bool = False, bins: int = 40,
              scans: Sequence[int] | None = None,
              ) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Load every accepted cell into (cells frame, inventory, raw records)."""
    if inventory is None:
        inventory = scan_runs_dir(runs_dir, expected_mode_tags=expected_mode_tags,
                                  include_smoke=include_smoke)
    else:
        inventory = dict(inventory)
    accepted = list(inventory.get("accepted_dirs", []))
    rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for cell_dir in accepted:
        record = load_cell_record(cell_dir)
        if record is None:  # pragma: no cover - guarded by scan_runs_dir
            continue
        row = cell_thickness_row(record, cell_dir, rule, bins=bins)
        if scans and row["scan"] not in set(int(s) for s in scans):
            continue
        rows.append(row)
        records.append(record)
    inventory.pop("accepted_dirs", None)
    frame = pd.DataFrame(rows)
    return frame, inventory, records


# --------------------------------------------------------------------------- #
# Phase 41 chamfer merge (optional, read-only)
# --------------------------------------------------------------------------- #
def merge_chamfer(frame: pd.DataFrame, table_path: str | Path | None,
                  column: str = "chamfer_mean_mm", *, stats_column: str = "available",
                  ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach real Chamfer values from the Phase 41 geometry table when it exists."""
    info: dict[str, Any] = {
        "table": str(table_path) if table_path else None,
        "column": column,
        "used": False,
        "n_matched": 0,
        "reason": "",
    }
    out = frame.copy()
    if column not in out.columns:
        out[column] = float("nan")
    if table_path is None:
        info["reason"] = "no Phase 41 geometry table configured"
        return out, info
    path = Path(table_path)
    if not path.exists():
        info["reason"] = f"Phase 41 geometry table not found: {path}"
        return out, info
    try:
        table = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - corrupt table
        info["reason"] = f"Phase 41 geometry table unreadable: {exc}"
        return out, info
    if "run_id" not in table.columns:
        info["reason"] = "Phase 41 geometry table has no run_id column"
        return out, info
    # Phase 41 writes prefixed metric columns (e.g. masked_chamfer_mean_mm) plus
    # a per-row 'available' flag; accept both the bare and the prefixed names.
    candidates = [column]
    if column == "chamfer_mean_mm":
        candidates = [c for c in table.columns
                      if c.endswith("chamfer_mean_mm")]
        info["candidate_columns"] = candidates
    chosen = None
    for candidate in candidates:
        if candidate in table.columns:
            chosen = candidate
            break
    if chosen is None:
        info["reason"] = f"no chamfer column in {sorted(candidates)}"
        return out, info
    sub = table[["run_id", chosen]].copy()
    sub["run_id"] = sub["run_id"].astype(str)
    sub = sub.rename(columns={chosen: column})
    if stats_column and stats_column in table.columns:
        keep = table[stats_column].astype(bool).to_numpy()
        sub = sub.loc[keep]
    if chosen != "masked_chamfer_mean_mm" and "masked_chamfer_mean_mm" in table.columns:
        info["also_available"] = "masked_chamfer_mean_mm"
    merged = out.merge(sub.drop_duplicates("run_id"), left_on="cell_id",
                       right_on="run_id", how="left", suffixes=("", "_p41"))
    if "run_id" in merged.columns:
        merged = merged.drop(columns=["run_id"])
    if column + "_p41" in merged.columns:  # pragma: no cover - name collision guard
        merged[column] = merged[column + "_p41"]
        merged = merged.drop(columns=[column + "_p41"])
    n_matched = int(merged[column].notna().sum())
    info["used"] = n_matched > 0
    info["n_matched"] = n_matched
    info["n_table_rows"] = int(len(table))
    info["column_used"] = chosen
    info["reason"] = ("merged from the Phase 41 geometry table" if n_matched
                      else "Phase 41 table has no row matching the analysed cells")
    # merge() rebuilds the frame: keep the private dir hint column
    return merged, info


# --------------------------------------------------------------------------- #
# aggregates
# --------------------------------------------------------------------------- #
def summary_frame(rows: pd.DataFrame, *, analysis_status: str) -> pd.DataFrame:
    """Cell-level table (the canonical ``dtu_thickness_summary.csv`` content)."""
    out = rows.copy()
    out["analysis_status"] = str(analysis_status)
    ordered = [
        "analysis_status", "cell_id", "scan", "views", "method", "seed", "split",
        "mode_tag", "smoke", "status", "iterations_planned", "iterations_run",
        "n_primitives", "thickness_iteration", "thickness_source",
        "thickness_trace_n_points",
        *THICKNESS_FEATURES, "thickness_log_position",
        "region_by_median", "region_by_fraction", "region_label",
        "h_min_array", "h_max_array", "h_p05_array", "h_p25_array", "h_p50_array",
        "h_p75_array", "h_p95_array", "h_floor_fraction_array", "h_cap_fraction_array",
        "h_median_trace_first", "h_median_trace_last", "h_median_trace_max",
        "psnr_test_masked", "psnr_test_unmasked", "psnr_validation_masked",
        "depth_mae_mm_test", "depth_mae_mm_validation", "coverage_mean_test",
        "chamfer_mean_mm", "exchange_flips", "flip_capable_method", "diverged",
        "nan_count_eval", "n_points_prediction",
    ]
    available = [c for c in ordered if c in out.columns]
    return out.reindex(columns=available)


_AGG_METRICS: tuple[str, ...] = (
    "h_mean", "h_median", "h_log_std", "h_floor_fraction", "h_cap_fraction",
    "thickness_log_position", "depth_mae_mm_test", "psnr_test_masked",
    "psnr_test_unmasked", "chamfer_mean_mm", "n_primitives",
)


def views_frame(frame: pd.DataFrame, *, analysis_status: str,
                by: Sequence[str] = ("scan", "method", "views")) -> pd.DataFrame:
    """Per (scan, method, views) aggregate: the train-view-count comparison table."""
    by = [c for c in by if c in frame.columns]
    if frame.empty or not by:
        return pd.DataFrame(columns=["analysis_status", *by, "n_cells",
                                     "n_seeds", "exchange_flips_sum",
                                     "exchange_flips_note", "region_label"])
    rows: list[dict[str, Any]] = []
    for key, sub in frame.groupby(by, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row: dict[str, Any] = {name: value for name, value in zip(by, key)}
        row["analysis_status"] = str(analysis_status)
        row["n_cells"] = int(len(sub))
        seeds = (pd.to_numeric(sub["seed"], errors="coerce").nunique()
                 if "seed" in sub.columns else -1)
        row["n_seeds"] = int(seeds)
        for metric in _AGG_METRICS:
            if metric not in sub.columns:
                continue
            values = pd.to_numeric(sub[metric], errors="coerce").dropna().to_numpy()
            if values.size == 0:
                row[f"{metric}_mean"] = float("nan")
                row[f"{metric}_std"] = float("nan")
                continue
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = (float(np.std(values, ddof=1))
                                    if values.size > 1 else 0.0)
        # region label: majority vote
        labels = sub.get("region_label")
        if labels is not None and len(labels.dropna()):
            row["region_label"] = str(labels.value_counts().index[0])
        row["exchange_flips_sum"] = int(pd.to_numeric(sub.get("exchange_flips"),
                                                      errors="coerce").fillna(0).sum())
        methods = set(str(v) for v in sub.get("method", pd.Series(dtype=str)).unique())
        row["exchange_flips_note"] = ("flip-capable" if EXCHANGE_METHOD in methods
                                      else "zero by construction (method has no type switch)")
        rows.append(row)
    return pd.DataFrame(rows)


def exchange_frame(frame: pd.DataFrame, *, analysis_status: str) -> pd.DataFrame:
    """Type-switch count table per (scan, method, views), with zero-by-construction flags."""
    if frame.empty:
        return pd.DataFrame(columns=["analysis_status", "scan", "method", "views",
                                     "n_cells", "exchange_flips_sum",
                                     "exchange_flips_mean", "exchange_flips_max",
                                     "flip_capable_method", "note"])
    rows: list[dict[str, Any]] = []
    for key, sub in frame.groupby(["scan", "method", "views"], dropna=False, sort=True):
        scan, method, views = key
        flips = pd.to_numeric(sub["exchange_flips"], errors="coerce").fillna(0).to_numpy()
        capable = str(method) == EXCHANGE_METHOD
        rows.append({
            "analysis_status": str(analysis_status),
            "scan": int(scan), "method": str(method), "views": int(views),
            "n_cells": int(len(sub)),
            "exchange_flips_sum": int(flips.sum()),
            "exchange_flips_mean": float(flips.mean()) if flips.size else float("nan"),
            "exchange_flips_max": int(flips.max()) if flips.size else 0,
            "flip_capable_method": bool(capable),
            "note": ("HardTypeExchange only: the type-switch rule runs for 'discrete' "
                     "thickness mode" if capable
                     else "fixed/learnable thickness: exchange_flips is 0 by construction"),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# correlations
# --------------------------------------------------------------------------- #
def _is_constant(values: np.ndarray) -> bool:
    """Constant check with a relative tolerance (float64 repeats are not bit-exact)."""
    if values.size == 0:
        return True
    spread = float(np.max(values) - np.min(values))
    scale = max(1.0, float(np.max(np.abs(values)))
                if np.isfinite(np.max(np.abs(values))) else 1.0)
    return spread <= 1e-12 * scale


def correlate(x: np.ndarray, y: np.ndarray, *, min_n: int, label: str,
              ) -> dict[str, Any]:
    """Pearson + Spearman with an explicit insufficient-sample / constant-input status."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    out: dict[str, Any] = {
        "pair": label, "n": n, "min_n": int(min_n),
        "pearson_r": float("nan"), "pearson_p": float("nan"),
        "spearman_r": float("nan"), "spearman_p": float("nan"),
        "status": "ok", "note": "",
    }
    if n < max(3, int(min_n)):
        out["status"] = f"insufficient_sample (n={n} < min_n={int(min_n)})"
        out["note"] = "no correlation reported: the sample is too small to interpret"
        return out
    xv, yv = x[mask], y[mask]
    if _is_constant(xv) or _is_constant(yv):
        out["status"] = "constant_input"
        out["note"] = ("one side is constant (the discrete/fixed thickness modes "
                       "hold h at a floor or cap level)")
        return out
    try:
        import warnings

        from scipy import stats

        with warnings.catch_warnings():
            # constant input is already detected above; scipy still warns on ties
            warnings.simplefilter("ignore")
            pearson = stats.pearsonr(xv, yv)
            spearman = stats.spearmanr(xv, yv)
        out["pearson_r"] = float(pearson.statistic)
        out["pearson_p"] = float(pearson.pvalue)
        out["spearman_r"] = float(spearman.statistic)
        out["spearman_p"] = float(spearman.pvalue)
    except Exception as exc:  # pragma: no cover - scipy guard
        out["status"] = "error"
        out["note"] = f"scipy correlation failed: {exc}"
    return out


def correlation_block(frame: pd.DataFrame, pairs: Sequence[Sequence[str]], *,
                      min_n: int, group_cols: Sequence[str] = ("method",),
                      ) -> list[dict[str, Any]]:
    """Correlate thickness features against geometry/appearance metrics.

    Computed for the pooled sample and, when ``group_cols`` is given, inside every
    group (that is where the sample-size caveat usually triggers).
    """
    rows: list[dict[str, Any]] = []
    for x_name, y_name in pairs:
        if x_name not in frame.columns or y_name not in frame.columns:
            continue
        rows.append({
            "scope": "pooled", **{c: "all" for c in group_cols},
            **correlate(frame[x_name].to_numpy(), frame[y_name].to_numpy(),
                        min_n=min_n, label=f"{x_name} vs {y_name}")})
        for group_key, sub in frame.groupby(list(group_cols), dropna=False, sort=True):
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            rows.append({
                "scope": "group", **{c: v for c, v in zip(group_cols, group_key)},
                **correlate(sub[x_name].to_numpy(), sub[y_name].to_numpy(),
                            min_n=min_n, label=f"{x_name} vs {y_name}")})
    return rows


def view_level_rows(records: Sequence[Mapping[str, Any]],
                    frame: pd.DataFrame) -> pd.DataFrame:
    """Per-view depth residual rows joined with the cell-level thickness features."""
    keyed = frame.set_index("cell_id", drop=False)
    rows: list[dict[str, Any]] = []
    for record in records:
        cell_id = str(record.get("cell_id", "unknown"))
        if cell_id not in keyed.index:
            continue
        features = keyed.loc[cell_id]
        if isinstance(features, pd.DataFrame):  # pragma: no cover - duplicate ids
            features = features.iloc[0]
        for split, entries in (record.get("eval_per_view") or {}).items():
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, Mapping):
                    continue
                depth_mae = _num(entry, "depth_mae_mm")
                if not math.isfinite(depth_mae):
                    continue
                rows.append({
                    "cell_id": cell_id,
                    "split": str(split),
                    "view_id": int(_num(entry, "view_id", default=-1.0)),
                    "depth_mae_mm": depth_mae,
                    "psnr_masked": _num(entry, "psnr_masked"),
                    "mask_fraction": _num(entry, "mask_fraction"),
                    "h_median": float(features.get("h_median", float("nan"))),
                    "h_cap_fraction": float(features.get("h_cap_fraction", float("nan"))),
                    "h_floor_fraction": float(features.get("h_floor_fraction", float("nan"))),
                    "h_log_std": float(features.get("h_log_std", float("nan"))),
                    "views": int(features.get("views", -1)),
                    "method": str(features.get("method", "unknown")),
                    "scan": int(features.get("scan", -1)),
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Pareto
# --------------------------------------------------------------------------- #
def pareto_mask(x: np.ndarray, y: np.ndarray, *, maximize_x: bool = True,
                minimize_y: bool = True) -> np.ndarray:
    """Non-dominated mask for (maximise x, minimise y); NaN points are never on the front."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = x.size
    front = np.zeros(n, dtype=bool)
    valid = np.isfinite(x) & np.isfinite(y)
    sx = x if maximize_x else -x
    sy = y if minimize_y else -y
    for i in range(n):
        if not valid[i]:
            continue
        dominated = False
        for j in range(n):
            if i == j or not valid[j]:
                continue
            if (sx[j] >= sx[i]) and (sy[j] <= sy[i]) and \
                    ((sx[j] > sx[i]) or (sy[j] < sy[i])):
                dominated = True
                break
        front[i] = not dominated
    return front


def pareto_frame(frame: pd.DataFrame, *, metrics: Sequence[str],
                 appearance_metric: str, group_by: Sequence[str] = ("views",),
                 min_group_size: int = 2, analysis_status: str = "ok",
                 ) -> pd.DataFrame:
    """Pareto table: one row per (cell, geometry metric) with the front flag."""
    group_by = [c for c in group_by if c in frame.columns]
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        if metric not in frame.columns:
            continue
        groups: list[tuple[Any, pd.DataFrame]] = []
        if group_by:
            for key, sub in frame.groupby(group_by, dropna=False, sort=True):
                groups.append((key, sub))
        else:
            groups.append(((), frame))
        for key, sub in groups:
            if not isinstance(key, tuple):
                key = (key,)
            x = pd.to_numeric(sub[appearance_metric], errors="coerce").to_numpy()
            y = pd.to_numeric(sub[metric], errors="coerce").to_numpy()
            n = int(sub.shape[0])
            if n < int(min_group_size):
                front = np.zeros(n, dtype=bool)
                status = f"group_too_small (n={n} < min_group_size={int(min_group_size)})"
            else:
                front = pareto_mask(x, y, maximize_x=True, minimize_y=True)
                status = str(analysis_status)
            for position, (_, record_row) in enumerate(sub.iterrows()):
                rows.append({
                    "analysis_status": status,
                    "geometry_metric": str(metric),
                    "appearance_metric": str(appearance_metric),
                    **{c: record_row.get(c) for c in group_by},
                    "cell_id": str(record_row.get("cell_id", "unknown")),
                    "method": str(record_row.get("method", "unknown")),
                    "scan": record_row.get("scan"),
                    "seed": record_row.get("seed"),
                    "appearance_value": float(x[position]) if np.size(x) else float("nan"),
                    "geometry_value": float(y[position]) if np.size(y) else float("nan"),
                    "is_pareto": bool(front[position]),
                    "n_in_group": n,
                })
    return pd.DataFrame(rows)


def pareto_summary(pareto: pd.DataFrame) -> list[dict[str, Any]]:
    """Compact per (metric, group) summary of the Pareto table."""
    if pareto.empty:
        return []
    out: list[dict[str, Any]] = []
    group_cols = ["geometry_metric"] + (["views"] if "views" in pareto.columns else [])
    for keys, sub in pareto.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        entry = {name: value for name, value in zip(group_cols, keys)}
        entry["n_points"] = int(len(sub))
        entry["n_pareto"] = int(sub["is_pareto"].sum())
        entry["analysis_status"] = str(sub["analysis_status"].iloc[0])
        entry["pareto_cells"] = [str(v) for v in sub.loc[sub["is_pareto"], "cell_id"]]
        out.append(entry)
    return out


def load_primitive_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Load per-primitive thickness vectors for the cells of a frame (may be empty)."""
    arrays: dict[str, np.ndarray] = {}
    if frame.empty or "_cell_dir" not in frame.columns:
        return arrays
    for _, row in frame.iterrows():
        cell_id = str(row.get("cell_id", "unknown"))
        cell_dir = str(row.get("_cell_dir", "") or "")
        if not cell_dir:
            continue
        values = load_primitive_thickness(cell_dir)
        if values is not None:
            arrays[cell_id] = values
    return arrays


# --------------------------------------------------------------------------- #
# selftest (known answer, in-memory synthetic records)
# --------------------------------------------------------------------------- #
def synthetic_records(views: Sequence[int] = (3, 6, 12),
                      methods: Sequence[str] = ("FixedSurface", "FixedVolume",
                                                "ContinuousThickness",
                                                "HardTypeExchange"),
                      seeds: Sequence[int] = (0, 1), scan: int = 24,
                      *, with_primitive_arrays: bool = True) -> list[dict[str, Any]]:
    """Deterministic in-memory Phase 40-shaped records with known-answer behaviour.

    Construction (all values are synthetic, never written to disk):
    * FixedSurface -> h_median = 1e-4, cap fraction 0, floor fraction 0
    * FixedVolume  -> h_median = 5e-2, cap fraction 1, floor fraction 0
    * ContinuousThickness -> log(h_median) grows with the train-view count
    * HardTypeExchange    -> h_median between the two levels, cap fraction 0.4
    * geometry improves with the train-view count, so the correlation
      (h_median vs depth_mae_mm_test) is positive by construction
    """
    records: list[dict[str, Any]] = []
    for views_count in views:
        view_gain = {3: 0.0, 6: 1.0, 12: 2.0}.get(int(views_count), 1.0)
        for method in methods:
            for seed in seeds:
                cell_id = f"scan{scan}_views{int(views_count)}_seed{int(seed)}_{method}"
                thickness_final: dict[str, Any] = {"iteration": 300}
                if method == "FixedVolume":
                    thickness_final.update(h_mean=H_VOLUME, h_median=H_VOLUME,
                                           h_log_std=0.0, h_floor_fraction=0.0,
                                           h_cap_fraction=1.0)
                elif method == "FixedSurface":
                    thickness_final.update(h_mean=H_SURFACE, h_median=H_SURFACE,
                                           h_log_std=0.0, h_floor_fraction=0.0,
                                           h_cap_fraction=0.0)
                elif method == "HardTypeExchange":
                    most = H_VOLUME * 0.5
                    thickness_final.update(
                        h_mean=0.4 * H_VOLUME + 0.6 * H_SURFACE,
                        h_median=most,
                        h_log_std=0.6 + 0.02 * seed,
                        h_floor_fraction=0.6, h_cap_fraction=0.4)
                else:  # ContinuousThickness
                    h_median = H_SURFACE * math.exp(1.1 * (view_gain + 0.1 * seed))
                    thickness_final.update(
                        h_mean=h_median * 1.1, h_median=h_median,
                        h_log_std=0.35 - 0.05 * view_gain,
                        h_floor_fraction=0.0, h_cap_fraction=0.0)
                depth_mae = 120.0 - 6.0 * view_gain + 3.0 * seed + \
                    (0.0 if method != "FixedSurface" else 12.0)
                psnr = 10.5 + 0.9 * view_gain - 0.2 * seed + \
                    (0.35 if method == "ContinuousThickness" else 0.0)
                flips = 0
                if method == "HardTypeExchange":
                    flips = int(round(4 * views_count * (1 + seed)))
                record = {
                    "experiment": "phase40",
                    "cell_id": cell_id,
                    "status": "ok",
                    "mode_tag": MODE_FULL,
                    "smoke": False,
                    "scan": int(scan), "views": int(views_count), "method": method,
                    "seed": int(seed), "split": f"{int(views_count)}views_seed{int(seed)}",
                    "iterations_planned": 300, "iterations_run": 300,
                    "n_primitives": 2000,
                    "thickness_final": thickness_final,
                    "diverged": False, "nan_count_eval": 0,
                    "exchange_flips": flips,
                    "psnr": {"test_masked": psnr, "test_unmasked": psnr - 0.2,
                             "validation_masked": psnr - 1.5},
                    "depth_mae_mm_test": depth_mae,
                    "depth_mae_mm_validation": depth_mae * 0.8,
                    "coverage_mean": {"train": 0.9, "validation": 0.9, "test": 0.9},
                    "prediction_cloud": {"n_points": 9993},
                    "eval_per_view": {"test": [
                        {"view_id": 100 + i, "psnr_masked": psnr - 0.5 * i,
                         "depth_mae_mm": depth_mae + 4.0 * i} for i in range(3)]},
                }
                if with_primitive_arrays and method != "FixedSurface":
                    # deterministic per-primitive vector with a known median
                    center = float(thickness_final["h_median"])
                    offsets = np.linspace(-0.35, 0.35, 2000)
                    record["primitive_thickness_values"] = np.clip(
                        center * np.exp(offsets), 1e-6, None)
                records.append(record)
    return records


def selftest(min_n: int = 8, *, n_primitives_check: bool = True) -> dict[str, Any]:
    """Run the analysis pipeline on synthetic records and check known answers."""
    rule = region_rule(DEFAULT_REGIONS)
    records = synthetic_records()
    frame = pd.DataFrame([cell_thickness_row(r, None, rule) for r in records])
    checks: dict[str, Any] = {}

    # 1. region rule known answers
    fixed_surface = frame[frame["method"] == "FixedSurface"].iloc[0]
    fixed_volume = frame[frame["method"] == "FixedVolume"].iloc[0]
    checks["fixed_surface_region"] = {
        "region_label": str(fixed_surface["region_label"]),
        "pass": str(fixed_surface["region_label"]) in ("surface_like",
                                                       "surface_dominant"),
    }
    checks["fixed_volume_region"] = {
        "region_label": str(fixed_volume["region_label"]),
        "pass": str(fixed_volume["region_label"]) in ("volume_like", "volume_dominant"),
    }

    # 2. thickness sources
    sources = frame["thickness_source"].value_counts().to_dict()
    checks["thickness_sources"] = {"counts": {k: int(v) for k, v in sources.items()},
                                    "pass": ("aggregate_only" in sources
                                             and "primitive_array" in sources)}

    # 3. per-primitive array stats agree with the recorded aggregate
    continuous = frame[frame["method"] == "ContinuousThickness"]
    if n_primitives_check and not continuous.empty:
        row = continuous.iloc[0]
        recorded = float(row["h_median"])
        recovered = float(row["h_median_array"])
        rel = abs(recovered - recorded) / max(recorded, 1e-12)
        checks["array_median_matches_recorded"] = {
            "recorded": recorded, "from_array": recovered, "relative_error": rel,
            "pass": bool(rel < 0.02),
        }

    # 4. correlation sign (h_median grows as depth MAE falls -> negative)
    corr = correlate(continuous["h_median"].to_numpy(),
                     continuous["depth_mae_mm_test"].to_numpy(), min_n=3,
                     label="h_median vs depth_mae_mm_test")
    checks["correlation_synthetic"] = {
        **{k: corr[k] for k in ("n", "pearson_r", "spearman_r", "status")},
        "pass": bool(corr["status"] == "ok" and math.isfinite(corr["pearson_r"])
                     and corr["pearson_r"] < 0.0),
    }

    # 5. pareto front on synthetic points
    pareto = pareto_frame(frame, metrics=["depth_mae_mm_test"],
                          appearance_metric="psnr_test_masked", group_by=("views",))
    n_pareto = int(pareto["is_pareto"].sum()) if not pareto.empty else 0
    # reference implementation (independent of pareto_frame)
    reference = 0
    for _, sub in frame.groupby("views"):
        reference += int(pareto_mask(sub["psnr_test_masked"].to_numpy(),
                                     sub["depth_mae_mm_test"].to_numpy()).sum())
    checks["pareto_front"] = {"n_pareto": n_pareto, "reference": reference,
                              "pass": bool(n_pareto == reference and n_pareto > 0)}

    # 6. exchange flips bookkeeping
    exchange = exchange_frame(frame, analysis_status="ok")
    flips_total = int(frame["exchange_flips"].sum())
    checks["exchange_flips"] = {
        "total_from_cells": flips_total,
        "total_from_table": int(exchange["exchange_flips_sum"].sum()),
        "non_capable_total": int(frame.loc[~frame["flip_capable_method"],
                                           "exchange_flips"].sum()),
        "pass": bool(int(exchange["exchange_flips_sum"].sum()) == flips_total
                     and int(frame.loc[~frame["flip_capable_method"],
                                       "exchange_flips"].sum()) == 0
                     and flips_total > 0),
    }

    # 7. insufficient-sample annotation
    few = frame.head(4)
    small = correlate(few["h_median"].to_numpy(), few["depth_mae_mm_test"].to_numpy(),
                      min_n=8, label="h_median vs depth_mae_mm_test")
    checks["insufficient_sample_note"] = {
        "status": small["status"], "n": small["n"],
        "pass": bool("insufficient_sample" in small["status"]),
    }

    passed = all(bool(v.get("pass", False)) for v in checks.values())
    return {"passed": bool(passed), "n_records": len(records),
            "checks": checks, "region_rule": rule}


__all__ = [
    "MODE_FULL", "MODE_SMOKE", "H_SURFACE", "H_VOLUME", "H_MIN_DEFAULT",
    "H_MAX_DEFAULT", "FLOOR_FRACTION_MULTIPLIER", "CAP_FRACTION_MULTIPLIER",
    "THICKNESS_FEATURES", "EXCHANGE_METHOD", "DEFAULT_REGIONS", "DEFAULT_PARETO",
    "PROJECT_ROOT",
    "resolve_dir", "read_json", "parse_cell_id", "iter_cell_dirs",
    "read_ply_header", "ply_thickness_recoverable", "thickness_artifact_paths",
    "load_primitive_thickness", "load_thickness_trace", "load_cell_record",
    "scan_runs_dir", "region_rule", "thickness_log_position",
    "classify_region_by_median", "classify_region_by_fraction", "classify_region_combined",
    "thickness_array_stats", "cell_thickness_row", "load_runs", "merge_chamfer",
    "summary_frame", "views_frame", "exchange_frame", "correlate",
    "correlation_block", "view_level_rows", "pareto_mask", "pareto_frame",
    "pareto_summary", "load_primitive_arrays", "synthetic_records", "selftest",
]

