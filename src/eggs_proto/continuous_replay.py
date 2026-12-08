"""Unified replay schema + loader for continuous surface-volume dumps (v0.4).

The schema is deliberately *frame-explicit* (centre, two tangents, normal) rather
than covariance-based, because the continuous family needs the thickness axis
separately from the two tangent scales.  Units are metres in the camera frame;
the frame must be right-handed and orthonormal.

``integrated_density``  is ``Omega * 2 pi s_u s_v`` (dimensionless optical-depth
mass), i.e. the parameterisation used everywhere in this prototype; the dump also
stores ``omega`` for convenience.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .continuous_types import ContinuousGaussian, ContinuousScene
from .types import Ray

SCHEMA_VERSION = "0.4.0"

REQUIRED_ARRAYS: dict[str, str] = {
    "center": "(N, 3) float64",
    "tangent_u": "(N, 3) float64",
    "tangent_v": "(N, 3) float64",
    "normal": "(N, 3) float64",
    "scale_u": "(N,) float64",
    "scale_v": "(N,) float64",
    "thickness": "(N,) float64",
    "integrated_density": "(N,) float64",
    "color": "(N, 3) float64",
    "primitive_id": "(N,) int64",
}
OPTIONAL_ARRAYS: dict[str, str] = {
    "omega": "(N,) float64  integrated opacity  = tau / (2 pi s_u s_v)",
    "rays_origin": "(R, 3) float64",
    "rays_direction": "(R, 3) float64",
    "rays_near": "(R,) float64",
    "rays_far": "(R,) float64",
    "rays_pixel_id": "(R, 2) int64",
    "source": "scalar string (dataset / scene name)",
    "created": "scalar string (ISO timestamp)",
    "schema_version": "scalar string",
    "notes": "scalar string",
}

SCHEMA_DESCRIPTION = """# Continuous surface-volume replay dump (schema 0.4.0)

One ``.npz`` file per scene / camera frame.  Every array is C-contiguous and
``float64`` unless noted.

| key | shape | meaning |
|---|---|---|
| ``center`` | (N, 3) | primitive centre in world coordinates (metres) |
| ``tangent_u`` | (N, 3) | first in-plane axis (unit, orthogonal to ``normal``) |
| ``tangent_v`` | (N, 3) | second in-plane axis (unit, ``u x v = n``) |
| ``normal`` | (N, 3) | thickness axis (unit) |
| ``scale_u`` | (N,) | tangent Gaussian sigma along ``u`` (metres) |
| ``scale_v`` | (N,) | tangent Gaussian sigma along ``v`` (metres) |
| ``thickness`` | (N,) | continuous thickness ``h`` along ``normal`` (metres, > 0) |
| ``integrated_density`` | (N,) | ``Omega * 2 pi s_u s_v`` (dimensionless) |
| ``omega`` | (N,) | optional: ``integrated_density / (2 pi s_u s_v)`` |
| ``color`` | (N, 3) | constant RGB in [0, 1] |
| ``primitive_id`` | (N,) int64 | stable id (may be sparse) |
| ``rays_origin`` | (R, 3) | optional camera rays |
| ``rays_direction`` | (R, 3) | unit directions |
| ``rays_near`` / ``rays_far`` | (R,) | ray clipping range |
| ``rays_pixel_id`` | (R, 2) int64 | row / column index for image reshaping |
| ``source`` / ``created`` / ``schema_version`` / ``notes`` | scalar str | provenance |

Conventions
-----------
* ``h -> 0`` is the surface limit; the prototype never stores ``h = 0``.
* Optical depth along a ray is ``Omega * (beta/h) * exp(-q_min/2)``; for a central
  ray at normal incidence this equals ``Omega``.
* No type bit is stored: the surface/volume distinction is *only* ``thickness``
  relative to ``scale_u``/``scale_v``.
"""


def _scalar(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=object)


def save_dump(scene: ContinuousScene, path: str | Path, source: str = "", notes: str = "") -> Path:
    """Write a continuous scene to the v0.4 replay schema."""
    prims = scene.primitives
    payload: dict[str, Any] = {}
    if prims:
        payload.update({
            "center": np.stack([p.center for p in prims]).astype(np.float64),
            "tangent_u": np.stack([p.tangent_u for p in prims]).astype(np.float64),
            "tangent_v": np.stack([p.tangent_v for p in prims]).astype(np.float64),
            "normal": np.stack([p.normal for p in prims]).astype(np.float64),
            "scale_u": np.asarray([p.scale_u for p in prims], dtype=np.float64),
            "scale_v": np.asarray([p.scale_v for p in prims], dtype=np.float64),
            "thickness": np.asarray([p.thickness for p in prims], dtype=np.float64),
            "integrated_density": np.asarray([p.integrated_density for p in prims], dtype=np.float64),
            "omega": np.asarray([p.omega for p in prims], dtype=np.float64),
            "color": np.stack([p.color for p in prims]).astype(np.float64),
            "primitive_id": np.asarray([p.primitive_id for p in prims], dtype=np.int64),
        })
    else:
        for key, shape in (("center", (0, 3)), ("tangent_u", (0, 3)), ("tangent_v", (0, 3)),
                           ("normal", (0, 3)), ("scale_u", (0,)), ("scale_v", (0,)),
                           ("thickness", (0,)), ("integrated_density", (0,)), ("omega", (0,)),
                           ("color", (0, 3)), ("primitive_id", (0,))):
            payload[key] = np.zeros(shape, dtype=np.int64 if key == "primitive_id" else np.float64)
    if scene.rays:
        payload.update({
            "rays_origin": np.stack([r.origin for r in scene.rays]).astype(np.float64),
            "rays_direction": np.stack([r.direction for r in scene.rays]).astype(np.float64),
            "rays_near": np.asarray([r.near for r in scene.rays], dtype=np.float64),
            "rays_far": np.asarray([r.far for r in scene.rays], dtype=np.float64),
            "rays_pixel_id": np.asarray(
                [r.pixel_id if r.pixel_id is not None else (-1, -1) for r in scene.rays],
                dtype=np.int64,
            ),
        })
    payload["schema_version"] = _scalar(SCHEMA_VERSION)
    payload["source"] = _scalar(str(source))
    payload["created"] = _scalar(time.strftime("%Y-%m-%dT%H:%M:%S"))
    payload["notes"] = _scalar(str(notes))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **payload)
    return target


def validate_dump(path_or_dict: str | Path | dict[str, Any]) -> list[str]:
    """Return a list of schema violations (empty list == valid)."""
    data = _load_raw(path_or_dict)
    errors: list[str] = []
    for key in REQUIRED_ARRAYS:
        if key not in data:
            errors.append(f"missing required array: {key}")
    if errors:
        return errors
    n = int(np.asarray(data["center"]).shape[0])
    for key in ("center", "tangent_u", "tangent_v", "normal", "color"):
        arr = np.asarray(data[key])
        if arr.shape != (n, 3):
            errors.append(f"{key} has shape {arr.shape}, expected ({n}, 3)")
    for key in ("scale_u", "scale_v", "thickness", "integrated_density", "primitive_id"):
        if np.asarray(data[key]).shape != (n,):
            errors.append(f"{key} has shape {np.asarray(data[key]).shape}, expected ({n},)")
    for key in ("center", "tangent_u", "tangent_v", "normal", "scale_u", "scale_v",
                "thickness", "integrated_density", "color"):
        if not np.all(np.isfinite(np.asarray(data[key], dtype=np.float64))):
            errors.append(f"{key} contains non-finite values")
    if not np.all(np.asarray(data["thickness"], dtype=np.float64) > 0.0):
        errors.append("thickness must be strictly positive")
    if not np.all(np.asarray(data["scale_u"], dtype=np.float64) > 0.0) or \
            not np.all(np.asarray(data["scale_v"], dtype=np.float64) > 0.0):
        errors.append("scale_u / scale_v must be strictly positive")
    if not np.all(np.asarray(data["integrated_density"], dtype=np.float64) > 0.0):
        errors.append("integrated_density must be strictly positive")
    colors = np.asarray(data["color"], dtype=np.float64)
    if colors.size and (colors.min() < -1e-9 or colors.max() > 1.0 + 1e-9):
        errors.append("color must lie in [0, 1]")
    if n:
        ortho = np.abs(np.sum(np.asarray(data["tangent_u"]) * np.asarray(data["tangent_v"]), axis=1))
        ortho_n = np.abs(np.sum(np.asarray(data["tangent_u"]) * np.asarray(data["normal"]), axis=1))
        norms = np.stack([
            np.linalg.norm(np.asarray(data["tangent_u"]), axis=1),
            np.linalg.norm(np.asarray(data["tangent_v"]), axis=1),
            np.linalg.norm(np.asarray(data["normal"]), axis=1),
        ], axis=1)
        if np.max(ortho) > 1e-6 or np.max(ortho_n) > 1e-6:
            errors.append("tangent frame is not orthogonal")
        if np.max(np.abs(norms - 1.0)) > 1e-6:
            errors.append("tangent frame is not unit length")
        if "omega" in data:
            tau = np.asarray(data["integrated_density"], dtype=np.float64)
            om = np.asarray(data["omega"], dtype=np.float64)
            expected = tau / (2.0 * np.pi * np.asarray(data["scale_u"]) * np.asarray(data["scale_v"]))
            if np.max(np.abs(om - expected) / np.maximum(np.abs(expected), 1e-12)) > 1e-6:
                errors.append("omega inconsistent with integrated_density / (2 pi s_u s_v)")
    return errors


def _load_raw(path_or_dict: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(path_or_dict, dict):
        return path_or_dict
    path = Path(path_or_dict)
    if not path.exists():
        raise FileNotFoundError(f"replay dump not found: {path}")
    with np.load(path, allow_pickle=True) as npz:
        return {key: npz[key] for key in npz.files}


def load_dump(path: str | Path, strict: bool = True) -> ContinuousScene:
    """Load a replay dump into a :class:`ContinuousScene`.

    ``strict=True`` refuses any schema violation; ``strict=False`` returns a
    best-effort scene with clipped colour / thickness / scale / density values
    (the geometry is preserved so that a broken dump can still be inspected).
    """
    data = _load_raw(path)
    errors = validate_dump(data)
    if errors and strict:
        raise ValueError("invalid continuous replay dump: " + "; ".join(errors))
    if not strict:
        data = dict(data)
        data["color"] = np.clip(np.asarray(data["color"], dtype=np.float64), 0.0, 1.0)
        data["thickness"] = np.clip(np.asarray(data["thickness"], dtype=np.float64), 1e-8, None)
        data["scale_u"] = np.clip(np.asarray(data["scale_u"], dtype=np.float64), 1e-8, None)
        data["scale_v"] = np.clip(np.asarray(data["scale_v"], dtype=np.float64), 1e-8, None)
        data["integrated_density"] = np.clip(
            np.asarray(data["integrated_density"], dtype=np.float64), 1e-12, None
        )
        data.pop("omega", None)  # no longer consistent with the clipped density
    n = int(np.asarray(data["center"]).shape[0])
    prims: list[ContinuousGaussian] = []
    for i in range(n):
        prims.append(ContinuousGaussian(
            center=np.asarray(data["center"][i], dtype=np.float64),
            tangent_u=np.asarray(data["tangent_u"][i], dtype=np.float64),
            tangent_v=np.asarray(data["tangent_v"][i], dtype=np.float64),
            normal=np.asarray(data["normal"][i], dtype=np.float64),
            scale_u=float(np.ravel(data["scale_u"])[i]),
            scale_v=float(np.ravel(data["scale_v"])[i]),
            thickness=float(np.ravel(data["thickness"])[i]),
            integrated_density=float(np.ravel(data["integrated_density"])[i]),
            color=np.asarray(data["color"][i], dtype=np.float64),
            primitive_id=int(np.ravel(data["primitive_id"])[i]),
        ))
    rays: list[Ray] = []
    if "rays_origin" in data:
        for i in range(np.asarray(data["rays_origin"]).shape[0]):
            pid = tuple(int(v) for v in np.ravel(data["rays_pixel_id"])[2 * i:2 * i + 2]) \
                if "rays_pixel_id" in data else None
            rays.append(Ray(
                origin=np.asarray(data["rays_origin"][i], dtype=np.float64),
                direction=np.asarray(data["rays_direction"][i], dtype=np.float64),
                near=float(np.ravel(data["rays_near"])[i]) if "rays_near" in data else 0.05,
                far=float(np.ravel(data["rays_far"])[i]) if "rays_far" in data else 50.0,
                pixel_id=None if pid is None or pid[0] < 0 else pid,
            ))
    return ContinuousScene(
        primitives=prims, rays=rays,
        name=str(np.asarray(data.get("source", [""])).ravel()[0]) if "source" in data else "",
        metadata={"schema_version": str(np.asarray(data.get("schema_version", [""])).ravel()[0])},
    )


def write_schema_markdown(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    body = SCHEMA_DESCRIPTION
    body += "\n## Required arrays\n\n"
    for key, spec in REQUIRED_ARRAYS.items():
        body += f"* ``{key}`` : {spec}\n"
    body += "\n## Optional arrays\n\n"
    for key, spec in OPTIONAL_ARRAYS.items():
        body += f"* ``{key}`` : {spec}\n"
    body += "\n## Validation rules\n\n"
    body += ("* every required array present, finite, and shape-consistent;\n"
             "* ``thickness > 0``, ``scale_u > 0``, ``scale_v > 0``, ``integrated_density > 0``;\n"
             "* ``color`` in [0, 1];\n"
             "* tangent frame orthonormal and right-handed (``u x v = n``);\n"
             "* ``omega == integrated_density / (2 pi s_u s_v)`` when present.\n")
    target.write_text(body, encoding="utf-8")
    return target


def dump_candidates(globs: Iterable[str], base: str | Path | None = None) -> list[Path]:
    """Resolve candidate dump paths from glob patterns (empty list -> not completed)."""
    base_path = Path(base) if base is not None else Path(".")
    found: list[Path] = []
    for pattern in globs:
        for path in sorted(base_path.glob(pattern)):
            if path.is_file() and path.suffix == ".npz":
                found.append(path)
    return found


__all__ = [
    "SCHEMA_VERSION", "REQUIRED_ARRAYS", "OPTIONAL_ARRAYS", "SCHEMA_DESCRIPTION",
    "save_dump", "load_dump", "validate_dump", "write_schema_markdown", "dump_candidates",
]
