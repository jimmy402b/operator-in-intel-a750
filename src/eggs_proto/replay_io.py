"""Unified replay schema for real-primitive playback (Phase 12).

The v0.2 manual requires a *real* primitive dump (EGGS / 2DGS / 3DGS output).
None is available in this workspace, so Phase 12 can only define the schema,
validate it and record that the replay was **not** completed.  No toy scene is
allowed to stand in for a real replay.

Schema (``.npz``)
-----------------
============================  ==========  ==================================================
key                           shape       meaning
============================  ==========  ==================================================
``means``                     [N, 3]      Gaussian centres (world space, float64)
``covariances``               [N, 3, 3]   positive-definite covariance matrices
``opacities``                 [N]         in [0, 1] (central-ray alpha convention)
``colors``                    [N, 3]      RGB in [0, 1]
``surfel_centers``            [S, 3]      optional surfels
``surfel_normals``            [S, 3]      optional
``surfel_scales``             [S, 2]      optional (scale_u, scale_v)
``surfel_opacities``          [S]         optional
``surfel_colors``             [S, 3]      optional
``camera_origins``            [M, 3]      one origin per camera
``camera_directions``         [M, H, W, 3] per-pixel ray directions, unit norm
``camera_near`` / ``camera_far``  [M]      ray range
``target_images``             [M, H, W, 3] optional ground truth
``meta``                      scalar      JSON string with provenance (dataset, scene, source)
============================  ==========  ==================================================
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .types import Gaussian3D, Ray, Scene, Surfel2D

REQUIRED_KEYS = ("means", "covariances", "opacities", "colors", "camera_origins", "camera_directions")
OPTIONAL_KEYS = (
    "surfel_centers",
    "surfel_normals",
    "surfel_scales",
    "surfel_opacities",
    "surfel_colors",
    "camera_near",
    "camera_far",
    "target_images",
    "meta",
)


class ReplayFormatError(ValueError):
    pass


def validate_replay(payload: dict[str, np.ndarray]) -> dict[str, Any]:
    """Validate a replay payload; returns a summary of what it contains."""
    missing = [key for key in REQUIRED_KEYS if key not in payload]
    if missing:
        raise ReplayFormatError(f"missing required keys: {missing}")
    means = np.asarray(payload["means"], dtype=np.float64)
    covariances = np.asarray(payload["covariances"], dtype=np.float64)
    opacities = np.asarray(payload["opacities"], dtype=np.float64).reshape(-1)
    colors = np.asarray(payload["colors"], dtype=np.float64)
    origins = np.asarray(payload["camera_origins"], dtype=np.float64)
    directions = np.asarray(payload["camera_directions"], dtype=np.float64)

    if means.ndim != 2 or means.shape[1] != 3:
        raise ReplayFormatError(f"means must be [N, 3], got {means.shape}")
    if covariances.shape != (means.shape[0], 3, 3):
        raise ReplayFormatError(
            f"covariances must be [{means.shape[0]}, 3, 3], got {covariances.shape}"
        )
    if opacities.shape[0] != means.shape[0]:
        raise ReplayFormatError("opacities must have length N")
    if colors.shape != (means.shape[0], 3):
        raise ReplayFormatError(f"colors must be [N, 3], got {colors.shape}")
    if origins.ndim != 2 or origins.shape[1] != 3:
        raise ReplayFormatError(f"camera_origins must be [M, 3], got {origins.shape}")
    if directions.ndim != 4 or directions.shape[-1] != 3:
        raise ReplayFormatError(f"camera_directions must be [M, H, W, 3], got {directions.shape}")
    if directions.shape[0] != origins.shape[0]:
        raise ReplayFormatError("camera_directions and camera_origins disagree on M")
    if not np.all(np.isfinite(means)):
        raise ReplayFormatError("means contain non-finite values")
    if np.any(opacities < 0.0) or np.any(opacities > 1.0):
        raise ReplayFormatError("opacities must be in [0, 1]")

    n_surf = int(np.asarray(payload.get("surfel_centers", np.zeros((0, 3)))).shape[0])
    return {
        "n_gaussians": int(means.shape[0]),
        "n_surfels": n_surf,
        "n_cameras": int(origins.shape[0]),
        "resolution": [int(directions.shape[1]), int(directions.shape[2])],
        "has_target_images": "target_images" in payload,
        "keys": sorted(payload.keys()),
    }


def save_replay(path: str | Path, payload: dict[str, Any], *, meta: dict[str, Any] | None = None) -> Path:
    """Write a replay ``.npz`` (validating the schema first)."""
    arrays = {k: np.asarray(v) for k, v in payload.items() if k != "meta"}
    if meta is not None:
        arrays["meta"] = np.array(json.dumps(meta))
    validate_replay(arrays)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def load_replay(path: str | Path) -> dict[str, np.ndarray]:
    """Read a replay ``.npz`` and validate it."""
    with np.load(Path(path)) as data:
        payload = {key: data[key] for key in data.files}
    validate_replay(payload)
    return payload


def load_replay_as_scene(
    path: str | Path,
    camera_index: int = 0,
) -> tuple[Scene, dict[str, Any]]:
    """Convert one camera of a real primitive dump into a :class:`Scene`."""
    payload = load_replay(path)
    summary = validate_replay(payload)
    means = payload["means"]
    covariances = payload["covariances"]
    opacities = payload["opacities"].reshape(-1)
    colors = payload["colors"]
    gaussians = [
        Gaussian3D(
            mean=means[i],
            covariance=covariances[i],
            opacity=float(opacities[i]),
            color=colors[i],
            primitive_id=i,
        )
        for i in range(summary["n_gaussians"])
    ]
    surfels: list[Surfel2D] = []
    if summary["n_surfels"]:
        centers = payload["surfel_centers"]
        normals = payload["surfel_normals"]
        scales = payload["surfel_scales"]
        s_op = payload["surfel_opacities"]
        s_col = payload["surfel_colors"]
        surfels = [
            Surfel2D(
                center=centers[i],
                tangent_u=np.cross(normals[i], np.array([0.0, 0.0, 1.0])),
                tangent_v=np.cross(normals[i], np.cross(normals[i], np.array([0.0, 0.0, 1.0]))),
                scale_u=float(scales[i, 0]),
                scale_v=float(scales[i, 1]),
                opacity=float(s_op[i]),
                color=s_col[i],
                primitive_id=summary["n_gaussians"] + i,
                normal=normals[i],
            )
            for i in range(summary["n_surfels"])
        ]
    origins = payload["camera_origins"]
    directions = payload["camera_directions"]
    if not 0 <= camera_index < origins.shape[0]:
        raise ReplayFormatError(f"camera_index {camera_index} out of range")
    near = float(np.asarray(payload.get("camera_near", [0.05]))[camera_index])
    far = float(np.asarray(payload.get("camera_far", [1e4]))[camera_index])
    rays = []
    h, w = directions.shape[1], directions.shape[2]
    for row in range(h):
        for col in range(w):
            rays.append(
                Ray(
                    origin=origins[camera_index],
                    direction=directions[camera_index, row, col],
                    near=near,
                    far=far,
                    pixel_id=(row, col),
                )
            )
    scene = Scene(
        gaussians_3d=gaussians,
        surfels_2d=surfels,
        rays=rays,
        name=f"replay:{Path(path).stem}:cam{camera_index}",
        metadata={"replay_source": str(path), "camera_index": camera_index},
    )
    return scene, summary


def find_available_dumps(candidate_dirs: Sequence[str | Path] | None = None) -> list[Path]:
    """Look for replay ``.npz`` files in the usual places (no dummy scenes)."""
    dirs = list(candidate_dirs or [])
    project_root = Path(__file__).resolve().parents[2]
    dirs.extend([project_root / "data", project_root / "results" / "replay", project_root.parent / "80_数据集"])
    found: list[Path] = []
    for directory in dirs:
        path = Path(directory)
        if not path.exists():
            continue
        for candidate in sorted(path.rglob("*.npz")):
            try:
                with np.load(candidate) as data:
                    keys = set(data.files)
                    has_primitives = "means" in keys and data["means"].shape[0] > 0
                if set(REQUIRED_KEYS) <= keys and has_primitives:
                    found.append(candidate)
            except Exception:
                continue
    return found


def schema_documentation() -> str:
    """The schema block above, as text, so Phase 12 can write it to disk."""
    return __doc__ or ""
