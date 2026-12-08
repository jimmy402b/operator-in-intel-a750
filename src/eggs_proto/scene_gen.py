"""Deterministic synthetic scene generators for all phases.

Every generator takes an explicit ``numpy.random.Generator`` so a scene can be
rebuilt bit-for-bit from ``(seed, config)`` - a hard requirement of the
protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .camera import Camera
from .gaussian_math import covariance_from_scale_rotation, rotation_from_axis_angle
from .types import Gaussian3D, Ray, Scene, Surfel2D

EPS = 1e-12


# --------------------------------------------------------------------------- #
# primitive factories
# --------------------------------------------------------------------------- #
def random_color(rng: np.random.Generator, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    return rng.uniform(lo, hi, size=3)


def make_gaussian(
    mean: Sequence[float],
    scale: float | Sequence[float],
    opacity: float,
    color: Sequence[float],
    primitive_id: int,
    rotation: np.ndarray | None = None,
) -> Gaussian3D:
    scale_arr = np.asarray(scale, dtype=np.float64).reshape(-1)
    if scale_arr.size == 1:
        scale_arr = np.repeat(scale_arr, 3)
    covariance = covariance_from_scale_rotation(scale_arr, rotation)
    return Gaussian3D(
        mean=np.asarray(mean, dtype=np.float64),
        covariance=covariance,
        opacity=float(opacity),
        color=np.asarray(color, dtype=np.float64),
        primitive_id=int(primitive_id),
    )


def make_surfel(
    center: Sequence[float],
    normal: Sequence[float],
    scale_u: float,
    scale_v: float,
    opacity: float,
    color: Sequence[float],
    primitive_id: int,
    grazing_power: float = 0.0,
) -> Surfel2D:
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(n))
    if norm < 1e-8:
        raise ValueError("surfel normal must be non-zero")
    n = n / norm
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(n, ref)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    return Surfel2D(
        center=np.asarray(center, dtype=np.float64),
        tangent_u=u,
        tangent_v=v,
        scale_u=float(scale_u),
        scale_v=float(scale_v),
        opacity=float(opacity),
        color=np.asarray(color, dtype=np.float64),
        primitive_id=int(primitive_id),
        normal=n,
        grazing_power=float(grazing_power),
    )


def camera_rays(camera: Camera) -> list[Ray]:
    return camera.rays()


def forward_camera(width: int, height: int, distance: float = 2.0, fov_deg: float = 40.0) -> Camera:
    return Camera(
        position=np.array([0.0, 0.0, distance * 0.0]),
        target=np.array([0.0, 0.0, distance]),
        width=width,
        height=height,
        fov_deg=fov_deg,
        near=0.05,
        far=50.0,
    )


# --------------------------------------------------------------------------- #
# Phase 1: one-dimensional ladders along a single ray
# --------------------------------------------------------------------------- #
@dataclass
class LadderSpec:
    n_primitives: int
    overlap_ratio: float
    composition: str = "volumes"      # volumes | mixed | surfaces
    alpha: float = 0.5
    color_diff: float = 0.6
    beta: float = 0.12
    z0: float = 1.6
    k_route: float = 3.0
    gap_sigma: float | None = None     # overrides overlap_ratio when set
    radial_jitter: float = 0.0
    heterogeneous_beta: bool = False


def phase1_scene(spec: LadderSpec, seed: int, near: float = 0.05, far: float = 20.0) -> Scene:
    """A ray through a stack of primitives with a controlled interval overlap."""
    rng = np.random.default_rng(seed)
    beta0 = float(spec.beta)
    if spec.gap_sigma is not None:
        spacing = float(spec.gap_sigma) * beta0
    else:
        spacing = 2.0 * spec.k_route * beta0 * (1.0 - float(spec.overlap_ratio))
    spacing = max(spacing, 1e-4)

    base_color = rng.uniform(0.35, 0.65, size=3)
    direction = np.array([0.0, 0.0, 1.0])
    origin = np.zeros(3)
    ray = Ray(origin=origin, direction=direction, near=near, far=far, pixel_id=(0, 0))

    if spec.composition == "volumes":
        kinds = ["gaussian3d"] * spec.n_primitives
    elif spec.composition == "surfaces":
        kinds = ["surfel2d"] * spec.n_primitives
    elif spec.composition == "mixed":
        kinds = ["gaussian3d" if i % 2 == 0 else "surfel2d" for i in range(spec.n_primitives)]
    else:
        raise ValueError(f"unknown composition {spec.composition}")

    gaussians: list[Gaussian3D] = []
    surfels: list[Surfel2D] = []
    next_gid = 0
    next_sid = 0
    for i, kind in enumerate(kinds):
        z = spec.z0 + i * spacing
        sign = 1.0 if i % 2 == 0 else -1.0
        color = np.clip(base_color + sign * spec.color_diff * rng.choice([-1.0, 1.0], size=3), 0.02, 0.98)
        jitter = spec.radial_jitter
        offset = rng.uniform(-jitter, jitter, size=2) if jitter > 0 else np.zeros(2)
        beta = beta0
        if spec.heterogeneous_beta:
            beta = beta0 * rng.uniform(0.6, 1.6)
        if kind == "gaussian3d":
            gaussians.append(
                make_gaussian(
                    mean=(offset[0], offset[1], z),
                    scale=beta,
                    opacity=spec.alpha,
                    color=color,
                    primitive_id=next_gid,
                )
            )
            next_gid += 1
        else:
            surfels.append(
                make_surfel(
                    center=(offset[0], offset[1], z),
                    normal=(0.0, 0.0, 1.0),
                    scale_u=0.35,
                    scale_v=0.35,
                    opacity=spec.alpha,
                    color=color,
                    primitive_id=next_sid,
                )
            )
            next_sid += 1

    # primitive ids must be unique across the scene
    prims = [*gaussians, *surfels]
    for idx, prim in enumerate(prims):
        prim.primitive_id = idx

    scene = Scene(
        gaussians_3d=gaussians,
        surfels_2d=surfels,
        rays=[ray],
        name=f"ladder_n{spec.n_primitives}_{spec.composition}_r{spec.overlap_ratio}",
        metadata={
            "spec": {
                "n_primitives": spec.n_primitives,
                "overlap_ratio_target": spec.overlap_ratio,
                "composition": spec.composition,
                "alpha": spec.alpha,
                "color_diff": spec.color_diff,
                "beta": spec.beta,
                "z0": spec.z0,
                "spacing": spacing,
                "gap_sigma": spec.gap_sigma,
                "seed": int(seed),
            }
        },
    )
    return scene


# --------------------------------------------------------------------------- #
# Phase 2: five families of small 2D scenes
# --------------------------------------------------------------------------- #
PHASE2_CLASSES = (
    "two_parallel_surfaces",
    "crossed_sheets",
    "surfel_over_volume",
    "volume_over_surfel",
    "near_depth_cluster",
)


def phase2_scene(cls: str, seed: int, camera: Camera) -> Scene:
    """Build one instance of a Phase-2 family with rays from ``camera``."""
    rng = np.random.default_rng(seed)
    gaussians: list[Gaussian3D] = []
    surfels: list[Surfel2D] = []
    meta: dict[str, Any] = {"class": cls, "seed": int(seed)}

    def cid() -> int:
        return len(gaussians) + len(surfels)

    if cls == "two_parallel_surfaces":
        gap = rng.uniform(0.05, 0.35)
        z_front = rng.uniform(1.6, 2.2)
        for i in range(2):
            surfels.append(
                make_surfel(
                    center=(rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), z_front + i * gap),
                    normal=(rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), 1.0),
                    scale_u=rng.uniform(0.35, 0.7),
                    scale_v=rng.uniform(0.35, 0.7),
                    opacity=rng.uniform(0.4, 0.95),
                    color=random_color(rng),
                    primitive_id=cid(),
                )
            )
        meta["gap"] = float(gap)

    elif cls == "crossed_sheets":
        z = rng.uniform(1.6, 2.2)
        for i in range(2):
            axis = rng.normal(size=3)
            axis[2] = rng.uniform(0.2, 0.8)
            normal = axis / np.linalg.norm(axis)
            surfels.append(
                make_surfel(
                    center=(rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), z + rng.uniform(-0.05, 0.05)),
                    normal=normal,
                    scale_u=rng.uniform(0.4, 0.8),
                    scale_v=rng.uniform(0.4, 0.8),
                    opacity=rng.uniform(0.4, 0.95),
                    color=random_color(rng),
                    primitive_id=cid(),
                )
            )
            z += rng.uniform(0.0, 0.08)

    elif cls == "surfel_over_volume":
        z_surf = rng.uniform(1.4, 1.8)
        for _ in range(int(rng.integers(1, 3))):
            surfels.append(
                make_surfel(
                    center=(rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), z_surf + rng.uniform(-0.05, 0.05)),
                    normal=(rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), 1.0),
                    scale_u=rng.uniform(0.3, 0.6),
                    scale_v=rng.uniform(0.3, 0.6),
                    opacity=rng.uniform(0.3, 0.9),
                    color=random_color(rng),
                    primitive_id=cid(),
                )
            )
        for _ in range(int(rng.integers(2, 5))):
            s = rng.uniform(0.08, 0.2)
            gaussians.append(
                make_gaussian(
                    mean=(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(1.9, 2.3)),
                    scale=(s, s * rng.uniform(0.8, 1.4), s),
                    opacity=rng.uniform(0.3, 0.9),
                    color=random_color(rng),
                    primitive_id=cid(),
                )
            )

    elif cls == "volume_over_surfel":
        z_vol = rng.uniform(1.4, 1.8)
        for _ in range(int(rng.integers(2, 5))):
            s = rng.uniform(0.08, 0.2)
            gaussians.append(
                make_gaussian(
                    mean=(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), z_vol + rng.uniform(-0.05, 0.05)),
                    scale=(s, s, s * rng.uniform(0.8, 1.4)),
                    opacity=rng.uniform(0.3, 0.9),
                    color=random_color(rng),
                    primitive_id=cid(),
                )
            )
        for _ in range(int(rng.integers(1, 3))):
            surfels.append(
                make_surfel(
                    center=(rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(1.9, 2.3)),
                    normal=(rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), 1.0),
                    scale_u=rng.uniform(0.3, 0.6),
                    scale_v=rng.uniform(0.3, 0.6),
                    opacity=rng.uniform(0.3, 0.9),
                    color=random_color(rng),
                    primitive_id=cid(),
                )
            )

    elif cls == "near_depth_cluster":
        z_center = rng.uniform(1.7, 2.2)
        depth_spread = rng.uniform(0.04, 0.25)
        for _ in range(int(rng.integers(5, 11))):
            s = rng.uniform(0.06, 0.16)
            rot = rotation_from_axis_angle(rng.normal(size=3), rng.uniform(0, np.pi))
            gaussians.append(
                make_gaussian(
                    mean=(
                        rng.uniform(-0.25, 0.25),
                        rng.uniform(-0.25, 0.25),
                        z_center + rng.uniform(-depth_spread, depth_spread),
                    ),
                    scale=(s, s * rng.uniform(0.7, 1.5), s),
                    opacity=rng.uniform(0.3, 0.9),
                    color=random_color(rng),
                    primitive_id=cid(),
                    rotation=rot,
                )
            )
        # a couple of surfels mixed into the cluster
        for _ in range(int(rng.integers(0, 3))):
            surfels.append(
                make_surfel(
                    center=(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), z_center + rng.uniform(-0.2, 0.2)),
                    normal=(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 1.0),
                    scale_u=rng.uniform(0.2, 0.5),
                    scale_v=rng.uniform(0.2, 0.5),
                    opacity=rng.uniform(0.2, 0.7),
                    color=random_color(rng),
                    primitive_id=cid(),
                )
            )
        meta["depth_spread"] = float(depth_spread)
    else:
        raise ValueError(f"unknown Phase-2 class {cls}")

    for idx, prim in enumerate([*gaussians, *surfels]):
        prim.primitive_id = idx

    scene = Scene(
        gaussians_3d=gaussians,
        surfels_2d=surfels,
        rays=camera.rays(),
        name=f"{cls}_seed{seed}",
        metadata=meta,
    )
    return scene


# --------------------------------------------------------------------------- #
# Phase 3: tiny inverse-optimisation scenes
# --------------------------------------------------------------------------- #
OVERLAP_LEVELS = ("low", "medium", "high")
_DEPTH_SPREAD_FACTOR = {"low": 4.0, "medium": 1.4, "high": 0.35}


def phase3_target_scene(
    n_primitives: int,
    overlap_level: str,
    seed: int,
    camera: Camera,
    surfel_fraction: float = 0.3,
    size_range: tuple[float, float] = (0.03, 0.07),
) -> Scene:
    """Target scene: primitives in a thin slab, colours forming a smooth image."""
    rng = np.random.default_rng(seed)
    n_surf = int(round(n_primitives * surfel_fraction))
    n_gauss = n_primitives - n_surf
    spread = _DEPTH_SPREAD_FACTOR[overlap_level]
    mean_size = 0.5 * (size_range[0] + size_range[1])
    depth_sigma = mean_size * spread

    def color_at(pos: np.ndarray) -> np.ndarray:
        # smooth colour field so that appearance optimisation has a signal
        phase = np.array([1.7, 2.3, 3.1]) * (pos[0] * 3.0 + pos[1] * 2.0) + 0.5
        return (0.5 + 0.45 * np.sin(phase)).clip(0.0, 1.0)

    gaussians: list[Gaussian3D] = []
    surfels: list[Surfel2D] = []
    z_center = 2.0
    for _ in range(n_gauss):
        pos = np.array(
            [rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), z_center + rng.normal(0.0, depth_sigma)]
        )
        s = rng.uniform(*size_range)
        gaussians.append(
            make_gaussian(
                mean=pos,
                scale=(s, s * rng.uniform(0.75, 1.4), s),
                opacity=rng.uniform(0.45, 0.95),
                color=color_at(pos),
                primitive_id=len(gaussians) + len(surfels),
            )
        )
    for _ in range(n_surf):
        pos = np.array(
            [rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), z_center + rng.normal(0.0, depth_sigma)]
        )
        surfels.append(
            make_surfel(
                center=pos,
                normal=(rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 1.0),
                scale_u=rng.uniform(*size_range) * 3.0,
                scale_v=rng.uniform(*size_range) * 3.0,
                opacity=rng.uniform(0.3, 0.8),
                color=color_at(pos),
                primitive_id=len(gaussians) + len(surfels),
            )
        )
    for idx, prim in enumerate([*gaussians, *surfels]):
        prim.primitive_id = idx
    return Scene(
        gaussians_3d=gaussians,
        surfels_2d=surfels,
        rays=camera.rays(),
        name=f"phase3_target_{overlap_level}_seed{seed}",
        metadata={
            "n_primitives": n_primitives,
            "overlap_level": overlap_level,
            "depth_sigma": float(depth_sigma),
            "surfel_fraction": float(surfel_fraction),
            "seed": int(seed),
        },
    )


def phase3_init_scene(
    target: Scene, seed: int, jitter: dict[str, float], camera: Camera | None = None
) -> Scene:
    """Perturbed copy of the target scene used as the optimisation initialisation."""
    rng = np.random.default_rng(seed + 991)
    gaussians: list[Gaussian3D] = []
    surfels: list[Surfel2D] = []
    for g in target.gaussians_3d:
        d = rng.normal(0.0, jitter.get("center", 0.04), size=3)
        op = float(np.clip(g.opacity + rng.normal(0.0, jitter.get("opacity", 0.12)), 0.05, 0.98))
        col = np.clip(g.color[0] + rng.normal(0.0, jitter.get("color", 0.12), size=3), 0.0, 1.0)
        scales = g.scales * np.exp(rng.normal(0.0, jitter.get("scale", 0.15), size=3))
        gaussians.append(
            make_gaussian(
                mean=g.mean + d,
                scale=scales,
                opacity=op,
                color=col,
                primitive_id=g.primitive_id,
            )
        )
    for s in target.surfels_2d:
        d = rng.normal(0.0, jitter.get("center", 0.04), size=3)
        n = s.normal + rng.normal(0.0, jitter.get("normal", 0.15), size=3)
        surfels.append(
            make_surfel(
                center=s.center + d,
                normal=n,
                scale_u=float(s.scale_u * np.exp(rng.normal(0.0, jitter.get("scale", 0.15)))),
                scale_v=float(s.scale_v * np.exp(rng.normal(0.0, jitter.get("scale", 0.15)))),
                opacity=float(np.clip(s.opacity + rng.normal(0.0, jitter.get("opacity", 0.12)), 0.05, 0.98)),
                color=np.clip(s.color + rng.normal(0.0, jitter.get("color", 0.12), size=3), 0.0, 1.0),
                primitive_id=s.primitive_id,
            )
        )
    for idx, prim in enumerate([*gaussians, *surfels]):
        prim.primitive_id = idx
    rays = camera.rays() if camera is not None else list(target.rays)
    return Scene(
        gaussians_3d=gaussians,
        surfels_2d=surfels,
        rays=rays,
        name=f"phase3_init_{target.metadata.get('overlap_level', '?')}",
        metadata=dict(target.metadata),
    )
