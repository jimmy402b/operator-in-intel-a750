"""Continuous surface-volume Gaussian primitives and scene containers (v0.4).

The primitive replaces the discrete EGGS ``type_bit`` with a continuous
thickness ``h``:

* ``h -> 0``   : thin absorbing layer (surface event limit),
* ``h ~ s_u``  : finite-thickness volume Gaussian.

The renderer path never branches on a type bit; the only thing that changes
between the surface and the volume regime is ``h``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .continuous_math import (
    TWO_PI,
    integrated_density_from_omega,
    omega_from_integrated_density,
    omega_from_opacity,
    opacity_from_omega,
    ray_plane_terms,
    ray_terms,
    surface_limit_alpha,
)
from .types import Gaussian3D, GroundTruth, Ray, SurfaceEvent, Surfel2D

#: numeric floor for the thickness: below this the float64 quadratic form loses
#: significant digits (``q0 - q1^2/q2`` is ``O(1/h^2)``), so the parameterisation
#: never produces ``h`` smaller than this.
H_MIN = 1e-5
#: value used by the ``FixedSurface`` baseline ("2DGS-like" surface representation)
H_SURFACE = 1e-4
#: default "volume-ish" thickness for the baseline / initialisation
H_VOLUME = 5e-2

_COLOR_TOL = 1e-9


def _vec3(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _unit(value: Any, name: str) -> np.ndarray:
    arr = _vec3(value, name)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-9:
        raise ValueError(f"{name} must be non-zero")
    return arr / norm


@dataclass
class ContinuousGaussian:
    """A primitive whose thickness ``h`` interpolates surface <-> volume."""

    center: np.ndarray
    tangent_u: np.ndarray
    tangent_v: np.ndarray
    scale_u: float
    scale_v: float
    thickness: float
    integrated_density: float
    color: np.ndarray
    normal: np.ndarray | None = None
    primitive_id: int = 0
    name: str = ""

    def __post_init__(self) -> None:
        self.center = _vec3(self.center, "center")
        u = _unit(self.tangent_u, "tangent_u")
        v_raw = _vec3(self.tangent_v, "tangent_v")
        v = v_raw - float(v_raw @ u) * u
        if np.linalg.norm(v) < 1e-8:
            raise ValueError("tangent_v must not be parallel to tangent_u")
        self.tangent_u = u
        self.tangent_v = v / np.linalg.norm(v)
        cross = np.cross(self.tangent_u, self.tangent_v)
        if self.normal is None:
            self.normal = cross / np.linalg.norm(cross)
        else:
            n = _unit(self.normal, "normal")
            if float(n @ cross) < 0.0:
                n = -n
            self.normal = n
        self.scale_u = float(self.scale_u)
        self.scale_v = float(self.scale_v)
        if self.scale_u <= 0.0 or self.scale_v <= 0.0:
            raise ValueError("scale_u and scale_v must be positive")
        self.thickness = float(self.thickness)
        if self.thickness <= 0.0:
            raise ValueError("thickness must be positive (use the h->0 limit for surfaces)")
        self.integrated_density = float(self.integrated_density)
        if self.integrated_density <= 0.0:
            raise ValueError("integrated_density must be positive")
        color = np.asarray(self.color, dtype=np.float64).reshape(-1)
        if color.shape != (3,):
            raise ValueError("color must have shape (3,)")
        if np.any(color < -_COLOR_TOL) or np.any(color > 1.0 + _COLOR_TOL):
            raise ValueError("color components must lie in [0, 1]")
        self.color = np.clip(color, 0.0, 1.0)
        self.primitive_id = int(self.primitive_id)

    # ---- derived quantities -------------------------------------------
    @property
    def omega(self) -> float:
        """Integrated opacity: central, normal-incidence optical depth (``h -> 0``)."""
        return omega_from_integrated_density(self.integrated_density, self.scale_u, self.scale_v)

    @property
    def thickness_ratio(self) -> float:
        """``h / sqrt(s_u s_v)``: 0 is a surface, ~1+ is a volume."""
        return self.thickness / float(np.sqrt(self.scale_u * self.scale_v))

    @property
    def covariance(self) -> np.ndarray:
        u, v, n = self.tangent_u, self.tangent_v, self.normal
        return (
            self.scale_u**2 * np.outer(u, u)
            + self.scale_v**2 * np.outer(v, v)
            + self.thickness**2 * np.outer(n, n)
        )

    # ---- geometry ------------------------------------------------------
    def local_coordinates(self, point: Any) -> tuple[float, float, float]:
        m = np.asarray(point, dtype=np.float64).reshape(3) - self.center
        return (
            float(m @ self.tangent_u),
            float(m @ self.tangent_v),
            float(m @ self.normal),
        )

    def density_at(self, point: Any) -> float:
        u, v, s = self.local_coordinates(point)
        kt = np.exp(-0.5 * ((u / self.scale_u) ** 2 + (v / self.scale_v) ** 2)) / (
            TWO_PI * self.scale_u * self.scale_v
        )
        kn = np.exp(-0.5 * (s / self.thickness) ** 2) / (np.sqrt(TWO_PI) * self.thickness)
        return float(self.integrated_density * kt * kn)

    def ray_parameters(self, ray: Ray, k_sigma: float = 6.0):
        terms = ray_plane_terms(
            self.center, self.tangent_u, self.tangent_v, self.normal,
            ray.origin, ray.direction,
        )
        return ray_terms(
            terms, self.scale_u, self.scale_v, self.thickness,
            self.integrated_density, k_sigma=k_sigma,
        )

    def optical_depth(self, ray: Ray, lo: float = -np.inf, hi: float = np.inf) -> float:
        params = self.ray_parameters(ray)
        if np.isfinite(lo) or np.isfinite(hi):
            lo_c = max(float(lo), ray.near) if np.isfinite(lo) else ray.near
            hi_c = min(float(hi), ray.far) if np.isfinite(hi) else ray.far
            return params.integral_density(lo_c, hi_c)
        return params.optical_depth()

    def depth_interval(self, ray: Ray, k_sigma: float = 4.0) -> tuple[float, float] | None:
        params = self.ray_parameters(ray, k_sigma=k_sigma)
        clipped = ray.clip(params.interval_near, params.interval_far)
        return clipped

    def surface_limit_event(self, ray: Ray) -> SurfaceEvent | None:
        """Closed-form ``h -> 0`` limit: a thin absorbing layer at the plane hit."""
        params = self.ray_parameters(ray)
        if params.cos_angle < 1e-9 or not ray.contains(params.mu_t):
            return None
        alpha = surface_limit_alpha(self.omega, params.footprint, params.cos_angle)
        if alpha <= 1e-12:
            return None
        return SurfaceEvent(
            t=params.mu_t,
            alpha=float(min(alpha, 1.0)),
            color=self.color.copy(),
            normal=self.normal.copy(),
            primitive_id=self.primitive_id,
            thickness=0.0,
        )

    # ---- conversions ---------------------------------------------------
    def with_thickness(self, thickness: float) -> "ContinuousGaussian":
        return dataclasses.replace(self, thickness=float(thickness))

    def with_integrated_density(self, tau: float) -> "ContinuousGaussian":
        return dataclasses.replace(self, integrated_density=float(tau))

    def as_gaussian3d(self) -> Gaussian3D:
        """The equivalent v0.1 ``Gaussian3D`` (same density family, same mass).

        ``Gaussian3D`` normalises its peak density by the *longest* axis, so the
        equivalent opacity is ``Omega * ref_len / h`` (equal to ``Omega`` when
        ``h`` is the longest axis).
        """
        scales = np.array([self.scale_u, self.scale_v, self.thickness])
        ref_len = float(scales.max())
        omega_g3d = self.omega * ref_len / self.thickness
        return Gaussian3D(
            mean=self.center.copy(),
            covariance=self.covariance,
            opacity=float(opacity_from_omega(omega_g3d)),
            color=self.color.copy(),
            primitive_id=self.primitive_id,
            name=self.name,
        )

    @classmethod
    def from_gaussian3d(
        cls,
        gaussian: Gaussian3D,
        thickness: float | None = None,
        keep_mass: bool = True,
    ) -> "ContinuousGaussian":
        """Convert a v0.1 volume Gaussian, aligning ``n`` with the longest axis."""
        eigvals, eigvecs = np.linalg.eigh(gaussian.covariance)
        order = np.argsort(eigvals)[::-1]  # longest first
        axes = [eigvecs[:, i] for i in order]
        length = np.sqrt(np.clip(eigvals[order], 1e-18, None))
        su, sv, h = float(length[1]), float(length[2]) if len(length) > 2 else float(length[0]), float(length[0])
        # continuous family: h along the normal; put the longest axis on n
        u, v, n = axes[1], axes[2], axes[0]
        h_eff = float(thickness if thickness is not None else length[0])
        omega = float(-np.log1p(-gaussian.opacity))
        if keep_mass:
            # Gaussian3D's central-ray optical depth (its own longest axis) is Omega,
            # which the continuous family realises with tau = Omega * 2 pi s_u s_v
            tau = integrated_density_from_omega(omega, su, sv)
        else:
            tau = integrated_density_from_omega(omega, su, sv)
        return cls(
            center=gaussian.mean.copy(),
            tangent_u=u,
            tangent_v=v,
            normal=n,
            scale_u=su,
            scale_v=sv,
            thickness=h_eff,
            integrated_density=tau,
            color=gaussian.color.copy(),
            primitive_id=gaussian.primitive_id,
            name=gaussian.name,
        )

    @classmethod
    def from_surfel(
        cls,
        surfel: Surfel2D,
        thickness: float = H_SURFACE,
        omega: float | None = None,
    ) -> "ContinuousGaussian":
        omega_eff = float(omega) if omega is not None else omega_from_opacity(surfel.opacity)
        return cls(
            center=surfel.center.copy(),
            tangent_u=surfel.tangent_u.copy(),
            tangent_v=surfel.tangent_v.copy(),
            normal=surfel.normal.copy(),
            scale_u=surfel.scale_u,
            scale_v=surfel.scale_v,
            thickness=float(thickness),
            integrated_density=integrated_density_from_omega(omega_eff, surfel.scale_u, surfel.scale_v),
            color=surfel.color.copy(),
            primitive_id=surfel.primitive_id,
            name=surfel.name,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "center": self.center.tolist(),
            "tangent_u": self.tangent_u.tolist(),
            "tangent_v": self.tangent_v.tolist(),
            "normal": self.normal.tolist(),
            "scale_u": self.scale_u,
            "scale_v": self.scale_v,
            "thickness": self.thickness,
            "integrated_density": self.integrated_density,
            "omega": self.omega,
            "color": self.color.tolist(),
            "primitive_id": self.primitive_id,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContinuousGaussian":
        return cls(
            center=np.asarray(data["center"], dtype=np.float64),
            tangent_u=np.asarray(data["tangent_u"], dtype=np.float64),
            tangent_v=np.asarray(data["tangent_v"], dtype=np.float64),
            normal=None if data.get("normal") is None else np.asarray(data["normal"], dtype=np.float64),
            scale_u=float(data["scale_u"]),
            scale_v=float(data["scale_v"]),
            thickness=float(data["thickness"]),
            integrated_density=float(data["integrated_density"]),
            color=np.asarray(data["color"], dtype=np.float64),
            primitive_id=int(data.get("primitive_id", 0)),
            name=str(data.get("name", "")),
        )


# --------------------------------------------------------------------------- #
# scene container
# --------------------------------------------------------------------------- #
@dataclass
class ContinuousScene:
    primitives: list[ContinuousGaussian] = field(default_factory=list)
    rays: list[Ray] = field(default_factory=list)
    ground_truth: GroundTruth | None = None
    name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.primitives = list(self.primitives)
        self.rays = list(self.rays)
        self.metadata = dict(self.metadata)

    @property
    def n_primitives(self) -> int:
        return len(self.primitives)

    def thicknesses(self) -> np.ndarray:
        return np.asarray([p.thickness for p in self.primitives], dtype=np.float64)

    def thickness_ratios(self) -> np.ndarray:
        return np.asarray([p.thickness_ratio for p in self.primitives], dtype=np.float64)

    def omegas(self) -> np.ndarray:
        return np.asarray([p.omega for p in self.primitives], dtype=np.float64)

    def thickness_stats(self) -> dict[str, float]:
        h = self.thicknesses()
        if h.size == 0:
            return {"h_mean": float("nan"), "h_min": float("nan"), "h_max": float("nan"),
                    "h_median": float("nan"), "h_log_std": float("nan")}
        logs = np.log(h)
        return {
            "h_mean": float(h.mean()),
            "h_min": float(h.min()),
            "h_max": float(h.max()),
            "h_median": float(np.median(h)),
            "h_log_std": float(np.std(logs)),
            # fraction of primitives that have *degenerated* to the numeric floor /
            # the optimiser cap (the surface baseline at H_SURFACE = 10 * H_MIN does
            # not count as degenerate: that is its intended value)
            "h_floor_fraction": float(np.mean(h <= 1.5 * H_MIN)),
            "h_cap_fraction": float(np.mean(h >= 0.9 * 0.25)),
        }

    def copy(self) -> "ContinuousScene":
        return ContinuousScene(
            primitives=[dataclasses.replace(p) for p in self.primitives],
            rays=list(self.rays),
            ground_truth=self.ground_truth,
            name=self.name,
            metadata=dict(self.metadata),
        )

    def with_primitives(self, primitives: Sequence[ContinuousGaussian]) -> "ContinuousScene":
        return ContinuousScene(
            primitives=list(primitives),
            rays=list(self.rays),
            ground_truth=self.ground_truth,
            name=self.name,
            metadata=dict(self.metadata),
        )

    def image_shape(self) -> tuple[int, int]:
        pids = [r.pixel_id for r in self.rays if r.pixel_id is not None]
        if not pids:
            raise ValueError("scene rays have no pixel ids")
        return max(p[0] for p in pids) + 1, max(p[1] for p in pids) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "primitives": [p.to_dict() for p in self.primitives],
            "rays": [
                {"origin": r.origin.tolist(), "direction": r.direction.tolist(),
                 "near": r.near, "far": r.far,
                 "pixel_id": None if r.pixel_id is None else list(r.pixel_id)}
                for r in self.rays
            ],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContinuousScene":
        rays = [
            Ray(
                origin=np.asarray(r["origin"], dtype=np.float64),
                direction=np.asarray(r["direction"], dtype=np.float64),
                near=float(r["near"]),
                far=float(r["far"]),
                pixel_id=None if r.get("pixel_id") is None else tuple(int(v) for v in r["pixel_id"]),
            )
            for r in data.get("rays", [])
        ]
        return cls(
            primitives=[ContinuousGaussian.from_dict(p) for p in data.get("primitives", [])],
            rays=rays,
            name=str(data.get("name", "")),
            metadata=dict(data.get("metadata", {})),
        )

    def save(self, path: str | Path) -> Path:
        import json

        target = Path(path)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "ContinuousScene":
        import json

        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- #
# constructors
# --------------------------------------------------------------------------- #
def make_continuous(
    center: Sequence[float],
    normal: Sequence[float],
    scale_u: float,
    scale_v: float,
    thickness: float,
    omega: float,
    color: Sequence[float],
    primitive_id: int = 0,
    tangent_hint: Sequence[float] | None = None,
) -> ContinuousGaussian:
    """Build a primitive from ``(normal, s_u, s_v, h, Omega)``."""
    n = _unit(normal, "normal")
    hint = np.array([0.0, 0.0, 1.0]) if abs(float(n[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
    if tangent_hint is not None:
        hint = np.asarray(tangent_hint, dtype=np.float64).reshape(3)
    u = np.cross(n, hint)
    if np.linalg.norm(u) < 1e-8:
        u = np.cross(n, np.array([0.0, 1.0, 0.0]))
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    return ContinuousGaussian(
        center=np.asarray(center, dtype=np.float64),
        tangent_u=u,
        tangent_v=v,
        normal=n,
        scale_u=float(scale_u),
        scale_v=float(scale_v),
        thickness=float(thickness),
        integrated_density=integrated_density_from_omega(omega, scale_u, scale_v),
        color=np.asarray(color, dtype=np.float64),
        primitive_id=int(primitive_id),
    )


def continuous_rays(
    count: int,
    half_angle: float = 0.06,
    seed: int = 0,
    distance: float = 1.0,
    near: float = 0.05,
    far: float = 50.0,
    pixel_ids: bool = True,
) -> list[Ray]:
    """A small cone of rays around ``+z`` (with pixel ids for buffer reshaping)."""
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(count)))
    rays: list[Ray] = []
    for idx in range(count):
        row, col = divmod(idx, side)
        # deterministic grid + jitter, so the same seed gives the same cone
        du = (col / max(side - 1, 1) - 0.5) * 2.0 * half_angle
        dv = (row / max(side - 1, 1) - 0.5) * 2.0 * half_angle
        jitter_u = rng.normal(0.0, 0.15) * half_angle
        jitter_v = rng.normal(0.0, 0.15) * half_angle
        direction = np.array([du + jitter_u, dv + jitter_v, 1.0])
        rays.append(
            Ray(
                origin=np.array([0.0, 0.0, distance]),
                direction=direction,
                near=near,
                far=far,
                pixel_id=(row, col) if pixel_ids else None,
            )
        )
    return rays


def phase23_scene(kind: str, seed: int, n_rays: int = 36) -> ContinuousScene:
    """One of the five Phase-23 continuity scenes (identical except for ``h``)."""
    rng = np.random.default_rng(seed)
    rays = continuous_rays(n_rays, half_angle=0.12, seed=seed + 3)
    palette = np.array(
        [
            [0.92, 0.24, 0.18],
            [0.15, 0.62, 0.90],
            [0.98, 0.80, 0.10],
            [0.30, 0.78, 0.32],
            [0.72, 0.25, 0.86],
            [0.10, 0.88, 0.85],
        ]
    )
    z0 = 2.0

    def tilt(sigma: float = 0.12) -> np.ndarray:
        n = np.array([0.0, 0.0, 1.0]) + rng.normal(0.0, sigma, size=3)
        return n / np.linalg.norm(n)

    prims: list[ContinuousGaussian] = []
    kinds = {
        "single_surface",
        "thin_shell",
        "finite_volume",
        "surface_volume_overlap",
        "near_depth_multiple",
    }
    if kind not in kinds:
        raise ValueError(f"unknown phase23 scene kind: {kind!r}")
    for i in range(6):
        prims.append(None)  # type: ignore[arg-type]

    if kind == "single_surface":
        prims = [
            make_continuous(
                center=[0.0, 0.0, z0], normal=tilt(0.10), scale_u=0.055, scale_v=0.045,
                thickness=H_SURFACE, omega=0.85, color=palette[0], primitive_id=0,
            )
        ]
    elif kind == "thin_shell":
        for i in range(4):
            ang = 2.0 * np.pi * i / 4.0 + rng.normal(0.0, 0.1)
            pos = np.array([0.035 * np.cos(ang), 0.035 * np.sin(ang), z0 + rng.normal(0.0, 0.004)])
            prims[i] = make_continuous(
                center=pos, normal=tilt(0.25), scale_u=0.045, scale_v=0.040,
                thickness=3e-3, omega=0.75, color=palette[i], primitive_id=i,
            )
        prims = prims[:4]
    elif kind == "finite_volume":
        prims = [
            make_continuous(
                center=[0.0, 0.0, z0], normal=[0.0, 0.0, 1.0], scale_u=0.05, scale_v=0.05,
                thickness=0.05, omega=0.8, color=palette[0], primitive_id=0,
            ),
            make_continuous(
                center=[0.05, 0.02, z0 + 0.02], normal=tilt(0.3), scale_u=0.04, scale_v=0.035,
                thickness=0.04, omega=0.6, color=palette[1], primitive_id=1,
            ),
        ]
    elif kind == "surface_volume_overlap":
        prims = [
            make_continuous(
                center=[0.0, 0.0, z0 - 0.02], normal=tilt(0.15), scale_u=0.06, scale_v=0.05,
                thickness=H_SURFACE, omega=0.7, color=palette[0], primitive_id=0,
            ),
            make_continuous(
                center=[0.01, -0.01, z0], normal=[0.0, 0.0, 1.0], scale_u=0.05, scale_v=0.05,
                thickness=0.05, omega=0.55, color=palette[1], primitive_id=1,
            ),
            make_continuous(
                center=[-0.01, 0.015, z0 + 0.02], normal=tilt(0.2), scale_u=0.05, scale_v=0.045,
                thickness=H_SURFACE, omega=0.6, color=palette[2], primitive_id=2,
            ),
            make_continuous(
                center=[0.0, 0.0, z0 + 0.035], normal=tilt(0.4), scale_u=0.04, scale_v=0.03,
                thickness=0.03, omega=0.5, color=palette[3], primitive_id=3,
            ),
        ]
    else:  # near_depth_multiple
        for i in range(6):
            h = [H_SURFACE, 2e-2, 4e-2, 1e-3, 5e-2, H_SURFACE][i]
            pos = np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), z0 + 0.006 * i - 0.015])
            prims[i] = make_continuous(
                center=pos, normal=tilt(0.2), scale_u=0.05, scale_v=0.042,
                thickness=h, omega=0.55, color=palette[i], primitive_id=i,
            )

    return ContinuousScene(
        primitives=[p for p in prims if isinstance(p, ContinuousGaussian)],
        rays=rays,
        name=kind,
        metadata={"kind": kind, "seed": int(seed)},
    )


def phase27_target_scene(
    n_primitives: int,
    overlap_level: str,
    seed: int,
    camera: Any,
    size_range: tuple[float, float] = (0.03, 0.07),
) -> ContinuousScene:
    """Target scene with a *continuous* thickness mixture (surface/shell/volume)."""
    from .scene_gen import _DEPTH_SPREAD_FACTOR  # reuse the v0.3 overlap levels

    rng = np.random.default_rng(seed)
    n_surface = int(round(0.3 * n_primitives))
    n_shell = int(round(0.4 * n_primitives))
    n_volume = n_primitives - n_surface - n_shell
    mean_size = 0.5 * (size_range[0] + size_range[1])
    depth_sigma = mean_size * _DEPTH_SPREAD_FACTOR[overlap_level]

    def color_at(pos: np.ndarray) -> np.ndarray:
        phase = np.array([1.7, 2.3, 3.1]) * (pos[0] * 3.0 + pos[1] * 2.0) + 0.5
        return (0.5 + 0.45 * np.sin(phase)).clip(0.0, 1.0)

    kind_rows = ["surface"] * n_surface + ["shell"] * n_shell + ["volume"] * n_volume
    rng.shuffle(kind_rows)
    prims: list[ContinuousGaussian] = []
    for idx, kind in enumerate(kind_rows):
        pos = np.array([
            rng.uniform(-0.35, 0.35),
            rng.uniform(-0.35, 0.35),
            2.0 + rng.normal(0.0, depth_sigma),
        ])
        s = rng.uniform(*size_range)
        n = np.array([0.0, 0.0, 1.0]) + rng.normal(0.0, 0.18, size=3)
        n = n / np.linalg.norm(n)
        # normal is tilted away from z; thickness lives along that normal
        if kind == "surface":
            h = H_SURFACE
        elif kind == "shell":
            h = rng.uniform(3e-3, 2e-2)
        else:
            h = rng.uniform(0.035, 0.06)
        prims.append(
            make_continuous(
                center=pos, normal=n,
                scale_u=s * rng.uniform(0.9, 1.1), scale_v=s * rng.uniform(0.9, 1.1),
                thickness=h,
                omega=rng.uniform(0.45, 0.95),
                color=color_at(pos),
                primitive_id=idx,
            )
        )
    for idx, prim in enumerate(prims):
        prim.primitive_id = idx
    return ContinuousScene(primitives=prims, rays=list(camera.rays()), name=f"target_{overlap_level}")


def phase27_init_scene(
    target: ContinuousScene,
    seed: int,
    jitter: dict[str, float],
    init_thickness: float = 2e-2,
) -> ContinuousScene:
    """Perturbed copy: thickness starts from a *single* value for every primitive."""
    rng = np.random.default_rng(seed + 991)
    prims: list[ContinuousGaussian] = []
    for p in target.primitives:
        d = rng.normal(0.0, jitter.get("center", 0.04), size=3)
        n = p.normal + rng.normal(0.0, jitter.get("normal", 0.15), size=3)
        su = float(p.scale_u * np.exp(rng.normal(0.0, jitter.get("scale", 0.15))))
        sv = float(p.scale_v * np.exp(rng.normal(0.0, jitter.get("scale", 0.15))))
        omega = float(max(p.omega + rng.normal(0.0, jitter.get("omega", 0.15)), 0.05))
        col = np.clip(p.color + rng.normal(0.0, jitter.get("color", 0.12), size=3), 0.0, 1.0)
        prims.append(
            make_continuous(
                center=p.center + d, normal=n, scale_u=su, scale_v=sv,
                thickness=float(init_thickness),
                omega=omega, color=col, primitive_id=p.primitive_id,
            )
        )
    return ContinuousScene(
        primitives=prims, rays=list(target.rays), name=f"init_{target.name}",
        metadata={"jitter": dict(jitter), "init_thickness": float(init_thickness)},
    )


def hard_type_partition(
    target: ContinuousScene, seed: int = 0
) -> tuple[ContinuousScene, np.ndarray]:
    """``HardTypeExchange`` initialisation: discrete type bit, two thickness values.

    The bit is set from the *target* primitive's regime (surface-like vs
    volume-like), which is the information EGGS gets from its own type
    assignment; the discrete ``h`` values are the ones the model may use.
    """
    h_fixed = np.array([H_SURFACE, H_VOLUME])
    bits = (target.thicknesses() > 2e-2).astype(np.int64)
    prims: list[ContinuousGaussian] = []
    for p, bit in zip(target.primitives, bits):
        prims.append(p.with_thickness(float(h_fixed[int(bit)])))
    return ContinuousScene(primitives=prims, rays=list(target.rays), name="hard_type_init"), bits


HARD_THICKNESS_VALUES = (H_SURFACE, H_VOLUME)
