"""Data classes for the EGGS CPU prototype.

Every class validates its inputs in ``__post_init__`` and stores float64 NumPy
arrays.  The renderers never mutate instances; use :meth:`Gaussian3D.replace`
/ :meth:`Surfel2D.replace` for parameter updates.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .gaussian_math import (
    alpha_from_optical_depth,
    gaussian_1d_parameters,
    is_positive_definite,
    is_symmetric,
    overlap_integral_1d,
    pintegral_density,
    pintegral_density_full,
    depth_moment,
)

EPS = 1e-12


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _vec3(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _color(value: Any, name: str = "color") -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (3,):
        arr = arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (3,) or (K, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _unit(value: Any, name: str) -> np.ndarray:
    arr = _vec3(value, name)
    norm = float(np.linalg.norm(arr))
    if norm < EPS:
        raise ValueError(f"{name} must be non-zero")
    return arr / norm


def _matrix3(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _scalar_in_unit(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {val}")
    return val


# --------------------------------------------------------------------------- #
# Ray
# --------------------------------------------------------------------------- #
@dataclass
class Ray:
    """A ray ``x(t) = origin + t * direction`` with ``t in [near, far]``."""

    origin: np.ndarray
    direction: np.ndarray
    near: float = 0.0
    far: float = 1e9
    pixel_id: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        self.origin = _vec3(self.origin, "origin")
        self.direction = _unit(self.direction, "direction")
        self.near = float(self.near)
        self.far = float(self.far)
        if not np.isfinite(self.near) or not np.isfinite(self.far):
            raise ValueError("near/far must be finite")
        if self.far <= self.near:
            raise ValueError(f"far ({self.far}) must exceed near ({self.near})")

    # ---- geometry -------------------------------------------------------
    def point(self, t: float | np.ndarray) -> np.ndarray:
        return self.origin + t * self.direction

    def clip(self, lo: float, hi: float) -> tuple[float, float] | None:
        """Clip ``[lo, hi]`` against the ray range; ``None`` if empty."""
        lo_c = max(float(lo), self.near)
        hi_c = min(float(hi), self.far)
        if hi_c <= lo_c:
            return None
        return lo_c, hi_c

    def contains(self, t: float) -> bool:
        return self.near <= float(t) <= self.far

    def direction_norm(self) -> float:
        return float(np.linalg.norm(self.direction))


# --------------------------------------------------------------------------- #
# 1D ray parameters of a 3D Gaussian
# --------------------------------------------------------------------------- #
@dataclass
class RayGaussianParameters:
    """``sigma(t) = amplitude * exp(-(t - mean_t)^2 / (2 std_t^2))``."""

    amplitude: float
    mean_t: float
    std_t: float
    interval_near: float
    interval_far: float
    ray_origin: np.ndarray | None = None
    ray_direction: np.ndarray | None = None

    def _as_array_params(self) -> tuple[float, float, float]:
        return float(self.amplitude), float(self.mean_t), float(self.std_t)

    def integral_density(self, lo: float, hi: float) -> float:
        amp, mu, beta = self._as_array_params()
        return pintegral_density(amp, mu, beta, lo, hi)

    def integral_over_support(self) -> float:
        return self.integral_density(self.interval_near, self.interval_far)

    def analytic_optical_depth(self) -> float:
        amp, mu, beta = self._as_array_params()
        return pintegral_density_full(amp, mu, beta)

    def alpha(self) -> float:
        return alpha_from_optical_depth(self.analytic_optical_depth())

    def analytic_depth_moment(self) -> float:
        """``int t sigma(t) dt / int sigma(t) dt`` over the whole line."""
        return float(self.mean_t)

    def interval_depth_moment(self) -> float:
        amp, mu, beta = self._as_array_params()
        lo, hi = self.interval_near, self.interval_far
        denom = pintegral_density(amp, mu, beta, lo, hi)
        if denom <= EPS:
            return float(mu)
        return depth_moment(amp, mu, beta, lo, hi) / denom

    def to_dict(self) -> dict[str, float]:
        return {
            "amplitude": float(self.amplitude),
            "mean_t": float(self.mean_t),
            "std_t": float(self.std_t),
            "interval_near": float(self.interval_near),
            "interval_far": float(self.interval_far),
        }


# --------------------------------------------------------------------------- #
# SurfaceEvent
# --------------------------------------------------------------------------- #
@dataclass
class SurfaceEvent:
    """A discrete surface interaction on the ray; multiplies ``T`` by ``1-alpha``."""

    t: float
    alpha: float
    color: np.ndarray
    normal: np.ndarray | None
    primitive_id: int
    thickness: float = 0.0

    def __post_init__(self) -> None:
        self.t = float(self.t)
        self.alpha = _scalar_in_unit(self.alpha, "alpha")
        self.color = _color(self.color)[0]
        if self.normal is not None:
            self.normal = _unit(self.normal, "normal")
        self.primitive_id = int(self.primitive_id)
        self.thickness = float(self.thickness)
        if self.thickness < 0.0:
            raise ValueError("thickness must be >= 0")

    @property
    def interval(self) -> tuple[float, float]:
        half = 0.5 * self.thickness
        return self.t - half, self.t + half

    @property
    def transmittance_factor(self) -> float:
        return float(1.0 - self.alpha)

    def transmittance_change(self, t_prev: float) -> float:
        """``1 - alpha`` if ``t_prev`` is in front of the event, else 1."""
        return self.transmittance_factor if t_prev < self.t else 1.0


# --------------------------------------------------------------------------- #
# Gaussian3D
# --------------------------------------------------------------------------- #
@dataclass
class Gaussian3D:
    """3D volume Gaussian with constant RGB and a ray-independent opacity."""

    mean: np.ndarray
    covariance: np.ndarray
    opacity: float
    color: np.ndarray
    primitive_id: int = 0
    #: alpha of a central ray along the longest axis is exactly ``opacity``
    opacity_is_central_alpha: bool = True
    name: str = ""

    def __post_init__(self) -> None:
        self.mean = _vec3(self.mean, "mean")
        self.covariance = _matrix3(self.covariance, "covariance")
        if not is_symmetric(self.covariance):
            raise ValueError("covariance must be symmetric")
        if not is_positive_definite(self.covariance):
            raise ValueError("covariance must be positive definite")
        self.opacity = _scalar_in_unit(self.opacity, "opacity")
        self.color = _color(self.color)
        self.primitive_id = int(self.primitive_id)
        self._sinv = np.linalg.inv(self.covariance)
        self._eigvals = np.linalg.eigvalsh(self.covariance)
        self._ref_length = float(np.sqrt(self._eigvals[-1]))

    # ---- basic properties ----------------------------------------------
    @property
    def covariance_inverse(self) -> np.ndarray:
        return self._sinv

    @property
    def ref_length(self) -> float:
        """1-sigma extent along the longest axis."""
        return self._ref_length

    @property
    def scales(self) -> np.ndarray:
        return np.sqrt(np.clip(self._eigvals, 0.0, None))

    @property
    def peak_density(self) -> float:
        """Peak density ``A_peak`` such that a central ray alpha equals opacity."""
        if self.opacity_is_central_alpha:
            if self.opacity <= 1e-15:
                return 0.0
            return float(-np.log1p(-self.opacity) / (np.sqrt(2.0 * np.pi) * self.ref_length))
        return float(self.opacity)

    @property
    def is_visible(self) -> bool:
        return self.opacity > 1e-15

    # ---- density --------------------------------------------------------
    def density_at(self, point: Any) -> float:
        p = _vec3(point, "point")
        m = p - self.mean
        q = float(m @ self._sinv @ m)
        return float(self.peak_density * np.exp(-0.5 * max(q, 0.0)))

    def density_at_many(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        m = pts - self.mean
        q = np.einsum("...i,ij,...j->...", m, self._sinv, m)
        return self.peak_density * np.exp(-0.5 * np.clip(q, 0.0, None))

    # ---- ray projection -------------------------------------------------
    def ray_parameters(self, ray: Ray, k_sigma: float = 4.0) -> RayGaussianParameters:
        amp, mu_t, beta, _ = gaussian_1d_parameters(
            self._sinv, ray.origin, self.mean, ray.direction, self.peak_density
        )
        lo = mu_t - k_sigma * beta
        hi = mu_t + k_sigma * beta
        clipped = ray.clip(lo, hi)
        if clipped is None:
            return RayGaussianParameters(
                amplitude=0.0,
                mean_t=mu_t,
                std_t=beta,
                interval_near=lo,
                interval_far=lo,
                ray_origin=ray.origin,
                ray_direction=ray.direction,
            )
        return RayGaussianParameters(
            amplitude=amp,
            mean_t=mu_t,
            std_t=beta,
            interval_near=clipped[0],
            interval_far=clipped[1],
            ray_origin=ray.origin,
            ray_direction=ray.direction,
        )

    def depth_interval(
        self, ray: Ray, k_sigma: float = 4.0
    ) -> tuple[float, float] | None:
        params = self.ray_parameters(ray, k_sigma=k_sigma)
        if params.amplitude <= 0.0 or params.interval_far <= params.interval_near:
            return None
        return params.interval_near, params.interval_far

    # ---- integrals ------------------------------------------------------
    def analytic_density_integral(self, ray: Ray, k_sigma: float | None = None) -> float:
        params = self.ray_parameters(ray)
        if k_sigma is None:
            return params.analytic_optical_depth()
        return params.integral_density(
            params.mean_t - k_sigma * params.std_t, params.mean_t + k_sigma * params.std_t
        )

    def analytic_depth_moment_mean(self, ray: Ray) -> float:
        return self.ray_parameters(ray).analytic_depth_moment()

    def overlap_score(self, other: "Gaussian3D", ray: Ray) -> float:
        """``int sigma_i(t) sigma_j(t) dt`` for the two Gaussians on ``ray``."""
        pi = self.ray_parameters(ray)
        pj = other.ray_parameters(ray)
        return overlap_integral_1d(
            pi.amplitude, pi.mean_t, pi.std_t, pj.amplitude, pj.mean_t, pj.std_t
        )

    def center_depth(self, ray: Ray) -> float:
        return self.ray_parameters(ray).mean_t

    def replace(self, **updates: Any) -> "Gaussian3D":
        return dataclasses.replace(self, **updates)

    # ---- (de)serialisation ----------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "covariance": self.covariance.tolist(),
            "opacity": float(self.opacity),
            "color": self.color.tolist(),
            "primitive_id": int(self.primitive_id),
            "opacity_is_central_alpha": bool(self.opacity_is_central_alpha),
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Gaussian3D":
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float64),
            covariance=np.asarray(data["covariance"], dtype=np.float64),
            opacity=float(data["opacity"]),
            color=np.asarray(data["color"], dtype=np.float64),
            primitive_id=int(data.get("primitive_id", 0)),
            opacity_is_central_alpha=bool(data.get("opacity_is_central_alpha", True)),
            name=str(data.get("name", "")),
        )


# --------------------------------------------------------------------------- #
# Surfel2D
# --------------------------------------------------------------------------- #
@dataclass
class SurfelIntersection:
    t: float
    u_coord: float
    v_coord: float
    footprint: float
    alpha: float
    cos_angle: float
    normal: np.ndarray
    primitive_id: int


@dataclass
class Surfel2D:
    """A 2D Gaussian surfel rendered as a zero-thickness surface event."""

    center: np.ndarray
    tangent_u: np.ndarray
    tangent_v: np.ndarray
    scale_u: float
    scale_v: float
    opacity: float
    color: np.ndarray
    primitive_id: int = 0
    normal: np.ndarray | None = None
    grazing_power: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        self.center = _vec3(self.center, "center")
        u = _unit(self.tangent_u, "tangent_u")
        v_raw = np.asarray(self.tangent_v, dtype=np.float64).reshape(-1)
        if v_raw.shape != (3,):
            raise ValueError("tangent_v must have shape (3,)")
        # orthogonalise tangent_v against u so the frame is always well defined
        v = v_raw - float(v_raw @ u) * u
        if np.linalg.norm(v) < 1e-8:
            raise ValueError("tangent_v must not be parallel to tangent_u")
        self.tangent_u = u
        self.tangent_v = _unit(v, "tangent_v")
        cross = np.cross(self.tangent_u, self.tangent_v)
        if self.normal is None:
            self.normal = _unit(cross, "normal")
        else:
            n = _unit(self.normal, "normal")
            if float(n @ cross) < 0.0:
                n = -n
            self.normal = n
        self.scale_u = float(self.scale_u)
        self.scale_v = float(self.scale_v)
        if self.scale_u <= 0.0 or self.scale_v <= 0.0:
            raise ValueError("scale_u and scale_v must be positive")
        self.opacity = _scalar_in_unit(self.opacity, "opacity")
        self.color = _color(self.color)[0]
        self.primitive_id = int(self.primitive_id)
        self.grazing_power = float(self.grazing_power)
        if self.grazing_power < 0.0:
            raise ValueError("grazing_power must be >= 0")

    # ---- intersection ---------------------------------------------------
    def cos_with_ray(self, ray: Ray) -> float:
        return abs(float(self.normal @ ray.direction))

    def intersect_ray(self, ray: Ray) -> SurfelIntersection | None:
        denom = float(self.normal @ ray.direction)
        if abs(denom) < 1e-10:
            return None  # ray parallel to the plane
        t = float((self.center - ray.origin) @ self.normal) / denom
        if not ray.contains(t):
            return None
        hit = ray.point(t) - self.center
        du = float(hit @ self.tangent_u)
        dv = float(hit @ self.tangent_v)
        r2 = (du / self.scale_u) ** 2 + (dv / self.scale_v) ** 2
        footprint = float(np.exp(-0.5 * r2))
        cos_angle = abs(denom)
        alpha = float(self.opacity) * footprint
        if self.grazing_power > 0.0:
            alpha *= float(max(cos_angle, 0.0)) ** self.grazing_power
        alpha = float(min(max(alpha, 0.0), 1.0))
        return SurfelIntersection(
            t=t,
            u_coord=du,
            v_coord=dv,
            footprint=footprint,
            alpha=alpha,
            cos_angle=cos_angle,
            normal=self.normal.copy(),
            primitive_id=self.primitive_id,
        )

    def event(self, ray: Ray) -> SurfaceEvent | None:
        inter = self.intersect_ray(ray)
        if inter is None:
            return None
        return SurfaceEvent(
            t=inter.t,
            alpha=inter.alpha,
            color=self.color.copy(),
            normal=self.normal.copy(),
            primitive_id=self.primitive_id,
        )

    def finite_thickness_interval(
        self, ray: Ray, thickness: float
    ) -> tuple[float, float] | None:
        inter = self.intersect_ray(ray)
        if inter is None:
            return None
        half = 0.5 * float(thickness)
        clipped = ray.clip(inter.t - half, inter.t + half)
        return clipped

    def center_depth(self, ray: Ray) -> float:
        inter = self.intersect_ray(ray)
        return float("inf") if inter is None else inter.t

    def replace(self, **updates: Any) -> "Surfel2D":
        return dataclasses.replace(self, **updates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "center": self.center.tolist(),
            "tangent_u": self.tangent_u.tolist(),
            "tangent_v": self.tangent_v.tolist(),
            "scale_u": float(self.scale_u),
            "scale_v": float(self.scale_v),
            "opacity": float(self.opacity),
            "color": self.color.tolist(),
            "primitive_id": int(self.primitive_id),
            "normal": self.normal.tolist(),
            "grazing_power": float(self.grazing_power),
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Surfel2D":
        return cls(
            center=np.asarray(data["center"], dtype=np.float64),
            tangent_u=np.asarray(data["tangent_u"], dtype=np.float64),
            tangent_v=np.asarray(data["tangent_v"], dtype=np.float64),
            scale_u=float(data["scale_u"]),
            scale_v=float(data["scale_v"]),
            opacity=float(data["opacity"]),
            color=np.asarray(data["color"], dtype=np.float64),
            primitive_id=int(data.get("primitive_id", 0)),
            normal=(
                None if data.get("normal") is None else np.asarray(data["normal"], dtype=np.float64)
            ),
            grazing_power=float(data.get("grazing_power", 0.0)),
            name=str(data.get("name", "")),
        )


# --------------------------------------------------------------------------- #
# overlap / compositing bookkeeping
# --------------------------------------------------------------------------- #
@dataclass
class OverlapEdge:
    primitive_i: int
    primitive_j: int
    interval_overlap: float
    density_overlap: float
    depth_order_margin: float
    swap_bound: float

    def normalized_overlap(self, norm: float) -> float:
        return float(self.interval_overlap / norm) if norm > 0 else 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "primitive_i": int(self.primitive_i),
            "primitive_j": int(self.primitive_j),
            "interval_overlap": float(self.interval_overlap),
            "density_overlap": float(self.density_overlap),
            "depth_order_margin": float(self.depth_order_margin),
            "swap_bound": float(self.swap_bound),
        }


@dataclass
class CompositingResult:
    """Unified per-ray output of all renderers."""

    color: np.ndarray
    depth: float
    normal: np.ndarray | None
    transmittance: float
    per_primitive_weights: np.ndarray
    risk_score: float
    num_expensive_operations: int
    renderer_name: str
    alpha_coverage: float = 0.0
    expensive: bool = False
    num_components: int = 0
    num_expensive_components: int = 0
    num_quadrature_samples: int = 0
    primitive_ids: np.ndarray | None = None
    edges: list[OverlapEdge] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.color = _vec3(self.color, "color")
        self.depth = float(self.depth)
        if self.normal is not None:
            self.normal = _vec3(self.normal, "normal")
        self.transmittance = float(self.transmittance)
        self.per_primitive_weights = np.asarray(self.per_primitive_weights, dtype=np.float64)
        self.risk_score = float(self.risk_score)
        self.num_expensive_operations = int(self.num_expensive_operations)
        self.renderer_name = str(self.renderer_name)
        self.alpha_coverage = float(self.alpha_coverage)
        self.expensive = bool(self.expensive)
        self.num_components = int(self.num_components)
        self.num_expensive_components = int(self.num_expensive_components)
        self.num_quadrature_samples = int(self.num_quadrature_samples)

    def color_error(self, other: "CompositingResult") -> float:
        return float(np.linalg.norm(self.color - other.color))

    def to_dict(self) -> dict[str, Any]:
        return {
            "color": self.color.tolist(),
            "depth": self.depth,
            "normal": None if self.normal is None else self.normal.tolist(),
            "transmittance": self.transmittance,
            "risk_score": self.risk_score,
            "num_expensive_operations": self.num_expensive_operations,
            "renderer_name": self.renderer_name,
            "alpha_coverage": self.alpha_coverage,
            "expensive": self.expensive,
            "num_components": self.num_components,
            "num_expensive_components": self.num_expensive_components,
            "num_quadrature_samples": self.num_quadrature_samples,
            "per_primitive_weights": self.per_primitive_weights.tolist(),
        }


# --------------------------------------------------------------------------- #
# GroundTruth
# --------------------------------------------------------------------------- #
@dataclass
class GroundTruth:
    """Reference buffers produced by the oracle renderer."""

    color: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    transmittance: np.ndarray
    alpha_coverage: np.ndarray | None = None
    num_samples: np.ndarray | None = None
    resolution: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        self.color = np.asarray(self.color, dtype=np.float64)
        self.depth = np.asarray(self.depth, dtype=np.float64)
        self.normal = np.asarray(self.normal, dtype=np.float64)
        self.transmittance = np.asarray(self.transmittance, dtype=np.float64)
        if self.color.ndim != 3 or self.color.shape[-1] != 3:
            raise ValueError("GroundTruth.color must be (H, W, 3)")
        if self.depth.shape != self.color.shape[:2]:
            raise ValueError("GroundTruth.depth must match (H, W)")
        if self.normal.shape != self.color.shape:
            raise ValueError("GroundTruth.normal must be (H, W, 3)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "color": self.color.tolist(),
            "depth": self.depth.tolist(),
            "normal": self.normal.tolist(),
            "transmittance": self.transmittance.tolist(),
            "alpha_coverage": (
                None if self.alpha_coverage is None else self.alpha_coverage.tolist()
            ),
            "num_samples": None if self.num_samples is None else self.num_samples.tolist(),
            "resolution": None if self.resolution is None else list(self.resolution),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GroundTruth":
        return cls(
            color=np.asarray(data["color"], dtype=np.float64),
            depth=np.asarray(data["depth"], dtype=np.float64),
            normal=np.asarray(data["normal"], dtype=np.float64),
            transmittance=np.asarray(data["transmittance"], dtype=np.float64),
            alpha_coverage=(
                None
                if data.get("alpha_coverage") is None
                else np.asarray(data["alpha_coverage"], dtype=np.float64)
            ),
            num_samples=(
                None if data.get("num_samples") is None else np.asarray(data["num_samples"], dtype=np.float64)
            ),
            resolution=(
                None if data.get("resolution") is None else tuple(int(v) for v in data["resolution"])
            ),
        )


# --------------------------------------------------------------------------- #
# Scene
# --------------------------------------------------------------------------- #
@dataclass
class Scene:
    gaussians_3d: list[Gaussian3D] = field(default_factory=list)
    surfels_2d: list[Surfel2D] = field(default_factory=list)
    rays: list[Ray] = field(default_factory=list)
    ground_truth: GroundTruth | None = None
    name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.gaussians_3d = list(self.gaussians_3d)
        self.surfels_2d = list(self.surfels_2d)
        self.rays = list(self.rays)
        self.metadata = dict(self.metadata)

    # ---- properties ------------------------------------------------------
    @property
    def n_primitives(self) -> int:
        return len(self.gaussians_3d) + len(self.surfels_2d)

    @property
    def primitives(self) -> list[Gaussian3D | Surfel2D]:
        return [*self.gaussians_3d, *self.surfels_2d]

    @property
    def surfel_fraction(self) -> float:
        if self.n_primitives == 0:
            return 0.0
        return len(self.surfels_2d) / self.n_primitives

    def primitive_types(self) -> list[str]:
        return ["gaussian3d"] * len(self.gaussians_3d) + ["surfel2d"] * len(self.surfels_2d)

    def assign_ids(self) -> None:
        for idx, prim in enumerate(self.primitives):
            prim.primitive_id = idx

    # ---- construction ----------------------------------------------------
    def copy(self) -> "Scene":
        return Scene.from_dict(self.to_dict())

    def with_primitives(
        self,
        gaussians_3d: Sequence[Gaussian3D] | None = None,
        surfels_2d: Sequence[Surfel2D] | None = None,
    ) -> "Scene":
        return Scene(
            gaussians_3d=list(gaussians_3d if gaussians_3d is not None else self.gaussians_3d),
            surfels_2d=list(surfels_2d if surfels_2d is not None else self.surfels_2d),
            rays=list(self.rays),
            ground_truth=self.ground_truth,
            name=self.name,
            metadata=dict(self.metadata),
        )

    # ---- overlap statistics ---------------------------------------------
    def ray_overlap_ratio(self, ray_index: int = 0, k_sigma: float = 3.0) -> float:
        """Fraction of active primitives whose effective interval overlaps another."""
        from .overlap_graph import build_ray_intervals, overlap_ratio  # local import

        intervals = build_ray_intervals(self, self.rays[ray_index], k_sigma=k_sigma)
        return overlap_ratio(intervals)

    def filter_by_overlap(self, min_overlap: float, k_sigma: float = 3.0) -> "Scene":
        """Return the scene restricted to rays whose overlap ratio exceeds ``min_overlap``."""
        keep = [
            ray
            for idx, ray in enumerate(self.rays)
            if self.ray_overlap_ratio(idx, k_sigma=k_sigma) >= min_overlap
        ]
        return Scene(
            gaussians_3d=list(self.gaussians_3d),
            surfels_2d=list(self.surfels_2d),
            rays=keep,
            ground_truth=self.ground_truth,
            name=self.name,
            metadata=dict(self.metadata),
        )

    # ---- serialisation ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metadata": self.metadata,
            "gaussians_3d": [g.to_dict() for g in self.gaussians_3d],
            "surfels_2d": [s.to_dict() for s in self.surfels_2d],
            "rays": [
                {
                    "origin": r.origin.tolist(),
                    "direction": r.direction.tolist(),
                    "near": r.near,
                    "far": r.far,
                    "pixel_id": None if r.pixel_id is None else list(r.pixel_id),
                }
                for r in self.rays
            ],
            "ground_truth": None if self.ground_truth is None else self.ground_truth.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Scene":
        rays = [
            Ray(
                origin=np.asarray(r["origin"], dtype=np.float64),
                direction=np.asarray(r["direction"], dtype=np.float64),
                near=float(r.get("near", 0.0)),
                far=float(r["far"]),
                pixel_id=(
                    None if r.get("pixel_id") is None else (int(r["pixel_id"][0]), int(r["pixel_id"][1]))
                ),
            )
            for r in data.get("rays", [])
        ]
        gt = None if data.get("ground_truth") is None else GroundTruth.from_dict(data["ground_truth"])
        return cls(
            gaussians_3d=[Gaussian3D.from_dict(g) for g in data.get("gaussians_3d", [])],
            surfels_2d=[Surfel2D.from_dict(s) for s in data.get("surfels_2d", [])],
            rays=rays,
            ground_truth=gt,
            name=str(data.get("name", "")),
            metadata=dict(data.get("metadata", {})),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".npz":
            np.savez_compressed(path, json=np.array(json.dumps(self.to_dict())))
        else:
            path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Scene":
        path = Path(path)
        if path.suffix == ".npz":
            with np.load(path) as data:
                payload = json.loads(str(data["json"]))
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(payload)
