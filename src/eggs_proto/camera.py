"""Pinhole camera producing the ray batch used by all renderers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .types import Ray, _unit, _vec3


@dataclass
class Camera:
    """Pinhole camera.

    The image plane spans a field of view ``fov_deg`` along the vertical axis
    when ``height >= width`` (otherwise the FOV applies to the wider axis);
    pixel ``(row, col)`` -> ray through the pixel centre.
    """

    position: np.ndarray
    target: np.ndarray
    width: int
    height: int
    fov_deg: float = 45.0
    near: float = 0.01
    far: float = 100.0
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    name: str = ""

    def __post_init__(self) -> None:
        self.position = _vec3(self.position, "position")
        self.target = _vec3(self.target, "target")
        self.up = _unit(self.up, "up")
        self.width = int(self.width)
        self.height = int(self.height)
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width/height must be positive")
        self.fov_deg = float(self.fov_deg)
        if not 0.0 < self.fov_deg < 179.0:
            raise ValueError("fov_deg must be in (0, 179)")
        self.near = float(self.near)
        self.far = float(self.far)
        if self.far <= self.near:
            raise ValueError("far must exceed near")
        forward = self.target - self.position
        if np.linalg.norm(forward) < 1e-8:
            raise ValueError("target must differ from position")
        self.forward = _unit(forward, "forward")
        right = np.cross(self.forward, self.up)
        if np.linalg.norm(right) < 1e-8:
            raise ValueError("up must not be parallel to the viewing direction")
        self.right = _unit(right, "right")
        self.down = _unit(np.cross(self.forward, self.right), "down")
        # focal length such that the *shorter* image axis spans fov_deg
        self.focal = 1.0 / np.tan(np.deg2rad(self.fov_deg) / 2.0)
        self.aspect = self.width / float(self.height)

    # ------------------------------------------------------------------ #
    @property
    def resolution(self) -> tuple[int, int]:
        return self.height, self.width

    def direction_for_pixel(self, row: float, col: float) -> np.ndarray:
        """Normalised ray direction for continuous pixel coordinates.

        The pinhole distance is ``focal = 1 / tan(fov / 2)`` so that the
        *shorter* image axis spans ``fov_deg``.
        """
        ny = 2.0 * (row + 0.5) / self.height - 1.0
        nx = 2.0 * (col + 0.5) / self.width - 1.0
        if self.aspect >= 1.0:
            u = nx * self.aspect
            v = ny
        else:
            u = nx
            v = ny / self.aspect
        direction = self.focal * self.forward + u * self.right + v * self.down
        return _unit(direction, "direction")

    def ray_for_pixel(self, row: int, col: int) -> Ray:
        return Ray(
            origin=self.position.copy(),
            direction=self.direction_for_pixel(row, col),
            near=self.near,
            far=self.far,
            pixel_id=(int(row), int(col)),
        )

    def rays(self) -> list[Ray]:
        return [
            self.ray_for_pixel(row, col)
            for row in range(self.height)
            for col in range(self.width)
        ]

    def rays_batch(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(origins, directions, near, far, pixel_ids)`` for the whole image."""
        n = self.width * self.height
        origins = np.repeat(self.position.reshape(1, 3), n, axis=0)
        dirs = np.empty((n, 3), dtype=np.float64)
        pids = np.empty((n, 2), dtype=np.int64)
        k = 0
        for row in range(self.height):
            for col in range(self.width):
                dirs[k] = self.direction_for_pixel(row, col)
                pids[k] = (row, col)
                k += 1
        near = np.full(n, self.near, dtype=np.float64)
        far = np.full(n, self.far, dtype=np.float64)
        return origins, dirs, near, far, pids

    # ------------------------------------------------------------------ #
    def translated(self, offset: np.ndarray, keep_target: bool = False) -> "Camera":
        offset = _vec3(offset, "offset")
        target = self.target if keep_target else self.target + offset
        return Camera(
            position=self.position + offset,
            target=target,
            width=self.width,
            height=self.height,
            fov_deg=self.fov_deg,
            near=self.near,
            far=self.far,
            up=self.up.copy(),
            name=self.name,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position.tolist(),
            "target": self.target.tolist(),
            "width": int(self.width),
            "height": int(self.height),
            "fov_deg": float(self.fov_deg),
            "near": float(self.near),
            "far": float(self.far),
            "up": self.up.tolist(),
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Camera":
        return cls(
            position=np.asarray(data["position"], dtype=np.float64),
            target=np.asarray(data["target"], dtype=np.float64),
            width=int(data["width"]),
            height=int(data["height"]),
            fov_deg=float(data.get("fov_deg", 45.0)),
            near=float(data.get("near", 0.01)),
            far=float(data.get("far", 100.0)),
            up=np.asarray(data.get("up", [0.0, 1.0, 0.0]), dtype=np.float64),
            name=str(data.get("name", "")),
        )
