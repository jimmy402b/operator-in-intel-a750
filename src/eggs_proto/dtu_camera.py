"""DTU camera model: parsing, world/camera transforms, projection, rays, depth->world.

Camera files (``Cameras/*.txt`` and ``dtu_test.zip:dtu/scanXX/cams/*.txt``) look like

```text
extrinsic
 0.970263 0.00747983 0.241939 -191.02
 ...
 0.0 0.0 0.0 1.0

intrinsic
 2892.33 0 823.205
 0 2883.18 619.071
 0 0 1

425 2.5
```

The extrinsic is a 4x4 world->camera matrix in DTU millimetres (OpenCV convention:
camera looks down +z, y down).  The intrinsic is for the original 1600x1200 frame.
The last line is ``depth_min depth_interval`` (MVSNet convention, millimetres).

Rectified images shipped in this workspace are the official "centred 1280x1024 crop
of the 1600x1200 frame downsampled by 2" (640x512).  ``DtuCamera.rescaled`` applies
the centred crop + resize so that intrinsics always match the loaded image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

FULL_WIDTH = 1600
FULL_HEIGHT = 1200


@dataclass(frozen=True)
class DtuCamera:
    """Pinhole camera with a world->camera extrinsic (millimetres)."""

    intrinsics: np.ndarray          # 3x3, for image_width x image_height
    rotation: np.ndarray            # 3x3, world -> camera
    translation: np.ndarray         # 3, world -> camera
    image_width: int
    image_height: int
    camera_id: int = 0
    depth_min: float = 425.0
    depth_interval: float = 2.5

    # ---------------------------------------------------------------- parsing
    @classmethod
    def from_text(
        cls,
        text: str,
        camera_id: int = 0,
        image_size: tuple[int, int] | None = None,
    ) -> "DtuCamera":
        """Parse an MVSNet/DTU ``*_cam.txt`` file.

        ``image_size`` declares the pixel frame the intrinsics belong to.  The
        files shipped with ``dtu_training`` come in two flavours: the shared
        ``Cameras/train/*_cam.txt`` set carries intrinsics for the 160x128
        down-sampled frame (fx = 361.54125), while the full-frame sets carry
        intrinsics for 1600x1200 (fx = 2892.33).  Defaults to 1600x1200.
        """
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        assert lines[0].lower() == "extrinsic", f"unexpected header {lines[0]!r}"
        ext = np.array([[float(v) for v in lines[1 + i].split()] for i in range(4)])
        idx_int = [i for i, ln in enumerate(lines) if ln.lower() == "intrinsic"][0]
        k = np.array([[float(v) for v in lines[idx_int + 1 + i].split()] for i in range(3)])
        extra = lines[idx_int + 4].split()
        depth_min = float(extra[0]) if extra else 425.0
        depth_interval = float(extra[1]) if len(extra) > 1 else 2.5
        width, height = (int(image_size[0]), int(image_size[1])) if image_size else (FULL_WIDTH, FULL_HEIGHT)
        return cls(
            intrinsics=k,
            rotation=ext[:3, :3].copy(),
            translation=ext[:3, 3].copy(),
            image_width=width,
            image_height=height,
            camera_id=int(camera_id),
            depth_min=depth_min,
            depth_interval=depth_interval,
        )

    @classmethod
    def from_file(cls, path, camera_id: int = 0,
                  image_size: tuple[int, int] | None = None) -> "DtuCamera":
        from pathlib import Path

        return cls.from_text(Path(path).read_text(encoding="utf-8"),
                             camera_id=camera_id, image_size=image_size)

    # ------------------------------------------------------------- transforms
    def world_to_camera(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return pts @ self.rotation.T + self.translation

    def camera_to_world(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return (pts - self.translation) @ self.rotation

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project world points; returns (pixels (N,2), z (N,), visible (N,) bool)."""
        cam = self.world_to_camera(points)
        z = cam[:, 2]
        safe = np.where(np.abs(z) > 1e-9, z, 1e-9)
        u = self.intrinsics[0, 0] * cam[:, 0] / safe + self.intrinsics[0, 2]
        v = self.intrinsics[1, 1] * cam[:, 1] / safe + self.intrinsics[1, 2]
        pixels = np.stack([u, v], axis=-1)
        visible = (z > 0.0) & (u >= 0.0) & (u <= self.image_width - 1.0) \
            & (v >= 0.0) & (v <= self.image_height - 1.0)
        return pixels, z, visible

    def pixel_to_camera_ray(self, pixels: np.ndarray) -> np.ndarray:
        """Unnormalised camera-frame ray direction (x, y, 1) for each pixel."""
        px = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        inv = np.linalg.inv(self.intrinsics)
        homogeneous = np.concatenate([px, np.ones_like(px[:, :1])], axis=-1)
        return homogeneous @ inv.T

    def generate_rays(self, pixels: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """World-space ray bundle for the given pixels (default: all pixels)."""
        if pixels is None:
            xs, ys = np.meshgrid(np.arange(self.image_width), np.arange(self.image_height))
            pixels = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=-1)
        cam_dirs = self.pixel_to_camera_ray(pixels)
        world_dirs = cam_dirs @ self.rotation
        norm = np.linalg.norm(world_dirs, axis=-1, keepdims=True)
        directions = world_dirs / norm
        origins = np.broadcast_to(self.camera_to_world(np.zeros((1, 3)))[0],
                                  directions.shape).copy()
        # near/far along the ray: range that certainly brackets the DTU object
        cam_z = cam_dirs[:, 2]
        near = self.depth_min * 0.25 / np.maximum(cam_z, 1e-9)
        far = (self.depth_min + 1024.0 * self.depth_interval) / np.maximum(cam_z, 1e-9)
        return {
            "origin": origins,
            "direction": directions,
            "near": near,
            "far": far,
            "pixel": np.asarray(pixels, dtype=np.float64).reshape(-1, 2),
        }

    def depth_to_world(self, depth: np.ndarray, pixels: np.ndarray) -> np.ndarray:
        """Unproject per-pixel z-depth (millimetres) into world coordinates."""
        cam_dirs = self.pixel_to_camera_ray(pixels)
        depth = np.asarray(depth, dtype=np.float64).reshape(-1)
        cam_points = cam_dirs * depth[:, None]
        # world = R^T (X_cam - t); (X - t) @ R is exactly that for row vectors
        return self.camera_to_world(cam_points)

    def world_point_depth(self, points: np.ndarray) -> np.ndarray:
        """Depth (z along camera axis) of world points; z-depth, DTU convention."""
        return self.world_to_camera(points)[:, 2]

    # ---------------------------------------------------------------- rescale
    def rescale(self, out_width: int, out_height: int) -> "DtuCamera":
        """Centred crop to the target aspect ratio, then resize; adjust intrinsics.

        The image pipeline used by ``dtu_dataset`` is: centre-crop the *available*
        frame (whatever ``image_width``/``image_height`` declare) to the target
        aspect, then resize to ``(out_width, out_height)`` with PIL.  Cropping
        happens inside the frame itself, so 1600x1200 -> 48x36 crops nothing
        (already 4:3) while 640x512 -> 48x36 trims 16 rows top and bottom and
        160x128 -> 48x36 trims 4 rows.
        """
        src_w = float(self.image_width)
        src_h = float(self.image_height)
        aspect = float(out_width) / float(out_height)
        crop_w = min(src_w, src_h * aspect)
        crop_h = min(src_h, src_w / aspect)
        ox = (src_w - crop_w) / 2.0
        oy = (src_h - crop_h) / 2.0
        sx = out_width / crop_w
        sy = out_height / crop_h
        k0 = self.intrinsics
        k = np.array([
            [k0[0, 0] * sx, 0.0, (k0[0, 2] - ox) * sx],
            [0.0, k0[1, 1] * sy, (k0[1, 2] - oy) * sy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        return DtuCamera(
            intrinsics=k,
            rotation=self.rotation,
            translation=self.translation,
            image_width=int(out_width),
            image_height=int(out_height),
            camera_id=self.camera_id,
            # depth bounds are metric (millimetres): independent of the resize
            depth_min=self.depth_min,
            depth_interval=self.depth_interval,
        )

    # -------------------------------------------------------------- validation
    def validation_report(self) -> dict[str, float | bool]:
        """Self-consistency checks for one camera (no GT involved).

        Note: project() maps *world* points, so the camera centre itself
        projects to z = 0 and lands far outside the frame; that is not a
        meaningful check (an earlier version of this method did exactly that and
        always reported ``principal_points_in_frame=False``).  Instead we check
        the principal axis directly: the camera-frame point ``(0, 0, depth_min)``
        must project back to the principal point ``(cx, cy)``.
        """
        r = self.rotation
        ortho = float(np.abs(r @ r.T - np.eye(3)).max())
        det = float(np.linalg.det(r))
        cx = float(self.intrinsics[0, 2])
        cy = float(self.intrinsics[1, 2])
        principal_inside = bool(0.0 <= cx <= self.image_width - 1.0
                                and 0.0 <= cy <= self.image_height - 1.0)
        probe_camera = np.array([[0.0, 0.0, float(self.depth_min)]], dtype=np.float64)
        probe_world = self.camera_to_world(probe_camera)
        pixels, z, visible = self.project(probe_world)
        principal_err = float(np.hypot(pixels[0, 0] - cx, pixels[0, 1] - cy))
        corners = np.array([[-0.5, -0.5], [self.image_width + 0.5, -0.5],
                            [self.image_width + 0.5, self.image_height + 0.5],
                            [-0.5, self.image_height + 0.5]])
        rays = self.generate_rays(corners)
        norm_err = float(np.abs(np.linalg.norm(rays["direction"], axis=-1) - 1.0).max())
        return {
            "rotation_orthogonality_max_err": ortho,
            "rotation_determinant": det,
            "rotation_orthogonal": bool(ortho < 1e-6),
            "rotation_proper": bool(det > 0.0),
            "principal_point_in_frame": principal_inside,
            "principal_point": [cx, cy],
            "principal_probe_pixel": [float(pixels[0, 0]), float(pixels[0, 1])],
            "principal_probe_error_px": principal_err,
            "principal_probe_visible": bool(visible[0]),
            "ray_norm_max_err": norm_err,
            "ray_direction_normalized": bool(norm_err < 1e-9),
            "image_size": [int(self.image_width), int(self.image_height)],
        }

    def to_dict(self) -> dict:
        return {
            "camera_id": int(self.camera_id),
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "intrinsics": self.intrinsics.round(8).tolist(),
            "rotation": self.rotation.round(8).tolist(),
            "translation_mm": self.translation.round(8).tolist(),
            "depth_min_mm": float(self.depth_min),
            "depth_interval_mm": float(self.depth_interval),
        }


def camera_centers(cameras: Iterable[DtuCamera]) -> np.ndarray:
    """World-space camera centres."""
    return np.stack([c.camera_to_world(np.zeros((1, 3)))[0] for c in cameras], axis=0)


def view_directions(cameras: Iterable[DtuCamera]) -> np.ndarray:
    """World-space camera forward axes (row i = camera i looks along -? ) -> +z world dir."""
    rots = np.stack([c.rotation for c in cameras], axis=0)
    # camera looks along +z in camera frame -> world direction is R^T e_z
    return np.einsum("nji,j->ni", rots, np.array([0.0, 0.0, 1.0]))
