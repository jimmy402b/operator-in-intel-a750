"""DTU dataset IO: rectified images, GT depth (evaluation only), rays, views.

Coordinate chain (established from the official DTU rectification notes recorded in
``80_数据集/DTU/prepared/scan24/conversion.json``):

```
1600x1200 full frame  --centre crop-->  1280x1024  --downsample-->  640x512 PNG (our images)
1600x1200 full frame  --centre crop-->  1280x1024  --downsample-->  160x128  PFM (GT depth, eval only)
```

so every loaded asset is expressed as a centred box of the full frame and resampled
to the requested output size.  The camera intrinsics are rescaled with the very same
box in :meth:`DtuCamera.rescale`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .dtu_camera import FULL_HEIGHT, FULL_WIDTH, DtuCamera

SOURCE_IMAGE_SIZE = (640, 512)
SOURCE_IMAGE_REGION = (160.0, 88.0, 1280.0, 1024.0)   # x, y, w, h inside the 1600x1200 frame
GT_SMALL_SIZE = (160, 128)
GT_SMALL_REGION = (160.0, 88.0, 1280.0, 1024.0)
GT_FULL_REGION = (0.0, 0.0, float(FULL_WIDTH), float(FULL_HEIGHT))


def read_pfm(path: str | Path) -> np.ndarray:
    """Read a PFM depth map; returns float32 (H, W) with rows top-to-bottom."""
    path = Path(path)
    with path.open("rb") as handle:
        header = handle.readline().strip()
        if header not in (b"PF", b"Pf"):
            raise ValueError(f"{path}: not a PFM file ({header!r})")
        dims = handle.readline().split()
        width, height = int(dims[0]), int(dims[1])
        scale = float(handle.readline().strip())
        data = np.frombuffer(handle.read(width * height * 4), dtype=np.float32)
    arr = data.reshape(height, width)
    if scale < 0:            # little endian; PFM stores rows bottom-to-top
        arr = arr[::-1]
    return np.ascontiguousarray(arr, dtype=np.float32)


def region_crop(region, out_width: int, out_height: int) -> tuple[float, float, float, float]:
    """Centre crop of ``region`` (full-frame mm/python coords) to the output aspect.

    ``region`` is ``(x0, y0, width, height)`` in the original 1600x1200 frame.
    The crop stays inside the region, so an asset that only covers part of the
    sensor (e.g. the 1280x1024 rectified window, aspect 1.25) is never silently
    stretched to a 4:3 output: 1280x1024 -> 48x36 trims 32 rows, keeping pixels
    square.
    """
    x0, y0, sw, sh = region
    aspect = float(out_width) / float(out_height)
    crop_w = min(float(sw), float(sh) * aspect)
    crop_h = min(float(sh), float(sw) / aspect)
    ox = float(x0) + (float(sw) - crop_w) / 2.0
    oy = float(y0) + (float(sh) - crop_h) / 2.0
    return ox, oy, crop_w, crop_h


def full_frame_crop(out_width: int, out_height: int) -> tuple[float, float, float, float]:
    """Centre crop of the full 1600x1200 frame matching the output aspect ratio."""
    return region_crop((0.0, 0.0, float(FULL_WIDTH), float(FULL_HEIGHT)),
                       out_width, out_height)


def _resample(arr: np.ndarray, src_region, out_size: tuple[int, int],
              resample: int = Image.BILINEAR) -> np.ndarray:
    """Crop the output window out of ``arr`` (which covers ``src_region``) and resize."""
    sx0, sy0, sw, sh = src_region
    ox, oy, cw, ch = region_crop(src_region, *out_size)
    scale_x = arr.shape[1] / float(sw)
    scale_y = arr.shape[0] / float(sh)
    left = (ox - sx0) * scale_x
    top = (oy - sy0) * scale_y
    right = left + cw * scale_x
    bottom = top + ch * scale_y
    left, top = max(0.0, left), max(0.0, top)
    right = min(float(arr.shape[1]), right)
    bottom = min(float(arr.shape[0]), bottom)
    crop = arr[int(round(top)):int(round(bottom)), int(round(left)):int(round(right))]
    if crop.size == 0:
        raise ValueError("empty crop")
    image = Image.fromarray(crop) if crop.dtype == np.uint8 else None
    if crop.dtype == np.uint8:
        return np.asarray(image.resize(out_size, resample))
    # float images: resize per channel through PIL float mode
    channels = []
    for c in range(crop.shape[2]) if crop.ndim == 3 else [None]:
        plane = crop[..., c] if c is not None else crop
        pil = Image.fromarray(plane.astype(np.float32), mode="F")
        channels.append(np.asarray(pil.resize(out_size, resample)))
    out = np.stack(channels, axis=-1) if crop.ndim == 3 else channels[0]
    return out


def load_color(path: str | Path, out_size: tuple[int, int]) -> np.ndarray:
    """Load a rectified RGB image, centred-crop and resize; returns float64 in [0, 1]."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    region = SOURCE_IMAGE_REGION if arr.shape[:2] == (512, 640) else GT_FULL_REGION
    out = _resample(arr, region, out_size, Image.BILINEAR)
    return out.astype(np.float64) / 255.0


def load_mask(path: str | Path, out_size: tuple[int, int]) -> np.ndarray:
    """Load a mask (1 = valid).  This copy ships no foreground mask -> all valid."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.uint8)
    region = SOURCE_IMAGE_REGION if arr.shape[:2] == (512, 640) else GT_FULL_REGION
    out = _resample(arr, region, out_size, Image.NEAREST)
    return (out > 127).astype(np.float64)


def load_gt_depth(path: str | Path, out_size: tuple[int, int],
                  valid_threshold: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Load official GT depth and resample; evaluation only, returns (depth, valid)."""
    raw = read_pfm(path)
    region = GT_SMALL_REGION if raw.shape == (128, 160) else GT_FULL_REGION
    depth = _resample(raw, region, out_size, Image.NEAREST).astype(np.float64)
    valid = depth > valid_threshold
    depth = np.where(valid, depth, 0.0)
    return depth, valid


@dataclass
class DtuView:
    """One DTU view: camera + colour image (+ optional evaluation-only GT depth)."""

    view_id: int
    camera: DtuCamera
    color: np.ndarray
    name: str
    mask: np.ndarray | None = None

    @property
    def height(self) -> int:
        return int(self.color.shape[0])

    @property
    def width(self) -> int:
        return int(self.color.shape[1])

    def pixels(self) -> np.ndarray:
        xs, ys = np.meshgrid(np.arange(self.width), np.arange(self.height))
        return np.stack([xs.reshape(-1), ys.reshape(-1)], axis=-1).astype(np.float64)

    def rays(self) -> dict[str, np.ndarray]:
        return self.camera.generate_rays(self.pixels())

    def to_dict(self) -> dict:
        return {"view_id": int(self.view_id), "name": self.name,
                "width": self.width, "height": self.height,
                "camera": self.camera.to_dict()}


def load_views(
    scan_dir: str | Path,
    view_ids: list[int],
    out_size: tuple[int, int],
    camera_subdir: str = "cameras",
    image_subdir: str = "train",
    image_pattern: str = "rect_{view:03d}_3_r5000.png",
    camera_image_size: tuple[int, int] | None = GT_SMALL_SIZE,
) -> list[DtuView]:
    """Load cameras + colour images for the requested DTU view ids (0-based).

    ``camera_image_size`` is the pixel frame declared by the ``*_cam.txt``
    intrinsics; the shared ``dtu_training/Cameras/train`` set uses 160x128
    (fx = 361.54125).  View id ``v`` maps to ``rect_{v+1:03d}`` and to
    ``depth_map_{v:04d}.pfm`` (verified in Phase 37).
    """
    scan_dir = Path(scan_dir)
    views: list[DtuView] = []
    for vid in view_ids:
        cam = DtuCamera.from_file(scan_dir / camera_subdir / f"{int(vid):08d}_cam.txt",
                                  camera_id=int(vid), image_size=camera_image_size)
        cam = cam.rescale(*out_size)
        image_path = scan_dir / image_subdir / image_pattern.format(view=int(vid) + 1)
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        color = load_color(image_path, out_size)
        views.append(DtuView(view_id=int(vid), camera=cam, color=color, name=image_path.name))
    return views


def scenes_to_torch_tensors(views: list[DtuView]):
    """Concatenate the views into a ray batch + target (image, mask) tensors."""
    import torch

    origins, directions, nears, fars, pixels, ids = [], [], [], [], [], []
    colors, masks = [], []
    offset = 0
    for view in views:
        bundle = view.rays()
        origins.append(bundle["origin"])
        directions.append(bundle["direction"])
        nears.append(bundle["near"])
        fars.append(bundle["far"])
        pixels.append(bundle["pixel"])
        n = bundle["origin"].shape[0]
        ids.append(np.full(n, view.view_id, dtype=np.int64))
        colors.append(view.color.reshape(-1, 3))
        masks.append((view.mask.reshape(-1) if view.mask is not None
                      else np.ones(n, dtype=np.float64)))
        offset += n
    arrays = {
        "origin": np.concatenate(origins),
        "direction": np.concatenate(directions),
        "near": np.concatenate(nears),
        "far": np.concatenate(fars),
        "pixel": np.concatenate(pixels),
        "view_id": np.concatenate(ids),
        "color": np.concatenate(colors),
        "mask": np.concatenate(masks),
    }
    tensors = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in arrays.items()}
    return tensors


def compute_near_far(views: list[DtuView], points_world: np.ndarray,
                     margin: float = 0.15) -> list[tuple[float, float]]:
    """Per-view near/far from the initialisation cloud (no GT involved)."""
    out = []
    for view in views:
        z = view.camera.world_point_depth(points_world)
        z = z[np.isfinite(z) & (z > 0)]
        if z.size == 0:
            out.append((view.camera.depth_min * 0.25, view.camera.depth_min * 3.0))
            continue
        near = max(float(z.min()) * (1.0 - margin), 1.0)
        far = float(z.max()) * (1.0 + margin)
        out.append((near, far))
    return out
