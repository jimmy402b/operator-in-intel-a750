"""Loss functions (NumPy and torch) used by the Phase-3 optimisation."""

from __future__ import annotations

from typing import Any

import numpy as np

EPS = 1e-8


# --------------------------------------------------------------------------- #
# numpy versions (evaluation)
# --------------------------------------------------------------------------- #
def l1(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def masked_l1(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs(a - b)[mask]))


def cosine_distance(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    an = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), EPS)
    bn = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), EPS)
    cos = np.sum(an * bn, axis=-1)
    dist = 1.0 - cos
    if mask is not None:
        dist = dist[mask]
        if dist.size == 0:
            return 0.0
    return float(np.mean(dist))


# --------------------------------------------------------------------------- #
# torch versions (training)
# --------------------------------------------------------------------------- #
def torch_color_l1(pred: Any, gt: Any, mask: Any | None = None) -> Any:
    import torch

    diff = (pred - gt).abs()
    if mask is None:
        return diff.mean()
    m = mask[..., None].to(diff.dtype)
    return (diff * m).sum() / (m.sum() * diff.shape[-1]).clamp(min=1.0)


def torch_depth_l1(pred: Any, gt: Any, mask: Any) -> Any:
    import torch

    diff = (pred - gt).abs()
    m = mask.to(diff.dtype)
    return (diff * m).sum() / m.sum().clamp(min=1.0)


def torch_normal_cosine(pred: Any, gt: Any, mask: Any) -> Any:
    import torch

    p = pred / torch.clamp(torch.linalg.norm(pred, dim=-1, keepdim=True), min=EPS)
    g = gt / torch.clamp(torch.linalg.norm(gt, dim=-1, keepdim=True), min=EPS)
    cos = torch.sum(p * g, dim=-1)
    m = mask.to(cos.dtype)
    return ((1.0 - cos) * m).sum() / m.sum().clamp(min=1.0)
