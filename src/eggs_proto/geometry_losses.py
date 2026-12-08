"""Loss composition for the v0.5 follow-up experiments.

The manual fixes four regimes (no loss-weight search):

==============  ==================================================================
regime          terms
==============  ==================================================================
``photo_only``              photometric L1 only
``photo_depth``             + depth (CENTER_PROXY by default)
``photo_depth_normal``      + normal cosine
``photo_depth_normal_freq`` + normal cosine + frequency-decoupled appearance
                            consistency (makes the SH colour invariant across
                            views, so appearance and geometry cannot hide
                            behind each other)
==============  ==================================================================

Every weight is explicit and must be stored in the config, exactly as the
manual requires.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

REGIMES: tuple[str, ...] = ("photo_only", "photo_depth", "photo_depth_normal",
                            "photo_depth_normal_freq")


@dataclass
class LossConfig:
    """Weights of the composite loss (all terms are masked mean L1 / cosine)."""

    name: str = "photo_depth_normal"
    w_photometric: float = 1.0
    w_depth: float = 0.25
    w_normal: float = 0.05
    w_thickness_smooth: float = 0.0
    w_view_consistency: float = 0.0

    def __post_init__(self) -> None:
        if self.name not in REGIMES:
            raise ValueError(f"unknown loss regime {self.name!r}")
        expected = {
            "photo_only": (0.0, 0.0, 0.0),
            "photo_depth": (0.25, 0.0, 0.0),
            "photo_depth_normal": (0.25, 0.05, 0.0),
            "photo_depth_normal_freq": (0.25, 0.05, 0.02),
        }[self.name]
        # the regime fixes which terms are *active*; the magnitude comes from the
        # config, so we only zero the inactive ones here
        if expected[0] == 0.0:
            self.w_depth = 0.0
        if expected[1] == 0.0:
            self.w_normal = 0.0
        if expected[2] == 0.0:
            self.w_view_consistency = 0.0
        elif self.w_view_consistency == 0.0:
            # default on for the frequency-decoupled regime; the config can override
            self.w_view_consistency = 0.02

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def photometric_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    diff = torch.abs(pred - target)
    if mask is None:
        return diff.mean()
    m = mask.to(diff.dtype)
    while m.ndim < diff.ndim:
        m = m.unsqueeze(-1)
    return (diff * m).sum() / torch.clamp(m.sum(), min=1.0)


def depth_loss(
    pred_depth: torch.Tensor, target_depth: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    diff = torch.abs(pred_depth - target_depth)
    if mask is None:
        return diff.mean()
    m = mask.to(diff.dtype)
    return (diff * m).sum() / torch.clamp(m.sum(), min=1.0)


def normal_loss(
    pred_normal: torch.Tensor, target_normal: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    cos = torch.sum(pred_normal * target_normal, dim=-1)
    term = 1.0 - cos
    if mask is None:
        return term.mean()
    m = mask.to(term.dtype)
    return (term * m).sum() / torch.clamp(m.sum(), min=1.0)


def thickness_smoothness_loss(thickness: torch.Tensor) -> torch.Tensor:
    """Penalises a bimodal / collapsing thickness distribution (log-space variance)."""
    log_h = torch.log(torch.clamp(thickness, min=1e-30))
    return log_h.var(unbiased=False)


def appearance_view_consistency_loss(colors_per_view: torch.Tensor) -> torch.Tensor:
    """Variance of a primitive's colour across the views, ``(V, N, 3)``."""
    if colors_per_view.shape[0] < 2:
        return torch.zeros((), dtype=colors_per_view.dtype, device=colors_per_view.device)
    return colors_per_view.var(dim=0, unbiased=False).mean()


def composite_loss(
    cfg: LossConfig,
    *,
    pred_color: torch.Tensor,
    gt_color: torch.Tensor,
    pred_depth: torch.Tensor | None = None,
    gt_depth: torch.Tensor | None = None,
    depth_mask: torch.Tensor | None = None,
    pred_normal: torch.Tensor | None = None,
    gt_normal: torch.Tensor | None = None,
    normal_mask: torch.Tensor | None = None,
    thickness: torch.Tensor | None = None,
    colors_per_view: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Composite loss plus its parts (parts are always reported)."""
    parts: dict[str, float] = {}
    total = cfg.w_photometric * photometric_loss(pred_color, gt_color)
    parts["photometric"] = float(total.detach())
    if cfg.w_depth > 0.0 and pred_depth is not None and gt_depth is not None:
        term = depth_loss(pred_depth, gt_depth, depth_mask)
        total = total + cfg.w_depth * term
        parts["depth"] = float(term.detach())
    else:
        parts["depth"] = 0.0
    if cfg.w_normal > 0.0 and pred_normal is not None and gt_normal is not None:
        term = normal_loss(pred_normal, gt_normal, normal_mask)
        total = total + cfg.w_normal * term
        parts["normal"] = float(term.detach())
    else:
        parts["normal"] = 0.0
    if cfg.w_thickness_smooth > 0.0 and thickness is not None:
        term = thickness_smoothness_loss(thickness)
        total = total + cfg.w_thickness_smooth * term
        parts["thickness_smooth"] = float(term.detach())
    else:
        parts["thickness_smooth"] = 0.0
    if cfg.w_view_consistency > 0.0 and colors_per_view is not None:
        term = appearance_view_consistency_loss(colors_per_view)
        total = total + cfg.w_view_consistency * term
        parts["view_consistency"] = float(term.detach())
    else:
        parts["view_consistency"] = 0.0
    return total, parts


__all__ = [
    "REGIMES", "LossConfig", "photometric_loss", "depth_loss", "normal_loss",
    "thickness_smoothness_loss", "appearance_view_consistency_loss", "composite_loss",
]
