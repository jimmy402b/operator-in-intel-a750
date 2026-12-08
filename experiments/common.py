"""Shared helpers for the experiment scripts."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eggs_proto.io_utils import (  # noqa: E402
    CONFIGS,
    FIGURES,
    LOGS,
    RAW,
    TABLES,
    RunContext,
    env_info,
    get_rng,
    load_config,
    save_json,
    set_seed,
    write_table,
)
from eggs_proto.render_core import RayBatch, RenderConfig, RenderOutput, render_rays  # noqa: E402
from eggs_proto.types import Scene  # noqa: E402

RENDERERS = ("fast", "oracle", "adaptive")


def build_render_config(cfg: dict[str, Any]) -> RenderConfig:
    """Build a RenderConfig from a YAML sub-dictionary."""
    render = dict(cfg.get("render", {}))
    known = RenderConfig.__dataclass_fields__.keys()
    kwargs = {k: v for k, v in render.items() if k in known}
    if "panel_sigmas" in kwargs:
        kwargs["panel_sigmas"] = tuple(float(v) for v in kwargs["panel_sigmas"])
    return RenderConfig(**kwargs)


def render_one(scene: Scene, cfg: RenderConfig) -> dict[str, RenderOutput]:
    batch = RayBatch.from_rays(scene.rays, cfg)
    return {mode: render_rays(scene, batch, mode, cfg) for mode in RENDERERS}


def _arr(tensor, index: int) -> np.ndarray:
    return tensor[index].detach().cpu().numpy()


def array_error(a: RenderOutput, b: RenderOutput, index: int = 0) -> dict[str, float]:
    color_a = _arr(a.color, index)
    color_b = _arr(b.color, index)
    return {
        "color_l2": float(np.linalg.norm(color_a - color_b)),
        "color_l1": float(np.mean(np.abs(color_a - color_b))),
        "transmittance": float(abs(float(a.transmittance[index]) - float(b.transmittance[index]))),
        "depth": float(abs(float(a.depth[index]) - float(b.depth[index]))),
    }


def save_figure(figure: plt.Figure, name: str, subdir: str | None = None) -> Path:
    path = FIGURES
    if subdir:
        path = path / subdir
    path.mkdir(parents=True, exist_ok=True)
    out = path / name
    figure.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return out
