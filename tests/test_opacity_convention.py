"""Regression guard: opacity must enter the volume density exactly once.

The prototype folds opacity into the *peak density*
(``A_peak = -log(1-opacity) / (sqrt(2 pi) * ref_len)``), so
``Gaussian3D.ray_parameters().amplitude`` (and the torch ``st.amp``) already
contain opacity and must NOT be scaled by it again in the oracle.
These tests pin that convention down:

* the fast path's per-primitive alpha equals ``opacity`` on a central ray;
* the oracle's final transmittance equals ``1 - opacity`` for a single Gaussian;
* a zero-opacity Gaussian is invisible in *every* renderer, even when it
  overlaps an opaque neighbour;
* with no interval overlap, the fast-vs-oracle *colour* error stays at quadrature
  level for every opacity (it does not grow with opacity).

The monotone fast-vs-oracle disagreement with opacity that does exist is the
*depth* convention (centroid vs emission first moment), covered separately in
``test_compositing.py`` / the report.
"""

from __future__ import annotations

import numpy as np
import pytest

from eggs_proto.gaussian_math import SQRT2PI
from eggs_proto.oracle_renderer import render_ray_reference
from eggs_proto.render_core import RayBatch, RenderConfig, render_rays
from eggs_proto.scene_gen import make_gaussian, make_surfel
from eggs_proto.types import Ray, Scene

CFG = RenderConfig(gl_nodes=6, ray_chunk=64, dtype="float64")


def _central_ray() -> Ray:
    return Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=20.0, pixel_id=(0, 0))


def test_peak_density_folds_opacity_once():
    """``int sigma dt`` of a central ray must equal ``-log(1-opacity)``."""
    ray = _central_ray()
    for opacity in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
        g = make_gaussian((0, 0, 2.0), 0.15, opacity, (1, 0, 0), 0)
        params = g.ray_parameters(ray)
        expected = 0.0 if opacity == 0.0 else -np.log1p(-opacity)
        assert abs(params.analytic_optical_depth() - expected) < 1e-10
        assert abs(params.alpha() - opacity) < 1e-10
        # amplitude is the peak density, which already carries opacity
        assert abs(params.amplitude - g.peak_density) < 1e-12
        assert abs(g.peak_density * SQRT2PI * g.ref_length - expected) < 1e-10


def test_single_gaussian_transmittance_equals_one_minus_opacity():
    ray = _central_ray()
    for opacity in (0.1, 0.5, 0.9):
        g = make_gaussian((0, 0, 2.0), 0.15, opacity, (1, 0, 0), 0)
        scene = Scene(gaussians_3d=[g], rays=[ray])
        batch = RayBatch.from_rays([ray], CFG)
        oracle = render_rays(scene, batch, "oracle", CFG)
        fast = render_rays(scene, batch, "fast", CFG)
        expected = 1.0 - opacity
        assert abs(float(oracle.transmittance[0]) - expected) < 1e-9
        assert abs(float(fast.transmittance[0]) - expected) < 1e-9
        # colour of an isolated Gaussian: c * (1 - exp(-tau)) = c * opacity
        assert abs(float(oracle.color[0, 0]) - opacity) < 1e-6


def test_zero_opacity_is_invisible_in_every_renderer():
    """A zero-opacity Gaussian must contribute nothing, even next to an opaque one."""
    ray = _central_ray()
    g0 = make_gaussian((0.0, 0.0, 2.0), 0.15, 0.0, (1.0, 0.0, 0.0), 0)
    g1 = make_gaussian((0.0, 0.0, 2.1), 0.15, 0.999999, (0.0, 0.2, 1.0), 1)
    scene = Scene(gaussians_3d=[g0, g1], rays=[ray])
    batch = RayBatch.from_rays([ray], CFG)
    for mode in ("fast", "oracle", "adaptive"):
        out = render_rays(scene, batch, mode, CFG)
        weights = out.weights.numpy()[0]
        assert weights[0] <= 1e-12, f"{mode}: zero-opacity Gaussian has weight {weights[0]}"
        assert float(out.transmittance[0]) < 1e-5
        assert abs(float(out.color[0, 2]) - 1.0) < 1e-3
    reference = render_ray_reference(scene, ray, CFG)
    assert float(reference.transmittance) < 1e-5
    assert abs(float(np.max(np.abs(reference.color - np.array([0.0, 0.2, 1.0]))))) < 2e-5


def test_no_overlap_colour_error_does_not_grow_with_opacity():
    """Zero-overlap colour error must stay at quadrature level for any opacity.

    If the oracle lost the opacity factor, the error would grow monotonically
    with opacity; here it must stay below the Phase-0 tolerance for every value.
    """
    ray = _central_ray()
    gap = 20.0 * 0.12
    for opacity in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
        g1 = make_gaussian((0.0, 0.0, 1.5), 0.12, opacity, (1.0, 0.1, 0.0), 0)
        g2 = make_gaussian((0.0, 0.0, 1.5 + gap), 0.12, opacity, (0.0, 0.2, 1.0), 1)
        scene = Scene(gaussians_3d=[g1, g2], rays=[ray])
        batch = RayBatch.from_rays([ray], CFG)
        fast = render_rays(scene, batch, "fast", CFG)
        oracle = render_rays(scene, batch, "oracle", CFG)
        colour_err = float(np.max(np.abs(fast.color.numpy() - oracle.color.numpy())))
        t_err = abs(float(fast.transmittance[0]) - float(oracle.transmittance[0]))
        assert colour_err < 1e-5, f"opacity={opacity}: colour error {colour_err}"
        assert t_err < 1e-12, f"opacity={opacity}: transmittance error {t_err}"


def test_zero_opacity_volume_does_not_attenuate_surfel():
    """Surface + zero-opacity volume must match the analytic surfel-only result."""
    surf = make_surfel((0, 0, 1.4), (0, 0, 1.0), 0.4, 0.4, 0.6, (0.2, 0.9, 0.3), 0)
    g = make_gaussian((0, 0, 2.0), 0.15, 0.0, (1, 0, 0), 1)
    ray = _central_ray()
    scene = Scene(gaussians_3d=[g], surfels_2d=[surf], rays=[ray])
    batch = RayBatch.from_rays([ray], CFG)
    expected_colour = 0.6 * np.array([0.2, 0.9, 0.3])
    expected_trans = 0.4
    for mode in ("fast", "oracle", "adaptive"):
        out = render_rays(scene, batch, mode, CFG)
        assert np.allclose(out.color.numpy()[0], expected_colour, atol=1e-12), mode
        assert abs(float(out.transmittance[0]) - expected_trans) < 1e-12, mode
