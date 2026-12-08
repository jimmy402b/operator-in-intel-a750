"""Phase 0 numerical tests: surfel ray/plane intersection."""

from __future__ import annotations

import numpy as np
import pytest

from eggs_proto.intersections import gaussian_footprint, ray_plane_t, surface_event_alpha
from eggs_proto.scene_gen import make_surfel
from eggs_proto.types import Ray, Surfel2D


def _surfel() -> Surfel2D:
    return make_surfel(
        center=(0.0, 0.0, 2.0),
        normal=(0.0, 0.0, 1.0),
        scale_u=0.5,
        scale_v=0.5,
        opacity=0.7,
        color=(0.9, 0.2, 0.1),
        primitive_id=0,
    )


def test_orthogonal_incidence():
    surfel = _surfel()
    ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.01, far=10.0)
    hit = surfel.intersect_ray(ray)
    assert hit is not None
    assert abs(hit.t - 2.0) < 1e-12
    assert abs(hit.u_coord) < 1e-12 and abs(hit.v_coord) < 1e-12
    assert abs(hit.footprint - 1.0) < 1e-12
    assert abs(hit.alpha - surfel.opacity) < 1e-12
    assert abs(hit.cos_angle - 1.0) < 1e-12


def test_oblique_incidence_through_centre():
    surfel = _surfel()
    theta = np.deg2rad(35.0)
    direction = np.array([np.sin(theta), 0.0, np.cos(theta)])
    origin = surfel.center - 2.0 * direction
    ray = Ray(origin=origin, direction=direction, near=0.01, far=10.0)
    hit = surfel.intersect_ray(ray)
    expected_t = float((surfel.center - origin) @ surfel.normal) / float(surfel.normal @ direction)
    assert abs(hit.t - expected_t) < 1e-12
    assert abs(hit.u_coord) < 1e-10 and abs(hit.v_coord) < 1e-10
    assert abs(hit.alpha - surfel.opacity) < 1e-10
    assert abs(hit.cos_angle - abs(np.cos(theta))) < 1e-12


def test_footprint_falloff():
    surfel = _surfel()
    du, dv = 0.5 * surfel.scale_u, 0.0
    footprint = gaussian_footprint(du, dv, surfel.scale_u, surfel.scale_v)
    assert abs(footprint - np.exp(-0.125)) < 1e-12
    alpha = surface_event_alpha(surfel.opacity, footprint)
    assert 0.0 <= alpha <= 1.0
    alpha_grazing = surface_event_alpha(surfel.opacity, footprint, cos_angle=0.5, grazing_power=1.0)
    assert abs(alpha_grazing - alpha * 0.5) < 1e-12


def test_parallel_and_behind():
    surfel = _surfel()
    parallel = Ray(origin=np.zeros(3), direction=np.array([1.0, 0.0, 0.0]), near=0.01, far=10.0)
    assert surfel.intersect_ray(parallel) is None
    behind = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, -1.0]), near=0.01, far=10.0)
    assert surfel.intersect_ray(behind) is None


def test_outside_ray_range():
    surfel = _surfel()
    ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=3.0, far=10.0)
    assert surfel.intersect_ray(ray) is None
    assert ray_plane_t(ray, surfel.center, surfel.normal) is None


def test_finite_thickness_interval():
    surfel = _surfel()
    ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.01, far=10.0)
    interval = surfel.finite_thickness_interval(ray, thickness=0.2)
    assert interval is not None
    assert abs(interval[0] - 1.9) < 1e-12
    assert abs(interval[1] - 2.1) < 1e-12


def test_surfel_validation():
    with pytest.raises(ValueError):
        make_surfel((0, 0, 1), (0, 0, 0), 0.5, 0.5, 0.5, (1, 0, 0), 0)
    with pytest.raises(ValueError):
        make_surfel((0, 0, 1), (0, 0, 1), -0.5, 0.5, 0.5, (1, 0, 0), 0)
    with pytest.raises(ValueError):
        make_surfel((0, 0, 1), (0, 0, 1), 0.5, 0.5, 1.2, (1, 0, 0), 0)
