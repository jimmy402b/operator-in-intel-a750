"""Phase 0 numerical tests: closed-form 1D Gaussian integrals."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from eggs_proto.gaussian_math import (
    depth_moment,
    gaussian_1d_parameters,
    overlap_integral_1d,
    pintegral_density,
    pintegral_density_full,
)
from eggs_proto.scene_gen import make_gaussian
from eggs_proto.types import Gaussian3D, Ray


def test_analytic_integral_matches_numerical():
    rng = np.random.default_rng(0)
    for _ in range(25):
        amp = float(rng.uniform(0.1, 5.0))
        mu = float(rng.uniform(-2, 2))
        beta = float(rng.uniform(0.03, 0.7))
        lo = mu + float(rng.uniform(-8, -0.5)) * beta
        hi = mu + float(rng.uniform(0.5, 8)) * beta
        analytic = pintegral_density(amp, mu, beta, lo, hi)
        numeric = quad(
            lambda t: amp * np.exp(-((t - mu) ** 2) / (2 * beta**2)),
            lo, hi, epsabs=1e-14, epsrel=1e-13, limit=200,
        )[0]
        assert abs(analytic - numeric) < 1e-6


def test_full_line_integral():
    amp, mu, beta = 2.0, 0.5, 0.2
    assert abs(pintegral_density_full(amp, mu, beta) - amp * np.sqrt(2 * np.pi) * beta) < 1e-12


def test_depth_moment_matches_numerical():
    rng = np.random.default_rng(1)
    for _ in range(10):
        amp = float(rng.uniform(0.2, 3.0))
        mu = float(rng.uniform(-1, 1))
        beta = float(rng.uniform(0.05, 0.4))
        lo, hi = mu - 5 * beta, mu + 5 * beta
        analytic = depth_moment(amp, mu, beta, lo, hi)
        numeric = quad(
            lambda t: t * amp * np.exp(-((t - mu) ** 2) / (2 * beta**2)),
            lo, hi, epsabs=1e-14, epsrel=1e-13, limit=200,
        )[0]
        assert abs(analytic - numeric) < 1e-6


def test_overlap_integral_matches_numerical():
    rng = np.random.default_rng(2)
    for _ in range(10):
        a1, a2 = float(rng.uniform(0.2, 2.0)), float(rng.uniform(0.2, 2.0))
        m1, m2 = float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1))
        b1, b2 = float(rng.uniform(0.05, 0.4)), float(rng.uniform(0.05, 0.4))
        analytic = overlap_integral_1d(a1, m1, b1, a2, m2, b2)
        numeric = quad(
            lambda t: a1 * np.exp(-((t - m1) ** 2) / (2 * b1**2))
            * a2 * np.exp(-((t - m2) ** 2) / (2 * b2**2)),
            -30, 30, epsabs=1e-15, epsrel=1e-13, limit=400,
        )[0]
        assert abs(analytic - numeric) <= 1e-6 * max(numeric, 1e-12)


def test_ray_projection_equals_3d_density():
    """The 1D projection must reproduce the 3D density on the ray."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        mean = rng.uniform(-0.5, 0.5, 3)
        scale = rng.uniform(0.1, 0.5, 3)
        g = make_gaussian(mean, scale, 0.6, (0.2, 0.4, 0.8), 0)
        origin = rng.uniform(-0.5, 0.5, 3)
        direction = rng.uniform(-0.5, 0.5, 3) + np.array([0.0, 0.0, 1.0])
        ray = Ray(origin=origin, direction=direction, near=0.01, far=50.0)
        params = g.ray_parameters(ray)
        for t in np.linspace(params.mean_t - 2 * params.std_t, params.mean_t + 2 * params.std_t, 4):
            expected = g.density_at(ray.point(t))
            actual = params.amplitude * np.exp(-((t - params.mean_t) ** 2) / (2 * params.std_t**2))
            assert abs(expected - actual) < 1e-9


def test_gaussian_validation():
    with pytest.raises(ValueError):
        make_gaussian((0, 0, 0), -0.1, 0.5, (1, 0, 0), 0)
    with pytest.raises(ValueError):
        Gaussian3D(
            mean=np.zeros(3),
            covariance=np.array([[1.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            opacity=0.5,
            color=np.array([1, 0, 0]),
            primitive_id=0,
        )
    with pytest.raises(ValueError):
        make_gaussian((0, 0, 0), 0.1, 1.5, (1, 0, 0), 0)


def test_opacity_is_central_alpha():
    g = make_gaussian((0, 0, 2.0), 0.2, 0.7, (1, 0, 0), 0)
    ray = Ray(origin=np.zeros(3), direction=np.array([0, 0, 1.0]), near=0.05, far=10.0)
    params = g.ray_parameters(ray)
    assert abs(params.alpha() - 0.7) < 1e-10
