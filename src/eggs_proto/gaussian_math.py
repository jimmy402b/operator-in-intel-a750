"""Closed-form 1D Gaussian math used by every renderer.

All functions here are pure NumPy / float64.  The PyTorch mirror of the same
math lives in ``render_core.py``; the two are cross-checked by the unit tests
(``tests/test_gaussian_integral.py``).

Convention
----------
A 3D Gaussian with covariance ``S`` and peak density ``A_peak`` gives, along a
unit ray ``x(t) = o + t d``, a 1D density

    sigma(t) = A * exp(-(t - mu_t)^2 / (2 beta^2))

with

    a = d^T S^-1 d,   b = d^T S^-1 (o - mu),   c = (o - mu)^T S^-1 (o - mu)
    mu_t = -b / a,    beta = 1 / sqrt(a),      q_min = c - b^2 / a
    A    = A_peak * exp(-q_min / 2)

``A`` already contains the ray's perpendicular offset attenuation, so ``A``
(not ``A_peak``) is the amplitude reported in ``RayGaussianParameters``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf

SQRT2 = float(np.sqrt(2.0))
SQRT2PI = float(np.sqrt(2.0 * np.pi))
SQRT_PI_2 = float(np.sqrt(np.pi / 2.0))


# --------------------------------------------------------------------------- #
# projection of a 3D Gaussian onto a ray
# --------------------------------------------------------------------------- #
def ray_quadratic_form(
    sinv: np.ndarray, origin: np.ndarray, mean: np.ndarray, direction: np.ndarray
) -> tuple[float, float, float]:
    """Return ``(a, b, c)`` of ``q(t) = a t^2 + 2 b t + c``."""
    m = np.asarray(origin, dtype=np.float64) - np.asarray(mean, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    a = float(d @ sinv @ d)
    b = float(d @ sinv @ m)
    c = float(m @ sinv @ m)
    return a, b, c


def gaussian_1d_parameters(
    sinv: np.ndarray,
    origin: np.ndarray,
    mean: np.ndarray,
    direction: np.ndarray,
    peak_density: float,
) -> tuple[float, float, float, float]:
    """Return ``(amplitude, mean_t, std_t, q_min)`` for one Gaussian/ray pair."""
    a, b, c = ray_quadratic_form(sinv, origin, mean, direction)
    if not np.isfinite(a) or a <= 0.0:
        raise ValueError("degenerate ray/Gaussian configuration: a must be > 0")
    mu_t = -b / a
    q_min = c - b * b / a
    beta = 1.0 / np.sqrt(a)
    amplitude = float(peak_density) * float(np.exp(-0.5 * max(q_min, 0.0)))
    return amplitude, float(mu_t), float(beta), float(q_min)


# --------------------------------------------------------------------------- #
# analytic integrals along the ray
# --------------------------------------------------------------------------- #
def pintegral_density(amp: float, mu: float, beta: float, lo: float, hi: float) -> float:
    """``int_lo^hi A exp(-(t-mu)^2/(2 beta^2)) dt``."""
    if hi <= lo or amp == 0.0:
        return 0.0
    z_lo = (lo - mu) / (SQRT2 * beta)
    z_hi = (hi - mu) / (SQRT2 * beta)
    return float(amp * SQRT_PI_2 * beta * (erf(z_hi) - erf(z_lo)))


def pintegral_density_full(amp: float, mu: float, beta: float) -> float:
    """``int_{-inf}^{inf}`` version of :func:`pintegral_density`."""
    return float(amp * SQRT2PI * beta)


def optical_depth_full(amp: float, mu: float, beta: float) -> float:
    return pintegral_density_full(amp, mu, beta)


def alpha_from_optical_depth(depth: float) -> float:
    """Per-primitive alpha ``1 - exp(-depth)`` (numerically safe)."""
    depth = float(depth)
    if depth <= 1e-12:
        return 0.0
    return float(-np.expm1(-depth))


def transmittance_from_optical_depth(depth: float) -> float:
    return float(np.exp(-float(depth)))


def depth_moment(amp: float, mu: float, beta: float, lo: float, hi: float) -> float:
    """``int_lo^hi t * A exp(-(t-mu)^2/(2 beta^2)) dt`` (analytic)."""
    if hi <= lo or amp == 0.0:
        return 0.0
    z_lo = (lo - mu) / (SQRT2 * beta)
    z_hi = (hi - mu) / (SQRT2 * beta)
    erf_term = SQRT_PI_2 * beta * (erf(z_hi) - erf(z_lo))
    edge_term = beta * beta * (
        np.exp(-0.5 * z_lo**2) - np.exp(-0.5 * z_hi**2)
    )
    return float(amp * (mu * erf_term + edge_term))


def depth_moment_full(amp: float, mu: float, beta: float) -> float:
    """Expected depth ``mu`` of the whole-line density mass."""
    return float(amp * SQRT2PI * beta * mu)


def overlap_integral_1d(
    amp_i: float,
    mu_i: float,
    beta_i: float,
    amp_j: float,
    mu_j: float,
    beta_j: float,
) -> float:
    """``o_ij = int sigma_i(t) sigma_j(t) dt`` (Gaussian product, analytic)."""
    if amp_i == 0.0 or amp_j == 0.0:
        return 0.0
    var_sum = beta_i**2 + beta_j**2
    mu_diff = mu_i - mu_j
    coeff = amp_i * amp_j * SQRT2PI * (beta_i * beta_j / np.sqrt(var_sum))
    return float(coeff * np.exp(-(mu_diff**2) / (2.0 * var_sum)))


# --------------------------------------------------------------------------- #
# quadrature helpers
# --------------------------------------------------------------------------- #
def gauss_legendre(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes/weights on ``[-1, 1]`` (float64)."""
    nodes, weights = np.polynomial.legendre.leggauss(int(n_nodes))
    return nodes.astype(np.float64), weights.astype(np.float64)


def quadrature_nodes(lo: float, hi: float, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Map Gauss-Legendre nodes/weights from ``[-1,1]`` onto ``[lo, hi]``."""
    nodes, weights = gauss_legendre(n_nodes)
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    return mid + half * nodes, half * weights


# --------------------------------------------------------------------------- #
# covariance helpers
# --------------------------------------------------------------------------- #
def is_symmetric(matrix: np.ndarray, tol: float = 1e-10) -> bool:
    return bool(np.allclose(matrix, matrix.T, atol=tol))


def is_positive_definite(matrix: np.ndarray) -> bool:
    try:
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        return False


def safe_inverse(matrix: np.ndarray) -> np.ndarray:
    return np.linalg.inv(matrix)


def covariance_from_scale_rotation(
    scale: tuple[float, float, float] | np.ndarray,
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    """``S = R diag(scale^2) R^T``."""
    s = np.asarray(scale, dtype=np.float64).reshape(-1)
    if s.shape != (3,) or np.any(s <= 0.0):
        raise ValueError("scale must be three positive numbers")
    if rotation is None:
        rotation = np.eye(3)
    rot = np.asarray(rotation, dtype=np.float64)
    if rot.shape != (3, 3):
        raise ValueError("rotation must be 3x3")
    return rot @ np.diag(s**2) @ rot.T


def rotation_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64).reshape(-1)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        raise ValueError("axis must be non-zero")
    k = axis / norm
    kx, ky, kz = k
    c, s = np.cos(angle), np.sin(angle)
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)
