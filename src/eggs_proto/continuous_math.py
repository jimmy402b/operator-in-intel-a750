"""Closed-form math for the continuous surface-volume Gaussian family (v0.4).

Model
-----
A primitive carries a centre ``mu``, an orthonormal frame ``(u, v, n)``, two
in-plane scales ``(s_u, s_v)``, a thickness ``h > 0``, an *integrated opacity*
``Omega`` and a constant colour ``c``.  Its 3D optical density is

    rho_h(x) = tau * k_t(u, v) * k_n(s / h) / h
    k_t      = exp(-0.5 ((u/s_u)^2 + (v/s_v)^2)) / (2 pi s_u s_v)
    k_n      = exp(-0.5 z^2) / sqrt(2 pi)
    tau      = Omega * 2 pi s_u s_v          (integrated density)

so that ``1/h`` keeps the normal-direction mass constant when ``h`` changes.

Ray integral
------------
With ``x(t) = o + t d``, ``|d| = 1`` and the ray-plane terms

    a_u = u . (o - mu)      b_u = u . d
    a_v = v . (o - mu)      b_v = v . d
    a_n = n . (o - mu)      b_n = n . d       ( = cos(angle between d and n) )

the exponent is a quadratic form in ``t``::

    A(t) = q2 t^2 + 2 q1 t + q0
    q2 = b_u^2/s_u^2 + b_v^2/s_v^2 + b_n^2/h^2
    q1 = a_u b_u/s_u^2 + a_v b_v/s_v^2 + a_n b_n/h^2
    q0 = a_u^2/s_u^2 + a_v^2/s_v^2 + a_n^2/h^2

and ``rho(t) = amp * exp(-(t - mu_t)^2 / (2 beta^2))`` with

    mu_t = -q1/q2,   beta = 1/sqrt(q2),   mu_t is also the ray-plane hit ``t*``
    amp  = tau/((2 pi)^{3/2} s_u s_v h) * exp(-q_min/2)

The full-line optical depth is therefore::

    int rho dt = Omega * (beta / h) * exp(-q_min/2)
               = Omega * exp(-q_min / 2) / |b_n|          (h -> 0 limit)

Both closed forms are implemented here.  ``q_min`` is evaluated *directly*
from the coordinates at ``t*`` (not as ``q0 - q1^2/q2``) because the
subtraction loses all significant digits once ``h`` is small: the two terms
are ``O(1/h^2)`` while their difference is ``O(1)``.

Conventions
-----------
* ``Omega`` is dimensionless: it is the optical depth of a central ray that
  hits the primitive at normal incidence in the ``h -> 0`` limit, and of a
  central ray through an *isotropic* primitive (``h = s_u = s_v``).
* ``alpha = 1 - exp(-int rho dt)`` (no separate peak-density normalisation:
  the whole ray integral is analytic, so ``1/h`` never appears as a raw
  amplitude that could overflow).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.special import erf

from .gaussian_math import SQRT2PI

TWO_PI = 2.0 * np.pi
_THREE_HALVES_PI = (2.0 * np.pi) ** 1.5
SQRT_PI_OVER_2 = float(np.sqrt(np.pi / 2.0))
BIG = 1e300


# --------------------------------------------------------------------------- #
# ray-plane terms
# --------------------------------------------------------------------------- #
def ray_plane_terms(
    center: np.ndarray,
    tangent_u: np.ndarray,
    tangent_v: np.ndarray,
    normal: np.ndarray,
    origin: np.ndarray,
    direction: np.ndarray,
) -> dict[str, float]:
    """Return ``a_u, b_u, a_v, b_v, a_n, b_n`` for one primitive/ray pair."""
    m = np.asarray(origin, dtype=np.float64).reshape(3) - np.asarray(center, dtype=np.float64).reshape(3)
    d = np.asarray(direction, dtype=np.float64).reshape(3)
    u = np.asarray(tangent_u, dtype=np.float64).reshape(3)
    v = np.asarray(tangent_v, dtype=np.float64).reshape(3)
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    return {
        "a_u": float(m @ u),
        "b_u": float(d @ u),
        "a_v": float(m @ v),
        "b_v": float(d @ v),
        "a_n": float(m @ n),
        "b_n": float(d @ n),
    }


def quadratic_coefficients(
    terms: dict[str, float], scale_u: float, scale_v: float, thickness: float
) -> tuple[float, float, float]:
    """``(q2, q1, q0)`` of ``A(t) = q2 t^2 + 2 q1 t + q0``."""
    su2 = float(scale_u) ** 2
    sv2 = float(scale_v) ** 2
    h2 = float(thickness) ** 2
    q2 = terms["b_u"] ** 2 / su2 + terms["b_v"] ** 2 / sv2 + terms["b_n"] ** 2 / h2
    q1 = (
        terms["a_u"] * terms["b_u"] / su2
        + terms["a_v"] * terms["b_v"] / sv2
        + terms["a_n"] * terms["b_n"] / h2
    )
    q0 = terms["a_u"] ** 2 / su2 + terms["a_v"] ** 2 / sv2 + terms["a_n"] ** 2 / h2
    return float(q2), float(q1), float(q0)


# --------------------------------------------------------------------------- #
# per-primitive ray parameterisation
# --------------------------------------------------------------------------- #
@dataclass
class ContinuousRayTerms:
    """Everything a renderer needs about one (continuous primitive, ray) pair."""

    mu_t: float
    beta: float
    q_min: float
    amplitude: float
    footprint: float
    cos_angle: float
    integrated_density: float
    scale_u: float
    scale_v: float
    thickness: float
    interval_near: float
    interval_far: float
    center_depth: float

    # ---- integrals ----------------------------------------------------
    def integral_density(self, lo: float, hi: float) -> float:
        """``int_lo^hi rho(t) dt`` (analytic, truncated)."""
        lo, hi = float(lo), float(hi)
        if hi <= lo:
            return 0.0
        z_lo = (lo - self.mu_t) / (np.sqrt(2.0) * self.beta)
        z_hi = (hi - self.mu_t) / (np.sqrt(2.0) * self.beta)
        return float(self.amplitude * SQRT_PI_OVER_2 * self.beta * (erf(z_hi) - erf(z_lo)))

    def optical_depth(self, lo: float = -np.inf, hi: float = np.inf) -> float:
        if not np.isfinite(lo) or not np.isfinite(hi):
            if lo == -np.inf and hi == np.inf:
                return float(self.amplitude * SQRT2PI * self.beta)
        return self.integral_density(lo, hi)

    def alpha(self, lo: float = -np.inf, hi: float = np.inf) -> float:
        depth = self.optical_depth(lo, hi)
        return 0.0 if depth <= 0.0 else float(-np.expm1(-depth))

    def density(self, t: float) -> float:
        return float(self.amplitude * np.exp(-((float(t) - self.mu_t) ** 2) / (2.0 * self.beta**2)))


def _stable_qmin(
    terms: dict[str, float],
    mu_t: float,
    scale_u: float,
    scale_v: float,
    thickness: float,
) -> tuple[float, float]:
    """``q_min`` and the 2D footprint, evaluated directly at ``t* = mu_t``."""
    u_m = terms["a_u"] + terms["b_u"] * mu_t
    v_m = terms["a_v"] + terms["b_v"] * mu_t
    s_m = terms["a_n"] + terms["b_n"] * mu_t
    q_min = (u_m / scale_u) ** 2 + (v_m / scale_v) ** 2 + (s_m / thickness) ** 2
    q_min = max(float(q_min), 0.0)
    return q_min, float(np.exp(-0.5 * q_min))


def ray_terms(
    terms: dict[str, float],
    scale_u: float,
    scale_v: float,
    thickness: float,
    integrated_density: float,
    k_sigma: float = 6.0,
) -> ContinuousRayTerms:
    """Closed-form 1D parameterisation of ``rho_h`` along one ray."""
    q2, q1, _q0 = quadratic_coefficients(terms, scale_u, scale_v, thickness)
    if not np.isfinite(q2) or q2 <= 0.0:
        raise ValueError("degenerate ray/primitive configuration: q2 must be > 0")
    mu_t = -q1 / q2
    beta = 1.0 / np.sqrt(q2)
    q_min, footprint = _stable_qmin(terms, mu_t, scale_u, scale_v, thickness)
    amplitude = float(
        integrated_density * np.exp(-0.5 * q_min) / (_THREE_HALVES_PI * scale_u * scale_v * thickness)
    )
    cos_angle = abs(float(terms["b_n"]))
    k = float(k_sigma) * beta
    return ContinuousRayTerms(
        mu_t=float(mu_t),
        beta=float(beta),
        q_min=q_min,
        amplitude=amplitude,
        footprint=footprint,
        cos_angle=cos_angle,
        integrated_density=float(integrated_density),
        scale_u=float(scale_u),
        scale_v=float(scale_v),
        thickness=float(thickness),
        interval_near=float(mu_t - k),
        interval_far=float(mu_t + k),
        center_depth=float(mu_t),
    )


# --------------------------------------------------------------------------- #
# surface limit and volume limit (independent closed forms)
# --------------------------------------------------------------------------- #
def surface_limit_alpha(omega: float, footprint: float, cos_angle: float) -> float:
    """``h -> 0`` optical depth ``Omega * footprint / |cos|`` (thin slab)."""
    if cos_angle <= 1e-12:
        return 1.0
    depth = float(omega) * float(footprint) / float(cos_angle)
    return 0.0 if depth <= 0.0 else float(-np.expm1(-depth))


def surface_limit_optical_depth(omega: float, footprint: float, cos_angle: float) -> float:
    if cos_angle <= 1e-12:
        return np.inf
    return float(omega) * float(footprint) / float(cos_angle)


def volume_limit_optical_depth(omega: float, beta: float, thickness: float, footprint: float) -> float:
    """Optical depth of a *central* ray (``footprint = 1``) of the same family."""
    return float(omega) * float(beta) / float(thickness) * float(footprint)


def integrated_density_from_omega(omega: float, scale_u: float, scale_v: float) -> float:
    return float(omega) * TWO_PI * float(scale_u) * float(scale_v)


def omega_from_integrated_density(tau: float, scale_u: float, scale_v: float) -> float:
    return float(tau) / (TWO_PI * float(scale_u) * float(scale_v))


def omega_from_opacity(opacity: float) -> float:
    """Central-ray opacity -> integrated opacity (``Omega = -log(1 - opacity)``)."""
    op = float(opacity)
    if not 0.0 <= op < 1.0:
        raise ValueError("opacity must be in [0, 1)")
    return float(-np.log1p(-op))


def opacity_from_omega(omega: float) -> float:
    return float(1.0 - np.exp(-float(omega)))


# --------------------------------------------------------------------------- #
# independent reference integrals (SciPy adaptive quadrature)
# --------------------------------------------------------------------------- #
def density_reference(
    center: np.ndarray,
    tangent_u: np.ndarray,
    tangent_v: np.ndarray,
    normal: np.ndarray,
    scale_u: float,
    scale_v: float,
    thickness: float,
    integrated_density: float,
    point: np.ndarray,
) -> float:
    """``rho_h(x)`` written in the *documented* form (no quadratic-form shortcut)."""
    m = np.asarray(point, dtype=np.float64).reshape(3) - np.asarray(center, dtype=np.float64).reshape(3)
    u = float(m @ np.asarray(tangent_u, dtype=np.float64).reshape(3))
    v = float(m @ np.asarray(tangent_v, dtype=np.float64).reshape(3))
    s = float(m @ np.asarray(normal, dtype=np.float64).reshape(3))
    kt = np.exp(-0.5 * ((u / scale_u) ** 2 + (v / scale_v) ** 2)) / (TWO_PI * scale_u * scale_v)
    kn = np.exp(-0.5 * (s / thickness) ** 2) / (np.sqrt(TWO_PI) * thickness)
    return float(integrated_density * kt * kn)


def optical_depth_reference(
    center: np.ndarray,
    tangent_u: np.ndarray,
    tangent_v: np.ndarray,
    normal: np.ndarray,
    scale_u: float,
    scale_v: float,
    thickness: float,
    integrated_density: float,
    origin: np.ndarray,
    direction: np.ndarray,
    lo: float = -np.inf,
    hi: float = np.inf,
    epsabs: float = 1e-12,
    epsrel: float = 1e-12,
) -> float:
    """Adaptive-quadrature reference of ``int rho_h dt`` (independent of the closed form)."""
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    d = np.asarray(direction, dtype=np.float64).reshape(3)

    def f(t: float) -> float:
        return density_reference(
            center, tangent_u, tangent_v, normal, scale_u, scale_v, thickness,
            integrated_density, o + t * d,
        )

    if np.isfinite(lo) and np.isfinite(hi):
        value, _err = quad(f, float(lo), float(hi), epsabs=epsabs, epsrel=epsrel, limit=400)
        return float(value)
    # full line: integrate over a +-k sigma window; the tails are analytic-negligible
    q2, q1, q0 = quadratic_coefficients(
        ray_plane_terms(np.asarray(center), np.asarray(tangent_u), np.asarray(tangent_v),
                        np.asarray(normal), o, d),
        scale_u, scale_v, thickness,
    )
    mu = -q1 / q2
    beta = 1.0 / np.sqrt(q2)
    k = 12.0 * beta
    a = float(lo) if np.isfinite(lo) else mu - k
    b = float(hi) if np.isfinite(hi) else mu + k
    value, _err = quad(f, a, b, epsabs=epsabs, epsrel=epsrel, limit=400)
    return float(value)


def volume_oracle_optical_depth(
    center: np.ndarray,
    covariance: np.ndarray,
    peak_density: float,
    origin: np.ndarray,
    direction: np.ndarray,
) -> float:
    """Independent anisotropic 3D-Gaussian line integral (v0.1 oracle convention)."""
    sinv = np.linalg.inv(np.asarray(covariance, dtype=np.float64))
    m = np.asarray(origin, dtype=np.float64).reshape(3) - np.asarray(center, dtype=np.float64).reshape(3)
    d = np.asarray(direction, dtype=np.float64).reshape(3)
    a = float(d @ sinv @ d)
    b = float(d @ sinv @ m)
    c = float(m @ sinv @ m)
    q_min = c - b * b / a
    beta = 1.0 / np.sqrt(a)
    return float(peak_density * np.exp(-0.5 * max(q_min, 0.0)) * SQRT2PI * beta)


# --------------------------------------------------------------------------- #
# continuous-scene helpers
# --------------------------------------------------------------------------- #
def continuous_scene_optical_depths(
    primitives, origin: np.ndarray, direction: np.ndarray, k_sigma: float = 12.0
) -> np.ndarray:
    """Full-line optical depth of every primitive along one ray (analytic)."""
    out = []
    for prim in primitives:
        terms = ray_plane_terms(
            prim.center, prim.tangent_u, prim.tangent_v, prim.normal, origin, direction
        )
        rt = ray_terms(terms, prim.scale_u, prim.scale_v, prim.thickness,
                       prim.integrated_density, k_sigma=k_sigma)
        out.append(rt.optical_depth())
    return np.asarray(out, dtype=np.float64)


def closest_approach_distance(
    center: np.ndarray, origin: np.ndarray, direction: np.ndarray
) -> tuple[float, float]:
    """``(t_star, distance)`` of the point on the ray closest to ``center``."""
    m = np.asarray(center, dtype=np.float64).reshape(3) - np.asarray(origin, dtype=np.float64).reshape(3)
    d = np.asarray(direction, dtype=np.float64).reshape(3)
    t = float(m @ d)
    p = m - t * d
    return t, float(np.linalg.norm(p))
