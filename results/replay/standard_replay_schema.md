# Continuous surface-volume replay dump (schema 0.4.0)

One ``.npz`` file per scene / camera frame.  Every array is C-contiguous and
``float64`` unless noted.

| key | shape | meaning |
|---|---|---|
| ``center`` | (N, 3) | primitive centre in world coordinates (metres) |
| ``tangent_u`` | (N, 3) | first in-plane axis (unit, orthogonal to ``normal``) |
| ``tangent_v`` | (N, 3) | second in-plane axis (unit, ``u x v = n``) |
| ``normal`` | (N, 3) | thickness axis (unit) |
| ``scale_u`` | (N,) | tangent Gaussian sigma along ``u`` (metres) |
| ``scale_v`` | (N,) | tangent Gaussian sigma along ``v`` (metres) |
| ``thickness`` | (N,) | continuous thickness ``h`` along ``normal`` (metres, > 0) |
| ``integrated_density`` | (N,) | ``Omega * 2 pi s_u s_v`` (dimensionless) |
| ``omega`` | (N,) | optional: ``integrated_density / (2 pi s_u s_v)`` |
| ``color`` | (N, 3) | constant RGB in [0, 1] |
| ``primitive_id`` | (N,) int64 | stable id (may be sparse) |
| ``rays_origin`` | (R, 3) | optional camera rays |
| ``rays_direction`` | (R, 3) | unit directions |
| ``rays_near`` / ``rays_far`` | (R,) | ray clipping range |
| ``rays_pixel_id`` | (R, 2) int64 | row / column index for image reshaping |
| ``source`` / ``created`` / ``schema_version`` / ``notes`` | scalar str | provenance |

Conventions
-----------
* ``h -> 0`` is the surface limit; the prototype never stores ``h = 0``.
* Optical depth along a ray is ``Omega * (beta/h) * exp(-q_min/2)``; for a central
  ray at normal incidence this equals ``Omega``.
* No type bit is stored: the surface/volume distinction is *only* ``thickness``
  relative to ``scale_u``/``scale_v``.

## Required arrays

* ``center`` : (N, 3) float64
* ``tangent_u`` : (N, 3) float64
* ``tangent_v`` : (N, 3) float64
* ``normal`` : (N, 3) float64
* ``scale_u`` : (N,) float64
* ``scale_v`` : (N,) float64
* ``thickness`` : (N,) float64
* ``integrated_density`` : (N,) float64
* ``color`` : (N, 3) float64
* ``primitive_id`` : (N,) int64

## Optional arrays

* ``omega`` : (N,) float64  integrated opacity  = tau / (2 pi s_u s_v)
* ``rays_origin`` : (R, 3) float64
* ``rays_direction`` : (R, 3) float64
* ``rays_near`` : (R,) float64
* ``rays_far`` : (R,) float64
* ``rays_pixel_id`` : (R, 2) int64
* ``source`` : scalar string (dataset / scene name)
* ``created`` : scalar string (ISO timestamp)
* ``schema_version`` : scalar string
* ``notes`` : scalar string

## Validation rules

* every required array present, finite, and shape-consistent;
* ``thickness > 0``, ``scale_u > 0``, ``scale_v > 0``, ``integrated_density > 0``;
* ``color`` in [0, 1];
* tangent frame orthonormal and right-handed (``u x v = n``);
* ``omega == integrated_density / (2 pi s_u s_v)`` when present.

## Converting a real primitive dump to the continuous family

The continuous primitive stores `(mu, u, v, n, s_u, s_v, h, tau, colour)`.
A released dataset gives some of these directly, the rest through a declared
convention (the manual forbids inventing numbers silently):

| source representation | mapping |
|---|---|
| 2DGS / EGGS surfel | `n` = surfel normal, `s_u/s_v` = tangent scales, `h = H_SURFACE (1e-4)`, `tau = Omega 2 pi s_u s_v` with `Omega = -log(1-opacity)` |
| 3DGS volume Gaussian | rotate the covariance to axes; `n` = smallest axis, `h` = smallest scale, `s_u/s_v` = other two, `tau = Omega 2 pi s_u s_v`; `Omega` normalised by the *longest* axis (see `continuous_types.as_gaussian3d`) |
| a fitted continuous model | direct: store `h` as fitted, `tau` as integrated density |
| camera / dataset | `rays_origin`, `rays_direction`, `rays_near/far`, `rays_pixel_id` per image |

Without one of these three mappings a dump cannot be replayed without changing
the geometry, which is why Phase 36 cannot be substituted by a toy scene.
