# Continuous Surface-Volume Gaussian Report

**Version:** v0.4 (fourth round, Route B, executed 2026-12-07)
**Prototype:** `eggs_cpu_proto/` (CPU, float64, no official EGGS code)
**Manuals:** `docs/continuous_surface_volume_gaussian_experiment_manual.md` (v0.4),
`docs/deepseek_continuous_surface_volume_gaussian_execution_prompt.md`
**Earlier reports:** `reports/preliminary_report.md` (v0.1, renderer-side),
`reports/budgeted_overlap_correction_report.md` (v0.2, budgeted inference-side),
`reports/selective_exact_training_report.md` (v0.3, Route A trainer)

Every number in this report is produced by `experiments/exp23...exp30` and stored
under `results/raw`, `results/tables` and `results/figures`.  Facts, inferences
and unverified hypotheses are labelled as such.

---

## Executive Summary

Route B was executed end-to-end: a continuous surface-volume Gaussian family
(`rho_h = tau k_t k_n(s/h)/h`, integrated density `tau`, thickness `h`) rendered
by one differentiable ray integral, seven experiments (Phase 23-29) plus one
support-ablation experiment, 129 unit tests, CPU/float64 only, no EGGS code.

Observed facts:

1. **The math works.**  The `h -> 0` limit converges at second order
   (alpha/colour/CENTER_PROXY depth error slope 2.01 +/- 0.00; 4.0e-9 in alpha at
   `h = 1e-4`), the surface limit is reproduced to 4.4e-17 at normal incidence
   and 8.4e-6 at 75 deg, finite differences and autograd agree
   (cos >= 0.99999999999998, relative L2 <= 2.1e-7), and 0/700 thickness-sweep
   renders produced a NaN or an overflow.  Only the emission-moment depth
   converges first order (1.00), explained by `beta^2 * sigma ~ O(h)`.
2. **The transition is continuous where the type bit is not.**  A hard
   surface/volume flip produces 9.3x (colour) and 10x (alpha) larger output
   jumps than a 10-step continuous path over the same interval; frame-to-frame
   flicker is 2.67x smaller than the discrete switch, and adjacent-`h` gradient
   cosine stays >= 0.9945.
3. **Against the discrete representation it replaces, the continuous model wins.**
   Phase 27 (100 primitives, 20/100 iterations, 10 seeds, oracle re-evaluated):
   `ContinuousThickness` is +1.94 dB over `HardTypeExchange` and +2.24 dB over
   `FixedVolume` (p <= 0.01), at every overlap level and both resolutions, with
   better depth MAE and normal error than the discrete baselines and no
   thickness collapse (0% at `h_min`, 0% at `h_max`).
4. **Against a pure surface baseline it does not win appearance.**  `FixedSurface`
   is 1.1-3.2 dB better in PSNR at 100 iterations (p <= 0.002), while the
   continuous model is better in geometry (depth MAE 0.0060 vs 0.0080, normal
   error 2.70 vs 3.00 deg at 16x16 high).  The gain the manual asks for
   ("at least one appearance metric improved" relative to a *strong* baseline)
   is therefore only partially met: it is met against the hard-type baseline,
   not against the surface-only baseline.
5. **The missing ~3 dB is a training-renderer problem, not a parameterisation
   problem.**  Training the same model with the high-precision `exact` renderer
   (`OracleContinuous`) reaches 49.19/49.61/48.50 dB versus 43.88/45.93/46.91 dB
   for the fast-trained model, at **13.5x wall-clock** (78.6 s vs 5.8 s per run).
   The fast path's value bias is small (mean |dRGB| 0.001-0.003); its gradient
   bias is what costs the continuous model the appearance gain.
6. **Thickness barely learns at the configured learning rate.**  Median `h` moves
   from 0.0200 to 0.0225-0.0244 (100 iterations) with spread growing
   (`h_log_std` 0.13 -> 0.25-0.33).  Phase 30 shows this is partly an
   optimiser artefact: at `lr_thickness = 0.3` the same cell gains +1.4 dB
   (44.88) but still trails `FixedSurface` (48.08), so the learning rate is
   *not* the whole explanation.
7. **Scale.**  At 500 primitives the gap to `FixedSurface` shrinks to -0.73 dB
   (high overlap, 32x32, 100 iterations) from -3.21 dB at 100 primitives, and the
   continuous model remains +2.27 dB above `FixedVolume`.  The exact renderer
   costs 0.80-1.00 ms/ray independent of primitive count (top-k active
   primitives), the fast path 0.03-0.14 ms/ray growing with `N`.
8. **Phase 29 is `not_completed`**: no real Gaussian-primitive dump exists.
   The schema, loader, zero-primitive template and six validation tests are
   delivered; no toy scene is substituted.

**Verdict (see Go or No-Go):** the *numerical* prototype passes; the *method*
prototype passes against the discrete type exchange it replaces and fails the
equal-cost improvement over a pure surface model; the *paper-level* bar is not
met (no real replay, no external baselines, CPU-only).

---

## Research Question

Can one Gaussian density family, controlled by a *continuous* thickness `h`,
express a 2D surface event, a thin shell, a finite-thickness surface and a 3D
volume Gaussian in the *same* ray integral, and stay continuous in colour,
alpha, depth and gradient when `h` changes?

The competing representation is the EGGS-style discrete 2D/3D type bit with two
separate renderer branches (the v0.1-v0.3 prototype).  The v0.4 question is
therefore a representation question, not a budget question: no risk routing, no
selective exact dispatch and no CUDA path are used anywhere in this round.

---

## Unified Density Model

One primitive is `(mu, u, v, n, s_u, s_v, h, Omega, c)`: centre, right-handed
orthonormal frame, two tangent scales, continuous thickness `h > 0`, integrated
opacity `Omega` and a constant colour.  Its 3D optical density is

```text
rho_h(x) = tau * k_t(u, v) * k_n(s / h) / h
k_t      = exp(-0.5 ((u/s_u)^2 + (v/s_v)^2)) / (2 pi s_u s_v)
k_n      = exp(-0.5 z^2) / sqrt(2 pi)
tau      = Omega * 2 pi s_u s_v                      (integrated density)
u,v,s    = local coordinates: u . (x-mu), v . (x-mu), n . (x-mu)
```

`1/h` on the normal kernel keeps the normal-direction mass constant while the
thickness changes; the *integrated* density `tau` is the parameter that is
optimised, never a peak density.

Ray integral (`x(t) = o + t d`, `|d| = 1`): with

```text
a_u = u.(o-mu), b_u = u.d,  a_v, b_v,  a_n, b_n = n.d   (|b_n| = |cos(theta)|)
q2 = b_u^2/s_u^2 + b_v^2/s_v^2 + b_n^2/h^2
q1 = a_u b_u/s_u^2 + a_v b_v/s_v^2 + a_n b_n/h^2
mu_t = -q1/q2        (closest approach; equals the ray-plane hit for h -> 0)
beta = 1/sqrt(q2)
q_min = quadratic form evaluated at t = mu_t     (evaluated directly, not q0-q1^2/q2)
```

the density along the ray is exactly a 1D Gaussian,

```text
rho(t) = amp * exp(-(t - mu_t)^2 / (2 beta^2))
amp    = tau * exp(-q_min/2) / ((2 pi)^1.5 s_u s_v h)
```

so every truncated optical depth is closed form:

```text
int_lo^hi rho dt = amp * sqrt(pi/2) * beta * (erf(z_hi) - erf(z_lo))
int_rho dt       = Omega * (beta / h) * exp(-q_min/2)
```

`q_min` is computed by evaluating the quadratic form at `t = mu_t` instead of
`q0 - q1^2/q2`, because the two terms are `O(1/h^2)` while their difference is
`O(1)`: the subtraction loses every significant digit for `h < 1e-3` (this was
the first numerical bug of the round, see Failure Cases).

**Derived limits (checked numerically in Phase 24, not assumed):**

* `h -> 0`: `beta -> h/|cos|`, so `int rho dt -> Omega * footprint / |cos(theta)|`
  (thin absorbing layer; `footprint = exp(-q_min/2)` at the plane hit).
* `h = s_u = s_v` (isotropic): `int rho dt = Omega * exp(-q_min/2)`, which is
  exactly the v0.1 `Gaussian3D` central-alpha convention.

The differentiable renderer (`continuous_renderer.py`) has two paths over the
same density:

* `exact` - breakpoints at `mu_t - k beta`, `mu_t`, `mu_t + k beta` of every
  active primitive, analytic `erf` optical depth per panel (transmittance exact
  at panel edges) and Gauss-Legendre quadrature of the smooth colour integrand
  inside each panel.  Validated against an independent dense-trapezoid
  reference (131k samples): colour 3.4e-12, transmittance 8.6e-14, depth 6.7e-11.
* `fast` - depth-sorted front-to-back compositing with one analytic alpha per
  primitive (`alpha_i = 1 - exp(-int rho_i dt)`), used as the *training*
  renderer; its bias against `exact` is reported for every Phase 27 run.

---

## Surface Limit

The `h -> 0` limit of the family is the thin-slab optical depth
`Omega * footprint / |cos(theta)|`, i.e. `alpha = 1 - exp(-Omega * footprint /
|cos|)`.  Two independent references are used:

* **slab oracle** - closed form of the same density in the limit, no quadrature,
  no panel machinery (`surface_limit.py:slab_surface_render`);
* **surfel oracle** - the EGGS / 2DGS surface-event convention
  (`types.Surfel2D`: `alpha = opacity * footprint`, no `1/cos` factor).

The two oracles coincide at normal incidence only up to the nonlinearity
`1-exp(-Omega f)` vs `(1-exp(-Omega)) f`; they diverge by design at grazing
angles because a thin absorbing layer and an alpha-blended splat are different
conventions.  The report therefore separates *numerical* limit error (continuous
renderer vs slab oracle) from *convention* gap (slab vs surfel).

---

## Volume State

For `h = s_u = s_v` the continuous primitive is an isotropic 3D Gaussian with
integrated density `Omega`; `continuous_types.py:as_gaussian3d()` maps it onto the
v0.1 `Gaussian3D` (whose opacity is normalised by the longest axis, so the
equivalent opacity is `Omega * ref_len / h`, equal to `Omega` when `h` is the
longest axis).  That identity is asserted in the test suite to 1e-10 relative
for three ray directions, and the Phase 23 `finite_volume` scene drives the same
geometry from `h = 1e-4` to `h = 1e-1`, i.e. from a thin slab to a volume wider
than the primitive itself.

There is no separate volume *branch*: the volume state is the `h > s_u` region of
the same integral.

---

## Phase 23 Thickness Continuity

Run: `experiments.exp23_continuity_sweep --config configs/exp23.yaml`
(5 scene classes x 7 thicknesses `1e-1 ... 1e-4` x 20 seeds = 700 renders, 36
rays each, `exact` renderer, float64).  Scenes: `single_surface`, `thin_shell`,
`finite_volume`, `surface_volume_overlap`, `near_depth_multiple`.  Only `h`
changes inside a seed: the geometry, colours and frame are identical.

**Observed facts**

1. Nothing switches.  Along the whole sweep the attribute set moves smoothly:

   | scene | alpha (h=1e-4 -> 1e-1) | CENTER_PROXY depth | EMISSION depth | mean colour |
   |---|---|---|---|---|
   | single_surface | 0.1290 -> 0.1334 | 1.0072 -> 0.9564 | 1.0072 -> 0.9520 | 0.0576 -> 0.0596 |
   | thin_shell | 0.2534 -> 0.2710 | 1.0052 -> 0.9636 | 1.0052 -> 0.9550 | 0.1334 -> 0.1423 |
   | finite_volume | 0.1607 -> 0.1666 | 1.0099 -> 0.9602 | 1.0099 -> 0.9547 | 0.0759 -> 0.0793 |
   | surface_volume_overlap | 0.2566 -> 0.2723 | 0.9990 -> 0.9584 | 0.9990 -> 0.9483 | 0.1301 -> 0.1410 |
   | near_depth_multiple | 0.2830 -> 0.3076 | 1.0028 -> 0.9515 | 1.0028 -> 0.9394 | 0.1531 -> 0.1693 |

   The drift is monotone in `h`; no scene shows a jump, a branch flip or a
   plateau.  `h` is doing continuous work: a thicker primitive is softer
   (slightly larger alpha coverage) and its centre-depth proxy moves about 5%
   towards the camera.

2. **Surface-limit convergence is second order.**  Distance to the closed-form
   slab limit, single surface:

   | h | alpha error | colour error | EMISSION depth error |
   |---|---|---|---|
   | 1e-4 | 4.0e-9 | 5.0e-9 | 4.0e-6 |
   | 1e-3 | 4.5e-7 | 4.3e-7 | 4.5e-5 |
   | 1e-2 | 4.5e-5 | 4.3e-5 | 4.5e-4 |
   | 1e-1 | 4.8e-3 | 4.6e-3 | 4.4e-3 |

   log-log slope of the alpha error is **2.01 +/- 0.00** (thin shell 1.99 +/- 0.01),
   matching the analytic prediction `error = O(h^2)`; the observed order is not
   assumed, it is fitted per seed in `results/tables/phase23_convergence.csv`.
   A 1e-4 thickness is therefore within 4e-9 of the surface limit in alpha and
   5e-9 in colour.

3. **Depth is the one first-order quantity.**  The `EMISSION_MOMENT` depth error
   converges with slope **1.00 +/- 0.00**, not 2.  Reason: the emission moment is
   `E[t] = mu_t - beta^2 * dS/dt` where `S = log(T sigma)`; the correction scales
   like `beta^2 * sigma`, and `sigma` itself scales as `1/h`, so the bias is
   `O(h)`.  `CENTER_PROXY` depth (a centre-depth weighted average) has no such
   term and stays within 1e-3 of the limit already at `h = 1e-4`.

4. **Adjacent-thickness step errors are continuous.**  Across all 5 scenes and
   20 seeds (1200 adjacent pairs):

   * gradient cosine `cos(grad(h), grad(h_next))` >= **0.9945** everywhere,
     including the 3.3x step `1e-1 -> 3e-2`;
   * relative L2 gradient step <= 0.136, max alpha step 0.173, both at the same
     largest step;
   * gradient-norm variation over the whole sweep is 1.4% for `single_surface`
     (443.97 -> 450.26) and <= 11% for the multi-primitive scenes.

5. **No instability.**  `NaN` count 0/700, overflow count 0/700.  The largest
   1D density amplitude occurs at `h = 1e-4` and is ~2.1e3-3.0e3 (float64
   headroom is 1e305, so `1/h` is nowhere near overflow).  Quadrature cost is
   constant in `h` (27 panels x 24 nodes per ray, dominated by the number of
   active primitives, not by thickness).

**Inference:** the family is continuous *as a family*, not merely as a
reparameterisation: the `h -> 0` limit is reached at second order in alpha,
colour and centre depth, first order only in the emission moment, and the
gradient field moves with `cos >= 0.99` across 3.3x thickness steps.

---

## Phase 24 Surface Limit

Run: `experiments.exp24_surface_limit --config configs/exp24.yaml`
(angles `0/15/30/60/75 deg` x 4 tangent-scale pairs x 2 lateral offsets x 4
thicknesses x 10 seeds x 8 rays = 2560 ray records).

**Observed facts (h = 1e-4, single surface)**

| angle | alpha error vs slab | alpha error vs surfel | slab-vs-surfel gap |
|---|---|---|---|
| 0 deg | 4.4e-17 | 4.1e-3 | 4.1e-3 |
| 15 deg | 1.06e-7 | 1.65e-2 | 1.65e-2 |
| 30 deg | 5.0e-7 | 5.62e-2 | 5.62e-2 |
| 60 deg | 4.0e-6 | 0.2522 | 0.2522 |
| 75 deg | 8.4e-6 | 0.4127 | 0.4127 |

* The continuous renderer reproduces the *numerical* surface limit to 4e-17 at
  normal incidence and to 8e-6 at 75 deg; the fitted `h`-order at 60 deg and
  75 deg is 1.995 and 1.996.  At exactly normal incidence the `h^2` correction
  vanishes identically (the in-plane ray component is zero), which is why the
  error there is machine precision rather than `h^2`.
* The growing gap against the surfel oracle is a **convention** difference
  (`1-exp(-Omega f/cos)` vs `(1-exp(-Omega)) f`), not a renderer error: it grows
  monotonically with the angle exactly as `1/cos` predicts (0.0041 -> 0.4127
  between 0 and 75 deg).
* **Scale sensitivity is weak in this construction.**  At zero lateral offset the
  footprint is 1 and the limit error is independent of `s_u` (<= 1e-12 change
  across `s_u = 0.02/0.05/0.10`).  With a 0.3-scale offset (`footprint = 0.956`)
  the alpha error moves by ~2% (60 deg: 1.94e-4 -> 1.99e-4), i.e. the limit error
  is controlled by `h/|cos|`, not by the tangent scale.
* `h` sensitivity: 1e-4 -> 3e-3 moves the 75 deg alpha error by factor ~45
  (`h^2`-consistent), see `results/figures/phase24_surface_limit.png`.

**Inference:** the `h -> 0` route to a surface event is numerically sound at all
tested angles (max 8.4e-6 at 75 deg for `h = 1e-4`); what it converges to is a
thin absorbing layer, and that convention must be stated explicitly whenever a
2DGS/EGGS surfel comparison is made.

---

## Phase 25 Gradient Continuity

Run: `experiments.exp25_gradient_continuity --config configs/exp25.yaml`
(surface + shell + volume primitive, 16 rays, 6 seeds, 4 thickness treatments,
FD step 1e-6 in raw-parameter space).

**Observed facts**

1. **Autograd and finite differences agree.**  For every method and parameter
   (`center`, `normal`, `log_scale_u`, `log_scale_v`, `raw_omega`, `color`,
   `raw_h`) the cosine between the autograd gradient and the central finite
   difference is >= **0.99999999999998** and the relative L2 error <= **2.1e-7**
   (largest for `raw_h`: 6.1e-8).  The differentiable path is therefore correct,
   not merely finite.
2. **The gradient moves continuously with `h`.**  Cosine between gradients at
   adjacent thicknesses:

   | h step | cos | rel L2 | norm jump |
   |---|---|---|---|
   | 3e-4 -> 1e-4 | 1.0000 | 0.0000 | 0.0000 |
   | 1e-3 -> 3e-4 | 1.0000 | 0.0000 | 0.0000 |
   | 3e-3 -> 1e-3 | 1.0000 | 0.0002 | 0.0001 |
   | 1e-2 -> 3e-3 | 0.9980 | 0.0392 | 0.0103 |
   | 3e-2 -> 1e-2 | 0.9944 | 0.0809 | 0.0130 |
   | 1e-1 -> 3e-2 | 0.9378 | 0.3438 | 0.1323 |

   The gradient field is *geometrically* continuous: only the largest (3.3x)
   step shows a 0.94 cosine, and nothing jumps.
3. **The discrete type flip is not continuous.**  Flipping one primitive from
   `h_surface = 1e-4` to `h_volume = 5e-2` (the only two values a type bit can
   take) produces `max |d colour| = 0.0120`, `max |d alpha| = 0.0120` and
   `|d loss| = 7.3e-4`; a continuous 10-step path over the same interval has
   `max |d colour| = 0.00128` and `max |d alpha| = 0.00121` - **9.3x and 10x
   smaller**, with the same endpoints.
4. `d loss / d thickness` is undefined for `HardTypeExchange` (the bit is
   discrete); it is recorded as `fixed_parameter` rather than as a fake zero.

**Inference:** the claim "continuous thickness replaces a hard type flip with a
continuous gradient path" is directly measured, not asserted: FD/autograd agree,
adjacent-`h` gradients stay aligned, and the flip produces an order-of-magnitude
larger output jump than the continuous path.

---

## Phase 26 Transition Stability

Run: `experiments.exp26_transition_stability --config configs/exp26.yaml`
(10 seeds, 40 frames per path, 3 primitives, `exact` renderer; plus the learnt
thickness under 40 optimisation iterations).

**Observed facts**

| path | mean alpha flicker | max alpha flicker | mean colour flicker | oscillation |
|---|---|---|---|---|
| large -> small (continuous) | 0.00169 | 0.0167 | 0.00184 | 0.000 |
| small -> large (continuous) | 0.00169 | 0.0167 | 0.00184 | 0.000 |
| random walk in log h | 0.00538 | 0.0300 | 0.00542 | 0.387 |
| hard type switch (bit flips every 4 frames) | 0.00451 | 0.0195 | 0.00329 | 0.327 |

* The deterministic sweeps are perfectly monotone (`oscillation = 0`) and their
  flicker is **2.67x smaller** than the discrete type switch; the random walk has
  the largest flicker simply because its `h` steps are larger by design (that row
  is a sensitivity probe, not a stability claim).
* The discrete switch has a non-zero oscillation score (0.327) because each flip
  reverses the direction of the attribute change; the continuous sweeps have
  exactly zero.
* Learnt thickness (40 iterations, 100 primitives style mixture on 3 primitives):
  loss 0.0421 -> 0.0046 (-89%), `h` mean 0.0201 -> 0.0191, `h_log_std` 2.61 ->
  2.60, floor fraction 0.10 (the single originally-surface primitive), cap
  fraction 0.0, 0 NaN, 0 divergences.
* **Caveat (observed, resolved by Phase 30):** in this short run the learnt
  thickness moves by only ~5%.  Phase 30 shows this is partly an optimiser
  artefact (at `lr_thickness = 0.3` the same kind of run gains +1.4 dB and
  `h_log_std` grows from 0.24 to 1.23, still without hitting the bounds), but
  even then the appearance ranking does not change - the representation is
  continuous, yet the current loss/optimiser does not buy much with it.

**Inference:** the transition is stable *by construction*: the same `h` path
visited in either direction yields the same flicker, and no frame-to-frame jump
exceeds 0.03 in alpha; the discrete baseline is measurably jumpier at equal frame
count.

---

## Phase 27 Continuous Optimization

Run: `experiments.exp27_continuous_optimization --config configs/exp27.yaml`
(100 primitives, `16x16` and `32x32`, low/medium/high overlap, 20 and 100
iterations, 10 seeds, 5 methods, 555 runs, 8050 s of training in total).

Setup: identical optimiser (Adam), identical learning rates, identical loss
(`L1 colour + 0.25 L1 CENTER_PROXY depth + 0.05 (1-cos normal)`), identical
initialisation (all thicknesses start at `2e-2`).  The *only* difference between
the methods is how the thickness is treated.  **Every final parameter set is
re-evaluated with the independent `exact` renderer** (24 GL nodes, 32 active
primitives), never with the training renderer.

Budget reductions (recorded in the config, driven by measured CPU cost):

* `OracleContinuous` at `32x32`: 20 iterations, 5 seeds (the exact renderer
  costs ~60 s per 20 iterations at 1024 rays, ~34x the fast path);
* everything else uses the full manual grid.

**Observed facts: PSNR (oracle re-evaluated, mean +/- std over 10 seeds unless noted)**

| resolution | level | iterations | FixedSurface | FixedVolume | HardTypeExchange | ContinuousThickness | OracleContinuous |
|---|---|---|---|---|---|---|---|
| 16x16 | high | 20 | 38.80 | 38.48 | 38.24 | **39.14** | 42.39 |
| 16x16 | high | 100 | **47.09** | 41.21 | 41.64 | 43.88 | 49.19 |
| 16x16 | medium | 20 | 40.62 | 39.90 | 39.75 | 40.39 | 42.46 |
| 16x16 | medium | 100 | **47.92** | 43.70 | 44.08 | 45.93 | 49.61 |
| 16x16 | low | 20 | 40.34 | 40.10 | 40.04 | 40.41 | 41.06 |
| 16x16 | low | 100 | **48.17** | 45.53 | 45.40 | 46.91 | 48.50 |
| 32x32 | high | 100 | **47.78** | 42.47 | 43.14 | 45.56 | - (20 it only) |
| 32x32 | medium | 100 | **48.10** | 44.77 | 45.14 | 46.98 | - (20 it only) |
| 32x32 | low | 100 | **48.24** | 46.27 | 46.32 | 48.12 | - (20 it only) |

Paired Wilcoxon (same seeds), PSNR delta of `ContinuousThickness` minus the
reference:

| comparison | 20 iterations | 100 iterations |
|---|---|---|
| vs `FixedSurface` | +0.03 pooled; high +0.34 (p=0.63), medium -0.23, low +0.06 | **-1.65 pooled**; high -3.21 (p=0.002, 16x16), -2.21 (p=0.002, 32x32); medium -1.99/-1.12; low -1.26/-0.12 |
| vs `FixedVolume` | +0.69 (high, p=0.064), +0.31..+0.78 elsewhere | **+2.24 pooled** (+2.67 / +2.23 / +1.38 at 16x16; +3.09 / +2.21 / +1.85 at 32x32, p<=0.006) |
| vs `HardTypeExchange` | +0.89 (high, p=0.006), +0.37..+0.65 | **+1.94 pooled** (+2.23 p=0.010, +1.85 p=0.004, +1.51 p=0.004 at 16x16; +2.43/+1.85/+1.80 at 32x32, p<=0.004) |
| vs `OracleContinuous` | -0.65..-3.25 | -1.59..-5.31 |

1. **Against the discrete type bit the continuous model wins consistently.**
   At 100 iterations it is +1.94 dB over `HardTypeExchange` and +2.24 dB over
   `FixedVolume`, on both resolutions and all three overlap levels (p <= 0.01).
2. **Against a pure surface baseline it loses appearance.**  `FixedSurface`
   (all `h = 1e-4`) is 1.1-3.2 dB better in PSNR at 100 iterations.  The target
   mixture is 30% surface-like, 40% shells, 30% volumes; the surface-only
   baseline exploits the surface part better than a mid-thickness model that
   *under*-uses its thickness degree of freedom (see fact 5).
3. **But the continuous model wins the geometry side of the trade.**  At 100
   iterations (16x16 high): depth MAE 0.0060 vs 0.0080 (`FixedSurface`) and
   0.0060 vs 0.0069 (`HardTypeExchange`); normal error 2.70 deg vs 3.00 deg and
   vs 3.20 deg; Chamfer is equal (0.013).  At 32x32 high: depth 0.0060 vs 0.0080,
   normal 2.41 deg vs 2.69 deg.  This is the only cell family where the
   *balance* claim has direct support: better depth/normals, worse PSNR.
4. **The exact training renderer is worth ~3 dB, and it costs 13.5x wall-clock.**
   `OracleContinuous` (same model, trained with the `exact` renderer) reaches
   49.19/49.61/48.50 dB at 16x16 (100 it), i.e. **+2.9 to +5.3 dB above the
   fast-trained continuous model**, but 78.6 s vs 5.8 s per run.  The fast
   compositing path is therefore a *gradient* bottleneck for the continuous
   representation: it is the same effect v0.3 measured in Phase 21 (gradient
   alignment), now with the representation's own degree of freedom.
   The measured bias of the fast path on trained parameters is small in colour
   (mean |dRGB| 0.001-0.003) but that is a *value* bias; the optimisation result
   shows the gradient bias is what matters.
5. **Thickness does not collapse, but it barely learns.**  Median `h` goes from
   0.0200 to 0.0215 (20 it) and 0.0225-0.0244 (100 it); the *spread* grows
   (`h_log_std` 0.13 -> 0.25-0.33), and floor/cap fractions are exactly 0.0 for
   every run (no primitive reached `h_min` or `h_max`).  So the manual's failure
   clause "thickness all runs to a boundary" is **not** triggered - but the
   learned thickness moves only 7-22% and drifts *thicker*, i.e. the optimiser
   is not exploiting the surface limit.  Phase 30's learning-rate ablation
   raises this to 44.88 dB at `lr_thickness = 0.3` (+1.4 dB, still -2.0 dB from
   `FixedSurface` in that cell), so the learning rate explains part but not all
   of the gap.
6. **Cost and stability.**  Wall-clock per 100-iteration run: 2.34 s
   (`FixedSurface`) / 2.39 s (continuous) at 16x16, 8.58 s vs 9.10 s at 32x32;
   `HardTypeExchange` pays 6.9 s (exchange probes).  0 diverged runs, 0 NaN,
   gradient clipping active in every run; per-iteration trajectories and
   thickness trajectories are stored
   (`results/raw/phase27_trajectories.parquet`).

**Inference:** the continuous representation is *real* (it beats the discrete
type exchange it replaces, on both appearance and geometry, across levels,
resolutions and budgets), but it is **not** an equal-cost improvement over a
pure surface model: the appearance gain over `FixedSurface` never materialises,
and the geometry gain comes with a PSNR cost.  The exact-training-renderer
experiment shows where the missing ~3 dB lives (compositing/gradient accuracy),
not in the parameterisation.

---

## Phase 28 Scale Sweep

Run: `experiments.exp28_scale_sweep --config configs/exp28.yaml`
(renderer-only: 100/500/2000 primitives at `32x32` and `64x64`; optimisation:
100/500 primitives, 20/100 iterations, 5 seeds, low/high overlap, 3 methods).

**Observed facts: renderer only (CPU, float64, per ray)**

| primitives | resolution | fast ms/ray | exact ms/ray | quadrature samples/ray | alpha error vs dense reference |
|---|---|---|---|---|---|
| 100 | 32x32 | 0.088 | 0.811 | 1552 | 0.0 |
| 100 | 64x64 | 0.027 | 0.828 | 1552 | 0.0 |
| 500 | 32x32 | 0.065 | 0.876 | 1552 | 0.0 |
| 500 | 64x64 | 0.077 | 0.797 | 1552 | 0.0 |
| 2000 | 32x32 | 0.132 | 1.005 | 1552 | 0.0 |
| 2000 | 64x64 | 0.136 | 0.878 | 1552 | 0.0 |

* The `exact` path costs **0.80-1.00 ms per ray and is flat** from 100 to 2000
  primitives, because only the top-32 active primitives are integrated; the
  quadrature budget (1552 samples/ray) is likewise constant.
* The `fast` path grows with `N` (0.03 -> 0.13 ms/ray), as expected for
  depth-sorted compositing over all primitives.
* Against the independent dense-trapezoid reference the exact renderer's alpha
  error is 0.0 at the recorded precision (the test suite pins it at 1e-13).
* No NaN at any size.  These are CPU numbers: **no GPU FPS, no speed-up claim**.

**Observed facts: optimisation (32x32, 5 seeds, PSNR oracle re-evaluated)**

| primitives | level | it | FixedSurface | FixedVolume | ContinuousThickness |
|---|---|---|---|---|---|
| 100 | high | 20 | 39.70 | 37.58 | 39.83 |
| 100 | high | 100 | 48.08 | 42.37 | 44.86 |
| 100 | low | 100 | 48.67 | 47.00 | 47.83 |
| 500 | high | 20 | 35.28 | 34.44 | 35.99 |
| 500 | high | 100 | 38.77 | 35.77 | 38.04 |
| 500 | low | 100 | 40.70 | 39.01 | 39.93 |

* The trend against the *discrete* baselines survives the 5x scale-up: at 500
  primitives / 100 iterations the continuous model is +2.27 dB over
  `FixedVolume` (high) and +0.92 dB (low).
* The gap to `FixedSurface` **shrinks** with scale: -3.21 dB at 100 primitives
  (high, 16x16) -> -0.73 dB at 500 primitives (high, 32x32).  At 500 low the
  gap is -0.77 dB.
* Chamfer is equal within noise at 500 high (0.0271 vs 0.0269), so the geometry
  advantage seen at 100 primitives is not reproduced here; depth MAE is not
  separately reported in this sweep because the trend is already captured by
  Phase 27.
* Training cost: 4.5 s (500p/20 it) and 21.9 s (500p/100 it) per run,
  `ContinuousThickness` 0.3-1.3 s above the fixed baselines; thickness medians
  0.020-0.023 (unchanged from 0.02 initialisation), floor/cap fractions 0.0,
  0 diverged runs.

**Inference:** scale does not break the representation; it *narrows* the
appearance gap to the surface-only baseline, which is consistent with the
Phase 27 diagnosis that the surface baseline's advantage comes from the target's
surface-heavy mixture rather than from a scale-free property of the model.

---

## Phase 29 Real Replay

Run: `experiments.exp29_real_replay --config configs/exp29.yaml`

**Status: `not_completed`.**  No real Gaussian-primitive dump exists for this
prototype: the repository contains no EGGS / 2DGS / 3DGS / Vol3DGS export, and the
candidate globs in `configs/exp29.yaml` (`results/replay/*.npz`,
`results/replay/dumps/*.npz`, `../data/*.npz`, `data/*.npz`) resolve to zero files
(`results/raw/phase29_records.parquet` has the single `not_completed` row).

Delivered instead (no toy scene is substituted for the real replay):

* `src/eggs_proto/continuous_replay.py` - schema `0.4.0`, `save_dump`,
  `load_dump` (returns a `ContinuousScene`), `validate_dump` (shape / finiteness /
  `h>0` / positivity / colour range / orthonormal right-handed frame /
  `Omega == tau / (2 pi s_u s_v)` consistency), `dump_candidates`,
  `write_schema_markdown`;
* `results/replay/continuous_replay_schema.md` - the unified schema, including
  the required and optional arrays and the validation rules;
* `results/replay/continuous_replay_template.npz` - a zero-primitive dump that
  validates with **0 errors** (this is the structural check, not a replay);
* `tests/test_continuous_replay.py` - 6 tests covering template validity,
  round-trip, four kinds of schema violation, strict vs non-strict loading and
  glob resolution.

**Note on what a "real replay" would require.**  A real continuous dump cannot be
read off a 2DGS/3DGS scene as-is: those representations carry an *opacity and a
scale*, not a thickness, so the dump needs either (a) a fitted `h` per primitive
from a continuous model, or (b) an explicit conversion rule (surfel -> `h =
H_SURFACE`, 3D Gaussian -> `h = min(scale)`).  Both are model decisions that
would have to be fixed by the dataset provider; inventing them here would make the
replay meaningless.  Phase 29 therefore remains the largest open gap of the round.

---

## Ablation Study

Run: `experiments.exp30_ablations --config configs/exp30.yaml`
(5 seeds; renderer ablations use the closed-form limit, optimisation ablations
use 100 primitives / 16x16 / high overlap / 100 iterations unless stated).
Every ablation below is measured, not argued.

1. **Integrated density vs constant peak density.**  Holding `tau = Omega 2 pi
   s_u s_v` constant keeps the mean alpha coverage at 0.1274 across
   `h = 1e-4..1e-2` (0.1323 at `h = 0.1`); holding the *peak* density constant
   makes the primitive vanish as it thins: alpha 0.0016 at `h = 1e-4`, 0.1274 at
   `h = 1e-2`, 0.5116 at `h = 0.1`, with a constant peak amplitude of 31.9
   (vs 3191 -> 3.2 for the integrated parameterisation).  This is exactly the
   failure mode the manual warns about; the `1/h` normalisation is not optional.
2. **`h_min + softplus(raw)` vs an unconstrained clamp.**  With the clamp
   mapping the model reaches a slightly *higher* PSNR (44.11 vs 43.48 at 100 it)
   but **74% of the primitives sit exactly on the floor** (`h_median` 0, floor
   fraction 0.74, `h_log_std` 3.82) - i.e. it silently degenerates into a
   surface model.  The softplus mapping keeps floor fraction 0.00 and a
   moderate spread (`h_log_std` 0.24).  The parameterisation is therefore
   protecting against a degenerate solution that looks good on PSNR alone.
3. **Fast vs exact training renderer.**  Same model, same budget: 43.88 dB
   (fast) vs 49.19 dB (exact) at 16x16 high 100 it, 2.4 s vs 74.1 s per run.
   The gap is 5.3 dB, i.e. **larger than the 1.65 dB gap to `FixedSurface`**;
   the fast compositing path, not the representation, is the binding constraint.
   This repeats the v0.3 Phase 21 finding (gradient-bias correction) from the
   renderer side.
4. **Geometry loss.**  Removing the depth/normal terms (`color_only`) improves
   PSNR (45.74 vs 43.48) but destroys geometry: depth MAE 0.0267 vs 0.0060
   (4.4x worse), normal error 9.04 vs 2.49 deg, Chamfer 0.0258 vs 0.0214.
   The balance between appearance and geometry is controlled by the loss, not
   by the representation; any claim about "geometry-appearance balance" must
   state the loss weights.
5. **Thickness learning-rate sensitivity.**  `lr_thickness` 0.02 / 0.1 / 0.3
   gives 43.48 / 43.64 / 44.88 dB (100 it), final `h` mean 0.0228 / 0.0281 /
   0.0180 and `h_log_std` 0.24 / 0.75 / 1.23; floor fraction stays 0.00 and the
   cap fraction reaches only 0.002 at 0.3.  So a larger step does buy +1.4 dB
   but does **not** close the 3.2 dB gap to `FixedSurface`: "thickness barely
   learns" is partly a learning-rate artefact, but even when it learns the PSNR
   ranking does not change.

---

## Statistical Analysis

* **Seeds per cell**: Phase 23 20, Phase 24 10, Phase 25 6, Phase 26 10,
  Phase 27 10 (`OracleContinuous` at 32x32: 5), Phase 28 5, Phase 30 5.
* **95% bootstrap CIs** (2000 resamples, seed 7) on Phase 27 PSNR:

  | cell | ContinuousThickness | FixedSurface | HardTypeExchange |
  |---|---|---|---|
  | 16x16 high 100 it | 43.88 [43.19, 44.53] | 47.09 [46.40, 47.90] | 41.64 [41.05, 42.21] |
  | 16x16 high 20 it | 39.14 [38.76, 39.51] | 38.80 [38.08, 39.48] | 38.24 [37.94, 38.49] |
  | 32x32 low 100 it | 48.12 [47.40, 48.72] | 48.24 [47.37, 49.02] | 46.32 [45.50, 47.18] |
  | 32x32 high 100 it | 45.56 [44.99, 46.18] | 47.78 [47.43, 48.13] | 43.13 [42.37, 43.83] |

  The only cells where the CI of the continuous model overlaps `FixedSurface` are
  20-iteration cells and the 32x32 low-overlap 100-iteration cell; everywhere
  else the ranking is separated.
* **Paired Wilcoxon** (same seeds, `results/tables/phase27_paired.csv`), raw
  p-values without multiplicity correction:
  continuous vs `FixedSurface` -3.21/-1.99/-1.26 dB at 16x16 (p=0.002/0.002/0.002),
  -2.21/-1.12/-0.12 at 32x32 (p=0.002/0.004/0.322);
  continuous vs `HardTypeExchange` +2.23/+1.85/+1.51 dB at 16x16
  (p=0.010/0.004/0.004) and +2.43/+1.85/+1.80 at 32x32 (p<=0.004);
  continuous vs `FixedVolume` +2.67/+2.23/+1.38 and +3.09/+2.21/+1.85
  (p<=0.006).  Sixteen comparisons per resolution were made, so a Bonferroni
  threshold would be p <= 0.003: the `p=0.002` entries survive it, the
  `p=0.004-0.010` entries would not.  Treat the mid-sized effects as
  suggestive rather than confirmed.
* **Effect sizes**: pooled across resolutions, 20 it: continuous 39.92 vs
  surface 39.89 (+0.03), volume 39.23 (+0.69), hard 39.17 (+0.75); 100 it:
  continuous 46.23 vs surface 47.88 (-1.65), volume 43.99 (+2.24), hard 44.29
  (+1.94), oracle 49.10 (+2.87 at 13.5x cost).
* **Reported convention-pair**: every Phase 27 number uses the `exact` renderer
  for evaluation, both depth conventions, and `CENTER_PROXY` as the unified
  depth target - the same convention discipline as v0.2/v0.3.

---

## Failure Cases

Everything below was a real failure during this round, with the root cause and
the fix; the numbers in this report are from *after* the fixes.

1. **Catastrophic cancellation in `q_min`.**  `q0 - q1^2/q2` is `O(1/h^2) -
   O(1/h^2)`; at `h = 1e-4` it lost all significant digits.  Fixed by evaluating
   the quadratic form directly at `t* = mu_t` (`continuous_math._stable_qmin`).
   This is why the surface limit reaches 4e-9 instead of ~1e-3.
2. **Infinite `1/h` amplification guard.**  The amplitude `tau/((2 pi)^1.5 s_u
   s_v h)` grows like `1/h`; it is only ever used multiplied by `beta ~ h`, and
   the sweep confirms 0/700 overflow with peak amplitudes ~3.2e3 at `h = 1e-4`.
3. **`primitives_from_tensors` dropped the rays.**  The trained scene was rebuilt
   without rays, so every Phase 27 evaluation raised "scene rays have no pixel
   ids".  Fixed by carrying `init_scene.rays` into the final scene.
4. **`HardTypeExchange` never exchanged.**  Three separate causes: (a) the
   discrete branch ignored the `raw_h` parameter, so the probe gradient was
   `None` - fixed with a straight-through identity; (b) the probe cleared
   `raw_h.grad` before the exchange rule read it - fixed by reordering; (c) the
   initial bit test used the *linear* midpoint, so the shared `2e-2`
   initialisation mapped to "surface" - fixed with a log-space midpoint.  After
   the fix the discrete baseline flips ~325 bit assignments per 100-iteration
   run (17% of probe opportunities), which is the churn the continuous model
   avoids; this also means the hard baseline is a *semantic reproduction* of
   EGGS's exchange, not the official rule.
5. **Chamfer O(N^2) memory blow-up.**  At 500 primitives the difference array
   would be `(60000, 60000, 3)` = 80 GB.  Fixed with a seeded subsample to 2500
   points per cloud (`_chamfer_sampled`), applied to Phase 28.
6. **Phase 28 dense reference was O(N x samples).**  The first run was stuck in
   `reference_render_ray` at 2000 primitives.  Fixed with an adaptive budget
   (4 rays x 32768 samples for <= 500 primitives, 2 rays x 8192 at 2000) and the
   reduction is recorded in `configs/exp28.yaml`.
7. **`exp27` figure layout.**  Subplot titles collided with axis labels and the
   PSNR axis started at 0.  The plotting code was refactored into
   `_plot_figure(...)`, `layout="constrained"` and a data-driven y-range, and the
   figure was regenerated from the stored records without re-training.
8. **`exp26` figure layout** (same problem) - fixed with constrained layout and
   re-run (3 minutes).
9. **`exp29` replay unachievable.**  No dump exists; reported `not_completed`
   with schema + loader + template + tests.  Not a bug, a missing asset.
10. **Pre-existing encoding damage** in the v0.3 README section
    (`鈥?`/`鈭?` mojibake from earlier writes).  New v0.4 text is ASCII-only to
    avoid repeating it; the damaged v0.3 section was left untouched because
    v0.1-v0.3 artefacts are not to be modified.

---

## Go or No-Go Decision

**Mathematical prototype (manual 8.1): PASS on all five criteria**

| criterion | evidence | status |
|---|---|---|
| colour/alpha/depth vary continuously with `h` | 700-render sweep, step errors <= 0.173 in alpha, >= 0.9945 gradient cosine | PASS |
| `h -> 0` approaches the surface-event oracle | 4.0e-9 alpha error at `h=1e-4`, slope 2.01; 4.4e-17 at normal incidence | PASS |
| finite `h` approaches the volume oracle | isotropic `h=s_u=s_v` equals the 3D-Gaussian convention to 1e-10 for 3 ray directions | PASS |
| finite differences match autograd | cos >= 0.99999999999998, rel L2 <= 2.1e-7 | PASS |
| no `1/h` NaN / overflow | 0/700 NaN, 0/700 overflow, peak amplitude 3.2e3 | PASS |

**Method prototype (manual 8.2): PARTIAL PASS**

| criterion | evidence | status |
|---|---|---|
| fewer output/parameter jumps than hard type exchange | flip jump 0.0120 vs 0.00128 (colour), 0.0120 vs 0.00121 (alpha); flicker 2.67x | PASS |
| at least one appearance metric improves | +1.94 dB vs `HardTypeExchange`, +2.24 dB vs `FixedVolume` (p<=0.01) | PASS (against the discrete baselines) |
| at least one geometry metric improves | depth MAE 0.0060 vs 0.0080 and normal 2.70 vs 3.00 deg vs `FixedSurface`; Chamfer equal | PASS |
| trend stable over seeds | paired Wilcoxon on 10 seeds, both resolutions, all levels | PASS |
| thickness not degenerate | floor fraction 0.0 and cap fraction 0.0 in every Phase 27 run | PASS |
| *equal-cost improvement over a strong fixed baseline* | `FixedSurface` +1.1..3.2 dB better in PSNR; the continuous model only wins geometry | **FAIL** |

**Paper level (manual 8.3): NOT MET.**  500 primitives keeps the trend against
the discrete baselines (-0.73 dB vs `FixedSurface`, +2.27 dB vs `FixedVolume`) but
there is no standard dataset, no real primitive replay (Phase 29
`not_completed`), no comparison against EGGS / 2DGS / 3DGS / Vol3DGS, no GPU
implementation, and no equal-cost appearance advantage.

**Failure clauses from the manual (8.4):** none is triggered outright; two are
partially triggered:

* *"the continuous renderer is just a reparameterisation of a fixed 3D Gaussian,
  without metric improvement"* - with the fast training renderer the model
  behaves close to a fixed mid-thickness model (thickness moves 7-22%), **but**
  it does improve over the discrete type exchange and over `FixedVolume`, and it
  improves geometry over `FixedSurface`; so it is not *only* a
  reparameterisation, but its advantage is not on the appearance side.
* *"gradient continuity holds but optimisation quality does not benefit"* -
  true against `FixedSurface`, false against the discrete baselines.

**Route B verdict, in the manual's own permitted wording:**

> We establish a numerically stable continuous surface-volume parameterisation,
> while the reconstruction benefit remains limited in the current prototype.

Concretely: **Go** on keeping the continuous thickness representation as the
prototype's representation (it replaces a discrete type bit with measured
continuity and a real gain over that bit), **No-Go** on claiming an equal-cost
improvement over a pure surfel representation, and **No-Go** on any paper-level
claim until Phase 29 is done.

**Next steps (in priority order)**

1. Obtain or fit a real continuous dump (Phase 29): either a fitted `h` per
   primitive from a continuous model, or an explicit dataset conversion rule.
2. Make the training renderer cheap *and* accurate: a GPU/analytic compositing
   path whose gradient bias stays below the exact path's (the 5.3 dB ablation
   gap is the single largest lever).
3. Re-target the scene mixture: this round's targets are surface-heavy
   (30% surfaces, 40% shells, 30% volumes).  A volume-dominant or
   grazing-angle-dominant benchmark is where a continuous thickness model should
   win appearance, not lose it.
4. If appearance parity is reached, argue the contribution on the
   geometry-appearance balance (depth + normal + Chamfer at matched PSNR), not
   on PSNR alone.

---

## CCF-B+ Readiness Assessment

| requirement | status | evidence / gap |
|---|---|---|
| novel representation claim | partially supported | continuous thickness family + integrated density + analytic surface/volume limits: measured and self-contained |
| mathematical correctness | strong for this prototype | h^2 convergence, machine-precision surface limit, FD = autograd, 129 tests |
| empirical advantage over the replaced representation | yes | +1.94 dB / +2.24 dB over hard-type / fixed-volume baselines, p <= 0.01 |
| empirical advantage over strong baselines (2DGS-like surfels) | **no** | `FixedSurface` wins PSNR by 1.1-3.2 dB; the continuous model wins depth/normal only |
| equal-compute discipline | yes for the fast path (identical optimiser, loss, iterations) | wall-clock 2.34 s vs 2.39 s at 100 it |
| scale | partial | 500 primitives keeps the trend; 2000 primitives renderer-only; no 10^5-10^6 |
| real data / replay | **absent** | Phase 29 `not_completed` |
| external baselines (EGGS, 2DGS, 3DGS, Vol3DGS) | **absent** | no official code, no released primitives, no GPU rasteriser |
| ablations | present | integrated density, thickness parameterisation, training renderer, geometry loss, thickness LR |
| statistical rigour | adequate for a prototype | paired Wilcoxon + bootstrap CI, 10 seeds (5 in the scale sweep) |
| reproducibility | strong | CPU-only, seeds, configs, per-run records, `run_all.ps1` |

**Assessment: not CCF-B+ ready.**  The representation-level contribution and the
numerical evidence are publishable *ingredients*, but the paper-level bar (real
data or replay, external baselines, GPU-scale results, an equal-cost advantage)
is not met.  The most defensible current framing is a *representation* paper
("one continuous thickness family reproduces the surface limit at second order
and removes the type-flip discontinuity") with the optimisation benefit reported
honestly as limited and renderer-bound.

---

## Reproducibility

**Environment.**  Python 3.12.13, torch 2.15.0+cpu, numpy 2.5.5, pandas,
scipy, matplotlib; project-local `.venv`; float64 everywhere; CPU only; no GPU,
no EGGS code.

**Commands (each writes its own `results/logs/phaseXX_summary.json`)**

```text
cd eggs_cpu_proto
.venv/Scripts/python.exe -m pytest -q tests
.venv/Scripts/python.exe -m experiments.exp23_continuity_sweep  --config configs/exp23.yaml
.venv/Scripts/python.exe -m experiments.exp24_surface_limit      --config configs/exp24.yaml
.venv/Scripts/python.exe -m experiments.exp25_gradient_continuity --config configs/exp25.yaml
.venv/Scripts/python.exe -m experiments.exp26_transition_stability --config configs/exp26.yaml
.venv/Scripts/python.exe -m experiments.exp27_continuous_optimization --config configs/exp27.yaml
.venv/Scripts/python.exe -m experiments.exp28_scale_sweep        --config configs/exp28.yaml
.venv/Scripts/python.exe -m experiments.exp29_real_replay         --config configs/exp29.yaml
.venv/Scripts/python.exe -m experiments.exp30_ablations          --config configs/exp30.yaml
```

`run_all.ps1` runs the v0.4 phases after the v0.1-v0.3 ones (`-SkipLong` skips all
of them).

**Determinism.**  Every seed is explicit (`seed_base` + index in each config); the
scene builders are seeded `numpy.random.Generator`s; the optimiser is Adam with
fixed learning rates and no per-run randomness beyond the initialisation jitter;
all final parameters are saved through the constant seed path.  The per-run raw
records keep `seed`, `run_id`, `level`, `resolution`, `iterations_planned` and `wall_seconds`.

**What each phase stores**

| phase | raw | tables | figures |
|---|---|---|---|
| 23 | `phase23_records/rays/steps/limit.parquet` | `phase23_summary.csv`, `phase23_continuity.csv`, `phase23_convergence.csv` | `phase23_thickness_curves.png`, `phase23_convergence.png` |
| 24 | `phase24_records.parquet` | `phase24_surface_limit.csv` | `phase24_surface_limit.png` |
| 25 | `phase25_records.parquet`, `phase25_h_sweep.parquet`, `phase25_switch_jump.parquet` | `phase25_gradient_continuity.csv`, `phase25_h_sweep.csv`, `phase25_switch_jump.csv` | `phase25_gradient_continuity.png` |
| 26 | `phase26_records.parquet`, `phase26_stability.parquet` | `phase26_transition_stability.csv` | `phase26_transition_stability.png` |
| 27 | `phase27_records.parquet`, `phase27_trajectories.parquet` | `phase27_optimization.csv`, `phase27_paired.csv` | `phase27_optimization.png` |
| 28 | `phase28_records.parquet`, `phase28_optimization_records.parquet` | `phase28_scale.csv` | `phase28_scale.png` |
| 29 | `phase29_records.parquet` | - | - |
| 30 | `phase30_*.parquet` | `phase30_ablations.csv` | `phase30_ablations.png` |

**Docstring-level provenance.**  `Config`/`ContinuousRenderConfig` record every
numeric knob; `env_info()` (torch/numpy/scipy versions, CPU count, git commit)
is written next to each phase's config snapshot by `RunContext.save_config()`.

