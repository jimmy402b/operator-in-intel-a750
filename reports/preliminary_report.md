# Preliminary Report

> EGGS-style hybrid 2D surface-event / 3D volume-Gaussian compositing on CPU:
> overlap-dependent error, an analytic risk score, and an overlap-aware local
> exact correction.

**Date:** 2026-12-06 · **Executor:** coding agent (DeepSeek Harness), CPU only
· **Code:** `eggs_cpu_proto/` · **Phase-0 contract:** `results/logs/phase0_tests.json`

---

## Executive Summary

- The prototype reproduces the mix of 2D surface events and 3D volume Gaussians
  with one analytic model; the fast EGGS-style path, a float64 path-integral
  oracle and an overlap-aware adaptive path run on the same scenes and return
  the same `CompositingResult` structure.
- **Overlap is the cause of the fast-path bias, and the bias is large.** In the
  1-D sweep the fast colour error grows from `3e-6` (zero overlap, volumes) /
  `0.005` (touching, mixed) to `0.18` (full overlap), and in the 2-D scenes RGB
  MSE reaches `5.8e-7…3.4e-4` in the volume-involving families while the
  surface-only families are exactly `0`. Surface-only stacks are exact
  (order is unambiguous), and so is the *final transmittance* in every case
  (both paths use full-line optical depths).
- **The adaptive renderer removes almost all of the rendered error**
  (Phase 1: `1e-5` colour error, Phase 2: `12.6×` lower RGB MSE, `8.4×` lower
  depth MAE) while touching only the risky components. But it needs
  **25–64 % of the rays** on the expensive path depending on overlap
  intensity — it is *not* a sparse fallback.
- **The analytic "risk certificate" is not a certificate.** Spearman
  correlation with the measured error is 0.86 (0.67 on non-trivial rays), but
  coverage is only 92.5 % (84.2 % on non-trivial rays) and the median
  risk/error ratio is 31: it over-estimates most of the time and under-estimates
  on 15.8 % of non-trivial rays. It must be described as a **heuristic router**,
  not as provable error control.
- **The renderer error does translate into optimisation quality — and the
  adaptive renderer recovers most of it where overlap is strong.** 3 overlap
  levels × 10 seeds × 3 renderers, identical Adam/schedule/initialisation,
  parameters scored by the *oracle* renderer: PSNR (fast / adaptive / oracle)
  = `36.5 / 35.7 / 39.0 dB` (low overlap), `32.7 / 38.1 / 39.2 dB` (medium),
  `32.4 / 38.7 / 39.0 dB` (high); depth MAE `0.012 / 0.014 / 0.012`,
  `0.012 / 0.007 / 0.007`, `0.012 / 0.006 / 0.005`. Against `fast`, `adaptive`
  wins by `+5.4 dB` (medium) and `+6.3 dB` (high) PSNR, `−40 %/−55 %` depth MAE
  and `−3.4 %/−11 %` Chamfer (paired Wilcoxon `p = 0.002`), but is *slightly
  worse* at low overlap (`−0.8 dB`, n.s.) where it has almost nothing to correct.
  A striking side observation: the fast renderer over-rates its own parameters
  by ~`3 dB` (its own image vs the oracle-evaluated image), whereas the adaptive
  path is nearly unbiased (`0.6 dB`).
- **Decision: no-go for the "visibility-certified" framing; a narrowed
  conditional go for overlap-aware adaptive compositing.** The certificate claim
  fails and the exact path is not sparse (25–64 % of rays). 5 of the 6 CUDA
  entry conditions are met, so the useful next step is a *narrowed* CUDA
  prototype (adaptive compositing as an accuracy/compute trade-off) after fixing
  the sparsity of the fallback on dense clusters, not a certified-renderer
  paper.

---

## Research Question

1. Under which overlap conditions does EGGS-style per-primitive compositing
   differ measurably from a mixed surface/volume path integral?
2. Can an analytic pairwise colour-swap bound predict that error, i.e. is it a
   conservative certificate?
3. Does a local (component-wise) exact correction remove the error, and at
   which expensive-ray fraction?
4. Does the renderer error matter for small-scale inverse optimisation?
5. Which of the conclusions are diagnostic only, and what should be done next?

---

## Implementation Details

### Code and data model

`src/eggs_proto/` implements, in dependency order: `types.py` (validated
dataclasses `Ray`, `Gaussian3D`, `Surfel2D`, `SurfaceEvent`,
`RayGaussianParameters`, `OverlapEdge`, `CompositingResult`, `Scene`,
`GroundTruth`), `camera.py` (pinhole camera), `gaussian_math.py` (float64
closed forms), `intersections.py`, `render_core.py` (batched torch engine),
`eggs_renderer.py`, `oracle_renderer.py` (batched oracle **and** an independent
SciPy adaptive-quadrature reference), `adaptive_renderer.py`,
`overlap_graph.py` (NumPy per-ray diagnostics), `risk_certificate.py`,
`metrics.py`, `losses.py`, `optimization.py`, `buffers.py`, `io_utils.py`,
`phase0_checks.py`.

### Opacity convention (opacity enters the density exactly once)

Opacity is **not** applied as a separate factor in any renderer. It is folded
into the peak density (`A_peak = -log(1-opacity)/(sqrt(2 pi) ref_len)`), so
`Gaussian3D.ray_parameters().amplitude` (NumPy path) and
`SceneTensors.amp`/`st.peak_density()` (torch path) already carry it. Therefore
the oracle's `int sigma dt` on a central ray is exactly `-log(1-opacity)`, the
fast path's alpha is exactly `1 - exp(-int sigma) = opacity`, and both
transmittances are `1 - opacity` — one application, not two. Consequences that
were verified numerically (`tests/test_opacity_convention.py`, 5 regression
tests):

* an `opacity = 0` Gaussian contributes exactly zero weight in **all three**
  renderers, including when it overlaps a fully opaque neighbour (fast and
  oracle weights `0.0`, `T < 1e-5`);
* a zero-opacity volume does not attenuate a surfel (all renderers reduce to the
  analytic surfel-only result `alpha = 0.6`);
* with zero interval overlap the fast-vs-oracle **colour** error is
  `3e-8…1e-6` for every opacity in `{0, .1, .3, .5, .7, .9, .99}` and the
  transmittance error is `< 5.6e-17` — i.e. it does *not* grow with opacity;
* the only fast-vs-oracle quantity that grows monotonically with opacity is
  **depth** (`+0.0036` at `op=0.1` → `+0.123` at `op=0.99` for the 20σ-gap
  ladder), which is the documented centroid-vs-emission-moment convention
  (Failure Case 3), not an opacity leak.

A fix that multiplied the oracle amplitude by opacity again would double-count
it (oracle would become systematically darker than fast) and would break the
zero-opacity identity above.

Every 3D Gaussian contributes, along a ray,
`sigma(t) = A exp(-(t-mu)^2/(2 beta^2))` with
`beta = 1/sqrt(d^T S^-1 d)`, `mu = -b/a`, `A = A_peak exp(-q_min/2)` and
`A_peak = -log(1-opacity)/(sqrt(2 pi) ref_len)`. That convention makes the
per-ray alpha of a central ray along the longest axis equal to the stored
`opacity` exactly, which is what the alpha sweep needs. Surfel2D enters as a
zero-thickness surface event with `alpha = opacity * exp(-r^2/2)` (`r` in the
tangent frame); the finite-thickness mode returns an interval but is not used in
the first version.

### Renderers

- **fast (EGGS-style baseline).** Per-primitive alpha
  (`alpha_i = 1 - exp(-int sigma_i)` over the full line, as in 3DGS/EGGS),
  ordering by centre depth, front-to-back blend. Cost `O(primitives/ray)`.
- **oracle.** `T(t) = exp(-int_-inf^t sum sigma) * prod_{t_k<t}(1-alpha_k)` with
  exact erf-based optical depth, and the emission integral by Gauss-Legendre
  quadrature on panels placed at the ray ends, at every surface event, and at
  `mu +- {1,2,3,4,5} sigma` of every primitive. float64, records sample counts.
- **adaptive.** Effective `mu +- 3 sigma` intervals -> overlap graph ->
  connected components (exact 1-D interval sweep, not a matrix closure) ->
  per-component risk -> risky components are integrated locally and exactly over
  their own segment of the ray with prefix/suffix transmittance; the rest use the
  fast path. Volume mass outside a component's segment is added back
  analytically with the boundary transmittance. Per-ray outputs include the
  expensive flag, component counts and quadrature samples.

### Determinism and logging

All RNG is seeded (`numpy.random.default_rng`, `torch.manual_seed`); every
experiment reads its parameters from `configs/*.yaml`; every run writes
`results/logs/<exp>/config_and_env.json` (config, python/torch versions, CPU,
git commit, timestamp) and `summary.json`. `run_all.ps1` reproduces everything.

---

## Baselines

| name | definition | reference |
|---|---|---|
| `fast` | EGGS-style sorting + alpha blending, full-line per-primitive alpha | representation/baseline from EGGS (arXiv 2512.02932); no EGGS code exists, so this is an independent re-implementation of its *semantics* |
| `oracle` | float64 mixed surface/volume path integral (+ SciPy adaptive reference for cross-check) | defines ground truth in every experiment |
| `adaptive` | overlap-graph component dispatch, local exact integral for risky components | new in this prototype |

EGGS' official repository has no released code (README "code coming"); nothing
here depends on it. DP-GES (depth peeling for surfel+Gaussian) is cited as prior
art and is **not** claimed as a contribution.

---

## Oracle Definition

```
T(t) = exp(-int_{-inf}^{t} sum_i sigma_i(s) ds) * product_{k: t_k < t} (1 - alpha_k)
C    = int T(t) (sum_i sigma_i(t) c_i) dt + sum_k T(t_k^-) alpha_k c_k
depth = [int t T sum sigma dt + sum_k t_k T(t_k^-) alpha_k] / [int T sum sigma dt + sum_k T(t_k^-) alpha_k]
normal = normalise(sum_k T(t_k^-) alpha_k n_k)
```

The final transmittance is `exp(-sum_i int sigma_i) product_k (1-alpha_k)`.
Tolerances: panels at `mu +- {1,2,3,4,5}sigma`, 6 Gauss-Legendre nodes per
panel (Phase 1–2) or `{1.5,3,5}sigma` with 6 nodes (Phase 3, for speed), float64
throughout. Validation against SciPy `quad` (epsabs 1e-13): worst colour error
`3.3e-8`, depth `6e-8`, transmittance `5.6e-17` (`phase0_tests.json`).
Quadrature sample counts are recorded per ray
(`n_samples`); Phase 1 averages `553` samples/ray for a 2–8 primitive ladder,
Phase 2 averages `620` samples/ray at 32×32/64×64 with 5–15 primitives.

---

## Risk Certificate

Pairwise score (protocol §6): `Delta_C_ij = T_i alpha_i alpha_j (c_i - c_j)`,
`B_r = sum_{(i,j) in E_r} |Delta_C_ij| (1 + lambda_overlap normalized_overlap_ij)`,
edges only for positive-length interval overlap (or a surface event inside a
volume interval), `lambda_overlap = 1`.

Measured on 3080 Phase-1 rays (`results/tables/phase1_n_primitives.csv`,
`phase1_measured_overlap_bins.csv`):

| quantity | all rays | rays with error > 1e-6 |
|---|---|---|
| coverage `risk >= error` | 92.5 % | **84.2 %** |
| under-estimate fraction | 59.8 %* | **15.8 %** |
| median risk / error | 0.0* | **31.1** |
| Spearman(risk, error) | 0.86 | 0.67 |

\* inflated by exact-zero error rays where risk is also zero; the right column is
the honest one.

Per overlap bin the correlation survives (Spearman 0.62–0.69, coverage 79–100 %),
so the score is *ordered* correctly but neither tight nor conservative. **It is
a heuristic router, not a certificate** (protocol §8.3). Concretely: it
under-estimates on 15.8 % of the rays that actually have error, and over-estimates
by ~30× in the median case, mainly because `alpha_i alpha_j |c_i-c_j|` counts a
pair as fully interacting even when the intervals barely overlap.

---

## Phase 1 Results

Setup: 2/4/8-primitive ladders along one ray, 154 parameter groups × 20 seeds =
3080 rays. Factors: interval overlap ratio `{0, .25, .5, 1}`, alpha `{0.3, .7}`,
colour difference `{0.2, 0.8}`, composition `{volumes, mixed, surfaces}`, plus a
gap sweep (`1–6 sigma`, heterogeneous widths). Oracle panels/nodes as above.

| measured overlap | n | fast colour err. | adaptive colour err. | fast depth err. | adaptive depth err. | fast T err. | expensive rays |
|---|---|---|---|---|---|---|---|
| 0 – 0.1 | 2055 | 0.0037 | 0.00002 | 0.0110 | 0.0094 | 0.0 | 7.0 % |
| 0.1 – 0.35 | 11 | 0.0006 | 0.0001 | 0.0166 | 0.0077 | 0.0 | 81.8 % |
| 0.35 – 0.7 | 294 | **0.1094** | **0.0000** | 0.0512 | 0.0072 | 0.0 | 72.8 % |
| 0.7 – 0.95 | 0 | – | – | – | – | – | – |
| 0.95 – 1.0 | 720 | 0.0602 | 0.00001 | 0.0473 | 0.0023 | 0.0 | 91.8 % |

(Errors are per-ray colour L2 norms for the fast/adaptive-vs-oracle difference;
`T err.` is `|T_fast - T_oracle|` and is exactly zero because both paths use
full-line optical depths.)

Composition split (`phase1_composition.csv`): surfaces-only is exact for every
renderer (0.0 error, 0.0 depth error, gradient cosine 1.0); volumes are the
worst (`fast` colour 0.045, depth 0.042); mixed volumes+surfels sit in between
(`fast` colour 0.034, depth 0.027, adaptive colour 4e-5, adaptive depth 0.013).

Gap sweep (heterogeneous widths, `fast` colour L2): 1σ `0.0459`, 2σ `0.0104`,
3σ `0.0020`, 4σ `2.4e-4`, 6σ `2.0e-6` — a monotone, systematic decay with the
centre-depth gap, which is exactly H1.

Gradient agreement with the oracle (`grad_cos_*` columns):

| block | fast (volumes / mixed / surfaces) | adaptive (volumes / mixed / surfaces) |
|---|---|---|
| appearance (opacity, colour) | 0.948 / 0.968 / 1.000 | 0.999 / 0.9997 / 1.000 |
| geometry (centre, scale, normal) | 0.475 / 0.834 / 1.000 | 0.663 / 0.948 / 1.000 |

The geometry gap is *not* only overlap: the fast path reports the alpha-weighted
centroid of centre depths while the oracle reports the emission first moment, so
even an *isolated* Gaussian already has a depth difference (fast − oracle):
`+0.0045` at opacity 0.1, `+0.029` at 0.5, `+0.155` at 0.99 (fixed `mu = 2.0`,
`beta = 0.15`), while its colour error stays ≤ `7e-5` and its transmittance
error is `0`. In the ladders this shows up as a zero-overlap depth floor of
`0.026` (volumes) / `0.019` (mixed). Volume-only scenes therefore have the
weakest geometry-gradient agreement (0.475 for fast, 0.663 for adaptive).
Appearance gradients, which are what the colour/compositing bias mostly affects,
agree to ≥ 0.95 for mixed scenes and ≥ 0.999 for the adaptive path.

Budget: adaptive uses `315` quadrature samples/ray on average versus `553` for
the oracle (it is cheaper than the oracle because cheap components are not
integrated), against `0` for the fast path.

---

## Phase 2 Results

Setup: five scene families × 50 random instances × `32×32` and `64×64`
(1000 rendered comparisons per renderer), camera FOV 40°, float64 oracle.

| family | fast RGB MSE | adaptive RGB MSE | fast depth MAE | adaptive depth MAE | fast normal err. (°) | adaptive normal err. (°) | expensive rays |
|---|---|---|---|---|---|---|---|
| two parallel surfaces | 0 (exact) | 0 | 0 | 0 | 0 | 0 | 0 % |
| crossed sheets | 0 (exact) | 0 | 0 | 0 | 0 | 0 | 0 % |
| surfel over volume | 6.1e-5 | 5.8e-7 | 2.0e-3 | 3.3e-4 | 0.0031 | 0.0005 | 33.0 % |
| volume over surfel | 3.4e-4 | 4.5e-5 | 1.1e-2 | 2.1e-3 | 0.0023 | 0.0200 | 29.5 % |
| near-depth cluster | 2.9e-4 | 1.4e-7 | 1.2e-2 | 5.5e-4 | 0.068 | 0.0015 | 63.7 % |
| **all** | **1.13e-4** | **9.0e-6** | **4.97e-3** | **5.95e-4** | **0.0103** | **0.0046** | **25.2 %** |

Coverage/alpha error (`|(1-T_pred) - (1-T_oracle)|`) is `0` in every case —
consistent with the Phase-1 observation that transmittance is exact by
construction and is *not* the failure mode. The five classes show the expected
split: surfaces-only cases are exact for the fast path (the depth order is
unambiguous), and the error appears only where 3D volume intervals overlap each
other or with surface events. One metric regresses: in `volume_over_surfel` the
adaptive normal error is *worse* than the fast one (`0.0200°` vs `0.0023°`),
because the surface-weighted normal is recomputed from local integration only on
risky components and the mixture of cheap/exact normals across neighbouring rays
is less consistent than the fast path's uniform convention. The other three
volume-involving families improve by `2.6×`–`45×`. Camera paths (horizontal and vertical, 9 frames)
show no measurable popping penalty: the fast renderer's frame-to-frame jump is
`1.009×` the oracle's and the adaptive `1.002×`, while the mean jump itself is
dominated by the camera motion (`0.0305`).

---

## Phase 3 Results

Setup: 100 primitives (70 volume Gaussians + 30 surfels, fraction fixed — no
type exchange), camera 16×16 at 20° half-FOV, 20 Adam iterations, identical
learning rates/weights/initialisation for the three renderers, 3 overlap levels
× 10 seeds × 3 renderers = 90 runs, 0 diverged. Ground truth = oracle render of
the target scene; **all reported parameter qualities are measured by re-rendering
the optimised scene with the float64 oracle**, so they are renderer-independent.

| level | renderer | PSNR↑ | depth MAE↓ | normal err.↓ (°) | Chamfer↓ | transmittance MAE↓ | train s |
|---|---|---|---|---|---|---|---|
| low | fast | 36.50 ± 1.54 | 0.0130 | 5.30 | 0.0694 | 0.0211 | 0.65 |
| low | oracle | **38.95 ± 1.10** | **0.0117** | 5.37 | **0.0684** | **0.0207** | 4.99 |
| low | adaptive | 35.73 ± 2.00 | 0.0138 | 5.28 | 0.0713 | 0.0220 | 24.66 |
| medium | fast | 32.71 ± 1.42 | 0.0119 | 4.75 | 0.0563 | 0.0186 | 0.53 |
| medium | oracle | **39.23 ± 1.13** | **0.0067** | **4.64** | **0.0532** | **0.0180** | 4.29 |
| medium | adaptive | 38.10 ± 1.20 | 0.0071 | 4.92 | 0.0543 | 0.0180 | 15.26 |
| high | fast | 32.38 ± 1.58 | 0.0124 | **4.35** | 0.0525 | 0.0207 | 0.50 |
| high | oracle | 38.97 ± 1.06 | **0.0052** | 4.14 | **0.0465** | **0.0173** | 3.87 |
| high | adaptive | **38.72 ± 1.22** | 0.0056 | 4.36 | 0.0470 | 0.0178 | 13.51 |

Paired `adaptive` vs `fast` (same seeds, Wilcoxon signed-rank, n = 10,
`results/tables/phase3_paired_tests.csv`):

| level | ΔPSNR | Δdepth MAE | ΔChamfer | p (PSNR / depth / Chamfer) |
|---|---|---|---|---|
| low | −0.77 dB | +6.1 % | +2.8 % | 0.49 / 0.85 / 0.32 (n.s.) |
| medium | **+5.39 dB** | **−40.1 %** | **−3.4 %** | 0.002 / 0.002 / 0.037 |
| high | **+6.34 dB** | **−55.2 %** | **−11.0 %** | 0.002 / 0.002 / 0.002 |

Reading of the numbers:

- **Renderer error is a real optimisation error.** `fast`-trained parameters are
  2.5–6.6 dB worse (oracle-evaluated) than `oracle`-trained ones at every
  overlap level, and 40–55 % worse in depth. This contradicts the "renderer
  error is cosmetic" prior and is the strongest positive signal of the study.
- **The fast renderer is self-consistent but wrong about itself.** Its own
  rendered image scores `35.34 dB` at high overlap while the same parameters
  score `32.38 dB` when rendered by the oracle (−2.96 dB). The adaptive renderer
  shows only a −0.63 dB gap, i.e. its training objective is almost aligned with
  the true renderer (oracle −0.0 dB by definition).
- **The adaptive gain appears only where the overlap actually is.** Medium/high
  overlap: +5.4/+6.3 dB over fast, depth and Chamfer improve significantly.
  Low overlap: no gain (−0.8 dB, not significant) — with almost no risky
  components the adaptive path is essentially the fast path plus a piecewise
  routing discontinuity, which costs a little gradient quality
  (adaptive-vs-oracle gradient cosine drops to 0.896 ± 0.141 at low overlap vs
  0.953/0.945 at medium/high; fast-vs-oracle is 0.989/0.953/0.914).
- **Normal error does not improve** (4.1–5.4° everywhere): surfel normals are
  under-weighted in the loss (0.05) and the jittered initial normals are not
  recovered by any renderer, so normal quality is not a renderer discriminator
  here.
- **Gradient statistics are comparable** (mean gradient norm 0.077–0.113 per
  iteration, std 0.017–0.030; per-primitive opacity-gradient dispersion was
  numerically negligible ~1e-10 and is therefore uninformative).
- **Cost (CPU, float64, 256 rays, 20 iterations):** fast `0.5–0.65 s`,
  oracle `3.9–5.0 s`, adaptive `13.5–24.7 s`. These are replay/training costs on
  CPU and are not extrapolated to GPU FPS. Adaptive is ~3× cheaper than the
  oracle per render but ~25× more expensive than the fast path here, because
  half the rays need the local exact path.
- **Stability:** no run diverged. Opacity stayed in range (final mean 0.63 in
  every configuration) and the clamped parameterisation (scale ≤ 0.50,
  centre ≤ ±6) kept primitives valid throughout.

---

## Statistical Analysis

- Every group has ≥ 10 (Phase 3, popping, budget) or 20 (Phase 1) seeds; all
  figures show means with std bands or paired scatter, never a single seed.
- Phase 1/2 summaries report mean, std and percentile-bootstrap 95 % CIs
  (`metrics.bootstrap_ci`, 2000 resamples); the Parquet records keep every
  seed so the tables can be recomputed.
- Phase 3 compares `adaptive` against `fast` per seed with a paired Wilcoxon
  signed-rank test (`results/tables/phase3_paired_tests.csv`); all reported
  Phase-3 means come with a sample std over 10 seeds, and the significant
  differences (`p = 0.002`) are far below the 0.05 level while the low-overlap
  differences are explicitly marked as not significant.
- Phase 3 evaluates parameters with a *different* renderer (the oracle) from the
  one used for training, and reports the training-renderer-evaluated PSNR next to
  it, so renderer self-consistency cannot inflate the conclusion.
- The certificate analysis is repeated on the subset with non-negligible error
  (error > 1e-6) because zero-error rays make the raw ratio statistics
  degenerate (the median ratio of 0.0 in the "all rays" column is an artefact of
  0/0.05 cases).

---

## Failure Cases

1. **Certificate under-estimates on 15.8 % of non-trivial rays** (coverage
   84.2 %), while over-estimating by ~30× in the median — so "conservative
   certificate" is the wrong description.
2. **Expensive-ray fraction is large** where overlap is large (Phase 1: 64–92 %
   at strong overlap; Phase 2 near-depth cluster: 63.7 %; Phase 3 cluster
   scenes: ~55 %). The local exact path is not sparse there.
3. **Depth convention is a separate error source.** The fast path's depth is the
   alpha-weighted centroid of centre depths; the oracle reports the emission
   first moment, which self-attenuation pulls toward the camera. An isolated
   Gaussian already shows `+0.0045…+0.155` depth difference depending on
   opacity, so depth comparisons confound compositing bias with convention
   (zero-overlap floors: 0.026 volumes, 0.019 mixed).
4. **Surface-only crashes are absent.** Two parallel surfaces and crossing
   sheets are bit-exact versus the oracle (MSE = 0), so this prototype says
   nothing about them — only about volume-involving overlaps.
5. **The adaptive gain disappears at low overlap.** Low-overlap Phase 3 gives
   `−0.77 dB` (n.s.) versus fast: with few risky components the adaptive path
   behaves like the fast path plus a piecewise routing discontinuity, and the
   adaptive-vs-oracle gradient cosine drops to `0.896 ± 0.141`. The benefit is
   conditional on overlap intensity, not universal.
6. **Normal error is not a renderer discriminator here** (4.1–5.4° for all three
   renderers at every level); the surfel-normal loss weight (0.05) is too small
   for normals to be recovered within 20 iterations, so this metric is
   inconclusive rather than negative.
7. **Popping is not measurable** in this setup; the frame-to-frame change is
   dominated by camera motion, so popping contributes no evidence either way.
8. **Renderer self-consistency hides error.** The fast renderer's own image
   over-rates its parameters by ~`3 dB` relative to the oracle-rendered image, so
   a renderer-error study that evaluates with the same renderer it trains with
   would have concluded "no problem" — the oracle cross-check is essential.
9. Numerical pitfalls found and fixed during development (all now regression
   tested): surface-event transmittance must use `T(t_k^-)` (excluding the
   event itself) while quadrature panels starting at the event must include it;
   quadrature panels must tile the *whole* ray so truncation cannot masquerade
   as compositing error; a `where`-masked `0 * inf` inside the adaptive path
   silently produced NaN geometry gradients; `torch.clamp(min=inf, max=-inf)`
   on empty segments produced NaNs.

---

## Go or No-Go Decision

Conditions from protocol §8.1/§12:

| condition for CUDA | status | evidence |
|---|---|---|
| 1. EGGS error rises systematically with overlap | **yes** | gap sweep 0.046 → 2e-6; Phase 2 families 0 → 3.4e-4 MSE |
| 2. risk score correlates with real error | **yes** | Spearman 0.86 all / 0.67 non-trivial |
| 3. risk score is a *conservative* certificate | **no** | coverage 84.2 % on non-trivial rays, 15.8 % under-estimates |
| 4. adaptive beats fast at the same expensive-ray budget | **yes** | 3–12× lower MSE at 25–33 % expensive rays; Phase 3 +5.4/+6.3 dB |
| 5. Phase 3 improves ≥ 1 geometric and ≥ 1 appearance metric with adaptive | **yes** at medium/high overlap | PSNR +5.4/+6.3 dB, depth −40/−55 %, Chamfer −3.4/−11 %, p = 0.002 |
| 6. exact path concentrated on a few rays | **no** | 25–64 % (up to 92 % in the fully-overlapping Phase-1 bin) |
| 7. adaptive gradient direction agrees with oracle | **yes, mostly** | appearance ≥ 0.999, geometry 0.66–0.95; Phase-3 init cosine 0.90–0.95 |

**Decision: NO-GO on the "visibility-certified" method claim; conditional GO on a
narrowed adaptive-compositing prototype.**

- The two conditions that fail are exactly the ones that carry the paper's
  novelty: the analytic pairwise bound is not a certificate (§8.3 — it must be
  downgraded to a *heuristic router*), and the exact path is not sparse (§8.4 —
  the "local fallback" touches 25–64 % of rays, so it is a *global-ish* correction
  disguised as a local one).
- Everything else holds and is statistically solid at 10 seeds: overlap-driven
  error, correlation of the router with the error, renderer accuracy gains at
  moderate cost, and — for the first time in this study — a statistically
  significant *optimisation* gain (appearance **and** geometry) from the adaptive
  renderer at medium/high overlap.
- The pause conditions are therefore only partially triggered: Phase 3 does show
  a gain (so §8.2 "diagnostic-only" does **not** apply), and the oracle/adaptive
  gradients agree; but the "sparse fallback" premise of the original pitch does
  not survive. The original framing (certified, sparse, local) is dead; the
  underlying mechanism (overlap-aware exact compositing) is alive.

Three outcomes are therefore recorded explicitly:

1. **Renderer error is real and structured** — not a numerical accident, and
   not only a depth-convention artefact (colour error alone reaches 0.18 in the
   1-D sweep and 3.4e-4 MSE in 2-D).
2. **Overlap-aware correction works but is not cheap** — it buys 3–12× accuracy
   and up to +6 dB optimisation quality for 25–64 % of the rays.
3. **The certificate line is closed** — the analytic bound is a router, and the
   report must not claim provable error control.

---

## Recommended Next Step

1. **Do not build the "certified" CUDA renderer.** Retire the certificate
   framing; keep the router only as a heuristic.
2. **Make the fallback sparse before any CUDA work** (protocol §8.4). The
   measured 25–64 % expensive fraction comes from (a) routing on
   `mu +- 3 sigma` intervals, which merge a dense cluster into one huge
   component, and (b) a single global risk threshold. Two concrete steps:
   * component-level splitting of large clusters into depth sub-bands so a
     single cluster does not force whole-region exact integration;
   * per-ray budget allocation (route the highest-risk components until a
     per-ray sample budget is exhausted) instead of a global threshold.
   Re-run Phase 2/5 with the same harness; target ≤ 10 % expensive rays at
   comparable MSE.
3. **If a cheap renderer-side fix is preferred**, replace the full-line
   per-primitive alpha with interval-truncated alpha plus an overlap-normalised
   ordering term; this attacks the fast-path bias directly (colour error 0.18 →
   ?) without any routing.
4. **Follow protocol route 2 in parallel**: treat the 2D surfel as a
   finite-thickness continuous density family (`sigma_perp → 0`) so compositing
   order, type switching and gradients are continuous by construction — Phase 3
   shows accurate rendering is worth up to +6.6 dB of parameter quality, so a
   smooth surface/volume field is the more durable research bet than patching
   the renderer with local corrections.
5. Only after step 2 (or 3) demonstrates a sparse, quality-preserving fallback
   should a GPU comparison against 3DGS/2DGS/EGGS be attempted — and the claims
   must be limited to "accuracy/compute trade-off", not "error certification".

---

## Reproducibility Information

- Environment: Python 3.12.13, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2,
  torch 2.15.0+cpu, CPU-only (AMD Ryzen 5 5600, 6 cores/12 threads), Windows.
  Exact versions and the git commit are stored in every run's
  `results/logs/<exp>/config_and_env.json`.
- Commands:

```
python -m experiments.exp00_phase0_tests
python -m experiments.exp01_1d_overlap --config configs/exp01.yaml
python -m experiments.exp02_2d_synthetic --config configs/exp02.yaml
python -m experiments.exp03_camera_path --config configs/exp03.yaml
python -m experiments.exp04_tiny_optimization --config configs/exp04.yaml
python -m experiments.exp05_budget_sweep --config configs/exp05.yaml
python -m experiments.exp06_analysis
```

- Artifacts: `results/logs/phase0_tests.json` (Phase-0 contract),
  `results/raw/phase1_records.parquet` (3080 rays), `phase2_records.parquet`
  (1000 comparisons), `phase3_records.parquet`, `phase3popping_records.parquet`,
  `phase5_budget_records.parquet`; tables and figures in `results/tables/`,
  `results/figures/`; headline numbers in
  `results/tables/headline_numbers.json`.
- Determinism: seeds are fixed per group (`seed_base + k*7919 + group*131` for
  Phase 1, etc.) and recorded in each record; re-running a config reproduces the
  tables bit-for-bit on the same platform.
- **Not run:** Phase 4 (real primitive replay) — optional in the protocol, and
  no released EGGS/2DGS/3DGS primitive dump is available in this workspace.
  CPU wall-clock times are reported only as replay/training cost; they are never
  extrapolated to GPU FPS.
