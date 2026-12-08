# Continuous Surface-Volume Gaussian Follow-up Report

**Version:** v0.5 (fifth round, Route B paper-strengthening)
**Prototype:** `eggs_cpu_proto/` (CPU, float64 reference, no official EGGS code)
**Manuals:** `docs/continuous_surface_volume_followup_experiment_manual.md` (v0.2),
`docs/deepseek_continuous_surface_volume_followup_execution_prompt.md`
**Previous report:** `reports/continuous_surface_volume_gaussian_report.md` (v0.4)

Facts, inferences and open hypotheses are labelled separately.  All quality
numbers are re-evaluated with the exact renderer; CPU wall-clock is never
translated into GPU FPS.

---

## Executive Summary

Two bottlenecks were tested: the fast-vs-exact **training-renderer** gap and the
**appearance gap** against a strong FixedSurface baseline.  Six phases (31-36)
plus a supplementary confound check were run with the same optimiser, loss and
initialisation; every quality number is re-evaluated with the exact renderer;
145 unit tests pass; no GPU claim is made.

1. **The training-renderer gap is closed, and the cause is now measured.**  The
   fast path's inconsistency grows with scene size (colour error
   2.0e-3/6.0e-3/1.9e-2 and gradient cosine 0.998/0.928 at 100/500 primitives,
   alpha error 3.3e-3 at 2000 primitives), while an 8-node panel profile
   reproduces the exact renderer to 1.4e-7 colour and gradient cosine 1.0000 at
   6.7x the cost.  The quality/cost knee is at **6 nodes** (cos 0.99897,
   6 samples/ray); 4 nodes is *worse than fast* in the gradient (cos 0.79).
2. **A 6-node fixed panel renderer as the trainer closes the v0.4 gap.**
   ContinuousThickness+constant goes from **47.36 dB (fast trainer)** to
   **51.89 dB (panel-6 trainer)** (+4.53 dB, p = 6.1e-5), 2.98 s -> 35.36 s per
   100-iteration run (**11.9x**).  The panel-6 trainer matches the honest
   exact-renderer trainer (49.84 vs 49.78 dB) at ~5x lower cost, so the
   fast-vs-exact gap is effectively zero.
3. **Under one training renderer the continuous model is ahead.**
   Panel-6 trainer: ContinuousThickness+constant 51.89 dB vs
   FixedSurface+constant 49.14 dB (**+2.75 dB**, p = 0.0006), and +1.91 dB over
   the best fast-trained FixedSurface (49.98).
4. **The appearance branch is a negative result.**  SH1 costs **-1.35 dB** and
   SH2 **-2.83 dB** versus the constant branch (+900/+2400 parameters at 100
   primitives), and SH1 also costs 1.64 dB on FixedSurface.  The manual's
   failure clause "the appearance branch only adds parameters, not
   representational benefit" is triggered; the appearance parity above comes
   from the renderer, not from SH.
5. **Geometry supervision is nearly free in PSNR.**  depth supervision buys a
   17x depth improvement (0.0385 -> 0.0022 MAE) for -0.29 dB (n.s.), the normal
   term buys 3.2x (7.76 -> 2.40 deg) for another -0.11 dB (n.s.); the
   frequency-decoupled term is a no-op (+0.13 dB, p = 0.46).  The four regimes
   form a clean Pareto curve instead of one best point.
6. **Scale does not rescue fast training.**  With 500 primitives and 20-500
   iterations the continuous model beats the discrete baselines (+1.5..+3.3 dB
   over FixedVolume, +1.5..+1.8 dB over HardTypeExchange at 500p/100 it) but
   still trails FixedSurface (-0.93 dB at 500p/16x16, -2.47 dB at 500p/32x32),
   and at 100p/16x16 it *degrades* from 44.21 dB (100 it) to 44.02 dB (500 it)
   while FixedSurface rises to 49.42 dB - long training exposes the renderer
   inconsistency rather than fixing it.
7. **Phase 36 is `not_completed`** (no standard dataset, no released primitive
   dump); schema, conversion table, template and validator are delivered and no
   toy scene is substituted.  **LPIPS is unavailable offline** (no
   torchvision/lpips/weights); SSIM is computed locally.

**Verdict (see Go or No-Go):** renderer consistency is a real, quantified
contribution and passes the manual's 8.1 criteria; the appearance branch does not
pass; the paper-level bar (standard data/replay, external baselines, GPU scale)
is still not met.  The honest framing is the manual's second statement: a
numerically stable continuous surface-volume parameterisation with consistent
differentiable rendering for geometry reconstruction, with appearance parity
available at ~12x training cost - not "geometry-appearance balanced".

---

## Changed Claim from v0.4

v0.4's claim was: *continuous thickness is numerically sound and beats the
discrete type bit, but the fast trainer costs it 1.1-3.2 dB against a strong
surface baseline, and exact training recovers +5.3 dB at 13.5x cost.*

What changed this round:

| v0.4 statement | v0.5 status | evidence |
|---|---|---|
| fast-exact training gap ~5.3 dB, unexplained mechanism | **closed to ~0 dB**; mechanism = fast-path colour/alpha/gradient inconsistency growing with overlap | Phase 31/32; panel-6 trainer 49.84 vs exact 49.78 dB |
| "exact renderer is the only way to recover the gap, 13.5x cost" | **a 6-node panel trainer recovers it at 11.9x the *fast* cost, ~5x cheaper than exact** | Phase 33b: +4.53 dB, 2.98 -> 35.36 s |
| continuous model trails FixedSurface in appearance | **reversed under one renderer** (+2.75 dB), still behind under fast training (-2.25 dB) | Phase 33b, Phase 33 grid16 |
| appearance gap needs an appearance branch | **refuted**: SH1/SH2 hurt (-1.35 / -2.83 dB) | Phase 33 |
| "geometry-appearance balanced" candidate framing | **not available**: appearance parity is renderer-driven and costs 12x training time | Go or No-Go |
| geometry advantage | preserved and improved (depth 0.0024 -> 0.0015 with the consistent trainer) | Phase 33b |

The claim therefore narrows from "balanced appearance/geometry" to
**"consistent differentiable rendering is what makes the continuous family
competitive, and it is a cost/quality trade that must be reported"**.

---

## Phase 31 Renderer Consistency

Run: `experiments.exp31_renderer_consistency --config configs/exp31.yaml`
(one high-overlap scene per size at 32x32, one seed, reference = 32-node exact
mode; gradients computed up to 500 primitives).

**Observed facts**

| profile | 100p colour | 100p grad cos | 100p wall | 500p colour | 500p grad cos | 500p wall | 2000p colour |
|---|---|---|---|---|---|---|---|
| fast | 2.02e-3 | 0.9977 | 0.06 s | 5.96e-3 | **0.9276** | 0.11 s | **1.91e-2** |
| fixed, 4 nodes | 4.82e-4 | **0.8276** | 0.29 s | 6.69e-4 | **0.5400** | 0.32 s | 5.01e-4 |
| fixed, 8 nodes | 1.41e-7 | 1.0000 | 0.40 s | 2.05e-7 | 1.0000 | 0.45 s | 1.59e-7 |
| fixed, 16 nodes | 7.69e-12 | 1.0000 | 0.85 s | 1.20e-11 | 1.0000 | 0.80 s | 1.33e-11 |
| adaptive, 8 nodes | 7.54e-11 | 1.0000 | 1.03 s | 8.85e-11 | 1.0000 | 1.11 s | 1.00e-10 |
| adaptive support, 16 | 1.20e-12 | 1.0000 | 2.16 s | 2.05e-12 | 1.0000 | 2.06 s | 3.73e-12 |
| quantile, 8 nodes | 1.04e-4 | 0.9775 | 0.67 s | 2.22e-4 | 0.7592 | 0.82 s | 4.55e-4 |
| adaptive_node, 8 | 7.54e-11 | 1.0000 | 1.06 s | 8.85e-11 | 1.0000 | 1.10 s | 1.00e-10 |

* The **fast path's inconsistency grows with scene size**: colour error
  2.0e-3 -> 6.0e-3 -> 1.9e-2 and alpha error 8.7e-7 -> 1.4e-4 -> **3.3e-3** for
  100 -> 500 -> 2000 primitives, and its gradient cosine at 500 primitives drops
  to **0.928**.  This is the mechanism behind the v0.4 fast-vs-exact training gap.
* A **6.7x more expensive panel profile (8 nodes, 3 panels)** reproduces the
  exact renderer to 1.4e-7 in colour and 1.0000 in gradient cosine at every
  tested size.  The alpha error of every panel profile is exactly 0.0: the
  panel optical depth is analytic, so only the colour integral needs quadrature.
* **4 nodes is worse than fast in the gradient** (cos 0.83 at 100p, 0.54 at
  500p) even though its colour is better: too few nodes under-resolve the panel
  that contains the peak.  Consistency is not monotone in node count.
* The **quantile panel scheme loses ~1% of the colour mass** (panels span
  +-2.576 sigma) and costs 1.4x the fixed scheme, so it is dominated.
  The 7-panel adaptive-support scheme reaches the same accuracy as fixed-8 but at
  2.6x the cost.
* Adaptive-node mode equals fixed-node-8 with adaptive support (same panels,
  same nodes) - reported as an implementation check, not as a separate method.

Figure: `results/figures/phase31_gap.png`.

---

## Phase 32 Fast Renderer Ablation

Run: `experiments.exp32_fast_renderer_ablation --config configs/exp32.yaml`
(90 profiles: node count 4/6/8/12/16 x 3 panel schemes x 3 tail modes x 2 dtypes,
at 100 and 500 primitives, 32x32; gradients at 100 primitives).

**Observed facts (100 primitives, float64)**

| scheme | nodes | colour error | grad cos | grad rel L2 | samples/ray | wall |
|---|---|---|---|---|---|---|
| fixed_sigma | 4 | 3.96e-4 | 0.7905 | 0.684 | 4 | 0.35 s |
| fixed_sigma | 6 | 1.32e-5 | 0.99897 | 4.5e-2 | 6 | 0.36 s |
| fixed_sigma | 8 | 1.20e-7 | 0.999999 | 1.0e-3 | 8 | 0.47 s |
| fixed_sigma | 12 | 0.0 | 1.000000 | 2.6e-6 | 12 | 0.63 s |
| fixed_sigma | 16 | 0.0 | 1.000000 | 3.0e-8 | 16 | 1.06 s |
| adaptive_support | 4 | 4.37e-6 | 0.999951 | 9.9e-3 | 9.3 | 0.62 s |
| adaptive_support | 8 | 0.0 | 1.000000 | 2.0e-7 | 18.7 | 1.22 s |
| quantile_support | 8 | 6.23e-5 | 0.980971 | 0.196 | 13.3 | 0.81 s |
| quantile_support | 16 | 1.51e-5 | 0.999893 | 1.5e-2 | 26.7 | 1.73 s |

* **Quality vs cost has a clear knee at 6-8 nodes.**  6 nodes gives
  cos = 0.99897 at 6x the fast cost; 8 nodes gives cos = 0.999999 at 8x;
  4 nodes is a trap (cos 0.79).  More nodes only buy numerically exact colour.
* **Tail correction is a no-op in the panel path** (`none` and `analytic` are
  bit-identical, 1.23e-7) because the panel transmittance is the analytic
  full-line integral.  `extended` (panels widened to +-12 sigma) is *worse*
  (5.94e-5) at fixed node count: wider panels need more nodes.  The tail knob
  therefore only matters for the **fast** path, where it recovers the mass
  outside `+-k sigma` (Phase 23/24 already showed that error).
* **float32** is usable but adds 8.2e-6 colour error (vs 1.2e-7 for float64 at
  8 nodes) and gives **no wall-clock gain on this CPU** - so the dtype knob is
  documented but not used for training.
* **quantile panels are dominated** at every node count (colour error >= 1.5e-5
  even at 16 nodes, because the truncated panel range drops the tails).
* Phase 32's automatic rule (colour < 1e-3, grad cos >= 0.99, sample ratio <= 12)
  selects **fixed_sigma / 6 nodes / tail none / float64**: cos 0.99897,
  colour 1.32e-5, 6 samples/ray.  This profile is used as the "consistent
  training renderer" in Phase 33's consistency arm
  (`results/logs/phase32_recommended_profile.json`).

Figure: `results/figures/phase32_pareto.png` (quality vs cost, and gradient
cosine vs cost).

---

## Phase 33 Appearance Branch

Run: `experiments.exp33_appearance_branch --config configs/exp33.yaml`
(770 runs: `grid16` 7 combos x 3 levels x 20/100 it x 10 seeds at 16x16;
`grid32` 3 combos x 5 seeds at 32x32; `consistency` 4 combos x 3 levels x 10
seeds; `oracle` OracleContinuous+SH1, high overlap, 10 seeds).  A supplementary
`experiments.exp33b_consistency_confound` re-measures the consistency effect with
the *constant* branch (5 seeds, 100 it) so the renderer and the appearance
branch are not confounded (45 runs, stored separately as `phase33b_*`).

**Observed facts: PSNR (exact-evaluated, 100 iterations, 16x16, 10 seeds)**

| method + appearance | PSNR | SSIM | depth MAE | normal deg | Chamfer | total params |
|---|---|---|---|---|---|---|
| FixedSurface + constant | **49.98** | 0.9998 | 0.0017 | 2.54 | 0.0269 | 1200 |
| ContinuousThickness + constant | 47.73 | 0.9996 | 0.0023 | 2.27 | 0.0262 | 1300 |
| ContinuousThickness + SH1 | 46.38 | 0.9995 | 0.0023 | 2.25 | 0.0264 | 2200 |
| ContinuousThickness + SH2 | 44.91 | 0.9993 | 0.0024 | 2.31 | 0.0266 | 3700 |
| FixedSurface + SH1 | 48.34 | 0.9996 | 0.0016 | 2.50 | 0.0270 | 2100 |
| FixedVolume + constant | 45.12 | 0.9994 | 0.0046 | 2.13 | 0.0284 | 1200 |
| HardTypeExchange + constant | 45.27 | 0.9993 | 0.0046 | 2.70 | 0.0275 | 1200 |

* **The appearance branch does not help.**  SH1 costs **-1.35 dB** and SH2
  **-2.83 dB** relative to the constant branch on the same model, for +900 and
  +2400 appearance parameters (300 -> 1200 -> 2700 at 100 primitives), and SH1
  also costs 1.64 dB on FixedSurface.  At 20 iterations the ordering is the
  same (FixedSurface 41.63, Continuous 41.57, +SH1 41.05, +SH2 39.74), and at
  32x32 Continuous+SH1 is 47.44 vs 48.31 constant.  On these constant-colour
  targets the SH parameters are pure over-parameterisation; the manual's
  failure clause "the appearance branch only adds parameters, not representational
  benefit" is triggered.
* **A more consistent training renderer closes the gap - and then some.**
  `consistency` arm: ContinuousThickness+SH1 trained with the recommended
  fixed-node-6 profile reaches **49.84 +/- 1.04 dB** vs **46.38 +/- 2.38 dB**
  with the fast training renderer (**+3.46 dB**), i.e. 0.14 dB *behind*
  FixedSurface+constant (49.98) - inside the manual's 0.5-1 dB target.  Its wall
  cost is 32.6 s vs 2.7 s per 100-iteration run (**12x**).
* **The confound check (constant appearance, 5 seeds)** isolates the renderer:
  ContinuousThickness+constant goes from **47.36 dB (fast)** to
  **51.89 dB (fixed-node-6)**, i.e. **+4.53 dB** for 2.98 s -> 35.36 s (**11.9x**),
  while FixedSurface+constant trained with the same profile reaches 49.14 dB.
  Under an identical training renderer the continuous model is therefore
  **+2.75 dB** ahead of the surface baseline and **+1.91 dB** ahead of the best
  fast-trained FixedSurface (49.98).  The SH branch is not what closes the gap;
  the renderer is.
* Geometry is preserved while appearance improves: depth MAE 0.0024 -> 0.0015,
  normal 2.37 -> 2.40 deg, Chamfer 0.0267 -> 0.0271 (equal).  Thickness does
  **not** collapse: median `h` 0.0224 -> 0.0112, `h_log_std` 0.22 -> 0.11,
  floor/cap fractions 0.0.  The better gradient lets the optimiser actually
  move `h` towards the surface-heavy target instead of freezing it.
* `OracleContinuous + SH1` (exact training) reaches 49.78 dB - the panel-6
  profile matches the exact renderer's training result (49.84 vs 49.78) at
  **169 s vs 32.6 s** per 100-iteration run, i.e. the consistency profile is
  ~5x cheaper than exact training for the same quality.
* 0 diverged runs, 0 NaN in all 770 + 45 runs.  **LPIPS is unavailable**
  (`torchvision`/`lpips` not installed, no pretrained weights offline); SSIM is
  implemented locally and reported for every run, LPIPS is recorded as a gap
  rather than substituted.

Figures: `results/figures/phase33_appearance_branch.png`,
`results/figures/phase33b_confound.png`.

---

## Phase 34 Geometry-Appearance Trade-off

Run: `experiments.exp34_geometry_appearance_tradeoff --config configs/exp34.yaml`
(ContinuousThickness + SH1, 16x16, 3 levels, 20/100 it, 10 seeds x 4 fixed loss
regimes = 240 runs; weights fixed in the config, no per-regime tuning).

**Observed facts (100 iterations, mean over 30 runs)**

| regime | PSNR | SSIM | depth MAE | normal deg | Chamfer | wall |
|---|---|---|---|---|---|---|
| photo only | **46.74** | 0.9995 | **0.0385** | 9.50 | 0.0294 | 2.81 s |
| photo + depth | 46.45 | 0.9995 | **0.0022** | 7.76 | 0.0267 | 2.88 s |
| photo + depth + normal | 46.34 | 0.9995 | 0.0023 | **2.40** | 0.0267 | 3.02 s |
| photo + depth + normal + freq | 46.48 | 0.9995 | 0.0023 | 2.38 | 0.0266 | 3.08 s |

* The Pareto curve is well behaved: **depth supervision buys a 17x depth
  improvement (0.0385 -> 0.0022) for 0.29 dB of PSNR**, and adding the normal
  term buys a 3.2x normal improvement (7.76 -> 2.40 deg) for another 0.11 dB.
  Chamfer follows depth (0.0294 -> 0.0267).
* The **frequency-decoupled view-consistency term** (weight 0.02) is a no-op
  in the ranking: +0.13 dB PSNR and -0.02 deg normal at the same cost.  It is
  therefore reported but not adopted.
* All four regimes converge (0 divergences, 0 NaN) and no single point dominates
  on both axes: the manual's "Pareto, not one best point" requirement is met by
  the table itself.

Figure: `results/figures/phase34_geometry_appearance_tradeoff.png`.

---

## Phase 35 Long-Scale Validation

Run: `experiments.exp35_long_scale_validation --config configs/exp35.yaml`
(100/500 primitives, 16/32/64 px, 20/100/500 iterations, 4 methods, SH1
appearance branch; cells state their own budget, so a reduced cell cannot
masquerade as a full-scale result).  CPU reductions are recorded in the config:
64x64 at 20 iterations only and for the decisive pair
(ContinuousThickness, FixedSurface); 500 iterations only for 100p/16x16;
500p/16x16 runs 20 and 100 iterations; 500p/64x64 is 20 iterations of the pair.

**Caveat (observed, not a bug):** this arm was configured with the SH1 branch
before Phase 33 established that the constant branch is best.  Within-cell
method comparisons are unaffected, but absolute PSNR is about 1.3 dB below what
a constant-branch sweep would give (Phase 33's paired delta).  A constant-branch
500-primitive sweep was not run because of the CPU budget; it is listed as a
limitation in the Statistical Analysis.

**Observed facts: PSNR (exact-evaluated, mean over seeds)**

| cell | level | it | Continuous | FixedSurface | FixedVolume | HardType |
|---|---|---|---|---|---|---|
| 100p 16x16 | high | 20 | 40.01 | 40.53 | 38.69 | 38.86 |
| 100p 16x16 | high | 100 | 44.21 | 47.36 | 41.29 | 41.91 |
| 100p 16x16 | high | 500 | 44.02 | **49.42** | 41.95 | 43.70 |
| 100p 16x16 | low | 100 | 48.76 | 49.53 | 47.22 | 46.47 |
| 100p 16x16 | low | 500 | 49.81 | 50.56 | 47.73 | 47.22 |
| 100p 32x32 | high | 100 | 44.53 | 48.37 | 41.72 | 42.39 |
| 100p 64x64 | high | 20 | 40.22 | 40.86 | - | - |
| 100p 64x64 | low | 20 | 41.90 | 41.87 | - | - |
| 500p 16x16 | high | 100 | 35.92 | 36.85 | 33.47 | 34.43 |
| 500p 32x32 | high | 100 | 36.13 | 38.59 | 32.82 | 34.36 |
| 500p 32x32 | low | 100 | 39.16 | 39.58 | 38.47 | 39.09 |
| 500p 64x64 | high | 20 | 34.90 | 35.04 | - | - |
| 500p 64x64 | low | 20 | 36.79 | 36.57 | - | - |

* **Long training does not help the fast-trained continuous model.**  At
  100p/16x16 high it moves 44.21 dB (100 it) -> **44.02 dB (500 it)** while
  FixedSurface moves 47.36 -> 49.42 dB.  This is the cleanest evidence that the
  v0.4 gap is a renderer-consistency problem rather than an undertrained
  optimiser: extra iterations let the *consistent* baseline converge and leave
  the inconsistent one where it is.
* Against the discrete representation the continuous model keeps its advantage
  at 500 primitives: 35.92 vs 33.47 dB (FixedVolume) and 34.43 dB
  (HardTypeExchange) at 500p/16x16/100 it, and 36.13 vs 32.82/34.36 dB at
  500p/32x32/100 it (+2.45..+3.31 dB and +1.49..+1.77 dB).
* Against the surface baseline the gap **shrinks with scale but does not
  vanish**: -3.15 dB (100p/16x16/100 it) -> -0.93 dB (500p/16x16), -3.84 ->
  -2.47 dB (32x32), and at 64x64/20 it the two are statistically equal
  (+0.23 dB low, -0.13 dB high, n=5).  Paired Wilcoxon: significant at 100p
  (high, p = 0.002) but not at 500p (n=5, p >= 0.06).
* Cost grows as expected and is reported per cell: 13.9 s (100p/16x16/500 it),
  29.3 s (500p/32x32/100 it), 33.2 s (500p/64x64/20 it) at the same iteration
  count for all four methods (within 20%).  Thickness stays off the bounds
  (floor/cap fractions 0.0), 0 divergences, 0 NaN in 620 runs.

Figure: `results/figures/phase35_scale.png`.

---

## Phase 36 Standard Replay

Run: `experiments.exp36_standard_replay --config configs/exp36.yaml`

**Status: `not_completed`.**  No standard dataset (DTU, Tanks&Temples,
Mip-NeRF360) and no released 2DGS / 3DGS / Vol3DGS primitive dump exists in this
offline workspace; the candidate globs resolve to zero files
(`results/raw/phase36_records.parquet` carries one `not_completed` row per
candidate asset, `results/tables/phase36_replay.csv`).

Delivered instead (no toy scene is substituted for standard data):

* `results/replay/standard_replay_schema.md` - the continuous-primitive schema
  plus an explicit **conversion table** for real dumps:
  2DGS/EGGS surfel -> `h = H_SURFACE`, `tau = Omega 2 pi s_u s_v`;
  3DGS Gaussian -> rotate the covariance, `n` = smallest axis, `h` = smallest
  scale; a fitted continuous model -> store the fitted `h` directly;
* `results/replay/standard_replay_template.npz` - zero-primitive template that
  validates with 0 schema errors;
* the v0.4 loader/validator (`continuous_replay.py`, 6 tests) re-used unchanged.

A real replay therefore fails on **assets**, not on code.  Fitting `h` from a
2DGS/3DGS dump is a modelling decision that would have to be fixed by the
dataset provider (the manual forbids inventing it), so Phase 36 remains the
largest open gap of the round.

---

## Statistical Analysis

**Seeds and paired designs.**  Phase 31/32 are deterministic single-scene
profile sweeps (no seeds; every cell is one render).  Phase 33 `grid16` uses 10
seeds x 3 levels (n = 30 per config), `grid32` 5 seeds x 3 levels (n = 15),
`consistency` 10 seeds x 3 levels (n = 30), `oracle` 10 seeds at high overlap
(n = 10).  Phase 33b uses 5 seeds x 3 levels (n = 15).  Phase 34 uses 10 seeds x
3 levels (n = 30 per regime).  Phase 35 uses 10 seeds at 100 primitives and 5
seeds at 500 primitives (n = 20 / n = 5 per cell-level).

**Paired Wilcoxon (same seeds, exact-evaluated PSNR)**

| comparison | delta (dB) | p | n |
|---|---|---|---|
| P33 grid16: Continuous+const vs FixedSurface+const | -2.25 | 2.6e-8 | 30 |
| P33 grid16: Continuous+const vs Continuous+SH1 | +1.35 | 1.3e-8 | 30 |
| P33 grid16: Continuous+SH1 vs Continuous+SH2 | +1.48 | 8.0e-8 | 30 |
| P33 grid16: FixedSurface+const vs FixedSurface+SH1 | +1.64 | 4.7e-7 | 30 |
| P33 consistency: panel-6 trainer vs fast trainer | +3.46 | 1.3e-7 | 30 |
| P33b confound: panel-6 vs fast, constant branch (continuous only) | +4.53 | 6.1e-5 | 15 |
| P33b confound: Continuous vs FixedSurface under the same panel-6 trainer | +2.75 | 6.1e-4 | 15 |
| P34: photo+depth vs photo-only | -0.29 | 0.15 | 30 |
| P34: +normal vs +depth | -0.11 | 0.72 | 30 |
| P34: +freq vs +normal | +0.13 | 0.46 | 30 |
| P35: Continuous vs FixedSurface, 100p/16x16/100 it (high) | -3.15 | 0.002 | 10 |
| P35: Continuous vs FixedSurface, 100p/16x16/500 it (high) | -5.41 | 0.002 | 10 |
| P35: Continuous vs FixedSurface, 500p/16x16/100 it (high) | -0.93 | 0.31 | 5 |
| P35: Continuous vs FixedSurface, 500p/32x32/100 it (high) | -2.47 | 0.0625 | 5 |

**95% bootstrap CIs** (2000 resamples, seed 7): P33 grid16 FixedSurface+const
49.98 [49.38, 50.61], Continuous+const 47.73 [46.79, 48.60], Continuous+SH1
46.38 [45.55, 47.21] - all separated.  P33b: fast 47.36 [46.15, 48.41],
panel-6 51.89 [51.28, 52.44], FixedSurface under panel-6 49.14 [48.07, 50.19] -
the panel-6 continuous interval does not overlap either baseline.  P34 depth
MAE: photo-only 0.0385 [0.0341, 0.0433] vs the three geometry regimes
0.0022-0.0023 [0.0021, 0.0024], i.e. the geometry gain is far outside the noise.

**Effect sizes.**  +4.53 dB (33b) and +3.46 dB (33 grid) for the consistent
renderer; -1.35/-2.83 dB for SH1/SH2; +2.75 dB for continuous over FixedSurface
under one trainer; depth MAE 17x, normal 3.2x for geometry supervision.

**Caveats.**
* Many comparisons were made (~25 family-wise); Bonferroni (p <= 0.002) keeps
  the Phase 33 appearance/consistency results and the 100p scale results, but
  *not* the 500p cells (n = 5); the Phase 33b confound (p = 6.1e-5) survives it.  The
  confound is additionally supported by its 95% CI separation.
* Phase 35 ran with the SH1 branch (see its caveat), so its absolute PSNR is
  ~1.3 dB below a constant-branch sweep; the method contrasts are unaffected.
* LPIPS is not available offline, so perception is reported through SSIM only.
* No standard dataset/replay means no cross-dataset generalisation claim.

---

## Failure Cases

Everything below was a real failure during this round, with the root cause and
the fix; all numbers in the report are from after the fixes.

1. **`np.erf` does not exist in NumPy 2.x.**  The tail-correction code crashed
   with `AttributeError: module 'numpy' has no attribute 'erf'`; replaced with
   `math.erf` (imported at module level).
2. **Missing `SQRT2PI` constant.**  The analytic-tail branch raised
   `NameError: SQRT2PI`; the constant now exists in the renderer's constants
   block (and is covered by the tests).
3. **Tail correction was double counting.**  The panel path's transmittance is
   the analytic full-line integral already, so adding analytic tails made the
   result *worse* (1.35e-4 vs 2.3e-5 colour error).  Fixed by making
   `tail_correction="analytic"` a documented no-op for the panel path; the tail
   test now measures the **fast** path (where the truncation really happens).
   Consequence: the tail knob is only informative for fast rendering, which the
   Phase 32 table states explicitly (`none` and `analytic` are bit-identical).
4. **float32 renders crashed with a dtype mismatch.**  The ray batch was
   float64 while the scene tensors were float32
   (`RuntimeError: expected scalar type Double but found Float`).  The renderer
   entry point now casts the batch to the tensor dtype, so every caller is
   dtype-safe (Phase 32's dtype rows run).
5. **`render_model` / `evaluate_model` were half-written.**  They referenced a
   non-existent renderer helper and a placeholder direction lookup; rewritten to
   build a `RayBatch` from the scene rays and reshape the buffers, with a
   regression test that the rendered model matches the renderer's own buffers.
6. **Chamfer O(N^2) memory and time blow-up.**  `evaluate_model` built an
   `(12000, 12000, 3)` difference array (3.4 GB) on every evaluation; the first
   Phase 33 run crawled (~7 s per run).  Fixed with a seeded 2500-point
   subsample (`_chamfer_subsampled`), which is now used by Phases 33-35.
7. **Phase 33's first launch died on an import typo** (`sdump if False else None`
   left in the header).  Caught by a `py_compile` check before the run finished;
   the phase was relaunched.
8. **The frequency-decoupled loss regime did not activate its own term.**
   `LossConfig(name="photo_depth_normal_freq")` kept `w_view_consistency = 0.0`;
   the regime now defaults it to 0.02 so the regime is what its name says
   (Phase 34 measures the effect).
9. **LPIPS could not be computed.**  `torchvision`, `lpips` and `skimage` are
   absent and no pretrained weights exist offline.  Reported as unavailable
   (with a reason string) instead of substituting a hand-made proxy; SSIM is
   implemented locally so at least one perceptual metric is real.
10. **Two v0.5 tests encoded pre-fix behaviour** (SH colour broadcast
    orientation; a tail test that exercised the exact path).  Corrected; the
    suite is 145 tests, all passing.

---

## Go or No-Go Decision

**Tier 1 - renderer consistency: PASS**

| criterion | evidence | status |
|---|---|---|
| fast-vs-exact training gap reduced to <= 0.5-1 dB | 49.84 vs 49.78 dB (panel-6 vs exact trainer, same model) = 0.06 dB | PASS |
| the fix is cheap enough to matter | panel-6: 6 samples/ray, 32.6 s per 100-it run; exact: 96 samples/ray, 169 s (5x) | PASS |
| quality independent of node count beyond the knee | 6 nodes: 0.99897 cosine; 8 nodes: 0.999999; 12+: exact; 4 nodes: 0.79 (documented trap) | PASS |
| a quality/cost Pareto exists | Phase 32: knee at 6 nodes, `results/figures/phase32_pareto.png` | PASS |
| mechanism identified | colour/alpha/gradient error growth with primitive count in the fast path (Phase 31), not panel boundaries or tail truncation (Phase 32) | PASS |

**Tier 2 - appearance gap and branch: PARTIAL (gap PASS, branch NO-GO)**

| criterion | evidence | status |
|---|---|---|
| PSNR gap <= 0.5-1 dB | 0.14 dB behind FixedSurface (SH arm) and +1.91 dB ahead (constant confound check) | PASS (renderer-driven) |
| geometry not degraded | depth 0.0024 -> 0.0015, normal 2.37 -> 2.40 deg, Chamfer equal | PASS |
| thickness still measurable, not collapsed | median 0.0224 -> 0.0112, floor/cap 0.0 | PASS |
| result stable over seeds | paired Wilcoxon + CI separation, 10 seeds (5 for the confound) | PASS |
| the appearance branch itself helps | SH1 -1.35 dB, SH2 -2.83 dB, +900/+2400 params | **FAIL** |

**Tier 3 - paper level: NOT MET.**  No standard dataset or real primitive
replay (Phase 36 `not_completed`), no external baselines (EGGS/2DGS/3DGS/
Vol3DGS), no GPU-scale evidence, LPIPS unavailable, and the appearance parity
costs 12x training time so it cannot be presented as "free balance".

**Failure clauses from the manual.**  Triggered: *"the appearance branch only
adds parameters, not representational benefit"* (Phase 33, explicit numbers).
Not triggered: *"fast-exact gap cannot be solved"* (solved to 0.06 dB) and
*"FixedSurface appearance gap cannot be solved"* (closed at 12x training cost).
The clause *"if only geometry continuity holds, narrow to a geometry paper"* is
the applicable one for the paper framing.

**Verdict**

> We introduce a numerically stable continuous surface-volume Gaussian
> parameterization with consistent differentiable rendering for geometry
> reconstruction; appearance parity with a strong surface baseline is reachable
> at a measured ~12x training cost, and the spherical-harmonic appearance branch
> does not contribute.

Concretely: **Go** on consistent differentiable rendering as the round's main
methods contribution (it is measured, costed, and has a documented Pareto knee);
**Go** on continuous thickness with the consistent trainer for geometry;
**No-Go** on the SH appearance branch and on the "geometry-appearance balanced"
framing; **No-Go** on paper-level claims until Phase 36 class data exists.

**Next steps (priority order)**
1. Get a real or standard dump and replay it (Phase 36); without it nothing is a
   *reconstruction* result.
2. Run the constant-branch 500-primitive/64 px sweep that Phase 35 lacked, and a
   panel-6-trained 500p cell (the confound was only measured at 16x16/100p).
3. Make the panel-6 training renderer cheaper (analytic segments, GPU) so the
   12x cost is not the story.
4. Abandon the SH branch (or replace it with an explicitly view-dependent target
   dataset where it can be tested fairly).
5. External baselines and LPIPS before any perceptual claim.

---

## CCF-B+ Readiness Assessment

| requirement | status | evidence / gap |
|---|---|---|
| renderer-consistency contribution | **strong, measured** | fast vs panel-6 training gap: +4.53 dB (confound-check) / +3.46 dB (SH arm); gradient cosine 0.9990 at 6 nodes; panel-6 matches exact training (49.84 vs 49.78) at 5x lower cost |
| appearance-branch contribution | **negative result** | SH1 -1.35 dB / SH2 -2.83 dB at +900/+2400 params; manual failure clause triggered |
| mathematical correctness | strong | v0.4 continuity results unchanged; panel/analytic equivalence covered by 145 tests |
| scale | partial | Phase 35 covers 100/500 primitives, 16/32/64 px, up to 500 iterations; no 10^5-10^6 |
| standard data / real replay | **absent** | Phase 36 `not_completed` (no DTU/T&T/Mip-NeRF360, no primitive dump) |
| external baselines (EGGS, 2DGS, 3DGS, Vol3DGS) | **absent** | no released code/weights in this offline workspace |
| perceptual metric | **partial** | SSIM computed; LPIPS unavailable |
| ablations | present | node count, panel scheme, tail mode, dtype, loss regimes, appearance modes, renderer profile |
| statistics | adequate | paired comparisons, mean/std, bootstrap CI; 10 seeds for core cells, 5 for scale cells |
| cost transparency | strong | every row carries quadrature samples, wall-clock and parameter counts; no GPU FPS claims |

**Assessment: still not CCF-B+ ready.**  The round upgrades the *method*
component substantially (consistent training rendering is now a measured,
quantified axis: quality/cost Pareto with a 6-node knee, and the appearance gap
closes at 12x training cost) but the paper-level requirements remain unmet:
standard data or real primitive replay (Phase 36), external baselines, GPU-scale
evidence, and LPIPS.  The negative SH result also means the "geometry-appearance
balanced" framing is not available; the honest framing is geometry-first with
renderer consistency, appearance parity at higher training cost.

---

## Reproducibility

**Environment.**  Python 3.12.13, torch 2.15.0+cpu, numpy 2.5.5, pandas 3.1.2,
scipy 1.18.1, matplotlib 3.11.2; project-local `.venv`; CPU only; float64
reference everywhere.  `torchvision`, `lpips` and `skimage` are **not installed**
and no pretrained weights are cached, which is why LPIPS is reported as
unavailable (SSIM is implemented in `renderer_consistency.ssim_rgb`).

**Commands**

```text
cd eggs_cpu_proto
.venv/Scripts/python.exe -m pytest -q tests
.venv/Scripts/python.exe -m experiments.exp31_renderer_consistency      --config configs/exp31.yaml
.venv/Scripts/python.exe -m experiments.exp32_fast_renderer_ablation     --config configs/exp32.yaml
.venv/Scripts/python.exe -m experiments.exp33_appearance_branch          --config configs/exp33.yaml
.venv/Scripts/python.exe -m experiments.exp34_geometry_appearance_tradeoff --config configs/exp34.yaml
.venv/Scripts/python.exe -m experiments.exp35_long_scale_validation      --config configs/exp35.yaml
.venv/Scripts/python.exe -m experiments.exp36_standard_replay            --config configs/exp36.yaml
```

`run_all.ps1` runs phases 31-36 after the earlier rounds (`-SkipLong` skips them).

**Determinism and provenance.**  Every run records `seed`, `method`, `appearance`,
`train_mode`, `resolution`, `level`, `iterations_planned`, wall-clock and the
parameter counts; the renderer profile (`panel_scheme`, `node_count`,
`tail_correction`, `dtype`) is stored in every row.  `RunContext.save_config()`
writes the full config + `env_info()` (torch/numpy/scipy versions, CPU count, git
commit) next to each phase.

**Artifact map**

| phase | raw | tables | figures |
|---|---|---|---|
| 31 | `phase31_records.parquet` | `phase31_consistency.csv` | `phase31_gap.png` |
| 32 | `phase32_records.parquet` | `phase32_renderer_ablation.csv` | `phase32_pareto.png` |
| 33 | `phase33_records.parquet`, `phase33_trajectories.parquet` | `phase33_appearance.csv` | `phase33_appearance_branch.png` |
| 34 | `phase34_records.parquet` | `phase34_tradeoff.csv` | `phase34_geometry_appearance_tradeoff.png` |
| 35 | `phase35_records.parquet` | `phase35_scale.csv` | `phase35_scale.png` |
| 36 | `phase36_records.parquet` | `phase36_replay.csv` | - |

Recommended consistency profile (Phase 32 rule) is stored in
`results/logs/phase32_recommended_profile.json`; every phase's summary is in
`results/logs/phaseXX_summary.json`.

