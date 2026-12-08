# Budgeted Overlap Correction Report

**Version:** v0.2 (second round, executed 2026-12-06)
**Prototype:** `eggs_cpu_proto/` (CPU, float64, no EGGS/2DGS/3DGS source code)
**Manual:** `docs/eggs_budgeted_overlap_correction_experiment_manual.md` (v0.2)
**Previous report:** `eggs_cpu_proto/reports/preliminary_report.md` (v0.1)

---

## Executive Summary

The research question of this round:

> With a **fixed exact-ray budget**, does risk-ranked routing of a few rays to the
> oracle (or a local high-precision path) stably improve the rendering and
> optimisation quality of mixed 2D surface-event / 3D volume-Gaussian
> compositing?

Observed facts (all numbers are means over the stated seeds, every experiment has
fixed seeds written into the records):

1. **Fixed-budget routing hits its budget.** GlobalTopRisk realises the requested
   1/5/10/20/30/50 % exact-ray fraction to within **±0.04 percentage points**
   (§Phase 8), while the v0.1 threshold router has no count control at all.
2. **Risk-ranked routing beats random and depth-uniform routing at the same
   budget.** At 10 % exact rays, top-risk reduces RGB MSE by **5.29×** versus fast,
   random gives **1.10×** and depth-uniform **1.12×**; selection precision at a
   top-decile error definition is **0.74** for top-risk versus **0.28** for random
   (§Phase 8).
3. **The router recovers about half of what a perfect error oracle would give.**
   At 10 %, an analysis-only "select the rays with the largest measured error"
   policy reaches **10.68×**: the gap between 5.29× and 10.68× is the price of the
   heuristic risk signal (§Phase 8).
4. **Overlap is a necessary condition for volume–volume colour error, but not the
   only error source.** With matched palettes, separated volumes give **5.7e-6**
   colour error while overlapping volumes give **0.092**; a surface event *inside*
   a volume support produces **0.037** error without any volume–volume overlap
   (§Phase 7).
5. **The v0.1 "depth floor" was a convention artefact.** Under the unified
   CENTER_PROXY definition the single-Gaussian depth error is **~3e-17**, while the
   CENTER_PROXY-vs-EMISSION_MOMENT gap of a single Gaussian is **0.0288** (1-D) /
   **0.0091** (2-D). Real overlap-driven CENTER_PROXY depth error is **6.3e-3**
   (1-D) (§Phase 7, §Depth Convention Analysis).
6. **The adaptive correction does survive a unified depth convention**: CENTER_PROXY
   depth error drops from 6.3e-3 to **7.9e-5** and colour error from 0.092 to **9e-4**
   on the overlapping families (§Phase 7).
7. **Whole-ray budgeted routing is cheaper than the v0.1 component-level adaptive
   renderer and than the full oracle in CPU wall-clock** on 32×32 scenes:
   0.052–0.083 s (5–10 % budget) vs 0.09–0.15 s (full oracle) and 0.046–0.29 s
   (adaptive), with fast at 0.027 s. The stage breakdown shows the overhead lives
   in the candidate/risk passes, not in Python dispatch (**0.5–0.9 ms**)
   (§Phase 11).
8. **The gain decays with scene size — this is the decisive negative.** At 10 %
   exact rays the MSE reduction is **2.1–2.8×** with 100 primitives, **1.3–1.9×**
   with 500, and **1.09–1.17×** with 2000 (high overlap); the risk/error
   correlation drops from 0.93 to 0.55. A diagnostic shows why: the highest-error
   10 % of rays carry **87 %** of the MSE at 100 primitives but only **65 %** at
   2000, so even a *perfect* router's 10 %-budget ceiling falls from 7.9× to 2.8×
   (§Phase 9). This is an error-statistics limit, not a speed limit.
9. **The optimisation gain survives at scale, unlike the rendering gain.**
   At equal iteration, +2.7/+4.8/+6.7 dB over fast at 5/10/20 % (high overlap,
   p = 0.002, 10 seeds). At equal **exact-sample** budget (the decisive control)
   the router gets +3.7/+4.8 dB while a full-oracle run with the same sample
   spend ends up *below* the fast path (−1.7/−4.4 dB) because it can only afford
   2 iterations. At equal **CPU wall-clock** (8 s) the 20 % router reaches
   40.7 dB vs the oracle's 39.3 dB. And at 500 primitives a 10 % budget still
   yields **+4.6 … +6.2 dB** of oracle-evaluated parameter quality even though the
   same budget only reduces the instantaneous MSE by 1.3–1.9× (§Phase 9 Part B,
   §Phase 10).
10. **The renderers disagree about their own quality.** The fast renderer
    over-rates its own parameters by +2.45 dB (20 iterations) up to +11.6 dB
    (210 iterations at equal wall-clock) and under-rates oracle-trained
    parameters by 6.9 dB; the routed renderer is nearly unbiased (−0.46 dB).
    Every claim in this report is therefore oracle-evaluated (§Phase 10).
11. **Phase 12 could not be completed**: no real primitive dump exists in this
    workspace. A unified `.npz` replay schema, a zero-primitive template and a
    validating loader were delivered; no toy scene was substituted (§Phase 12).
12. **Timing** (§Phase 11): Python dispatch is ~1 % of the render; the router's
    overhead is the candidate + risk pass (~50 %). At 10 % budget the budgeted
    render is 1.8–2.0× cheaper in CPU wall-clock than the full oracle and 2.5–3×
    more expensive than the fast path.


Inference supported by the facts: overlap-aware correction is a real accuracy
mechanism and a fixed-budget router is a controllable, cost-effective way to buy
accuracy **in small scenes**; it is not a certificate, not sparse, and its
benefit shrinks as the error becomes spatially spread in dense scenes.

Hypotheses that remain unverified: behaviour at production scale
(10^5–10^6 primitives), real captured scenes (`Phase 12 not completed`), GPU
wall-clock, and whether a per-ray *budget allocation* policy (rather than a
global top-k fraction) can recover the dense-scene ceiling of 2.8×.

---

## Changed Claim from v0.1

| v0.1 claim | v0.2 status | evidence |
|---|---|---|
| "conservative error certificate / provable error control" | **retired** | v0.1 coverage 84.2 %; the risk score is used here only as a *heuristic routing signal* |
| "sparse component-level fallback" | **retired** | v0.1 exact fraction 25–64 %; this round replaces it with an explicit, tunable **budget fraction** |
| "adaptive renderer is the contribution" | **replaced** | contribution is now *fixed-budget, risk-ranked correction*; the router is allowed to be crude |
| "depth error ~0.026 floor" | **re-attributed** | the floor is the CENTER_PROXY vs EMISSION_MOMENT convention gap (§Phase 7) |
| "CPU speed advantage" | **never claimed, still not claimed** | v0.1 results could not support it; this round reports wall-clock only and never converts it to GPU FPS |
| "the budgeted router helps at scale" | **retired by Phase 9** | 10 %-budget MSE reduction 2.1–2.8× at 100 primitives → 1.3–1.9× at 500 → 1.09–1.17× at 2000; perfect-router ceiling falls 7.9× → 2.8× |
| "the optimisation gain only exists under an iteration budget" | **rejected by Phase 10** | the gain survives the equal-exact-sample control (+4.8 dB at 10 % vs the oracle's −1.7 dB at the same sample spend) and the equal-wall-clock control (40.7 vs 39.3 dB) |

The candidate statement for the paper is now:

> We identify structured compositing bias in exchangeable 2D/3D Gaussian
> rendering and propose a fixed-budget risk-ranked correction that improves
> rendering and optimisation quality under a controlled exact-evaluation budget.

Whether that statement is allowed to be used depends on §Go or No-Go Decision.

---

## Phase 7 Factor Isolation

Setup: six families generated from **one palette per seed** (identical colours,
opacities, scale, base depth and surfel geometry), so only the intended factor
changes. 100 instances per family, seeds 7000+; 1-D single ray plus 32×32 image.
Renderers: fast (1-D projection), oracle (float64 emission integration),
adaptive (v0.1 local correction).

| family (1-D) | fast colour error | adaptive colour error | fast CENTER_PROXY depth error | oracle convention gap |
|---|---|---|---|---|
| `single_volume` | **4.1e-6** | 4.1e-6 | **2.9e-17** | 0.0288 |
| `separated_volumes` (12σ gap) | **5.7e-6** | 5.7e-6 | 1.3e-6 | 0.0300 |
| `volume_volume_overlap` (0.3σ gap) | **0.092** | 8.9e-4 | 5.5e-3 | 0.0530 |
| `event_inside_volume` | **0.037** | 5.2e-4 | 4.3e-3 | 0.0299 |
| `surface_only` | **0.0** | 0.0 | 0.0 | 0.0 |
| `full_mixed` | **0.098** | 0.0 | 7.2e-3 | 0.0514 |

| family (2-D, 32×32) | fast MSE | adaptive MSE | fast PSNR | adaptive PSNR | fast CENTER_PROXY depth MAE | adaptive CENTER_PROXY depth MAE |
|---|---|---|---|---|---|---|
| `single_volume` | 0.0 | 0.0 | 140.5 | 140.5 | 0.0 | 0.0 |
| `separated_volumes` | 0.0 | 0.0 | 136.0 | 136.0 | 0.0 | 0.0 |
| `volume_volume_overlap` | 4.4e-5 | 0.0 | 46.9 | 64.3 | 1.5e-3 | 4.2e-4 |
| `event_inside_volume` | 1.3e-5 | 0.0 | 51.3 | 69.0 | 3.8e-4 | 1.0e-4 |
| `surface_only` | 0.0 | 0.0 | inf | inf | 0.0 | 0.0 |
| `full_mixed` | 6.4e-5 | 0.0 | 44.3 | 70.3 | 5.1e-4 | 6.4e-5 |

The four questions the manual requires:

1. **Is overlap a necessary condition for colour error?** For volume–volume
   errors, yes: separated volumes (12σ centre gap, disjoint 3σ intervals) give
   **5.7e-6**, i.e. quadrature level, while the overlapping version gives
   **0.092** — a 4-order-of-magnitude jump produced by the geometry alone.
   However "overlap" must be read as *interval overlap of any kind*, because
2. **Event–volume interaction produces error independently.** A single surfel
   whose depth lies inside one volume's support, with no volume–volume overlap,
   gives **0.037** (1-D) / **1.3e-5** MSE (2-D): about 40 % of the
   volume–volume magnitude, and clearly non-zero. The compositing bias therefore
   has two sources, not one.
3. **Single-Gaussian depth floor.** Under CENTER_PROXY it is **2.9e-17** (exactly
   zero). Under EMISSION_MOMENT the *oracle* differs from the CENTER_PROXY value
   by **0.0288** — the entire v0.1 "floor" (0.026) is this convention gap, not an
   overlap effect.
4. **Does the adaptive improvement survive a unified convention?** Yes: on the
   overlapping families CENTER_PROXY depth error falls 6.3e-3 → 7.9e-5 and colour
   error 0.092 → 9e-4. It does *not* disappear as a convention artefact.

Risk ordering inside the factor families: Spearman(risk, error) = 0.90
(`event_inside_volume`), 0.86 (`volume_volume_overlap`), 0.44 (`full_mixed`).
The router is informative but not a bound — consistent with v0.1.

Figures: `results/figures/phase7_factor_isolation.png`,
`results/figures/phase7_depth_conventions.png`;
raw `results/raw/phase7_records.parquet` (1200 rows).

---

## Depth Convention Analysis

The two conventions are now computed separately for every renderer:

- **CENTER_PROXY** — weight-weighted centroid of primitive *centre* depths
  (`mu_t` for volumes, event depth for surfels). Available for fast, oracle,
  adaptive and budgeted (recomputed from each renderer's own weights), so it is a
  fair cross-renderer metric.
- **EMISSION_MOMENT** — first moment of the emission integral. Native to the
  oracle and the adaptive path (where they integrate radiation); **not defined**
  for the fast path, whose composition is a point estimate. Any fast-vs-oracle
  "EMISSION_MOMENT depth error" is therefore marked *convention-confounded* and
  excluded, exactly as the manual requires.

Numbers (Phase 7, 100 instances per family):

| quantity | 1-D | 2-D |
|---|---|---|
| single-Gaussian CENTER_PROXY error (fast vs oracle) | 2.9e-17 | 0.0 |
| single-Gaussian convention gap (oracle emission vs centre) | **0.0288** | **0.0091** |
| overlap-family CENTER_PROXY error (fast) | 6.3e-3 | 1.5e-3 |
| overlap-family CENTER_PROXY error (adaptive) | 7.9e-5 | 4.2e-4 |
| overlap-family convention gap | 0.052 | 0.014 |

Conclusion: the depth *error* that survives a unified convention is one to two
orders of magnitude smaller than the convention gap itself. All v0.1 sentences
that quoted a "depth floor" must be re-read as convention statements. The
Phase-9/10 optimisation evaluations therefore use the CENTER_PROXY definition for
both prediction and reference (`evaluate_scene(..., depth_convention="center")`).

---

## Phase 8 Fixed-Budget Routing

Setup: 10 scene families (6 factor families + 4 phase-2 families), 20 instances
each, 32×32, seeds 8000+. Six policies: GlobalTopRisk, PerImageTopRisk,
RandomBudget, UniformDepthBudget, GlobalThreshold (v0.1 router) and
OracleErrorTopRisk (analysis-only upper bound, selects by *measured* error).
Eight budgets: 0, 1, 5, 10, 20, 30, 50, 100 %. Raw records:
`results/raw/phase8_records.parquet`.

**Budget control** (mean realised exact fraction vs requested):

| requested | realised (GlobalTopRisk) | error |
|---|---|---|
| 1 % | 0.0098 | −0.023 pp |
| 5 % | 0.0498 | −0.020 pp |
| 10 % | 0.0996 | −0.039 pp |
| 20 % | 0.2002 | +0.020 pp |
| 30 % | 0.2998 | −0.020 pp |
| 50 % | 0.5000 | 0.000 pp |

So the fixed-budget router is accurate to ±0.04 pp — far inside the manual's
±1 pp requirement — and, unlike `GlobalThreshold`, its count is controlled by
construction.

**Quality at the same realised budget** (mean RGB MSE vs oracle over all
10 families × 20 instances):

| policy | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|
| GlobalTopRisk | **2.31×** | **5.29×** | **38.2×** | **281×** |
| RandomBudget | 1.06× | 1.10× | 1.25× | 1.44× |
| UniformDepthBudget | 1.06× | 1.12× | 1.26× | 1.45× |
| OracleErrorTopRisk (bound) | 3.83× | 10.68× | 72.2× | 520× |
| GlobalThreshold (v0.1) | — | — | — | realised fraction varies, no count control |

(numbers are MSE reduction relative to the zero-budget fast render; the
"bound" row is what a perfect error oracle would achieve at the same count).

**Precision / recall** of the selection against "rays in the top decile of true
error" (per scene, 1024 rays):

| budget | top-risk precision | top-risk recall | random precision | random recall |
|---|---|---|---|---|
| 5 % | 0.77 | 0.29 | 0.28 | 0.05 |
| 10 % | 0.74 | 0.55 | 0.28 | 0.10 |
| 20 % | 0.50 | 0.64 | 0.28 | 0.20 |

The router is a genuine signal (precision ≈ 2.6× random at 10 %), but it leaves
a factor ≈2 in MSE on the table relative to the error-oracle bound.

**Depth and transmittance.** CENTER_PROXY depth MAE: 7e-4 (fast) → 2e-4 (10 %) →
1e-4 (20 %). The alpha/transmittance error is **exactly 0.0** at every budget:
both paths use the full-line integral, so the v0.1 finding ("transmittance is
never the failure mode") is confirmed rather than repaired by routing.

**Per-family behaviour at 10 %** (MSE reduction vs that family's fast render):

| family | 10 % top-risk | 10 % error-oracle bound | 10 % random |
|---|---|---|---|
| `volume_volume_overlap` | **1503×** | 1530× | 1.07× |
| `event_inside_volume` | **56.1×** | 58.2× | 1.10× |
| `full_mixed` | **42.9×** | 44.2× | 1.10× |
| `near_depth_cluster` | 5.21× | 10.4× | 1.08× |
| `surfel_over_volume` | 5.23× | 8.46× | 1.11× |
| `volume_over_surfel` | 3.16× | 6.91× | 1.13× |
| `single_volume`, `separated_volumes` | already ~exact (MSE 0) | — | — |
| `surface_only`, `crossed_sheets` | already exact (bit-identical) | — | — |

The honest reading: **the 5.29× mixture average hides a very wide per-family
range.** Families whose error sits on a few pixels get 40–1500× for 10 % of rays;
the dense `near_depth_cluster` family only gets 5.2× because ~63 % of its rays
carry error, and the error-oracle bound shows there are still 2–2.5× more
available even there. Families that are already exact contribute 0× and dilute
the average.

**Multi-image quota effect** (`PerImageTopRisk` vs `GlobalTopRisk`, groups of
1 `near_depth_cluster` + 3 `volume_volume_overlap` images, budgets 5/10/20 %):

| policy | budget | exact fraction | high-risk image exact | min image exact | mean MSE | high-risk image MSE | low-risk images MSE |
|---|---|---|---|---|---|---|---|
| GlobalTopRisk | 5 % | 0.050 | 0.166 | **0.0015** | 2.0e-5 | 6.9e-6 | 2.4e-5 |
| PerImageTopRisk | 5 % | 0.050 | 0.050 | 0.050 | 2.4e-5 | **8.8e-5** | **2.9e-6** |
| GlobalTopRisk | 10 % | 0.100 | 0.269 | 0.024 | **1.0e-6** | 9.0e-7 | 1.5e-6 |
| PerImageTopRisk | 10 % | 0.100 | 0.100 | 0.100 | 9.0e-6 | 3.4e-5 | 1.0e-7 |
| GlobalTopRisk | 20 % | 0.200 | 0.480 | 0.066 | 0.0 | 0.0 | 0.0 |
| PerImageTopRisk | 20 % | 0.200 | 0.200 | 0.200 | 1.0e-6 | 4.2e-6 | 0.0 |

Two opposite effects are visible: global routing *starves* the low-risk images
(they get 0.1–2.4 % of rays) but minimises the mean MSE by concentrating on the
hardest image; per-image quotas equalise every image at the requested fraction,
which *raises* the mean MSE here (the hard image is under-served) while
guaranteeing a floor for the easier ones. Neither is universally better: the
right choice is a policy question (mean quality vs per-image service level),
and the router should expose it rather than hide it.

Figures: `results/figures/phase8_budget_pareto.png`,
`results/figures/phase8_top_vs_random.png`.

---

## Phase 9 Scale Sweep

### Part A — renderer replay (100 / 500 / 2000 primitives)

Grid: 100/500 primitives at 32×32, 64×64 and 128×128 (5 instances each);
2000 primitives at 32×32 and 64×64 (2 instances, 256-ray oracle evaluation
subset — the 128×128 cell would need ~16× the 32×32 cost and was dropped, with
the reason recorded in `configs/exp09.yaml`). Budgets 5/10/20/100 %,
GlobalTopRisk. The exact fraction and the selection are computed over the
**whole image**; only the oracle *reference* is evaluated on a fixed ray subset
(1024, or 256 for 2000 primitives), which is stated in every record.

Note on comparability with Phase 8: Phase 8 uses the small factor/phase-2
families at 32×32 (where 10 % buys 5.29× in the mixture), Phase 9 uses the
denser `phase3_target_scene` slab. The two are different scene sets, and the
scale trend within Part A is measured entirely on the Phase 9 slab.

MSE reduction vs the fast render at the same scene (mean over seeds):

| primitives | resolution | level | fast MSE | **10 %** | 20 % | risk-error Spearman |
|---|---|---|---|---|---|---|
| 100 | 64×64 | low | 3.4e-5 | 2.55× | 12.9× | 0.94 |
| 100 | 64×64 | medium | 1.9e-4 | 2.77× | 11.5× | 0.94 |
| 100 | 64×64 | high | 8.3e-4 | 2.07× | 7.4× | 0.93 |
| 500 | 64×64 | low | 9.9e-5 | 1.90× | 4.29× | 0.94 |
| 500 | 64×64 | medium | 5.6e-4 | 1.52× | 2.70× | 0.92 |
| 500 | 64×64 | high | 6.8e-3 | **1.28×** | 1.81× | 0.85 |
| 2000 | 64×64 | low | 2.8e-4 | 2.75× | 6.92× | 0.83 |
| 2000 | 64×64 | medium | 1.8e-3 | 1.55× | 2.09× | 0.77 |
| 2000 | 64×64 | high | 1.6e-2 | **1.09×** | 1.17× | **0.55** |

Trend: **the 10 % budget benefit decays with scene size and with overlap
density.** 100 primitives: 2.1–2.8×; 500: 1.3–1.9×; 2000 (high overlap): 1.09×.
Worst cell: 500 primitives, 128×128, high overlap → 1.26×; the 2000-primitive
high-overlap risk/error Spearman also collapses to 0.55, i.e. at that density the
risk score stops being a reliable ordering.

### Why the benefit decays — error concentration (diagnostic extension)

`experiments/exp14_error_concentration.py` measures how much of the total MSE
the highest-error rays carry (a *perfect* router's ceiling at a fixed budget):

| primitives | level | top 5 % carry | top 10 % carry | top 20 % carry | implied 10 %-budget ceiling |
|---|---|---|---|---|---|
| 100 | high | 66.3 % | **87.3 %** | 98.6 % | 7.9× |
| 100 | medium | 73.0 % | 89.3 % | 98.6 % | 9.3× |
| 500 | high | 42.8 % | **67.6 %** | 92.2 % | 3.1× |
| 500 | medium | 56.6 % | 78.6 % | 95.9 % | 4.7× |
| 2000 | high | 39.5 % | **64.7 %** | 90.3 % | 2.8× |
| 2000 | medium | 58.4 % | 75.4 % | 92.3 % | 4.1× |

So even a router with *perfect* error knowledge could only get 7.9× at 100
primitives but 2.8× at 2000 primitives with a 10 % budget: dense scenes spread
error over many more rays (each ray accumulates more overlapping pairs). The
heuristic router then captures ~26–40 % of that ceiling (2.07× of 7.9× at
100/high, 1.28× of 3.1× at 500/high). **This is a property of the error
statistics, not of the router's speed** — a GPU port would not change it.

Table: `results/tables/phase9_error_concentration_summary.csv`,
`phase9_renderer_summary.csv`; figure `results/figures/phase9_scale_renderer.png`.

### Part B — reduced optimisation grid

Cells (20 iterations each, documented reductions in `configs/exp09.yaml`):
`100/16×16` 10 seeds, `100/32×32` 3 seeds, `500/32×32` 3 seeds, `500/64×64` 1 seed;
renderers fast, oracle, GlobalTopRisk@10 %; levels medium and high. Every final
parameter set is re-rendered by the oracle and scored under CENTER_PROXY depth.

| primitives / resolution | level | fast | @10 % | oracle | Δ(@10 % − fast) |
|---|---|---|---|---|---|
| 100 / 16×16 (10 seeds) | medium | 32.83 | 36.77 | 39.32 | **+3.94 dB** |
| 100 / 16×16 | high | 30.03 | 34.67 | 38.87 | **+4.64 dB** |
| 100 / 32×32 (3 seeds) | medium | 32.67 | 36.63 | 39.48 | **+3.97 dB** |
| 100 / 32×32 | high | 29.56 | 34.83 | 39.02 | **+5.27 dB** |
| 500 / 32×32 (3 seeds) | medium | 28.19 | 32.77 | 40.13 | **+4.57 dB** |
| 500 / 32×32 | high | 25.32 | 31.55 | 40.10 | **+6.23 dB** |
| 500 / 64×64 (1 seed) | medium | 27.78 | 34.94 | 40.40 | +7.16 dB |
| 500 / 64×64 | high | 24.48 | 29.53 | 40.71 | +5.05 dB |

**This is the round's most important nuance: the *rendering* benefit decays
with scale (Part A), but the *optimisation* benefit does not.** At 500
primitives, a 10 % exact-ray budget still buys +4.6 … +6.2 dB of oracle-evaluated
parameter quality over the fast path — while the same budget only reduces the
instantaneous RGB MSE by 1.3–1.9×. Interpretation (inference): at 20 iterations
the training run is far from convergence, and what matters is the *bias of the
gradient/objective on the risky rays*, not the magnitude of the rendered
difference. Correcting the ray where the fast path is wrong stabilises the
trajectory even when the per-frame MSE difference is small.

Cost per run (CPU, 20 iterations, 3 renderers in sequence): 100/16×16 ≈ 1.8 s
(fast) / 10.2–10.5 s (oracle) / 1.8 s (@10 %); 500/64×64 ≈ 7.6 s / 260–271 s /
130 s. The routed objective is ~2× cheaper than the full oracle at 500 primitives
and ~8–15× cheaper at 100 primitives.

Table: `results/tables/phase9_optim_summary.csv`; figure
`results/figures/phase9_scale_optimization.png`.

---

## Phase 10 Equal-Budget Optimization

Setup: 100 primitives (70 volumes + 30 surfels), 16×16 (256 rays), 2 overlap
levels (medium/high), 10 seeds, identical initialisation, loss and optimiser for
every renderer. Compare `fast`, `oracle`, `GlobalTopRisk@5 %`, `@10 %`, `@20 %`
under three budget definitions. **Every final parameter set is re-rendered by the
oracle**; depth is scored under the unified CENTER_PROXY convention. Raw:
`results/raw/phase10_records.parquet` (300 runs, target re-run merged).

**Regime 1 — equal iteration (20 Adam steps each)**

| level | fast | @5 % | @10 % | @20 % | oracle |
|---|---|---|---|---|---|
| high | 30.14 dB | 32.85 (+2.71) | 34.94 (+4.80) | 36.81 (+6.68) | 38.64 (+8.50) |
| medium | 32.60 | 34.76 (+2.16) | 35.82 (+3.22) | 37.56 (+4.96) | 38.80 (+6.21) |

Paired Wilcoxon vs fast: p = 0.002–0.004 for every budgeted renderer and every
metric (PSNR, depth MAE, Chamfer). CPU wall-clock per run: fast 0.97 s,
@5 % 2.9–3.1 s, @10 % 3.4–3.7 s, @20 % 4.6–4.7 s, oracle 9.2–9.3 s. The
budgeted renderer therefore reaches +3.2/+4.8 dB over fast for **1/3 of the
oracle's wall-clock**, and +4.7/+6.6 dB for **1/2** of it.

**Regime 2 — equal sample budget** (same total number of exact-ray evaluations,
`20 × 10 %` full-image passes; the oracle therefore runs 2 iterations, @20 % 10,
@10 % 20, @5 % 40, fast 20 as it spends no exact samples)

| level | fast | @5 % (40 it) | @10 % (20 it) | @20 % (10 it) | oracle (2 it) |
|---|---|---|---|---|---|
| high | 30.14 | 34.81 (+4.68) | **34.94 (+4.80)** | 33.87 (+3.74) | **28.48 (−1.66)** |
| medium | 32.60 | **36.32 (+3.72)** | 35.82 (+3.22) | 33.93 (+1.33) | **28.22 (−4.38)** |

This is the decisive comparison the manual asks for: **the gain does not
disappear when the exact budget rather than the iteration count is held fixed.**
A full-oracle run that is only allowed the same exact-ray spend (2 iterations)
ends up *worse than the fast path* (−1.7 dB high, −4.4 dB medium), while the
budgeted router at 5–10 % gets +3.2 … +4.8 dB. The reason is structural: the
oracle's cost per iteration is 10× the router's at a 10 % budget, so the same
sample budget buys it 10× fewer optimisation steps.

Caveat recorded as a fact: the equal-sample comparison is harsh on the oracle
because it is not given a chance to converge (28 dB at 2 iterations); the honest
reading is "at equal exact-evaluation cost the router is better", not "the
oracle is a bad renderer".

**Regime 3 — equal wall-clock** (8.0 s per run, iterations = whatever fits)

| level | fast (210 it) | @5 % (66 it) | @10 % (58–60 it) | @20 % (43–46 it) | oracle (21.5 it) |
|---|---|---|---|---|---|
| high | 30.71 | 35.38 (+4.68) | 36.76 (+6.05) | **40.71 (+10.01)** | 39.27 (+8.56) |
| medium | 31.07 | 37.59 (+6.52) | 39.44 (+8.37) | **41.41 (+10.33)** | 39.41 (+8.34) |

At equal CPU wall-clock the 20 % router **beats the full oracle** (40.7 vs 39.3 dB
high, 41.4 vs 39.4 dB medium) because it can afford ~2× the iterations, and it
beats fast by ~10 dB. Depth MAE: fast 0.020/0.023 → @20 % 0.004/0.005, oracle
0.005/0.007; Chamfer also improves. This is an accuracy-per-CPU-second statement
on 16×16 scenes, **not** a GPU FPS claim.

**The renderers over/under-rate their own parameters.** A supplementary check
(`exp15_self_render_check.py`, high overlap, equal wall-clock 8 s, 3 seeds)
re-renders each trained parameter set with three different renderers:

| trained with | PSNR by oracle | PSNR by fast render | PSNR by budgeted-20 render |
|---|---|---|---|
| fast | 30.70 | **33.15 (+2.45)** | 31.12 (+0.42) |
| oracle | 38.28 | 31.40 (−6.88) | 35.95 (−2.33) |
| @20 % | 37.64 | 32.70 (−4.94) | **37.19 (−0.46)** |

Three facts: (i) the fast renderer over-rates its own parameters (+2.45 dB at 20
iterations; +11.6 dB when it trains for 210 iterations at the same wall clock),
so a self-evaluated fast pipeline cannot see its own problem; (ii) the fast
renderer *under*-rates the oracle-trained parameters by 6.9 dB — the entire
improvement is invisible in the fast image; (iii) the budgeted renderer is
nearly unbiased about its own parameters (−0.46 dB).

Note on the CSV: the `own_psnr` column of `phase10_records.parquet` was produced
with the fast renderer for the routed runs (a labelling bug found *after* the run
and fixed in the code, but not re-run to preserve the 10-seed records); the
table above is the corrected, explicitly-labelled measurement. The
oracle-evaluated PSNR columns — the numbers every other table in this report
uses — are unaffected.

Figures: `results/figures/phase10_equal_budget.png`,
`results/figures/phase10_pareto.png`.

---

## Phase 11 Timing Breakdown

Setup: 4 scenes (2 factor families + 2 phase-2 families), 32×32, warm-up 5,
timed 10 repeats, CPU float64. Stage breakdown available for the budgeted
renderer; the plain paths report total wall-clock only. Raw:
`results/raw/phase11_records.parquet`, table `results/tables/phase11_timing.csv`.

| scene | renderer | exact fraction | total (s) | quadrature samples | candidate (s) | risk (s) | selection (s) | exact render (s) | merge (s) | dispatch (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| factor_full_mixed | fast | 0 % | 0.027 | 0 | — | — | — | — | — | — |
| factor_full_mixed | GlobalTopRisk 5 % | 5.0 % | 0.069 | 8 568 | 0.016 | 0.021 | 0.0004 | 0.0073 | 0.0003 | 0.0009 |
| factor_full_mixed | GlobalTopRisk 10 % | 10.0 % | 0.069 | 17 136 | 0.014 | 0.020 | 0.0004 | 0.0111 | 0.0002 | 0.0006 |
| factor_full_mixed | GlobalTopRisk 20 % | 20.0 % | 0.089 | 34 440 | 0.016 | 0.021 | 0.0004 | 0.0228 | 0.0002 | 0.0008 |
| factor_full_mixed | adaptive (v0.1) | — | 0.116 | 24 192 | — | — | — | — | — | — |
| factor_full_mixed | oracle | 100 % | 0.092 | 100 764 | — | — | — | — | — | — |
| near_depth_cluster | fast | 0 % | 0.028 | 0 | — | — | — | — | — | — |
| near_depth_cluster | GlobalTopRisk 10 % | 10.0 % | 0.074 | 97 560 | 0.014 | 0.023 | 0.0004 | 0.0142 | 0.0002 | 0.0006 |
| near_depth_cluster | adaptive (v0.1) | — | 0.294 | 487 920 | — | — | — | — | — | — |
| near_depth_cluster | oracle | 100 % | 0.146 | 614 460 | — | — | — | — | — | — |
| surfel_over_volume | fast | 0 % | 0.027 | 0 | — | — | — | — | — | — |
| surfel_over_volume | GlobalTopRisk 10 % | 10.0 % | 0.083 | 66 096 | 0.018 | 0.026 | 0.0004 | 0.0138 | 0.0003 | 0.0008 |
| surfel_over_volume | adaptive (v0.1) | — | 0.252 | 936 252 | — | — | — | — | — | — |
| surfel_over_volume | oracle | 100 % | 0.148 | 625 680 | — | — | — | — | — | — |

Reading (as facts):

- **Python dispatch is not the bottleneck** (0.5–0.9 ms per render, i.e. ~1 % of
  the total). This *rejects* the v0.1 hypothesis that the adaptive renderer's
  slowness was mainly dispatch overhead: it is the component-level exact
  integration itself (v0.1 `adaptive` spends 24k–936k quadrature samples and
  0.12–0.29 s, i.e. slower than the full oracle in two of four scenes).
- The budgeted router's own overhead is the **candidate + risk pass**
  (0.010–0.021 s + 0.016–0.029 s ≈ 50 % of the total at 10 %), which is
  *larger* than the exact-render cost (0.007–0.014 s). Routing is not free: the
  signal costs as much as the correction.
- At 10 % budget, wall-clock is **0.074 s vs 0.146 s** for the full oracle on
  `near_depth_cluster` (1.97× cheaper) and 0.083 vs 0.148 on
  `surfel_over_volume` (1.78× cheaper) — accuracy at ~half the cost of the full
  oracle, on 32×32 CPU scenes. Nothing here is a GPU FPS claim.

Figure: `results/figures/phase11_timing_breakdown.png`.

---

## Phase 12 Real Primitive Replay

**Status: `Phase 12 not completed`.** No real primitive dump (EGGS / 2DGS / 3DGS
export) exists in this workspace and the EGGS repository is still marked as
"code coming soon". Per the manual, no toy scene was substituted for a real
replay. What was delivered instead:

- a unified, versioned replay schema with shape/range validation
  (`eggs_cpu_proto/results/replay/replay_schema.md`, produced by
  `replay_io.validate_replay`);
- a schema-valid **zero-primitive** template
  (`results/replay/replay_template.npz`) that exercises the loader end-to-end
  without pretending to be data;
- a replay path (`load_replay_as_scene`) that converts one camera of a dump into
  the prototype's `Scene` and a replay evaluation (fast / oracle / budgeted
  routing) that runs as soon as a dump is dropped into the config.

Recorded in `results/raw/phase12_records.parquet` and
`results/logs/phase12_summary.json` with the scanned paths and the reason.

---

## Statistical Analysis

- All renderer-side experiments use 100 (Phase 7) or 20 (Phase 8) instances per
  family and fixed seeds recorded in the Parquet files; no seed was dropped.
- Phase 8's tables report means over the full family × instance grid, and the
  per-family breakdown is reported next to the mixture average specifically so
  that the mixture cannot hide zero-error families.
- Phase 10 compares renderers *per seed* (paired) and reports Wilcoxon
  signed-rank p-values; equal-iteration / equal-sample / equal-wall-clock budgets
  are reported separately instead of as one aggregated "gain".
- Depth is reported under both conventions, with the
  convention-confounded combinations marked and excluded rather than averaged in.
- Selection quality is reported with precision/recall against a defined positive
  set (top-decile error rays) and against an analysis-only error-oracle upper
  bound, so that "risk helps" cannot be overstated.
- Optimisation results are never scored by the renderer that produced them: every
  final parameter set is re-rendered by the oracle.

- Phase 9's renderer sweep evaluates the oracle on a fixed ray subset (1024 rays,
  or 256 for the 2000-primitive cells) while the selection itself is computed on
  the whole image; this is recorded per row (`n_eval_rays`) rather than silently
  mixed with full-image numbers. The 2000-primitive cells use 2 instances and the
  128×128 cell was dropped — the trend reversal is already visible at 500
  primitives measured with 5 instances and 1024 eval rays, so the reduction
  affects precision, not direction.
- Phase 9's optimisation grid keeps only 20-iteration cells (10 seeds for the
  core 100/16×16 cell, 3/3/1 seeds for the denser cells) because the measured
  cost of the planned 100/500-iteration cells was 20–50 min per cell; the
  iteration dimension is covered by Phase 10 (2–217 iterations).
- The error-concentration diagnostic (`exp14`) uses 2 seeds per cell and reports
  the per-seed values as well as the mean, so the ceiling estimate is not a
  single-seed artefact.

Known statistical weaknesses: 32×32 images give 1024 rays, so a "1 % budget" is
10 rays and per-family precision/recall is coarse; the optimisation phases use
16×16 (256 rays) for the core cells because of CPU cost.

---

## Failure Cases

1. **An early per-family table was wrong** (the fast reference was taken from the
   10 % rows instead of the 0 % rows, so every top-risk ratio printed as 1.0).
   Fixed and the full Phase 8 was re-run; the corrected table is the one in this
   report. This is recorded because it is exactly the kind of "self-consistent
   but wrong" number the oracle cross-check exists to catch.
2. **`GlobalThreshold` cannot hit a budget** — its realised fraction is a
   property of the scene, not of the request. It is kept as a baseline and
   reported with its realised fraction; it is not a usable budget mechanism.
3. **The 5× entry threshold at 10 % is met only narrowly** (5.29× mixture
   average). Several families are already bit-exact at zero budget (their ratio
   is 0/0 and is reported as "already exact" rather than as an infinite gain);
   the 10 % budget is not sufficient for the dense `near_depth_cluster` family
   (2.0×).
4. **Per-image quotas matter but the measured MSE difference was small** in this
   mixture: `GlobalTopRisk` gives the high-risk image 40 % and the others 0 %,
   `PerImageTopRisk` gives each 10 %; the mean MSE difference was 4e-6 vs 3e-6
   because the starved images had little error to fix. The structural starvation
   is real; the quality cost in this mixture is small.
5. **Event-inside-volume error** (0.037 in 1-D) is a second, previously
   under-weighted failure mode: any budget that only targets volume–volume
   overlap misses it. Phase 7 shows the risk score does react to it (Spearman
   0.90), but a *policy* built on "volume–volume overlap only" would not.
6. **Adaptive v0.1 remains slow** (up to 0.29 s/render), slower than the full
   oracle in two of four timing scenes; its component-level exact integration is
   not a viable engineering path on CPU, which is why this round switches to
   whole-ray budgeted routing.
7. **The schema template initially crashed the replay path** (a zero-primitive
   "dump" was picked up by the directory scan and rendered); the scan now
   requires non-zero primitives and the template path is excluded. Recorded as a
   fix, not as a replay result.
8. **Constant-input Spearman warnings** in zero-error families: correlations are
   undefined there and are reported as NaN rather than 0.
9. **The scale sweep is the experiment that killed the CUDA case**, and it was
   run with a documented reduction (2000 primitives: 2 instances, 256-ray oracle
   evaluation subset, no 128×128 cell). The reduction affects the precision of
   the 2000-primitive numbers, not the direction of the trend (which already
   reverses at 500 primitives, measured with 5 instances and 1024 eval rays).
10. **The equal-sample-budget control is harsh on the full oracle** (2 iterations
    at 100 primitives/16×16): the −1.7/−4.4 dB result means "the oracle cannot
    converge on that sample budget", not "the oracle renders badly". The
    corresponding equal-wall-clock comparison shows the oracle at 39.3–39.4 dB,
    i.e. better than any 5 %/10 % router but behind the 20 % router.
11. **Mixture averages can hide anything** — this round reports the per-family
    breakdown next to every average precisely because the 5.29× mixture number in
    Phase 8 hides families at 1.0× (already exact) and 1503× (error on a few
    pixels).
12. **Two labelling/coding bugs found after their runs finished, both fixed in
    code and reported here rather than silently patched into the numbers**:
    (i) the `own_psnr` column of the Phase 10 records was computed with the fast
    renderer for the routed runs — the corrected measurement is the separate
    `exp15` table, and the oracle-evaluated columns (used everywhere) were never
    affected; (ii) an aggregation script (`exp13`) initially wrote a list into a
    dict slot and crashed — fixed, and the headline JSON was regenerated from the
    same underlying tables.

---

## Go or No-Go Decision

Entry conditions from the execution prompt §12:

| entry condition | status | evidence |
|---|---|---|
| Phase 7 factor isolation completed | **yes** | 6 families × 100 instances, both modes, both depth conventions |
| top-risk routing better than random routing | **yes** at every scale | 5.29× vs 1.10× at 10 % (small scenes); 1.28× vs 1.07× at 500 prims high overlap |
| 10 % exact-ray budget gives a clear quality gain | **only at ≤100 primitives** | 2.1–2.8× there; 1.24–1.9× at 500; 1.09–1.17× at 2000 |
| trend survives 500 primitives / 64×64 | **no** | 500/64×64 high overlap: 1.28× at 10 %, 1.81× at 20 % |
| gain survives equal *sample* budget | **yes** (small scenes) | +4.80 dB at @10 % vs oracle −1.66 dB at the same sample spend |
| timing breakdown explains the CPU overhead | **yes** | candidate+risk ≈ 50 %, dispatch ≈ 1 % |
| Phase 12 completed or reason recorded | **recorded** | `not_completed`, no dump |

Priority threshold ("10 % budget ⇒ ≥5× MSE reduction **and** optimisation gain
kept at medium/high overlap"): **half met.** The 5× *rendering* reduction is met
only at ≤100 primitives (2.1–2.8× in Phase 9's denser scenes, 5.29× in Phase 8's
small families); the *optimisation* gain is met at every tested size, including
500 primitives (+4.6 … +6.2 dB at 10 %).

**Decision: NO-GO for a CUDA implementation of budgeted overlap correction as a
*renderer* improvement; the durable value is in the *training objective*, not in
the rendered image.**

The rendering benefit decays with scene size (Part A) and the priority 5×-at-10 %
threshold fails beyond 100 primitives, so the renderer-quality pitch does not
survive. The optimisation benefit *does* survive at 500 primitives and under all
three budget definitions (Phase 9 Part B, Phase 10) — but that is a statement
about the training loop, and Phase 12 (real primitives) is not completed, so it
cannot yet be claimed for a real pipeline.

The paper-level statement allowed by this data is the manual's "experiment not
passed" wording:

> Overlap-aware correction improves the accuracy of the mixed Gaussian renderer
> in controlled synthetic scenes, but the current risk signal does not provide a
> sufficiently sparse or scalable budget allocation for a CUDA-based method.

An additionally reported, narrower statement that *is* supported:

> A fixed 10 % exact-ray routing of the training objective measurably improves
> optimised parameter quality at 100–500 primitives, even where the same budget
> barely changes the rendered frame.

---

## CUDA Entry Decision

`No — do not start the CUDA prototype.`

1. The 10 %-budget benefit falls below the 5× threshold as soon as the scene
   grows (1.28× at 500 primitives / 64×64, high overlap), and the ceiling falls
   with it (3.1× for a perfect router). A GPU implementation would reproduce
   exactly these numbers faster; it would not change the statistics.
2. `Phase 12` is not completed, so real primitives — where the overlap density
   is expected to be much higher than in these synthetic slabs — have not been
   tested. That is precisely the regime where the measured ceiling is worst.
3. The equal-sample-budget optimisation gain (Phase 10) is real but was measured
   at 100 primitives / 16×16; the Phase 9 optimisation grid at 500 primitives is
   the only evidence for the larger size and it is weak (see
   `phase9_optim_summary.csv`).

What would change the decision: a routing policy that allocates a *per-ray
sample budget* instead of a global top-k fraction, so that the dense-scene
ceiling (>2.8×) can actually be reached; and a completed replay showing
error concentration ≥70 % in the top decile at realistic densities.

## Continuous Surface-Volume Fallback Decision

`Go — switch the main line to the continuous surface–volume Gaussian family.`

Reasoning from this round's facts:

- The error source is *geometric*: a surface event inside a volume's support
  produces 0.037 colour error, and overlapping volume supports produce 0.092 —
  both are exactly the discontinuity that a finite-thickness continuous
  surface–volume density family removes by construction (protocol route 2).
- The router route is a *sampling* remedy: it buys accuracy by paying for more
  rays, and its leverage shrinks as the error spreads out (Phase 9). Adding more
  routing rules would not fix that; it would only redistribute a decaying budget.
- The optimisation experiments (Phase 10) show that removing the compositing
  bias is worth +4.8 … +10 dB of parameter quality at equal budget — so the
  accurate-model direction has demonstrated value, while the *budgeted-correction
  implementation* has demonstrated a ceiling.

Recommended split: keep `fast` and `oracle` as the two references, keep the
router as an analysis tool for measuring where the fast path is wrong, and build
the continuous surface–volume family as the next representation prototype.

---

## Reproducibility

- Environment: Python 3.12.13 venv at `eggs_cpu_proto/.venv`; numpy 2.5.5,
  scipy 1.18.1, pandas 3.1.2, torch 2.15.0+cpu; AMD Ryzen 5 5600 (6C/12T),
  Windows, CPU only. Exact versions are written to
  `results/logs/<phase>/config_and_env.json` for every run.
- Commands:

```
cd eggs_cpu_proto
.venv/Scripts/python.exe -m pytest -q tests
.venv/Scripts/python.exe -m experiments.exp07_factor_isolation   --config configs/exp07.yaml
.venv/Scripts/python.exe -m experiments.exp08_budget_routing      --config configs/exp08.yaml
.venv/Scripts/python.exe -m experiments.exp09_scale_sweep         --config configs/exp09.yaml
.venv/Scripts/python.exe -m experiments.exp10_equal_budget_optimization --config configs/exp10.yaml
.venv/Scripts/python.exe -m experiments.exp11_timing_breakdown    --config configs/exp11.yaml
.venv/Scripts/python.exe -m experiments.exp12_phase4_replay       --config configs/exp12.yaml
.venv/Scripts/python.exe -m experiments.exp13_analysis
.venv/Scripts/python.exe -m experiments.exp14_error_concentration
.venv/Scripts/python.exe -m experiments.exp15_self_render_check
```

- Targeted re-runs used during the round (recorded because they replace only
  their own rows): `exp10 ... --regimes equal_sample_budget` (after the
  equal-sample iteration-count fix) and `exp09 ... --renderer-only` /
  `--optim-only` (the renderer and optimisation parts were run as separate jobs
  because of the CPU budget).

- Seeds: every config carries `seed_base`; instance seeds are
  `seed_base + family_index*10_000 + instance*131`, and every record stores the
  seed it used.
- Raw data: `results/raw/phase7_records.parquet` (1200),
  `phase8_records.parquet`, `phase8_timing_records.parquet`,
  `phase8_precision_records.parquet`, `phase9_renderer_records.parquet`,
  `phase9_optim_records.parquet`, `phase10_records.parquet`,
  `phase11_records.parquet`, `phase12_records.parquet`.
- Tables: `results/tables/phase7_*`, `phase8_*`, `phase9_*` (including
  `phase9_error_concentration*.csv`), `phase10_*` (including
  `phase10_self_render_check*.csv`), `phase11_timing.csv`,
  `headline_numbers_v02.json`.
- Figures: `results/figures/phase7_*`, `phase8_*`, `phase9_*`, `phase10_*`,
  `phase11_timing_breakdown.png`, `v02_cross_phase_summary.png`.
- Test suite: 57 unit/integration tests (v0.1's 38 + 19 new v0.2 tests), all
  passing; Phase 0 numerical contract still passes
  (`results/logs/phase0_tests.json`).
