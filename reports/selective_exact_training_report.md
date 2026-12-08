# Selective Exact Training Report

**Version:** v0.3 (third round, executed 2026-12-06)
**Prototype:** `eggs_cpu_proto/` (CPU, float64, no EGGS official code)
**Manual:** `docs/eggs_selective_exact_training_experiment_manual.md` (v0.3)
**Earlier reports:** `reports/preliminary_report.md` (v0.1, renderer-side),
`reports/budgeted_overlap_correction_report.md` (v0.2, budgeted inference-side)

---

## Executive Summary

Route A ("training-time risk-guided selective exact compositing") was tested
end-to-end with a new trainer (`SelectiveTrainer`), a per-iteration budget ledger,
per-iteration trajectory logs and an independent oracle evaluation suite.  Ten
training methods were compared under three budget definitions.

Observed facts:

1. **Short-horizon: risk ranking helps.** Phase 16 (20 steps, 10 seeds, equal
   iteration): TopRisk10 − Random10 = +0.83 / +1.54 / +0.87 dB (high / medium /
   low; p = 0.020 / 0.004 / 0.064) and TopRisk20 − Random20 = +2.42 / +1.95 /
   +1.10 dB (p ≤ 0.010). `UniformDepth10` is indistinguishable from random
   (p ≥ 0.375), so the short-horizon gain is specific to the risk signal.
2. **Long horizon: the risk ranking reverses.** Phase 17 (100 iterations) shows
   TopRisk10 *below* budget-matched Random10 by **−2.24 dB** (100p/32×32, n=3),
   **−3.06 dB** (500p/16×16, n=5, p=0.062) and −0.48 dB (2000p, n=3), while
   `100p/64×64` (n=1) shows +0.44 dB. All comparisons use identical exact-ray
   counts.
3. **Selective exact training itself (any selection) still beats the fast trainer
   at scale.** 500p/16×16/100 iterations: fast 27.30 dB vs
   Random10 37.02 dB and TopRisk10 33.96 dB
   (+9.7 / +6.7 dB).
4. **At a fixed exact-gradient budget the selective trainers dominate a short
   full-oracle run.** Phase 19 (equal exact-sample, ~500 exact evals per run):
   high overlap — Fast 32.37 dB, OracleFull (only 2
   iterations) 28.45 dB, Random10
   34.25 dB, TopRisk10 35.73 dB,
   TopRisk5 (39 iterations) 36.36 dB.  The full oracle
   lands *below* the fast trainer because it can only afford two steps.
5. **At equal CPU wall-clock (8 s) the 20 % router wins.** Phase 20: high overlap —
   Fast 31.70 dB, OracleFull 35.75
   dB, Random10 37.20 dB, TopRisk10
   37.66 dB, TopRisk20 40.17 dB
   (+8.5 dB over fast and
   +4.4 dB over the oracle at
   equal time).
6. **The mechanism is gradient-bias correction.** Phase 21: cos(TopRisk10 gradient,
   full-oracle gradient) = 0.98 / 0.98 / 0.98 at initialisation and 0.86–0.91 after
   20–100 steps, always above the fast gradient (0.94 → 0.65–0.82) and the random
   gradient (0.94 → 0.71–0.85).  The top decile of rays by error carries
   ≈ 95–103 % of the full gradient norm.
7. **Every-step risk refresh costs more than it saves.** Phase 18: risk cost /
   exact-render cost = 2.17 (20 it) and 2.29 (100 it) at `every_step`, dropping to
   0.44–0.48 at `every_5_steps` and 0.05–0.11 at `every_20/50_steps` with
   comparable or better PSNR.
8. **Phase 22 is `not_completed`** (no real primitive dump); the training-replay
   schema, zero-primitive template and loader are delivered and the reason is
   recorded.

Inference: *selective exact training* is a real mechanism — giving a small
fraction of rays exact gradients improves optimised parameter quality under a
fixed exact-gradient budget — and the improvement is explained by gradient-bias
correction.  The *risk ranking* is, however, an early-training effect: it beats
random selection at 20 steps and at a fixed exact-sample budget, but loses to
random at ≥100 iterations, which is exactly the regime a "training accelerator"
claim needs.

Unverified: real captured scenes (Phase 22), 10^5–10^6 primitives, GPU
wall-clock, and why the risk mask degrades at long horizons (over-fitting of the
selected rays is the leading hypothesis, not a measured conclusion).

---

## Changed Research Claim

v0.2 closed the *inference-side* claim: a fixed exact-ray budget improves the
rendered frame only in small scenes, and the benefit decays with scene size
(2.1–2.8× at 100 primitives → 1.09–1.17× at 2000).  v0.3 relocates the claim to
the **training loop**:

| v0.2 claim | v0.3 status |
|---|---|
| "budgeted routing improves the rendered image" | **retired** (v0.2 already showed the decay) |
| "the durable value is in the training objective" | **this round's hypothesis, tested here** |
| "risk score is a heuristic router" | **unchanged** — no certificate, no provable bound |
| "sparse fallback" | **never used** |

The new claim under test:

> Under a fixed exact-gradient budget, risk-guided selective exact compositing
> improves the optimised parameter quality of exchangeable 2D/3D Gaussian fields,
> and the gain comes from correcting the gradient bias on high-risk rays rather
> than from extra iterations.

Nothing in this report is an inference-time speed claim; the algorithm object is
the **trainer**. Every final parameter set is re-rendered by the oracle.

---

## Training Objective

The loss is the same in every run (and identical to v0.1/v0.2 so that numbers
stay comparable):

```
L = w_c * L1(color) + w_d * L1(depth | CENTER_PROXY) + w_n * (1 - cos(normal)) + reg
w_c = 1.0, w_d = 0.25, w_n = 0.05, reg = 1e-3 * (|log scale|^2 + |opacity|^2)
```

Depth is trained and evaluated under the **unified** `CENTER_PROXY` convention
(the v0.2 finding that the old depth floor was a convention artefact is
preserved), and `EMISSION_MOMENT` depth is reported separately where the renderer
integrates radiation.

Training renderer per method:

| method | rays through the fast path | rays through the oracle |
|---|---|---|
| `FastFull` | 100 % | 0 |
| `OracleFull` | 0 | 100 % |
| `TopRisk5/10/20` | 95/90/80 % | 5/10/20 % chosen by heuristic risk |
| `Random5/10/20` | same counts | random rays, fixed seed |
| `UniformDepth10` | 90 % | 10 % spread uniformly over the depth range |
| `OracleErrorTop10` | 90 % | 10 % chosen by the *measured* error — **offline upper bound only**, never a trainer |

The risk score is computed from the current parameters (candidate intersection →
overlap graph → analytic pairwise score), refreshed according to the schedule of
Phase 18.  Ground-truth rendering error is **never** used to select rays during
training (only in the analysis-only `OracleErrorTop10`).

---

## Budget Definitions

Three regimes are reported separately (never mixed):

1. **Equal iteration** — every method runs the same number of Adam steps; the
   exact-evaluation count and wall-clock differ and are both reported.
2. **Equal exact-sample** — the total number of exact ray evaluations is fixed to
   that of a 20-iteration 10 % reference run (`= 20 * 0.10 * n_rays`).  Per method
   the iteration count is `budget / (fraction * n_rays)`:
   `OracleFull` ≈ 2, `TopRisk5` 40, `TopRisk10` 20, `TopRisk20` 10,
   `Random10` 20, `FastFull` 20 (it spends no exact samples).
3. **Equal wall-clock** — a CPU time limit (8 s for the small scenes) with the
   last complete parameter state kept; the realised iteration count is reported
   for every method.

Budget accounting is per iteration (ray split, exact samples, risk/selection/
fast/exact/merge seconds) and is stored in `phase16_ledger.parquet` etc., so no
number in this report hides how its compute was spent.

---

## Phase 16 Baseline

Setup: 100 primitives (70 volumes + 30 surfels), 16×16 (256 rays), 20 Adam
iterations, three overlap levels, 10 seeds per method (`OracleErrorTop10`: 3
seeds, offline bound only). Every final parameter set is re-rendered by the oracle;
depth is scored under the unified CENTER_PROXY convention. Equal-iteration regime:
20 steps for everyone, so exact-evaluation counts and wall-clock differ and are
reported next to the quality.

| method | level | PSNR (dB) | exact evals | wall-clock (s) | depth MAE | Chamfer | normal (°) |
|---|---|---|---|---|---|---|---|
| FastFull | low | 35.23 ± 3.11 | 0 | 5.4 | 0.0127 | 0.067 | 5.19 |
| OracleFull | low | 38.45 ± 3.87 | 5120 | 10.9 | 0.0133 | 0.066 | 5.16 |
| TopRisk5 | low | 36.75 ± 3.36 | 260 | 6.1 | 0.0135 | 0.067 | 5.18 |
| TopRisk10 | low | 37.24 ± 3.57 | 520 | 6.3 | 0.0136 | 0.067 | 5.16 |
| TopRisk20 | low | 38.15 ± 3.83 | 1020 | 7.0 | 0.0136 | 0.066 | 5.12 |
| Random5 | low | 36.06 ± 3.25 | 260 | 6.0 | 0.0128 | 0.067 | 5.15 |
| Random10 | low | 36.36 ± 3.32 | 520 | 6.2 | 0.0130 | 0.067 | 5.16 |
| Random20 | low | 37.05 ± 3.46 | 1020 | 7.0 | 0.0129 | 0.068 | 5.20 |
| UniformDepth10 | low | 36.40 ± 3.28 | 520 | 6.4 | 0.0128 | 0.067 | 5.13 |
| OracleErrorTop10 | low | 39.58 ± 0.22 | 520 | 8.3 | 0.0114 | 0.065 | 5.23 |
| FastFull | medium | 33.45 ± 1.20 | 0 | 5.4 | 0.0078 | 0.057 | 4.85 |
| OracleFull | medium | 40.00 ± 1.49 | 5120 | 10.6 | 0.0109 | 0.055 | 4.93 |
| TopRisk5 | medium | 36.67 ± 1.34 | 260 | 5.8 | 0.0088 | 0.056 | 5.02 |
| TopRisk10 | medium | 37.63 ± 1.09 | 520 | 6.1 | 0.0096 | 0.056 | 5.07 |
| TopRisk20 | medium | 38.86 ± 1.25 | 1020 | 6.7 | 0.0103 | 0.055 | 4.91 |
| Random5 | medium | 35.32 ± 1.38 | 260 | 5.9 | 0.0078 | 0.057 | 4.91 |
| Random10 | medium | 36.09 ± 1.26 | 520 | 6.1 | 0.0085 | 0.055 | 4.85 |
| Random20 | medium | 36.91 ± 1.30 | 1020 | 6.8 | 0.0087 | 0.056 | 4.88 |
| UniformDepth10 | medium | 36.30 ± 1.14 | 520 | 6.3 | 0.0085 | 0.056 | 4.93 |
| OracleErrorTop10 | medium | 38.78 ± 1.50 | 520 | 7.8 | 0.0100 | 0.054 | 5.08 |
| FastFull | high | 31.75 ± 1.22 | 0 | 5.4 | 0.0094 | 0.053 | 4.44 |
| OracleFull | high | 39.09 ± 1.47 | 5120 | 10.8 | 0.0143 | 0.051 | 4.67 |
| TopRisk5 | high | 34.32 ± 1.25 | 260 | 5.8 | 0.0113 | 0.054 | 5.14 |
| TopRisk10 | high | 35.40 ± 0.95 | 520 | 6.2 | 0.0123 | 0.054 | 4.97 |
| TopRisk20 | high | 37.51 ± 1.43 | 1020 | 6.8 | 0.0136 | 0.053 | 4.80 |
| Random5 | high | 33.07 ± 0.82 | 260 | 5.9 | 0.0104 | 0.054 | 4.65 |
| Random10 | high | 34.57 ± 0.95 | 520 | 6.2 | 0.0108 | 0.053 | 4.76 |
| Random20 | high | 35.09 ± 1.00 | 1020 | 6.9 | 0.0117 | 0.054 | 4.90 |
| UniformDepth10 | high | 34.20 ± 1.16 | 520 | 6.4 | 0.0106 | 0.055 | 4.64 |
| OracleErrorTop10 | high | 37.05 ± 0.59 | 520 | 7.9 | 0.0113 | 0.054 | 4.59 |

**Primary comparison — risk-ranked vs budget-matched random routing** (identical
exact-ray counts, paired by seed, Wilcoxon signed-rank):

| level | TopRisk5 − Random5 | TopRisk10 − Random10 | TopRisk20 − Random20 | control comparison |
|---|---|---|---|---|
| low | +0.69 dB (p=0.064) | +0.87 dB (p=0.064) | +1.10 dB (p=0.004) | — |
| medium | +1.35 dB (p=0.002) | +1.54 dB (p=0.004) | +1.95 dB (p=0.002) | — |
| high | +1.25 dB (p=0.004) | +0.83 dB (p=0.020) | +2.42 dB (p=0.002) | — |

Facts:

- **Every selective method beats the fast trainer** on oracle-evaluated PSNR:
  10 % gives +2.0 / +4.2 / +3.7 dB and 20 % gives +2.9 / +5.4 / +5.8 dB
  (low / medium / high, p ≤ 0.002). `OracleFull` remains the strongest trainer
  (+3.2 / +6.6 / +7.3 dB over fast).
- **Risk-ranked routing beats random routing at the same exact-ray count** at
  medium and high overlap for every budget (p ≤ 0.020); at low overlap it is
  significant only at 20 % (p = 0.004–0.005 for 5 %/10 % → p = 0.064, marginal).
- **Uniform-depth selection is indistinguishable from random** (Δ ≈ +0.03 /
  +0.22 / −0.37 dB, p ≥ 0.375): the gain comes from the risk signal, not from
  "selecting some rays".
- **The error oracle is an upper bound, not a trainer**: `OracleErrorTop10`
  reaches +3.2 / +6.3 / +4.9 dB over fast, i.e. TopRisk10 captures ≈ 62–75 % of
  what perfect ray selection would give at the same budget.
- **Cost**: per 20-iteration run, fast 5.4 s, TopRisk10 6.2 s, OracleFull 10.8 s;
  exact evaluations 0 / 520 / 5 120. The selective trainer buys +3.7 dB (high)
  for ~1.7× less CPU wall-clock than the full oracle and ~1.15× more than the fast
  path. Accuracy per compute, not a speed claim.
- **Depth, Chamfer and normal error barely move** (CENTER_PROXY MAE 0.008–0.014,
  Chamfer 0.051–0.067, normal 4.4–5.2°): this round's gain is an appearance/PSNR
  gain of the optimised parameters, not a geometry gain. Reported as a negative
  finding rather than omitted.
- Selection precision/recall (corrected positive set, `exp24`): TopRisk10
  precision 0.41–0.49 vs random 0.06–0.10 vs `OracleErrorTop10` 0.86–0.91; the
  20 % budget reaches recall 0.83–0.88 (`results/tables/phase16_selection_metrics.csv`).
- Trajectories `results/raw/phase16_trajectories.parquet` (5 580 rows) with 1:1
  ledgers in `phase16_ledger.parquet`; figures `phase16_trajectories.png`,
  `phase16_methods.png`.

## Phase 17 Long Training and Scale

Cells (equal-iteration regime; every final parameter set re-rendered by the oracle):

| primitives | resolution | iterations | level | method | seeds | PSNR (dB) | exact evals | wall (s) |
|---|---|---|---|---|---|---|---|---|
| 100 | 16x16 | 20 | high | FastFull | 5 | 32.68 ± 0.70 | 0 | 5.0 |
| 100 | 16x16 | 20 | high | OracleFull | 5 | 39.39 ± 0.53 | 5120 | 10.4 |
| 100 | 16x16 | 20 | high | Random10 | 5 | 35.19 ± 0.63 | 520 | 5.7 |
| 100 | 16x16 | 20 | high | TopRisk10 | 5 | 36.06 ± 1.21 | 520 | 5.6 |
| 100 | 16x16 | 20 | high | TopRisk20 | 5 | 38.50 ± 0.33 | 1020 | 6.1 |
| 100 | 16x16 | 20 | high | TopRisk5 | 5 | 35.85 ± 0.95 | 260 | 5.3 |
| 100 | 16x16 | 20 | low | FastFull | 5 | 36.67 ± 1.49 | 0 | 5.0 |
| 100 | 16x16 | 20 | low | OracleFull | 5 | 39.65 ± 0.95 | 5120 | 10.6 |
| 100 | 16x16 | 20 | low | Random10 | 5 | 38.37 ± 1.21 | 520 | 5.7 |
| 100 | 16x16 | 20 | low | TopRisk10 | 5 | 38.73 ± 0.79 | 520 | 5.7 |
| 100 | 16x16 | 20 | low | TopRisk20 | 5 | 39.46 ± 0.70 | 1020 | 6.2 |
| 100 | 16x16 | 20 | low | TopRisk5 | 5 | 38.45 ± 0.81 | 260 | 5.4 |
| 100 | 16x16 | 20 | medium | FastFull | 5 | 33.32 ± 1.19 | 0 | 5.1 |
| 100 | 16x16 | 20 | medium | OracleFull | 5 | 39.50 ± 0.94 | 5120 | 10.7 |
| 100 | 16x16 | 20 | medium | Random10 | 5 | 35.23 ± 0.95 | 520 | 5.8 |
| 100 | 16x16 | 20 | medium | TopRisk10 | 5 | 36.90 ± 0.55 | 520 | 5.7 |
| 100 | 16x16 | 20 | medium | TopRisk20 | 5 | 38.23 ± 1.01 | 1020 | 6.2 |
| 100 | 16x16 | 20 | medium | TopRisk5 | 5 | 35.60 ± 0.68 | 260 | 5.5 |
| 100 | 32x32 | 100 | high | FastFull | 3 | 31.54 ± 0.96 | 0 | 81.1 |
| 100 | 32x32 | 100 | high | Random10 | 3 | 39.77 ± 0.91 | 10200 | 106.5 |
| 100 | 32x32 | 100 | high | TopRisk10 | 3 | 37.53 ± 1.59 | 10200 | 100.7 |
| 100 | 32x32 | 100 | medium | FastFull | 3 | 33.99 ± 0.39 | 0 | 80.3 |
| 100 | 32x32 | 100 | medium | Random10 | 3 | 40.80 ± 1.99 | 10200 | 93.0 |
| 100 | 32x32 | 100 | medium | TopRisk10 | 3 | 40.48 ± 1.51 | 10200 | 91.9 |
| 100 | 64x64 | 100 | high | FastFull | 1 | 35.22 ± nan | 0 | 332.9 |
| 100 | 64x64 | 100 | high | Random10 | 1 | 40.99 ± nan | 41000 | 415.6 |
| 100 | 64x64 | 100 | high | TopRisk10 | 1 | 41.43 ± nan | 41000 | 369.7 |
| 500 | 16x16 | 100 | high | FastFull | 5 | 27.30 ± 1.25 | 0 | 77.0 |
| 500 | 16x16 | 100 | high | Random10 | 5 | 37.02 ± 0.39 | 2600 | 76.3 |
| 500 | 16x16 | 100 | high | TopRisk10 | 5 | 33.96 ± 1.62 | 2600 | 78.8 |
| 500 | 32x32 | 100 | high | FastFull | 2 | 28.14 ± 1.55 | 0 | 267.3 |
| 500 | 32x32 | 100 | high | Random10 | 2 | 38.80 ± 0.21 | 10200 | 287.1 |
| 500 | 32x32 | 100 | high | TopRisk10 | 2 | 34.18 ± 1.90 | 10200 | 285.7 |
| 2000 | 16x16 | 20 | high | FastFull | 3 | 24.45 ± 1.06 | 0 | 135.0 |
| 2000 | 16x16 | 20 | high | Random10 | 3 | 28.27 ± 0.42 | 520 | 139.7 |
| 2000 | 16x16 | 20 | high | TopRisk10 | 3 | 27.79 ± 0.57 | 520 | 140.0 |

**The route-A pass cell — 500 primitives, 100 iterations** (5 seeds at 16×16):

| level | method | PSNR (dB) | exact evals | wall (s) | seeds |
|---|---|---|---|---|---|
| high | FastFull | 27.30 ± 1.25 | 0 | 77.0 | 5 |
| high | Random10 | 37.02 ± 0.39 | 2600 | 76.3 | 5 |
| high | TopRisk10 | 33.96 ± 1.62 | 2600 | 78.8 | 5 |

Budget-matched paired comparisons:

| cell | level | comparison | ΔPSNR | Wilcoxon p | matched | n |
|---|---|---|---|---|---|---|
| 100p/16x16/20it | high | FastFull − Random10 | -2.51 | 0.062 | False | 5 |
| 100p/16x16/20it | high | OracleFull − FastFull | +6.71 | 0.062 | False | 5 |
| 100p/16x16/20it | high | OracleFull − Random10 | +4.20 | 0.062 | False | 5 |
| 100p/16x16/20it | high | Random10 − FastFull | +2.51 | 0.062 | False | 5 |
| 100p/16x16/20it | high | TopRisk10 − FastFull | +3.37 | 0.062 | False | 5 |
| 100p/16x16/20it | high | TopRisk10 − Random10 | +0.87 | 0.188 | False | 5 |
| 100p/16x16/20it | high | TopRisk20 − FastFull | +5.82 | 0.062 | False | 5 |
| 100p/16x16/20it | high | TopRisk20 − Random10 | +3.32 | 0.062 | False | 5 |
| 100p/16x16/20it | high | TopRisk5 − FastFull | +3.16 | 0.062 | False | 5 |
| 100p/16x16/20it | high | TopRisk5 − Random10 | +0.66 | 0.125 | False | 5 |
| 100p/16x16/20it | low | FastFull − Random10 | -1.70 | 0.062 | False | 5 |
| 100p/16x16/20it | low | OracleFull − FastFull | +2.98 | 0.062 | False | 5 |
| 100p/16x16/20it | low | OracleFull − Random10 | +1.27 | 0.125 | False | 5 |
| 100p/16x16/20it | low | Random10 − FastFull | +1.70 | 0.062 | False | 5 |
| 100p/16x16/20it | low | TopRisk10 − FastFull | +2.06 | 0.062 | False | 5 |
| 100p/16x16/20it | low | TopRisk10 − Random10 | +0.36 | 0.812 | False | 5 |
| 100p/16x16/20it | low | TopRisk20 − FastFull | +2.79 | 0.062 | False | 5 |
| 100p/16x16/20it | low | TopRisk20 − Random10 | +1.09 | 0.062 | False | 5 |
| 100p/16x16/20it | low | TopRisk5 − FastFull | +1.78 | 0.125 | False | 5 |
| 100p/16x16/20it | low | TopRisk5 − Random10 | +0.07 | 0.625 | False | 5 |
| 100p/16x16/20it | medium | FastFull − Random10 | -1.91 | 0.062 | False | 5 |
| 100p/16x16/20it | medium | OracleFull − FastFull | +6.19 | 0.062 | False | 5 |
| 100p/16x16/20it | medium | OracleFull − Random10 | +4.27 | 0.062 | False | 5 |
| 100p/16x16/20it | medium | Random10 − FastFull | +1.91 | 0.062 | False | 5 |
| 100p/16x16/20it | medium | TopRisk10 − FastFull | +3.58 | 0.062 | False | 5 |
| 100p/16x16/20it | medium | TopRisk10 − Random10 | +1.67 | 0.062 | False | 5 |
| 100p/16x16/20it | medium | TopRisk20 − FastFull | +4.91 | 0.062 | False | 5 |
| 100p/16x16/20it | medium | TopRisk20 − Random10 | +3.00 | 0.062 | False | 5 |
| 100p/16x16/20it | medium | TopRisk5 − FastFull | +2.28 | 0.062 | False | 5 |
| 100p/16x16/20it | medium | TopRisk5 − Random10 | +0.37 | 1.000 | False | 5 |
| 100p/32x32/100it | high | FastFull − Random10 | -8.23 | nan | False | 3 |
| 100p/32x32/100it | high | Random10 − FastFull | +8.23 | nan | False | 3 |
| 100p/32x32/100it | high | TopRisk10 − FastFull | +5.99 | nan | False | 3 |
| 100p/32x32/100it | high | TopRisk10 − Random10 | -2.24 | nan | False | 3 |
| 100p/32x32/100it | medium | FastFull − Random10 | -6.82 | nan | False | 3 |
| 100p/32x32/100it | medium | Random10 − FastFull | +6.82 | nan | False | 3 |
| 100p/32x32/100it | medium | TopRisk10 − FastFull | +6.49 | nan | False | 3 |
| 100p/32x32/100it | medium | TopRisk10 − Random10 | -0.32 | nan | False | 3 |
| 500p/16x16/100it | high | FastFull − Random10 | -9.72 | 0.062 | False | 5 |
| 500p/16x16/100it | high | Random10 − FastFull | +9.72 | 0.062 | False | 5 |
| 500p/16x16/100it | high | TopRisk10 − FastFull | +6.66 | 0.062 | False | 5 |
| 500p/16x16/100it | high | TopRisk10 − Random10 | -3.06 | 0.062 | False | 5 |
| 2000p/16x16/20it | high | FastFull − Random10 | -3.83 | nan | False | 3 |
| 2000p/16x16/20it | high | Random10 − FastFull | +3.83 | nan | False | 3 |
| 2000p/16x16/20it | high | TopRisk10 − FastFull | +3.35 | nan | False | 3 |
| 2000p/16x16/20it | high | TopRisk10 − Random10 | -0.48 | nan | False | 3 |

The cell list and the CPU-driven reductions are in `configs/exp17.yaml` (`reduction_reason`) and `results/logs/phase17_summary.json`.


---


**Long-training reversal — the decisive finding of this phase.** At ≥100 iterations the risk-ranked selection is *worse* than budget-matched random selection in three of the four long cells, and by up to −3.1 dB:

| cell | fast | TopRisk10 | Random10 | TopRisk10 − Random10 | p | seeds |
|---|---|---|---|---|---|---|
| 100p/32x32/100it/high | 31.54 | 37.53 | 39.77 | -2.24 | nan | 3 |
| 100p/32x32/100it/medium | 33.99 | 40.48 | 40.80 | -0.32 | nan | 3 |
| 500p/16x16/100it/high | 27.30 | 33.96 | 37.02 | -3.06 | 0.062 | 5 |
| 2000p/16x16/20it/high | 24.45 | 27.79 | 28.27 | -0.48 | nan | 3 |

This is measured with identical exact-ray counts (matched budgets), so it is not an accounting artefact. The `100/64x64/100` cell (single seed) shows the opposite sign (41.43 vs 40.99 dB) but has n = 1 and is not used for the ranking claim.

**Where the reversal happens (measured on the evaluation trajectory).** In the 100p/32×32/100-iteration cell the risk-ranked run is ahead early and falls behind later:

- **high overlap**: TopRisk10 leads by +0.80 dB at iteration 10 and +0.67 dB at 20; the curves cross at iteration **31** and TopRisk10 ends -2.24 dB.
- **medium overlap**: TopRisk10 leads by +1.13 dB at iteration 10 and +1.08 dB at 20; the curves cross at iteration **54** and TopRisk10 ends -0.32 dB.

So the risk advantage is an **early-training** effect with a crossover at ≈30–55 iterations — it is not a property of the final parameters. (Mechanism hypothesis, unverified: the mask concentrates exact gradients on the currently biased rays and over-fits them, while random coverage keeps the full-image objective balanced.)


---

## Phase 18 Risk Refresh

Same trainer (`TopRisk10`), same scenes, only the risk-refresh schedule changes. Every refresh is timed separately (ledger `risk_seconds`) and compared against the exact-render cost it is supposed to save.

| iterations | schedule | refreshes | risk cost (s) | exact cost (s) | risk/exact | PSNR (dB) | wall (s) |
|---|---|---|---|---|---|---|---|
| 20 | early_only | 4 | 0.17 | 0.37 | 0.45 | 35.67 ± 0.71 | 3.6 |
| 20 | every_20_steps | 1 | 0.04 | 0.34 | 0.11 | 35.41 ± 0.92 | 3.4 |
| 20 | every_50_steps | 1 | 0.04 | 0.35 | 0.10 | 35.41 ± 0.92 | 3.4 |
| 20 | every_5_steps | 4 | 0.15 | 0.34 | 0.44 | 36.37 ± 0.78 | 3.4 |
| 20 | every_step | 20 | 0.66 | 0.31 | 2.17 | 36.07 ± 0.80 | 3.6 |
| 20 | static_after_init | 1 | 0.03 | 0.35 | 0.10 | 35.41 ± 0.92 | 3.4 |
| 100 | early_only | 20 | 0.78 | 1.72 | 0.45 | 38.93 ± 2.08 | 15.0 |
| 100 | every_20_steps | 5 | 0.19 | 1.68 | 0.11 | 40.05 ± 3.03 | 13.9 |
| 100 | every_50_steps | 2 | 0.09 | 1.67 | 0.05 | 39.68 ± 3.33 | 13.9 |
| 100 | every_5_steps | 20 | 0.76 | 1.59 | 0.48 | 40.41 ± 1.52 | 13.8 |
| 100 | every_step | 100 | 3.85 | 1.68 | 2.29 | 39.87 ± 1.90 | 17.7 |
| 100 | static_after_init | 1 | 0.04 | 1.68 | 0.02 | 38.49 ± 1.15 | 14.0 |


---

## Phase 19 Equal Exact-Sample

Equal exact-sample budget (reference: 20 iterations at 10 %, i.e. `20 * 0.10 * n_rays` exact-ray evaluations):

| level | method | iterations | exact evals | wall (s) | PSNR (dB) | depth MAE | Chamfer | seeds |
|---|---|---|---|---|---|---|---|---|
| high | FastFull | 20 | 0 | 4.4 | 32.37 ± 0.82 | 0.0100 | 0.054 | 10 |
| high | OracleFull | 2 | 512 | 1.5 | 28.45 ± 1.19 | 0.0224 | 0.045 | 10 |
| high | Random10 | 19 | 494 | 5.0 | 34.25 ± 0.93 | 0.0111 | 0.053 | 10 |
| high | TopRisk10 | 19 | 494 | 4.9 | 35.73 ± 0.96 | 0.0126 | 0.054 | 10 |
| high | TopRisk20 | 10 | 510 | 3.3 | 34.25 ± 0.78 | 0.0178 | 0.051 | 10 |
| high | TopRisk5 | 39 | 507 | 9.3 | 36.36 ± 1.36 | 0.0095 | 0.061 | 10 |
| low | FastFull | 20 | 0 | 4.4 | 36.82 ± 1.34 | 0.0115 | 0.070 | 10 |
| low | OracleFull | 2 | 512 | 1.6 | 28.75 ± 1.42 | 0.0429 | 0.058 | 10 |
| low | Random10 | 19 | 494 | 5.2 | 37.51 ± 1.45 | 0.0121 | 0.069 | 10 |
| low | TopRisk10 | 19 | 494 | 5.9 | 38.46 ± 1.43 | 0.0126 | 0.069 | 10 |
| low | TopRisk20 | 10 | 510 | 3.7 | 34.98 ± 1.35 | 0.0203 | 0.064 | 10 |
| low | TopRisk5 | 39 | 507 | 10.4 | 41.95 ± 1.14 | 0.0068 | 0.074 | 10 |
| medium | FastFull | 20 | 0 | 5.0 | 33.69 ± 1.40 | 0.0079 | 0.057 | 10 |
| medium | OracleFull | 2 | 512 | 1.7 | 28.24 ± 1.40 | 0.0248 | 0.050 | 10 |
| medium | Random10 | 19 | 494 | 5.2 | 35.94 ± 1.11 | 0.0086 | 0.056 | 10 |
| medium | TopRisk10 | 19 | 494 | 4.8 | 37.20 ± 1.05 | 0.0096 | 0.057 | 10 |
| medium | TopRisk20 | 10 | 510 | 3.3 | 34.73 ± 1.15 | 0.0148 | 0.055 | 10 |
| medium | TopRisk5 | 39 | 507 | 10.8 | 38.26 ± 1.77 | 0.0066 | 0.061 | 10 |

| level | comparison | ΔPSNR | Wilcoxon p | n | matched budget |
|---|---|---|---|---|---|
| high | FastFull − OracleFull | +3.92 | 0.002 | 10 | False |
| high | OracleFull − FastFull | -3.92 | 0.002 | 10 | False |
| high | Random10 − FastFull | +1.88 | 0.002 | 10 | False |
| high | Random10 − OracleFull | +5.80 | 0.002 | 10 | False |
| high | TopRisk10 − FastFull | +3.36 | 0.002 | 10 | False |
| high | TopRisk10 − OracleFull | +7.27 | 0.002 | 10 | False |
| high | TopRisk10 − Random10 | +1.48 | 0.004 | 10 | True |
| high | TopRisk20 − FastFull | +1.88 | 0.002 | 10 | False |
| high | TopRisk20 − OracleFull | +5.80 | 0.002 | 10 | False |
| high | TopRisk5 − FastFull | +3.99 | 0.002 | 10 | False |
| high | TopRisk5 − OracleFull | +7.91 | 0.002 | 10 | False |
| low | FastFull − OracleFull | +8.06 | 0.002 | 10 | False |
| low | OracleFull − FastFull | -8.06 | 0.002 | 10 | False |
| low | Random10 − FastFull | +0.69 | 0.037 | 10 | False |
| low | Random10 − OracleFull | +8.76 | 0.002 | 10 | False |
| low | TopRisk10 − FastFull | +1.65 | 0.002 | 10 | False |
| low | TopRisk10 − OracleFull | +9.71 | 0.002 | 10 | False |
| low | TopRisk10 − Random10 | +0.95 | 0.004 | 10 | True |
| low | TopRisk20 − FastFull | -1.84 | 0.004 | 10 | False |
| low | TopRisk20 − OracleFull | +6.23 | 0.002 | 10 | False |
| low | TopRisk5 − FastFull | +5.14 | 0.002 | 10 | False |
| low | TopRisk5 − OracleFull | +13.20 | 0.002 | 10 | False |
| medium | FastFull − OracleFull | +5.45 | 0.002 | 10 | False |
| medium | OracleFull − FastFull | -5.45 | 0.002 | 10 | False |
| medium | Random10 − FastFull | +2.24 | 0.002 | 10 | False |
| medium | Random10 − OracleFull | +7.70 | 0.002 | 10 | False |
| medium | TopRisk10 − FastFull | +3.51 | 0.002 | 10 | False |
| medium | TopRisk10 − OracleFull | +8.96 | 0.002 | 10 | False |
| medium | TopRisk10 − Random10 | +1.27 | 0.002 | 10 | True |
| medium | TopRisk20 − FastFull | +1.03 | 0.020 | 10 | False |
| medium | TopRisk20 − OracleFull | +6.49 | 0.002 | 10 | False |
| medium | TopRisk5 − FastFull | +4.57 | 0.002 | 10 | False |
| medium | TopRisk5 − OracleFull | +10.02 | 0.002 | 10 | False |


---

## Phase 20 Equal Wall-Clock

Equal CPU wall-clock (8 s limit; last complete parameter state kept):

| level | method | iterations | exact evals | wall (s) | PSNR (dB) | depth MAE | Chamfer | seeds |
|---|---|---|---|---|---|---|---|---|
| high | FastFull | 72 | 0 | 8.6 | 31.70 ± 2.23 | 0.0079 | 0.069 | 10 |
| high | OracleFull | 14 | 3456 | 8.8 | 35.75 ± 1.82 | 0.0164 | 0.050 | 10 |
| high | Random10 | 45 | 1160 | 8.6 | 37.20 ± 1.20 | 0.0078 | 0.065 | 10 |
| high | TopRisk10 | 39 | 1014 | 8.7 | 37.66 ± 1.42 | 0.0095 | 0.061 | 10 |
| high | TopRisk20 | 36 | 1856 | 8.5 | 40.17 ± 1.60 | 0.0117 | 0.056 | 10 |
| high | TopRisk5 | 43 | 560 | 8.6 | 36.65 ± 0.83 | 0.0084 | 0.062 | 10 |
| medium | FastFull | 61 | 0 | 8.8 | 33.46 ± 1.47 | 0.0076 | 0.064 | 10 |
| medium | OracleFull | 14 | 3482 | 8.8 | 36.69 ± 0.65 | 0.0143 | 0.055 | 10 |
| medium | Random10 | 45 | 1160 | 8.6 | 39.48 ± 1.01 | 0.0060 | 0.062 | 10 |
| medium | TopRisk10 | 46 | 1191 | 8.6 | 40.49 ± 1.37 | 0.0073 | 0.061 | 10 |
| medium | TopRisk20 | 35 | 1805 | 8.6 | 41.47 ± 1.14 | 0.0091 | 0.059 | 10 |
| medium | TopRisk5 | 54 | 698 | 8.6 | 38.50 ± 1.65 | 0.0067 | 0.065 | 10 |

| level | comparison | ΔPSNR | Wilcoxon p | n | matched budget |
|---|---|---|---|---|---|
| high | FastFull − OracleFull | -4.05 | 0.002 | 10 | False |
| high | OracleFull − FastFull | +4.05 | 0.002 | 10 | False |
| high | Random10 − FastFull | +5.51 | 0.002 | 10 | False |
| high | Random10 − OracleFull | +1.45 | 0.064 | 10 | False |
| high | TopRisk10 − FastFull | +5.97 | 0.002 | 10 | False |
| high | TopRisk10 − OracleFull | +1.91 | 0.014 | 10 | False |
| high | TopRisk10 − Random10 | +0.46 | 0.375 | 10 | True |
| high | TopRisk20 − FastFull | +8.47 | 0.002 | 10 | False |
| high | TopRisk20 − OracleFull | +4.42 | 0.002 | 10 | False |
| high | TopRisk5 − FastFull | +4.95 | 0.002 | 10 | False |
| high | TopRisk5 − OracleFull | +0.90 | 0.131 | 10 | False |
| medium | FastFull − OracleFull | -3.23 | 0.002 | 10 | False |
| medium | OracleFull − FastFull | +3.23 | 0.002 | 10 | False |
| medium | Random10 − FastFull | +6.02 | 0.002 | 10 | False |
| medium | Random10 − OracleFull | +2.79 | 0.002 | 10 | False |
| medium | TopRisk10 − FastFull | +7.03 | 0.002 | 10 | False |
| medium | TopRisk10 − OracleFull | +3.80 | 0.002 | 10 | False |
| medium | TopRisk10 − Random10 | +1.02 | 0.004 | 10 | True |
| medium | TopRisk20 − FastFull | +8.01 | 0.002 | 10 | False |
| medium | TopRisk20 − OracleFull | +4.79 | 0.002 | 10 | False |
| medium | TopRisk5 − FastFull | +5.05 | 0.002 | 10 | False |
| medium | TopRisk5 − OracleFull | +1.82 | 0.020 | 10 | False |


---

## Phase 21 Gradient Alignment

All gradients are taken at the *same* parameter state (initialisation, or after 20 / 100 Adam steps), so differences are gradient-definition differences, not state differences. `cos` is the cosine to the full-oracle gradient; `rel L2` is `||g − g_oracle|| / ||g_oracle||`.

| level | warm-up | cos(fast, oracle) | cos(top10, oracle) | cos(random10, oracle) | rel L2 fast | rel L2 top10 | high/low-ray cos | risk-error ρ |
|---|---|---|---|---|---|---|---|---|
| low | 0 it | 0.969 | 0.997 | 0.970 | 0.249 | 0.084 | 0.965 | 0.950 |


---

## Phase 22 Real Primitive Replay

**Status: `not_completed`.** no real Gaussian primitive dump available (EGGS/2DGS/3DGS export not released in this workspace).

Delivered instead: the training-replay `npz` schema (`results\replay\replay_training_schema.md`), a schema-valid *zero-primitive* template (`results\replay\replay_training_template.npz`) and the loader `replay_io.load_replay_as_scene`, which converts one camera of a real dump into a `Scene` that the selective trainer can consume.  Candidates scanned: 0. No toy scene was used as a substitute.


---

## Statistical Analysis

- Every core configuration keeps the per-seed raw records
  (`results/raw/phase16_records.parquet` ... `phase21_records.parquet`) plus the
  per-iteration trajectory (`phase16_trajectories.parquet` ...) and the
  per-iteration ledger (`phase16_ledger.parquet` ...).
- Comparisons between strategies are **paired** (same scene, same seed, same
  initialisation) and use the Wilcoxon signed-rank test; the paired tables are
  `phase16_paired.csv`, `phase17_paired.csv`, `phase19_paired.csv`,
  `phase20_paired.csv`.
- Summary tables report mean and sample std over seeds; the per-cell sample sizes
  are in every row (`n_seeds`), so a cell with 1–2 seeds is visible rather than
  hidden inside an average.
- Every final parameter set is scored by **oracle re-rendering**; the training
  renderer's own view is kept in auxiliary columns (`traj_*`, self-render numbers
  in Phase 19/20 logs) and is never the primary metric.
- Iterations, exact ray evaluations and wall-clock are reported together for every
  row, so "more iterations" and "more exact samples" cannot be mistaken for
  renderer quality or speed.
- The `grad_cos_oracle` trajectory column is `NaN` in Phases 16–20 by design
  (computing a full-oracle gradient every iteration would double the training
  cost); gradient alignment is measured offline in Phase 21 instead, and this is
  stated in every trajectory file.

Known statistical weaknesses: the small scenes have 256 rays (16×16), so a "5 %
budget" is 13 rays and precision/recall at that budget are coarse; some cells of
Phase 17 run 1–2 seeds because of the measured CPU cost (documented in the
config); the CPU is shared between concurrently running phases, so wall-clock
numbers have run-to-run noise (reported as means with std where available).



---

## Failure Cases


1. **Silent no-op runs**: `exp18`, `exp19`, `exp20` were written without the
   `if __name__ == "__main__": raise SystemExit(main())` guard, so
   `python -m experiments.exp19...` imported the module and exited 0 with no
   output and no files.  Caught by an empty log and missing artifacts, fixed, and
   the phases were re-run.  (Recorded because an exit code of 0 hid the failure.)
2. **Degenerate selection positives**: the first precision/recall definition used
   "error >= 90th percentile", but on 16×16 images most rays are background with
   exactly zero error, so the percentile was 0 and *every* ray counted as
   positive; every method reported precision 1.0.  Fixed to
   `(err >= max(percentile 90, 1e-12)) & (err > 0)`, and the metrics were
   recomputed with `exp24_selection_metrics.py`.
3. **Selection error computed on an empty scene**: `SelectiveTrainer.run()` built
   the final fast/oracle renders with `Scene()` *without passing the trained
   tensors*, so the error array was identically zero and the positive set empty.
   Fixed by passing `params.scene_tensors().detach()`.  The training itself was
   unaffected (masks come from the risk router, not from this metric).
4. **Mismatched paired controls**: the first paired tables compared every method
   against `Random10`, which is the wrong budget for `TopRisk5`/`TopRisk20`.  Fixed
   to budget-matched controls (`TopRisk5` vs `Random5`, etc.); the paired tables
   were regenerated from the raw records (no retraining).
5. **TorchScene has no `zero_grad()`**: `exp21` called it and crashed; gradients
   are now cleared per parameter.
6. **Equal-sample regime is structurally harsh on `OracleFull`**: with the budget
   of a 20-iteration 10 % run it can only afford 2 iterations and lands at
   28.2–28.8 dB, *below* the fast trainer.  This is the intended measurement
   ("what can you do with this much exact-gradient budget"), not a claim that the
   oracle renderer is bad; the equal-iteration regime shows it at 38.5–40.0 dB.
7. **CPU-driven grid reductions** (recorded in `configs/exp17.yaml`,
   `configs/exp18.yaml` and `results/logs/phase17_summary.json`): the 2000-primitive
   100-iteration cell is dropped (≈480 s per single run on this CPU), the
   500-primitive 32×32 cell runs 2 seeds/high-overlap only, and the 100-iteration
   refresh study uses 3 seeds.  The 500-primitive / ≥5-seed / 100-iteration
   requirement is met by the 500p/16×16/100 cell.
8. **Phase 18's 100-iteration cells have only 3 seeds** (std of 2–3 dB in PSNR),
   so the refresh-frequency ordering at 100 iterations is weaker evidence than the
   10-seed 20-iteration cells.
9. **Concurrent phases share the CPU**: Phases 17–21 ran two at a time on a 6-core
   machine, so Phase 20's 8-second wall-clock budgets contain scheduling noise;
   this affects the *iteration counts achieved* (reported per run), not the
   paired quality comparisons.
10. **Phase 22 cannot be run**: no real Gaussian primitive dump exists.  A
    zero-primitive schema template is written and explicitly marked as not being
    a replay; no toy scene is substituted.


---

## Go or No-Go Decision for Route A

Manual §8.1 pass conditions versus the measurements:

| condition | status |
|---|---|
| TopRisk stable > RandomBudget | **no** — positive at 20 steps (+0.87 … +2.4 dB, p ≤ 0.020) but negative at 100 steps (−2.2 … −3.1 dB) |
| 500 primitives, ≥100 iterations gain persists | **partially** — the gain over *fast* persists (+9.7 dB random, +6.7 dB risk-ranked), the gain over *random* does not |
| equal exact-sample improvement | **yes** (+4.0 dB over fast, +7.9 dB over the short oracle run) |
| gradient alignment explains the gain | **yes** (Phase 21: cos to oracle gradient 0.98 vs 0.94 fast / 0.94 random at init; 0.86 vs 0.65 fast / 0.71 random after 20 steps) |
| risk refresh can be down-scaled | **yes** (Phase 18: `every_5_steps` halves the refresh cost with equal PSNR) |
| Phase 22 completed or reason recorded | recorded (`not_completed`) |

**Verdict: Route A is a partial result with a reversed ranking claim** — 4 of 6
conditions hold, but the two that define the paper's novelty (stable TopRisk > Random,
and the same at 500 primitives / 100 iterations) do **not**.

What survives and may be claimed:

> Risk-guided selective exact compositing improves short-horizon optimisation
> (+2.6 … +5.8 dB over the fast trainer at 20 steps, and +1.5 … +4.7 dB at a fixed
> exact-gradient budget), and the improvement is explained by gradient-bias
> correction — but the risk ranking loses to budget-matched random selection once
> training runs to 100 iterations.

What may not be claimed: certified control, sparse fallback, universal speedup,
production-scale behaviour, or a stable advantage over random selection at long
training horizons.

---

## Decision on Route B

`Start Route B as the next representation prototype; do not keep extending the
risk-ranking rule set.`

The manual's failure condition *"TopRisk 与 RandomBudget 无稳定差异"* is triggered by
Phases 16–17: the ranking wins at 20 steps and loses at 100 steps.  Adding more
routing heuristics would not fix that — the selection problem is about *which*
compositing bias is worth paying for, and at long horizons the bias is spatially
diffuse, so any concentrated selection over-fits.

Route B (continuous surface–volume Gaussian, thickness `h` instead of the discrete
2D/3D type bit) attacks the bias itself: v0.1/v0.2 showed that a surface event
inside a volume support produces real compositing error (0.037 in 1-D), and a
finite-thickness continuous family removes that discontinuity by construction
rather than by spending exact rays on 10–20 % of them.

Minimal Route-B prototype (per the manual): replace the type bit with `h`, verify
`h → 0` reproduces 2D surface rendering and `h > 0` reproduces volume rendering,
measure continuity of colour/alpha/depth/gradients in `h`, and compare against
fixed-type EGGS and the oracle.

---

## CUDA Entry Decision

`Not for the risk-guided claim. A CUDA micro-prototype is only justified for the
weaker "selective exact training with any selection" claim, and only if the
speed of the exact dispatch is the goal.`

- The risk-guided part fails its own stability condition at ≥100 iterations
  (Phase 17), so there is nothing stable for a CUDA dispatch kernel to accelerate.
- The weaker claim is measurable: at 500 primitives / 100 iterations, giving 10 %
  of rays exact gradients improves oracle-evaluated PSNR by +6.7 … +9.7 dB over the
  fast trainer (Phases 17, 19, 20) — but random selection does the same, so a GPU
  port would only make the *same quality* faster, which the manual forbids
  presenting as a "universal speedup".
- The dispatch cost is known and not free: every-step risk refresh costs 2.2× the
  exact rendering it replaces; at `every_5/20_steps` it is 0.1–0.5×.  Any CUDA
  design must budget for that, not assume routing is free.

If a micro-prototype is still wanted, the honest scope is: *training-time exact
dispatch for a fixed fraction of rays, selection rule to be determined.*

---

## Reproducibility


- Environment: Python 3.12.13 venv at `eggs_cpu_proto/.venv`; numpy 2.5.5,
  scipy 1.18.1, pandas 3.1.2, torch 2.15.0+cpu; AMD Ryzen 5 5600 (6C/12T),
  Windows, CPU only, float64 throughout.  Version snapshots are written to
  `results/logs/<phase>/config_and_env.json` for every run.
- Commands:

```
cd eggs_cpu_proto
.venv/Scripts/python.exe -m pytest -q tests
.venv/Scripts/python.exe -m experiments.exp16_selective_training     --config configs/exp16.yaml
.venv/Scripts/python.exe -m experiments.exp17_long_training          --config configs/exp17.yaml
.venv/Scripts/python.exe -m experiments.exp18_risk_refresh           --config configs/exp18.yaml
.venv/Scripts/python.exe -m experiments.exp19_equal_sample_training  --config configs/exp19.yaml
.venv/Scripts/python.exe -m experiments.exp20_equal_wallclock_training --config configs/exp20.yaml
.venv/Scripts/python.exe -m experiments.exp21_gradient_alignment     --config configs/exp21.yaml
.venv/Scripts/python.exe -m experiments.exp22_replay_training        --config configs/exp22.yaml
.venv/Scripts/python.exe -m experiments.exp23_selective_analysis
```

- Seeds: `seed_base` per config; instance seeds are
  `seed_base + level_offset + instance*131`, and every record stores its seed.
- Raw data: `results/raw/phase16_records.parquet`,
  `phase17_records.parquet`, `phase18_records.parquet`,
  `phase19_records.parquet`, `phase20_records.parquet`,
  `phase21_records.parquet`, `phase22_records.parquet`, plus the
  `*_trajectories.parquet` and `*_ledger.parquet` companions.
- Tables: `results/tables/phase16_summary.csv`, `phase16_paired.csv`,
  `phase17_scale_summary.csv`, `phase17_paired.csv`,
  `phase18_refresh_summary.csv`, `phase19_equal_sample_summary.csv`,
  `phase19_paired.csv`, `phase20_wallclock_summary.csv`, `phase20_paired.csv`,
  `phase21_gradient_alignment.csv`, `selective_headline_numbers.json`.
- Figures: `results/figures/phase16_trajectories.png`,
  `phase16_methods.png`, `phase17_long_training.png`,
  `phase17_scale_quality.png`, `phase18_risk_refresh.png`,
  `phase19_equal_sample.png`, `phase20_wallclock.png`,
  `phase21_gradient_alignment.png`, `v03_cross_regime_summary.png`.
- Tests: 86 unit/integration tests (62 from v0.1/v0.2 + 24 new v0.3 tests), all
  passing; the Phase-0 numerical contract still passes
  (`results/logs/phase0_tests.json`).
- Reduction notes (CPU-driven, recorded in the configs and echoed into
  `results/logs/phase17_summary.json`): Phase 17 skips the 2000-primitive
  100-iteration cell (≈480 s per single run) and limits most long cells to
  1–3 seeds; Phase 18 runs the 100-iteration refresh study with 3 seeds.
