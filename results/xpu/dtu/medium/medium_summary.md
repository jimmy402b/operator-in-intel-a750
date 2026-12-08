# Phase 48 - XPU DTU medium grid (Intel Arc A750)

Mode: `PHASE48_XPU_MEDIUM` - XPU float32 training on the A750 with the Phase 38 initialisation; GT depth / STL cloud / ObsMask are evaluation-only; every metric is computed on the CPU float64 reference renderer

## Grid

- planned cells: 54 (scans [24, 55, 65], views [6, 12], methods ['ContinuousThickness', 'FixedSurface', 'FixedVolume'], seeds [0, 1, 2], iterations 100 x 3 methods x 3 seeds)
- completed cells: 23 / 54
- projected grid cost at the measured per-iteration cost: 2.4 h (see `cost_model` in the JSON)

## Per-cell results (all evaluation on the CPU float64 reference renderer)

| scan | views | method | seed | iters | loss first->last | PSNR test masked / unmasked (dB) | depth MAE (mm) | Chamfer mean / median (mm) | F@2 | F@5 | peak MB | s/iter | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 6 | ContinuousThickness | 0 | 100/100 | 0.3159->0.0662 | 12.51 / 10.20 | 105.4 | 28.280 / 11.185 | 0.032 | 0.120 | 2151 | 0.271 | ok |
| 24 | 6 | ContinuousThickness | 1 | 100/100 | 0.3642->0.0776 | 9.92 / 9.80 | 85.1 | 26.554 / 10.029 | 0.044 | 0.159 | 2151 | 0.199 | ok |
| 24 | 6 | ContinuousThickness | 2 | 100/100 | 0.2520->0.0659 | 12.12 / 10.71 | 87.5 | 24.664 / 9.780 | 0.039 | 0.155 | 2151 | 0.202 | ok |
| 55 | 6 | ContinuousThickness | 0 | 100/100 | 0.1737->0.0487 | 17.06 / 15.68 | 58.8 | 19.538 / 7.887 | 0.053 | 0.172 | 2151 | 0.260 | ok |
| 65 | 6 | ContinuousThickness | 0 | 100/100 | 0.2512->0.0674 | 12.16 / 12.80 | 98.0 | 21.175 / 11.009 | 0.053 | 0.196 | 2151 | 0.269 | ok |
| 65 | 6 | ContinuousThickness | 1 | 100/100 | 0.2671->0.0778 | 11.44 / 12.05 | 91.0 | 20.488 / 9.919 | 0.062 | 0.230 | 2151 | 0.200 | ok |
| 24 | 6 | FixedSurface | 0 | 100/100 | 0.3269->0.0766 | 11.80 / 10.00 | 104.0 | 27.687 / 11.074 | 0.034 | 0.124 | 2051 | 0.279 | ok |
| 55 | 6 | FixedSurface | 0 | 100/100 | 0.1815->0.0429 | 16.85 / 15.90 | 48.6 | 17.472 / 7.783 | 0.063 | 0.201 | 2050 | 0.271 | ok |
| 65 | 6 | FixedSurface | 0 | 100/100 | 0.2572->0.0670 | 12.30 / 12.57 | 85.0 | 19.174 / 9.546 | 0.074 | 0.241 | 2051 | 0.284 | ok |
| 24 | 6 | FixedVolume | 0 | 100/100 | 0.3034->0.0719 | 12.21 / 10.48 | 103.3 | 27.511 / 11.229 | 0.034 | 0.131 | 2051 | 0.288 | ok |
| 55 | 6 | FixedVolume | 0 | 100/100 | 0.1687->0.0647 | 17.21 / 15.75 | 64.3 | 19.514 / 6.779 | 0.060 | 0.198 | 2051 | 0.275 | ok |
| 65 | 6 | FixedVolume | 0 | 100/100 | 0.2426->0.0807 | 12.33 / 12.81 | 89.1 | 20.437 / 10.778 | 0.056 | 0.209 | 2051 | 0.271 | ok |
| 24 | 12 | ContinuousThickness | 0 | 100/100 | 0.3766->0.0419 | 16.17 / 13.83 | 43.5 | 18.156 / 7.867 | 0.056 | 0.205 | 4250 | 0.734 | ok |
| 24 | 12 | ContinuousThickness | 1 | 100/100 | 0.3293->0.0429 | 18.94 / 17.47 | 24.4 | 17.460 / 8.758 | 0.061 | 0.211 | 4250 | 0.701 | ok |
| 55 | 12 | ContinuousThickness | 0 | 100/100 | 0.2011->0.0473 | 17.97 / 17.50 | 50.7 | 18.166 / 7.660 | 0.056 | 0.200 | 4250 | 0.756 | ok |
| 65 | 12 | ContinuousThickness | 0 | 100/100 | 0.2820->0.0663 | 14.48 / 14.80 | 67.4 | 17.558 / 9.962 | 0.064 | 0.225 | 4250 | 0.882 | ok |
| 65 | 12 | ContinuousThickness | 1 | 100/100 | 0.2546->0.0602 | 14.93 / 15.20 | 55.5 | 16.549 / 10.683 | 0.075 | 0.262 | 4250 | 0.695 | ok |
| 24 | 12 | FixedSurface | 0 | 100/100 | 0.3888->0.0499 | 16.49 / 14.81 | 43.9 | 18.949 / 8.233 | 0.046 | 0.179 | 4048 | 0.724 | ok |
| 55 | 12 | FixedSurface | 0 | 100/100 | 0.2124->0.0489 | 17.92 / 17.56 | 43.3 | 19.127 / 7.736 | 0.054 | 0.184 | 4048 | 0.669 | ok |
| 65 | 12 | FixedSurface | 0 | 100/100 | 0.2960->0.0656 | 14.22 / 14.28 | 60.2 | 17.787 / 9.390 | 0.061 | 0.233 | 4048 | 0.759 | ok |
| 24 | 12 | FixedVolume | 0 | 100/100 | 0.3613->0.0534 | 16.11 / 13.86 | 44.4 | 20.624 / 8.635 | 0.047 | 0.184 | 4048 | 0.659 | ok |
| 55 | 12 | FixedVolume | 0 | 100/100 | 0.1872->0.0610 | 17.81 / 16.93 | 51.7 | 19.469 / 7.180 | 0.058 | 0.195 | 4048 | 0.671 | ok |
| 65 | 12 | FixedVolume | 0 | 100/100 | 0.2678->0.0688 | 14.62 / 14.89 | 63.8 | 18.450 / 10.206 | 0.064 | 0.236 | 4048 | 0.648 | ok |

## Per configuration (mean +/- std over the seeds/scans)

| views | method | cells | PSNR test unmasked | Chamfer mean (mm) | F@5 | s/iter |
|---|---|---|---|---|---|---|
| 6 | ContinuousThickness | 6 | 11.87 +/- 2.18 | 23.450 +/- 3.569 | 0.172 +/- 0.038 | 0.234 |
| 6 | FixedSurface | 3 | 12.82 +/- 2.96 | 21.444 +/- 5.473 | 0.189 +/- 0.060 | 0.278 |
| 6 | FixedVolume | 3 | 13.02 +/- 2.64 | 22.487 +/- 4.375 | 0.179 +/- 0.042 | 0.278 |
| 12 | ContinuousThickness | 5 | 15.76 +/- 1.65 | 17.578 +/- 0.662 | 0.221 +/- 0.025 | 0.754 |
| 12 | FixedSurface | 3 | 15.55 +/- 1.76 | 18.621 +/- 0.728 | 0.198 +/- 0.030 | 0.717 |
| 12 | FixedVolume | 3 | 15.22 +/- 1.56 | 19.514 +/- 1.087 | 0.205 +/- 0.027 | 0.660 |

## Acceptance

- cells_completed: `23`
- cells_planned: `54`
- cells_pending: `31`
- pending_cells_are_marked_pending_never_ok: `True`
- scans_completed: `[24, 55, 65]`
- n_scans_completed: `3`
- scans_required_by_manual: `3`
- scans_ok: `True`
- views_completed: `[6, 12]`
- six_and_twelve_views_present: `True`
- seeds_completed_per_config: `{'6views_ContinuousThickness': [0, 1, 2], '6views_FixedSurface': [0], '6views_FixedVolume': [0], '12views_ContinuousThickness': [0, 1], '12views_FixedSurface': [0], '12views_FixedVolume': [0]}`
- min_seeds_per_config: `1`
- manual_full_spec_seeds_per_core_config: `3`
- core_continuous_thickness_seeds: `{'6views_ContinuousThickness': [0, 1, 2], '12views_ContinuousThickness': [0, 1]}`
- three_seeds_reached_on_core_configs: `{'6views_ContinuousThickness': True, '12views_ContinuousThickness': False}`
- no_nan_cells: `23`
- diverged_cells: `0`
- loss_decreased_cells: `23`
- xpu_numbers_are_not_v100_estimates: `all timings/peak memory are measured on this A750 only; the report states explicitly that they must not be extrapolated to V100/CUDA`

## Deviations from the manual's full Phase 48 specification

- **primitives**: Manual range is 5000-20000 primitives.  The measured A750 working set scales with
(rays x primitives): 3.59 GB at 10368 rays x 2000 prims (chunk 1024) and 4.25 GB at
5184 rays x 5000 prims.  With the full 48x36 tiling of 6 views (10368 rays) a
5000-primitive cell would need ~8.1 GB > 7.75 GiB of the card, so the grid runs
5000 primitives (the lower bound of the manual range) at train_pixel_stride 2
(24x18 per view -> 2592 rays at 6 views / 5184 rays at 12 views).  The pixel stride
is the only reduction that keeps the requested primitive count; it is stated here,
in every cell JSON ("train_pixel_stride") and in the report.

- **iterations**: Kept at the Phase 40 heritage value (100 iterations) because the measured XPU cost
per iteration is small (0.46-1.3 s for 10368 rays x 1000 prims, Phase 47); no
iteration reduction was needed once the primitive/pixel-stride reduction was made.

- **primitive_content**: The Phase 38 initialisation clouds hold 300-2300 points, so the frozen underflow rule
(cycle the cloud + seeded jitter, sigma = 0.35 x median nearest-neighbour spacing)
reaches the 5000-primitive target by duplicating points.  The primitive count is a
compute knob, not extra geometry: the geometric content of every cell is capped by
the Phase 38 sparse initialisation, exactly as in Phase 39/40.

- **scope**: The A750 is used as an operator/data-flow prototype only.  No number in
medium_summary.json is a V100/CUDA performance estimate.


## Failures / OOM / fallbacks

- crashed/failed cells: `[]`
- OOM retries: `0` (see crash_oom_log.json)
- explicit CPU stages: `[{'when': 'phase48.evaluation', 'requested': 'xpu:float32', 'taken': 'cpu:float64', 'reason': 'per-cell evaluation (PSNR/SSIM/depth/Chamfer) runs on the CPU float64 reference renderer by design; the XPU only trains', 'ok': True}]` (see fallback_log.json)

## Resume

```text
.venv/Scripts/python.exe -m experiments.exp48_xpu_dtu_medium --config configs/exp48.yaml
```
Finished cells (`done.json` with `status: ok`) are skipped; a killed run loses at most the cell that was running.
