# Phase 46 - XPU training smoke test

* status: **completed**
* generated: 2026-12-08T22:00:12
* torch: `2.15.0+xpu`
* XPU device: `Intel(R) Arc(TM) A750 Graphics` (driver 1.15.37858, 7936 MB, has_fp64=False)
* CPU: `AMD64 Family 25 Model 33 Stepping 2, AuthenticAMD` (6 torch threads)
* config: `configs/exp46.yaml`

## What was run

* 100 primitives, 16x16 (256 rays), 20 iterations
* overlap levels: low, medium, high
* methods: FixedSurface, FixedVolume, ContinuousThickness
* training loop: `eggs_proto.dtu_device.train_resident` (mirror of `training_regimes.train_followup`)
* training renderer: `fixed_node`, node_count=6, tail_correction=none, max_active=32
* loss regime: `photo_depth_normal` (w_photometric=1.0, w_depth=0.25, w_normal=0.05)
* targets and GT: one CPU float64 exact render of the synthetic target scene per overlap level (3 renders, 2.41 s total)
* grading: every trained model re-rendered on the host with a CPU float64 exact-path renderer and scored against that same GT

## Acceptance

**verdict: FAIL** (18/18 cells completed, 9/9 pairs complete)

| acceptance item | verdict | evidence |
|---|---|---|
| all_cells_completed | PASS | {"failed_cells": []} |
| loss_decreases_every_cell_both_devices | PASS | {"n_cells": 18, "violations": [], "worst_decrease_ratio": 0.810641076929611} |
| no_nan_both_devices | PASS | {"violations": [], "max_nan_loss": 0, "max_nan_grad": 0} |
| parameters_update_both_devices | PASS | {"violations": [], "min_max_abs_delta": 0.7716828094699044} |
| xpu_cpu_oracle_psnr_close | PASS | {"n_pairs": 9, "max_gap_db": 1.4304703292101237, "tolerance_db_surface_only": 1.5, "tolerance_db_learnable": 1.0, "violations": []} |
| continuous_thickness_not_collapsed | PASS | {"interior_fraction_min_required": 0.1, "cells": {"low|ContinuousThickness|cpu_f64": {"interior_fraction": 1.0, "floor_fraction": 0.0, "cap_fraction": 0.0, "median": 0.02134887471975261}, "low|ContinuousThickness|xpu_f32": {"interior_fraction": 1.0, "floor_fraction": 0.0, "cap_fraction": 0.0, "median": 0.021335338912545583}, "medium|ContinuousThickness|cpu_f64": {"interior_fraction": 1.0, "floor_f |
| xpu_peak_memory_recorded | PASS | {"measurement": "xpu_max_memory_allocated (reserved peak 226.0 MB)", "max_peak_mb": 183.759765625, "violations": []} |
| xpu_optimizer_moments_on_device | PASS | {"violations": [], "device_summary": {"step": ["cpu"], "exp_avg": ["xpu:0"], "exp_avg_sq": ["xpu:0"]}} |
| device_parity_metrics_within_tolerance | FAIL | {"violations": ["low|FixedSurface:param_delta_cosine_ok", "medium|FixedSurface:param_delta_cosine_ok", "high|FixedSurface:final_loss_rel_error_ok", "high|FixedSurface:param_delta_cosine_ok"], "min_gradient_cosine": 0.998433061715502, "min_loss_curve_cosine": 0.9996801606320405} |
| device_parity_nonsurface_cells | PASS | {"n_pairs": 6, "violations": [], "psnr_gap_abs_db": [0.052729906160543294, 0.18327369215402456, 0.1390427287127025, 0.41104271258582514, 0.0007843342868198988, 0.020761821508152423], "gradient_cosine_it1": [0.9999999920815895, 0.9999999999892886, 0.9999999999652108, 0.9999999999447868, 0.9999999999877606, 0.9999999998687804], "param_delta_cosine": [0.9999249504175188, 0.9994394815298081, 0.9962519 |
| device_parity_surface_limit_cells | FAIL | {"n_pairs": 3, "violations": ["low|FixedSurface:param_delta_cosine_ok", "medium|FixedSurface:param_delta_cosine_ok", "high|FixedSurface:final_loss_rel_error_ok", "high|FixedSurface:param_delta_cosine_ok"], "psnr_gap_abs_db": [1.016493545138566, 1.4304703292101237, 1.0920667909666193], "gradient_cosine_it1": [0.998433061715502, 0.9993453483557962, 0.999460238396651], "param_delta_cosine": [0.941765 |

## The 9-cell matrix - training side

CPU float64 (reference) vs XPU float32 (experiment); identical scene, initialisation, targets, seed and renderer spec per pair.

| cell | CPU loss first->last | XPU loss first->last | s/iter CPU/XPU | peak MB CPU/XPU | XPU optimizer moments | params updated |
|---|---|---|---|---|---|---|
| low/FixedSurface | 0.0520 -> 0.0076 | 0.0520 -> 0.0078 | 0.5981 / 0.4110 | 3888.5 / 183.6 | step=cpu / exp_avg=xpu:0 / exp_avg_sq=xpu:0 | PASS |
| low/FixedVolume | 0.0509 -> 0.0079 | 0.0509 -> 0.0079 | 0.6915 / 0.3741 | 6768.5 / 183.6 | step=cpu / exp_avg=xpu:0 / exp_avg_sq=xpu:0 | PASS |
| low/ContinuousThickness | 0.0516 -> 0.0072 | 0.0516 -> 0.0070 | 0.4482 / 0.3618 | 6768.5 / 183.8 | step=cpu / exp_avg=xpu:0 / exp_avg_sq=xpu:0 | PASS |
| medium/FixedSurface | 0.0398 -> 0.0075 | 0.0398 -> 0.0074 | 0.5041 / 0.3321 | 6768.5 / 183.6 | step=cpu / exp_avg=xpu:0 / exp_avg_sq=xpu:0 | PASS |
| medium/FixedVolume | 0.0387 -> 0.0049 | 0.0387 -> 0.0048 | 0.4562 / 0.3555 | 6768.5 / 183.6 | step=cpu / exp_avg=xpu:0 / exp_avg_sq=xpu:0 | PASS |
| medium/ContinuousThickness | 0.0394 -> 0.0057 | 0.0394 -> 0.0057 | 0.6237 / 0.4728 | 6768.5 / 183.8 | step=cpu / exp_avg=xpu:0 / exp_avg_sq=xpu:0 | PASS |
| high/FixedSurface | 0.0396 -> 0.0072 | 0.0396 -> 0.0068 | 0.9909 / 0.4238 | 6768.5 / 183.6 | step=cpu / exp_avg=xpu:0 / exp_avg_sq=xpu:0 | PASS |
| high/FixedVolume | 0.0377 -> 0.0050 | 0.0377 -> 0.0050 | 1.1708 / 0.8937 | 6768.5 / 183.6 | step=cpu / exp_avg=xpu:0 / exp_avg_sq=xpu:0 | PASS |
| high/ContinuousThickness | 0.0385 -> 0.0049 | 0.0385 -> 0.0049 | 1.1659 / 1.1752 | 6768.5 / 183.8 | step=cpu / exp_avg=xpu:0 / exp_avg_sq=xpu:0 | PASS |

## The 9-cell matrix - oracle quality side

PSNR / depth MAE / Chamfer / thickness are all measured after moving the trained parameters back to the host and re-rendering with the CPU float64 exact renderer against the shared GT.  Chamfer is `_chamfer_subsampled(max_points=2500)`, trained scene vs target scene.

| cell | oracle PSNR dB CPU/XPU | PSNR gap dB | depth MAE CPU/XPU | Chamfer CPU/XPU | thickness median CPU/XPU | interior frac CPU/XPU |
|---|---|---|---|---|---|---|
| low/FixedSurface | 41.195 / 40.179 | -1.016 | 0.0109 / 0.0103 | 0.03345 / 0.03323 | 0.0001 / 0.0001 | 1.00 / 1.00 |
| low/FixedVolume | 39.659 / 39.712 | 0.053 | 0.0094 / 0.0094 | 0.03281 / 0.03280 | 0.0500 / 0.0500 | 1.00 / 1.00 |
| low/ContinuousThickness | 41.932 / 42.115 | 0.183 | 0.0088 / 0.0089 | 0.03242 / 0.03245 | 0.0213 / 0.0213 | 1.00 / 1.00 |
| medium/FixedSurface | 40.454 / 39.024 | -1.430 | 0.0068 / 0.0066 | 0.02471 / 0.02507 | 0.0001 / 0.0001 | 1.00 / 1.00 |
| medium/FixedVolume | 43.451 / 43.590 | 0.139 | 0.0058 / 0.0055 | 0.02569 / 0.02557 | 0.0500 / 0.0500 | 1.00 / 1.00 |
| medium/ContinuousThickness | 42.789 / 42.377 | -0.411 | 0.0055 / 0.0052 | 0.02367 / 0.02374 | 0.0209 / 0.0210 | 1.00 / 1.00 |
| high/FixedSurface | 39.600 / 40.692 | 1.092 | 0.0052 / 0.0050 | 0.02108 / 0.02144 | 0.0001 / 0.0001 | 1.00 / 1.00 |
| high/FixedVolume | 43.662 / 43.663 | 0.001 | 0.0037 / 0.0037 | 0.02287 / 0.02287 | 0.0500 / 0.0500 | 1.00 / 1.00 |
| high/ContinuousThickness | 42.472 / 42.451 | -0.021 | 0.0032 / 0.0032 | 0.01947 / 0.01946 | 0.0213 / 0.0213 | 1.00 / 1.00 |

## Device parity (CPU float64 vs XPU float32)

| cell | loss-curve cosine | loss-curve rel L2 | final-loss rel err | PSNR gap dB | iter-1 grad cosine | param-delta cosine | XPU s/iter |
|---|---|---|---|---|---|---|---|
| low/FixedSurface | 0.99989 | 0.015 | 0.0220 | -1.016 | 0.99843 | 0.94177 | 0.4110 |
| low/FixedVolume | 1.00000 | 0.001 | 0.0066 | 0.053 | 1.00000 | 0.99992 | 0.3741 |
| low/ContinuousThickness | 1.00000 | 0.003 | 0.0306 | 0.183 | 1.00000 | 0.99944 | 0.3618 |
| medium/FixedSurface | 0.99969 | 0.025 | 0.0226 | -1.430 | 0.99935 | 0.91454 | 0.3321 |
| medium/FixedVolume | 0.99998 | 0.007 | 0.0084 | 0.139 | 1.00000 | 0.99625 | 0.3555 |
| medium/ContinuousThickness | 0.99999 | 0.005 | 0.0034 | -0.411 | 1.00000 | 0.99673 | 0.4728 |
| high/FixedSurface | 0.99968 | 0.027 | 0.0594 | 1.092 | 0.99946 | 0.88478 | 0.4238 |
| high/FixedVolume | 1.00000 | 0.000 | 0.0000 | 0.001 | 1.00000 | 1.00000 | 0.8937 |
| high/ContinuousThickness | 1.00000 | 0.000 | 0.0008 | -0.021 | 1.00000 | 0.99998 | 1.1752 |

## Why the surface limit loses parity (render-precision probe)

The *untouched initialisation* is rendered at identical parameters on CPU float64 and XPU float32 (training renderer spec: fixed_node, 6 nodes, same rays).  No optimiser is involved, so any gap below is the float32 renderer's own error at those parameters.  The surface limit is ill-conditioned in float32 because the ray parameters carry `1/h^2` (`beta ~ h`): at h = 1e-4 the slab integrand's exponent amplifies rounding.

| level | thickness regime | color rel L2 | color max abs | transmittance rel L2 | depth rel L2 | normal rel L2 |
|---|---|---|---|---|---|---|
| low | surface_h_1e-4 (h=1.0e-04) | 2.65e-04 | 4.74e-04 | 2.27e-07 | 1.81e-05 | 5.52e-05 |
| low | volume_h_5e-2 (h=5.0e-02) | 3.05e-07 | 5.59e-07 | 1.13e-07 | 1.15e-07 | 2.18e-07 |
| medium | surface_h_1e-4 (h=1.0e-04) | 2.67e-04 | 5.40e-04 | 2.49e-07 | 5.88e-06 | 5.01e-05 |
| medium | volume_h_5e-2 (h=5.0e-02) | 3.33e-07 | 5.28e-07 | 1.24e-07 | 8.96e-08 | 2.37e-07 |
| high | surface_h_1e-4 (h=1.0e-04) | 2.98e-04 | 5.82e-04 | 2.67e-07 | 3.97e-06 | 4.69e-05 |
| high | volume_h_5e-2 (h=5.0e-02) | 4.04e-07 | 5.55e-07 | 1.23e-07 | 9.81e-08 | 2.42e-07 |

## Thickness statistics (ContinuousThickness must not collapse)

| device | level | h min | h median | h max | floor frac | cap frac | interior frac | no-collapse |
|---|---|---|---|---|---|---|---|---|
| cpu_f64 | low | 0.01626 | 0.02135 | 0.02657 | 0.000 | 0.000 | 1.000 | PASS |
| xpu_f32 | low | 0.01625 | 0.02134 | 0.02657 | 0.000 | 0.000 | 1.000 | PASS |
| cpu_f64 | medium | 0.01519 | 0.02091 | 0.02686 | 0.000 | 0.000 | 1.000 | PASS |
| xpu_f32 | medium | 0.01518 | 0.02102 | 0.02665 | 0.000 | 0.000 | 1.000 | PASS |
| cpu_f64 | high | 0.01542 | 0.02134 | 0.02755 | 0.000 | 0.000 | 1.000 | PASS |
| xpu_f32 | high | 0.01542 | 0.02134 | 0.02755 | 0.000 | 0.000 | 1.000 | PASS |

## Failures, fallbacks and deviations

**Acceptance items that FAILED** (the measured number is kept as-is; the tolerance was written before the run and is not edited):

* device_parity_metrics_within_tolerance: {'violations': ['low|FixedSurface:param_delta_cosine_ok', 'medium|FixedSurface:param_delta_cosine_ok', 'high|FixedSurface:final_loss_rel_error_ok', 'high|FixedSurface:param_delta_cosine_ok'], 'min_gradient_cosine': 0.998433061715502, 'min_loss_curve_cosine': 0.9996801606320405}
* device_parity_surface_limit_cells: {'n_pairs': 3, 'violations': ['low|FixedSurface:param_delta_cosine_ok', 'medium|FixedSurface:param_delta_cosine_ok', 'high|FixedSurface:final_loss_rel_error_ok', 'high|FixedSurface:param_delta_cosine_ok'], 'psnr_gap_abs_db': [1.016493545138566, 1.4304703292101237, 1.0920667909666193], 'gradient_cosine_it1': [0.998433061715502, 0.9993453483557962, 0.999460238396651], 'param_delta_cosine': [0.9417651653252617, 0.9145413351643488, 0.8847830223677194], 'note': 'h = 1e-4 surface limit: q2 ~ 1/h^2 makes the float32 slab integrand ill-conditioned; measured by the render-precision probe'}

* no CPU fallback and no failed cell: every XPU member ran on the device.

## Notes / measurement caveats

* The A750 may be shared with other agents on this host; per-iteration times are wall-clock and can be perturbed. Re-run for a clean timing estimate.
* CPU peak memory is the process working-set high-water mark (monotone, so it includes interpreter/import overhead); XPU peak memory is torch.xpu.max_memory_allocated(). The measurement method is recorded per cell.
* float64 never enters the XPU path (has_fp64=0). The CPU float64 run is the oracle; the XPU run is float32 by design.
* Oracle evaluation re-renders the trained model with a CPU float64 exact-path renderer and compares it with the same float64 GT that the CPU reference cell is graded against; the training renderer's own output is never used as a score.

## Artifacts

* record_json: `results\xpu\smoke\training_smoke.json`
* gate_record_json: `results\xpu\smoke\xpu_training_smoke.json`
* table_csv: `results\xpu\smoke\training_smoke.csv`
* report_md: `results\xpu\smoke\training_smoke.md`
* loss_curves_png: `results\xpu\smoke\training_loss_curves.png`
* fallback_log_json: `results\xpu\smoke\fallback_log.json`
