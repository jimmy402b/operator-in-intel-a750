# Phase 47 - XPU DTU smoke (Intel Arc A750)

Mode: `PHASE47_XPU_FULL` - Phase 47 specification: real DTU views, Phase 38 initialisation, 100 iterations, XPU float32 training, CPU float64 reference evaluation

- device: `xpu` / `float32`, ray_chunk 1024, sync_every 10
- training renderer: panel-6 consistent, node_count 6, tail `none`, max_active 8
- evaluation: CPU float64 reference renderer (node_count 12, max_active 12), held-out test split

## Cells

| scan | views | method | prims | iters | loss first->last | PSNR test masked / unmasked (dB) | SSIM test unmasked | depth MAE (mm) | Chamfer mean / median (mm) | F@5 | peak MB | s/iter | thickness median | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 3 | ContinuousThickness | 1000 | 100/100 | 0.3749->0.0298 | 9.22 / 8.39 | 0.127 | 91.1 | 38.832 / 19.865 | 0.068 | 1080 | 0.547 | 0.0199 | ok |
| 24 | 6 | ContinuousThickness | 1000 | 100/100 | 0.3113->0.0282 | 15.44 / 12.47 | 0.472 | 64.7 | 28.323 / 14.481 | 0.122 | 2110 | 0.491 | 0.0165 | ok |
| 24 | 6 | FixedSurface | 1000 | 100/100 | 0.3187->0.0321 | 15.30 / 12.51 | 0.459 | 66.9 | 29.594 / 14.211 | 0.117 | 2028 | 0.482 | 0.0001 | ok |
| 24 | 6 | FixedVolume | 1000 | 100/100 | 0.3016->0.0353 | 14.83 / 11.99 | 0.437 | 70.0 | 29.910 / 16.480 | 0.096 | 2028 | 0.459 | 0.0500 | ok |
| 65 | 6 | ContinuousThickness | 1000 | 100/100 | 0.2485->0.0314 | 17.35 / 15.82 | 0.498 | 62.7 | 22.064 / 15.866 | 0.171 | 2111 | 1.295 | 0.0174 | ok |

## XPU vs CPU parity

- compared: identical initialisation npz, identical tiled ray batch and targets, identical optimiser/loss (photo_only), identical FollowupConfig; only device, dtype and ray_chunk differ (1024 on xpu vs 64 on cpu). Loss values are compared iteration by iteration for the first 10 iterations; the final model of each run is scored on the CPU float64 reference renderer (8 held-out test views, 48x36, masked and unmasked PSNR).
- `xpu_vs_cpu_float32`: iterations=10, one-step (iteration 1) loss rel diff=9.574e-08, trajectory rel diff max=2.485e-03 (mean 5.816e-04, amplification 25952.9x), PSNR gap (masked)=0.014 dB, PSNR gap (unmasked)=-0.002 dB
- `xpu_vs_cpu_float64`: iterations=10, one-step (iteration 1) loss rel diff=1.255e-07, trajectory rel diff max=7.254e-04 (mean 2.243e-04, amplification 5778.0x), PSNR gap (masked)=-0.024 dB, PSNR gap (unmasked)=-0.019 dB
- `cpu_float32_vs_float64`: iterations=10, one-step (iteration 1) loss rel diff=2.981e-08, trajectory rel diff max=3.218e-03 (mean 5.792e-04, amplification 107969.8x), PSNR gap (masked)=-0.038 dB, PSNR gap (unmasked)=-0.016 dB
- checks all pass: `True`

## Acceptance

- cells_total: `5`
- cells_all_checks_pass: `5`
- cells_loss_decreased: `5`
- cells_no_nan: `5`
- cells_with_held_out_psnr: `5`
- cells_with_chamfer: `5`
- xpu_cpu_parity_checks_pass: `True`
- peak_memory_and_oom_log_complete: `True`
- no_v100_extrapolation: `A750 numbers are measured on this device only; they are not V100/CUDA estimates`

## Notes

- initialisation is the Phase 38 sparse-init npz only (no GT, no stand-in); GT depth/STL/ObsMask are read after training, for evaluation only
- training is XPU float32 (no fp64 aspect on the A750); evaluation is the CPU float64 reference renderer, so a GPU number is never graded by the GPU renderer
- masked appearance metrics use (GT depth valid) AND (GT STL z-buffer coverage at 48x36, cloud restricted to ObsMask) - the Phase 41 mask convention, identical for every cell
- Chamfer / precision / recall / F-score use the official DTU STL cloud and the official ObsMask volume; both variants (unmasked and obs-masked) are reported
- A750 timings are device-local measurements and are NOT V100/CUDA estimates
