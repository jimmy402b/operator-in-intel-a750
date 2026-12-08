# Phase 47 / 48 - DTU on the Intel Arc A750 (XPU float32)

XPU porting round, DTU part: Phase 47 (DTU smoke) and Phase 48 (DTU medium).
Hardware/facts: `Intel(R) Arc(TM) A750 Graphics`, 1 device, 7.75 GiB usable,
Level-Zero driver 1.15.37858, `torch 2.15.0+xpu`, **no fp64 aspect** ->
every XPU tensor is float32; the CPU float64 path is the numerical oracle.
A750 numbers are measured on this device only and are **not** V100/CUDA estimates.

## Exact commands

```powershell
cd eggs_cpu_proto
# Phase 47 (5 cells: 2 scans x 6 views CT, + 3 views CT, + FixedSurface, + FixedVolume)
.\.venv\Scripts\python.exe -m experiments.exp47_xpu_dtu_smoke --config configs/exp47.yaml
# wiring check (5 iterations, tagged PHASE47_QUICK_REDUCED, never a result)
.\.venv\Scripts\python.exe -m experiments.exp47_xpu_dtu_smoke --config configs/exp47.yaml --quick --limit 1 --no-parity

# Phase 48 (54 cells: 3 scans x {6,12} views x 3 methods x 3 seeds, 100 iterations)
.\.venv\Scripts\python.exe -m experiments.exp48_xpu_dtu_medium --config configs/exp48.yaml
# one cell only / status / grid+cost projection
.\.venv\Scripts\python.exe -m experiments.exp48_xpu_dtu_medium --config configs/exp48.yaml --pending-limit 1
.\.venv\Scripts\python.exe -m experiments.exp48_xpu_dtu_medium --config configs/exp48.yaml --status
.\.venv\Scripts\python.exe -m experiments.exp48_xpu_dtu_medium --config configs/exp48.yaml --dry-run
```

Both scripts are resumable: a cell whose `done.json` says `status: ok` (and the
matching `mode_tag`) is skipped. `--force` re-runs it, `--cells <substring>`
selects a subset, `--no-parity` skips the Phase 47 parity block.

## What runs where

| stage | device / dtype | note |
|---|---|---|
| training | XPU float32 (`DeviceBackend.xpu("float32")` via `XpuRendererAdapter.train_step`) | panel-6 consistent renderer, `node_count 6`, `tail_correction none`, `max_active 8`, `ray_chunk 1024`, photo_only loss, constant appearance |
| evaluation (PSNR/SSIM/depth) | **CPU float64 reference renderer** (`node_count 12`, `max_active 12`) | a GPU number is never graded by the GPU renderer |
| Chamfer / P / R / F | CPU (official DTU STL cloud + `ObsMask`, `dtu_metrics`) | evaluation only |

Initialisation comes **only** from the Phase 38 sparse-init npz
(`results/dtu/initialization/scan{N}_views{V}_seed{S}.npz`, the
`_plumbing_standin_*` files are refused by name). GT depth (PFM), the official
STL point cloud and the ObsMask volume are read *after* training, for evaluation
only; every cell JSON carries `provenance.gt_usage` to that effect.

## Data roots (reused, nothing re-generated)

| path | content |
|---|---|
| `results/dtu/cache/scan{N}/train` | rectified RGB at 640x512 (`rect_{v+1:03d}_3_r5000.png`), resampled to 48x36 |
| `results/dtu/cache/scan{N}/cameras` | 49 `*_cam.txt` (160x128 intrinsics, rescaled) |
| `results/dtu/cache/scan{N}/depth` | 49 GT PFM depth maps (160x128, mm) - evaluation only |
| `results/dtu/cache/scan{N}/gt_cloud` | official STL cloud `stl{NNN}_total.ply` - evaluation only |
| `results/dtu/cache/scan{N}/mask` | official `ObsMask{NNN}_10.mat` - evaluation only |
| `results/dtu/splits` | frozen view splits (`scan{N}_views.json`, 3/6/12 views, 3 seeds) |
| `results/dtu/initialization` | Phase 38 sparse initialisation (45 real npz + 1 stand-in to be skipped) |

## Outputs

```
results/xpu/dtu/                              # Phase 47
├── dtu_smoke.csv  dtu_smoke.json  dtu_smoke.md
├── oom_retry_log.json                       # every attempt: chunk/prims before-after, peak MB
├── fallback_log.json                        # explicit CPU stages (evaluation by design)
├── logs/                                    # console logs (full + quick)
└── smoke/runs/<cell_id>/                    # cell.json, done.json, loss_curve.csv,
                                             # prediction.ply, render_test_*.png
results/xpu/dtu/medium/                      # Phase 48
├── runs_manifest.json                       # atomic rewrite after every cell
├── medium_runs.csv  medium_summary.json  medium_summary.md
├── crash_oom_log.json  oom_retry_log.json  fallback_log.json
└── runs/<cell_id>/                          # cell.json, done.json, loss_curve.csv,
                                             # prediction.ply, render_test_*.png,
                                             # depth_test_*.npy, worker.log, oom_retry.json
```

## Metric definitions

* masked PSNR/SSIM mask = `(GT depth valid at 48x36)` AND `(GT STL cloud z-buffer
  coverage at 48x36)`, the cloud restricted to the official ObsMask volume —
  `dtu_metrics.evaluation_mask`, identical for every cell/method.
* depth MAE/AbsRel/RMSE in mm, z-depth (`frame.depth_mm(pred) * cos` to the camera
  axis), masked by the same evaluation mask ∩ finite positive prediction.
* Chamfer / precision / recall / F-score @1/2/5 mm on the deterministic
  surface-proxy prediction cloud (`prediction_cloud` rule, no GT) against the
  official STL cloud; both `unmasked` and `obs_masked` variants are reported
  (shared 200 k subsample budget, fixed seed).
* thickness statistics come from the trainer (`h_mean/h_median/h_std/h_floor/
  h_cap` per iteration); the "no collapse" criterion applies to the learnable
  `ContinuousThickness` mode only (FixedSurface/FixedVolume hold `h` at their
  method value by design).

## Measured cost on this A750 (basis of the phase decisions)

| shape | ray_chunk | s / iteration | peak MB |
|---|---|---|---|
| 10368 rays x 1000 prims (6 views, stride 1) | 64 | ~22 | 2065 |
| same | 1024 | 0.49–1.30 (GPU shared) | 2110 |
| same | 2048 | 3.4–6.3 | 2127 |
| same | 4096 | 2.1 | 2169 |
| 2592 rays x 5000 prims (6 views, stride 2) | 1024 | 0.27 | 2150 |
| 5184 rays x 5000 prims (12 views, stride 2) | 1024 | ~0.5 (projected 1.2) | 4247 |
| 10368 rays x 2000 prims | 1024 | 3.7 | 3589 |

Consequences (recorded in the configs and in the JSON):

1. **`ray_chunk` is the dominant XPU lever** — dispatch-overhead bound; chunk 64 is
   ~20x slower than chunk >= 1024 for the same cell. Chunking is numerically
   neutral (Phase 47 parity is `1e-7` on the first iteration at chunk 1024 vs 64).
2. **Peak memory scales with `rays x primitives`** (≈0.14 GB per M ray-primitive
   pair, float32, plus ~0.6 GB base), independent of the chunk. 5000 primitives
   with the full 48x36 tiling of 6 views (10368 rays) would need ~8.1 GB of a
   7.75 GiB card, so Phase 48 runs 5000 primitives at `train_pixel_stride 2`.
3. The GPU is shared with the other agents of this round: identical workloads
   measured 0.46–1.30 s/iteration at different moments. Every JSON records a
   `concurrency_note`; per-cell timings are indicative, not tightly controlled.

## Deviations from the manual's full Phase 48 specification

Stated verbatim in `medium_summary.json` (`deviations`), in
`configs/exp48.yaml` and here:

1. **primitives**: the manual asks 5000–20000. The grid runs **5000 (the lower
   bound)** and reduces the training pixel stride to 2 (24x18 per view) because
   the brute-force `(rays x primitives)` working set does not fit the 7.75 GiB
   card at 48x36 (see cost table). This keeps the requested primitive count.
2. **primitive content**: the Phase 38 clouds hold 300–2300 points, so the frozen
   underflow rule (cycle + seeded jitter) duplicates points to reach 5000; the
   primitive count is a compute knob, not extra geometry.
3. **iterations**: kept at 100 (Phase 40 heritage) — no reduction was needed.
4. **scope**: operator/data-flow prototype on one A750; no V100/CUDA extrapolation.

Phase 47 follows its specification (1–2 scans, 3/6 views, rectified images,
48x36, 1000 primitives, 100 iterations, XPU float32 training, CPU reference
evaluation, XPU-vs-CPU parity on the first 10 iterations of the same cell).

## Current status (2026-12-08 23:00, hard time-box)

Phase 47: **complete** - 5/5 cells `status: ok`, all acceptance checks pass
(`dtu_smoke.json` / `dtu_smoke.md` / `dtu_smoke.csv`).

Phase 48: **23 of the 54 planned cells completed**, 31 remain `pending` (they were
never marked `ok`). Completed set: seed 0 across
3 scans x {6,12} views x 3 methods = 18 cells, plus
`scan24/scan55/scan65_views6_seed{1,2}_ContinuousThickness` (seed 1+2 on scan24,
seed 1 on scan55/65) and `scan24/scan65_views12_seed1_ContinuousThickness`.
That satisfies >=3 scans, both view counts, all three methods, and 3 seeds on the
`6views ContinuousThickness` core config (2 seeds on `12views ContinuousThickness`).

Per-configuration means over the completed cells (all metrics from the CPU
float64 reference renderer; test split):

| views | method | cells | scans | seeds | PSNR test unmasked | PSNR test masked | depth MAE (mm) | Chamfer mean / median (mm) | F@2 | F@5 | peak MB | s/iter | thickness median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | ContinuousThickness | 6 | 24,55,65 | 0,1,2 | 11.87 +/- 2.18 | 12.54 | 87.6 | 23.45 / 9.97 | 0.047 | 0.172 | 2151 | 0.234 | 0.0203 |
| 6 | FixedSurface | 3 | 24,55,65 | 0 | 12.82 +/- 2.96 | 13.65 | 79.2 | 21.44 / 9.47 | 0.057 | 0.189 | 2051 | 0.278 | 0.0001 (fixed) |
| 6 | FixedVolume | 3 | 24,55,65 | 0 | 13.02 | 13.91 | 85.6 | 22.49 / 9.60 | 0.050 | 0.179 | 2051 | 0.278 | 0.0500 (fixed) |
| 12 | ContinuousThickness | 5 | 24,55,65 | 0,1 | 15.76 +/- 1.62 | 16.50 | 48.3 | 17.58 / 8.99 | 0.062 | 0.221 | 4250 | 0.754 | 0.0205 |
| 12 | FixedSurface | 3 | 24,55,65 | 0 | 15.55 | 16.21 | 49.1 | 18.62 / 8.45 | 0.054 | 0.198 | 4048 | 0.717 | 0.0001 (fixed) |
| 12 | FixedVolume | 3 | 24,55,65 | 0 | 15.22 | 16.18 | 53.3 | 19.51 / 8.67 | 0.056 | 0.205 | 4048 | 0.660 | 0.0500 (fixed) |

No NaN cell, no divergence, every completed cell's loss decreased; 0 OOM retries and
0 crashed cells (`medium/crash_oom_log.json`, `medium/oom_retry_log.json`). Resume the
remaining 31 cells with the plain command above (`--pending-limit N` bounds a session).

## Resume / recovery

* Phase 47: re-run the same command; finished cells are skipped, `done.json`
  records `status` + `mode_tag` (a QUICK cell never satisfies a FULL run).
* Phase 48: one OS process per cell (`--worker`), so an XPU runtime assert or
  access violation kills at most that cell; the parent records the exit code and
  the last lines of `runs/<cell_id>/worker.log` in `crash_oom_log.json`, marks the
  cell `failed` and continues. Re-run the same command to retry failed cells
  (`--pending-limit N` bounds the work per invocation).
* OOM: both phases wrap training in the manual-4.4 ladder (`ray_chunk` halves
  first, then the primitive count) and log every attempt with the chunk
  before/after and the measured peak (`oom_retry_log.json`).
* Memory hygiene: `torch.xpu.empty_cache()` after every cell and a fresh process
  per cell (Phase 48) avoid the "big allocation after a large previous peak"
  runtime abort reported by the lead's Phase 45/46 work.
