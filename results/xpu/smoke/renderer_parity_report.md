# Phase 45 - XPU renderer smoke test (Intel Arc A750)

- **Device**: Intel(R) Arc(TM) A750 Graphics (xpu:0), 7936 MB total, 3445 MB free at start
- **Driver**: Level-Zero 1.15.37858 (OS-reported 32.0.101.8826)
- **Torch**: 2.15.0+xpu (torch.xpu attached: True)
- **Dtypes**: cpu_f64 = torch.float64 on CPU (oracle), cpu_f32 = torch.float32 on CPU, xpu_f32 = torch.float32 on XPU. float64 on XPU supported=False (has_fp64=False); RuntimeError: Required aspect fp64 is not supported on the device
- **Renderer**: mode=fast, gl_nodes=6, max_active=32, ray_chunk=128 (sweep [32, 128, 512]), batch splits [2, 4], warm-up {'cpu': 2, 'xpu': 3}, repeats 3
- **Scenes**: 18 cases = variants ['medium', 'overlap_heavy', 'thin_thickness'] x scales [100, 500, 2000] x ray batches ['grown', 'small'] (small 16x18 camera = 288 rays, grown 32x32 = 1024 rays)
- **Pairs**: dtype_only: cpu_f64 -> cpu_f32 (informational); target: cpu_f64 -> xpu_f32 (acceptance); device_only: cpu_f32 -> xpu_f32 (acceptance)
- **Tolerances** (declared in configs/exp45.yaml before the first run, never edited afterwards): alpha(atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999); color(atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999); default(atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999); depth(atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999); gradient(atol=1.0e-03, rel_l2<=1.0e-02, cos>=0.999); invariance(atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999); loss(atol=1.0e-05, rel_l2<=1.0e-03, cos>=0.999); normal(atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999); transmittance(atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999)
- **CPU exact reference**: exact panel render, float64 on CPU, gl_nodes=12 (check 24), max_active=min(512, n_primitives), 16 coverage-ranked rays per case (the reference is *not* the fast compositing scheme under test)
- **Wall clock caveat**: The Arc A750 may be shared with other jobs, so the per-call seconds are perturbed wall-clock numbers with explicit torch.xpu.synchronize() before/after and a warm-up; they record that the work ran on the device and are NOT performance results. No V100/CUDA performance is claimed or extrapolated.
- **Verdict**: acceptance_passed=False; failed acceptance gates: ['forward_color']; failed diagnostic gates: ['diagnostic_gradient_per_parameter_cosine', 'diagnostic_forward_normal']; rows 1369 (138 failed: 1 acceptance, 137 diagnostic)

## Gates

| gate | scope | value | verdict |
|---|---|---|---|
| xpu_available | acceptance | True | PASS |
| all_cases_ok | acceptance | True | PASS |
| xpu_outputs_on_device | acceptance | True | PASS |
| no_silent_cpu_fallback | acceptance | True | PASS |
| peak_memory_recorded | acceptance | True | PASS |
| forward_color | acceptance | False | FAIL |
| forward_alpha | acceptance | True | PASS |
| forward_depth | acceptance | True | PASS |
| gradient_vector_cosine | acceptance | True | PASS |
| chunk_invariance | acceptance | True | PASS |
| batch_invariance | acceptance | True | PASS |
| repeatability | acceptance | True | PASS |
| diagnostic_gradient_per_parameter_cosine | diagnostic | False | FAIL |
| diagnostic_loss_parity | diagnostic | True | PASS |
| diagnostic_forward_normal | diagnostic | False | FAIL |
| diagnostic_forward_transmittance | diagnostic | True | PASS |
| diagnostic_reference_dense_oracle | diagnostic | True | PASS |

Acceptance covers: colour/alpha/depth parity of the XPU float32 renderer against the CPU float64 oracle inside the configured atol, the flattened 9-parameter gradient cosine, chunk- and batch-invariance on XPU, a recorded peak memory, no silent CPU fallback and repeatability. Diagnostic rows (per-parameter gradient cosine, exact-reference scheme bias, normal, transmittance, loss, and the float32 depth-order tie probe) keep their own PASS/FAIL but do not decide the acceptance verdict; a failing diagnostic row is data, not a reason to drop it from renderer_smoke.csv.

### How to read this verdict

The acceptance set is the pairs flagged `acceptance: true` in `configs/exp45.yaml`:
`cpu_f64->xpu_f32` (the manual's Go/No-Go threshold, CPU float64 oracle -> XPU float32) and `cpu_f32->xpu_f32` (device-change control, CPU float32 -> XPU float32). Rows are kept in `renderer_smoke.csv` whichever way they pass; nothing below was dropped or re-toleranced after the measurement.

| pair | metric | worst max abs | worst mean abs | rows inside atol | worst case |
|---|---|---|---|---|---|
| target (cpu_f64 -> xpu_f32) | color | 7.762e-05 | 1.513e-07 | 18/18 | thin_thickness_2000_grown |
| target (cpu_f64 -> xpu_f32) | alpha_coverage | 1.501e-06 | 1.520e-07 | 18/18 | thin_thickness_2000_grown |
| target (cpu_f64 -> xpu_f32) | depth | 8.236e-07 | 1.355e-07 | 18/18 | overlap_heavy_100_grown |
| control (cpu_f32 -> xpu_f32) | color | 4.730e-03 | 3.905e-06 | 17/18 | overlap_heavy_2000_grown |
| control (cpu_f32 -> xpu_f32) | alpha_coverage | 1.371e-06 | 5.914e-08 | 18/18 | thin_thickness_2000_grown |
| control (cpu_f32 -> xpu_f32) | depth | 9.537e-07 | 8.237e-08 | 18/18 | overlap_heavy_100_small |

Acceptance gates that failed: `forward_color`.

Every failed acceptance row, verbatim (they stay in `renderer_smoke.csv`):

- `overlap_heavy_2000_grown` / `cpu_f32->xpu_f32` / `color`: max abs 4.730e-03, mean abs 3.905e-06, atol 1.000e-04 (cpu_f32 (float32) -> xpu_f32 (float32); acceptance metric; per-call seconds are the candidate's)

Localisation: the **Float32 depth-order tie diagnostic** section re-derives the per-primitive depth order on the worst ray of the case(s) above. A colour outlier there corresponds to primitives closer in depth than one float32 ulp, i.e. a front-to-back sort tie that float32 cannot represent; the same tie moves the CPU-float32 render away from the CPU-float64 render by the same amount, so it is a float32 ordering ambiguity, not an XPU arithmetic error. The CPU-float64 -> XPU-float32 pair (the manual's Go/No-Go threshold) is listed in the table above with its own per-metric worst case.

## Forward / gradient parity at 100 primitives

| case | pair | color max | color mean | alpha max | alpha mean | depth max | depth mean | grad cos (vector) | xpu peak MB | cpu_f64 s/call | cpu_f32 s/call | xpu s/call | case verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medium_100_grown | cpu_f32->xpu_f32 | 4.172e-07 | 2.039e-08 | 4.768e-07 | 3.079e-08 | 7.153e-07 | 1.010e-07 | 1.000000 | 2.2 | 0.028 | 0.025 | 0.104 | PASS |
| medium_100_grown | cpu_f64->xpu_f32 | 9.127e-07 | 2.442e-08 | 1.214e-06 | 5.532e-08 | 6.946e-07 | 1.276e-07 | 1.000000 | 2.2 | 0.028 | 0.025 | 0.104 | PASS |
| medium_100_small | cpu_f32->xpu_f32 | 5.364e-07 | 1.817e-08 | 4.768e-07 | 2.732e-08 | 4.768e-07 | 8.651e-08 | 1.000000 | 1.6 | 0.009 | 0.008 | 0.043 | PASS |
| medium_100_small | cpu_f64->xpu_f32 | 3.165e-07 | 1.906e-08 | 5.035e-07 | 5.002e-08 | 7.462e-07 | 1.159e-07 | 1.000000 | 1.6 | 0.009 | 0.008 | 0.043 | PASS |
| overlap_heavy_100_grown | cpu_f32->xpu_f32 | 4.172e-07 | 2.054e-08 | 4.768e-07 | 2.695e-08 | 9.537e-07 | 1.144e-07 | 1.000000 | 2.2 | 0.028 | 0.026 | 0.081 | PASS |
| overlap_heavy_100_grown | cpu_f64->xpu_f32 | 8.215e-07 | 2.886e-08 | 8.736e-07 | 6.034e-08 | 8.236e-07 | 1.355e-07 | 1.000000 | 2.2 | 0.028 | 0.026 | 0.081 | PASS |
| overlap_heavy_100_small | cpu_f32->xpu_f32 | 2.384e-07 | 1.776e-08 | 2.980e-07 | 2.401e-08 | 9.537e-07 | 8.237e-08 | 1.000000 | 1.7 | 0.009 | 0.009 | 0.034 | PASS |
| overlap_heavy_100_small | cpu_f64->xpu_f32 | 5.558e-07 | 2.555e-08 | 6.296e-07 | 5.380e-08 | 5.835e-07 | 1.257e-07 | 1.000000 | 1.7 | 0.009 | 0.009 | 0.034 | PASS |
| thin_thickness_100_grown | cpu_f32->xpu_f32 | 4.768e-07 | 1.036e-08 | 2.980e-07 | 9.488e-09 | 5.960e-07 | 5.553e-08 | 1.000000 | 2.2 | 0.041 | 0.028 | 0.079 | PASS |
| thin_thickness_100_grown | cpu_f64->xpu_f32 | 3.646e-07 | 8.199e-09 | 4.862e-07 | 2.548e-08 | 6.212e-07 | 6.534e-08 | 1.000000 | 2.2 | 0.041 | 0.028 | 0.079 | PASS |
| thin_thickness_100_small | cpu_f32->xpu_f32 | 2.980e-07 | 6.862e-09 | 1.788e-07 | 8.692e-09 | 7.153e-07 | 5.836e-08 | 1.000000 | 1.7 | 0.011 | 0.009 | 0.039 | PASS |
| thin_thickness_100_small | cpu_f64->xpu_f32 | 2.223e-07 | 8.947e-09 | 4.572e-07 | 2.540e-08 | 4.669e-07 | 5.428e-08 | 1.000000 | 1.7 | 0.011 | 0.009 | 0.039 | PASS |

## Forward / gradient parity at 500 primitives

| case | pair | color max | color mean | alpha max | alpha mean | depth max | depth mean | grad cos (vector) | xpu peak MB | cpu_f64 s/call | cpu_f32 s/call | xpu s/call | case verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medium_500_grown | cpu_f32->xpu_f32 | 4.768e-07 | 2.778e-08 | 4.172e-07 | 2.672e-08 | 7.153e-07 | 1.340e-07 | 1.000000 | 10.7 | 0.066 | 0.055 | 0.074 | PASS |
| medium_500_grown | cpu_f64->xpu_f32 | 4.236e-07 | 2.680e-08 | 5.570e-07 | 5.902e-08 | 6.257e-07 | 1.331e-07 | 1.000000 | 10.7 | 0.066 | 0.055 | 0.074 | PASS |
| medium_500_small | cpu_f32->xpu_f32 | 4.172e-07 | 2.395e-08 | 3.576e-07 | 2.421e-08 | 7.153e-07 | 1.225e-07 | 1.000000 | 7.7 | 0.021 | 0.020 | 0.039 | PASS |
| medium_500_small | cpu_f64->xpu_f32 | 4.181e-07 | 2.809e-08 | 4.852e-07 | 5.360e-08 | 6.988e-07 | 1.279e-07 | 1.000000 | 7.7 | 0.021 | 0.020 | 0.039 | PASS |
| overlap_heavy_500_grown | cpu_f32->xpu_f32 | 2.980e-07 | 2.562e-08 | 2.384e-07 | 2.189e-08 | 7.153e-07 | 1.260e-07 | 1.000000 | 10.7 | 0.087 | 0.057 | 0.098 | PASS |
| overlap_heavy_500_grown | cpu_f64->xpu_f32 | 6.102e-07 | 3.127e-08 | 6.885e-07 | 5.900e-08 | 6.765e-07 | 1.343e-07 | 1.000000 | 10.7 | 0.087 | 0.057 | 0.098 | PASS |
| overlap_heavy_500_small | cpu_f32->xpu_f32 | 3.576e-07 | 2.341e-08 | 2.980e-07 | 2.008e-08 | 7.153e-07 | 1.196e-07 | 1.000000 | 7.7 | 0.023 | 0.019 | 0.040 | PASS |
| overlap_heavy_500_small | cpu_f64->xpu_f32 | 4.288e-07 | 2.979e-08 | 6.800e-07 | 5.813e-08 | 5.342e-07 | 1.291e-07 | 1.000000 | 7.7 | 0.023 | 0.019 | 0.040 | PASS |
| thin_thickness_500_grown | cpu_f32->xpu_f32 | 2.563e-06 | 1.491e-08 | 4.768e-07 | 2.392e-08 | 7.153e-07 | 6.671e-08 | 1.000000 | 10.7 | 0.071 | 0.066 | 0.080 | PASS |
| thin_thickness_500_grown | cpu_f64->xpu_f32 | 2.457e-06 | 1.634e-08 | 7.734e-07 | 5.544e-08 | 4.327e-07 | 6.918e-08 | 1.000000 | 10.7 | 0.071 | 0.066 | 0.080 | PASS |
| thin_thickness_500_small | cpu_f32->xpu_f32 | 2.980e-07 | 1.094e-08 | 4.768e-07 | 2.235e-08 | 4.768e-07 | 6.292e-08 | 1.000000 | 7.7 | 0.024 | 0.017 | 0.040 | PASS |
| thin_thickness_500_small | cpu_f64->xpu_f32 | 4.486e-07 | 1.171e-08 | 6.457e-07 | 4.855e-08 | 6.250e-07 | 6.320e-08 | 1.000000 | 7.7 | 0.024 | 0.017 | 0.040 | PASS |

## Forward / gradient parity at 2000 primitives

| case | pair | color max | color mean | alpha max | alpha mean | depth max | depth mean | grad cos (vector) | xpu peak MB | cpu_f64 s/call | cpu_f32 s/call | xpu s/call | case verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medium_2000_grown | cpu_f32->xpu_f32 | 8.494e-07 | 4.866e-08 | 4.768e-07 | 4.028e-08 | 7.153e-07 | 1.538e-07 | 1.000000 | 42.6 | 0.178 | 0.117 | 0.113 | PASS |
| medium_2000_grown | cpu_f64->xpu_f32 | 2.798e-05 | 6.608e-08 | 7.363e-07 | 8.699e-08 | 5.539e-07 | 1.179e-07 | 1.000000 | 42.6 | 0.178 | 0.117 | 0.113 | PASS |
| medium_2000_small | cpu_f32->xpu_f32 | 7.153e-07 | 4.469e-08 | 4.172e-07 | 3.663e-08 | 7.153e-07 | 1.465e-07 | 1.000000 | 30.7 | 0.048 | 0.045 | 0.038 | PASS |
| medium_2000_small | cpu_f64->xpu_f32 | 5.784e-07 | 4.224e-08 | 6.364e-07 | 9.276e-08 | 5.378e-07 | 1.285e-07 | 1.000000 | 30.7 | 0.048 | 0.045 | 0.038 | PASS |
| overlap_heavy_2000_grown | cpu_f32->xpu_f32 | 4.730e-03 | 3.905e-06 | 4.172e-07 | 3.778e-08 | 9.537e-07 | 1.518e-07 | 1.000000 | 42.6 | 0.178 | 0.155 | 0.102 | FAIL |
| overlap_heavy_2000_grown | cpu_f64->xpu_f32 | 1.580e-05 | 5.980e-08 | 8.101e-07 | 9.434e-08 | 6.824e-07 | 1.266e-07 | 1.000000 | 42.6 | 0.178 | 0.155 | 0.102 | FAIL |
| overlap_heavy_2000_small | cpu_f32->xpu_f32 | 3.636e-05 | 1.492e-07 | 5.960e-07 | 4.036e-08 | 7.153e-07 | 1.304e-07 | 1.000000 | 30.7 | 0.051 | 0.040 | 0.038 | PASS |
| overlap_heavy_2000_small | cpu_f64->xpu_f32 | 2.156e-05 | 1.147e-07 | 8.364e-07 | 7.895e-08 | 5.383e-07 | 1.256e-07 | 1.000000 | 30.7 | 0.051 | 0.040 | 0.038 | PASS |
| thin_thickness_2000_grown | cpu_f32->xpu_f32 | 9.328e-06 | 3.411e-08 | 1.371e-06 | 5.914e-08 | 7.153e-07 | 6.973e-08 | 1.000000 | 42.6 | 0.177 | 0.139 | 0.102 | PASS |
| thin_thickness_2000_grown | cpu_f64->xpu_f32 | 7.762e-05 | 1.513e-07 | 1.501e-06 | 1.520e-07 | 6.498e-07 | 7.017e-08 | 1.000000 | 42.6 | 0.177 | 0.139 | 0.102 | PASS |
| thin_thickness_2000_small | cpu_f32->xpu_f32 | 7.510e-06 | 5.209e-08 | 1.192e-06 | 6.023e-08 | 7.153e-07 | 6.333e-08 | 1.000000 | 30.7 | 0.050 | 0.042 | 0.039 | PASS |
| thin_thickness_2000_small | cpu_f64->xpu_f32 | 6.880e-06 | 3.773e-08 | 1.266e-06 | 1.219e-07 | 4.392e-07 | 5.726e-08 | 1.000000 | 30.7 | 0.050 | 0.042 | 0.039 | PASS |

## float32-rounding control (CPU float64 -> CPU float32, informational)

| metric | worst max abs | case | cosine |
|---|---|---|---|
| alpha_coverage | 1.711e-06 | thin_thickness_2000_small | 1.000000 |
| color | 4.730e-03 | overlap_heavy_2000_grown | 1.000000 |
| depth | 8.105e-07 | medium_2000_small | 1.000000 |
| loss | 9.614e-07 | overlap_heavy_2000_grown | 1.000000 |
| normal | 3.119e-02 | overlap_heavy_2000_grown | 1.000000 |
| transmittance | 1.711e-06 | thin_thickness_2000_small | 1.000000 |

## Gradient parity per parameter (worst row over all cases)

The acceptance metric is the flattened 9-parameter cosine; the per-parameter rows below are diagnostics (they keep their own PASS/FAIL against the same `gradient` tolerance).

| parameter | worst cosine | max abs | case | pair | verdict |
|---|---|---|---|---|---|

## Chunk / batch invariance on XPU (acceptance)

| case | check | comparison | metric | max abs | mean abs | s/call | verdict |
|---|---|---|---|---|---|---|---|
| medium_100_small | chunk_invariance | chunk_32_vs_128 | color | 1.192e-07 | 5.149e-09 | 0.112 | PASS |
| medium_100_small | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.112 | PASS |
| medium_100_small | chunk_invariance | chunk_32_vs_128 | depth | 4.768e-07 | 6.292e-08 | 0.112 | PASS |
| medium_100_small | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.030 | PASS |
| medium_100_small | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.030 | PASS |
| medium_100_small | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.030 | PASS |
| medium_100_small | chunk_invariance | chunk_512_vs_128 | color | 1.192e-07 | 3.367e-09 | 0.008 | PASS |
| medium_100_small | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.008 | PASS |
| medium_100_small | chunk_invariance | chunk_512_vs_128 | depth | 2.384e-07 | 2.070e-08 | 0.008 | PASS |
| medium_100_small | batch_invariance | split_2_vs_full | color | 5.960e-08 | 5.896e-10 | 0.029 | PASS |
| medium_100_small | batch_invariance | split_2_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.029 | PASS |
| medium_100_small | batch_invariance | split_2_vs_full | depth | 2.384e-07 | 3.311e-09 | 0.029 | PASS |
| medium_100_small | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.034 | PASS |
| medium_100_small | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.034 | PASS |
| medium_100_small | batch_invariance | split_4_vs_full | depth | 4.768e-07 | 6.871e-08 | 0.034 | PASS |
| medium_100_grown | chunk_invariance | chunk_32_vs_128 | color | 1.192e-07 | 5.706e-09 | 0.337 | PASS |
| medium_100_grown | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.337 | PASS |
| medium_100_grown | chunk_invariance | chunk_32_vs_128 | depth | 4.768e-07 | 7.323e-08 | 0.337 | PASS |
| medium_100_grown | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.071 | PASS |
| medium_100_grown | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.071 | PASS |
| medium_100_grown | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.071 | PASS |
| medium_100_grown | chunk_invariance | chunk_512_vs_128 | color | 2.384e-07 | 1.177e-08 | 0.024 | PASS |
| medium_100_grown | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 5.960e-08 | 5.821e-11 | 0.024 | PASS |
| medium_100_grown | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 2.887e-08 | 0.024 | PASS |
| medium_100_grown | batch_invariance | split_2_vs_full | color | 0.000e+00 | 0.000e+00 | 0.099 | PASS |
| medium_100_grown | batch_invariance | split_2_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.099 | PASS |
| medium_100_grown | batch_invariance | split_2_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.099 | PASS |
| medium_100_grown | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.102 | PASS |
| medium_100_grown | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.102 | PASS |
| medium_100_grown | batch_invariance | split_4_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.102 | PASS |
| medium_500_small | chunk_invariance | chunk_32_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.097 | PASS |
| medium_500_small | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.097 | PASS |
| medium_500_small | chunk_invariance | chunk_32_vs_128 | depth | 7.153e-07 | 9.272e-08 | 0.097 | PASS |
| medium_500_small | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.033 | PASS |
| medium_500_small | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.033 | PASS |
| medium_500_small | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.033 | PASS |
| medium_500_small | chunk_invariance | chunk_512_vs_128 | color | 1.192e-07 | 6.577e-09 | 0.007 | PASS |
| medium_500_small | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 1.192e-07 | 4.760e-09 | 0.007 | PASS |
| medium_500_small | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 4.305e-08 | 0.007 | PASS |
| medium_500_small | batch_invariance | split_2_vs_full | color | 5.960e-08 | 4.225e-10 | 0.050 | PASS |
| medium_500_small | batch_invariance | split_2_vs_full | alpha_coverage | 5.960e-08 | 2.070e-10 | 0.050 | PASS |
| medium_500_small | batch_invariance | split_2_vs_full | depth | 2.384e-07 | 7.865e-09 | 0.050 | PASS |
| medium_500_small | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.041 | PASS |
| medium_500_small | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.041 | PASS |
| medium_500_small | batch_invariance | split_4_vs_full | depth | 7.153e-07 | 9.148e-08 | 0.041 | PASS |
| medium_500_grown | chunk_invariance | chunk_32_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.429 | PASS |
| medium_500_grown | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.429 | PASS |
| medium_500_grown | chunk_invariance | chunk_32_vs_128 | depth | 5.960e-07 | 1.088e-07 | 0.429 | PASS |
| medium_500_grown | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.091 | PASS |
| medium_500_grown | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.091 | PASS |
| medium_500_grown | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.091 | PASS |
| medium_500_grown | chunk_invariance | chunk_512_vs_128 | color | 1.788e-07 | 5.546e-09 | 0.039 | PASS |
| medium_500_grown | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 1.192e-07 | 3.842e-09 | 0.039 | PASS |
| medium_500_grown | chunk_invariance | chunk_512_vs_128 | depth | 3.576e-07 | 3.644e-08 | 0.039 | PASS |
| medium_500_grown | batch_invariance | split_2_vs_full | color | 0.000e+00 | 0.000e+00 | 0.142 | PASS |
| medium_500_grown | batch_invariance | split_2_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.142 | PASS |
| medium_500_grown | batch_invariance | split_2_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.142 | PASS |
| medium_500_grown | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.118 | PASS |
| medium_500_grown | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.118 | PASS |
| medium_500_grown | batch_invariance | split_4_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.118 | PASS |
| medium_2000_small | chunk_invariance | chunk_32_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.095 | PASS |
| medium_2000_small | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.095 | PASS |
| medium_2000_small | chunk_invariance | chunk_32_vs_128 | depth | 5.960e-07 | 1.072e-07 | 0.095 | PASS |
| medium_2000_small | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.038 | PASS |
| medium_2000_small | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.038 | PASS |
| medium_2000_small | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.038 | PASS |
| medium_2000_small | chunk_invariance | chunk_512_vs_128 | color | 1.788e-07 | 8.051e-09 | 0.010 | PASS |
| medium_2000_small | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 1.192e-07 | 1.345e-08 | 0.010 | PASS |
| medium_2000_small | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 5.547e-08 | 0.010 | PASS |
| medium_2000_small | batch_invariance | split_2_vs_full | color | 5.960e-08 | 2.156e-10 | 0.073 | PASS |
| medium_2000_small | batch_invariance | split_2_vs_full | alpha_coverage | 5.960e-08 | 2.070e-10 | 0.073 | PASS |
| medium_2000_small | batch_invariance | split_2_vs_full | depth | 4.768e-07 | 1.490e-08 | 0.073 | PASS |
| medium_2000_small | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.046 | PASS |
| medium_2000_small | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.046 | PASS |
| medium_2000_small | batch_invariance | split_4_vs_full | depth | 7.153e-07 | 9.313e-08 | 0.046 | PASS |
| medium_2000_grown | chunk_invariance | chunk_32_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.395 | PASS |
| medium_2000_grown | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.395 | PASS |
| medium_2000_grown | chunk_invariance | chunk_32_vs_128 | depth | 4.768e-07 | 1.136e-07 | 0.395 | PASS |
| medium_2000_grown | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.116 | PASS |
| medium_2000_grown | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.116 | PASS |
| medium_2000_grown | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.116 | PASS |
| medium_2000_grown | chunk_invariance | chunk_512_vs_128 | color | 2.384e-07 | 8.190e-09 | 0.042 | PASS |
| medium_2000_grown | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 2.980e-07 | 1.426e-08 | 0.042 | PASS |
| medium_2000_grown | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 5.122e-08 | 0.042 | PASS |
| medium_2000_grown | batch_invariance | split_2_vs_full | color | 0.000e+00 | 0.000e+00 | 0.124 | PASS |
| medium_2000_grown | batch_invariance | split_2_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.124 | PASS |
| medium_2000_grown | batch_invariance | split_2_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.124 | PASS |
| medium_2000_grown | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.127 | PASS |
| medium_2000_grown | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.127 | PASS |
| medium_2000_grown | batch_invariance | split_4_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.127 | PASS |
| overlap_heavy_100_small | chunk_invariance | chunk_32_vs_128 | color | 1.192e-07 | 5.661e-09 | 0.079 | PASS |
| overlap_heavy_100_small | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.079 | PASS |
| overlap_heavy_100_small | chunk_invariance | chunk_32_vs_128 | depth | 4.768e-07 | 8.361e-08 | 0.079 | PASS |
| overlap_heavy_100_small | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.040 | PASS |
| overlap_heavy_100_small | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.040 | PASS |
| overlap_heavy_100_small | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.040 | PASS |
| overlap_heavy_100_small | chunk_invariance | chunk_512_vs_128 | color | 1.192e-07 | 3.646e-09 | 0.010 | PASS |
| overlap_heavy_100_small | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 5.960e-08 | 2.070e-10 | 0.010 | PASS |
| overlap_heavy_100_small | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 2.815e-08 | 0.010 | PASS |
| overlap_heavy_100_small | batch_invariance | split_2_vs_full | color | 1.192e-07 | 8.203e-10 | 0.062 | PASS |
| overlap_heavy_100_small | batch_invariance | split_2_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.062 | PASS |
| overlap_heavy_100_small | batch_invariance | split_2_vs_full | depth | 4.768e-07 | 8.278e-09 | 0.062 | PASS |
| overlap_heavy_100_small | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.039 | PASS |
| overlap_heavy_100_small | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.039 | PASS |
| overlap_heavy_100_small | batch_invariance | split_4_vs_full | depth | 4.768e-07 | 8.899e-08 | 0.039 | PASS |
| overlap_heavy_100_grown | chunk_invariance | chunk_32_vs_128 | color | 2.384e-07 | 5.793e-09 | 0.304 | PASS |
| overlap_heavy_100_grown | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.304 | PASS |
| overlap_heavy_100_grown | chunk_invariance | chunk_32_vs_128 | depth | 7.153e-07 | 8.126e-08 | 0.304 | PASS |
| overlap_heavy_100_grown | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.078 | PASS |
| overlap_heavy_100_grown | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.078 | PASS |
| overlap_heavy_100_grown | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.078 | PASS |
| overlap_heavy_100_grown | chunk_invariance | chunk_512_vs_128 | color | 3.576e-07 | 1.168e-08 | 0.037 | PASS |
| overlap_heavy_100_grown | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 5.960e-08 | 1.164e-10 | 0.037 | PASS |
| overlap_heavy_100_grown | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 2.980e-08 | 0.037 | PASS |
| overlap_heavy_100_grown | batch_invariance | split_2_vs_full | color | 0.000e+00 | 0.000e+00 | 0.107 | PASS |
| overlap_heavy_100_grown | batch_invariance | split_2_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.107 | PASS |
| overlap_heavy_100_grown | batch_invariance | split_2_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.107 | PASS |
| overlap_heavy_100_grown | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.142 | PASS |
| overlap_heavy_100_grown | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.142 | PASS |
| overlap_heavy_100_grown | batch_invariance | split_4_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.142 | PASS |
| overlap_heavy_500_small | chunk_invariance | chunk_32_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.101 | PASS |
| overlap_heavy_500_small | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.101 | PASS |
| overlap_heavy_500_small | chunk_invariance | chunk_32_vs_128 | depth | 7.153e-07 | 9.893e-08 | 0.101 | PASS |
| overlap_heavy_500_small | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.037 | PASS |
| overlap_heavy_500_small | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.037 | PASS |
| overlap_heavy_500_small | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.037 | PASS |
| overlap_heavy_500_small | chunk_invariance | chunk_512_vs_128 | color | 1.788e-07 | 5.870e-09 | 0.010 | PASS |
| overlap_heavy_500_small | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 1.788e-07 | 3.311e-09 | 0.010 | PASS |
| overlap_heavy_500_small | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 4.181e-08 | 0.010 | PASS |
| overlap_heavy_500_small | batch_invariance | split_2_vs_full | color | 5.960e-08 | 2.759e-10 | 0.070 | PASS |
| overlap_heavy_500_small | batch_invariance | split_2_vs_full | alpha_coverage | 5.960e-08 | 2.070e-10 | 0.070 | PASS |
| overlap_heavy_500_small | batch_invariance | split_2_vs_full | depth | 4.768e-07 | 1.076e-08 | 0.070 | PASS |
| overlap_heavy_500_small | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.037 | PASS |
| overlap_heavy_500_small | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.037 | PASS |
| overlap_heavy_500_small | batch_invariance | split_4_vs_full | depth | 7.153e-07 | 9.727e-08 | 0.037 | PASS |
| overlap_heavy_500_grown | chunk_invariance | chunk_32_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.385 | PASS |
| overlap_heavy_500_grown | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.385 | PASS |
| overlap_heavy_500_grown | chunk_invariance | chunk_32_vs_128 | depth | 7.153e-07 | 1.064e-07 | 0.385 | PASS |
| overlap_heavy_500_grown | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.081 | PASS |
| overlap_heavy_500_grown | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.081 | PASS |
| overlap_heavy_500_grown | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.081 | PASS |
| overlap_heavy_500_grown | chunk_invariance | chunk_512_vs_128 | color | 2.384e-07 | 7.271e-09 | 0.037 | PASS |
| overlap_heavy_500_grown | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 1.788e-07 | 3.551e-09 | 0.037 | PASS |
| overlap_heavy_500_grown | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 4.191e-08 | 0.037 | PASS |
| overlap_heavy_500_grown | batch_invariance | split_2_vs_full | color | 0.000e+00 | 0.000e+00 | 0.144 | PASS |
| overlap_heavy_500_grown | batch_invariance | split_2_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.144 | PASS |
| overlap_heavy_500_grown | batch_invariance | split_2_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.144 | PASS |
| overlap_heavy_500_grown | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.144 | PASS |
| overlap_heavy_500_grown | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.144 | PASS |
| overlap_heavy_500_grown | batch_invariance | split_4_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.144 | PASS |
| overlap_heavy_2000_small | chunk_invariance | chunk_32_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.113 | PASS |
| overlap_heavy_2000_small | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.113 | PASS |
| overlap_heavy_2000_small | chunk_invariance | chunk_32_vs_128 | depth | 9.537e-07 | 9.189e-08 | 0.113 | PASS |
| overlap_heavy_2000_small | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.039 | PASS |
| overlap_heavy_2000_small | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.039 | PASS |
| overlap_heavy_2000_small | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.039 | PASS |
| overlap_heavy_2000_small | chunk_invariance | chunk_512_vs_128 | color | 2.384e-07 | 1.011e-08 | 0.011 | PASS |
| overlap_heavy_2000_small | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 1.788e-07 | 1.407e-08 | 0.011 | PASS |
| overlap_heavy_2000_small | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 6.499e-08 | 0.011 | PASS |
| overlap_heavy_2000_small | batch_invariance | split_2_vs_full | color | 5.960e-08 | 2.221e-10 | 0.065 | PASS |
| overlap_heavy_2000_small | batch_invariance | split_2_vs_full | alpha_coverage | 5.960e-08 | 2.070e-10 | 0.065 | PASS |
| overlap_heavy_2000_small | batch_invariance | split_2_vs_full | depth | 4.768e-07 | 1.325e-08 | 0.065 | PASS |
| overlap_heavy_2000_small | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.037 | PASS |
| overlap_heavy_2000_small | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.037 | PASS |
| overlap_heavy_2000_small | batch_invariance | split_4_vs_full | depth | 9.537e-07 | 1.055e-07 | 0.037 | PASS |
| overlap_heavy_2000_grown | chunk_invariance | chunk_32_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.440 | PASS |
| overlap_heavy_2000_grown | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.440 | PASS |
| overlap_heavy_2000_grown | chunk_invariance | chunk_32_vs_128 | depth | 7.153e-07 | 1.192e-07 | 0.440 | PASS |
| overlap_heavy_2000_grown | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.107 | PASS |
| overlap_heavy_2000_grown | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.107 | PASS |
| overlap_heavy_2000_grown | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.107 | PASS |
| overlap_heavy_2000_grown | chunk_invariance | chunk_512_vs_128 | color | 2.384e-07 | 1.188e-08 | 0.049 | PASS |
| overlap_heavy_2000_grown | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 2.384e-07 | 1.484e-08 | 0.049 | PASS |
| overlap_heavy_2000_grown | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 6.252e-08 | 0.049 | PASS |
| overlap_heavy_2000_grown | batch_invariance | split_2_vs_full | color | 0.000e+00 | 0.000e+00 | 0.137 | PASS |
| overlap_heavy_2000_grown | batch_invariance | split_2_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.137 | PASS |
| overlap_heavy_2000_grown | batch_invariance | split_2_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.137 | PASS |
| overlap_heavy_2000_grown | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.147 | PASS |
| overlap_heavy_2000_grown | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.147 | PASS |
| overlap_heavy_2000_grown | batch_invariance | split_4_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.147 | PASS |
| thin_thickness_100_small | chunk_invariance | chunk_32_vs_128 | color | 1.788e-07 | 3.955e-09 | 0.086 | PASS |
| thin_thickness_100_small | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.086 | PASS |
| thin_thickness_100_small | chunk_invariance | chunk_32_vs_128 | depth | 3.576e-07 | 3.518e-08 | 0.086 | PASS |
| thin_thickness_100_small | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.034 | PASS |
| thin_thickness_100_small | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.034 | PASS |
| thin_thickness_100_small | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.034 | PASS |
| thin_thickness_100_small | chunk_invariance | chunk_512_vs_128 | color | 1.788e-07 | 1.587e-09 | 0.011 | PASS |
| thin_thickness_100_small | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 5.960e-08 | 1.242e-09 | 0.011 | PASS |
| thin_thickness_100_small | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 1.076e-08 | 0.011 | PASS |
| thin_thickness_100_small | batch_invariance | split_2_vs_full | color | 1.788e-07 | 1.042e-09 | 0.071 | PASS |
| thin_thickness_100_small | batch_invariance | split_2_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.071 | PASS |
| thin_thickness_100_small | batch_invariance | split_2_vs_full | depth | 2.384e-07 | 2.484e-09 | 0.071 | PASS |
| thin_thickness_100_small | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.045 | PASS |
| thin_thickness_100_small | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.045 | PASS |
| thin_thickness_100_small | batch_invariance | split_4_vs_full | depth | 4.768e-07 | 3.643e-08 | 0.045 | PASS |
| thin_thickness_100_grown | chunk_invariance | chunk_32_vs_128 | color | 2.384e-07 | 4.061e-09 | 0.365 | PASS |
| thin_thickness_100_grown | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.365 | PASS |
| thin_thickness_100_grown | chunk_invariance | chunk_32_vs_128 | depth | 4.768e-07 | 3.993e-08 | 0.365 | PASS |
| thin_thickness_100_grown | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.074 | PASS |
| thin_thickness_100_grown | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.074 | PASS |
| thin_thickness_100_grown | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.074 | PASS |
| thin_thickness_100_grown | chunk_invariance | chunk_512_vs_128 | color | 4.172e-07 | 9.273e-09 | 0.040 | PASS |
| thin_thickness_100_grown | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 1.192e-07 | 1.048e-09 | 0.040 | PASS |
| thin_thickness_100_grown | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 1.187e-08 | 0.040 | PASS |
| thin_thickness_100_grown | batch_invariance | split_2_vs_full | color | 0.000e+00 | 0.000e+00 | 0.140 | PASS |
| thin_thickness_100_grown | batch_invariance | split_2_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.140 | PASS |
| thin_thickness_100_grown | batch_invariance | split_2_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.140 | PASS |
| thin_thickness_100_grown | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.126 | PASS |
| thin_thickness_100_grown | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.126 | PASS |
| thin_thickness_100_grown | batch_invariance | split_4_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.126 | PASS |
| thin_thickness_500_small | chunk_invariance | chunk_32_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.099 | PASS |
| thin_thickness_500_small | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.099 | PASS |
| thin_thickness_500_small | chunk_invariance | chunk_32_vs_128 | depth | 4.768e-07 | 4.677e-08 | 0.099 | PASS |
| thin_thickness_500_small | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.040 | PASS |
| thin_thickness_500_small | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.040 | PASS |
| thin_thickness_500_small | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.040 | PASS |
| thin_thickness_500_small | chunk_invariance | chunk_512_vs_128 | color | 2.384e-07 | 3.446e-09 | 0.012 | PASS |
| thin_thickness_500_small | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 2.384e-07 | 8.071e-09 | 0.012 | PASS |
| thin_thickness_500_small | chunk_invariance | chunk_512_vs_128 | depth | 2.384e-07 | 1.532e-08 | 0.012 | PASS |
| thin_thickness_500_small | batch_invariance | split_2_vs_full | color | 5.960e-08 | 2.544e-10 | 0.073 | PASS |
| thin_thickness_500_small | batch_invariance | split_2_vs_full | alpha_coverage | 5.960e-08 | 2.070e-10 | 0.073 | PASS |
| thin_thickness_500_small | batch_invariance | split_2_vs_full | depth | 2.384e-07 | 5.795e-09 | 0.073 | PASS |
| thin_thickness_500_small | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.053 | PASS |
| thin_thickness_500_small | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.053 | PASS |
| thin_thickness_500_small | batch_invariance | split_4_vs_full | depth | 4.768e-07 | 4.967e-08 | 0.053 | PASS |
| thin_thickness_500_grown | chunk_invariance | chunk_32_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.373 | PASS |
| thin_thickness_500_grown | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.373 | PASS |
| thin_thickness_500_grown | chunk_invariance | chunk_32_vs_128 | depth | 4.768e-07 | 5.518e-08 | 0.373 | PASS |
| thin_thickness_500_grown | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.078 | PASS |
| thin_thickness_500_grown | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.078 | PASS |
| thin_thickness_500_grown | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.078 | PASS |
| thin_thickness_500_grown | chunk_invariance | chunk_512_vs_128 | color | 1.788e-07 | 3.334e-09 | 0.040 | PASS |
| thin_thickness_500_grown | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 2.980e-07 | 9.139e-09 | 0.040 | PASS |
| thin_thickness_500_grown | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 2.037e-08 | 0.040 | PASS |
| thin_thickness_500_grown | batch_invariance | split_2_vs_full | color | 0.000e+00 | 0.000e+00 | 0.149 | PASS |
| thin_thickness_500_grown | batch_invariance | split_2_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.149 | PASS |
| thin_thickness_500_grown | batch_invariance | split_2_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.149 | PASS |
| thin_thickness_500_grown | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.130 | PASS |
| thin_thickness_500_grown | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.130 | PASS |
| thin_thickness_500_grown | batch_invariance | split_4_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.130 | PASS |
| thin_thickness_2000_small | chunk_invariance | chunk_32_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.095 | PASS |
| thin_thickness_2000_small | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.095 | PASS |
| thin_thickness_2000_small | chunk_invariance | chunk_32_vs_128 | depth | 4.768e-07 | 4.470e-08 | 0.095 | PASS |
| thin_thickness_2000_small | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.043 | PASS |
| thin_thickness_2000_small | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.043 | PASS |
| thin_thickness_2000_small | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.043 | PASS |
| thin_thickness_2000_small | chunk_invariance | chunk_512_vs_128 | color | 1.788e-07 | 5.391e-09 | 0.010 | PASS |
| thin_thickness_2000_small | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 3.576e-07 | 1.345e-08 | 0.010 | PASS |
| thin_thickness_2000_small | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 2.773e-08 | 0.010 | PASS |
| thin_thickness_2000_small | batch_invariance | split_2_vs_full | color | 1.192e-07 | 3.191e-10 | 0.067 | PASS |
| thin_thickness_2000_small | batch_invariance | split_2_vs_full | alpha_coverage | 5.960e-08 | 2.070e-10 | 0.067 | PASS |
| thin_thickness_2000_small | batch_invariance | split_2_vs_full | depth | 4.768e-07 | 5.381e-09 | 0.067 | PASS |
| thin_thickness_2000_small | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.054 | PASS |
| thin_thickness_2000_small | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.054 | PASS |
| thin_thickness_2000_small | batch_invariance | split_4_vs_full | depth | 4.768e-07 | 4.056e-08 | 0.054 | PASS |
| thin_thickness_2000_grown | chunk_invariance | chunk_32_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.355 | PASS |
| thin_thickness_2000_grown | chunk_invariance | chunk_32_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.355 | PASS |
| thin_thickness_2000_grown | chunk_invariance | chunk_32_vs_128 | depth | 7.153e-07 | 5.635e-08 | 0.355 | PASS |
| thin_thickness_2000_grown | chunk_invariance | chunk_128_vs_128 | color | 0.000e+00 | 0.000e+00 | 0.116 | PASS |
| thin_thickness_2000_grown | chunk_invariance | chunk_128_vs_128 | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.116 | PASS |
| thin_thickness_2000_grown | chunk_invariance | chunk_128_vs_128 | depth | 0.000e+00 | 0.000e+00 | 0.116 | PASS |
| thin_thickness_2000_grown | chunk_invariance | chunk_512_vs_128 | color | 3.576e-07 | 5.335e-09 | 0.042 | PASS |
| thin_thickness_2000_grown | chunk_invariance | chunk_512_vs_128 | alpha_coverage | 4.768e-07 | 1.467e-08 | 0.042 | PASS |
| thin_thickness_2000_grown | chunk_invariance | chunk_512_vs_128 | depth | 4.768e-07 | 2.875e-08 | 0.042 | PASS |
| thin_thickness_2000_grown | batch_invariance | split_2_vs_full | color | 0.000e+00 | 0.000e+00 | 0.110 | PASS |
| thin_thickness_2000_grown | batch_invariance | split_2_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.110 | PASS |
| thin_thickness_2000_grown | batch_invariance | split_2_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.110 | PASS |
| thin_thickness_2000_grown | batch_invariance | split_4_vs_full | color | 0.000e+00 | 0.000e+00 | 0.143 | PASS |
| thin_thickness_2000_grown | batch_invariance | split_4_vs_full | alpha_coverage | 0.000e+00 | 0.000e+00 | 0.143 | PASS |
| thin_thickness_2000_grown | batch_invariance | split_4_vs_full | depth | 0.000e+00 | 0.000e+00 | 0.143 | PASS |

## CPU exact reference (16-ray coverage-ranked subset; scheme bias, not acceptance)

| case | renderer | metric | max abs | mean abs | cosine | verdict vs 1e-4 |
|---|---|---|---|---|---|---|
| medium_100_small | exact_ref->cpu_f64 | color | 1.621e-02 | 1.623e-03 | 0.999970 | FAIL |
| medium_100_small | exact_ref->cpu_f64 | alpha_coverage | 7.164e-10 | 2.148e-10 | 1.000000 | PASS |
| medium_100_small | exact_ref->cpu_f64 | depth | 5.000e-03 | 1.454e-03 | 1.000000 | FAIL |
| medium_100_small | exact_ref->cpu_f32 | color | 1.621e-02 | 1.623e-03 | 0.999970 | FAIL |
| medium_100_small | exact_ref->cpu_f32 | alpha_coverage | 2.816e-07 | 8.418e-08 | 1.000000 | PASS |
| medium_100_small | exact_ref->cpu_f32 | depth | 4.999e-03 | 1.454e-03 | 1.000000 | FAIL |
| medium_100_small | exact_ref->xpu_f32 | color | 1.621e-02 | 1.623e-03 | 0.999970 | FAIL |
| medium_100_small | exact_ref->xpu_f32 | alpha_coverage | 2.816e-07 | 7.230e-08 | 1.000000 | PASS |
| medium_100_small | exact_ref->xpu_f32 | depth | 4.999e-03 | 1.454e-03 | 1.000000 | FAIL |
| medium_100_grown | exact_ref->cpu_f64 | color | 1.905e-02 | 1.405e-03 | 0.999908 | FAIL |
| medium_100_grown | exact_ref->cpu_f64 | alpha_coverage | 7.245e-10 | 2.246e-10 | 1.000000 | PASS |
| medium_100_grown | exact_ref->cpu_f64 | depth | 1.258e-02 | 1.991e-03 | 0.999999 | FAIL |
| medium_100_grown | exact_ref->cpu_f32 | color | 1.905e-02 | 1.405e-03 | 0.999908 | FAIL |
| medium_100_grown | exact_ref->cpu_f32 | alpha_coverage | 3.384e-07 | 7.550e-08 | 1.000000 | PASS |
| medium_100_grown | exact_ref->cpu_f32 | depth | 1.258e-02 | 1.991e-03 | 0.999999 | FAIL |
| medium_100_grown | exact_ref->xpu_f32 | color | 1.905e-02 | 1.405e-03 | 0.999908 | FAIL |
| medium_100_grown | exact_ref->xpu_f32 | alpha_coverage | 3.384e-07 | 1.078e-07 | 1.000000 | PASS |
| medium_100_grown | exact_ref->xpu_f32 | depth | 1.258e-02 | 1.991e-03 | 0.999999 | FAIL |
| medium_500_small | exact_ref->cpu_f64 | color | 3.644e-02 | 2.555e-03 | 0.999842 | FAIL |
| medium_500_small | exact_ref->cpu_f64 | alpha_coverage | 6.996e-10 | 1.082e-10 | 1.000000 | PASS |
| medium_500_small | exact_ref->cpu_f64 | depth | 1.132e-02 | 3.566e-03 | 0.999998 | FAIL |
| medium_500_small | exact_ref->cpu_f32 | color | 3.644e-02 | 2.555e-03 | 0.999842 | FAIL |
| medium_500_small | exact_ref->cpu_f32 | alpha_coverage | 3.901e-07 | 6.760e-08 | 1.000000 | PASS |
| medium_500_small | exact_ref->cpu_f32 | depth | 1.132e-02 | 3.566e-03 | 0.999998 | FAIL |
| medium_500_small | exact_ref->xpu_f32 | color | 3.644e-02 | 2.555e-03 | 0.999842 | FAIL |
| medium_500_small | exact_ref->xpu_f32 | alpha_coverage | 2.729e-07 | 7.133e-08 | 1.000000 | PASS |
| medium_500_small | exact_ref->xpu_f32 | depth | 1.132e-02 | 3.566e-03 | 0.999998 | FAIL |
| medium_500_grown | exact_ref->cpu_f64 | color | 3.202e-02 | 3.393e-03 | 0.999680 | FAIL |
| medium_500_grown | exact_ref->cpu_f64 | alpha_coverage | 7.257e-10 | 1.027e-10 | 1.000000 | PASS |
| medium_500_grown | exact_ref->cpu_f64 | depth | 2.229e-02 | 4.842e-03 | 0.999994 | FAIL |
| medium_500_grown | exact_ref->cpu_f32 | color | 3.202e-02 | 3.393e-03 | 0.999680 | FAIL |
| medium_500_grown | exact_ref->cpu_f32 | alpha_coverage | 2.925e-07 | 7.644e-08 | 1.000000 | PASS |
| medium_500_grown | exact_ref->cpu_f32 | depth | 2.229e-02 | 4.842e-03 | 0.999994 | FAIL |
| medium_500_grown | exact_ref->xpu_f32 | color | 3.202e-02 | 3.393e-03 | 0.999680 | FAIL |
| medium_500_grown | exact_ref->xpu_f32 | alpha_coverage | 2.683e-07 | 7.644e-08 | 1.000000 | PASS |
| medium_500_grown | exact_ref->xpu_f32 | depth | 2.229e-02 | 4.842e-03 | 0.999994 | FAIL |
| medium_2000_small | exact_ref->cpu_f64 | color | 3.717e-02 | 4.276e-03 | 0.999819 | FAIL |
| medium_2000_small | exact_ref->cpu_f64 | alpha_coverage | 4.711e-10 | 6.919e-11 | 1.000000 | PASS |
| medium_2000_small | exact_ref->cpu_f64 | depth | 1.832e-02 | 4.991e-03 | 0.999994 | FAIL |
| medium_2000_small | exact_ref->cpu_f32 | color | 3.717e-02 | 4.276e-03 | 0.999819 | FAIL |
| medium_2000_small | exact_ref->cpu_f32 | alpha_coverage | 4.036e-07 | 7.966e-08 | 1.000000 | PASS |
| medium_2000_small | exact_ref->cpu_f32 | depth | 1.832e-02 | 4.991e-03 | 0.999994 | FAIL |
| medium_2000_small | exact_ref->xpu_f32 | color | 3.717e-02 | 4.276e-03 | 0.999819 | FAIL |
| medium_2000_small | exact_ref->xpu_f32 | alpha_coverage | 2.844e-07 | 7.032e-08 | 1.000000 | PASS |
| medium_2000_small | exact_ref->xpu_f32 | depth | 1.832e-02 | 4.991e-03 | 0.999994 | FAIL |
| medium_2000_grown | exact_ref->cpu_f64 | color | 7.016e-03 | 1.665e-03 | 0.999965 | FAIL |
| medium_2000_grown | exact_ref->cpu_f64 | alpha_coverage | 6.524e-10 | 8.118e-11 | 1.000000 | PASS |
| medium_2000_grown | exact_ref->cpu_f64 | depth | 1.545e-02 | 4.985e-03 | 0.999995 | FAIL |
| medium_2000_grown | exact_ref->cpu_f32 | color | 7.016e-03 | 1.665e-03 | 0.999965 | FAIL |
| medium_2000_grown | exact_ref->cpu_f32 | alpha_coverage | 4.718e-07 | 1.221e-07 | 1.000000 | PASS |
| medium_2000_grown | exact_ref->cpu_f32 | depth | 1.545e-02 | 4.985e-03 | 0.999995 | FAIL |
| medium_2000_grown | exact_ref->xpu_f32 | color | 7.016e-03 | 1.665e-03 | 0.999965 | FAIL |
| medium_2000_grown | exact_ref->xpu_f32 | alpha_coverage | 3.601e-07 | 1.115e-07 | 1.000000 | PASS |
| medium_2000_grown | exact_ref->xpu_f32 | depth | 1.545e-02 | 4.985e-03 | 0.999995 | FAIL |
| overlap_heavy_100_small | exact_ref->cpu_f64 | color | 2.437e-02 | 2.676e-03 | 0.999880 | FAIL |
| overlap_heavy_100_small | exact_ref->cpu_f64 | alpha_coverage | 7.215e-10 | 2.196e-10 | 1.000000 | PASS |
| overlap_heavy_100_small | exact_ref->cpu_f64 | depth | 1.149e-02 | 2.873e-03 | 0.999998 | FAIL |
| overlap_heavy_100_small | exact_ref->cpu_f32 | color | 2.437e-02 | 2.676e-03 | 0.999880 | FAIL |
| overlap_heavy_100_small | exact_ref->cpu_f32 | alpha_coverage | 2.674e-07 | 6.767e-08 | 1.000000 | PASS |
| overlap_heavy_100_small | exact_ref->cpu_f32 | depth | 1.149e-02 | 2.873e-03 | 0.999998 | FAIL |
| overlap_heavy_100_small | exact_ref->xpu_f32 | color | 2.437e-02 | 2.676e-03 | 0.999880 | FAIL |
| overlap_heavy_100_small | exact_ref->xpu_f32 | alpha_coverage | 3.421e-07 | 8.095e-08 | 1.000000 | PASS |
| overlap_heavy_100_small | exact_ref->xpu_f32 | depth | 1.149e-02 | 2.873e-03 | 0.999998 | FAIL |
| overlap_heavy_100_grown | exact_ref->cpu_f64 | color | 2.334e-02 | 3.026e-03 | 0.999697 | FAIL |
| overlap_heavy_100_grown | exact_ref->cpu_f64 | alpha_coverage | 7.223e-10 | 2.229e-10 | 1.000000 | PASS |
| overlap_heavy_100_grown | exact_ref->cpu_f64 | depth | 1.408e-02 | 3.244e-03 | 0.999998 | FAIL |
| overlap_heavy_100_grown | exact_ref->cpu_f32 | color | 2.334e-02 | 3.026e-03 | 0.999697 | FAIL |
| overlap_heavy_100_grown | exact_ref->cpu_f32 | alpha_coverage | 1.810e-07 | 5.912e-08 | 1.000000 | PASS |
| overlap_heavy_100_grown | exact_ref->cpu_f32 | depth | 1.408e-02 | 3.244e-03 | 0.999998 | FAIL |
| overlap_heavy_100_grown | exact_ref->xpu_f32 | color | 2.334e-02 | 3.026e-03 | 0.999697 | FAIL |
| overlap_heavy_100_grown | exact_ref->xpu_f32 | alpha_coverage | 1.810e-07 | 6.092e-08 | 1.000000 | PASS |
| overlap_heavy_100_grown | exact_ref->xpu_f32 | depth | 1.408e-02 | 3.244e-03 | 0.999998 | FAIL |
| overlap_heavy_500_small | exact_ref->cpu_f64 | color | 4.725e-02 | 5.919e-03 | 0.999494 | FAIL |
| overlap_heavy_500_small | exact_ref->cpu_f64 | alpha_coverage | 7.211e-10 | 1.070e-10 | 1.000000 | PASS |
| overlap_heavy_500_small | exact_ref->cpu_f64 | depth | 3.353e-02 | 8.129e-03 | 0.999984 | FAIL |
| overlap_heavy_500_small | exact_ref->cpu_f32 | color | 4.725e-02 | 5.919e-03 | 0.999494 | FAIL |
| overlap_heavy_500_small | exact_ref->cpu_f32 | alpha_coverage | 2.468e-07 | 6.306e-08 | 1.000000 | PASS |
| overlap_heavy_500_small | exact_ref->cpu_f32 | depth | 3.353e-02 | 8.129e-03 | 0.999984 | FAIL |
| overlap_heavy_500_small | exact_ref->xpu_f32 | color | 4.725e-02 | 5.919e-03 | 0.999494 | FAIL |
| overlap_heavy_500_small | exact_ref->xpu_f32 | alpha_coverage | 3.064e-07 | 8.169e-08 | 1.000000 | PASS |
| overlap_heavy_500_small | exact_ref->xpu_f32 | depth | 3.353e-02 | 8.129e-03 | 0.999984 | FAIL |
| overlap_heavy_500_grown | exact_ref->cpu_f64 | color | 6.347e-02 | 7.965e-03 | 0.999363 | FAIL |
| overlap_heavy_500_grown | exact_ref->cpu_f64 | alpha_coverage | 7.252e-10 | 1.074e-10 | 1.000000 | PASS |
| overlap_heavy_500_grown | exact_ref->cpu_f64 | depth | 3.779e-02 | 9.335e-03 | 0.999982 | FAIL |
| overlap_heavy_500_grown | exact_ref->cpu_f32 | color | 6.347e-02 | 7.965e-03 | 0.999363 | FAIL |
| overlap_heavy_500_grown | exact_ref->cpu_f32 | alpha_coverage | 2.155e-07 | 7.279e-08 | 1.000000 | PASS |
| overlap_heavy_500_grown | exact_ref->cpu_f32 | depth | 3.779e-02 | 9.335e-03 | 0.999982 | FAIL |
| overlap_heavy_500_grown | exact_ref->xpu_f32 | color | 6.347e-02 | 7.965e-03 | 0.999363 | FAIL |
| overlap_heavy_500_grown | exact_ref->xpu_f32 | alpha_coverage | 1.559e-07 | 5.156e-08 | 1.000000 | PASS |
| overlap_heavy_500_grown | exact_ref->xpu_f32 | depth | 3.779e-02 | 9.335e-03 | 0.999982 | FAIL |
| overlap_heavy_2000_small | exact_ref->cpu_f64 | color | 6.323e-02 | 7.525e-03 | 0.998653 | FAIL |
| overlap_heavy_2000_small | exact_ref->cpu_f64 | alpha_coverage | 4.346e-10 | 5.918e-11 | 1.000000 | PASS |
| overlap_heavy_2000_small | exact_ref->cpu_f64 | depth | 4.644e-02 | 1.336e-02 | 0.999964 | FAIL |
| overlap_heavy_2000_small | exact_ref->cpu_f32 | color | 6.323e-02 | 7.525e-03 | 0.998653 | FAIL |
| overlap_heavy_2000_small | exact_ref->cpu_f32 | alpha_coverage | 5.533e-07 | 1.203e-07 | 1.000000 | PASS |
| overlap_heavy_2000_small | exact_ref->cpu_f32 | depth | 4.644e-02 | 1.336e-02 | 0.999964 | FAIL |
| overlap_heavy_2000_small | exact_ref->xpu_f32 | color | 6.323e-02 | 7.525e-03 | 0.998653 | FAIL |
| overlap_heavy_2000_small | exact_ref->xpu_f32 | alpha_coverage | 2.194e-07 | 7.186e-08 | 1.000000 | PASS |
| overlap_heavy_2000_small | exact_ref->xpu_f32 | depth | 4.644e-02 | 1.336e-02 | 0.999964 | FAIL |
| overlap_heavy_2000_grown | exact_ref->cpu_f64 | color | 4.392e-02 | 7.145e-03 | 0.999453 | FAIL |
| overlap_heavy_2000_grown | exact_ref->cpu_f64 | alpha_coverage | 6.727e-10 | 8.008e-11 | 1.000000 | PASS |
| overlap_heavy_2000_grown | exact_ref->cpu_f64 | depth | 5.227e-02 | 1.385e-02 | 0.999962 | FAIL |
| overlap_heavy_2000_grown | exact_ref->cpu_f32 | color | 4.392e-02 | 7.145e-03 | 0.999453 | FAIL |
| overlap_heavy_2000_grown | exact_ref->cpu_f32 | alpha_coverage | 5.044e-07 | 1.044e-07 | 1.000000 | PASS |
| overlap_heavy_2000_grown | exact_ref->cpu_f32 | depth | 5.227e-02 | 1.385e-02 | 0.999962 | FAIL |
| overlap_heavy_2000_grown | exact_ref->xpu_f32 | color | 4.392e-02 | 7.145e-03 | 0.999453 | FAIL |
| overlap_heavy_2000_grown | exact_ref->xpu_f32 | alpha_coverage | 6.236e-07 | 1.004e-07 | 1.000000 | PASS |
| overlap_heavy_2000_grown | exact_ref->xpu_f32 | depth | 5.227e-02 | 1.385e-02 | 0.999962 | FAIL |
| thin_thickness_100_small | exact_ref->cpu_f64 | color | 1.933e-03 | 1.608e-04 | 0.999999 | FAIL |
| thin_thickness_100_small | exact_ref->cpu_f64 | alpha_coverage | 7.226e-10 | 1.133e-10 | 1.000000 | PASS |
| thin_thickness_100_small | exact_ref->cpu_f64 | depth | 6.579e-05 | 1.700e-05 | 1.000000 | PASS |
| thin_thickness_100_small | exact_ref->cpu_f32 | color | 1.933e-03 | 1.608e-04 | 0.999999 | FAIL |
| thin_thickness_100_small | exact_ref->cpu_f32 | alpha_coverage | 3.360e-07 | 6.072e-08 | 1.000000 | PASS |
| thin_thickness_100_small | exact_ref->cpu_f32 | depth | 6.586e-05 | 1.711e-05 | 1.000000 | PASS |
| thin_thickness_100_small | exact_ref->xpu_f32 | color | 1.933e-03 | 1.608e-04 | 0.999999 | FAIL |
| thin_thickness_100_small | exact_ref->xpu_f32 | alpha_coverage | 2.168e-07 | 6.193e-08 | 1.000000 | PASS |
| thin_thickness_100_small | exact_ref->xpu_f32 | depth | 6.586e-05 | 1.710e-05 | 1.000000 | PASS |
| thin_thickness_100_grown | exact_ref->cpu_f64 | color | 2.343e-03 | 2.795e-04 | 0.999998 | FAIL |
| thin_thickness_100_grown | exact_ref->cpu_f64 | alpha_coverage | 7.181e-10 | 1.074e-10 | 1.000000 | PASS |
| thin_thickness_100_grown | exact_ref->cpu_f64 | depth | 3.083e-04 | 3.698e-05 | 1.000000 | FAIL |
| thin_thickness_100_grown | exact_ref->cpu_f32 | color | 2.344e-03 | 2.795e-04 | 0.999998 | FAIL |
| thin_thickness_100_grown | exact_ref->cpu_f32 | alpha_coverage | 2.184e-07 | 6.377e-08 | 1.000000 | PASS |
| thin_thickness_100_grown | exact_ref->cpu_f32 | depth | 3.085e-04 | 3.706e-05 | 1.000000 | FAIL |
| thin_thickness_100_grown | exact_ref->xpu_f32 | color | 2.343e-03 | 2.795e-04 | 0.999998 | FAIL |
| thin_thickness_100_grown | exact_ref->xpu_f32 | alpha_coverage | 2.184e-07 | 6.004e-08 | 1.000000 | PASS |
| thin_thickness_100_grown | exact_ref->xpu_f32 | depth | 3.080e-04 | 3.707e-05 | 1.000000 | FAIL |
| thin_thickness_500_small | exact_ref->cpu_f64 | color | 2.075e-03 | 1.329e-04 | 1.000000 | FAIL |
| thin_thickness_500_small | exact_ref->cpu_f64 | alpha_coverage | 7.061e-10 | 1.191e-10 | 1.000000 | PASS |
| thin_thickness_500_small | exact_ref->cpu_f64 | depth | 1.281e-04 | 2.541e-05 | 1.000000 | FAIL |
| thin_thickness_500_small | exact_ref->cpu_f32 | color | 2.075e-03 | 1.329e-04 | 1.000000 | FAIL |
| thin_thickness_500_small | exact_ref->cpu_f32 | alpha_coverage | 4.933e-07 | 1.701e-07 | 1.000000 | PASS |
| thin_thickness_500_small | exact_ref->cpu_f32 | depth | 1.282e-04 | 2.548e-05 | 1.000000 | FAIL |
| thin_thickness_500_small | exact_ref->xpu_f32 | color | 2.075e-03 | 1.330e-04 | 1.000000 | FAIL |
| thin_thickness_500_small | exact_ref->xpu_f32 | alpha_coverage | 6.456e-07 | 1.821e-07 | 1.000000 | PASS |
| thin_thickness_500_small | exact_ref->xpu_f32 | depth | 1.284e-04 | 2.554e-05 | 1.000000 | FAIL |
| thin_thickness_500_grown | exact_ref->cpu_f64 | color | 1.350e-02 | 8.871e-04 | 0.999979 | FAIL |
| thin_thickness_500_grown | exact_ref->cpu_f64 | alpha_coverage | 7.238e-10 | 9.621e-11 | 1.000000 | PASS |
| thin_thickness_500_grown | exact_ref->cpu_f64 | depth | 2.326e-04 | 3.212e-05 | 1.000000 | FAIL |
| thin_thickness_500_grown | exact_ref->cpu_f32 | color | 1.350e-02 | 8.871e-04 | 0.999979 | FAIL |
| thin_thickness_500_grown | exact_ref->cpu_f32 | alpha_coverage | 5.667e-07 | 2.113e-07 | 1.000000 | PASS |
| thin_thickness_500_grown | exact_ref->cpu_f32 | depth | 2.327e-04 | 3.214e-05 | 1.000000 | FAIL |
| thin_thickness_500_grown | exact_ref->xpu_f32 | color | 1.350e-02 | 8.871e-04 | 0.999979 | FAIL |
| thin_thickness_500_grown | exact_ref->xpu_f32 | alpha_coverage | 5.667e-07 | 1.927e-07 | 1.000000 | PASS |
| thin_thickness_500_grown | exact_ref->xpu_f32 | depth | 2.326e-04 | 3.221e-05 | 1.000000 | FAIL |
| thin_thickness_2000_small | exact_ref->cpu_f64 | color | 5.474e-02 | 5.223e-03 | 0.999336 | FAIL |
| thin_thickness_2000_small | exact_ref->cpu_f64 | alpha_coverage | 5.053e-05 | 5.657e-06 | 1.000000 | PASS |
| thin_thickness_2000_small | exact_ref->cpu_f64 | depth | 1.671e-03 | 2.139e-04 | 1.000000 | FAIL |
| thin_thickness_2000_small | exact_ref->cpu_f32 | color | 5.474e-02 | 5.223e-03 | 0.999336 | FAIL |
| thin_thickness_2000_small | exact_ref->cpu_f32 | alpha_coverage | 5.046e-05 | 5.697e-06 | 1.000000 | PASS |
| thin_thickness_2000_small | exact_ref->cpu_f32 | depth | 1.671e-03 | 2.139e-04 | 1.000000 | FAIL |
| thin_thickness_2000_small | exact_ref->xpu_f32 | color | 5.474e-02 | 5.223e-03 | 0.999336 | FAIL |
| thin_thickness_2000_small | exact_ref->xpu_f32 | alpha_coverage | 5.046e-05 | 5.813e-06 | 1.000000 | PASS |
| thin_thickness_2000_small | exact_ref->xpu_f32 | depth | 1.671e-03 | 2.140e-04 | 1.000000 | FAIL |
| thin_thickness_2000_grown | exact_ref->cpu_f64 | color | 6.201e-02 | 4.880e-03 | 0.999485 | FAIL |
| thin_thickness_2000_grown | exact_ref->cpu_f64 | alpha_coverage | 1.305e-04 | 1.683e-05 | 1.000000 | FAIL |
| thin_thickness_2000_grown | exact_ref->cpu_f64 | depth | 1.314e-03 | 1.677e-04 | 1.000000 | FAIL |
| thin_thickness_2000_grown | exact_ref->cpu_f32 | color | 6.201e-02 | 4.880e-03 | 0.999485 | FAIL |
| thin_thickness_2000_grown | exact_ref->cpu_f32 | alpha_coverage | 1.305e-04 | 1.702e-05 | 1.000000 | FAIL |
| thin_thickness_2000_grown | exact_ref->cpu_f32 | depth | 1.314e-03 | 1.678e-04 | 1.000000 | FAIL |
| thin_thickness_2000_grown | exact_ref->xpu_f32 | color | 6.201e-02 | 4.880e-03 | 0.999485 | FAIL |
| thin_thickness_2000_grown | exact_ref->xpu_f32 | alpha_coverage | 1.305e-04 | 1.712e-05 | 1.000000 | FAIL |
| thin_thickness_2000_grown | exact_ref->xpu_f32 | depth | 1.314e-03 | 1.678e-04 | 1.000000 | FAIL |

### Reference quality (is the oracle itself converged?)

| case | comparison | metric | max abs | mean abs | inside 1e-4 | note |
|---|---|---|---|---|---|---|
| medium_100_small | panel_ref_gl12->panel_ref_gl24 | color | 5.976e-09 | 6.824e-10 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| medium_100_small | panel_ref_gl12->panel_ref_gl24 | alpha_coverage | 0.000e+00 | 0.000e+00 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| medium_100_small | panel_ref_gl12->panel_ref_gl24 | depth | 7.239e-10 | 9.702e-11 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| medium_100_small | dense_ode->panel_ref | color | 2.943e-06 | 2.894e-06 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| medium_100_small | dense_ode->panel_ref | alpha_coverage | 3.962e-12 | 3.962e-12 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| medium_100_small | dense_ode->panel_ref | depth | 1.848e-07 | 1.848e-07 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| medium_100_small | dense_ode->panel_ref | color | 1.822e-05 | 1.767e-05 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| medium_100_small | dense_ode->panel_ref | alpha_coverage | 1.627e-11 | 1.627e-11 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| medium_100_small | dense_ode->panel_ref | depth | 5.784e-07 | 5.784e-07 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| medium_100_grown | panel_ref_gl12->panel_ref_gl24 | color | 6.133e-09 | 4.411e-10 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| medium_100_grown | panel_ref_gl12->panel_ref_gl24 | alpha_coverage | 0.000e+00 | 0.000e+00 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| medium_100_grown | panel_ref_gl12->panel_ref_gl24 | depth | 2.660e-10 | 3.945e-11 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| medium_100_grown | dense_ode->panel_ref | color | 4.965e-06 | 4.847e-06 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| medium_100_grown | dense_ode->panel_ref | alpha_coverage | 4.520e-12 | 4.520e-12 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| medium_100_grown | dense_ode->panel_ref | depth | 9.715e-08 | 9.715e-08 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| medium_100_grown | dense_ode->panel_ref | color | 7.299e-06 | 5.340e-06 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| medium_100_grown | dense_ode->panel_ref | alpha_coverage | 9.110e-12 | 9.110e-12 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| medium_100_grown | dense_ode->panel_ref | depth | 1.337e-06 | 1.337e-06 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| medium_2000_small | panel_ref_K512->panel_ref_K256 | color | 3.954e-03 | 2.548e-04 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| medium_2000_small | panel_ref_K512->panel_ref_K256 | alpha_coverage | 6.559e-08 | 4.521e-09 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| medium_2000_small | panel_ref_K512->panel_ref_K256 | depth | 5.029e-04 | 7.148e-05 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| medium_2000_grown | panel_ref_K512->panel_ref_K256 | color | 6.437e-03 | 4.851e-04 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| medium_2000_grown | panel_ref_K512->panel_ref_K256 | alpha_coverage | 3.897e-06 | 2.465e-07 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| medium_2000_grown | panel_ref_K512->panel_ref_K256 | depth | 8.121e-04 | 9.283e-05 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| overlap_heavy_100_small | panel_ref_gl12->panel_ref_gl24 | color | 3.896e-10 | 6.402e-11 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| overlap_heavy_100_small | panel_ref_gl12->panel_ref_gl24 | alpha_coverage | 0.000e+00 | 0.000e+00 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| overlap_heavy_100_small | panel_ref_gl12->panel_ref_gl24 | depth | 1.514e-10 | 2.176e-11 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| overlap_heavy_100_small | dense_ode->panel_ref | color | 2.624e-06 | 2.589e-06 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| overlap_heavy_100_small | dense_ode->panel_ref | alpha_coverage | 3.622e-12 | 3.622e-12 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| overlap_heavy_100_small | dense_ode->panel_ref | depth | 7.560e-08 | 7.560e-08 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| overlap_heavy_100_small | dense_ode->panel_ref | color | 1.730e-06 | 1.702e-06 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| overlap_heavy_100_small | dense_ode->panel_ref | alpha_coverage | 3.088e-11 | 3.088e-11 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| overlap_heavy_100_small | dense_ode->panel_ref | depth | 6.446e-08 | 6.446e-08 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| overlap_heavy_100_grown | panel_ref_gl12->panel_ref_gl24 | color | 1.145e-09 | 1.261e-10 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| overlap_heavy_100_grown | panel_ref_gl12->panel_ref_gl24 | alpha_coverage | 0.000e+00 | 0.000e+00 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| overlap_heavy_100_grown | panel_ref_gl12->panel_ref_gl24 | depth | 1.996e-10 | 2.989e-11 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| overlap_heavy_100_grown | dense_ode->panel_ref | color | 8.171e-06 | 7.941e-06 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| overlap_heavy_100_grown | dense_ode->panel_ref | alpha_coverage | 2.647e-12 | 2.647e-12 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| overlap_heavy_100_grown | dense_ode->panel_ref | depth | 8.844e-08 | 8.844e-08 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| overlap_heavy_100_grown | dense_ode->panel_ref | color | 4.309e-06 | 2.594e-06 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| overlap_heavy_100_grown | dense_ode->panel_ref | alpha_coverage | 3.321e-11 | 3.321e-11 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| overlap_heavy_100_grown | dense_ode->panel_ref | depth | 3.941e-07 | 3.941e-07 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| overlap_heavy_2000_small | panel_ref_K512->panel_ref_K256 | color | 5.382e-03 | 5.672e-04 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| overlap_heavy_2000_small | panel_ref_K512->panel_ref_K256 | alpha_coverage | 3.342e-07 | 4.032e-08 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| overlap_heavy_2000_small | panel_ref_K512->panel_ref_K256 | depth | 4.151e-04 | 6.887e-05 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| overlap_heavy_2000_grown | panel_ref_K512->panel_ref_K256 | color | 5.149e-03 | 5.305e-04 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| overlap_heavy_2000_grown | panel_ref_K512->panel_ref_K256 | alpha_coverage | 3.180e-07 | 2.404e-08 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| overlap_heavy_2000_grown | panel_ref_K512->panel_ref_K256 | depth | 8.185e-04 | 1.133e-04 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| thin_thickness_100_small | panel_ref_gl12->panel_ref_gl24 | color | 5.254e-09 | 3.958e-10 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| thin_thickness_100_small | panel_ref_gl12->panel_ref_gl24 | alpha_coverage | 0.000e+00 | 0.000e+00 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| thin_thickness_100_small | panel_ref_gl12->panel_ref_gl24 | depth | 3.027e-11 | 4.950e-12 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| thin_thickness_100_small | dense_ode->panel_ref | color | 6.730e-08 | 6.701e-08 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| thin_thickness_100_small | dense_ode->panel_ref | alpha_coverage | 0.000e+00 | 0.000e+00 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| thin_thickness_100_small | dense_ode->panel_ref | depth | 7.250e-12 | 7.250e-12 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| thin_thickness_100_small | dense_ode->panel_ref | color | 1.666e-07 | 1.603e-07 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| thin_thickness_100_small | dense_ode->panel_ref | alpha_coverage | 2.122e-13 | 2.122e-13 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| thin_thickness_100_small | dense_ode->panel_ref | depth | 9.415e-10 | 9.415e-10 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| thin_thickness_100_grown | panel_ref_gl12->panel_ref_gl24 | color | 2.373e-10 | 2.287e-11 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| thin_thickness_100_grown | panel_ref_gl12->panel_ref_gl24 | alpha_coverage | 0.000e+00 | 0.000e+00 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| thin_thickness_100_grown | panel_ref_gl12->panel_ref_gl24 | depth | 1.592e-11 | 1.854e-12 | n/a | Gauss-Legendre node-count convergence of the exact reference (residual, not a gate) |
| thin_thickness_100_grown | dense_ode->panel_ref | color | 1.655e-07 | 1.601e-07 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| thin_thickness_100_grown | dense_ode->panel_ref | alpha_coverage | 0.000e+00 | 0.000e+00 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| thin_thickness_100_grown | dense_ode->panel_ref | depth | 1.546e-09 | 1.546e-09 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #0; validates the reference itself at the smallest scale |
| thin_thickness_100_grown | dense_ode->panel_ref | color | 4.926e-08 | 4.861e-08 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| thin_thickness_100_grown | dense_ode->panel_ref | alpha_coverage | 9.215e-15 | 9.215e-15 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| thin_thickness_100_grown | dense_ode->panel_ref | depth | 1.851e-10 | 1.851e-10 | PASS | independent ODE oracle (reference_render_ray, n_samples=65536, k_sigma=8.0) vs the panel reference on reference ray #1; validates the reference itself at the smallest scale |
| thin_thickness_2000_small | panel_ref_K512->panel_ref_K256 | color | 1.401e-01 | 1.029e-02 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| thin_thickness_2000_small | panel_ref_K512->panel_ref_K256 | alpha_coverage | 1.059e-03 | 1.896e-04 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| thin_thickness_2000_small | panel_ref_K512->panel_ref_K256 | depth | 5.931e-03 | 9.440e-04 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| thin_thickness_2000_grown | panel_ref_K512->panel_ref_K256 | color | 1.314e-01 | 9.802e-03 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| thin_thickness_2000_grown | panel_ref_K512->panel_ref_K256 | alpha_coverage | 3.871e-03 | 4.637e-04 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |
| thin_thickness_2000_grown | panel_ref_K512->panel_ref_K256 | depth | 3.260e-03 | 6.422e-04 | n/a | reference truncation residual at this scale: the reference keeps the top-512 primitives per ray (all primitives would not fit); residual measured against top-256. NOT a gate - it bounds the reference's own error. |

## Float32 depth-order tie diagnostic (outlier localisation)

The fast path composites front-to-back in `argsort(mu_t)` order. When two primitives are closer in depth than one float32 ulp, that order is not representable in float32 and `torch.argsort` may resolve the tie differently on CPU and XPU. This probe is triggered only where the CPU-float32 render deviates from the CPU-float64 render by more than the colour atol; it re-derives the per-primitive ray parameters on the worst ray.

| case | worst ray | colour diff cpu_f64 vs cpu_f32 | order mismatches (f64|f32) | order mismatches (f32|XPU f32) | nearest swapped mu_t gap | float32 ulp @ depth 2 | rays over atol |
|---|---|---|---|---|---|---|---|
| overlap_heavy_2000_grown | 626 | 4.730e-03 | 4 | 977 | 1.192e-07 | 2.384e-07 | 1 |

## Failures

### Acceptance failures (1)

| case | row type | pair | metric | max abs | cosine | note |
|---|---|---|---|---|---|---|
| overlap_heavy_2000_grown | parity | cpu_f32->xpu_f32 | color | 4.730e-03 | 1.000000 | cpu_f32 (float32) -> xpu_f32 (float32); acceptance metric; per-call seconds are the candidate's |

### Diagnostic failures (137)

| case | row type | pair | metric | max abs | cosine | note |
|---|---|---|---|---|---|---|
| medium_100_small | gradient | cpu_f64->cpu_f32 | thickness | 5.740e-05 | 0.999878 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| medium_100_small | gradient | cpu_f64->xpu_f32 | thickness | 7.801e-05 | 0.999870 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| medium_100_small | gradient | cpu_f32->xpu_f32 | thickness | 7.308e-05 | 0.999842 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| medium_100_small | reference | exact_ref->cpu_f64 | color | 1.621e-02 | 0.999970 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_100_small | reference | exact_ref->cpu_f64 | depth | 5.000e-03 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_100_small | reference | exact_ref->cpu_f32 | color | 1.621e-02 | 0.999970 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_100_small | reference | exact_ref->cpu_f32 | depth | 4.999e-03 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_100_small | reference | exact_ref->xpu_f32 | color | 1.621e-02 | 0.999970 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_100_small | reference | exact_ref->xpu_f32 | depth | 4.999e-03 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_100_grown | reference | exact_ref->cpu_f64 | color | 1.905e-02 | 0.999908 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_100_grown | reference | exact_ref->cpu_f64 | depth | 1.258e-02 | 0.999999 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_100_grown | reference | exact_ref->cpu_f32 | color | 1.905e-02 | 0.999908 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_100_grown | reference | exact_ref->cpu_f32 | depth | 1.258e-02 | 0.999999 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_100_grown | reference | exact_ref->xpu_f32 | color | 1.905e-02 | 0.999908 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_100_grown | reference | exact_ref->xpu_f32 | depth | 1.258e-02 | 0.999999 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_500_small | reference | exact_ref->cpu_f64 | color | 3.644e-02 | 0.999842 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_500_small | reference | exact_ref->cpu_f64 | depth | 1.132e-02 | 0.999998 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_500_small | reference | exact_ref->cpu_f32 | color | 3.644e-02 | 0.999842 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_500_small | reference | exact_ref->cpu_f32 | depth | 1.132e-02 | 0.999998 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_500_small | reference | exact_ref->xpu_f32 | color | 3.644e-02 | 0.999842 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_500_small | reference | exact_ref->xpu_f32 | depth | 1.132e-02 | 0.999998 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_500_grown | reference | exact_ref->cpu_f64 | color | 3.202e-02 | 0.999680 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_500_grown | reference | exact_ref->cpu_f64 | depth | 2.229e-02 | 0.999994 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_500_grown | reference | exact_ref->cpu_f32 | color | 3.202e-02 | 0.999680 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_500_grown | reference | exact_ref->cpu_f32 | depth | 2.229e-02 | 0.999994 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_500_grown | reference | exact_ref->xpu_f32 | color | 3.202e-02 | 0.999680 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_500_grown | reference | exact_ref->xpu_f32 | depth | 2.229e-02 | 0.999994 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_2000_small | reference | exact_ref->cpu_f64 | color | 3.717e-02 | 0.999819 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_2000_small | reference | exact_ref->cpu_f64 | depth | 1.832e-02 | 0.999994 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_2000_small | reference | exact_ref->cpu_f32 | color | 3.717e-02 | 0.999819 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_2000_small | reference | exact_ref->cpu_f32 | depth | 1.832e-02 | 0.999994 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_2000_small | reference | exact_ref->xpu_f32 | color | 3.717e-02 | 0.999819 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_2000_small | reference | exact_ref->xpu_f32 | depth | 1.832e-02 | 0.999994 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_2000_grown | reference | exact_ref->cpu_f64 | color | 7.016e-03 | 0.999965 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_2000_grown | reference | exact_ref->cpu_f64 | depth | 1.545e-02 | 0.999995 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_2000_grown | reference | exact_ref->cpu_f32 | color | 7.016e-03 | 0.999965 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_2000_grown | reference | exact_ref->cpu_f32 | depth | 1.545e-02 | 0.999995 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_2000_grown | reference | exact_ref->xpu_f32 | color | 7.016e-03 | 0.999965 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| medium_2000_grown | reference | exact_ref->xpu_f32 | depth | 1.545e-02 | 0.999995 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_100_small | gradient | cpu_f64->cpu_f32 | thickness | 7.535e-05 | 0.999881 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| overlap_heavy_100_small | gradient | cpu_f64->xpu_f32 | thickness | 7.922e-05 | 0.999912 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| overlap_heavy_100_small | gradient | cpu_f32->xpu_f32 | thickness | 1.080e-04 | 0.999818 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| overlap_heavy_100_small | reference | exact_ref->cpu_f64 | color | 2.437e-02 | 0.999880 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_100_small | reference | exact_ref->cpu_f64 | depth | 1.149e-02 | 0.999998 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_100_small | reference | exact_ref->cpu_f32 | color | 2.437e-02 | 0.999880 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_100_small | reference | exact_ref->cpu_f32 | depth | 1.149e-02 | 0.999998 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_100_small | reference | exact_ref->xpu_f32 | color | 2.437e-02 | 0.999880 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_100_small | reference | exact_ref->xpu_f32 | depth | 1.149e-02 | 0.999998 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_100_grown | reference | exact_ref->cpu_f64 | color | 2.334e-02 | 0.999697 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_100_grown | reference | exact_ref->cpu_f64 | depth | 1.408e-02 | 0.999998 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_100_grown | reference | exact_ref->cpu_f32 | color | 2.334e-02 | 0.999697 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_100_grown | reference | exact_ref->cpu_f32 | depth | 1.408e-02 | 0.999998 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_100_grown | reference | exact_ref->xpu_f32 | color | 2.334e-02 | 0.999697 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_100_grown | reference | exact_ref->xpu_f32 | depth | 1.408e-02 | 0.999998 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_500_small | gradient | cpu_f64->xpu_f32 | thickness | 4.899e-05 | 0.999911 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| overlap_heavy_500_small | gradient | cpu_f32->xpu_f32 | thickness | 4.935e-05 | 0.999922 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| overlap_heavy_500_small | reference | exact_ref->cpu_f64 | color | 4.725e-02 | 0.999494 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_500_small | reference | exact_ref->cpu_f64 | depth | 3.353e-02 | 0.999984 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_500_small | reference | exact_ref->cpu_f32 | color | 4.725e-02 | 0.999494 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_500_small | reference | exact_ref->cpu_f32 | depth | 3.353e-02 | 0.999984 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_500_small | reference | exact_ref->xpu_f32 | color | 4.725e-02 | 0.999494 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_500_small | reference | exact_ref->xpu_f32 | depth | 3.353e-02 | 0.999984 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_500_grown | reference | exact_ref->cpu_f64 | color | 6.347e-02 | 0.999363 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_500_grown | reference | exact_ref->cpu_f64 | depth | 3.779e-02 | 0.999982 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_500_grown | reference | exact_ref->cpu_f32 | color | 6.347e-02 | 0.999363 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_500_grown | reference | exact_ref->cpu_f32 | depth | 3.779e-02 | 0.999982 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_500_grown | reference | exact_ref->xpu_f32 | color | 6.347e-02 | 0.999363 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_500_grown | reference | exact_ref->xpu_f32 | depth | 3.779e-02 | 0.999982 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_2000_small | reference | exact_ref->cpu_f64 | color | 6.323e-02 | 0.998653 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_2000_small | reference | exact_ref->cpu_f64 | depth | 4.644e-02 | 0.999964 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_2000_small | reference | exact_ref->cpu_f32 | color | 6.323e-02 | 0.998653 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_2000_small | reference | exact_ref->cpu_f32 | depth | 4.644e-02 | 0.999964 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_2000_small | reference | exact_ref->xpu_f32 | color | 6.323e-02 | 0.998653 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_2000_small | reference | exact_ref->xpu_f32 | depth | 4.644e-02 | 0.999964 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_2000_grown | parity | cpu_f64->cpu_f32 | color | 4.730e-03 | 1.000000 | cpu_f64 (float64) -> cpu_f32 (float32); diagnostic metric; per-call seconds are the candidate's |
| overlap_heavy_2000_grown | parity | cpu_f64->cpu_f32 | normal | 3.119e-02 | 1.000000 | cpu_f64 (float64) -> cpu_f32 (float32); diagnostic metric; per-call seconds are the candidate's |
| overlap_heavy_2000_grown | parity | cpu_f32->xpu_f32 | normal | 3.119e-02 | 1.000000 | cpu_f32 (float32) -> xpu_f32 (float32); diagnostic metric; per-call seconds are the candidate's |
| overlap_heavy_2000_grown | reference | exact_ref->cpu_f64 | color | 4.392e-02 | 0.999453 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_2000_grown | reference | exact_ref->cpu_f64 | depth | 5.227e-02 | 0.999962 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_2000_grown | reference | exact_ref->cpu_f32 | color | 4.392e-02 | 0.999453 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_2000_grown | reference | exact_ref->cpu_f32 | depth | 5.227e-02 | 0.999962 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_2000_grown | reference | exact_ref->xpu_f32 | color | 4.392e-02 | 0.999453 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| overlap_heavy_2000_grown | reference | exact_ref->xpu_f32 | depth | 5.227e-02 | 0.999962 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_100_small | gradient | cpu_f64->cpu_f32 | thickness | 1.238e-05 | 0.981985 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_100_small | gradient | cpu_f64->xpu_f32 | thickness | 1.122e-05 | 0.983074 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_100_small | gradient | cpu_f32->xpu_f32 | thickness | 2.360e-05 | 0.937580 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_100_small | reference | exact_ref->cpu_f64 | color | 1.933e-03 | 0.999999 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_100_small | reference | exact_ref->cpu_f32 | color | 1.933e-03 | 0.999999 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_100_small | reference | exact_ref->xpu_f32 | color | 1.933e-03 | 0.999999 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_100_grown | gradient | cpu_f64->cpu_f32 | thickness | 2.879e-06 | 0.998458 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_100_grown | gradient | cpu_f64->xpu_f32 | thickness | 8.720e-06 | 0.992025 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_100_grown | gradient | cpu_f32->xpu_f32 | thickness | 5.841e-06 | 0.993805 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_100_grown | reference | exact_ref->cpu_f64 | color | 2.343e-03 | 0.999998 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_100_grown | reference | exact_ref->cpu_f64 | depth | 3.083e-04 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_100_grown | reference | exact_ref->cpu_f32 | color | 2.344e-03 | 0.999998 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_100_grown | reference | exact_ref->cpu_f32 | depth | 3.085e-04 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_100_grown | reference | exact_ref->xpu_f32 | color | 2.343e-03 | 0.999998 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_100_grown | reference | exact_ref->xpu_f32 | depth | 3.080e-04 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_500_small | gradient | cpu_f64->cpu_f32 | thickness | 5.457e-06 | 0.988116 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_500_small | gradient | cpu_f64->xpu_f32 | thickness | 4.854e-06 | 0.986386 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_500_small | gradient | cpu_f32->xpu_f32 | thickness | 6.780e-06 | 0.985275 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_500_small | reference | exact_ref->cpu_f64 | color | 2.075e-03 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_500_small | reference | exact_ref->cpu_f64 | depth | 1.281e-04 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_500_small | reference | exact_ref->cpu_f32 | color | 2.075e-03 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_500_small | reference | exact_ref->cpu_f32 | depth | 1.282e-04 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_500_small | reference | exact_ref->xpu_f32 | color | 2.075e-03 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_500_small | reference | exact_ref->xpu_f32 | depth | 1.284e-04 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_500_grown | gradient | cpu_f64->cpu_f32 | thickness | 2.953e-06 | 0.998341 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_500_grown | gradient | cpu_f64->xpu_f32 | thickness | 4.113e-06 | 0.996569 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_500_grown | gradient | cpu_f32->xpu_f32 | thickness | 4.195e-06 | 0.994362 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_500_grown | reference | exact_ref->cpu_f64 | color | 1.350e-02 | 0.999979 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_500_grown | reference | exact_ref->cpu_f64 | depth | 2.326e-04 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_500_grown | reference | exact_ref->cpu_f32 | color | 1.350e-02 | 0.999979 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_500_grown | reference | exact_ref->cpu_f32 | depth | 2.327e-04 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_500_grown | reference | exact_ref->xpu_f32 | color | 1.350e-02 | 0.999979 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_500_grown | reference | exact_ref->xpu_f32 | depth | 2.326e-04 | 1.000000 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |
| thin_thickness_2000_small | gradient | cpu_f64->cpu_f32 | thickness | 3.047e-06 | 0.997376 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_2000_small | gradient | cpu_f64->xpu_f32 | thickness | 3.111e-06 | 0.995614 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_2000_small | gradient | cpu_f32->xpu_f32 | thickness | 5.379e-06 | 0.992961 | diagnostic: d(loss)/dthickness; the acceptance metric is the flattened 9-parameter cosine |
| thin_thickness_2000_small | reference | exact_ref->cpu_f64 | color | 5.474e-02 | 0.999336 | renderer-vs-scheme bias on the 16-ray coverage-ranked reference subset; not an acceptance row (the fast path is an approximation of the panel scheme) |

_... 17 more diagnostic rows are in renderer_smoke.csv_

## Fallbacks and no-silent-fallback evidence

- recorded fallbacks: 0 (0 with a non-CPU request)
- every XPU render was checked at tensor level: `out.color.device.type == 'xpu'` (the adapter refuses and logs a fallback otherwise)

## Environment / reproducibility

- command: `exp45_xpu_renderer_smoke.py --config configs/exp45.yaml`
- config: `configs/exp45.yaml`; generated_at 2026-12-08T22:15:21; elapsed 147.0 s
- python 3.12.13; Windows-11-10.0.26200-SP0; numpy 2.5.5; pandas 3.1.2; git None
- device properties: `{"architecture": 13115590656, "device_id": 22177, "driver_version": "1.15.37858", "gpu_eu_count": 448, "gpu_subslice_count": 56, "has_atomic64": true, "has_bfloat16_conversions": false, "has_fp16": true, "has_fp64": false, "has_subgroup_2d_block_io": false, "has_subgroup_matrix_multiply_accumulate": false, "has_subgroup_matrix_multiply_accumulate_tensor_float32": false, "is_integrated_gpu": false, "last_level_cache_size": 16777216, "local_mem_size": 65536, "max_compute_units": 448, "max_num_sub_groups": 128, "max_work_group_size": 1024, "memory_bus_width": 64, "memory_clock_rate": 0, "name": "Intel(R) Arc(TM) A750 Graphics", "platform_name": "Intel(R) oneAPI Unified Runtime over Level-Zero", "sub_group_sizes": [8, 16, 32], "total_memory": 8321540096, "type": "gpu", "uuid": "8680a156-0800-0000-0800-000000000000", "vendor": "Intel(R) Corporation", "version": "12.55.8"}`
- memo: torch.compile on XPU fails in this environment (InductorError: Failed to find C++ compiler; no MSVC toolchain). No compiled path is used anywhere in this experiment.
