# Phase 44 - CPU/XPU operator parity (Intel Arc A750)

- **Device**: Intel(R) Arc(TM) A750 Graphics (xpu:0), 8 GiB
- **Driver**: Level-Zero 1.15.37858; OS Windows-11-10.0.26200-SP0
- **Torch**: 2.15.0+xpu (torch.xpu attached: True)
- **Dtypes**: cpu_f64 = torch.float64 on CPU (oracle), cpu_f32 = torch.float32 on CPU, xpu_f32 = torch.float32 on XPU. float64 on XPU: supported=False (has_fp64=False); RuntimeError: Required aspect fp64 is not supported on the device
- **Views**: 1ray_1prim (1 rays / 1 prims); 256rays_100prims (256 rays / 100 prims); 1024rays_500prims (1024 rays / 500 prims); overlap_heavy (256 rays / 96 prims); thin_thickness (256 rays / 24 prims)
- **Pairs**: port = cpu_f32->xpu_f32 (same precision, different backend = the port criterion); target = cpu_f64->xpu_f32 (the manual's absolute target); precision_baseline = cpu_f64->cpu_f32 (float32 rounding only, no XPU involved)
- **Renderer**: mode=exact, gl_nodes=6, max_active=32, panel_scheme=fixed_sigma, k_sigma=6.0/6.0, ray_chunk=128, tail_correction=none
- **Tolerances**: declared in configs/exp44.yaml before the first run, never edited afterwards; `abs` = the manual's 1e-4 targets on O(1) outputs (rtol=0, bound is exactly atol), `rel` = relative L2 <= 1e-3 on the large-magnitude intermediates: alpha(mode=abs, atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999); color(mode=abs, atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999); default(mode=abs, atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999); depth(mode=abs, atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999); gradient(mode=abs, atol=1.0e-03, rel_l2<=1.0e-02, cos>=0.999); loss(mode=abs, atol=1.0e-05, rel_l2<=1.0e-03, cos>=0.999); normal(mode=abs, atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999); relative_intermediate(mode=rel, atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999); transmittance(mode=abs, atol=1.0e-04, rel_l2<=1.0e-03, cos>=0.999)
- **Chunk sweep**: ray_chunk [32, 128, 512] vs default 128 on XPU; 2 identical XPU calls
- **Totals**: operator forward rows 570, operator backward rows 135, rows outside tolerance 75 of 800, worst gradient cosine 0.440823
- **Headline**: XPU float32 tracks CPU float32 (the port criterion, same precision, different backend): over the rows judged by an absolute bound (rendered outputs and gradients) the worst error is 1.44e-02 (`backward_gradients`), over the scale-carrying intermediates judged by relative L2 the worst is 1.92e-03 (`continuous_density`), and the lowest cosine is 0.670435; 6/11 operator groups are inside their declared criterion on the port pair, the exceptions being `continuous_density`, `alpha`, `color`, `normal`, `backward_gradients`. The residual float64->float32 gap is *precision*, not the port: on the precision baseline (cpu_f64->cpu_f32, no XPU involved) the worst absolute error is 1.27e-02 (`backward_gradients`), the worst relative L2 2.28e-03 (`continuous_density`) and the lowest cosine 0.440823, with 6/11 groups passing; the same groups fail (`continuous_density`, `alpha`, `color`, `normal`, `backward_gradients`), i.e. they are float32 precision limits, not porting defects.

## Verdict
- rows: 705 (forward 570, backward 135)
- failed rows: 74
- shape mismatches: 0
- rows with NaN/Inf: 0

## Forward parity (worst row per operator)

| operator | scene | view | pair | max abs | mean abs | rel L2 | cosine | NaN/Inf | verdict |
|---|---|---|---|---|---|---|---|---|---|
| alpha | 1024rays_500prims | 1024rays_500prims | cpu_f64->xpu_f32 | 9.844e-04 | 1.236e-06 | 2.137e-04 | 1.000000 | 0 | FAIL |
| color | 256rays_100prims | 256rays_100prims | cpu_f64->xpu_f32 | 2.588e-04 | 8.608e-06 | 1.104e-04 | 1.000000 | 0 | FAIL |
| continuous_density | 256rays_100prims | 256rays_100prims | cpu_f64->xpu_f32 | 7.036e+00 | 1.340e-03 | 2.292e-03 | 0.999997 | 0 | FAIL |
| depth_moment | 1024rays_500prims | 1024rays_500prims | cpu_f64->cpu_f32 | 6.439e-05 | 4.231e-06 | 4.284e-06 | 1.000000 | 0 | PASS |
| local_coordinates | 256rays_100prims | 256rays_100prims | cpu_f64->cpu_f32 | 9.049e-07 | 1.329e-07 | 9.996e-07 | 1.000000 | 0 | PASS |
| loss | 256rays_100prims | 256rays_100prims | cpu_f32->xpu_f32 | 2.384e-06 | 2.384e-06 | 8.626e-06 | 1.000000 | 0 | PASS |
| normal | overlap_heavy | overlap_heavy | cpu_f64->cpu_f32 | 1.205e-04 | 5.669e-06 | 2.853e-05 | 1.000000 | 0 | FAIL |
| optical_depth | 1024rays_500prims | 1024rays_500prims | cpu_f64->xpu_f32 | 5.614e-06 | 3.487e-09 | 9.130e-07 | 1.000000 | 0 | PASS |
| panel6_quadrature | overlap_heavy | overlap_heavy | cpu_f64->cpu_f32 | 8.107e+00 | 3.274e-03 | 8.805e-04 | 1.000000 | 0 | PASS |
| ray_parameters | 1024rays_500prims | 1024rays_500prims | cpu_f64->cpu_f32 | 1.897e-02 | 6.607e-06 | 1.527e-06 | 1.000000 | 0 | PASS |

## Backward (gradient) parity (worst row per operator)

| operator | view | pair | max abs | rel L2 | cosine | verdict |
|---|---|---|---|---|---|---|
| backward_gradients | overlap_heavy | cpu_f32->xpu_f32 | 1.436e-02 | 3.587e-01 | 0.933636 | FAIL |

## Failures

- `forward:continuous_density` (256rays_100prims, cpu_f64->cpu_f32): max abs 3.910e+00, rel L2 2.206e-03, cos 0.999998
- `forward:continuous_density` (256rays_100prims, cpu_f64->xpu_f32): max abs 7.036e+00, rel L2 2.292e-03, cos 0.999997
- `forward:continuous_density` (256rays_100prims, cpu_f32->xpu_f32): max abs 4.451e+00, rel L2 1.695e-03, cos 0.999999
- `forward:alpha` (256rays_100prims, cpu_f64->cpu_f32): max abs 3.996e-04, rel L2 3.152e-04, cos 1.000000
- `forward:alpha` (256rays_100prims, cpu_f64->xpu_f32): max abs 3.996e-04, rel L2 2.443e-04, cos 1.000000
- `forward:alpha` (256rays_100prims, cpu_f32->xpu_f32): max abs 3.180e-04, rel L2 1.950e-04, cos 1.000000
- `forward:color` (256rays_100prims, cpu_f64->cpu_f32): max abs 1.844e-04, rel L2 9.958e-05, cos 1.000000
- `forward:color` (256rays_100prims, cpu_f64->xpu_f32): max abs 2.588e-04, rel L2 1.104e-04, cos 1.000000
- `forward:color` (256rays_100prims, cpu_f32->xpu_f32): max abs 2.282e-04, rel L2 8.423e-05, cos 1.000000
- `forward:normal` (256rays_100prims, cpu_f64->xpu_f32): max abs 1.123e-04, rel L2 2.327e-05, cos 1.000000
- `forward:normal` (256rays_100prims, cpu_f32->xpu_f32): max abs 1.173e-04, rel L2 1.919e-05, cos 1.000000
- `backward:backward_gradients` (256rays_100prims, cpu_f64->cpu_f32): max abs 1.508e-03, rel L2 2.504e-02, cos 0.999687
- `backward:backward_gradients` (256rays_100prims, cpu_f64->cpu_f32): max abs 1.095e-04, rel L2 3.856e-02, cos 0.999260
- `backward:backward_gradients` (256rays_100prims, cpu_f64->cpu_f32): max abs 2.138e-04, rel L2 3.006e-02, cos 0.999549
- `backward:backward_gradients` (256rays_100prims, cpu_f64->cpu_f32): max abs 7.298e-05, rel L2 1.164e-02, cos 0.999932
- `backward:backward_gradients` (256rays_100prims, cpu_f64->cpu_f32): max abs 8.318e-03, rel L2 1.177e+00, cos 0.440823
- `backward:backward_gradients` (256rays_100prims, cpu_f64->xpu_f32): max abs 1.481e-03, rel L2 2.553e-02, cos 0.999675
- `backward:backward_gradients` (256rays_100prims, cpu_f64->xpu_f32): max abs 1.095e-04, rel L2 4.059e-02, cos 0.999178
- `backward:backward_gradients` (256rays_100prims, cpu_f64->xpu_f32): max abs 2.138e-04, rel L2 3.005e-02, cos 0.999550
- `backward:backward_gradients` (256rays_100prims, cpu_f64->xpu_f32): max abs 7.289e-05, rel L2 1.162e-02, cos 0.999933
- `backward:backward_gradients` (256rays_100prims, cpu_f64->xpu_f32): max abs 4.814e-03, rel L2 9.022e-01, cos 0.756579
- `backward:backward_gradients` (256rays_100prims, cpu_f32->xpu_f32): max abs 9.394e-03, rel L2 8.812e-01, cos 0.670435
- `forward:continuous_density` (1024rays_500prims, cpu_f64->cpu_f32): max abs 6.737e+00, rel L2 2.261e-03, cos 0.999997
- `forward:continuous_density` (1024rays_500prims, cpu_f64->xpu_f32): max abs 6.733e+00, rel L2 2.201e-03, cos 0.999998
- `forward:continuous_density` (1024rays_500prims, cpu_f32->xpu_f32): max abs 6.891e+00, rel L2 1.539e-03, cos 0.999999
- `forward:alpha` (1024rays_500prims, cpu_f64->cpu_f32): max abs 8.977e-04, rel L2 1.982e-04, cos 1.000000
- `forward:alpha` (1024rays_500prims, cpu_f64->xpu_f32): max abs 9.844e-04, rel L2 2.137e-04, cos 1.000000
- `forward:alpha` (1024rays_500prims, cpu_f32->xpu_f32): max abs 6.031e-04, rel L2 1.164e-04, cos 1.000000
- `forward:color` (1024rays_500prims, cpu_f64->cpu_f32): max abs 1.970e-04, rel L2 6.127e-05, cos 1.000000
- `forward:color` (1024rays_500prims, cpu_f64->xpu_f32): max abs 1.969e-04, rel L2 6.094e-05, cos 1.000000
- `forward:color` (1024rays_500prims, cpu_f32->xpu_f32): max abs 1.749e-04, rel L2 3.605e-05, cos 1.000000
- `backward:backward_gradients` (1024rays_500prims, cpu_f64->cpu_f32): max abs 3.517e-04, rel L2 1.210e-02, cos 0.999927
- `backward:backward_gradients` (1024rays_500prims, cpu_f64->cpu_f32): max abs 2.720e-05, rel L2 1.934e-02, cos 0.999815
- `backward:backward_gradients` (1024rays_500prims, cpu_f64->cpu_f32): max abs 3.882e-03, rel L2 2.948e-01, cos 0.960557
- `backward:backward_gradients` (1024rays_500prims, cpu_f64->xpu_f32): max abs 3.532e-04, rel L2 1.235e-02, cos 0.999924
- `backward:backward_gradients` (1024rays_500prims, cpu_f64->xpu_f32): max abs 2.722e-05, rel L2 1.983e-02, cos 0.999805
- `backward:backward_gradients` (1024rays_500prims, cpu_f64->xpu_f32): max abs 4.030e-03, rel L2 3.291e-01, cos 0.952124
- `backward:backward_gradients` (1024rays_500prims, cpu_f32->xpu_f32): max abs 2.877e-05, rel L2 1.729e-02, cos 0.999851
- `backward:backward_gradients` (1024rays_500prims, cpu_f32->xpu_f32): max abs 2.208e-03, rel L2 1.282e-01, cos 0.992016
- `forward:continuous_density` (overlap_heavy, cpu_f64->cpu_f32): max abs 3.892e+00, rel L2 2.283e-03, cos 0.999997
- `forward:continuous_density` (overlap_heavy, cpu_f64->xpu_f32): max abs 3.856e+00, rel L2 2.284e-03, cos 0.999997
- `forward:continuous_density` (overlap_heavy, cpu_f32->xpu_f32): max abs 4.478e+00, rel L2 1.924e-03, cos 0.999998
- `forward:alpha` (overlap_heavy, cpu_f64->cpu_f32): max abs 5.325e-04, rel L2 3.944e-04, cos 1.000000
- `forward:alpha` (overlap_heavy, cpu_f64->xpu_f32): max abs 6.945e-04, rel L2 4.532e-04, cos 1.000000
- `forward:alpha` (overlap_heavy, cpu_f32->xpu_f32): max abs 4.981e-04, rel L2 2.687e-04, cos 1.000000
- `forward:color` (overlap_heavy, cpu_f64->cpu_f32): max abs 1.979e-04, rel L2 9.423e-05, cos 1.000000
- `forward:color` (overlap_heavy, cpu_f64->xpu_f32): max abs 2.436e-04, rel L2 9.747e-05, cos 1.000000
- `forward:color` (overlap_heavy, cpu_f32->xpu_f32): max abs 2.198e-04, rel L2 7.669e-05, cos 1.000000
- `forward:normal` (overlap_heavy, cpu_f64->cpu_f32): max abs 1.205e-04, rel L2 2.853e-05, cos 1.000000
- `forward:normal` (overlap_heavy, cpu_f64->xpu_f32): max abs 1.200e-04, rel L2 2.949e-05, cos 1.000000
- `backward:backward_gradients` (overlap_heavy, cpu_f64->cpu_f32): max abs 2.188e-03, rel L2 3.710e-02, cos 0.999312
- `backward:backward_gradients` (overlap_heavy, cpu_f64->cpu_f32): max abs 5.042e-04, rel L2 9.582e-02, cos 0.995495
- `backward:backward_gradients` (overlap_heavy, cpu_f64->cpu_f32): max abs 1.272e-02, rel L2 4.619e-01, cos 0.908242
- `backward:backward_gradients` (overlap_heavy, cpu_f64->xpu_f32): max abs 1.210e-03, rel L2 2.327e-02, cos 0.999729
- `backward:backward_gradients` (overlap_heavy, cpu_f64->xpu_f32): max abs 1.436e-04, rel L2 4.437e-02, cos 0.999027
- `backward:backward_gradients` (overlap_heavy, cpu_f64->xpu_f32): max abs 7.818e-03, rel L2 3.401e-01, cos 0.942855
- `backward:backward_gradients` (overlap_heavy, cpu_f32->xpu_f32): max abs 2.297e-03, rel L2 3.658e-02, cos 0.999333
- `backward:backward_gradients` (overlap_heavy, cpu_f32->xpu_f32): max abs 4.433e-04, rel L2 8.912e-02, cos 0.996022
- `backward:backward_gradients` (overlap_heavy, cpu_f32->xpu_f32): max abs 1.436e-02, rel L2 3.587e-01, cos 0.933636
- `forward:continuous_density` (thin_thickness, cpu_f64->cpu_f32): max abs 1.908e+00, rel L2 1.426e-03, cos 0.999999
- `forward:continuous_density` (thin_thickness, cpu_f64->xpu_f32): max abs 1.910e+00, rel L2 1.271e-03, cos 0.999999
- `forward:alpha` (thin_thickness, cpu_f64->cpu_f32): max abs 3.739e-04, rel L2 3.827e-04, cos 1.000000
- `forward:alpha` (thin_thickness, cpu_f64->xpu_f32): max abs 5.608e-04, rel L2 4.618e-04, cos 1.000000
- `forward:alpha` (thin_thickness, cpu_f32->xpu_f32): max abs 4.276e-04, rel L2 2.505e-04, cos 1.000000
- `forward:color` (thin_thickness, cpu_f64->cpu_f32): max abs 2.478e-04, rel L2 1.100e-04, cos 1.000000
- `forward:color` (thin_thickness, cpu_f32->xpu_f32): max abs 1.490e-04, rel L2 6.574e-05, cos 1.000000
- `backward:backward_gradients` (thin_thickness, cpu_f64->cpu_f32): max abs 2.584e-05, rel L2 1.102e-02, cos 0.999943
- `backward:backward_gradients` (thin_thickness, cpu_f64->cpu_f32): max abs 5.511e-03, rel L2 1.779e-01, cos 0.988089
- `backward:backward_gradients` (thin_thickness, cpu_f64->xpu_f32): max abs 5.461e-04, rel L2 1.395e-02, cos 0.999904
- `backward:backward_gradients` (thin_thickness, cpu_f64->xpu_f32): max abs 1.086e-04, rel L2 2.732e-02, cos 0.999642
- `backward:backward_gradients` (thin_thickness, cpu_f64->xpu_f32): max abs 3.126e-03, rel L2 1.470e-01, cos 0.993331
- `backward:backward_gradients` (thin_thickness, cpu_f32->xpu_f32): max abs 7.010e-04, rel L2 1.699e-02, cos 0.999860
- `backward:backward_gradients` (thin_thickness, cpu_f32->xpu_f32): max abs 1.345e-04, rel L2 3.193e-02, cos 0.999526
- `backward:backward_gradients` (thin_thickness, cpu_f32->xpu_f32): max abs 7.809e-03, rel L2 2.946e-01, cos 0.981725

## Headline: port fidelity vs precision baseline

`port` = XPU float32 vs CPU float32 (the port criterion: same precision, different backend).  `target` = CPU float64 vs XPU float32 (the manual's absolute target).  `baseline` = CPU float64 vs CPU float32 (float32 rounding alone, no XPU involved).  Errors are the worst field/row per operator; PASS/FAIL uses the refined criterion (abs for O(1) outputs, rel L2 for the large-magnitude intermediates).

| operator | criterion | port_max_abs | port_rel_l2 | port_cos | port_n_failed | port_pass | target_max_abs | target_rel_l2 | target_pass | baseline_max_abs | baseline_rel_l2 | baseline_cos | baseline_pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| local_coordinates | abs | 7.525e-07 | 1.949e-05 | 1.000e+00 | 0 | PASS | 8.705e-07 | 3.233e-05 | PASS | 9.049e-07 | 3.368e-05 | 1.000e+00 | PASS |
| continuous_density | rel | 6.891e+00 | 1.924e-03 | 1.000e+00 | 3 | FAIL | 7.036e+00 | 2.292e-03 | FAIL | 6.737e+00 | 2.283e-03 | 1.000e+00 | FAIL |
| ray_parameters | rel | 1.392e-02 | 1.133e-06 | 1.000e+00 | 0 | PASS | 1.897e-02 | 1.737e-06 | PASS | 1.897e-02 | 1.542e-06 | 1.000e+00 | PASS |
| optical_depth | abs | 3.636e-06 | 7.135e-07 | 1.000e+00 | 0 | PASS | 5.614e-06 | 1.046e-06 | PASS | 5.554e-06 | 9.724e-07 | 1.000e+00 | PASS |
| panel6_quadrature | rel | 5.745e+00 | 5.861e-04 | 1.000e+00 | 0 | PASS | 8.107e+00 | 8.140e-04 | PASS | 8.107e+00 | 8.805e-04 | 1.000e+00 | PASS |
| alpha | abs | 6.031e-04 | 2.687e-04 | 1.000e+00 | 4 | FAIL | 9.844e-04 | 4.618e-04 | FAIL | 8.977e-04 | 3.944e-04 | 1.000e+00 | FAIL |
| color | abs | 2.282e-04 | 8.423e-05 | 1.000e+00 | 4 | FAIL | 2.588e-04 | 1.104e-04 | FAIL | 2.478e-04 | 1.100e-04 | 1.000e+00 | FAIL |
| depth_moment | abs | 3.660e-05 | 2.055e-06 | 1.000e+00 | 0 | PASS | 6.421e-05 | 4.282e-06 | PASS | 6.439e-05 | 4.284e-06 | 1.000e+00 | PASS |
| normal | abs | 1.173e-04 | 1.919e-05 | 1.000e+00 | 1 | FAIL | 1.200e-04 | 2.949e-05 | FAIL | 1.205e-04 | 2.853e-05 | 1.000e+00 | FAIL |
| loss | abs | 2.384e-06 | 3.393e-05 | 1.000e+00 | 0 | PASS | 1.715e-06 | 1.880e-05 | PASS | 1.816e-06 | 2.624e-05 | 1.000e+00 | PASS |
| backward_gradients | abs | 1.436e-02 | 8.812e-01 | 6.704e-01 | 9 | FAIL | 7.818e-03 | 9.022e-01 | FAIL | 1.272e-02 | 1.177e+00 | 4.408e-01 | FAIL |

**Verdict.** XPU float32 tracks CPU float32 (the port criterion, same precision, different backend): over the rows judged by an absolute bound (rendered outputs and gradients) the worst error is 1.44e-02 (`backward_gradients`), over the scale-carrying intermediates judged by relative L2 the worst is 1.92e-03 (`continuous_density`), and the lowest cosine is 0.670435; 6/11 operator groups are inside their declared criterion on the port pair, the exceptions being `continuous_density`, `alpha`, `color`, `normal`, `backward_gradients`. The residual float64->float32 gap is *precision*, not the port: on the precision baseline (cpu_f64->cpu_f32, no XPU involved) the worst absolute error is 1.27e-02 (`backward_gradients`), the worst relative L2 2.28e-03 (`continuous_density`) and the lowest cosine 0.440823, with 6/11 groups passing; the same groups fail (`continuous_density`, `alpha`, `color`, `normal`, `backward_gradients`), i.e. they are float32 precision limits, not porting defects.

## Operator x view matrix (worst field and pair per cell)

One row per (operator, view): the worst row over all fields and the three pairs. `all_passed` is the AND over every field and pair in that cell.

| operator | view | worst_field | worst_pair | max_abs | mean_abs | rel_l2 | cosine | nan_or_inf | all_passed |
|---|---|---|---|---|---|---|---|---|---|
| alpha | 1024rays_500prims | alpha.alpha_panel | cpu_f64->xpu_f32 | 9.844e-04 | 1.236e-06 | 2.137e-04 | 1.000e+00 | 0 | FAIL |
| alpha | 1ray_1prim | alpha.alpha_coverage | cpu_f32->xpu_f32 | 5.960e-08 | 5.960e-08 | 1.122e-07 | 1.000e+00 | 0 | PASS |
| alpha | 256rays_100prims | alpha.alpha_panel | cpu_f64->xpu_f32 | 3.996e-04 | 3.517e-07 | 2.443e-04 | 1.000e+00 | 0 | FAIL |
| alpha | overlap_heavy | alpha.alpha_panel | cpu_f64->xpu_f32 | 6.945e-04 | 6.166e-07 | 4.532e-04 | 1.000e+00 | 0 | FAIL |
| alpha | thin_thickness | alpha.alpha_panel | cpu_f64->xpu_f32 | 5.608e-04 | 4.979e-07 | 4.618e-04 | 1.000e+00 | 0 | FAIL |
| color | 1024rays_500prims | color.color | cpu_f64->cpu_f32 | 1.970e-04 | 8.768e-06 | 6.127e-05 | 1.000e+00 | 0 | FAIL |
| color | 1ray_1prim | color.color | cpu_f64->xpu_f32 | 4.931e-07 | 2.343e-07 | 1.001e-06 | 1.000e+00 | 0 | PASS |
| color | 256rays_100prims | color.color | cpu_f64->xpu_f32 | 2.588e-04 | 8.608e-06 | 1.104e-04 | 1.000e+00 | 0 | FAIL |
| color | overlap_heavy | color.color | cpu_f64->xpu_f32 | 2.436e-04 | 9.145e-06 | 9.747e-05 | 1.000e+00 | 0 | FAIL |
| color | thin_thickness | color.color | cpu_f64->cpu_f32 | 2.478e-04 | 1.980e-06 | 1.100e-04 | 1.000e+00 | 0 | FAIL |
| continuous_density | 1024rays_500prims | continuous_density.rho_nodes | cpu_f32->xpu_f32 | 6.891e+00 | 4.202e-04 | 1.539e-03 | 1.000e+00 | 0 | FAIL |
| continuous_density | 1ray_1prim | continuous_density.rho_nodes | cpu_f64->cpu_f32 | 2.423e-05 | 4.247e-06 | 3.164e-06 | 1.000e+00 | 0 | PASS |
| continuous_density | 256rays_100prims | continuous_density.rho_nodes | cpu_f64->xpu_f32 | 7.036e+00 | 1.340e-03 | 2.292e-03 | 1.000e+00 | 0 | FAIL |
| continuous_density | overlap_heavy | continuous_density.rho_nodes | cpu_f32->xpu_f32 | 4.478e+00 | 7.661e-04 | 1.924e-03 | 1.000e+00 | 0 | FAIL |
| continuous_density | thin_thickness | continuous_density.rho_nodes | cpu_f64->xpu_f32 | 1.910e+00 | 7.359e-04 | 1.271e-03 | 1.000e+00 | 0 | FAIL |
| depth_moment | 1024rays_500prims | depth_moment.depth_emission | cpu_f64->cpu_f32 | 6.439e-05 | 4.231e-06 | 4.284e-06 | 1.000e+00 | 0 | PASS |
| depth_moment | 1ray_1prim | depth_moment.depth_center | cpu_f64->cpu_f32 | 6.891e-08 | 6.891e-08 | 6.897e-08 | 1.000e+00 | 0 | PASS |
| depth_moment | 256rays_100prims | depth_moment.depth_center | cpu_f64->cpu_f32 | 5.437e-05 | 2.453e-06 | 3.479e-06 | 1.000e+00 | 0 | PASS |
| depth_moment | overlap_heavy | depth_moment.depth_center | cpu_f32->xpu_f32 | 3.481e-05 | 4.950e-07 | 1.356e-06 | 1.000e+00 | 0 | PASS |
| depth_moment | thin_thickness | depth_moment.depth_center | cpu_f64->xpu_f32 | 2.446e-05 | 6.489e-07 | 2.093e-06 | 1.000e+00 | 0 | PASS |
| local_coordinates | 1024rays_500prims | local_coordinates.s | cpu_f64->cpu_f32 | 8.958e-07 | 1.290e-07 | 1.009e-06 | 1.000e+00 | 0 | PASS |
| local_coordinates | 1ray_1prim | local_coordinates.s | cpu_f64->cpu_f32 | 1.240e-07 | 6.196e-08 | 9.078e-07 | 1.000e+00 | 0 | PASS |
| local_coordinates | 256rays_100prims | local_coordinates.s | cpu_f64->cpu_f32 | 9.049e-07 | 1.329e-07 | 9.996e-07 | 1.000e+00 | 0 | PASS |
| local_coordinates | overlap_heavy | local_coordinates.s | cpu_f64->cpu_f32 | 7.301e-07 | 1.271e-07 | 8.683e-07 | 1.000e+00 | 0 | PASS |
| local_coordinates | thin_thickness | local_coordinates.s | cpu_f64->xpu_f32 | 7.562e-07 | 1.300e-07 | 3.233e-05 | 1.000e+00 | 0 | PASS |
| loss | 1024rays_500prims | loss.color_term | cpu_f64->xpu_f32 | 1.715e-06 | 1.715e-06 | 1.880e-05 | 1.000e+00 | 0 | PASS |
| loss | 1ray_1prim | loss.loss | cpu_f64->xpu_f32 | 5.987e-08 | 5.987e-08 | 1.390e-06 | 1.000e+00 | 0 | PASS |
| loss | 256rays_100prims | loss.loss | cpu_f32->xpu_f32 | 2.384e-06 | 2.384e-06 | 8.626e-06 | 1.000e+00 | 0 | PASS |
| loss | overlap_heavy | loss.color_term | cpu_f64->cpu_f32 | 1.282e-06 | 1.282e-06 | 1.691e-05 | 1.000e+00 | 0 | PASS |
| loss | thin_thickness | loss.color_term | cpu_f64->cpu_f32 | 8.268e-07 | 8.268e-07 | 1.308e-05 | 1.000e+00 | 0 | PASS |
| normal | 1024rays_500prims | normal.normal | cpu_f64->xpu_f32 | 9.136e-05 | 4.399e-06 | 1.703e-05 | 1.000e+00 | 0 | PASS |
| normal | 1ray_1prim | normal.normal | cpu_f32->xpu_f32 | 1.192e-07 | 4.160e-08 | 1.193e-07 | 1.000e+00 | 0 | PASS |
| normal | 256rays_100prims | normal.normal | cpu_f32->xpu_f32 | 1.173e-04 | 1.838e-06 | 1.919e-05 | 1.000e+00 | 0 | FAIL |
| normal | overlap_heavy | normal.normal | cpu_f64->cpu_f32 | 1.205e-04 | 5.669e-06 | 2.853e-05 | 1.000e+00 | 0 | FAIL |
| normal | thin_thickness | normal.normal | cpu_f64->cpu_f32 | 3.990e-05 | 1.006e-06 | 1.090e-05 | 1.000e+00 | 0 | PASS |
| optical_depth | 1024rays_500prims | optical_depth.dtau_interval | cpu_f64->xpu_f32 | 5.614e-06 | 3.487e-09 | 9.130e-07 | 1.000e+00 | 0 | PASS |
| optical_depth | 1ray_1prim | optical_depth.dtau_interval | cpu_f32->xpu_f32 | 1.192e-07 | 1.192e-07 | 1.573e-07 | 1.000e+00 | 0 | PASS |
| optical_depth | 256rays_100prims | optical_depth.dtau_interval | cpu_f32->xpu_f32 | 2.682e-06 | 2.402e-09 | 7.135e-07 | 1.000e+00 | 0 | PASS |
| optical_depth | overlap_heavy | optical_depth.dtau_interval | cpu_f64->xpu_f32 | 4.261e-06 | 3.671e-09 | 1.046e-06 | 1.000e+00 | 0 | PASS |
| optical_depth | thin_thickness | optical_depth.dtau_interval | cpu_f64->cpu_f32 | 9.787e-07 | 2.643e-09 | 4.713e-07 | 1.000e+00 | 0 | PASS |
| panel6_quadrature | 1024rays_500prims | panel6_quadrature.sigma_sum | cpu_f64->cpu_f32 | 7.235e+00 | 8.038e-03 | 5.541e-04 | 1.000e+00 | 0 | PASS |
| panel6_quadrature | 1ray_1prim | panel6_quadrature.sigma_sum | cpu_f64->xpu_f32 | 1.129e-05 | 1.615e-06 | 7.808e-07 | 1.000e+00 | 0 | PASS |
| panel6_quadrature | 256rays_100prims | panel6_quadrature.sigma_sum | cpu_f32->xpu_f32 | 5.208e+00 | 7.382e-04 | 4.778e-04 | 1.000e+00 | 0 | PASS |
| panel6_quadrature | overlap_heavy | panel6_quadrature.sigma_sum | cpu_f64->cpu_f32 | 8.107e+00 | 3.274e-03 | 8.805e-04 | 1.000e+00 | 0 | PASS |
| panel6_quadrature | thin_thickness | panel6_quadrature.sigma_sum | cpu_f64->cpu_f32 | 2.229e+00 | 8.852e-04 | 5.028e-04 | 1.000e+00 | 0 | PASS |
| ray_parameters | 1024rays_500prims | ray_parameters.amplitude | cpu_f64->cpu_f32 | 1.897e-02 | 6.607e-06 | 1.527e-06 | 1.000e+00 | 0 | PASS |
| ray_parameters | 1ray_1prim | ray_parameters.amplitude | cpu_f64->xpu_f32 | 1.137e-06 | 1.137e-06 | 7.528e-08 | 1.000e+00 | 0 | PASS |
| ray_parameters | 256rays_100prims | ray_parameters.amplitude | cpu_f32->xpu_f32 | 1.050e-02 | 3.379e-06 | 1.133e-06 | 1.000e+00 | 0 | PASS |
| ray_parameters | overlap_heavy | ray_parameters.amplitude | cpu_f64->xpu_f32 | 1.643e-02 | 7.163e-06 | 1.737e-06 | 1.000e+00 | 0 | PASS |
| ray_parameters | thin_thickness | ray_parameters.amplitude | cpu_f64->cpu_f32 | 3.099e-03 | 3.204e-06 | 6.456e-07 | 1.000e+00 | 0 | PASS |

## Gradient cosine per parameter (worst case)

| parameter | view | pair | max_abs | rel_l2 | cosine | all_passed |
|---|---|---|---|---|---|---|
| thickness | 256rays_100prims | cpu_f64->cpu_f32 | 8.318e-03 | 1.177e+00 | 4.408e-01 | FAIL |
| thickness | 256rays_100prims | cpu_f32->xpu_f32 | 9.394e-03 | 8.812e-01 | 6.704e-01 | FAIL |
| thickness | 256rays_100prims | cpu_f64->xpu_f32 | 4.814e-03 | 9.022e-01 | 7.566e-01 | FAIL |
| thickness | overlap_heavy | cpu_f64->cpu_f32 | 1.272e-02 | 4.619e-01 | 9.082e-01 | FAIL |
| thickness | overlap_heavy | cpu_f32->xpu_f32 | 1.436e-02 | 3.587e-01 | 9.336e-01 | FAIL |
| thickness | overlap_heavy | cpu_f64->xpu_f32 | 7.818e-03 | 3.401e-01 | 9.429e-01 | FAIL |
| thickness | 1024rays_500prims | cpu_f64->xpu_f32 | 4.030e-03 | 3.291e-01 | 9.521e-01 | FAIL |
| thickness | 1024rays_500prims | cpu_f64->cpu_f32 | 3.882e-03 | 2.948e-01 | 9.606e-01 | FAIL |
| thickness | thin_thickness | cpu_f32->xpu_f32 | 7.809e-03 | 2.946e-01 | 9.817e-01 | FAIL |
| thickness | thin_thickness | cpu_f64->cpu_f32 | 5.511e-03 | 1.779e-01 | 9.881e-01 | FAIL |
| thickness | 1024rays_500prims | cpu_f32->xpu_f32 | 2.208e-03 | 1.282e-01 | 9.920e-01 | FAIL |
| thickness | thin_thickness | cpu_f64->xpu_f32 | 3.126e-03 | 1.470e-01 | 9.933e-01 | FAIL |
| normal | overlap_heavy | cpu_f64->cpu_f32 | 5.042e-04 | 9.582e-02 | 9.955e-01 | FAIL |
| normal | overlap_heavy | cpu_f32->xpu_f32 | 4.433e-04 | 8.912e-02 | 9.960e-01 | FAIL |
| normal | overlap_heavy | cpu_f64->xpu_f32 | 1.436e-04 | 4.437e-02 | 9.990e-01 | FAIL |
| normal | 256rays_100prims | cpu_f64->xpu_f32 | 1.095e-04 | 4.059e-02 | 9.992e-01 | FAIL |
| normal | 256rays_100prims | cpu_f64->cpu_f32 | 1.095e-04 | 3.856e-02 | 9.993e-01 | FAIL |
| center | overlap_heavy | cpu_f64->cpu_f32 | 2.188e-03 | 3.710e-02 | 9.993e-01 | FAIL |
| center | overlap_heavy | cpu_f32->xpu_f32 | 2.297e-03 | 3.658e-02 | 9.993e-01 | FAIL |
| normal | thin_thickness | cpu_f32->xpu_f32 | 1.345e-04 | 3.193e-02 | 9.995e-01 | FAIL |
| tangent_u | 256rays_100prims | cpu_f64->cpu_f32 | 2.138e-04 | 3.006e-02 | 9.995e-01 | FAIL |
| tangent_u | 256rays_100prims | cpu_f64->xpu_f32 | 2.138e-04 | 3.005e-02 | 9.995e-01 | FAIL |
| normal | thin_thickness | cpu_f64->xpu_f32 | 1.086e-04 | 2.732e-02 | 9.996e-01 | FAIL |
| center | 256rays_100prims | cpu_f64->xpu_f32 | 1.481e-03 | 2.553e-02 | 9.997e-01 | FAIL |
| center | 256rays_100prims | cpu_f64->cpu_f32 | 1.508e-03 | 2.504e-02 | 9.997e-01 | FAIL |
| center | overlap_heavy | cpu_f64->xpu_f32 | 1.210e-03 | 2.327e-02 | 9.997e-01 | FAIL |
| normal | 1024rays_500prims | cpu_f64->xpu_f32 | 2.722e-05 | 1.983e-02 | 9.998e-01 | FAIL |
| normal | 1024rays_500prims | cpu_f64->cpu_f32 | 2.720e-05 | 1.934e-02 | 9.998e-01 | FAIL |
| normal | 1024rays_500prims | cpu_f32->xpu_f32 | 2.877e-05 | 1.729e-02 | 9.999e-01 | FAIL |
| center | thin_thickness | cpu_f32->xpu_f32 | 7.010e-04 | 1.699e-02 | 9.999e-01 | FAIL |
| center | thin_thickness | cpu_f64->xpu_f32 | 5.461e-04 | 1.395e-02 | 9.999e-01 | FAIL |
| center | 1024rays_500prims | cpu_f64->xpu_f32 | 3.532e-04 | 1.235e-02 | 9.999e-01 | FAIL |
| center | 1024rays_500prims | cpu_f64->cpu_f32 | 3.517e-04 | 1.210e-02 | 9.999e-01 | FAIL |
| tangent_v | 256rays_100prims | cpu_f64->cpu_f32 | 7.298e-05 | 1.164e-02 | 9.999e-01 | FAIL |
| tangent_v | 256rays_100prims | cpu_f64->xpu_f32 | 7.289e-05 | 1.162e-02 | 9.999e-01 | FAIL |
| normal | thin_thickness | cpu_f64->cpu_f32 | 2.584e-05 | 1.102e-02 | 9.999e-01 | FAIL |
| center | thin_thickness | cpu_f64->cpu_f32 | 5.618e-04 | 9.972e-03 | 1.000e+00 | PASS |
| tangent_u | overlap_heavy | cpu_f64->xpu_f32 | 5.639e-05 | 9.816e-03 | 1.000e+00 | PASS |
| normal | 256rays_100prims | cpu_f32->xpu_f32 | 4.864e-05 | 9.724e-03 | 1.000e+00 | PASS |
| center | 1024rays_500prims | cpu_f32->xpu_f32 | 2.369e-04 | 8.953e-03 | 1.000e+00 | PASS |
| tangent_v | overlap_heavy | cpu_f64->cpu_f32 | 2.063e-05 | 7.368e-03 | 1.000e+00 | PASS |
| tangent_u | overlap_heavy | cpu_f64->cpu_f32 | 2.476e-05 | 6.901e-03 | 1.000e+00 | PASS |
| tangent_v | overlap_heavy | cpu_f64->xpu_f32 | 1.990e-05 | 5.803e-03 | 1.000e+00 | PASS |
| tangent_u | overlap_heavy | cpu_f32->xpu_f32 | 3.163e-05 | 5.536e-03 | 1.000e+00 | PASS |
| scale_v | 256rays_100prims | cpu_f64->cpu_f32 | 4.417e-04 | 5.542e-03 | 1.000e+00 | PASS |
| scale_v | 256rays_100prims | cpu_f64->xpu_f32 | 4.413e-04 | 5.527e-03 | 1.000e+00 | PASS |
| scale_u | 256rays_100prims | cpu_f64->xpu_f32 | 5.778e-04 | 5.399e-03 | 1.000e+00 | PASS |
| scale_u | 256rays_100prims | cpu_f64->cpu_f32 | 5.756e-04 | 5.383e-03 | 1.000e+00 | PASS |
| tangent_v | overlap_heavy | cpu_f32->xpu_f32 | 2.433e-05 | 5.253e-03 | 1.000e+00 | PASS |
| center | 256rays_100prims | cpu_f32->xpu_f32 | 2.744e-04 | 3.766e-03 | 1.000e+00 | PASS |
| scale_u | overlap_heavy | cpu_f64->xpu_f32 | 2.239e-04 | 3.238e-03 | 1.000e+00 | PASS |
| scale_u | overlap_heavy | cpu_f64->cpu_f32 | 2.436e-04 | 3.126e-03 | 1.000e+00 | PASS |
| scale_v | overlap_heavy | cpu_f64->cpu_f32 | 1.370e-04 | 2.471e-03 | 1.000e+00 | PASS |
| scale_v | overlap_heavy | cpu_f64->xpu_f32 | 1.160e-04 | 2.108e-03 | 1.000e+00 | PASS |
| tangent_u | 1024rays_500prims | cpu_f64->cpu_f32 | 7.456e-06 | 1.893e-03 | 1.000e+00 | PASS |
| scale_u | 1024rays_500prims | cpu_f64->cpu_f32 | 1.258e-04 | 1.777e-03 | 1.000e+00 | PASS |
| tangent_u | 1024rays_500prims | cpu_f32->xpu_f32 | 7.065e-06 | 1.632e-03 | 1.000e+00 | PASS |
| scale_u | 1024rays_500prims | cpu_f32->xpu_f32 | 1.203e-04 | 1.606e-03 | 1.000e+00 | PASS |
| scale_v | overlap_heavy | cpu_f32->xpu_f32 | 1.402e-04 | 1.368e-03 | 1.000e+00 | PASS |
| tangent_v | 1024rays_500prims | cpu_f64->cpu_f32 | 4.019e-06 | 1.313e-03 | 1.000e+00 | PASS |
| tangent_u | 1024rays_500prims | cpu_f64->xpu_f32 | 4.125e-06 | 1.172e-03 | 1.000e+00 | PASS |
| tangent_v | 1024rays_500prims | cpu_f64->xpu_f32 | 3.846e-06 | 1.093e-03 | 1.000e+00 | PASS |
| tangent_v | 1024rays_500prims | cpu_f32->xpu_f32 | 4.126e-06 | 1.013e-03 | 1.000e+00 | PASS |
| scale_u | overlap_heavy | cpu_f32->xpu_f32 | 4.630e-05 | 7.249e-04 | 1.000e+00 | PASS |
| integrated_density | 1024rays_500prims | cpu_f64->xpu_f32 | 4.488e-05 | 5.600e-04 | 1.000e+00 | PASS |
| scale_u | 1024rays_500prims | cpu_f64->xpu_f32 | 2.766e-05 | 5.171e-04 | 1.000e+00 | PASS |
| integrated_density | 1024rays_500prims | cpu_f64->cpu_f32 | 4.476e-05 | 5.140e-04 | 1.000e+00 | PASS |
| scale_v | 1024rays_500prims | cpu_f64->cpu_f32 | 1.679e-05 | 4.809e-04 | 1.000e+00 | PASS |
| scale_v | 1024rays_500prims | cpu_f64->xpu_f32 | 1.536e-05 | 4.538e-04 | 1.000e+00 | PASS |
| scale_v | 1024rays_500prims | cpu_f32->xpu_f32 | 1.828e-05 | 4.405e-04 | 1.000e+00 | PASS |
| tangent_u | 256rays_100prims | cpu_f32->xpu_f32 | 1.497e-06 | 3.582e-04 | 1.000e+00 | PASS |
| integrated_density | overlap_heavy | cpu_f64->xpu_f32 | 6.147e-05 | 2.913e-04 | 1.000e+00 | PASS |
| integrated_density | overlap_heavy | cpu_f64->cpu_f32 | 5.812e-05 | 2.752e-04 | 1.000e+00 | PASS |
| integrated_density | thin_thickness | cpu_f64->cpu_f32 | 2.633e-05 | 2.833e-04 | 1.000e+00 | PASS |
| tangent_v | 256rays_100prims | cpu_f32->xpu_f32 | 1.312e-06 | 2.738e-04 | 1.000e+00 | PASS |
| integrated_density | 1024rays_500prims | cpu_f32->xpu_f32 | 2.605e-05 | 2.293e-04 | 1.000e+00 | PASS |
| integrated_density | 256rays_100prims | cpu_f64->cpu_f32 | 4.064e-05 | 2.159e-04 | 1.000e+00 | PASS |
| integrated_density | 256rays_100prims | cpu_f32->xpu_f32 | 5.662e-05 | 2.115e-04 | 1.000e+00 | PASS |
| scale_u | 256rays_100prims | cpu_f32->xpu_f32 | 1.356e-05 | 2.097e-04 | 1.000e+00 | PASS |
| integrated_density | thin_thickness | cpu_f64->xpu_f32 | 2.275e-05 | 2.117e-04 | 1.000e+00 | PASS |
| scale_v | 256rays_100prims | cpu_f32->xpu_f32 | 1.146e-05 | 2.044e-04 | 1.000e+00 | PASS |
| integrated_density | 256rays_100prims | cpu_f64->xpu_f32 | 3.600e-05 | 1.838e-04 | 1.000e+00 | PASS |
| tangent_u | thin_thickness | cpu_f64->cpu_f32 | 7.163e-07 | 1.673e-04 | 1.000e+00 | PASS |
| integrated_density | thin_thickness | cpu_f32->xpu_f32 | 1.737e-05 | 1.678e-04 | 1.000e+00 | PASS |
| color | 256rays_100prims | cpu_f32->xpu_f32 | 5.902e-07 | 1.566e-04 | 1.000e+00 | PASS |
| scale_u | thin_thickness | cpu_f64->cpu_f32 | 6.260e-06 | 1.389e-04 | 1.000e+00 | PASS |
| color | overlap_heavy | cpu_f64->xpu_f32 | 4.096e-07 | 1.380e-04 | 1.000e+00 | PASS |
| color | 256rays_100prims | cpu_f64->xpu_f32 | 3.442e-07 | 1.367e-04 | 1.000e+00 | PASS |
| color | overlap_heavy | cpu_f64->cpu_f32 | 3.985e-07 | 1.317e-04 | 1.000e+00 | PASS |
| color | thin_thickness | cpu_f64->cpu_f32 | 3.658e-07 | 1.515e-04 | 1.000e+00 | PASS |
| color | 256rays_100prims | cpu_f64->cpu_f32 | 3.349e-07 | 1.347e-04 | 1.000e+00 | PASS |
| scale_u | thin_thickness | cpu_f64->xpu_f32 | 5.284e-06 | 1.197e-04 | 1.000e+00 | PASS |
| integrated_density | overlap_heavy | cpu_f32->xpu_f32 | 2.884e-05 | 1.168e-04 | 1.000e+00 | PASS |
| tangent_v | thin_thickness | cpu_f64->cpu_f32 | 3.207e-07 | 1.153e-04 | 1.000e+00 | PASS |
| color | thin_thickness | cpu_f32->xpu_f32 | 3.211e-07 | 1.330e-04 | 1.000e+00 | PASS |
| tangent_u | thin_thickness | cpu_f64->xpu_f32 | 3.814e-07 | 9.612e-05 | 1.000e+00 | PASS |
| tangent_u | thin_thickness | cpu_f32->xpu_f32 | 3.349e-07 | 9.554e-05 | 1.000e+00 | PASS |
| tangent_v | thin_thickness | cpu_f32->xpu_f32 | 2.335e-07 | 8.018e-05 | 1.000e+00 | PASS |
| tangent_v | thin_thickness | cpu_f64->xpu_f32 | 2.411e-07 | 7.615e-05 | 1.000e+00 | PASS |
| scale_v | thin_thickness | cpu_f64->cpu_f32 | 4.297e-06 | 7.630e-05 | 1.000e+00 | PASS |
| color | overlap_heavy | cpu_f32->xpu_f32 | 2.930e-07 | 7.164e-05 | 1.000e+00 | PASS |
| scale_u | thin_thickness | cpu_f32->xpu_f32 | 4.188e-06 | 6.899e-05 | 1.000e+00 | PASS |
| scale_v | thin_thickness | cpu_f32->xpu_f32 | 4.243e-06 | 6.857e-05 | 1.000e+00 | PASS |
| color | 1024rays_500prims | cpu_f64->xpu_f32 | 1.908e-07 | 5.476e-05 | 1.000e+00 | PASS |
| color | 1024rays_500prims | cpu_f64->cpu_f32 | 1.910e-07 | 4.849e-05 | 1.000e+00 | PASS |
| scale_v | thin_thickness | cpu_f64->xpu_f32 | 1.653e-06 | 3.867e-05 | 1.000e+00 | PASS |
| color | thin_thickness | cpu_f64->xpu_f32 | 6.605e-08 | 3.399e-05 | 1.000e+00 | PASS |
| color | 1024rays_500prims | cpu_f32->xpu_f32 | 1.104e-07 | 2.003e-05 | 1.000e+00 | PASS |
| tangent_u | 1ray_1prim | cpu_f64->cpu_f32 | 8.651e-09 | 2.780e-06 | 1.000e+00 | PASS |
| tangent_u | 1ray_1prim | cpu_f64->xpu_f32 | 1.277e-08 | 3.702e-06 | 1.000e+00 | PASS |
| color | 1ray_1prim | cpu_f64->xpu_f32 | 2.552e-07 | 2.327e-06 | 1.000e+00 | PASS |
| color | 1ray_1prim | cpu_f64->cpu_f32 | 2.179e-07 | 1.988e-06 | 1.000e+00 | PASS |
| tangent_v | 1ray_1prim | cpu_f64->xpu_f32 | 3.681e-08 | 3.073e-06 | 1.000e+00 | PASS |
| tangent_v | 1ray_1prim | cpu_f64->cpu_f32 | 2.191e-08 | 1.847e-06 | 1.000e+00 | PASS |
| color | 1ray_1prim | cpu_f32->xpu_f32 | 3.725e-08 | 3.393e-07 | 1.000e+00 | PASS |
| tangent_v | 1ray_1prim | cpu_f32->xpu_f32 | 1.490e-08 | 1.237e-06 | 1.000e+00 | PASS |
| center | 1ray_1prim | cpu_f64->xpu_f32 | 1.772e-06 | 2.980e-06 | 1.000e+00 | PASS |
| center | 1ray_1prim | cpu_f64->cpu_f32 | 1.057e-06 | 1.792e-06 | 1.000e+00 | PASS |
| tangent_u | 1ray_1prim | cpu_f32->xpu_f32 | 4.657e-09 | 1.154e-06 | 1.000e+00 | PASS |
| center | 1ray_1prim | cpu_f32->xpu_f32 | 7.153e-07 | 1.189e-06 | 1.000e+00 | PASS |
| normal | 1ray_1prim | cpu_f32->xpu_f32 | 8.941e-08 | 1.466e-06 | 1.000e+00 | PASS |
| normal | 1ray_1prim | cpu_f64->xpu_f32 | 1.500e-07 | 2.460e-06 | 1.000e+00 | PASS |
| integrated_density | 1ray_1prim | cpu_f32->xpu_f32 | 5.245e-06 | 1.138e-06 | 1.000e+00 | PASS |
| integrated_density | 1ray_1prim | cpu_f64->cpu_f32 | 8.497e-06 | 1.844e-06 | 1.000e+00 | PASS |
| integrated_density | 1ray_1prim | cpu_f64->xpu_f32 | 1.374e-05 | 2.983e-06 | 1.000e+00 | PASS |
| normal | 1ray_1prim | cpu_f64->cpu_f32 | 6.060e-08 | 9.938e-07 | 1.000e+00 | PASS |
| scale_u | 1ray_1prim | cpu_f32->xpu_f32 | 1.073e-06 | 1.002e-06 | 1.000e+00 | PASS |
| scale_u | 1ray_1prim | cpu_f64->cpu_f32 | 2.098e-06 | 1.960e-06 | 1.000e+00 | PASS |
| scale_u | 1ray_1prim | cpu_f64->xpu_f32 | 3.171e-06 | 2.962e-06 | 1.000e+00 | PASS |
| scale_v | 1ray_1prim | cpu_f32->xpu_f32 | 1.073e-06 | 9.882e-07 | 1.000e+00 | PASS |
| scale_v | 1ray_1prim | cpu_f64->cpu_f32 | 2.038e-06 | 1.877e-06 | 1.000e+00 | PASS |
| scale_v | 1ray_1prim | cpu_f64->xpu_f32 | 3.111e-06 | 2.865e-06 | 1.000e+00 | PASS |
| thickness | 1ray_1prim | cpu_f32->xpu_f32 | 9.537e-07 | 2.700e-04 | 1.000e+00 | PASS |
| thickness | 1ray_1prim | cpu_f64->cpu_f32 | 2.746e-06 | 7.768e-04 | 1.000e+00 | PASS |
| thickness | 1ray_1prim | cpu_f64->xpu_f32 | 1.792e-06 | 5.070e-04 | 1.000e+00 | PASS |

Worst gradient cosine over all 9 parameters / views / pairs: **0.440823**; parameter-view pairs outside the gradient tolerance: 36.

Cosine over the concatenated nine-parameter gradient vector (`op_parity.gradient_cosine`):

| pair | 1ray_1prim | 256rays_100prims | 1024rays_500prims | overlap_heavy | thin_thickness |
|---|---|---|---|---|---|
| cpu_f64->cpu_f32 | 1.000000 | 0.999571 | 0.999304 | 0.999240 | 0.999349 |
| cpu_f64->xpu_f32 | 1.000000 | 0.999742 | 0.999135 | 0.999592 | 0.999550 |
| cpu_f32->xpu_f32 | 1.000000 | 0.999663 | 0.999850 | 0.999436 | 0.998570 |

## Chunk-size invariance and repeatability (XPU)

| operator | scene | view | pair | max_abs | rel_l2 | cosine | passed |
|---|---|---|---|---|---|---|---|
| chunk_invariance | 1ray_1prim | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1ray_1prim | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1ray_1prim | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1ray_1prim | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1ray_1prim | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1ray_1prim | chunk_128_vs_512 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1ray_1prim | chunk_128_vs_512 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1ray_1prim | chunk_128_vs_512 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1ray_1prim | chunk_128_vs_512 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1ray_1prim | chunk_128_vs_512 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 1ray_1prim | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 1ray_1prim | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 1ray_1prim | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 1ray_1prim | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 1ray_1prim | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 256rays_100prims | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 256rays_100prims | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 256rays_100prims | chunk_128_vs_32 | xpu_f32->xpu_f32 | 7.153e-07 | 8.776e-08 | 1.000e+00 | PASS |
| chunk_invariance | 256rays_100prims | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 256rays_100prims | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 256rays_100prims | chunk_128_vs_512 | xpu_f32->xpu_f32 | 1.192e-07 | 3.360e-08 | 1.000e+00 | PASS |
| chunk_invariance | 256rays_100prims | chunk_128_vs_512 | xpu_f32->xpu_f32 | 5.960e-08 | 1.296e-08 | 1.000e+00 | PASS |
| chunk_invariance | 256rays_100prims | chunk_128_vs_512 | xpu_f32->xpu_f32 | 4.768e-07 | 3.012e-08 | 1.000e+00 | PASS |
| chunk_invariance | 256rays_100prims | chunk_128_vs_512 | xpu_f32->xpu_f32 | 5.960e-08 | 9.172e-09 | 1.000e+00 | PASS |
| chunk_invariance | 256rays_100prims | chunk_128_vs_512 | xpu_f32->xpu_f32 | 2.980e-08 | 3.226e-08 | 1.000e+00 | PASS |
| repeatability | 256rays_100prims | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 256rays_100prims | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 256rays_100prims | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 256rays_100prims | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 256rays_100prims | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1024rays_500prims | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1024rays_500prims | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1024rays_500prims | chunk_128_vs_32 | xpu_f32->xpu_f32 | 5.960e-07 | 8.547e-08 | 1.000e+00 | PASS |
| chunk_invariance | 1024rays_500prims | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1024rays_500prims | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | 1024rays_500prims | chunk_128_vs_512 | xpu_f32->xpu_f32 | 1.788e-07 | 4.275e-08 | 1.000e+00 | PASS |
| chunk_invariance | 1024rays_500prims | chunk_128_vs_512 | xpu_f32->xpu_f32 | 1.192e-07 | 1.260e-08 | 1.000e+00 | PASS |
| chunk_invariance | 1024rays_500prims | chunk_128_vs_512 | xpu_f32->xpu_f32 | 3.576e-07 | 3.424e-08 | 1.000e+00 | PASS |
| chunk_invariance | 1024rays_500prims | chunk_128_vs_512 | xpu_f32->xpu_f32 | 1.192e-07 | 2.801e-08 | 1.000e+00 | PASS |
| chunk_invariance | 1024rays_500prims | chunk_128_vs_512 | xpu_f32->xpu_f32 | 5.960e-08 | 4.627e-08 | 1.000e+00 | PASS |
| repeatability | 1024rays_500prims | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 1024rays_500prims | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 1024rays_500prims | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 1024rays_500prims | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | 1024rays_500prims | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | overlap_heavy | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | overlap_heavy | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | overlap_heavy | chunk_128_vs_32 | xpu_f32->xpu_f32 | 4.768e-07 | 8.392e-08 | 1.000e+00 | PASS |
| chunk_invariance | overlap_heavy | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | overlap_heavy | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | overlap_heavy | chunk_128_vs_512 | xpu_f32->xpu_f32 | 1.192e-07 | 3.482e-08 | 1.000e+00 | PASS |
| chunk_invariance | overlap_heavy | chunk_128_vs_512 | xpu_f32->xpu_f32 | 5.960e-08 | 1.409e-08 | 1.000e+00 | PASS |
| chunk_invariance | overlap_heavy | chunk_128_vs_512 | xpu_f32->xpu_f32 | 2.384e-07 | 3.215e-08 | 1.000e+00 | PASS |
| chunk_invariance | overlap_heavy | chunk_128_vs_512 | xpu_f32->xpu_f32 | 5.960e-08 | 7.395e-09 | 1.000e+00 | PASS |
| chunk_invariance | overlap_heavy | chunk_128_vs_512 | xpu_f32->xpu_f32 | 5.960e-08 | 4.385e-08 | 1.000e+00 | PASS |
| repeatability | overlap_heavy | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | overlap_heavy | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | overlap_heavy | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | overlap_heavy | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | overlap_heavy | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | thin_thickness | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | thin_thickness | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | thin_thickness | chunk_128_vs_32 | xpu_f32->xpu_f32 | 4.768e-07 | 8.174e-08 | 1.000e+00 | PASS |
| chunk_invariance | thin_thickness | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | thin_thickness | chunk_128_vs_32 | xpu_f32->xpu_f32 | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| chunk_invariance | thin_thickness | chunk_128_vs_512 | xpu_f32->xpu_f32 | 1.192e-07 | 5.491e-08 | 1.000e+00 | PASS |
| chunk_invariance | thin_thickness | chunk_128_vs_512 | xpu_f32->xpu_f32 | 2.980e-08 | 2.558e-09 | 1.000e+00 | PASS |
| chunk_invariance | thin_thickness | chunk_128_vs_512 | xpu_f32->xpu_f32 | 2.384e-07 | 1.510e-08 | 1.000e+00 | PASS |
| chunk_invariance | thin_thickness | chunk_128_vs_512 | xpu_f32->xpu_f32 | 7.451e-09 | 1.364e-09 | 1.000e+00 | PASS |
| chunk_invariance | thin_thickness | chunk_128_vs_512 | xpu_f32->xpu_f32 | 2.980e-08 | 4.431e-08 | 1.000e+00 | PASS |
| repeatability | thin_thickness | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | thin_thickness | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | thin_thickness | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | thin_thickness | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |
| repeatability | thin_thickness | repeat_2 | xpu_f32->xpu_f32_repeat | 0.000e+00 | 0.000e+00 | 1.000e+00 | PASS |

Worst absolute difference per view:

| view | default chunk | sweep | max_abs chunk | max_abs repeat |
|---|---|---|---|---|
| 1ray_1prim | 128 | [32, 128, 512] | 0.000e+00 | 0.000e+00 |
| 256rays_100prims | 128 | [32, 128, 512] | 7.153e-07 | 0.000e+00 |
| 1024rays_500prims | 128 | [32, 128, 512] | 5.960e-07 | 0.000e+00 |
| overlap_heavy | 128 | [32, 128, 512] | 4.768e-07 | 0.000e+00 |
| thin_thickness | 128 | [32, 128, 512] | 4.768e-07 | 0.000e+00 |

## Panel-quadrature rebuild vs the renderer itself (cpu_f64)

| view | weights max_abs | transmittance max_abs |
|---|---|---|
| 1ray_1prim | 1.110e-16 | 1.110e-16 |
| 256rays_100prims | 1.388e-16 | 1.110e-16 |
| 1024rays_500prims | 2.220e-16 | 1.110e-16 |
| overlap_heavy | 1.110e-16 | 1.110e-16 |
| thin_thickness | 1.110e-16 | 1.110e-16 |

Worst rebuild-vs-renderer difference: 2.220e-16. A value above 1e-9 is recorded as a run failure, because the panel rows would then compare something other than the renderer's own quantity.

## Float64 oracle rows (adaptive quadrature, independent of the closed form)

| operator | name | view | pair | max_abs | rel_l2 | cosine | passed |
|---|---|---|---|---|---|---|---|
| optical_depth_oracle | optical_depth_oracle.optical_depth | 1ray_1prim | oracle_f64->cpu_f64 | 1.443e-15 | 1.905e-15 | 1.000e+00 | PASS |
| optical_depth_oracle | optical_depth_oracle.optical_depth | 1ray_1prim | oracle_f64->xpu_f32 | 5.550e-08 | 7.324e-08 | 1.000e+00 | PASS |
| continuous_density_oracle | continuous_density_oracle.density | 1ray_1prim | oracle_f64->cpu_f64 | 8.882e-16 | 1.638e-16 | 1.000e+00 | PASS |
| continuous_density_oracle | continuous_density_oracle.density | 1ray_1prim | oracle_f64->xpu_f32 | 8.527e-08 | 1.573e-08 | 1.000e+00 | PASS |
| optical_depth_oracle | optical_depth_oracle.optical_depth | 256rays_100prims | oracle_f64->cpu_f64 | 1.221e-15 | 1.725e-15 | 1.000e+00 | PASS |
| optical_depth_oracle | optical_depth_oracle.optical_depth | 256rays_100prims | oracle_f64->xpu_f32 | 4.473e-07 | 4.949e-07 | 1.000e+00 | PASS |
| continuous_density_oracle | continuous_density_oracle.density | 256rays_100prims | oracle_f64->cpu_f64 | 2.220e-16 | 9.424e-17 | 1.000e+00 | PASS |
| continuous_density_oracle | continuous_density_oracle.density | 256rays_100prims | oracle_f64->xpu_f32 | 5.436e-04 | 2.051e-04 | 1.000e+00 | PASS |
| optical_depth_oracle | optical_depth_oracle.optical_depth | 1024rays_500prims | oracle_f64->cpu_f64 | 2.776e-16 | 2.250e-15 | 1.000e+00 | PASS |
| optical_depth_oracle | optical_depth_oracle.optical_depth | 1024rays_500prims | oracle_f64->xpu_f32 | 5.086e-08 | 4.867e-07 | 1.000e+00 | PASS |
| continuous_density_oracle | continuous_density_oracle.density | 1024rays_500prims | oracle_f64->cpu_f64 | 2.776e-17 | 1.854e-17 | 1.000e+00 | PASS |
| continuous_density_oracle | continuous_density_oracle.density | 1024rays_500prims | oracle_f64->xpu_f32 | 7.253e-04 | 4.338e-04 | 1.000e+00 | PASS |
| optical_depth_oracle | optical_depth_oracle.optical_depth | overlap_heavy | oracle_f64->cpu_f64 | 7.377e-14 | 5.156e-13 | 1.000e+00 | PASS |
| optical_depth_oracle | optical_depth_oracle.optical_depth | overlap_heavy | oracle_f64->xpu_f32 | 7.870e-08 | 5.663e-07 | 1.000e+00 | PASS |
| continuous_density_oracle | continuous_density_oracle.density | overlap_heavy | oracle_f64->cpu_f64 | 8.674e-19 | 4.317e-21 | 1.000e+00 | PASS |
| continuous_density_oracle | continuous_density_oracle.density | overlap_heavy | oracle_f64->xpu_f32 | 2.356e-01 | 1.173e-03 | 1.000e+00 | FAIL |
| optical_depth_oracle | optical_depth_oracle.optical_depth | thin_thickness | oracle_f64->cpu_f64 | 1.643e-17 | 4.578e-14 | 1.000e+00 | PASS |
| optical_depth_oracle | optical_depth_oracle.optical_depth | thin_thickness | oracle_f64->xpu_f32 | 3.120e-11 | 9.541e-08 | 1.000e+00 | PASS |
| continuous_density_oracle | continuous_density_oracle.density | thin_thickness | oracle_f64->cpu_f64 | 6.939e-18 | 1.137e-16 | 1.000e+00 | PASS |
| continuous_density_oracle | continuous_density_oracle.density | thin_thickness | oracle_f64->xpu_f32 | 1.119e-05 | 1.894e-04 | 1.000e+00 | PASS |

## Fallbacks (no silent CPU substitution)

- `exp44:dtype_policy`: requested `xpu:float64` -> took `xpu:float32` (NOT ok): Alchemist (Arc A750) reports has_fp64=0; float64 tensors on XPU raise 'Required aspect fp64 is not supported on the device'. The CPU float64 oracle is used for reference values instead.

## Failures and deviations

None: every backend computed every operator group, and no backend raised.

Rows outside their tolerance: **75** of 800.

| operator | field | view | pair | group | max_abs | rel_l2 | cosine | criterion |
|---|---|---|---|---|---|---|---|---|
| continuous_density | continuous_density.rho_nodes | 256rays_100prims | cpu_f64->cpu_f32 | precision_baseline | 3.910e+00 | 2.206e-03 | 0.999998 | rel atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| continuous_density | continuous_density.rho_nodes | 256rays_100prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 7.036e+00 | 2.292e-03 | 0.999997 | rel atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| continuous_density | continuous_density.rho_nodes | 256rays_100prims | cpu_f32->xpu_f32 | port | 4.451e+00 | 1.695e-03 | 0.999999 | rel atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| alpha | alpha.alpha_panel | 256rays_100prims | cpu_f64->cpu_f32 | precision_baseline | 3.996e-04 | 3.152e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| alpha | alpha.alpha_panel | 256rays_100prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 3.996e-04 | 2.443e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| alpha | alpha.alpha_panel | 256rays_100prims | cpu_f32->xpu_f32 | port | 3.180e-04 | 1.950e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| color | color.color | 256rays_100prims | cpu_f64->cpu_f32 | precision_baseline | 1.844e-04 | 9.958e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| color | color.color | 256rays_100prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 2.588e-04 | 1.104e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| color | color.color | 256rays_100prims | cpu_f32->xpu_f32 | port | 2.282e-04 | 8.423e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| normal | normal.normal | 256rays_100prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 1.123e-04 | 2.327e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| normal | normal.normal | 256rays_100prims | cpu_f32->xpu_f32 | port | 1.173e-04 | 1.919e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| continuous_density | continuous_density.rho_nodes | 1024rays_500prims | cpu_f64->cpu_f32 | precision_baseline | 6.737e+00 | 2.261e-03 | 0.999997 | rel atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| continuous_density | continuous_density.rho_nodes | 1024rays_500prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 6.733e+00 | 2.201e-03 | 0.999998 | rel atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| continuous_density | continuous_density.rho_nodes | 1024rays_500prims | cpu_f32->xpu_f32 | port | 6.891e+00 | 1.539e-03 | 0.999999 | rel atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| alpha | alpha.alpha_panel | 1024rays_500prims | cpu_f64->cpu_f32 | precision_baseline | 8.977e-04 | 1.982e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| alpha | alpha.alpha_panel | 1024rays_500prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 9.844e-04 | 2.137e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| alpha | alpha.alpha_panel | 1024rays_500prims | cpu_f32->xpu_f32 | port | 6.031e-04 | 1.164e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| color | color.color | 1024rays_500prims | cpu_f64->cpu_f32 | precision_baseline | 1.970e-04 | 6.127e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| color | color.color | 1024rays_500prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 1.969e-04 | 6.094e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| color | color.color | 1024rays_500prims | cpu_f32->xpu_f32 | port | 1.749e-04 | 3.605e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| continuous_density | continuous_density.rho_nodes | overlap_heavy | cpu_f64->cpu_f32 | precision_baseline | 3.892e+00 | 2.283e-03 | 0.999997 | rel atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| continuous_density | continuous_density.rho_nodes | overlap_heavy | cpu_f64->xpu_f32 | target_f64_to_xpu | 3.856e+00 | 2.284e-03 | 0.999997 | rel atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| continuous_density | continuous_density.rho_nodes | overlap_heavy | cpu_f32->xpu_f32 | port | 4.478e+00 | 1.924e-03 | 0.999998 | rel atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| alpha | alpha.alpha_panel | overlap_heavy | cpu_f64->cpu_f32 | precision_baseline | 5.325e-04 | 3.944e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| alpha | alpha.alpha_panel | overlap_heavy | cpu_f64->xpu_f32 | target_f64_to_xpu | 6.945e-04 | 4.532e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| alpha | alpha.alpha_panel | overlap_heavy | cpu_f32->xpu_f32 | port | 4.981e-04 | 2.687e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| color | color.color | overlap_heavy | cpu_f64->cpu_f32 | precision_baseline | 1.979e-04 | 9.423e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| color | color.color | overlap_heavy | cpu_f64->xpu_f32 | target_f64_to_xpu | 2.436e-04 | 9.747e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| color | color.color | overlap_heavy | cpu_f32->xpu_f32 | port | 2.198e-04 | 7.669e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| normal | normal.normal | overlap_heavy | cpu_f64->cpu_f32 | precision_baseline | 1.205e-04 | 2.853e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| normal | normal.normal | overlap_heavy | cpu_f64->xpu_f32 | target_f64_to_xpu | 1.200e-04 | 2.949e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| continuous_density | continuous_density.rho_nodes | thin_thickness | cpu_f64->cpu_f32 | precision_baseline | 1.908e+00 | 1.426e-03 | 0.999999 | rel atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| continuous_density | continuous_density.rho_nodes | thin_thickness | cpu_f64->xpu_f32 | target_f64_to_xpu | 1.910e+00 | 1.271e-03 | 0.999999 | rel atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| alpha | alpha.alpha_panel | thin_thickness | cpu_f64->cpu_f32 | precision_baseline | 3.739e-04 | 3.827e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| alpha | alpha.alpha_panel | thin_thickness | cpu_f64->xpu_f32 | target_f64_to_xpu | 5.608e-04 | 4.618e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| alpha | alpha.alpha_panel | thin_thickness | cpu_f32->xpu_f32 | port | 4.276e-04 | 2.505e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| color | color.color | thin_thickness | cpu_f64->cpu_f32 | precision_baseline | 2.478e-04 | 1.100e-04 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| color | color.color | thin_thickness | cpu_f32->xpu_f32 | port | 1.490e-04 | 6.574e-05 | 1.000000 | abs atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| continuous_density_oracle | continuous_density_oracle.density | overlap_heavy | oracle_f64->xpu_f32 | oracle | 2.356e-01 | 1.173e-03 | 1.000000 | rel atol 1.0e-04 / rel_l2 1.0e-03 / cos 0.999 |
| backward_gradients | backward_gradients.grad[center] | 256rays_100prims | cpu_f64->cpu_f32 | precision_baseline | 1.508e-03 | 2.504e-02 | 0.999687 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[normal] | 256rays_100prims | cpu_f64->cpu_f32 | precision_baseline | 1.095e-04 | 3.856e-02 | 0.999260 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[tangent_u] | 256rays_100prims | cpu_f64->cpu_f32 | precision_baseline | 2.138e-04 | 3.006e-02 | 0.999549 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[tangent_v] | 256rays_100prims | cpu_f64->cpu_f32 | precision_baseline | 7.298e-05 | 1.164e-02 | 0.999932 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[thickness] | 256rays_100prims | cpu_f64->cpu_f32 | precision_baseline | 8.318e-03 | 1.177e+00 | 0.440823 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[center] | 256rays_100prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 1.481e-03 | 2.553e-02 | 0.999675 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[normal] | 256rays_100prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 1.095e-04 | 4.059e-02 | 0.999178 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[tangent_u] | 256rays_100prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 2.138e-04 | 3.005e-02 | 0.999550 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[tangent_v] | 256rays_100prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 7.289e-05 | 1.162e-02 | 0.999933 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[thickness] | 256rays_100prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 4.814e-03 | 9.022e-01 | 0.756579 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[thickness] | 256rays_100prims | cpu_f32->xpu_f32 | port | 9.394e-03 | 8.812e-01 | 0.670435 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[center] | 1024rays_500prims | cpu_f64->cpu_f32 | precision_baseline | 3.517e-04 | 1.210e-02 | 0.999927 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[normal] | 1024rays_500prims | cpu_f64->cpu_f32 | precision_baseline | 2.720e-05 | 1.934e-02 | 0.999815 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[thickness] | 1024rays_500prims | cpu_f64->cpu_f32 | precision_baseline | 3.882e-03 | 2.948e-01 | 0.960557 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[center] | 1024rays_500prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 3.532e-04 | 1.235e-02 | 0.999924 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[normal] | 1024rays_500prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 2.722e-05 | 1.983e-02 | 0.999805 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[thickness] | 1024rays_500prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 4.030e-03 | 3.291e-01 | 0.952124 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[normal] | 1024rays_500prims | cpu_f32->xpu_f32 | port | 2.877e-05 | 1.729e-02 | 0.999851 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[thickness] | 1024rays_500prims | cpu_f32->xpu_f32 | port | 2.208e-03 | 1.282e-01 | 0.992016 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[center] | overlap_heavy | cpu_f64->cpu_f32 | precision_baseline | 2.188e-03 | 3.710e-02 | 0.999312 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[normal] | overlap_heavy | cpu_f64->cpu_f32 | precision_baseline | 5.042e-04 | 9.582e-02 | 0.995495 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[thickness] | overlap_heavy | cpu_f64->cpu_f32 | precision_baseline | 1.272e-02 | 4.619e-01 | 0.908242 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[center] | overlap_heavy | cpu_f64->xpu_f32 | target_f64_to_xpu | 1.210e-03 | 2.327e-02 | 0.999729 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[normal] | overlap_heavy | cpu_f64->xpu_f32 | target_f64_to_xpu | 1.436e-04 | 4.437e-02 | 0.999027 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[thickness] | overlap_heavy | cpu_f64->xpu_f32 | target_f64_to_xpu | 7.818e-03 | 3.401e-01 | 0.942855 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[center] | overlap_heavy | cpu_f32->xpu_f32 | port | 2.297e-03 | 3.658e-02 | 0.999333 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[normal] | overlap_heavy | cpu_f32->xpu_f32 | port | 4.433e-04 | 8.912e-02 | 0.996022 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[thickness] | overlap_heavy | cpu_f32->xpu_f32 | port | 1.436e-02 | 3.587e-01 | 0.933636 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[normal] | thin_thickness | cpu_f64->cpu_f32 | precision_baseline | 2.584e-05 | 1.102e-02 | 0.999943 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[thickness] | thin_thickness | cpu_f64->cpu_f32 | precision_baseline | 5.511e-03 | 1.779e-01 | 0.988089 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[center] | thin_thickness | cpu_f64->xpu_f32 | target_f64_to_xpu | 5.461e-04 | 1.395e-02 | 0.999904 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[normal] | thin_thickness | cpu_f64->xpu_f32 | target_f64_to_xpu | 1.086e-04 | 2.732e-02 | 0.999642 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[thickness] | thin_thickness | cpu_f64->xpu_f32 | target_f64_to_xpu | 3.126e-03 | 1.470e-01 | 0.993331 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[center] | thin_thickness | cpu_f32->xpu_f32 | port | 7.010e-04 | 1.699e-02 | 0.999860 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[normal] | thin_thickness | cpu_f32->xpu_f32 | port | 1.345e-04 | 3.193e-02 | 0.999526 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |
| backward_gradients | backward_gradients.grad[thickness] | thin_thickness | cpu_f32->xpu_f32 | port | 7.809e-03 | 2.946e-01 | 0.981725 | abs atol 1.0e-03 / rel_l2 1.0e-02 / cos 0.999 |

## Why an absolute target is missed: conditioning of thin primitives

float32 spacing at |t| ~ 2 is ~2.4e-7 while a thin primitive's support is only k_sigma*beta wide, so the panel/node coordinates are a *difference of order-1 numbers*. `node_coordinate_relative_error` below is `eps32 * max|mu_t| / min(beta)` over valid pairs: it is the fractional error a float32 node coordinate carries before any arithmetic.

| view | min_thickness | min_beta | max_abs_amplitude | support_half_width | node_coord_rel_error |
|---|---|---|---|---|---|
| 1ray_1prim | 2.000e-02 | 2.001e-02 | 1.511e+01 | 1.200e-01 | 5.953e-06 |
| 256rays_100prims | 1.000e-04 | 1.000e-04 | 3.638e+03 | 6.000e-04 | 3.565e-03 |
| 1024rays_500prims | 1.000e-04 | 1.000e-04 | 3.670e+03 | 6.000e-04 | 3.913e-03 |
| overlap_heavy | 1.000e-04 | 1.000e-04 | 3.521e+03 | 6.000e-04 | 3.885e-03 |
| thin_thickness | 1.250e-04 | 1.250e-04 | 2.104e+03 | 7.498e-04 | 2.395e-03 |

### Float32 conditioning of the thickness parameter (`grad[thickness]`)

The thickness gradient is the worst-conditioned parameter of the continuous parameterisation.  `h` enters the normal kernel only through the amplitude scale `1/h` and the support width `beta ~ h/|b_n|`; for a surface-like primitive (`h = H_SURFACE = 1e-4`) the *line integral* `tau = integral sigma dt` is independent of `h` to leading order, so `d(loss)/dh` is a small difference of large terms.  That is a property of the model, not of the device: it fails identically on the precision baseline (`cpu_f64->cpu_f32`, no XPU involved), so it is reported as FAIL/CAVEAT and not retuned away.

- worst `grad[thickness]` cosine over all views/pairs: **0.440823**, `rel L2` 1.177e+00 (view/pair `256rays_100prims / cpu_f64->cpu_f32`)
- at `1024rays_500prims` the cosine is 0.9606 (precision baseline), 0.9521 (cpu_f64->xpu_f32) and 0.9920 (port, cpu_f32->xpu_f32), rel L2 0.13-0.33

| view | pair | pair_group | max_abs | rel_l2 | cosine | passed |
|---|---|---|---|---|---|---|
| 1ray_1prim | cpu_f64->cpu_f32 | precision_baseline | 2.746e-06 | 7.768e-04 | 1.000e+00 | PASS |
| 1ray_1prim | cpu_f64->xpu_f32 | target_f64_to_xpu | 1.792e-06 | 5.070e-04 | 1.000e+00 | PASS |
| 1ray_1prim | cpu_f32->xpu_f32 | port | 9.537e-07 | 2.700e-04 | 1.000e+00 | PASS |
| 256rays_100prims | cpu_f64->cpu_f32 | precision_baseline | 8.318e-03 | 1.177e+00 | 4.408e-01 | FAIL |
| 256rays_100prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 4.814e-03 | 9.022e-01 | 7.566e-01 | FAIL |
| 256rays_100prims | cpu_f32->xpu_f32 | port | 9.394e-03 | 8.812e-01 | 6.704e-01 | FAIL |
| 1024rays_500prims | cpu_f64->cpu_f32 | precision_baseline | 3.882e-03 | 2.948e-01 | 9.606e-01 | FAIL |
| 1024rays_500prims | cpu_f64->xpu_f32 | target_f64_to_xpu | 4.030e-03 | 3.291e-01 | 9.521e-01 | FAIL |
| 1024rays_500prims | cpu_f32->xpu_f32 | port | 2.208e-03 | 1.282e-01 | 9.920e-01 | FAIL |
| overlap_heavy | cpu_f64->cpu_f32 | precision_baseline | 1.272e-02 | 4.619e-01 | 9.082e-01 | FAIL |
| overlap_heavy | cpu_f64->xpu_f32 | target_f64_to_xpu | 7.818e-03 | 3.401e-01 | 9.429e-01 | FAIL |
| overlap_heavy | cpu_f32->xpu_f32 | port | 1.436e-02 | 3.587e-01 | 9.336e-01 | FAIL |
| thin_thickness | cpu_f64->cpu_f32 | precision_baseline | 5.511e-03 | 1.779e-01 | 9.881e-01 | FAIL |
| thin_thickness | cpu_f64->xpu_f32 | target_f64_to_xpu | 3.126e-03 | 1.470e-01 | 9.933e-01 | FAIL |
| thin_thickness | cpu_f32->xpu_f32 | port | 7.809e-03 | 2.946e-01 | 9.817e-01 | FAIL |

**Recommendation for the V100/CUDA stage.** Keep `thickness` - and the other weak-gradient directions `normal` and `center` - in float64, or use a mixed-precision scheme that keeps the master parameters and the thickness-gradient accumulation in float64 while the forward render runs in float32 (the forward renderer outputs do track `cpu_f32` within the port tolerance).  Re-check `grad[thickness]` cosine on V100 before running the ContinuousThickness regime with float32-only gradients: a float32-only optimiser step on `thickness` is not justified by this parity table.


## Top-k selection stability (panel path keeps `max_active` primitives per ray)

| view | comparison | n_rays | rays_selection_differs | rays_weight_differs | max_abs_weight_diff |
|---|---|---|---|---|---|
| 1ray_1prim | cpu_f64_vs_cpu_f32 | 1 | 0 | 0 | 4.323e-07 |
| 1ray_1prim | cpu_f64_vs_xpu_f32 | 1 | 0 | 0 | 4.919e-07 |
| 256rays_100prims | cpu_f64_vs_cpu_f32 | 256 | 0 | 60 | 1.997e-04 |
| 256rays_100prims | cpu_f64_vs_xpu_f32 | 256 | 141 | 60 | 1.992e-04 |
| 1024rays_500prims | cpu_f64_vs_cpu_f32 | 1024 | 0 | 376 | 2.736e-04 |
| 1024rays_500prims | cpu_f64_vs_xpu_f32 | 1024 | 402 | 374 | 2.746e-04 |
| overlap_heavy | cpu_f64_vs_cpu_f32 | 256 | 0 | 63 | 2.048e-04 |
| overlap_heavy | cpu_f64_vs_xpu_f32 | 256 | 145 | 63 | 2.074e-04 |
| thin_thickness | cpu_f64_vs_cpu_f32 | 256 | 0 | 13 | 2.263e-04 |
| thin_thickness | cpu_f64_vs_xpu_f32 | 256 | 0 | 14 | 8.536e-05 |

`rays_selection_differs` counts rays whose top-k primitive *set* differs; the tie group of invalid primitives (all scored `-1`) can differ harmlessly, so `rays_weight_differs` (per-ray weight change above 1e-5) is the meaningful column.

The number of rays whose *weights* change on the XPU path differs from the `cpu_f64_vs_cpu_f32` count by at most 2 ray(s) per view `1ray_1prim` 0 vs 0 of 1, `256rays_100prims` 60 vs 60 of 256, `1024rays_500prims` 374 vs 376 of 1024, `overlap_heavy` 63 vs 63 of 256, `thin_thickness` 14 vs 13 of 256.  The extra top-k set differences on the XPU path therefore do not change which primitives contribute: they are tie-group changes among invalid primitives.  The weight changes that do occur have the same size on both comparisons and are float32 rounding of the panel terms.

## Failure classification: dtype-limited vs device-added

Every failing (operator, field, view) cell is classified by which pairs fail. `dtype_limited` means `cpu_f64->cpu_f32` already misses the target (float32, not the XPU device, is the limit); `device_added` means only the XPU pair misses it; `device_only` means the two float32 runs disagree.  Backward (gradient) cells are included (field `backward_gradients.grad[...]`).

- cells inside tolerance on all three pairs: 207
- dtype-limited cells: 26
- device-added cells: 2
- device-only cells: 0

| operator | field | view | class | pass_cpu_f64_cpu_f32 | pass_cpu_f64_xpu_f32 | pass_cpu_f32_xpu_f32 |
|---|---|---|---|---|---|---|
| alpha | alpha.alpha_panel | 1024rays_500prims | dtype_limited | FAIL | FAIL | FAIL |
| alpha | alpha.alpha_panel | 256rays_100prims | dtype_limited | FAIL | FAIL | FAIL |
| alpha | alpha.alpha_panel | overlap_heavy | dtype_limited | FAIL | FAIL | FAIL |
| alpha | alpha.alpha_panel | thin_thickness | dtype_limited | FAIL | FAIL | FAIL |
| backward_gradients | backward_gradients.grad[center] | 1024rays_500prims | dtype_limited | FAIL | FAIL | PASS |
| backward_gradients | backward_gradients.grad[center] | 256rays_100prims | dtype_limited | FAIL | FAIL | PASS |
| backward_gradients | backward_gradients.grad[center] | overlap_heavy | dtype_limited | FAIL | FAIL | FAIL |
| backward_gradients | backward_gradients.grad[center] | thin_thickness | device_added | PASS | FAIL | FAIL |
| backward_gradients | backward_gradients.grad[normal] | 1024rays_500prims | dtype_limited | FAIL | FAIL | FAIL |
| backward_gradients | backward_gradients.grad[normal] | 256rays_100prims | dtype_limited | FAIL | FAIL | PASS |
| backward_gradients | backward_gradients.grad[normal] | overlap_heavy | dtype_limited | FAIL | FAIL | FAIL |
| backward_gradients | backward_gradients.grad[normal] | thin_thickness | dtype_limited | FAIL | FAIL | FAIL |
| backward_gradients | backward_gradients.grad[tangent_u] | 256rays_100prims | dtype_limited | FAIL | FAIL | PASS |
| backward_gradients | backward_gradients.grad[tangent_v] | 256rays_100prims | dtype_limited | FAIL | FAIL | PASS |
| backward_gradients | backward_gradients.grad[thickness] | 1024rays_500prims | dtype_limited | FAIL | FAIL | FAIL |
| backward_gradients | backward_gradients.grad[thickness] | 256rays_100prims | dtype_limited | FAIL | FAIL | FAIL |
| backward_gradients | backward_gradients.grad[thickness] | overlap_heavy | dtype_limited | FAIL | FAIL | FAIL |
| backward_gradients | backward_gradients.grad[thickness] | thin_thickness | dtype_limited | FAIL | FAIL | FAIL |
| color | color.color | 1024rays_500prims | dtype_limited | FAIL | FAIL | FAIL |
| color | color.color | 256rays_100prims | dtype_limited | FAIL | FAIL | FAIL |
| color | color.color | overlap_heavy | dtype_limited | FAIL | FAIL | FAIL |
| color | color.color | thin_thickness | dtype_limited | FAIL | PASS | FAIL |
| continuous_density | continuous_density.rho_nodes | 1024rays_500prims | dtype_limited | FAIL | FAIL | FAIL |
| continuous_density | continuous_density.rho_nodes | 256rays_100prims | dtype_limited | FAIL | FAIL | FAIL |
| continuous_density | continuous_density.rho_nodes | overlap_heavy | dtype_limited | FAIL | FAIL | FAIL |
| continuous_density | continuous_density.rho_nodes | thin_thickness | dtype_limited | FAIL | FAIL | PASS |
| normal | normal.normal | 256rays_100prims | device_added | PASS | FAIL | FAIL |
| normal | normal.normal | overlap_heavy | dtype_limited | FAIL | FAIL | PASS |

## Internals called (no duplicated formulas)

| operator | internals |
|---|---|
| local_coordinates | `torch.einsum` of the node points onto `tangent_u` / `tangent_v` / `normal` |
| continuous_density | `render_core.sigma_at` (1-D sigma) and the documented 3-D density form for rho |
| ray_parameters | `continuous_renderer._ray_parameters` (private, called directly) |
| optical_depth | `render_core.interval_optical_depth` (per-primitive interval) |
| panel6_quadrature | `continuous_renderer._scheme_breakpoints` (private) + `render_core.gauss_legendre_torch` + `render_core.interval_optical_depth` + `render_core.sigma_at`; validated against the renderer's own `weights` |
| alpha | `continuous_renderer._alpha_from_depth` (private) on the primitive and panel optical depths |
| color / depth_moment / normal / loss | `continuous_renderer.render_rays_continuous` output + the loss functional below |
| backward_gradients | autograd through `render_rays_continuous`; all nine `PARITY_GRAD_TARGETS` |

`ray_parameters` fields compared: mu_t, beta, q_min, footprint, amplitude, cos_angle, lo, hi, panel_lo, panel_hi, valid.
Excluded by design: q2, h_eff (`q2` carries `h^-2` ~ 1e8, so one float32 ulp there is ~8 and an absolute comparison would measure the scale, not the accuracy).

Loss functional (identical targets on every backend, from `configs/exp44.yaml`):
`loss = w_c*mean((color-t_c)^2) + w_a*mean((alpha-t_a)^2) + w_d*mean((depth_e-t_d)^2) + w_n*mean((normal-t_n)^2)`.

## Reproducibility

- config: `configs\exp44.yaml` (full copy embedded in `parity_summary.json`)
- command: `.venv/Scripts/python.exe -m experiments.exp44_xpu_op_parity --config configs/exp44.yaml`
- elapsed wall clock: 25.0s (includes host<->device copies and the synchronous CPU float64 oracle; this is not a performance result)
