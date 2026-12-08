Unified replay schema for real-primitive playback (Phase 12).

The v0.2 manual requires a *real* primitive dump (EGGS / 2DGS / 3DGS output).
None is available in this workspace, so Phase 12 can only define the schema,
validate it and record that the replay was **not** completed.  No toy scene is
allowed to stand in for a real replay.

Schema (``.npz``)
-----------------
============================  ==========  ==================================================
key                           shape       meaning
============================  ==========  ==================================================
``means``                     [N, 3]      Gaussian centres (world space, float64)
``covariances``               [N, 3, 3]   positive-definite covariance matrices
``opacities``                 [N]         in [0, 1] (central-ray alpha convention)
``colors``                    [N, 3]      RGB in [0, 1]
``surfel_centers``            [S, 3]      optional surfels
``surfel_normals``            [S, 3]      optional
``surfel_scales``             [S, 2]      optional (scale_u, scale_v)
``surfel_opacities``          [S]         optional
``surfel_colors``             [S, 3]      optional
``camera_origins``            [M, 3]      one origin per camera
``camera_directions``         [M, H, W, 3] per-pixel ray directions, unit norm
``camera_near`` / ``camera_far``  [M]      ray range
``target_images``             [M, H, W, 3] optional ground truth
``meta``                      scalar      JSON string with provenance (dataset, scene, source)
============================  ==========  ==================================================
