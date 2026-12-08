"""Tests for the v0.2 modules: depth conventions, budget policies, budgeted
renderer, factor scenes and the timing/replay helpers."""

from __future__ import annotations

import numpy as np
import pytest

from eggs_proto.budget_policy import (
    BudgetPolicy,
    make_policy,
    selection_stats,
    target_count,
)
from eggs_proto.budget_renderer import BudgetedRenderer, render_group
from eggs_proto.depth_conventions import (
    NATIVE_CONVENTION,
    DepthConvention,
    compute_depth_metrics,
    convention_supported,
    depth_convention_table,
    depth_from_center_proxy,
    depth_pair_from_output,
    resolve_depth,
    oracle_center_proxy_target,
)
from eggs_proto.factor_scenes import FACTOR_CLASSES, factor_palette, factor_scene_1d, factor_scene_2d
from eggs_proto.replay_io import ReplayFormatError, validate_replay
from eggs_proto.scene_gen import make_gaussian, make_surfel
from eggs_proto.render_core import RayBatch, RenderConfig, render_rays
from eggs_proto.types import Ray, Scene


def _cfg(**kwargs) -> RenderConfig:
    params = dict(gl_nodes=6, ray_chunk=64, dtype="float64")
    params.update(kwargs)
    return RenderConfig(**params)


def _toy_scene() -> Scene:
    g1 = make_gaussian((0.0, 0.0, 1.8), 0.12, 0.6, (0.8, 0.2, 0.2), 0)
    g2 = make_gaussian((0.0, 0.0, 2.0), 0.12, 0.5, (0.2, 0.4, 0.9), 1)
    ray = Ray(origin=np.zeros(3), direction=np.array([0.0, 0.0, 1.0]), near=0.05, far=20.0, pixel_id=(0, 0))
    scene = Scene(gaussians_3d=[g1, g2], rays=[ray])
    scene.assign_ids()
    return scene


# --------------------------------------------------------------------------- #
# depth conventions
# --------------------------------------------------------------------------- #
def test_depth_convention_support_table():
    for mode in ("fast", "oracle", "adaptive"):
        assert convention_supported(mode, DepthConvention.CENTER_PROXY)
    assert not convention_supported("fast", DepthConvention.EMISSION_MOMENT)
    assert convention_supported("oracle", DepthConvention.EMISSION_MOMENT)
    assert NATIVE_CONVENTION["fast"] is DepthConvention.CENTER_PROXY
    rows = depth_convention_table()
    assert len(rows) == 6


def test_depth_from_center_proxy_is_weighted_mean():
    weights = np.array([0.5, 0.25, 0.25])
    centres = np.array([1.0, 2.0, 4.0])
    assert abs(depth_from_center_proxy(weights, centres) - 2.0) < 1e-12
    assert depth_from_center_proxy(np.zeros(3), centres) == 0.0
    with pytest.raises(ValueError):
        depth_from_center_proxy(np.zeros(2), centres)


def test_render_output_exposes_both_depths():
    cfg = _cfg()
    scene = _toy_scene()
    batch = RayBatch.from_rays(scene.rays, cfg)
    fast = render_rays(scene, batch, "fast", cfg)
    oracle = render_rays(scene, batch, "oracle", cfg)
    # every renderer provides CENTER_PROXY
    for out in (fast, oracle):
        assert out.depth_center is not None
        assert resolve_depth(out, DepthConvention.CENTER_PROXY).shape == (1,)
    # EMISSION_MOMENT only where it is well defined
    fast_pair = depth_pair_from_output(fast, "fast")
    oracle_pair = depth_pair_from_output(oracle, "oracle")
    assert np.isnan(fast_pair.emission_moment[0])
    assert np.isfinite(oracle_pair.emission_moment[0])
    # CENTER_PROXY must agree between the two renderers on a single-volume scene
    single = Scene(gaussians_3d=[scene.gaussians_3d[0]], rays=scene.rays)
    single.assign_ids()
    fast1 = render_rays(single, batch, "fast", cfg)
    oracle1 = render_rays(single, batch, "oracle", cfg)
    dc_fast = resolve_depth(fast1, DepthConvention.CENTER_PROXY)[0]
    dc_oracle = resolve_depth(oracle1, DepthConvention.CENTER_PROXY)[0]
    assert abs(dc_fast - dc_oracle) < 1e-4


def test_compute_depth_metrics_marks_nan_convention():
    pred = np.array([1.0, 2.0, np.nan])
    target = np.array([1.0, 2.5, 3.0])
    metrics = compute_depth_metrics(pred, target, DepthConvention.CENTER_PROXY)
    assert metrics["n"] == 2
    assert abs(metrics["depth_mae"] - 0.25) < 1e-12
    empty = compute_depth_metrics(np.array([np.nan]), np.array([1.0]), DepthConvention.EMISSION_MOMENT)
    assert empty["n"] == 0 and np.isnan(empty["depth_mae"])


def test_oracle_center_proxy_matches_manual_weighting():
    cfg = _cfg()
    scene = _toy_scene()
    batch = RayBatch.from_rays(scene.rays, cfg)
    target = oracle_center_proxy_target(scene, batch, cfg)
    oracle = render_rays(scene, batch, "oracle", cfg)
    weights = oracle.weights.numpy()[0]
    centre_depths = np.array(
        [g.ray_parameters(scene.rays[0]).mean_t for g in scene.gaussians_3d]
    )
    expected = depth_from_center_proxy(weights, centre_depths)
    assert abs(target[0] - expected) < 1e-9


# --------------------------------------------------------------------------- #
# budget policies
# --------------------------------------------------------------------------- #
def test_budget_count_control():
    rng = np.random.default_rng(0)
    risk = rng.uniform(size=1000)
    valid = np.ones(1000, dtype=bool)
    for fraction in (0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
        policy = make_policy("GlobalTopRisk", budget_fraction=fraction)
        mask = policy.select_exact_rays(risk, valid)
        assert mask.sum() == target_count(1000, fraction)
        assert abs(mask.mean() - fraction) <= 0.01


def test_global_top_risk_picks_highest():
    risk = np.array([0.1, 0.9, 0.5, 0.2])
    policy = make_policy("GlobalTopRisk", budget_fraction=0.5)
    mask = policy.select_exact_rays(risk)
    assert list(np.where(mask)[0]) == [1, 2]


def test_random_budget_uses_same_count_and_is_seeded():
    risk = np.zeros(200)
    policy = make_policy("RandomBudget", budget_fraction=0.1, seed=3)
    mask_a = policy.select_exact_rays(risk, rng=np.random.default_rng(3))
    mask_b = policy.select_exact_rays(risk, rng=np.random.default_rng(3))
    assert mask_a.sum() == 20
    assert np.array_equal(mask_a, mask_b)


def test_per_image_top_risk_respects_quotas():
    risk = np.concatenate([np.full(10, 0.01), np.full(10, 0.9)])
    image_ids = np.concatenate([np.zeros(10, dtype=int), np.ones(10, dtype=int)])
    policy = make_policy("PerImageTopRisk", budget_fraction=0.2)
    mask = policy.select_exact_rays(risk, image_ids=image_ids)
    assert mask[:10].sum() == 2 and mask[10:].sum() == 2
    global_policy = make_policy("GlobalTopRisk", budget_fraction=0.2)
    global_mask = global_policy.select_exact_rays(risk, image_ids=image_ids)
    assert global_mask[10:].sum() == 4 and global_mask[:10].sum() == 0


def test_uniform_depth_budget_is_not_risk_based():
    risk = np.zeros(10)
    risk[5] = 1.0  # single extremely risky ray in the middle of the depth range
    depth = np.linspace(1.0, 3.0, 10)
    policy = make_policy("UniformDepthBudget", budget_fraction=0.3)
    mask = policy.select_exact_rays(risk, depth=depth)
    assert mask.sum() == 3
    assert not mask[5], "uniform-depth budget must ignore the risk peak"


def test_global_threshold_has_no_count_control():
    risk = np.array([0.001, 0.05, 0.2, 0.5])
    policy = make_policy("GlobalThreshold", budget_fraction=0.5, risk_threshold=0.1)
    mask = policy.select_exact_rays(risk)
    assert mask.sum() == 2
    assert not policy.is_budget_controlled


def test_selection_stats():
    mask = np.array([1, 1, 0, 1], dtype=bool)
    positives = np.array([1, 0, 0, 1], dtype=bool)
    stats = selection_stats(mask, positives)
    assert abs(stats["precision"] - 2 / 3) < 1e-12
    assert abs(stats["recall"] - 1.0) < 1e-12


# --------------------------------------------------------------------------- #
# budgeted renderer
# --------------------------------------------------------------------------- #
def test_budgeted_renderer_exact_fraction_and_merge():
    cfg = _cfg()
    scene = _toy_scene()
    batch = RayBatch.from_rays(scene.rays, cfg)
    policy = make_policy("GlobalTopRisk", budget_fraction=0.0)
    renderer = BudgetedRenderer(cfg, policy, measure_timings=True)
    out = renderer.render_batch(scene, batch)
    assert out.exact_mask.sum() == 0
    fast = render_rays(scene, batch, "fast", cfg)
    oracle = render_rays(scene, batch, "oracle", cfg)
    assert np.allclose(out.color.numpy(), fast.color.numpy())
    assert out.timings["total_seconds"] > 0.0

    policy = make_policy("GlobalTopRisk", budget_fraction=1.0)
    out_full = BudgetedRenderer(cfg, policy, measure_timings=True).render_batch(scene, batch)
    assert out_full.exact_mask.all()
    assert np.allclose(out_full.color.numpy(), oracle.color.numpy(), atol=1e-9)
    assert np.allclose(out_full.depth.numpy(), oracle.depth.numpy(), atol=1e-9)
    assert np.isnan(out.depth_emission.numpy()[0])  # fast-only ray has no emission moment


def test_budgeted_renderer_brute_force_matches_masks():
    cfg = _cfg()
    scene = _toy_scene()
    batch = RayBatch.from_rays(scene.rays, cfg)
    policy = make_policy("GlobalTopRisk", budget_fraction=0.5)
    out = BudgetedRenderer(cfg, policy).render_batch(scene, batch)
    fast = render_rays(scene, batch, "fast", cfg)
    oracle = render_rays(scene, batch, "oracle", cfg)
    mask = out.exact_mask
    assert mask.sum() == target_count(batch.n_rays, 0.5)
    expected = fast.color.numpy().copy()
    expected[mask] = oracle.color.numpy()[mask]
    assert np.allclose(out.color.numpy(), expected, atol=1e-9)
    # accounting: only the exact rays report quadrature samples
    oracle_samples = oracle.n_samples.numpy()[mask].sum()
    assert out.n_samples.numpy().sum() == oracle_samples


def test_render_group_per_image_budget():
    cfg = _cfg()
    # two "images" of 4 rays each so per-image quotas are well defined
    from eggs_proto.types import Ray

    def make_scene():
        scene = _toy_scene()
        rays = [
            Ray(origin=np.zeros(3), direction=np.array([d, 0.0, 1.0]), near=0.05, far=20.0, pixel_id=(0, i))
            for i, d in enumerate((-0.05, 0.0, 0.05, 0.1))
        ]
        scene.rays = rays
        return scene

    scenes = [make_scene(), make_scene()]
    policy = make_policy("PerImageTopRisk", budget_fraction=0.5)
    results, meta = render_group(scenes, cfg, policy)
    assert len(results) == 2
    assert meta["exact_fraction"] == pytest.approx(0.5, abs=0.01)
    for res in results:
        assert res.exact_mask.sum() == 2


# --------------------------------------------------------------------------- #
# factor scenes
# --------------------------------------------------------------------------- #
def test_factor_families_exist_and_share_palette():
    for cls in FACTOR_CLASSES:
        scene = factor_scene_1d(cls, 0)
        assert scene.metadata["class"] == cls
        assert len(scene.rays) == 1
    palette = factor_palette(0)
    for cls in FACTOR_CLASSES:
        scene = factor_scene_1d(cls, 0)
        assert scene.metadata["palette"]["c1"] == palette.c1.tolist()
        assert scene.metadata["palette"]["scale"] == palette.scale


def test_factor_families_have_administered_factors():
    single = factor_scene_1d("single_volume", 1)
    sep = factor_scene_1d("separated_volumes", 1)
    ovl = factor_scene_1d("volume_volume_overlap", 1)
    ev = factor_scene_1d("event_inside_volume", 1)
    surf = factor_scene_1d("surface_only", 1)
    full = factor_scene_1d("full_mixed", 1)
    assert len(single.gaussians_3d) == 1 and not single.surfels_2d
    assert len(sep.gaussians_3d) == 2
    assert len(ovl.gaussians_3d) == 2
    assert len(ev.gaussians_3d) == 1 and len(ev.surfels_2d) == 1
    assert not surf.gaussians_3d and len(surf.surfels_2d) == 1
    assert len(full.gaussians_3d) == 2 and len(full.surfels_2d) == 1
    # separated volumes: no interval overlap; overlapping family: overlap > 0
    from eggs_proto.overlap_graph import build_ray_intervals, overlap_ratio

    ray = sep.rays[0]
    assert overlap_ratio(build_ray_intervals(sep, ray)) == 0.0
    assert overlap_ratio(build_ray_intervals(ovl, ray)) == 1.0
    # event inside the volume support
    ev_interval = ev.gaussians_3d[0].depth_interval(ev.rays[0])
    assert ev_interval is not None
    event_t = ev.surfels_2d[0].intersect_ray(ray).t
    assert ev_interval[0] < event_t < ev_interval[1]


def test_factor_scene_2d_matches_camera_rays():
    from eggs_proto.camera import Camera

    camera = Camera(np.zeros(3), np.array([0.0, 0.0, 2.0]), 8, 8, fov_deg=40.0, near=0.05, far=50.0)
    scene = factor_scene_2d("full_mixed", 3, camera)
    assert len(scene.rays) == 64
    assert scene.metadata["resolution"] == [8, 8]


# --------------------------------------------------------------------------- #
# replay schema
# --------------------------------------------------------------------------- #
def test_replay_schema_validation():
    rng = np.random.default_rng(0)
    n = 4
    means = rng.uniform(-1, 1, size=(n, 3))
    covariances = np.tile(np.eye(3) * 0.01, (n, 1, 1))
    payload = {
        "means": means,
        "covariances": covariances,
        "opacities": rng.uniform(0, 1, size=n),
        "colors": rng.uniform(0, 1, size=(n, 3)),
        "camera_origins": np.zeros((1, 3)),
        "camera_directions": np.tile(np.array([0.0, 0.0, 1.0]), (1, 2, 2, 1)),
    }
    summary = validate_replay(payload)
    assert summary["n_gaussians"] == n
    with pytest.raises(ReplayFormatError):
        validate_replay({k: payload[k] for k in ("means",)})
    bad = dict(payload)
    bad["opacities"] = np.full(n, 1.5)
    with pytest.raises(ReplayFormatError):
        validate_replay(bad)
