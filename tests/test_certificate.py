"""Phase 0 numerical tests: overlap graph, risk certificate, metrics."""

from __future__ import annotations

import numpy as np
import pytest

from eggs_proto.metrics import bootstrap_ci, chamfer_distance, popping_score, spearman
from eggs_proto.overlap_graph import build_ray_intervals, components, overlap_ratio
from eggs_proto.render_core import RayBatch, RenderConfig, render_rays
from eggs_proto.risk_certificate import (
    certificate_report,
    coverage_by_bin,
    pairwise_swap_bound,
    ray_risk_score,
)
from eggs_proto.scene_gen import make_gaussian, make_surfel
from eggs_proto.types import OverlapEdge, Ray, Scene


def test_pairwise_swap_bound_formula():
    bound = pairwise_swap_bound(0.5, 0.4, np.array([1, 0, 0]), np.array([0, 1, 0]), 0.8)
    expected = 0.8 * 0.5 * 0.4 * np.sqrt(2)
    assert abs(bound - expected) < 1e-12
    assert pairwise_swap_bound(0.5, 0.4, np.zeros(3), np.ones(3), 0.0) == 0.0
    # monotone in the normalised overlap
    assert pairwise_swap_bound(0.5, 0.4, np.array([1, 0, 0]), np.zeros(3), 0.8, norm_overlap=1.0) > bound


def test_ray_risk_scoring():
    edges = [
        OverlapEdge(0, 1, 0.1, 0.5, 0.2, 0.3),
        OverlapEdge(1, 2, 0.05, 0.2, 0.1, 0.1),
    ]
    assert abs(ray_risk_score(edges) - 0.4) < 1e-12
    empty = ray_risk_score([])
    assert empty == 0.0


def test_components_sweep_matches_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(10):
        n = 6
        starts = np.sort(rng.uniform(0, 10, n))
        widths = rng.uniform(0.1, 2.0, n)
        intervals = []
        for i in range(n):
            g = make_gaussian((0.0, 0.0, 2.0), 0.1, 0.5, (1, 0, 0), i)
            intervals.append(
                type(
                    "I",
                    (),
                    {
                        "lo": float(starts[i]),
                        "hi": float(starts[i] + widths[i]),
                        "primitive_id": i,
                        "width": float(widths[i]),
                    },
                )()
            )
        groups = components(intervals)  # type: ignore[arg-type]
        # brute force connected components
        adj = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if min(intervals[i].hi, intervals[j].hi) > max(intervals[i].lo, intervals[j].lo):
                    adj[i, j] = True
        reach = adj.copy()
        for _ in range(n):
            reach = reach | (reach @ reach)
        reach = reach | np.eye(n, dtype=bool)
        expected = sorted(
            tuple(sorted(np.where(reach[i])[0].tolist())) for i in range(n)
        )
        expected_groups = sorted({g for g in expected})
        grouped = sorted(
            tuple(sorted(item.primitive_id for item in g)) for g in groups
        )
        assert grouped == expected_groups


def test_overlap_ratio_extremes():
    ray = Ray(origin=np.zeros(3), direction=np.array([0, 0, 1.0]), near=0.05, far=20.0)
    gs = [make_gaussian((0.0, 0.0, 2.0), 0.1, 0.5, (1, 0, 0), 0)]
    scene = Scene(gaussians_3d=gs, rays=[ray])
    assert overlap_ratio(build_ray_intervals(scene, ray)) == 0.0
    gs = [make_gaussian((0.0, 0.0, 2.0 + 0.0001 * i), 0.1, 0.5, (i / 3, 0, 0), i) for i in range(3)]
    scene = Scene(gaussians_3d=gs, rays=[ray])
    assert overlap_ratio(build_ray_intervals(scene, ray)) == 1.0


def _toy_risk_data():
    rng = np.random.default_rng(0)
    risk = np.abs(rng.normal(size=200)) * 0.1
    error = risk * rng.uniform(0.2, 2.0, size=200)
    return risk, error


def test_certificate_report_fields():
    risk, error = _toy_risk_data()
    report = certificate_report(risk, error, seed=0)
    assert report.n == 200
    assert 0.0 <= report.coverage <= 1.0
    assert np.isfinite(report.spearman)
    assert report.spearman > 0.5  # constructed correlation must be detected
    data = report.to_dict()
    assert set(("coverage", "underestimate_ratio", "spearman")) <= set(data)


def test_coverage_by_bin():
    risk, error = _toy_risk_data()
    bins = coverage_by_bin(risk, error, quantiles=4)
    assert len(bins) >= 2
    assert bins[0]["risk_lo"] <= bins[-1]["risk_hi"]
    for row in bins:
        assert 0.0 <= row["coverage"] <= 1.0


def test_render_risk_zero_without_overlap():
    cfg = RenderConfig()
    gs = [make_gaussian((0.0, 0.0, 1.5 + 0.8 * i), 0.1, 0.6, (1, 0, 0), i) for i in range(2)]
    ray = Ray(origin=np.zeros(3), direction=np.array([0, 0, 1.0]), near=0.05, far=20.0, pixel_id=(0, 0))
    scene = Scene(gaussians_3d=gs, rays=[ray])
    out = render_rays(scene, RayBatch.from_rays([ray], cfg), "adaptive", cfg)
    assert float(out.risk[0]) < 1e-12
    assert not bool(out.expensive[0])


def test_metrics_helpers():
    a = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    b = a + 0.1
    dframes = [a, b, a]
    score = popping_score(dframes)
    assert score["mean"] > 0.0 and score["max"] >= score["mean"]
    assert chamfer_distance(np.zeros((3, 3)), np.zeros((4, 3))) >= 0.0
    mean, lo, hi = bootstrap_ci(np.array([1.0, 2.0, 3.0, 4.0]))
    assert lo <= mean <= hi
    assert spearman(np.arange(10), np.arange(10)) > 0.99
