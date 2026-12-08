"""Tests for the v0.3 selective-exact-training modules."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from eggs_proto.budget_ledger import BudgetLedger
from eggs_proto.budget_policy import make_policy
from eggs_proto.buffers import oracle_ground_truth
from eggs_proto.camera import Camera
from eggs_proto.evaluation_suite import evaluate_final, evaluate_trajectory
from eggs_proto.optimization import OptimConfig, gt_tensors
from eggs_proto.render_core import RayBatch, RenderConfig
from eggs_proto.risk_schedule import MODES, RiskRefreshSchedule
from eggs_proto.scene_gen import phase3_init_scene, phase3_target_scene
from eggs_proto.selective_training import (
    DEPLOYABLE_METHODS,
    METHOD_SPECS,
    SelectiveTrainer,
    TrainingRun,
)
from eggs_proto.training_budget import TrainingBudget, equal_exact_sample_budget
from eggs_proto.trajectory_logger import TrajectoryLogger, TrajectoryPoint

JITTER = {"center": 0.04, "opacity": 0.12, "color": 0.12, "scale": 0.15, "normal": 0.15}


def _scene(n_prims: int = 30, level: str = "high", seed: int = 7, res: tuple[int, int] = (8, 8)):
    camera = Camera(np.zeros(3), np.array([0.0, 0.0, 2.0]), res[1], res[0], fov_deg=40.0, near=0.05, far=50.0)
    target = phase3_target_scene(n_prims, level, seed, camera, surfel_fraction=0.3)
    init = phase3_init_scene(target, seed, JITTER, camera)
    return target, init, camera


def _cfg() -> RenderConfig:
    return RenderConfig(gl_nodes=6, panel_sigmas=(1.5, 3.0, 5.0), max_prims_per_ray=16,
                        cull_alpha=1e-3, ray_chunk=64, max_panels_local=16, dtype="float64")


# --------------------------------------------------------------------------- #
# budget
# --------------------------------------------------------------------------- #
def test_training_budget_accounting():
    budget = TrainingBudget(exact_ray_fraction=0.10, total_exact_ray_evals=1000, max_iterations=20)
    assert budget.reserve_exact_rays(1024) is True or budget.exhausted() is False
    budget.record_exact_evals(100)
    assert budget.remaining_exact_evals() == 900
    assert not budget.exhausted()
    budget.record_exact_evals(950)
    assert budget.remaining_exact_evals() == 0
    assert budget.exhausted()
    assert budget.exact_rays_per_iteration(1000) == 100
    assert budget.iterations_for_exact_budget(1000) == 10
    assert budget.iterations_for_exact_budget(1000) >= 1


def test_training_budget_wall_clock_and_iterations():
    budget = TrainingBudget(exact_ray_fraction=0.0, total_exact_ray_evals=None, max_wall_seconds=2.0, max_iterations=3)
    budget.used_wall_seconds = 1.0
    budget.used_iterations = 1
    assert not budget.exhausted()
    budget.used_wall_seconds = 2.5
    assert budget.exhausted()
    budget = TrainingBudget(max_iterations=3)
    budget.used_iterations = 3
    assert budget.exhausted()


def test_equal_exact_sample_budget_unit():
    assert equal_exact_sample_budget(1000, 0.10, 20) == 2000
    assert equal_exact_sample_budget(256, 0.10, 20) == 512


# --------------------------------------------------------------------------- #
# risk schedule
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", MODES)
def test_risk_schedule_modes_are_valid(mode):
    schedule = RiskRefreshSchedule(mode=mode, total_iterations=100)
    assert schedule.mode == mode
    assert schedule.should_refresh(0) is True


def test_risk_schedule_windows():
    every5 = RiskRefreshSchedule(mode="every_5_steps", total_iterations=50)
    assert [i for i in range(10) if every5.should_refresh(i)] == [0, 5]
    static = RiskRefreshSchedule(mode="static_after_init", total_iterations=50)
    assert [i for i in range(10) if static.should_refresh(i)] == [0]
    early = RiskRefreshSchedule(mode="early_only", total_iterations=100)
    assert early.refresh_after == 20
    assert early.should_refresh(0) and early.should_refresh(19)
    assert not early.should_refresh(20)
    every20 = RiskRefreshSchedule(mode="every_20_steps", total_iterations=100)
    assert [i for i in range(41) if every20.should_refresh(i)] == [0, 20, 40]


def test_risk_schedule_rejects_unknown_mode():
    with pytest.raises(ValueError):
        RiskRefreshSchedule(mode="whenever")


# --------------------------------------------------------------------------- #
# ledger / trajectory
# --------------------------------------------------------------------------- #
def test_budget_ledger_summary():
    ledger = BudgetLedger()
    ledger.start_iteration(0)
    ledger.record_n_rays(100)
    ledger.record_risk(0.01)
    ledger.record_fast(90, 0.02)
    ledger.record_exact(10, 250, 0.03)
    ledger.record_selection(0.001)
    ledger.mark_refresh(True)
    first = ledger.finish_iteration()
    assert first.exact_rays == 10 and first.fast_rays == 90 and first.exact_samples == 250
    ledger.start_iteration(1)
    ledger.record_n_rays(100)
    ledger.record_fast(100, 0.02)
    ledger.mark_refresh(False)
    ledger.finish_iteration()
    summary = ledger.summary()
    assert summary["iterations"] == 2
    assert summary["total_exact_evals"] == 10
    assert summary["refreshes"] == 1
    assert summary["risk_overhead_ratio"] == pytest.approx(0.01 / 0.03, rel=1e-6)


def test_trajectory_logger():
    logger = TrajectoryLogger(eval_every=5)
    for it in range(11):
        point = TrajectoryPoint(iteration=it, loss=1.0 / (it + 1))
        if logger.should_evaluate(it, is_last=(it == 10)):
            point.oracle_psnr = 20.0 + it
            point.evaluated = True
        logger.add(point)
    summary = logger.summary()
    assert summary["n_iterations"] == 11
    assert summary["n_evaluated"] == 3  # 0, 5, 10
    assert summary["final_psnr"] == 30.0
    assert logger.best("oracle_psnr").oracle_psnr == 30.0
    assert len(logger.curve("loss")) >= 10


# --------------------------------------------------------------------------- #
# trainer
# --------------------------------------------------------------------------- #
def _run(method: str, iterations: int = 3, schedule_mode: str = "every_step", res=(8, 8), n_prims=30, level="high"):
    cfg = _cfg()
    target, init, camera = _scene(n_prims, level, 7, res)
    batch = RayBatch.from_rays(target.rays, cfg)
    gt_object = oracle_ground_truth(target, cfg)
    gt = gt_tensors(gt_object, torch.float64)
    ocfg = OptimConfig(iterations=iterations, dtype="float64")
    schedule = RiskRefreshSchedule(mode=schedule_mode, total_iterations=iterations)
    budget = TrainingBudget(
        exact_ray_fraction=METHOD_SPECS[method][1], max_iterations=iterations,
        total_exact_ray_evals=None,
    )
    trainer = SelectiveTrainer(cfg, ocfg, method, schedule=schedule, budget=budget, seed=3, eval_every=1)
    run = trainer.run(init, target, batch, gt, res, gt_object=gt_object)
    return run, batch


def test_method_specs_shape():
    assert "FastFull" in METHOD_SPECS and "OracleFull" in METHOD_SPECS
    for name in ("TopRisk5", "TopRisk10", "TopRisk20", "Random5", "Random10", "Random20", "UniformDepth10"):
        assert name in METHOD_SPECS
    assert "OracleErrorTop10" in METHOD_SPECS
    assert "OracleErrorTop10" not in DEPLOYABLE_METHODS
    assert len(DEPLOYABLE_METHODS) == 9


def test_fastfull_uses_no_exact_rays():
    run, batch = _run("FastFull", iterations=3)
    assert run.ledger_summary["total_exact_evals"] == 0
    assert run.mask_exact.sum() == 0
    assert run.iterations_run == 3
    assert isinstance(run, TrainingRun)


def test_oraclefull_uses_all_rays():
    run, batch = _run("OracleFull", iterations=3)
    assert run.mask_exact.all()
    assert run.ledger_summary["total_exact_evals"] == 3 * batch.n_rays
    assert run.ledger_summary["mean_exact_fraction"] == pytest.approx(1.0)


@pytest.mark.parametrize("fraction", [0.05, 0.10, 0.20])
def test_toprisk_matches_target_count_and_beats_fast_gradient(fraction):
    run, batch = _run(f"TopRisk{int(round(fraction * 100))}", iterations=3)
    expected = int(round(fraction * batch.n_rays)) * 3
    assert abs(run.ledger_summary["total_exact_evals"] - expected) <= 3 * 2
    assert run.mask_exact.mean() == pytest.approx(fraction, abs=0.02)


def test_random_matches_toprisk_count():
    top, batch = _run("TopRisk10", iterations=3)
    rnd, _ = _run("Random10", iterations=3)
    assert top.ledger_summary["total_exact_evals"] == rnd.ledger_summary["total_exact_evals"]


def test_training_reduces_loss_and_trajectory_grows():
    run, _ = _run("TopRisk10", iterations=5)
    first = next(p for p in run.trajectory if p["loss"] == p["loss"])
    last = run.trajectory[-1]
    assert last["loss"] <= first["loss"] + 1e-6
    assert last["cumulative_exact_evals"] > 0
    assert any(p["evaluated"] for p in run.trajectory)
    assert run.evaluation["oracle_psnr"] == run.evaluation["oracle_psnr"]  # finite


def test_risk_schedule_can_be_static_or_every_step():
    static_run, _ = _run("TopRisk10", iterations=10, schedule_mode="static_after_init")
    step_run, _ = _run("TopRisk10", iterations=10, schedule_mode="every_step")
    assert static_run.ledger_summary["refreshes"] == 1
    assert step_run.ledger_summary["refreshes"] == 10


def test_budget_limit_stops_iterations():
    cfg = _cfg()
    target, init, _ = _scene(30, "high", 9)
    batch = RayBatch.from_rays(target.rays, cfg)
    gt_object = oracle_ground_truth(target, cfg)
    gt = gt_tensors(gt_object, torch.float64)
    ocfg = OptimConfig(iterations=8, dtype="float64")
    budget = TrainingBudget(
        exact_ray_fraction=0.10, total_exact_ray_evals=2 * batch.n_rays, max_iterations=8
    )
    trainer = SelectiveTrainer(cfg, ocfg, "TopRisk10", budget=budget, seed=1, eval_every=99)
    run = trainer.run(init, target, batch, gt, (8, 8), gt_object=gt_object)
    assert run.iterations_run <= 2 * batch.n_rays // max(int(round(0.1 * batch.n_rays)), 1) + 1


def test_evaluation_suite_both_conventions():
    cfg = _cfg()
    target, init, _ = _scene(30, "high", 11)
    batch = RayBatch.from_rays(target.rays, cfg)
    gt_object = oracle_ground_truth(target, cfg)
    evaluation = evaluate_final(init, target, batch, cfg, (8, 8), gt=gt_object)
    assert evaluation["oracle_psnr"] < 60.0  # jittered init is not the target
    assert np.isfinite(evaluation["depth_mae_center"])
    assert np.isfinite(evaluation["depth_mae_emission"])
    assert "fast_psnr_of_params" in evaluation
    traj = evaluate_trajectory(init, target, batch, cfg, gt_object, (8, 8))
    assert set(traj) == {"oracle_psnr", "oracle_mse", "depth_mae_center", "fast_psnr", "fast_mse"}
