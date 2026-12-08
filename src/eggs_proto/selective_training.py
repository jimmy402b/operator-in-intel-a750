"""Selective exact training (v0.3, route A).

The trainer keeps the fast path for most rays and evaluates a fixed fraction of
rays exactly, chosen by a heuristic risk router that is refreshed on a schedule.
Only the *composite* image (fast rays + exact rays) is back-propagated, so the
exact fraction receives the exact gradient and the rest receives the fast one.

Methods (see :data:`METHOD_SPECS`): ``FastFull``, ``OracleFull``, ``TopRisk5/10/20``,
``Random5/10/20``, ``UniformDepth10`` and the analysis-only ``OracleErrorTop10``
(which uses the measured fast-vs-oracle error to pick rays and is therefore never
a deployable trainer).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch

from .budget_ledger import BudgetLedger
from .budget_policy import BudgetPolicy, make_policy, selection_stats
from .evaluation_suite import evaluate_final, evaluate_trajectory
from .optimization import OptimConfig, TorchScene, compute_loss
from .render_core import RayBatch, RenderConfig, SceneTensors, compute_ray_risk, render_rays
from .risk_schedule import RiskRefreshSchedule
from .trajectory_logger import TrajectoryLogger, TrajectoryPoint
from .training_budget import TrainingBudget
from .types import Scene

#: method -> (policy name or None, exact fraction)
METHOD_SPECS: dict[str, tuple[str | None, float]] = {
    "FastFull": (None, 0.0),
    "OracleFull": (None, 1.0),
    "TopRisk5": ("GlobalTopRisk", 0.05),
    "TopRisk10": ("GlobalTopRisk", 0.10),
    "TopRisk20": ("GlobalTopRisk", 0.20),
    "Random5": ("RandomBudget", 0.05),
    "Random10": ("RandomBudget", 0.10),
    "Random20": ("RandomBudget", 0.20),
    "UniformDepth10": ("UniformDepthBudget", 0.10),
    "OracleErrorTop10": ("OracleErrorTopRisk", 0.10),
}
#: methods that may be used as real trainers
DEPLOYABLE_METHODS = tuple(m for m in METHOD_SPECS if m != "OracleErrorTop10")
ANALYSIS_ONLY_METHODS = ("OracleErrorTop10",)


@dataclass
class MergedOutput:
    """The composite training image (fast rays + exact rays)."""

    color: torch.Tensor
    depth: torch.Tensor
    depth_center: torch.Tensor
    normal: torch.Tensor
    transmittance: torch.Tensor
    weights: torch.Tensor


@dataclass
class TrainingRun:
    method: str
    seed: int
    final_params: TorchScene
    final_scene: Scene
    evaluation: dict[str, float]
    ledger_summary: dict[str, Any]
    ledger_records: list[dict[str, Any]]
    trajectory: list[dict[str, Any]]
    trajectory_summary: dict[str, Any]
    budget: dict[str, Any]
    schedule: dict[str, Any]
    mask_exact: np.ndarray
    mask_exact_fraction: float
    selection_metrics: dict[str, float]
    wall_seconds: float
    iterations_run: int
    diverged: bool = False


class SelectiveTrainer:
    """Risk-guided selective exact compositing trainer."""

    def __init__(
        self,
        cfg: RenderConfig,
        ocfg: OptimConfig,
        method: str,
        *,
        schedule: RiskRefreshSchedule | None = None,
        budget: TrainingBudget | None = None,
        seed: int = 0,
        eval_every: int = 1,
        grad_cos_every: int = 0,
    ) -> None:
        if method not in METHOD_SPECS:
            raise ValueError(f"unknown method {method!r}; expected one of {tuple(METHOD_SPECS)}")
        policy_name, fraction = METHOD_SPECS[method]
        self.cfg = cfg
        self.ocfg = ocfg
        self.method = method
        self.fraction = float(fraction)
        self.policy: BudgetPolicy | None = (
            make_policy(policy_name, budget_fraction=fraction, seed=seed) if policy_name else None
        )
        self.schedule = schedule or RiskRefreshSchedule(mode="every_step", total_iterations=ocfg.iterations)
        self.budget = budget or TrainingBudget(
            exact_ray_fraction=fraction, max_iterations=int(ocfg.iterations)
        )
        self.budget.exact_ray_fraction = float(fraction)
        self.seed = int(seed)
        self.rng = np.random.default_rng(int(seed))
        self.eval_every = max(int(eval_every), 1)
        self.grad_cos_every = int(grad_cos_every)
        self.ledger = BudgetLedger()
        self.trajectory = TrajectoryLogger(eval_every=self.eval_every)
        self._mask: np.ndarray | None = None
        self._last_breakdown: dict[str, Any] = {}
        self.renderer_mode = "selective"

    # ------------------------------------------------------------------ #
    # risk handling
    # ------------------------------------------------------------------ #
    def refresh_risk(self, params: TorchScene, batch: RayBatch, iteration: int) -> tuple[np.ndarray, float]:
        """Recompute the heuristic risk from the *current* parameters and re-select rays."""
        started = time.perf_counter()
        st = params.scene_tensors().detach()
        with torch.no_grad():
            risk_info = compute_ray_risk(Scene(), batch, self.cfg, tensors=st)  # type: ignore[arg-type]
            need_fast = self.method in ("UniformDepth10", "OracleErrorTop10")
            depth = None
            fast = None
            if need_fast:
                fast = render_rays(Scene(), batch, "fast", self.cfg, tensors=st)  # type: ignore[arg-type]
            if self.method == "UniformDepth10" and fast is not None:
                depth = fast.depth_center.detach().cpu().numpy()
            error = None
            if self.method in ANALYSIS_ONLY_METHODS:
                # analysis-only upper bound: uses the measured fast-vs-oracle error
                oracle = render_rays(Scene(), batch, "oracle", self.cfg, tensors=st)  # type: ignore[arg-type]
                error = np.linalg.norm(fast.color.numpy() - oracle.color.numpy(), axis=1)
        risk = risk_info["risk"]
        valid = np.ones(risk.size, dtype=bool)
        if self.policy is not None:
            self._mask = self.policy.select_exact_rays(
                risk,
                valid,
                budget_fraction=self.fraction,
                rng=self.rng,
                depth=depth,
                error=error,
            )
        elif self.method == "FastFull":
            self._mask = np.zeros(batch.n_rays, dtype=bool)
        else:  # OracleFull
            self._mask = np.ones(batch.n_rays, dtype=bool)
        return self._mask, time.perf_counter() - started

    def get_selection_mask(self) -> np.ndarray | None:
        return None if self._mask is None else self._mask.copy()

    def get_last_breakdown(self) -> dict[str, Any]:
        return dict(self._last_breakdown)

    # ------------------------------------------------------------------ #
    # rendering
    # ------------------------------------------------------------------ #
    def _render_merged(self, st: SceneTensors, batch: RayBatch, mask: np.ndarray) -> MergedOutput:
        """Fast path on the complement, oracle on the selected rays (differentiable)."""
        n = batch.n_rays
        exact_idx = np.where(mask)[0]
        fast_idx = np.where(~mask)[0]
        boundary = batch.pixel_ids is None

        zeros_color = torch.zeros((n, 3), dtype=st.dtype, device=batch.origin.device)
        zeros_scalar = torch.zeros((n,), dtype=st.dtype, device=batch.origin.device)
        zeros_normal = torch.zeros((n, 3), dtype=st.dtype, device=batch.origin.device)
        zeros_weights = torch.zeros((n, st.n_gaussians + st.n_surfels), dtype=st.dtype, device=batch.origin.device)

        color, depth, depth_center, normal = zeros_color, zeros_scalar, zeros_scalar, zeros_normal
        transmittance = torch.ones((n,), dtype=st.dtype, device=batch.origin.device)
        weights = zeros_weights

        timing = {"fast_seconds": 0.0, "exact_seconds": 0.0, "merge_seconds": 0.0, "exact_samples": 0}

        if fast_idx.size:
            t0 = time.perf_counter()
            out_fast = render_rays(Scene(), batch.index(fast_idx), "fast", self.cfg, tensors=st)  # type: ignore[arg-type]
            timing["fast_seconds"] += time.perf_counter() - t0
            idx_t = torch.as_tensor(fast_idx, dtype=torch.long, device=batch.origin.device)
            color = color.index_copy(0, idx_t, out_fast.color)
            depth = depth.index_copy(0, idx_t, out_fast.depth)
            depth_center = depth_center.index_copy(0, idx_t, out_fast.depth_center)
            normal = normal.index_copy(0, idx_t, out_fast.normal)
            transmittance = transmittance.index_copy(0, idx_t, out_fast.transmittance)
            weights = weights.index_copy(0, idx_t, out_fast.weights)
        if exact_idx.size:
            t0 = time.perf_counter()
            out_exact = render_rays(Scene(), batch.index(exact_idx), "oracle", self.cfg, tensors=st)  # type: ignore[arg-type]
            timing["exact_seconds"] += time.perf_counter() - t0
            timing["exact_samples"] = int(out_exact.n_samples.sum().item())
            idx_t = torch.as_tensor(exact_idx, dtype=torch.long, device=batch.origin.device)
            color = color.index_copy(0, idx_t, out_exact.color)
            depth = depth.index_copy(0, idx_t, out_exact.depth)
            depth_center = depth_center.index_copy(0, idx_t, out_exact.depth_center)
            normal = normal.index_copy(0, idx_t, out_exact.normal)
            transmittance = transmittance.index_copy(0, idx_t, out_exact.transmittance)
            weights = weights.index_copy(0, idx_t, out_exact.weights)

        self._last_breakdown = {
            "n_rays": int(n),
            "exact_rays": int(exact_idx.size),
            "fast_rays": int(fast_idx.size),
            "exact_fraction": float(exact_idx.size / n) if n else 0.0,
            **timing,
        }
        return MergedOutput(
            color=color,
            depth=depth,
            depth_center=depth_center,
            normal=normal,
            transmittance=transmittance,
            weights=weights,
        )

    # ------------------------------------------------------------------ #
    def render_training_batch(self, params: TorchScene, batch: RayBatch, iteration: int) -> MergedOutput:
        """One training forward: refresh the mask if due, then render the composite."""
        t_start = time.perf_counter()
        self.ledger.start_iteration(iteration)
        self.ledger.record_n_rays(batch.n_rays)
        refreshed = False
        risk_seconds = 0.0
        if self._mask is None or self.schedule.should_refresh(iteration):
            mask, risk_seconds = self.refresh_risk(params, batch, iteration)
            self.ledger.record_risk(risk_seconds)
            refreshed = True
        self.ledger.mark_refresh(refreshed)
        t_render = time.perf_counter()
        st = params.scene_tensors()
        merged = self._render_merged(
            st, batch, self._mask if self._mask is not None else np.zeros(batch.n_rays, dtype=bool)
        )
        breakdown = self.get_last_breakdown()
        self.ledger.record_fast(breakdown["fast_rays"], breakdown["fast_seconds"])
        self.ledger.record_exact(breakdown["exact_rays"], breakdown["exact_samples"], breakdown["exact_seconds"])
        selection = max(
            0.0,
            (time.perf_counter() - t_render)
            - float(breakdown["fast_seconds"])
            - float(breakdown["exact_seconds"]),
        )
        self.ledger.record_selection(selection)
        return merged

    # ------------------------------------------------------------------ #
    def run(
        self,
        init_scene: Scene,
        target: Scene,
        batch: RayBatch,
        gt: dict[str, torch.Tensor],
        shape: tuple[int, int],
        *,
        log_every: int = 0,
        gt_object: Any | None = None,
    ) -> TrainingRun:
        """Train and evaluate; returns a :class:`TrainingRun`."""
        params = TorchScene(init_scene, dtype=self.ocfg.dtype)
        opt = torch.optim.Adam(
            [
                {"params": [params.g_mean, params.s_center], "lr": self.ocfg.lr_center},
                {"params": [params.g_log_scale, params.s_log_scale_u, params.s_log_scale_v], "lr": self.ocfg.lr_scale},
                {"params": [params.g_opacity, params.s_opacity], "lr": self.ocfg.lr_opacity},
                {"params": [params.g_color, params.s_color], "lr": self.ocfg.lr_color},
                {"params": [params.s_normal], "lr": self.ocfg.lr_normal},
            ]
        )
        from .buffers import oracle_ground_truth

        gt_object = gt_object if gt_object is not None else oracle_ground_truth(target, self.cfg)
        started = time.time()
        diverged = False
        iterations_run = 0
        cumulative_exact = 0
        last_grad_norm = float("nan")
        last_grad_cos = float("nan")

        for it in range(int(self.budget.max_iterations)):
            if self.budget.max_wall_seconds is not None and (time.time() - started) >= float(self.budget.max_wall_seconds):
                break
            if self.budget.total_exact_ray_evals is not None and not self.budget.reserve_exact_rays(batch.n_rays):
                break
            t0 = time.perf_counter()
            merged = self.render_training_batch(params, batch, it)

            def forward(st: SceneTensors, _batch: RayBatch) -> MergedOutput:  # noqa: ARG001
                return merged

            opt.zero_grad(set_to_none=True)
            loss, parts, _ = compute_loss(
                params, batch, "fast", self.cfg, gt, self.ocfg, shape,
                render_fn=forward, depth_field="center",
            )
            if not torch.isfinite(loss):
                diverged = True
                self.ledger.finish_iteration()
                break
            loss.backward()
            for p in params.parameters():
                if p.grad is not None:
                    torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
            torch.nn.utils.clip_grad_norm_(
                [p for p in params.parameters() if p.grad is not None], max_norm=1.0
            )
            grad_total = torch.cat([p.grad.reshape(-1).clone() for p in params.parameters() if p.grad is not None])
            last_grad_norm = float(grad_total.norm().item())
            snapshot = [p.detach().clone() for p in params.parameters()]
            opt.step()
            if not all(torch.isfinite(p).all() for p in params.parameters()):
                with torch.no_grad():
                    for p, s in zip(params.parameters(), snapshot):
                        p.copy_(s)
                diverged = True
                self.ledger.finish_iteration()
                break

            iterations_run += 1
            exact_count = int(self._last_breakdown.get("exact_rays", 0))
            cumulative_exact += exact_count
            self.budget.record_exact_evals(exact_count)
            self.budget.used_iterations = iterations_run
            self.budget.used_wall_seconds = time.time() - started
            iter_record = self.ledger.finish_iteration()
            iter_record.total_seconds = max(iter_record.total_seconds, time.perf_counter() - t0)

            point = TrajectoryPoint(
                iteration=it,
                loss=parts["loss"],
                loss_color=parts["color"],
                loss_depth=parts["depth"],
                loss_normal=parts["normal"],
                grad_norm=last_grad_norm,
                grad_cos_oracle=last_grad_cos if self.grad_cos_every else float("nan"),
                exact_fraction=float(self._last_breakdown.get("exact_fraction", float("nan"))),
                cumulative_exact_evals=cumulative_exact,
                risk_seconds=iter_record.risk_seconds,
                total_seconds=iter_record.total_seconds,
            )
            if self.trajectory.should_evaluate(it, is_last=(it + 1 >= int(self.budget.max_iterations))):
                scene_now = params.to_scene(init_scene.rays, name=f"{self.method}_it{it}")
                with torch.no_grad():
                    metrics = evaluate_trajectory(scene_now, target, batch, self.cfg, gt_object, shape)
                point.oracle_psnr = metrics["oracle_psnr"]
                point.oracle_mse = metrics["oracle_mse"]
                point.fast_psnr = metrics.get("fast_psnr", float("nan"))
                point.depth_mae_center = metrics["depth_mae_center"]
                point.evaluated = True
            self.trajectory.add(point)
            if log_every and it % log_every == 0:
                print(
                    f"[{self.method}] it={it} loss={parts['loss']:.4f} psnr={point.oracle_psnr:.3f} "
                    f"exact={point.exact_fraction:.3f} t={point.total_seconds:.2f}s"
                )

        if self.ledger._current is not None:  # only on an early break
            self.ledger.finish_iteration()
        final_scene = params.to_scene(init_scene.rays, name=f"{self.method}_final")
        evaluation = evaluate_final(
            final_scene, target, batch, self.cfg, shape, gt=gt_object, own_renderer=None
        )
        mask = self._mask if self._mask is not None else np.zeros(batch.n_rays, dtype=bool)
        # selection precision/recall against the measured fast-vs-oracle error at the
        # final parameters (analysis only; never used for selection)
        selection_metrics: dict[str, float] = {}
        with torch.no_grad():
            st_final = params.scene_tensors().detach()
            fast_final = render_rays(Scene(), batch, "fast", self.cfg, tensors=st_final)  # type: ignore[arg-type]
            oracle_final = render_rays(Scene(), batch, "oracle", self.cfg, tensors=st_final)  # type: ignore[arg-type]
            err = np.linalg.norm(fast_final.color.numpy() - oracle_final.color.numpy(), axis=1)
        threshold = max(float(np.percentile(err, 90.0)), 1e-12)
        positives = (err >= threshold) & (err > 0.0)
        stats = selection_stats(mask, positives)
        selection_metrics = {f"selection_{k}": float(v) for k, v in stats.items()}
        selection_metrics["selection_error_threshold"] = threshold

        return TrainingRun(
            method=self.method,
            seed=self.seed,
            final_params=params,
            final_scene=final_scene,
            evaluation=evaluation,
            ledger_summary=self.ledger.summary(),
            ledger_records=self.ledger.to_records(),
            trajectory=self.trajectory.to_records(),
            trajectory_summary=self.trajectory.summary(),
            budget=self.budget.as_dict(),
            schedule=self.schedule.as_dict(),
            mask_exact=mask,
            mask_exact_fraction=float(mask.mean()) if mask.size else 0.0,
            selection_metrics=selection_metrics,
            wall_seconds=time.time() - started,
            iterations_run=iterations_run,
            diverged=diverged,
        )
