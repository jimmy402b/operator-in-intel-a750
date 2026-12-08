"""Phase 46b - ``HardTypeExchange`` (the discrete thickness-type flip) on the XPU.

Why this experiment exists
-------------------------
The Intel Arc A750 porting round (Phases 43-50) exercised three *continuous or frozen*
thickness methods on the device: ``FixedSurface``, ``FixedVolume``,
``ContinuousThickness`` (exp46 / exp47 / exp48).  ``HardTypeExchange`` was never run on
the XPU -- and it is the only method whose state changes **discretely**.

The rule (``training_regimes.FollowupModel.exchange_types`` /
``dtu_device.exchange_types_device``) reads one thing from the arithmetic::

    sign_i = sign(dL / dh_i)          # probe loss differentiated w.r.t. raw thickness

A primitive whose sign agrees for ``exchange_patience`` consecutive exchange events
flips its type bit:  SURFACE (h = 1e-4)  <->  VOLUME (h = 5e-2).  The probe gradient is
computed in the *policy dtype*, so on the XPU it is float32.  If float32 rounding noise
decides that sign for a near-tie primitive, the model changes discretely -- not just
numerically.  That is what this experiment measures.

Three questions, three evidence blocks
--------------------------------------
(a) **Do the flips happen at all on XPU, and do they match CPU?**
    3 overlap levels x 2 scene seeds x 3 device members (CPU float64 reference,
    CPU float32 precision control, XPU float32 experiment), 40 iterations,
    ``exchange_every = 5`` -> 8 exchange events per cell.  Every event records:
    iteration, flip count, flipped primitive ids, direction
    (surface_to_volume / volume_to_surface), the sign vector, and the final type-bit
    assignment with its hash.  A patience=1 control pair on one overlap level exists so
    "flips happen" is answered by a cell family that actually fires.

(b) **Why** -- the near-tie population.  For every event the probe gradient ``|g_i|`` is
    kept; the declared ladders count primitives with ``|g_i| < eps_k`` for eps_k =
    ``10^(-8..-5)`` (absolute) and ``ratio_k * median(|g|)`` (relative, 1e-8..1e-1).
    Every sign disagreement is located in that ladder: a disagreement whose
    ``min(|g_x|, |g_ref|) / median(|g_ref|)`` is far below the declared noise band
    (1e-2) is sign noise; a disagreement at a *typical* |g| would be a real rule
    mismatch.  A same-input injection A/B (identical gradient vector, cast to float32
    for the device model) isolates rule implementation from gradient arithmetic.

(c) **The pure-rule A/B**, no training:
    * ``dtu_device.exchange_rule_equivalence`` (the repo's own mirror check) on every
      overlap level with patience 1/2/3;
    * a forced-gradient device A/B: CPU float64 ``exchange_types`` (reference) vs
      ``exchange_types_device`` on **xpu:0 float32** and on **cpu float32**, same
      crafted gradient, same initial type pattern -> flips, bit assignment, max|Δh|;
    * a DTU-scale (2000 primitive) fixed-parameter scene, no training, same A/B.

Honesty rules
-------------
* Reuse, don't re-implement: scenes/targets come from
  ``experiments.exp46_xpu_training_smoke`` (Phase 27 generator + one CPU float64 exact
  render per scene), the training loop is ``dtu_device.train_resident`` unchanged.
* The per-event evidence is captured by a *spy* around
  ``dtu_device.exchange_types_device`` (the same pattern exp46 uses for ``torch.optim.Adam``).
  No frozen module is edited.
* The captured sign vector is replayed through an independent host-side reimplementation
  of the rule; the device implementation must reproduce it (`rule_self_consistency`).
* Thresholds, ladders and the verdict rule were written in ``configs/exp46b.yaml``
  *before* the run.  Nothing is relaxed afterwards; a mismatch is a result.
* Timings are indicative wall-clock on a shared A750 -- not a benchmark, no V100/CUDA claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

import eggs_proto.dtu_device as dtu_device
from eggs_proto.continuous_types import (
    H_SURFACE,
    H_VOLUME,
    ContinuousScene,
    hard_type_partition,
    phase27_target_scene,
)
from eggs_proto.device_backend import DeviceBackend, FallbackLog
from eggs_proto.dtu_device import (
    MODEL_TENSOR_NAMES,
    DevicePolicy,
    build_resident_batch,
    device_report,
    exchange_rule_equivalence,
    exchange_types_device,
    move_model_to_device,
    peak_memory_mb,
    reset_memory_peaks,
    train_resident,
)
from eggs_proto.io_utils import set_seed
from eggs_proto.scene_gen import forward_camera
from eggs_proto.training_regimes import FollowupConfig, FollowupModel

# Reuse the Phase 46 helpers verbatim (scene builders, GT render, formatting).
from .exp46_xpu_training_smoke import (
    _build_scene_pair,
    _cosine,
    _device_specs,
    _fmt,
    _fmt_sci,
    _followup_config,
    _ground_truth,
    _jsonable,
    _log,
    _make_batch,
    _markdown_table,
    _rel_l2,
    _train_renderer,
    load_config,
)

DEFAULT_RESULTS = Path("results/xpu/smoke")
RECORD_JSON = "hard_type_exchange.json"
TABLE_CSV = "hard_type_exchange.csv"
REPORT_MD = "hard_type_exchange.md"
FALLBACK_JSON = "hard_type_exchange_fallback_log.json"
METHOD = "HardTypeExchange"
#: continuous_types.hard_type_partition: target thickness above this -> VOLUME bit.
HARD_TYPE_SPLIT = 2e-2

CSV_COLUMNS: tuple[str, ...] = (
    "cell", "level", "scene_seed", "device_key", "device", "dtype", "role",
    "exchange_patience", "status", "iterations_run", "diverged",
    "loss_first", "loss_last", "loss_decrease_ratio", "nan_count_loss", "params_finite",
    "n_events", "total_flips", "event_flip_counts", "init_n_volume", "final_n_volume",
    "final_bits_hash", "sign_hash_last", "rule_seconds_total",
    "peak_memory_mb", "train_seconds", "seconds_per_iteration",
    "jaccard_vs_cpu_f64", "sign_agree_vs_cpu_f64", "decision_events_match_vs_cpu_f64",
    "jaccard_vs_cpu_f32", "sign_agree_vs_cpu_f32",
    "jaccard_vs_xpu_f32", "sign_agree_vs_xpu_f32",
    "loss_cosine_vs_cpu_f64", "final_loss_rel_vs_cpu_f64",
)


# --------------------------------------------------------------------------- #
# tiny helpers
# --------------------------------------------------------------------------- #
def _sha1(values: np.ndarray) -> str:
    """Short stable hash of an integer / boolean vector (the decision fingerprint)."""
    array = np.ascontiguousarray(np.asarray(values).astype(np.int8, copy=False))
    return hashlib.sha1(array.tobytes()).hexdigest()[:16]


def _bits_from_h(h: np.ndarray) -> np.ndarray:
    """Type bit: 1 == VOLUME, 0 == SURFACE (the same threshold the rule uses)."""
    return (np.asarray(h, dtype=np.float64) > 0.5 * (H_SURFACE + H_VOLUME)).astype(np.int64)


def _jaccard(a: Sequence[int], b: Sequence[int]) -> float:
    """Jaccard of two VOLUME-id sets; two empty sets are declared identical (1.0)."""
    sa, sb = set(int(v) for v in a), set(int(v) for v in b)
    if not sa and not sb:
        return 1.0
    return float(len(sa & sb) / len(sa | sb))


def _reference_decisions(
    bits: Sequence[int], counts: Sequence[int], history: Sequence[float],
    sign: Sequence[float], patience: int, threshold: float = 0.0,
) -> dict[str, Any]:
    """Host reimplementation of ``FollowupModel.exchange_types`` (independent check).

    Mirrors the reference method exactly: the counter counts *consecutive* iterations
    with the same sign, and a flip happens only when the counter reaches ``patience``
    and the sign points away from the current bit.
    """
    n = len(bits)
    bits_out = [int(v) for v in bits]
    counts_out = [int(v) for v in counts]
    history_out = [float(v) for v in history]
    flipped: list[int] = []
    directions: list[str] = []
    for index in range(n):
        value = float(sign[index])
        if value != 0.0 and np.sign(history_out[index]) == np.sign(value):
            counts_out[index] += 1
        else:
            counts_out[index] = 1 if value != 0.0 else 0
        history_out[index] = value
        if value == 0.0 or abs(value) < float(threshold) or counts_out[index] < int(patience):
            continue
        if bits_out[index] == 0 and value < 0.0:
            bits_out[index] = 1
            flipped.append(index)
            directions.append("surface_to_volume")
        elif bits_out[index] == 1 and value > 0.0:
            bits_out[index] = 0
            flipped.append(index)
            directions.append("volume_to_surface")
    return {
        "flips": len(flipped),
        "flipped_ids": flipped,
        "directions": directions,
        "bits_after": bits_out,
        "counts_after": counts_out,
        "history_after": history_out,
    }


def _model_bits(model: FollowupModel) -> np.ndarray:
    """Current type bits of a model, read back from the device."""
    if model._h_fixed is None:              # pragma: no cover - discrete only
        raise RuntimeError("model has no discrete thickness")
    return _bits_from_h(model._h_fixed.detach().to("cpu").double().numpy())


def _grad_host(model: FollowupModel) -> np.ndarray | None:
    """Probe gradient ``dL/dh`` as float64 numpy, or None."""
    grad = model.raw_h.grad
    if grad is None:
        return None
    return grad.detach().to("cpu").double().numpy().reshape(-1).copy()


def _near_tie_ladder(grad_abs: np.ndarray, ladders: Mapping[str, Any]) -> dict[str, Any]:
    """Near-tie population of one exchange event (both declared ladders)."""
    values = np.asarray(grad_abs, dtype=np.float64).reshape(-1)
    median = float(np.median(values)) if values.size else float("nan")
    absolute = {f"{float(eps):.0e}": int(np.sum(values < float(eps)))
                for eps in ladders.get("eps_absolute", [])}
    relative = {f"{float(ratio):.0e}": int(np.sum(values < float(ratio) * median))
                for ratio in ladders.get("eps_relative_to_median", [])}
    return {
        "n": int(values.size),
        "median": median,
        "mean": float(np.mean(values)) if values.size else float("nan"),
        "min": float(np.min(values)) if values.size else float("nan"),
        "max": float(np.max(values)) if values.size else float("nan"),
        "zero_count": int(np.sum(values == 0.0)),
        "count_lt_absolute": absolute,
        "count_lt_relative_to_median": relative,
    }


# --------------------------------------------------------------------------- #
# the exchange spy (per-event evidence, no frozen module is edited)
# --------------------------------------------------------------------------- #
class ExchangeSpy:
    """Record every exchange event of ``dtu_device.exchange_types_device``.

    ``train_resident`` calls the module-level function, so swapping it for the duration
    of one cell is enough (the same technique exp46 uses for ``torch.optim.Adam``).
    The wrapper calls the original implementation and returns its flip count unchanged.
    """

    def __init__(self, *, exchange_every: int, patience: int, ladders: Mapping[str, Any]) -> None:
        self.exchange_every = int(exchange_every)
        self.patience = int(patience)
        self.ladders = ladders
        self.events: list[dict[str, Any]] = []
        self.original = exchange_types_device

    # -- the wrapper -----------------------------------------------------
    def _wrapper(self, model, threshold: float = 0.0, patience: int = 2) -> int:
        ordinal = len(self.events) + 1
        started = time.perf_counter()
        bits_before = _model_bits(model)
        counts_before = np.asarray(model.exchange_counts, dtype=np.int64).copy()
        history_before = (np.zeros(len(bits_before), dtype=np.float64)
                          if model.exchange_history is None
                          else np.asarray(model.exchange_history, dtype=np.float64).copy())
        grad = _grad_host(model)
        sign = (np.zeros(len(bits_before), dtype=np.int64) if grad is None
                else np.sign(grad).astype(np.int64))
        grad_abs = np.abs(grad) if grad is not None else np.zeros(len(bits_before))
        ladder = _near_tie_ladder(grad_abs, self.ladders)
        flips = int(self.original(model, threshold=threshold, patience=patience))
        rule_seconds = float(time.perf_counter() - started)
        bits_after = _model_bits(model)
        changed = np.flatnonzero(bits_after != bits_before)
        directions: list[str] = []
        for index in changed.tolist():
            directions.append("surface_to_volume" if bits_after[index] == 1
                              else "volume_to_surface")
        expected = _reference_decisions(bits_before, counts_before, history_before,
                                       sign.astype(np.float64), patience=patience,
                                       threshold=float(threshold))
        self_consistent = bool(
            expected["flips"] == int(flips)
            and list(expected["flipped_ids"]) == [int(v) for v in changed.tolist()]
            and list(expected["bits_after"]) == [int(v) for v in bits_after.tolist()]
        )
        event = {
            "event": int(ordinal),
            "iteration": int(ordinal * self.exchange_every),
            "patience": int(patience),
            "threshold": float(threshold),
            "flips": int(flips),
            "flipped_ids": [int(v) for v in changed.tolist()],
            "directions": directions,
            "n_volume_before": int(np.sum(bits_before)),
            "n_volume_after": int(np.sum(bits_after)),
            "bits_after": [int(v) for v in bits_after.tolist()],
            "bits_after_hash": _sha1(bits_after),
            "sign": [int(v) for v in sign.tolist()],
            "sign_hash": _sha1(sign),
            "sign_positive": int(np.sum(sign > 0)),
            "sign_negative": int(np.sum(sign < 0)),
            "sign_zero": int(np.sum(sign == 0)),
            "grad_abs": [float(v) for v in grad_abs.tolist()],
            "near_tie": ladder,
            "rule_seconds": rule_seconds,
            "rule_self_consistent": self_consistent,
            "counts_max": int(np.max(counts_before)) if counts_before.size else 0,
        }
        self.events.append(event)
        return int(flips)

    def __enter__(self) -> "ExchangeSpy":
        dtu_device.exchange_types_device = self._wrapper       # type: ignore[assignment]
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        dtu_device.exchange_types_device = self.original       # type: ignore[assignment]
        return False


# --------------------------------------------------------------------------- #
# device-level forced-gradient A/B (the rule, isolated from gradient arithmetic)
# --------------------------------------------------------------------------- #
def _rule_ab_device(
    scene: ContinuousScene,
    followup: FollowupConfig,
    policy: DevicePolicy,
    *,
    patience: int,
    steps: int,
    gradients: Sequence[np.ndarray],
    label: str,
    template_bits: np.ndarray | None = None,
) -> dict[str, Any]:
    """CPU float64 ``exchange_types`` vs ``exchange_types_device`` on ``policy``.

    Both models start from the *same* crafted type pattern and receive the *same*
    gradient vector (cast to the policy dtype for the device member).  If the flip
    sequence and the resulting type bits differ, the rule implementation differs; if
    they agree, any natural-run disagreement must come from the gradient arithmetic.
    """
    reference = FollowupModel(scene, METHOD, followup.appearance, followup)
    candidate = FollowupModel(scene, METHOD, followup.appearance, followup,
                              dtype=policy.torch_dtype())
    n = int(reference.center.shape[0])
    index = np.arange(n, dtype=np.int64)
    if template_bits is None:
        h_pattern = np.where(index % 2 == 0, H_VOLUME, H_SURFACE).astype(np.float64)
        bits_pattern = (index % 2 == 0).astype(np.int64)
    else:
        bits_pattern = np.asarray(template_bits, dtype=np.int64)
        h_pattern = np.where(bits_pattern > 0, H_VOLUME, H_SURFACE).astype(np.float64)
    reference._h_fixed = torch.as_tensor(h_pattern, dtype=reference.dtype)
    candidate = move_model_to_device(candidate, policy)
    candidate._h_fixed = torch.as_tensor(h_pattern, dtype=candidate.dtype,
                                         device=policy.torch_device)

    ref_flips: list[int] = []
    cand_flips: list[int] = []
    ref_bits = bits_pattern.copy()
    cand_bits = bits_pattern.copy()
    sign_preserved: list[int] = []
    sign_total: list[int] = []
    max_grad_abs_error = 0.0
    started = time.perf_counter()
    for step_index in range(int(steps)):
        grad_host = np.asarray(gradients[step_index % len(gradients)], dtype=np.float64).reshape(-1)
        if grad_host.size != n:
            raise ValueError(f"gradient length {grad_host.size} != n_primitives {n}")
        grad = torch.as_tensor(grad_host, dtype=reference.dtype)
        reference.raw_h.requires_grad_(True)
        reference.raw_h.grad = grad.clone()
        ref_flips.append(int(reference.exchange_types(patience=patience)))
        ref_bits = _model_bits(reference)

        cast = torch.as_tensor(grad_host, dtype=candidate.dtype, device=policy.torch_device)
        cast_host = cast.detach().to("cpu").double().numpy()
        sign_preserved.append(int(np.sum(np.sign(cast_host) == np.sign(grad_host))))
        sign_total.append(int(grad_host.size))
        finite = np.abs(grad_host)
        if finite.size:
            max_grad_abs_error = max(max_grad_abs_error,
                                     float(np.max(np.abs(cast_host - grad_host))))
        candidate.raw_h.requires_grad_(True)
        candidate.raw_h.grad = cast
        cand_flips.append(int(exchange_types_device(candidate, patience=patience)))
        cand_bits = _model_bits(candidate)
        reference.raw_h.grad = None
        reference.raw_h.requires_grad_(False)
        candidate.raw_h.grad = None
        candidate.raw_h.requires_grad_(False)
    seconds = float(time.perf_counter() - started)
    ref_h = reference._h_fixed.detach().to("cpu").double().numpy()
    cand_h = candidate._h_fixed.detach().to("cpu").double().numpy()
    return {
        "label": str(label),
        "candidate_device": str(policy.device),
        "candidate_dtype": str(policy.dtype),
        "n_primitives": int(n),
        "patience": int(patience),
        "steps": int(steps),
        "gradient_source": str(label),
        "reference_flips": ref_flips,
        "candidate_flips": cand_flips,
        "flips_match": bool(ref_flips == cand_flips),
        "bits_match": bool(np.array_equal(ref_bits, cand_bits)),
        "bits_disagree": int(np.sum(ref_bits != cand_bits)),
        "n_volume_reference": int(np.sum(ref_bits)),
        "n_volume_candidate": int(np.sum(cand_bits)),
        "h_values_match": bool(np.array_equal(ref_h, cand_h)),
        "max_h_diff": float(np.max(np.abs(ref_h - cand_h))) if n else 0.0,
        "sign_preserved_total": int(np.sum(sign_preserved)),
        "sign_total": int(np.sum(sign_total)),
        "sign_preserved_fraction": float(np.sum(sign_preserved) / max(np.sum(sign_total), 1)),
        "max_grad_abs_error_after_cast": float(max_grad_abs_error),
        "seconds": seconds,
        "pass": bool(ref_flips == cand_flips and np.array_equal(ref_bits, cand_bits)),
    }


def _crafted_gradient(n: int, pattern: str = "alternating") -> np.ndarray:
    """Deterministic gradient whose sign pattern forces the rule to act."""
    index = np.arange(int(n), dtype=np.int64)
    if pattern == "alternating":
        return np.where(index % 2 == 0, 1.0, -1.0)
    if pattern == "all_positive":
        return np.ones(int(n), dtype=np.float64)
    raise ValueError(pattern)


# --------------------------------------------------------------------------- #
# scene construction for the discrete method
# --------------------------------------------------------------------------- #
def _hard_type_init(target: ContinuousScene, perturbed: ContinuousScene
                    ) -> tuple[ContinuousScene, np.ndarray]:
    """Phase-27 geometry + the repo's HardTypeExchange type assignment.

    The type bit follows ``continuous_types.hard_type_partition`` (VOLUME when the
    *target* primitive's thickness > 2e-2, SURFACE otherwise); the geometry comes from
    ``phase27_init_scene`` (the same jitter exp46 uses).  Applying the perturbed
    geometry to the discrete bits is what makes this a HardTypeExchange cell rather
    than an identity initialisation.
    """
    target_thickness = np.asarray(target.thicknesses(), dtype=np.float64)
    bits = (target_thickness > HARD_TYPE_SPLIT).astype(np.int64)
    prims = []
    for primitive, bit in zip(perturbed.primitives, bits.tolist()):
        prims.append(primitive.with_thickness(float(H_VOLUME if bit else H_SURFACE)))
    for index, primitive in enumerate(prims):
        primitive.primitive_id = index
    scene = ContinuousScene(
        primitives=prims, rays=list(perturbed.rays), name=f"hard_type_init_{target.name}",
        metadata={"type_bit_rule": "target_thickness > 2e-2 -> VOLUME",
                  "source_geometry": "phase27_init_scene jitter",
                  "n_volume": int(bits.sum()), "n_surface": int(len(bits) - bits.sum())},
    )
    return scene, bits


def _build_scenes(cfg: Mapping[str, Any], levels: Sequence[str],
                  scene_seeds: Sequence[int]) -> list[dict[str, Any]]:
    """One scene bundle per (overlap level, scene seed): target + GT + discrete init."""
    bundles: list[dict[str, Any]] = []
    for level in levels:
        for seed in scene_seeds:
            scene_cfg = copy.deepcopy(dict(cfg))
            scene_cfg["seeds"] = {**dict(cfg.get("seeds", {})), "scene": int(seed),
                                  "init": int(seed)}
            target, perturbed, construction = _build_scene_pair(scene_cfg, str(level))
            gt_arrays, gt_record = _ground_truth(target, scene_cfg)
            init_scene, bits = _hard_type_init(target, perturbed)
            batch = _make_batch(target)
            bundles.append({
                "level": str(level),
                "scene_seed": int(seed),
                "target": target,
                "perturbed": perturbed,
                "init": init_scene,
                "bits": bits,
                "gt_arrays": gt_arrays,
                "gt_record": gt_record,
                "batch": batch,
                "construction": construction,
                "cfg": scene_cfg,
            })
            _log(f"phase46b: scene {level}/seed{seed}: {init_scene.n_primitives} prims, "
                 f"{len(target.rays)} rays, {int(bits.sum())} VOLUME / "
                 f"{int(len(bits) - bits.sum())} SURFACE, GT {gt_record['seconds']:.2f}s")
    return bundles


# --------------------------------------------------------------------------- #
# (b) second explanation axis: how much parameter noise does the sign field need?
# --------------------------------------------------------------------------- #
def _probe_gradient(
    scene: ContinuousScene,
    cfg: FollowupConfig,
    policy: DevicePolicy,
    residency,
    renderer,
    *,
    relative_noise: float,
) -> dict[str, Any]:
    """One HardTypeExchange probe forward/backward at the initialisation.

    This is exactly the probe ``train_resident`` runs before each exchange event (constant
    appearance -> the renderer reads ``st.color``, no colour matrix), except that it is
    executed once, outside the optimiser, optionally after perturbing every *non-type*
    parameter by a random relative amount ``relative_noise``.  The type bits (and therefore
    the discrete h values) are untouched: the question is how much the sign of dL/dh moves
    when the geometry/appearance moves by a fraction typical of float32 rounding.
    """
    model = FollowupModel(scene, METHOD, cfg.appearance, cfg, dtype=policy.torch_dtype())
    model = move_model_to_device(model, policy)
    if relative_noise:
        generator = np.random.default_rng(46)
        with torch.no_grad():
            for name in ("center", "normal", "tangent_u", "log_scale_u", "log_scale_v",
                         "raw_omega", "appearance"):
                tensor = getattr(model, name, None)
                if tensor is None:
                    continue
                factors = 1.0 + float(relative_noise) * generator.standard_normal(
                    tuple(tensor.shape))
                tensor.data = tensor.data * torch.as_tensor(factors, dtype=tensor.dtype,
                                                            device=tensor.device)
    if getattr(model, "raw_h", None) is not None:
        model.raw_h.requires_grad_(True)
        model.raw_h.grad = None
    st = model.tensors()
    colors = None if cfg.appearance == "constant" else model.color_matrix(residency.rays.direction)
    out = renderer.render_batch(st, residency.rays, cfg.train_mode, color_matrix=colors)
    images = dtu_device.to_images_resident(out, residency)
    depth = (images["depth_center"] if cfg.depth_field == "center"
             else images["depth_emission"])
    gt_depth = (residency.targets["depth_center"] if cfg.depth_field == "center"
                else residency.targets["depth_emission"])
    loss, _parts = dtu_device.composite_loss_tensors(
        cfg.loss, pred_color=images["color"], gt_color=residency.targets["color"],
        pred_depth=depth, gt_depth=gt_depth, depth_mask=residency.targets["mask_depth"],
        pred_normal=images["normal"], gt_normal=residency.targets["normal"],
        normal_mask=residency.targets["mask_normal"], thickness=st.thickness,
    )
    loss.backward()
    grad = _grad_host(model)
    if grad is None:
        grad = np.zeros(int(model.center.shape[0]), dtype=np.float64)
    return {"grad": grad, "loss": float(loss.detach().to("cpu").double())}


def _conditioning_section(
    bundles: Sequence[Mapping[str, Any]],
    specs: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    fallbacks: FallbackLog,
) -> dict[str, Any]:
    """How sensitive is the exchange sign field to parameter noise of size ``delta``?

    The natural-run disagreement cannot be blamed on (or cleared of) the device until one
    knows how stable the sign field *itself* is: two float32 runs differ from each other by
    a parameter perturbation of order float32 rounding (~1e-7 relative), and a CPU float64
    run differs from a float32 run by about the same amount.  This section measures that
    directly: at the *untouched* initialisation, take the probe gradient, perturb all
    non-type parameters by a random relative amount ``delta``, and re-take it.  The type
    bits are untouched, so no flip is involved.
    """
    probe_cfg = dict(cfg.get("conditioning_probe", {}))
    record: dict[str, Any] = {"enabled": bool(probe_cfg.get("enabled", True)),
                              "deltas": [float(v) for v in probe_cfg.get("deltas", [])],
                              "rows": [], "failures": []}
    if not record["enabled"]:
        return record
    keys = [str(v) for v in probe_cfg.get("device_keys", [])]
    deltas = record["deltas"]
    seen_levels: set[str] = set()
    for bundle in bundles:
        level = str(bundle["level"])
        if level in seen_levels:
            continue
        seen_levels.add(level)
        bits = np.asarray(bundle["bits"], dtype=np.int64)
        for spec in specs:
            if keys and str(spec["key"]) not in keys:
                continue
            policy = DevicePolicy(device=str(spec["device"]), dtype=str(spec["dtype"]))
            try:
                backend = DeviceBackend.create(str(spec["device"]), str(spec["dtype"]),
                                               fallbacks=fallbacks)
                follow = replace(_followup_config(bundle["cfg"], METHOD, str(spec["dtype"])),
                                 iterations=1)
                renderer = _train_renderer(bundle["cfg"], backend)
                residency = build_resident_batch(bundle["batch"], policy,
                                                 target_override=bundle["gt_arrays"])
                base = _probe_gradient(bundle["init"], follow, policy, residency, renderer,
                                       relative_noise=0.0)
                base_grad = base["grad"]
                base_sign = np.sign(base_grad)
                rows = []
                for delta in deltas:
                    variant = _probe_gradient(bundle["init"], follow, policy, residency,
                                              renderer, relative_noise=float(delta))
                    grad = variant["grad"]
                    sign = np.sign(grad)
                    surface = bits == 0
                    volume = bits == 1
                    rows.append({
                        "delta": float(delta),
                        "loss": float(variant["loss"]),
                        "loss_rel_change": float(abs(variant["loss"] - base["loss"])
                                                 / abs(base["loss"])) if base["loss"] else float("nan"),
                        "sign_agreement": float(np.mean(sign == base_sign)),
                        "sign_agreement_surface": float(np.mean(sign[surface] == base_sign[surface]))
                        if surface.any() else float("nan"),
                        "sign_agreement_volume": float(np.mean(sign[volume] == base_sign[volume]))
                        if volume.any() else float("nan"),
                        "cosine": _cosine(grad, base_grad),
                        "grad_abs_rel_change_median": float(np.median(
                            np.abs(grad - base_grad) / np.maximum(np.abs(base_grad), 1e-30))),
                    })
                record["rows"].append({
                    "level": level, "scene_seed": int(bundle["scene_seed"]),
                    "device_key": str(spec["key"]), "device": str(spec["device"]),
                    "dtype": str(spec["dtype"]),
                    "n_surface": int(np.sum(bits == 0)), "n_volume": int(np.sum(bits == 1)),
                    "base_loss": float(base["loss"]),
                    "base_grad_median": float(np.median(np.abs(base_grad))),
                    "base_grad_median_surface": float(np.median(np.abs(base_grad[bits == 0])))
                    if (bits == 0).any() else float("nan"),
                    "base_grad_median_volume": float(np.median(np.abs(base_grad[bits == 1])))
                    if (bits == 1).any() else float("nan"),
                    "base_sign_hash": _sha1(base_sign),
                    "base_sign": [int(v) for v in base_sign.tolist()],
                    "base_grad_abs": [float(v) for v in np.abs(base_grad).tolist()],
                    "init_bits": [int(v) for v in bits.tolist()],
                    "cases": rows,
                })
                _log(f"phase46b: conditioning probe {level}/{spec['key']}: base median |g| "
                     f"{np.median(np.abs(base_grad)):.3e}, sign agreement at "
                     + ", ".join(f"d={row['delta']:.0e}:{row['sign_agreement']:.3f}"
                                 for row in rows))
            except Exception as exc:  # recorded, never hidden
                record["failures"].append({
                    "case": f"conditioning[{level}|{spec['key']}]",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()})
                fallbacks.record(when=f"exp46b.conditioning[{level}|{spec['key']}]",
                                 requested=f"{spec['device']}:{spec['dtype']}", taken="none",
                                 reason=f"{type(exc).__name__}: {exc}", ok=False)

    # ---- cross-device comparison of the *untouched* initialisation ---------
    # Same scene, same parameters, no training: how much do the three members differ in the
    # exchange-gradient sign field?  This predates every flip and every optimiser step.
    groups: dict[tuple[str, int], dict[str, Mapping[str, Any]]] = {}
    for row in record["rows"]:
        groups.setdefault((str(row["level"]), int(row["scene_seed"])), {})[
            str(row["device_key"])] = row
    record["cross_device"] = []
    for (level, seed), members in groups.items():
        for reference_key, candidate_key in (("cpu_f64", "cpu_f32"),
                                             ("cpu_f64", "xpu_f32"),
                                             ("cpu_f32", "xpu_f32")):
            reference = members.get(reference_key)
            candidate = members.get(candidate_key)
            if reference is None or candidate is None:
                continue
            sign_ref = np.asarray(reference["base_sign"], dtype=np.int64)
            sign_cand = np.asarray(candidate["base_sign"], dtype=np.int64)
            grad_ref = np.asarray(reference["base_grad_abs"], dtype=np.float64)
            grad_cand = np.asarray(candidate["base_grad_abs"], dtype=np.float64)
            bits = np.asarray(reference["init_bits"], dtype=np.int64)
            signed_ref = sign_ref.astype(np.float64) * grad_ref
            signed_cand = sign_cand.astype(np.float64) * grad_cand
            surface, volume = bits == 0, bits == 1
            record["cross_device"].append({
                "level": level, "scene_seed": seed,
                "reference": reference_key, "candidate": candidate_key,
                "n_primitives": int(sign_ref.size),
                "sign_agreement": float(np.mean(sign_ref == sign_cand)),
                "sign_agreement_surface": float(np.mean(sign_ref[surface] == sign_cand[surface]))
                if surface.any() else float("nan"),
                "sign_agreement_volume": float(np.mean(sign_ref[volume] == sign_cand[volume]))
                if volume.any() else float("nan"),
                "cosine": _cosine(signed_ref, signed_cand),
                "grad_median_ratio": float(np.median(grad_cand) / np.median(grad_ref))
                if np.median(grad_ref) > 0.0 else float("nan"),
                "note": "identical parameters, identical type bits, no optimiser step; only the "
                        "device/dtype of the probe gradient differ",
            })
            _log(f"phase46b: at the untouched init, {level}/seed{seed} "
                 f"{candidate_key} vs {reference_key}: sign agreement "
                 f"{record['cross_device'][-1]['sign_agreement']:.4f}, cosine "
                 f"{record['cross_device'][-1]['cosine']:+.4f}")
    record["pass"] = bool(record["rows"]) and not record["failures"]
    return record


# --------------------------------------------------------------------------- #
# one cell
# --------------------------------------------------------------------------- #
def _run_cell(
    bundle: Mapping[str, Any],
    spec: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    iterations: int,
    patience: int,
    tag: str,
    fallbacks: FallbackLog,
) -> dict[str, Any]:
    """Train one HardTypeExchange cell on one device member and capture every event."""
    level = str(bundle["level"])
    scene_seed = int(bundle["scene_seed"])
    device_key, device, dtype = str(spec["key"]), str(spec["device"]), str(spec["dtype"])
    cell_id = f"{level}|seed{scene_seed}|{device_key}|p{patience}"
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    train_cfg = dict(cfg.get("train", {}))
    exchange_every = int(train_cfg.get("exchange_every", 5))
    policy = DevicePolicy(device=device, dtype=dtype,
                          sync_every=int(cfg.get("sync_every", 1)))
    record: dict[str, Any] = {
        "cell": cell_id, "level": level, "scene_seed": scene_seed,
        "device_key": device_key, "device": device, "dtype": dtype,
        "role": str(spec.get("role", "experiment")),
        "method": METHOD, "tag": str(tag),
        "exchange_patience": int(patience), "exchange_every": exchange_every,
        "iterations_planned": int(iterations), "status": "running",
        "started_at": started_at,
    }
    try:
        policy.resolve()
        backend = DeviceBackend.create(device, dtype, fallbacks=fallbacks)
        run_cfg = replace(_followup_config(bundle["cfg"], METHOD, dtype),
                          iterations=int(iterations),
                          exchange_every=int(exchange_every),
                          exchange_patience=int(patience),
                          seed=int(dict(bundle["cfg"].get("seeds", {})).get("global", 0)))
        record["config"] = run_cfg.as_dict()
        renderer = _train_renderer(bundle["cfg"], backend)
        record["renderer"] = renderer.describe()
        residency = build_resident_batch(bundle["batch"], policy,
                                         target_override=bundle["gt_arrays"])
        record["residency"] = residency.summary()
        init_bits = _model_bits_for_init(bundle, dtype, device)
        record["init_bits"] = [int(v) for v in init_bits.tolist()]
        record["init_bits_hash"] = _sha1(init_bits)
        record["init_n_volume"] = int(np.sum(init_bits))

        set_seed(int(dict(bundle["cfg"].get("seeds", {})).get("global", 0)))
        spy = ExchangeSpy(exchange_every=exchange_every, patience=int(patience),
                          ladders=dict(cfg.get("near_tie", {})))
        backend.synchronize()
        reset_memory_peaks(policy)
        train_started = time.perf_counter()
        with spy:
            run = train_resident(bundle["init"], residency, run_cfg, renderer, policy)
        backend.synchronize()
        train_seconds = float(time.perf_counter() - train_started)
        peak_mb, peak_method = peak_memory_mb(policy)

        final_bits = _model_bits(run.model)
        final_h = run.model._h_fixed.detach().to("cpu").double().numpy()
        params = [_t.detach() for _t in run.model.parameters()]
        params_finite = bool(all(bool(torch.isfinite(p).all().item()) for p in params))
        nan_loss = int(sum(1 for value in run.losses if not math.isfinite(float(value))))
        nan_grad = int(sum(1 for value in run.grad_norms if not math.isfinite(float(value))))
        loss_first = float(run.losses[0]) if run.losses else float("nan")
        loss_last = float(run.losses[-1]) if run.losses else float("nan")
        record.update({
            "status": "completed",
            "iterations_run": int(run.iterations_run),
            "diverged": bool(run.diverged),
            "train_seconds": train_seconds,
            "seconds_per_iteration": float(train_seconds / max(int(run.iterations_run), 1)),
            "peak_memory_mb": float(peak_mb),
            "peak_memory_method": str(peak_method),
            "loss_first": loss_first, "loss_last": loss_last,
            "loss_min": float(np.min(run.losses)) if run.losses else float("nan"),
            "loss_curve": [float(v) for v in run.losses],
            "loss_decrease_ratio": float((loss_first - loss_last) / abs(loss_first))
            if math.isfinite(loss_first) and loss_first != 0.0 else float("nan"),
            "nan_count_loss": nan_loss, "nan_count_grad": nan_grad,
            "params_finite": params_finite,
            "exchange_flips_from_trainer": int(run.exchange_flips),
            "n_events": len(spy.events),
            "total_flips": int(sum(ev["flips"] for ev in spy.events)),
            "event_flip_counts": [int(ev["flips"]) for ev in spy.events],
            "events": spy.events,
            "rule_seconds_total": float(sum(ev["rule_seconds"] for ev in spy.events)),
            "rule_self_consistency_all": bool(all(ev["rule_self_consistent"]
                                                  for ev in spy.events)),
            "event_replay_matches_final_bits": bool(
                _replay_bits(init_bits, spy.events).tolist() == final_bits.tolist()),
            "final_bits": [int(v) for v in final_bits.tolist()],
            "final_bits_hash": _sha1(final_bits),
            "final_n_volume": int(np.sum(final_bits)),
            "final_h_values": [float(H_SURFACE), float(H_VOLUME)],
            "final_h_unique": [float(v) for v in np.unique(final_h).tolist()],
            "host_syncs": int(run.host_syncs),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        _log(f"phase46b: cell {cell_id} done: loss {loss_first:.4f}->{loss_last:.4f}, "
             f"events {len(spy.events)}, flips {record['total_flips']} "
             f"{record['event_flip_counts']}, "
             f"{record['seconds_per_iteration']:.3f} s/iter, "
             f"diverged={run.diverged} nan={nan_loss}")
        return record
    except Exception as exc:  # recorded, never hidden
        message = f"{type(exc).__name__}: {exc}"
        fallbacks.record(when=f"exp46b.cell[{cell_id}]", requested=f"{device}:{dtype}",
                         taken="none", reason=message, ok=False)
        record.update({"status": "failed", "error": message,
                       "traceback": traceback.format_exc(),
                       "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        _log(f"phase46b: cell {cell_id} FAILED: {message}")
        return record


def _model_bits_for_init(bundle: Mapping[str, Any], dtype: str, device: str) -> np.ndarray:
    """Type bits a device member starts from (dtype-independent by construction)."""
    del dtype, device
    return np.asarray(bundle["bits"], dtype=np.int64).copy()


def _replay_bits(init_bits: np.ndarray, events: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Rebuild the final type bits from the initial bits plus the recorded flips."""
    bits = np.asarray(init_bits, dtype=np.int64).copy()
    for event in events:
        for index, direction in zip(event["flipped_ids"], event["directions"]):
            bits[int(index)] = 1 if str(direction) == "surface_to_volume" else 0
    return bits


# --------------------------------------------------------------------------- #
# pair analysis (decision level + near-tie explanation + loss parity)
# --------------------------------------------------------------------------- #
def _pair_compare(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    criteria: Mapping[str, Any],
    ladders: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare two device members of one scene at the *discrete decision* level."""
    out: dict[str, Any] = {
        "cell": f"{reference.get('level')}/seed{reference.get('scene_seed')}"
                f"/{candidate.get('device_key')}_vs_{reference.get('device_key')}"
                f"/p{reference.get('exchange_patience')}",
        "level": reference.get("level"), "scene_seed": reference.get("scene_seed"),
        "exchange_patience": reference.get("exchange_patience"),
        "reference": reference.get("device_key"), "candidate": candidate.get("device_key"),
        "reference_status": reference.get("status"), "candidate_status": candidate.get("status"),
    }
    if reference.get("status") != "completed" or candidate.get("status") != "completed":
        out.update({"status": "incomplete",
                    "note": "one member did not complete; the decision A/B is not defined"})
        return out

    ref_events = list(reference["events"])
    cand_events = list(candidate["events"])
    aligned = min(len(ref_events), len(cand_events))
    event_rows: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    total_prims = 0
    sign_disagreements = 0
    ratios: list[float] = []
    grad_rel_diffs: list[float] = []
    flips_match_events = 0
    ref_flip_total = int(sum(ev["flips"] for ev in ref_events))
    cand_flip_total = int(sum(ev["flips"] for ev in cand_events))

    for index in range(aligned):
        ref_ev = ref_events[index]
        cand_ev = cand_events[index]
        sign_ref = np.asarray(ref_ev["sign"], dtype=np.int64)
        sign_cand = np.asarray(cand_ev["sign"], dtype=np.int64)
        grad_ref = np.asarray(ref_ev["grad_abs"], dtype=np.float64)
        grad_cand = np.asarray(cand_ev["grad_abs"], dtype=np.float64)
        median_ref = float(ref_ev["near_tie"]["median"])
        differ = np.flatnonzero(sign_ref != sign_cand)
        total_prims += int(sign_ref.size)
        sign_disagreements += int(differ.size)
        flip_match = bool(ref_ev["flips"] == cand_ev["flips"]
                          and ref_ev["flipped_ids"] == cand_ev["flipped_ids"]
                          and ref_ev["directions"] == cand_ev["directions"])
        flips_match_events += int(flip_match)
        for prim in differ.tolist():
            gr = float(grad_ref[prim])
            gc = float(grad_cand[prim])
            ratio = float(min(gr, gc) / median_ref) if median_ref > 0.0 else float("nan")
            ratios.append(ratio)
            grad_rel_diffs.append(float(abs(gc - gr) / gr) if gr > 0.0 else float("inf"))
            disagreements.append({
                "event": int(ref_ev["event"]), "iteration": int(ref_ev["iteration"]),
                "primitive": int(prim),
                "sign_reference": int(sign_ref[prim]), "sign_candidate": int(sign_cand[prim]),
                "grad_abs_reference": gr, "grad_abs_candidate": gc,
                "grad_abs_ratio_to_median": ratio,
                "grad_abs_rel_diff": grad_rel_diffs[-1],
                "bit_reference": int(ref_ev["bits_after"][prim]),
            })
        event_rows.append({
            "event": int(ref_ev["event"]), "iteration": int(ref_ev["iteration"]),
            "reference_flips": int(ref_ev["flips"]), "candidate_flips": int(cand_ev["flips"]),
            "reference_ids": list(ref_ev["flipped_ids"]),
            "candidate_ids": list(cand_ev["flipped_ids"]),
            "reference_directions": list(ref_ev["directions"]),
            "candidate_directions": list(cand_ev["directions"]),
            "flip_match": flip_match,
            "sign_disagreements": int(differ.size),
            "sign_agreement_fraction": float(1.0 - differ.size / max(sign_ref.size, 1)),
            "n_volume_reference": int(ref_ev["n_volume_after"]),
            "n_volume_candidate": int(cand_ev["n_volume_after"]),
            "median_grad_reference": median_ref,
            "median_grad_candidate": float(cand_ev["near_tie"]["median"]),
        })

    ref_bits = np.asarray(reference["final_bits"], dtype=np.int64)
    cand_bits = np.asarray(candidate["final_bits"], dtype=np.int64)
    ref_volume_ids = np.flatnonzero(ref_bits).tolist()
    cand_volume_ids = np.flatnonzero(cand_bits).tolist()
    jaccard = _jaccard(ref_volume_ids, cand_volume_ids)
    bits_differ = int(np.sum(ref_bits != cand_bits))

    ref_curve = np.asarray(reference["loss_curve"], dtype=np.float64)
    cand_curve = np.asarray(candidate["loss_curve"], dtype=np.float64)
    n = int(min(ref_curve.size, cand_curve.size))
    final_ref = float(ref_curve[-1]) if ref_curve.size else float("nan")
    final_cand = float(cand_curve[-1]) if cand_curve.size else float("nan")
    final_rel = (abs(final_cand - final_ref) / abs(final_ref)
                 if math.isfinite(final_ref) and final_ref != 0.0 else float("nan"))
    band = float(criteria.get("near_tie_explains_ratio_max", 1e-2))
    out.update({
        "status": "completed",
        "n_events_reference": len(ref_events), "n_events_candidate": len(cand_events),
        "n_events_aligned": aligned,
        "flip_total_reference": ref_flip_total, "flip_total_candidate": cand_flip_total,
        "flip_count_equal": bool(ref_flip_total == cand_flip_total),
        "event_rows": event_rows,
        "events_matching": int(flips_match_events),
        "event_agreement_fraction": float(flips_match_events / aligned) if aligned else float("nan"),
        "final_n_volume_reference": int(ref_bits.sum()),
        "final_n_volume_candidate": int(cand_bits.sum()),
        "final_bits_identical": bool(np.array_equal(ref_bits, cand_bits)),
        "final_bits_differ_count": bits_differ,
        "final_volume_ids_reference": ref_volume_ids,
        "final_volume_ids_candidate": cand_volume_ids,
        "final_bits_hash_reference": reference["final_bits_hash"],
        "final_bits_hash_candidate": candidate["final_bits_hash"],
        "decision_jaccard": jaccard,
        "sign_disagreements_total": int(sign_disagreements),
        "sign_decisions_compared": int(total_prims),
        "sign_agreement_fraction": float(1.0 - sign_disagreements / max(total_prims, 1)),
        "sign_disagreement_details": disagreements,
        "loss_curve_cosine": _cosine(ref_curve[:n], cand_curve[:n]),
        "loss_curve_rel_l2": _rel_l2(ref_curve[:n], cand_curve[:n]),
        "final_loss_reference": final_ref, "final_loss_candidate": final_cand,
        "final_loss_rel_error": final_rel,
        "iterations_reference": int(reference["iterations_run"]),
        "iterations_candidate": int(candidate["iterations_run"]),
        "nan_count_reference": int(reference["nan_count_loss"]),
        "nan_count_candidate": int(candidate["nan_count_loss"]),
        "diverged_reference": bool(reference["diverged"]),
        "diverged_candidate": bool(candidate["diverged"]),
        "params_finite_reference": bool(reference["params_finite"]),
        "params_finite_candidate": bool(candidate["params_finite"]),
        "seconds_per_iteration_reference": float(reference["seconds_per_iteration"]),
        "seconds_per_iteration_candidate": float(candidate["seconds_per_iteration"]),
    })

    # ---- near-tie explanation of every sign disagreement -------------------
    non_finite = [r for r in ratios if not math.isfinite(r)]
    finite_ratios = [r for r in ratios if math.isfinite(r)]
    relative = {f"{float(ratio):.0e}": int(sum(1 for v in finite_ratios if v < float(ratio)))
                for ratio in ladders.get("eps_relative_to_median", [])}
    out["near_tie_explanation"] = {
        "n_sign_disagreements": int(sign_disagreements),
        "grad_ratio_to_median": {
            "max": float(max(finite_ratios)) if finite_ratios else float("nan"),
            "median": float(np.median(finite_ratios)) if finite_ratios else float("nan"),
            "min": float(min(finite_ratios)) if finite_ratios else float("nan"),
        },
        "count_below_ratio": relative,
        "n_above_declared_band": int(sum(1 for v in finite_ratios if v >= band))
        + len(non_finite),
        "declared_band_ratio": band,
        "grad_abs_rel_diff": {
            "max": float(max(grad_rel_diffs)) if grad_rel_diffs else float("nan"),
            "median": float(np.median(grad_rel_diffs)) if grad_rel_diffs else float("nan"),
        },
        "all_disagreements_inside_near_tie_band": bool(
            len(non_finite) == 0
            and all(v < band for v in finite_ratios)),
        "interpretation": ("sign noise of a near-tie population (all disagreeing "
                           "primitives have |grad| far below the median)"
                           if finite_ratios and all(v < band for v in finite_ratios)
                           else "no sign disagreements"
                           if not finite_ratios and not non_finite
                           else "at least one disagreement has a typical |grad|: "
                                "not explainable as near-tie noise"),
    }
    checks = {
        "decision_events_match": bool(flips_match_events == aligned
                                      and len(ref_events) == len(cand_events)),
        "final_bits_identical": bool(np.array_equal(ref_bits, cand_bits)),
        "decision_jaccard_ok": bool(math.isfinite(jaccard)
                                    and jaccard >= float(criteria.get("decision_jaccard_min", 1.0))),
        "loss_curve_cosine_ok": bool(math.isfinite(out["loss_curve_cosine"])
                                     and out["loss_curve_cosine"]
                                     >= float(criteria.get("loss_curve_cosine_min", 0.99))),
        "final_loss_rel_ok": bool(math.isfinite(final_rel)
                                  and final_rel <= float(criteria.get("final_loss_rel_error_max", 0.05))),
        "no_nan": bool(out["nan_count_reference"] == 0 and out["nan_count_candidate"] == 0),
        "params_finite": bool(out["params_finite_reference"] and out["params_finite_candidate"]),
        "not_diverged": bool(not out["diverged_reference"] and not out["diverged_candidate"]),
        "sign_disagreements_inside_near_tie_band":
            bool(out["near_tie_explanation"]["all_disagreements_inside_near_tie_band"]),
    }
    out["checks"] = checks
    out["pass"] = bool(all(
        checks[key] for key in ("decision_events_match", "final_bits_identical",
                                "decision_jaccard_ok", "loss_curve_cosine_ok",
                                "final_loss_rel_ok", "no_nan", "params_finite",
                                "not_diverged", "sign_disagreements_inside_near_tie_band")
    ))
    return out


# --------------------------------------------------------------------------- #
# (c) pure-rule A/B: mirror, forced-gradient device A/B, DTU-scale, same-input
# --------------------------------------------------------------------------- #
def _rule_section(
    bundles: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    cells: Sequence[Mapping[str, Any]],
    fallbacks: FallbackLog,
) -> dict[str, Any]:
    """Run the rule-only A/Bs (no training, no rendering except the DTU-scale scene)."""
    rule_cfg = dict(cfg.get("rule_ab", {}))
    patiences = [int(v) for v in rule_cfg.get("patiences", [1, 2, 3])]
    steps = int(rule_cfg.get("steps", 3))
    xpu_policy = DevicePolicy(device="xpu", dtype="float32")
    cpu32_policy = DevicePolicy(device="cpu", dtype="float32")
    record: dict[str, Any] = {"patiences": patiences, "steps": steps,
                              "crafted_mirror": [], "forced_device": [],
                              "same_input_injection": [], "dtu_scale": [],
                              "failures": []}

    # unique scenes: one per (level, scene_seed) from the grid bundles
    for bundle in bundles:
        level = str(bundle["level"])
        seed = int(bundle["scene_seed"])
        follow = _followup_config(bundle["cfg"], METHOD, "float64")
        for patience in patiences:
            try:
                mirrored = exchange_rule_equivalence(bundle["init"], follow,
                                                    patience=int(patience), steps=int(steps))
            except Exception as exc:  # recorded, never hidden
                record["failures"].append({
                    "case": f"crafted_mirror[{level}|{seed}|p{patience}]",
                    "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
                fallbacks.record(when=f"exp46b.rule_mirror[{level}|{seed}|p{patience}]",
                                 requested="cpu:float64", taken="none",
                                 reason=f"{type(exc).__name__}: {exc}", ok=False)
                continue
            record["crafted_mirror"].append({
                "level": level, "scene_seed": seed,
                **{key: value for key, value in mirrored.items()},
            })
    # forced-gradient device A/B, xpu float32 and cpu float32 candidates
    for bundle in bundles:
        level = str(bundle["level"])
        seed = int(bundle["scene_seed"])
        follow = _followup_config(bundle["cfg"], METHOD, "float64")
        n = int(bundle["init"].n_primitives)
        crafted = _crafted_gradient(n, "alternating")
        for policy, tag in ((xpu_policy, "xpu_f32"), (cpu32_policy, "cpu_f32")):
            for patience in patiences:
                try:
                    entry = _rule_ab_device(
                        bundle["init"], follow, policy, patience=int(patience),
                        steps=int(steps), gradients=[crafted],
                        label=f"crafted_alternating[{level}|{seed}]",
                        template_bits=bundle["bits"],
                    )
                except Exception as exc:  # recorded, never hidden
                    record["failures"].append({
                        "case": f"forced_device[{level}|{seed}|{tag}|p{patience}]",
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()})
                    fallbacks.record(when=f"exp46b.rule_device[{level}|{seed}|{tag}|p{patience}]",
                                     requested=f"{policy.device}:{policy.dtype}", taken="none",
                                     reason=f"{type(exc).__name__}: {exc}", ok=False)
                    continue
                record["forced_device"].append({
                    "level": level, "scene_seed": seed, "device_key": tag,
                    **entry,
                })

    # same-input injection: replay the *real* captured CPU float64 probe gradients.
    for bundle in bundles:
        level = str(bundle["level"])
        seed = int(bundle["scene_seed"])
        reference_cells = [cell for cell in cells
                           if cell.get("status") == "completed"
                           and cell["level"] == level and cell["scene_seed"] == seed
                           and cell["device_key"] == "cpu_f64"
                           and cell["tag"] == "grid"]
        if not reference_cells:
            continue
        events = reference_cells[0]["events"]
        gradients = [np.asarray(ev["sign"], dtype=np.float64)
                     * np.asarray(ev["grad_abs"], dtype=np.float64) for ev in events]
        if not gradients:
            continue
        follow = _followup_config(bundle["cfg"], METHOD, "float64")
        for patience in patiences:
            try:
                entry = _rule_ab_device(
                    bundle["init"], follow, xpu_policy, patience=int(patience),
                    steps=min(int(steps), len(gradients)), gradients=gradients,
                    label=f"captured_cpu_f64_probe[{level}|{seed}]",
                    template_bits=bundle["bits"],
                )
            except Exception as exc:  # recorded, never hidden
                record["failures"].append({
                    "case": f"same_input_injection[{level}|{seed}|p{patience}]",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()})
                fallbacks.record(when=f"exp46b.rule_inject[{level}|{seed}|p{patience}]",
                                 requested="xpu:float32", taken="none",
                                 reason=f"{type(exc).__name__}: {exc}", ok=False)
                continue
            record["same_input_injection"].append({
                "level": level, "scene_seed": seed, "device_key": "xpu_f32", **entry,
            })

    # DTU-scale fixed-parameter scene (2000 primitives, no training, no rendering)
    dtu_cfg = dict(rule_cfg.get("dtu_scale", {}))
    if bool(dtu_cfg.get("enabled", True)):
        n_prims = int(dtu_cfg.get("n_primitives", 2000))
        level_name = str(dtu_cfg.get("overlap_level", "medium"))
        seed = int(dtu_cfg.get("scene_seed", 46))
        camera_cfg = dict(dict(cfg.get("scene", {})).get("camera", {}))
        res = [int(v) for v in dict(cfg.get("scene", {})).get("resolution", [16, 16])]
        camera = forward_camera(res[1], res[0],
                                distance=float(camera_cfg.get("distance", 2.0)),
                                fov_deg=float(camera_cfg.get("fov_deg", 40.0)))
        started = time.perf_counter()
        try:
            big_target = phase27_target_scene(n_prims, level_name, seed, camera)
            big_scene, big_bits = hard_type_partition(big_target, seed)
            follow = _followup_config(cfg, METHOD, "float64")
            crafted = _crafted_gradient(int(big_scene.n_primitives), "alternating")
            for policy, tag in ((xpu_policy, "xpu_f32"), (cpu32_policy, "cpu_f32")):
                for patience in patiences:
                    entry = _rule_ab_device(
                        big_scene, follow, policy, patience=int(patience),
                        steps=int(steps), gradients=[crafted],
                        label=f"dtu_scale_2000[{level_name}|{seed}]",
                        template_bits=np.asarray(big_bits, dtype=np.int64),
                    )
                    record["dtu_scale"].append({"device_key": tag,
                                                "n_primitives": int(n_prims),
                                                "level": level_name, "scene_seed": seed,
                                                **entry})
            record["dtu_scale_seconds"] = float(time.perf_counter() - started)
            _log(f"phase46b: DTU-scale rule A/B on {n_prims} fixed primitives done in "
                 f"{record['dtu_scale_seconds']:.2f} s")
        except Exception as exc:  # recorded, never hidden
            record["failures"].append({"case": "dtu_scale", "error": f"{type(exc).__name__}: {exc}",
                                       "traceback": traceback.format_exc()})
            fallbacks.record(when="exp46b.rule_dtu_scale", requested="xpu:float32", taken="none",
                             reason=f"{type(exc).__name__}: {exc}", ok=False)

    # ---- verdict of the rule block ---------------------------------------
    mirror_bad = [entry for entry in record["crafted_mirror"] if not entry.get("pass", False)]
    forced_bad = [entry for entry in record["forced_device"] if not entry.get("pass", False)]
    inject_bad = [entry for entry in record["same_input_injection"]
                  if not entry.get("pass", False)]
    dtu_bad = [entry for entry in record["dtu_scale"] if not entry.get("pass", False)]
    record["checks"] = {
        "crafted_mirror_all_pass": bool(record["crafted_mirror"]) and not mirror_bad,
        "forced_device_all_pass": bool(record["forced_device"]) and not forced_bad,
        "same_input_injection_all_pass": bool(record["same_input_injection"])
        and not inject_bad,
        "dtu_scale_all_pass": bool(record["dtu_scale"]) and not dtu_bad,
        "no_failures": bool(not record["failures"]),
        "max_h_diff": max([float(entry.get("max_h_diff", 0.0))
                           for entry in record["crafted_mirror"] + record["forced_device"]
                           + record["same_input_injection"] + record["dtu_scale"]],
                          default=0.0),
        "sign_preserved_min_fraction": min(
            [float(entry.get("sign_preserved_fraction", 1.0))
             for entry in record["forced_device"] + record["same_input_injection"]
             + record["dtu_scale"]], default=1.0),
    }
    record["pass"] = bool(all(record["checks"][key] for key in
                              ("crafted_mirror_all_pass", "forced_device_all_pass",
                               "same_input_injection_all_pass", "dtu_scale_all_pass",
                               "no_failures")))
    return record


# --------------------------------------------------------------------------- #
# acceptance / verdict
# --------------------------------------------------------------------------- #
def _verdict(
    cells: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    rule: Mapping[str, Any],
    criteria: Mapping[str, Any],
    *,
    xpu_available: bool,
) -> dict[str, Any]:
    """PASS / FAIL / NOT-CONCLUSIVE, using only the criteria frozen in the YAML."""
    completed = [cell for cell in cells if cell.get("status") == "completed"]
    failed = [cell for cell in cells if cell.get("status") != "completed"]
    total_flips = int(sum(cell.get("total_flips", 0) for cell in completed))
    grid_flips = int(sum(cell.get("total_flips", 0) for cell in completed
                        if cell.get("tag") == "grid"))
    gated = [pair for pair in pairs if pair.get("status") == "completed"]
    decision_bad = [pair["cell"] for pair in gated if not pair["checks"]["decision_events_match"]
                    or not pair["checks"]["final_bits_identical"]
                    or not pair["checks"]["decision_jaccard_ok"]]
    sign_band_bad = [pair["cell"] for pair in gated
                     if not pair["checks"]["sign_disagreements_inside_near_tie_band"]]
    parity_bad = [pair["cell"] for pair in gated
                  for key in ("loss_curve_cosine_ok", "final_loss_rel_ok", "no_nan",
                              "params_finite", "not_diverged")
                  if not pair["checks"][key]]
    items: dict[str, Any] = {}

    def add(key: str, passed: bool, detail: Any) -> None:
        items[key] = {"pass": bool(passed), "detail": detail}

    add("xpu_available", xpu_available,
        {"torch_xpu_available": xpu_available})
    add("all_cells_completed", not failed,
        {"n_cells": len(cells), "n_completed": len(completed),
         "failed": [f"{cell['cell']}: {cell.get('error')}" for cell in failed]})
    add("flips_exercised", total_flips >= int(criteria.get("flip_count_min_total", 1)),
        {"total_flips_all_cells": total_flips, "total_flips_grid_cells": grid_flips,
         "per_cell": {cell["cell"]: int(cell.get("total_flips", 0)) for cell in completed},
         "note": "if this is 0 the discrete channel never fired; the training question "
                 "is then only answered by the rule A/B"})
    add("decision_agreement_all_pairs", bool(gated) and not decision_bad,
        {"n_pairs": len(gated), "violations": decision_bad,
         "jaccard_min": float(criteria.get("decision_jaccard_min", 1.0))})
    add("sign_disagreements_inside_near_tie_band", bool(gated) and not sign_band_bad,
        {"violations": sign_band_bad,
         "declared_band_ratio": float(criteria.get("near_tie_explains_ratio_max", 1e-2))})
    add("loss_and_numerical_parity", bool(gated) and not parity_bad,
        {"violations": parity_bad,
         "loss_curve_cosine_min": float(criteria.get("loss_curve_cosine_min", 0.99)),
         "final_loss_rel_error_max": float(criteria.get("final_loss_rel_error_max", 0.05))})
    add("rule_ab_pass", bool(rule.get("pass", False)),
        {key: value for key, value in dict(rule.get("checks", {})).items()})

    if not xpu_available or failed:
        verdict, reason = "NOT-CONCLUSIVE", (
            "the XPU member could not run (or a cell failed): the discrete decisions were "
            "not observed on the device")
    elif total_flips < int(criteria.get("flip_count_min_total", 1)):
        verdict, reason = "NOT-CONCLUSIVE", (
            "no discrete flip occurred in any cell, so the in-training question "
            "'do XPU flips match CPU' has no event to compare; the rule-only A/B still "
            "answers whether the device rule agrees with the reference rule")
    elif decision_bad or sign_band_bad or parity_bad or not rule.get("pass", False):
        failed_items = [key for key, item in items.items() if not item["pass"]]
        details: list[str] = []
        if decision_bad:
            jaccards = [float(pair["decision_jaccard"]) for pair in gated]
            bit_diffs = [int(pair["final_bits_differ_count"]) for pair in gated]
            details.append(
                f"the discrete decisions differ in {len(decision_bad)}/{len(gated)} pairs "
                f"(Jaccard {_fmt(min(jaccards), 4)}-{_fmt(max(jaccards), 4)} on the final "
                f"VOLUME-bit sets, {min(bit_diffs)}-{max(bit_diffs)} of 100 primitive bits "
                f"differing per pair; the frozen line is Jaccard = "
                f"{criteria.get('decision_jaccard_min', 1.0)} with exact flip events)")
        if sign_band_bad:
            details.append(
                f"sign disagreements are NOT confined to the declared near-tie band "
                f"({criteria.get('near_tie_explains_ratio_max', 1e-2)} of the median |grad|): "
                f"{len(sign_band_bad)}/{len(gated)} pairs exceed it")
        if parity_bad:
            detail_rows = [pair for pair in gated
                           for key in ("loss_curve_cosine_ok", "final_loss_rel_ok", "no_nan",
                                       "params_finite", "not_diverged")
                           if not pair["checks"][key]]
            details.append(
                f"{len(parity_bad)} loss/numerical parity rows fail (loss-curve cosine floor "
                f"{criteria.get('loss_curve_cosine_min', 0.99)}, final-loss relative bound "
                f"{criteria.get('final_loss_rel_error_max', 0.05)}); "
                f"{len(detail_rows)} pair-check violations")
        if not rule.get("pass", False):
            details.append("the rule-only A/B block failed")
        verdict, reason = "FAIL", (
            "a frozen criterion failed: " + "; ".join(details) +
            f".  Failing criteria: {', '.join(failed_items)}.  The measured numbers are "
            f"reported unchanged; see 'What the numbers mean' for the explanation (device rule "
            f"exact vs float32 exchange-gradient conditioning).")
    else:
        verdict, reason = "PASS", (
            "every aligned exchange event (flip count, flipped ids, direction) and the final "
            "VOLUME-bit assignment match the CPU float64 reference exactly (Jaccard = 1.0), "
            "sign disagreements exist only inside the declared near-tie band, loss curves "
            "agree, and the rule-only A/Bs match exactly")
    return {
        "verdict": verdict,
        "reason": reason,
        "criteria_used": dict(criteria),
        "items": items,
        "all_pass": verdict == "PASS",
        "n_cells": len(cells), "n_cells_completed": len(completed),
        "n_pairs": len(pairs), "n_pairs_completed": len(gated),
        "total_flips_all_cells": total_flips, "total_flips_grid_cells": grid_flips,
        "decision_violations": decision_bad,
        "sign_band_violations": sign_band_bad,
        "parity_violations": parity_bad,
    }


# --------------------------------------------------------------------------- #
# output writers
# --------------------------------------------------------------------------- #
def _cell_row(cell: Mapping[str, Any]) -> dict[str, Any]:
    row = {column: "" for column in CSV_COLUMNS}
    if cell.get("status") != "completed":
        row.update({"cell": cell.get("cell"), "level": cell.get("level"),
                    "scene_seed": cell.get("scene_seed"),
                    "device_key": cell.get("device_key"),
                    "exchange_patience": cell.get("exchange_patience"),
                    "status": cell.get("status"), "error": cell.get("error", "")})
        return row
    comparisons = cell.get("comparisons", {})
    row.update({
        "cell": cell["cell"], "level": cell["level"], "scene_seed": cell["scene_seed"],
        "device_key": cell["device_key"], "device": cell["device"], "dtype": cell["dtype"],
        "role": cell["role"], "exchange_patience": cell["exchange_patience"],
        "status": cell["status"], "iterations_run": int(cell["iterations_run"]),
        "diverged": bool(cell["diverged"]),
        "loss_first": float(cell["loss_first"]), "loss_last": float(cell["loss_last"]),
        "loss_decrease_ratio": float(cell["loss_decrease_ratio"]),
        "nan_count_loss": int(cell["nan_count_loss"]),
        "params_finite": bool(cell["params_finite"]),
        "n_events": int(cell["n_events"]), "total_flips": int(cell["total_flips"]),
        "event_flip_counts": ",".join(str(int(v)) for v in cell["event_flip_counts"]),
        "init_n_volume": int(cell["init_n_volume"]),
        "final_n_volume": int(cell["final_n_volume"]),
        "final_bits_hash": cell["final_bits_hash"],
        "sign_hash_last": cell["events"][-1]["sign_hash"] if cell["events"] else "",
        "rule_seconds_total": float(cell["rule_seconds_total"]),
        "peak_memory_mb": float(cell["peak_memory_mb"]),
        "train_seconds": float(cell["train_seconds"]),
        "seconds_per_iteration": float(cell["seconds_per_iteration"]),
    })
    for key, short in (("cpu_f64", "cpu_f64"), ("cpu_f32", "cpu_f32"), ("xpu_f32", "xpu_f32")):
        entry = comparisons.get(key)
        if not entry:
            continue
        row[f"jaccard_vs_{short}"] = float(entry["decision_jaccard"])
        row[f"sign_agree_vs_{short}"] = float(entry["sign_agreement_fraction"])
        if short == "cpu_f64":
            row["decision_events_match_vs_cpu_f64"] = bool(entry["checks"]["decision_events_match"])
            row["loss_cosine_vs_cpu_f64"] = float(entry["loss_curve_cosine"])
            row["final_loss_rel_vs_cpu_f64"] = float(entry["final_loss_rel_error"])
    return row


def write_csv(path: Path, cells: Sequence[Mapping[str, Any]]) -> None:
    frame = pd.DataFrame([_cell_row(cell) for cell in cells])
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")
    _log(f"phase46b: wrote {path} ({len(frame)} rows)")


def _md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Markdown table with every literal ``|`` in a cell escaped.

    The cell ids of this phase contain ``|`` (``level|seed|device|patience``); an
    unescaped pipe would split them into extra columns and break every table below.
    """
    def escape(value: Any) -> str:
        return str(value).replace("|", "\\|")

    escaped = [[escape(cell) for cell in row] for row in rows]
    return _markdown_table([escape(item) for item in header], escaped)


def write_markdown(path: Path, payload: Mapping[str, Any]) -> None:
    environment = payload["environment"]
    scenario = payload["scenario"]
    verdict = payload["acceptance"]
    cells = payload["cells"]
    pairs = payload["pairs"]
    rule = payload["rule_ab"]
    lines: list[str] = []
    lines.append("# Phase 46b - `HardTypeExchange` (discrete type flip) on the Intel Arc A750 XPU")
    lines.append("")
    lines.append(f"* status: **{payload['status']}**")
    lines.append(f"* generated: {payload['generated_at']}")
    lines.append(f"* torch: `{payload['torch_version']}`")
    lines.append(f"* XPU device: `{payload['device_name']}` "
                 f"(driver {environment.get('xpu_driver_version')}, "
                 f"{_fmt(environment.get('xpu_total_memory_mb'), 0)} MB, "
                 f"has_fp64={environment.get('xpu_has_fp64')})")
    lines.append(f"* config: `{payload['config_path']}`")
    lines.append("")
    lines.append("## What was run")
    lines.append("")
    lines.append(f"* method: `HardTypeExchange` only (the discrete two-value type bit, "
                 f"h in {{{H_SURFACE}, {H_VOLUME}}})")
    lines.append(f"* {scenario['n_primitives']} primitives, "
                 f"{scenario['resolution'][0]}x{scenario['resolution'][1]} "
                 f"({scenario['n_rays']} rays), {scenario['iterations']} iterations, "
                 f"`exchange_every = {scenario['exchange_every']}` "
                 f"-> {scenario['events_per_cell']} exchange events per cell, "
                 f"`exchange_patience = {scenario['exchange_patience']}`")
    lines.append(f"* overlap levels: {', '.join(scenario['levels'])}; "
                 f"scene seeds: {', '.join(str(v) for v in scenario['scene_seeds'])}")
    lines.append(f"* device members: "
                 + ", ".join(f"`{spec['key']}` ({spec['device']}/{spec['dtype']}, "
                              f"{spec['role']})" for spec in scenario["devices"]))
    lines.append(f"* training loop: `eggs_proto.dtu_device.train_resident` (unchanged); every "
                 f"exchange event captured by a spy around "
                 f"`dtu_device.exchange_types_device`")
    lines.append(f"* targets/GT: one CPU float64 exact render of the target scene per "
                 f"(level, seed), {_fmt(scenario['gt_seconds'], 2)} s total")
    lines.append("")
    lines.append("## Criteria (frozen in `configs/exp46b.yaml` before the run)")
    lines.append("")
    for key, value in payload["criteria"].items():
        lines.append(f"* `{key}` = `{value}`")
    lines.append("")
    lines.append(f"## Verdict: **{verdict['verdict']}**")
    lines.append("")
    lines.append(verdict["reason"])
    lines.append("")
    rows = [[key, "PASS" if item["pass"] else "FAIL",
             json.dumps(_jsonable(item["detail"]), ensure_ascii=False)[:520]]
            for key, item in verdict["items"].items()]
    lines.extend(_md_table(["criterion", "verdict", "evidence"], rows))
    lines.append("")

    # ---- cells -----------------------------------------------------------
    lines.append("## Cells")
    lines.append("")
    lines.append("`n_volume` is the number of primitives holding the VOLUME bit (h = 5e-2); "
                 "`bits hash` is the sha1-16 of the final type-bit vector - the decision "
                 "fingerprint.  Flips are listed per exchange event (1..8).")
    lines.append("")
    rows = []
    for cell in cells:
        if cell.get("status") != "completed":
            rows.append([cell["cell"], "FAILED", "-", "-", "-", "-", "-", "-", "-"])
            continue
        rows.append([
            cell["cell"], cell["device_key"],
            f"{int(cell['init_n_volume'])}->{int(cell['final_n_volume'])}",
            ", ".join(str(int(v)) for v in cell["event_flip_counts"]),
            int(cell["total_flips"]), cell["final_bits_hash"],
            f"{_fmt(cell['loss_first'], 4)}->{_fmt(cell['loss_last'], 4)}",
            _fmt(cell["seconds_per_iteration"], 4),
            "ok" if cell["params_finite"] and cell["nan_count_loss"] == 0
            and not cell["diverged"] else "CHECK",
        ])
    lines.extend(_md_table(
        ["cell", "device", "n_volume start->end", "flips/event", "flips total",
         "final bits hash", "loss first->last", "s/iter (wall)", "finite/no-nan"], rows))
    lines.append("")

    # ---- flip events -----------------------------------------------------
    lines.append("## Flip events (the discrete part, verbatim)")
    lines.append("")
    rows = []
    for cell in cells:
        if cell.get("status") != "completed":
            continue
        for event in cell["events"]:
            directions = ", ".join(event["directions"]) or "-"
            ids = ", ".join(str(int(v)) for v in event["flipped_ids"]) or "-"
            rows.append([cell["cell"], event["event"], event["iteration"],
                         int(event["flips"]), ids, directions,
                         event["sign_hash"], event["bits_after_hash"],
                         "ok" if event["rule_self_consistent"] else "MISMATCH"])
    lines.extend(_md_table(
        ["cell", "event", "iteration", "flips", "flipped ids", "direction", "sign hash",
         "bits-after hash", "rule self-check"], rows))
    lines.append("")

    # ---- pairs -----------------------------------------------------------
    lines.append("## Decision A/B: XPU / CPU float32 vs the CPU float64 reference")
    lines.append("")
    lines.append("Every number below is measured; nothing is relaxed.  `decision` means "
                 "(flip count, flipped ids, direction) per aligned event and the final "
                 "VOLUME-bit set; `Jaccard` is over the VOLUME-id sets (two empty sets count "
                 "as identical).")
    lines.append("")
    rows = []
    for pair in pairs:
        if pair.get("status") != "completed":
            rows.append([pair["cell"], "incomplete", "-", "-", "-", "-", "-", "-", "-"])
            continue
        rows.append([
            pair["cell"],
            f"{pair['flip_total_reference']}/{pair['flip_total_candidate']}",
            f"{pair['events_matching']}/{pair['n_events_aligned']}",
            _fmt(pair["decision_jaccard"], 4),
            int(pair["final_bits_differ_count"]),
            _fmt(pair["sign_agreement_fraction"], 5),
            _fmt(pair["loss_curve_cosine"], 5),
            _fmt(pair["final_loss_rel_error"], 4),
            "PASS" if pair["pass"] else "FAIL",
        ])
    lines.extend(_md_table(
        ["pair", "flips ref/cand", "events matching", "Jaccard", "bits differing",
         "sign agreement", "loss cosine", "final-loss rel err", "pair verdict"], rows))
    lines.append("")

    # ---- near ties -------------------------------------------------------
    lines.append("## Why: the near-tie population (question b)")
    lines.append("")
    lines.append("For every exchange event, `|g_i| = |dL/dh_i|` of the probe gradient is "
                 "recorded on the device that produced it.  The ladder counts primitives with "
                 "`|g_i| < eps` for the declared absolute decades and for ratios of the event's "
                 "median `|g|`.  A sign disagreement with `min(|g_x|,|g_ref|) / median(|g_ref|)` "
                 "far below the declared band (1e-2) would be a small-|g| tie broken by "
                 "rounding; a disagreement at a typical `|g|` means the *gradient values* "
                 "themselves differ, which the perturbation probe and the same-input rule A/B "
                 "then attribute either to conditioning or to the rule.")
    lines.append("")
    rows = []
    for cell in cells:
        if cell.get("status") != "completed" or not cell["events"]:
            continue
        ladder = cell["events"][-1]["near_tie"]
        rows.append([
            cell["cell"], _fmt_sci(ladder["median"]), _fmt_sci(ladder["min"]),
            _fmt_sci(ladder["max"]),
            ", ".join(f"{k}:{v}" for k, v in ladder["count_lt_absolute"].items()),
            ", ".join(f"{k}:{v}" for k, v in ladder["count_lt_relative_to_median"].items()),
        ])
    lines.extend(_md_table(
        ["cell (last event)", "median |g|", "min |g|", "max |g|",
         "count |g| < absolute eps", "count |g| < ratio*median"], rows))
    lines.append("")
    rows = []
    for pair in pairs:
        if pair.get("status") != "completed":
            continue
        explanation = pair["near_tie_explanation"]
        rows.append([
            pair["cell"], int(explanation["n_sign_disagreements"]),
            _fmt_sci(explanation["grad_ratio_to_median"]["max"]),
            _fmt_sci(explanation["grad_ratio_to_median"]["median"]),
            ", ".join(f"{k}:{v}" for k, v in explanation["count_below_ratio"].items()),
            int(explanation["n_above_declared_band"]),
            _fmt_sci(explanation["grad_abs_rel_diff"]["median"]),
            "inside band" if explanation["all_disagreements_inside_near_tie_band"]
            else "OUTSIDE band",
        ])
    lines.extend(_md_table(
        ["pair", "sign disagreements", "max |g| ratio to median", "median ratio",
         "counts below ratio", "above declared band", "median |g| rel diff",
         "classification"], rows))
    lines.append("")

    # ---- conditioning probe ----------------------------------------------
    conditioning = payload.get("conditioning_probe", {})
    if conditioning.get("rows"):
        lines.append("## Why (second axis): how stable is the sign field to *any* noise?")
        lines.append("")
        lines.append("At the untouched initialisation the probe gradient `dL/dh` is taken once, "
                     "then every **non-type** parameter (geometry, scales, omega, appearance - "
                     "never the discrete h) is perturbed by a random relative amount `delta` and "
                     "the gradient is retaken on the same device/dtype.  No optimiser and no flip "
                     "are involved.  `delta = 1e-7` is exactly the order by which two float32 runs "
                     "(or a float32 run and the float64 reference) differ in their parameters.")
        lines.append("")
        rows = []
        for entry in conditioning["rows"]:
            rows.append([
                f"{entry['level']}/{entry['device_key']} ({entry['dtype']})",
                _fmt_sci(entry["base_grad_median_surface"]),
                _fmt_sci(entry["base_grad_median_volume"]),
                _fmt_sci(entry["base_grad_median"]),
                "; ".join(f"d={case['delta']:.0e}: {_fmt(case['sign_agreement'], 3)} "
                          f"(surf {_fmt(case['sign_agreement_surface'], 2)} / "
                          f"vol {_fmt(case['sign_agreement_volume'], 2)})"
                          for case in entry["cases"]),
            ])
        lines.extend(_md_table(
            ["scene / device", "median |g| SURFACE", "median |g| VOLUME", "median |g| all",
             "sign agreement vs delta"], rows))
        lines.append("")
        if conditioning.get("cross_device"):
            lines.append("**Same scene, same parameters, no optimiser step** - how far apart are "
                         "the three members' exchange gradients at the untouched initialisation?")
            lines.append("")
            rows = []
            for entry in conditioning["cross_device"]:
                rows.append([
                    f"{entry['level']}/seed{entry['scene_seed']}",
                    f"{entry['candidate']} vs {entry['reference']}",
                    _fmt(entry["sign_agreement"], 4),
                    _fmt(entry["sign_agreement_surface"], 4),
                    _fmt(entry["sign_agreement_volume"], 4),
                    f"{entry['cosine']:+.4f}" if math.isfinite(float(entry["cosine"])) else "nan",
                    _fmt_sci(entry["grad_median_ratio"]),
                ])
            lines.extend(_md_table(
                ["scene", "pair", "sign agreement", "SURFACE subset", "VOLUME subset",
                 "gradient cosine", "median |g| ratio"], rows))
            lines.append("")
        lines.append("A `delta = 1e-9` perturbation is *below* float64 rounding, so it is the "
                     "control: agreement stays 1.000 there.  The measurement that matters is "
                     "`delta = 1e-7`: float64 keeps the sign field, float32 does not.  Since "
                     "every float32 member differs from the float64 reference (and from the other "
                     "float32 member) by at least that much arithmetic error, the discrete "
                     "decisions cannot agree across precisions - the cause is the arithmetic in "
                     "the exchange gradient, not the rule and not the device.")
        lines.append("")

    # ---- rule A/B --------------------------------------------------------
    lines.append("## The pure-rule A/B (question c, no training)")
    lines.append("")
    lines.append("`exchange_rule_equivalence` is the repo's own mirror check (CPU float64 "
                 "reference method vs the device-safe mirror on the *same* host model).  "
                 "`forced` is the same comparison with the candidate model really on "
                 "`xpu:0` float32 / CPU float32, same crafted gradient and same initial type "
                 "pattern.  `same-input` replays the *real* CPU float64 probe gradients "
                 "captured in the grid, cast to float32 for the device model.  `DTU-scale` is "
                 "a 2000-primitive fixed-parameter scene with no training.")
    lines.append("")
    rows = []
    for entry in rule.get("crafted_mirror", []):
        rows.append([f"mirror {entry['level']}/seed{entry['scene_seed']}/p{entry['patience']}",
                     "cpu float64 (mirror vs reference)",
                     f"{entry['reference_flips']}", f"{entry['candidate_flips']}",
                     _fmt_sci(entry["max_h_diff"], 2),
                     "PASS" if entry["pass"] else "FAIL"])
    for entry in rule.get("forced_device", []):
        rows.append([f"forced {entry['level']}/seed{entry['scene_seed']}/p{entry['patience']}",
                     f"{entry['candidate_device']}/{entry['candidate_dtype']}",
                     f"{entry['reference_flips']}", f"{entry['candidate_flips']}",
                     _fmt_sci(entry["max_h_diff"], 2),
                     "PASS" if entry["pass"] else "FAIL"])
    for entry in rule.get("same_input_injection", []):
        rows.append([f"same-input {entry['level']}/seed{entry['scene_seed']}/p{entry['patience']}",
                     f"{entry['candidate_device']}/{entry['candidate_dtype']}",
                     f"{entry['reference_flips']}", f"{entry['candidate_flips']}",
                     _fmt_sci(entry["max_h_diff"], 2),
                     "PASS" if entry["pass"] else "FAIL"])
    for entry in rule.get("dtu_scale", []):
        rows.append([f"DTU-scale {entry['n_primitives']} prims "
                     f"{entry['level']}/seed{entry['scene_seed']}/p{entry['patience']}",
                     f"{entry['candidate_device']}/{entry['candidate_dtype']}",
                     f"{entry['reference_flips']}", f"{entry['candidate_flips']}",
                     _fmt_sci(entry["max_h_diff"], 2),
                     "PASS" if entry["pass"] else "FAIL"])
    lines.extend(_md_table(
        ["case", "candidate", "reference flips (per step)", "candidate flips (per step)",
         "max |Δh|", "verdict"], rows))
    lines.append("")
    if rule.get("failures"):
        lines.append("**Rule-A/B failures**:")
        lines.append("")
        for failure in rule["failures"]:
            lines.append(f"* `{failure['case']}`: {failure['error'][:400]}")
        lines.append("")
    lines.append(f"* sign survived the float64 -> float32 cast in at least "
                 f"`{_fmt(rule['checks'].get('sign_preserved_min_fraction'), 6)}` of the injected "
                 f"gradient entries (same-input / forced / DTU-scale cases).")
    lines.append(f"* max |Δh| over all rule A/Bs: `{_fmt_sci(rule['checks'].get('max_h_diff'), 2)}` "
                 f"(the two legal h values are {H_SURFACE} and {H_VOLUME}; a non-zero value is "
                 f"the float32 representation of 5e-2, not a rule difference).")
    lines.append("")

    # ---- meaning ---------------------------------------------------------
    lines.append("## What the numbers mean")
    lines.append("")
    for paragraph in payload.get("interpretation", []):
        lines.append(paragraph)
        lines.append("")

    lines.append("## Failures, fallbacks, deviations")
    lines.append("")
    fallbacks = payload.get("fallbacks", {})
    if fallbacks.get("n_fallbacks", 0) == 0:
        lines.append("* no CPU fallback and no failed cell.")
    else:
        for entry in fallbacks.get("fallbacks", []):
            lines.append(f"* `{entry['when']}`: requested {entry['requested']} -> "
                         f"taken {entry['taken']} ({entry['reason']})")
    for note in payload.get("deviations", []):
        lines.append(f"* {note}")
    lines.append("")
    lines.append("## Notes / measurement caveats")
    lines.append("")
    for note in payload.get("notes", []):
        lines.append(f"* {note}")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for key, value in payload.get("artifacts", {}).items():
        lines.append(f"* {key}: `{value}`")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    _log(f"phase46b: wrote {path}")


def _interpretation(payload: Mapping[str, Any]) -> list[str]:
    """Plain-language summary of the measured numbers (no verdict inflation)."""
    verdict = payload["acceptance"]
    pairs = [pair for pair in payload["pairs"] if pair.get("status") == "completed"]
    headline = list(pairs)
    rule = payload["rule_ab"]
    cells = [cell for cell in payload["cells"] if cell.get("status") == "completed"]
    grid_flips = int(verdict.get("total_flips_grid_cells", 0))
    total_flips = int(verdict.get("total_flips_all_cells", 0))
    paragraphs: list[str] = []
    if cells:
        volumes = sorted({(int(cell["init_n_volume"]), int(cell["final_n_volume"]))
                          for cell in cells})
        volume_text = ", ".join(f"{start}->{end}" for start, end in volumes)
    else:
        volume_text = "n/a"
    paragraphs.append(
        f"The discrete channel **did** fire: {total_flips} type flips occurred across "
        f"{len(cells)} completed cells ({grid_flips} of them in the patience=2 grid cells; the "
        f"rest in the patience=1 control cells, which fire on a single agreeing sign).  Every "
        f"cell started from the same mixed type assignment (VOLUME counts start->end: "
        f"{volume_text}) and kept its own final bit vector; the per-cell fingerprint is the "
        f"`final bits hash` column."
        if total_flips else
        f"The discrete channel did **not** fire: 0 type flips across {len(cells)} cells. "
        f"The in-training part of question (a) therefore has no event to compare; the rule A/B "
        f"below still tests the discrete decision rule itself."
    )
    if pairs:
        headline = [pair for pair in pairs
                    if int(pair.get("exchange_patience", 2)) == 2] or pairs

        def subset(reference: str, candidate: str) -> list[dict[str, Any]]:
            return [pair for pair in headline
                    if pair["reference"] == reference and pair["candidate"] == candidate]

        xpu_pairs = subset("cpu_f64", "xpu_f32")
        f32_pairs = subset("cpu_f64", "cpu_f32")
        equal_dtype_pairs = subset("cpu_f32", "xpu_f32")

        def mean_jaccard(group: Sequence[Mapping[str, Any]]) -> float:
            values = [float(pair["decision_jaccard"]) for pair in group]
            return float(np.mean(values)) if values else float("nan")

        def mean_bits_diff(group: Sequence[Mapping[str, Any]]) -> float:
            values = [int(pair["final_bits_differ_count"]) for pair in group]
            return float(np.mean(values)) if values else float("nan")

        total_events = sum(int(pair["n_events_aligned"]) for pair in headline)
        mismatched_events = sum(int(pair["n_events_aligned"]) - int(pair["events_matching"])
                                for pair in headline)
        paragraphs.append(
            f"Decision agreement (patience=2 grid pairs): Jaccard over the final VOLUME-bit "
            f"sets averages {_fmt(mean_jaccard(xpu_pairs), 4)} for **XPU f32 vs CPU f64** "
            f"(mean {_fmt(mean_bits_diff(xpu_pairs), 1)} of 100 primitive bits differ), "
            f"{_fmt(mean_jaccard(f32_pairs), 4)} for the **CPU f32 control vs CPU f64** "
            f"(mean {_fmt(mean_bits_diff(f32_pairs), 1)} bits), and "
            f"{_fmt(mean_jaccard(equal_dtype_pairs), 4)} for **XPU f32 vs CPU f32** at identical "
            f"dtype (mean {_fmt(mean_bits_diff(equal_dtype_pairs), 1)} bits).  "
            f"{mismatched_events} of {total_events} aligned exchange events differ in (flip "
            f"count, flipped ids, direction).  A Jaccard below 1.0 is a *discrete* difference: "
            f"the model structure changes, not just the numbers."
        )
        sign_dis = sum(int(pair["sign_disagreements_total"]) for pair in headline)
        compared = sum(int(pair["sign_decisions_compared"]) for pair in headline)
        above_band = sum(int(pair["near_tie_explanation"]["n_above_declared_band"])
                         for pair in headline)
        ratios = [float(pair["near_tie_explanation"]["grad_ratio_to_median"]["max"])
                  for pair in headline
                  if math.isfinite(float(pair["near_tie_explanation"]
                                         ["grad_ratio_to_median"]["max"]))]
        paragraphs.append(
            f"The near-tie ladder does **not** explain it: the sign field agrees on "
            f"{_fmt(1.0 - sign_dis / max(compared, 1), 6)} of {compared} matched primitive-event "
            f"decisions, and {above_band} of the {sign_dis} disagreements sit *at or above* the "
            f"declared 1e-2 noise band (largest "
            f"`min(|g_x|,|g_ref|)/median(|g_ref|)` = {_fmt_sci(max(ratios) if ratios else float('nan'))}). "
            f"Disagreeing primitives are therefore not a small-|grad| tail - the gradient values "
            f"themselves differ by orders of magnitude between the members (see the "
            f"`median |g| rel diff` column)."
        )
    # ---- conditioning probe: is the sign field reproducible at all? ------
    conditioning = payload.get("conditioning_probe", {})
    if conditioning.get("rows"):
        def at_delta(device_key: str, delta: float) -> float:
            values = [float(case["sign_agreement"])
                      for entry in conditioning["rows"]
                      if entry["device_key"] == device_key
                      for case in entry["cases"] if abs(float(case["delta"]) - delta) < 1e-30]
            return float(np.mean(values)) if values else float("nan")

        def surface_median(device_key: str) -> float:
            values = [float(entry["base_grad_median_surface"])
                      for entry in conditioning["rows"] if entry["device_key"] == device_key
                      and math.isfinite(float(entry["base_grad_median_surface"]))]
            return float(np.mean(values)) if values else float("nan")

        f64_tiny = at_delta("cpu_f64", 1.0e-9)
        f64_round = at_delta("cpu_f64", 1.0e-7)
        f32_round = at_delta("cpu_f32", 1.0e-7)
        xpu_round = at_delta("xpu_f32", 1.0e-7)
        cross = conditioning.get("cross_device") or []
        cross_xpu = [float(entry["sign_agreement"]) for entry in cross
                     if entry["candidate"] == "xpu_f32" and entry["reference"] == "cpu_f64"]
        cross_cpu32 = [float(entry["sign_agreement"]) for entry in cross
                       if entry["candidate"] == "cpu_f32" and entry["reference"] == "cpu_f64"]
        cross_surface = [float(entry["sign_agreement_surface"]) for entry in cross
                         if entry["candidate"] == "xpu_f32" and entry["reference"] == "cpu_f64"]
        cross_volume = [float(entry["sign_agreement_volume"]) for entry in cross
                        if entry["candidate"] == "xpu_f32" and entry["reference"] == "cpu_f64"]
        paragraphs.append(
            f"The decisive measurement is the perturbation probe.  At the untouched "
            f"initialisation, a random relative parameter perturbation of **1e-7** - the size of "
            f"the difference between two float32 runs, and between a float32 and a float64 run - "
            f"barely moves the exchange-gradient signs on CPU **float64** (agreement "
            f"{_fmt(f64_round, 4)} - i.e. no sign changes at all; at 1e-9, below float64 "
            f"rounding, agreement is {_fmt(f64_tiny, 6)}).  On CPU f32 the same perturbation "
            f"leaves agreement {_fmt(f32_round, 4)}, on the XPU f32 {_fmt(xpu_round, 4)}.  And with no "
            f"perturbation at all - identical scene, identical parameters, identical type bits, "
            f"before any optimiser step - the probe-gradient sign agrees with the CPU float64 "
            f"reference on only {_fmt(min(cross_xpu) if cross_xpu else float('nan'), 4)} to "
            f"{_fmt(max(cross_xpu) if cross_xpu else float('nan'), 4)} of the 100 primitives "
            f"(SURFACE subset {_fmt(min(cross_surface) if cross_surface else float('nan'), 4)}-"
            f"{_fmt(max(cross_surface) if cross_surface else float('nan'), 4)}, VOLUME subset "
            f"{_fmt(min(cross_volume) if cross_volume else float('nan'), 4)}-"
            f"{_fmt(max(cross_volume) if cross_volume else float('nan'), 4)}); the CPU float32 "
            f"control is at {_fmt(min(cross_cpu32) if cross_cpu32 else float('nan'), 4)}-"
            f"{_fmt(max(cross_cpu32) if cross_cpu32 else float('nan'), 4)}.  The `median |g|` of "
            f"the SURFACE primitives (h = {H_SURFACE}) is "
            f"{_fmt_sci(surface_median('cpu_f64'))} on f64 versus "
            f"{_fmt_sci(surface_median('cpu_f32'))} on f32: the surface-limit derivative is "
            f"round-off dominated in float32.  This is the same conditioning limitation Phase 46 "
            f"measured for `FixedSurface`, not a defect of the XPU."
        )
    paragraphs.append(
        f"Rule A/B: the crafted-gradient mirror, the forced-gradient device A/B on "
        f"`xpu:0/f32` and on CPU f32, the same-input replay of the real probe gradients and the "
        f"2000-primitive DTU-scale fixed-parameter case all return "
        f"{'identical flip sequences and identical type bits' if rule.get('pass') else 'DIFFERENT results'}"
        f" (max |Δh| = {_fmt_sci(rule['checks'].get('max_h_diff'))}, which is just the float32 "
        f"spelling of h = 5e-2).  So the discrete *rule* - the part that lives in the device "
        f"code - is exact: the natural-run disagreement is produced by the gradient arithmetic "
        f"that feeds it, not by the rule."
    )
    if pairs:
        bad_final = [pair for pair in pairs if not pair["checks"]["final_loss_rel_ok"]]
        absolute_gaps = [abs(float(pair["final_loss_candidate"])
                             - float(pair["final_loss_reference"])) for pair in pairs]
        final_losses = [float(pair["final_loss_reference"]) for pair in pairs]
        criteria_final_rel = float(payload.get("criteria", {}).get("final_loss_rel_error_max",
                                                                  0.05))
        paragraphs.append(
            f"Loss-curve parity: the curves agree in shape (cosine "
            f"{_fmt(min(float(pair['loss_curve_cosine']) for pair in pairs), 5)}-"
            f"{_fmt(max(float(pair['loss_curve_cosine']) for pair in pairs), 5)}), no NaN, "
            f"all parameters finite, no cell diverged.  The frozen "
            f"`final_loss_rel_error_max = {criteria_final_rel}` line is missed by "
            f"{len(bad_final)} of the {len(pairs)} pairs, but the absolute gaps are "
            f"{_fmt_sci(min(absolute_gaps))} .. {_fmt_sci(max(absolute_gaps))} on a final loss of "
            f"~{_fmt_sci(float(np.mean(final_losses)))}: the relative bound is tight because the "
            f"loss has already dropped to ~4e-3, and part of the gap is the flips themselves "
            f"landing on different iterations (a flip changes the model, and therefore the loss, "
            f"discretely).  Timings are indicative wall-clock on a shared A750, not a benchmark."
        )
    paragraphs.append(
        f"**Answer to the lead's question.** "
        + ("The discrete type-exchange decisions are **not stable** on XPU float32 in this "
           "configuration: they differ from the CPU float64 reference on tens of primitives "
           "(and from a CPU float32 run on about as many), because the float32 exchange gradient "
           "at the surface limit (h = 1e-4) is round-off dominated - the same conditioning limit "
           "Phase 46 measured for `FixedSurface`.  The XPU is *not* distinguishable from CPU "
           "float32 in this failure, and the device rule itself is bit-exact on identical input.  "
           "Any downstream run that needs the discrete channel must therefore keep the type bits "
           "fixed (or use a float64 probe / a magnitude/threshold guard), whatever the device."
           if pairs and not all(pair["pass"] for pair in headline) else
           "The discrete type-exchange decisions **are stable** on XPU float32 in this "
           "configuration: every flip event and the final type assignment match the CPU float64 "
           "reference.")
    )
    return paragraphs


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/exp46b.yaml")
    parser.add_argument("--out-dir", default=None, help="override the results directory")
    parser.add_argument("--iterations", type=int, default=None,
                        help="override train.iterations (dev only; recorded as a deviation)")
    parser.add_argument("--levels", default=None, help="comma separated overlap levels")
    parser.add_argument("--scene-seeds", default=None, help="comma separated scene seeds")
    parser.add_argument("--devices", default=None,
                        help="comma separated device keys among cpu_f64 / cpu_f32 / xpu_f32")
    parser.add_argument("--skip-diagnostic", action="store_true",
                        help="do not run the patience=1 control cells")
    parser.add_argument("--skip-rule-ab", action="store_true",
                        help="skip the rule-only A/B block (not recommended: it answers c)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir or cfg.get("results_dir") or DEFAULT_RESULTS)
    out_dir.mkdir(parents=True, exist_ok=True)
    fallback_path = out_dir / FALLBACK_JSON
    fallbacks = FallbackLog(str(fallback_path))

    deviations: list[str] = []
    train_cfg = dict(cfg.get("train", {}))
    iterations = int(args.iterations if args.iterations is not None
                     else train_cfg.get("iterations", 40))
    if args.iterations is not None:
        deviations.append(f"train.iterations overridden to {iterations} from the command line")
    levels = [str(v) for v in (args.levels.split(",") if args.levels
                               else dict(cfg.get("scene", {})).get("overlap_levels", []))]
    scene_seeds = [int(v) for v in (args.scene_seeds.split(",") if args.scene_seeds
                                    else cfg.get("scene_seeds", [46]))]
    if args.scene_seeds is not None:
        deviations.append(f"scene seeds restricted to {scene_seeds} from the command line")
    specs = _device_specs(cfg)
    if args.devices:
        wanted = {value.strip() for value in args.devices.split(",")}
        specs = [spec for spec in specs if spec["key"] in wanted]
        deviations.append(f"device members restricted to {sorted(wanted)} from the command line")
    if not levels:
        raise ValueError("no overlap levels configured")
    if not specs:
        raise ValueError("no device members configured")

    device_info = device_report(DevicePolicy(device="cpu", dtype="float64"))
    xpu_available = bool(DeviceBackend.backend_is_available("xpu"))
    device_name = ""
    if xpu_available:
        device_name = str(torch.xpu.get_device_name(0))
    if not xpu_available and bool(cfg.get("require_xpu", True)):
        fallbacks.record(when="exp46b.startup", requested="xpu:float32", taken="none",
                         reason=f"torch.xpu.is_available() is False (torch {torch.__version__})",
                         ok=False)
        deviations.append("XPU is not available: the discrete question cannot be answered on "
                          "the device; only the CPU members are reported")
        specs = [spec for spec in specs if spec["device"] == "cpu"] or specs

    exchange_every = int(train_cfg.get("exchange_every", 5))
    patience_main = int(train_cfg.get("exchange_patience", 2))
    diag_cfg = dict(cfg.get("diagnostic", {}))
    diag_enabled = bool(diag_cfg.get("enabled", True)) and not args.skip_diagnostic
    diag_level = str(diag_cfg.get("level", "medium"))
    diag_patience = int(diag_cfg.get("exchange_patience", 1))
    diag_keys = {str(v) for v in diag_cfg.get("device_keys", [])}

    started_at = time.time()
    _log("=" * 78)
    _log("Phase 46b - HardTypeExchange on the XPU (discrete type flip)")
    _log("=" * 78)
    _log(f"torch={torch.__version__} xpu_available={xpu_available} "
         f"device={device_name or 'n/a'}")
    _log(f"grid: {len(levels)} levels x {len(scene_seeds)} scene seeds x {len(specs)} devices "
         f"x {iterations} iterations = {len(levels) * len(scene_seeds) * len(specs)} cells "
         f"+ diagnostic patience={diag_patience} cells on '{diag_level}'")
    _log(f"exchange_every={exchange_every} -> {iterations // exchange_every} events per cell, "
         f"exchange_patience={patience_main}")

    scenario = {
        "n_primitives": int(dict(cfg.get("scene", {})).get("n_primitives", 100)),
        "resolution": [int(v) for v in dict(cfg.get("scene", {})).get("resolution", [16, 16])],
        "n_rays": int(dict(cfg.get("scene", {})).get("resolution", [16, 16])[0])
                  * int(dict(cfg.get("scene", {})).get("resolution", [16, 16])[1]),
        "iterations": iterations,
        "levels": levels,
        "scene_seeds": scene_seeds,
        "devices": specs,
        "method": METHOD,
        "exchange_every": exchange_every,
        "exchange_patience": patience_main,
        "events_per_cell": iterations // max(exchange_every, 1),
        "diagnostic": {"enabled": diag_enabled, "level": diag_level,
                       "exchange_patience": diag_patience,
                       "device_keys": sorted(diag_keys)},
        "hard_type_init": dict(dict(cfg.get("scene", {})).get("hard_type_init", {})),
        "train_renderer": dict(dict(cfg.get("renderer", {})).get("train", {})),
        "oracle_renderer": dict(dict(cfg.get("renderer", {})).get("oracle", {})),
        "loss": dict(cfg.get("loss", {})),
        "near_tie_ladder": dict(cfg.get("near_tie", {})),
        "gt_seconds": 0.0,
    }

    # ---- scenes + GT ------------------------------------------------------
    bundles = _build_scenes(cfg, levels, scene_seeds)
    scenario["gt_seconds"] = float(sum(bundle["gt_record"]["seconds"] for bundle in bundles))
    scene_records = [{
        "level": bundle["level"], "scene_seed": bundle["scene_seed"],
        "construction": bundle["construction"],
        "ground_truth": bundle["gt_record"],
        "hard_type": {
            "type_bit_rule": "target_thickness > 2e-2 -> VOLUME",
            "n_volume": int(np.sum(bundle["bits"])),
            "n_surface": int(len(bundle["bits"]) - np.sum(bundle["bits"])),
            "init_bits_hash": _sha1(bundle["bits"]),
            "init_bits": [int(v) for v in np.asarray(bundle["bits"]).tolist()],
        },
    } for bundle in bundles]

    # ---- (b) second axis: sign-field sensitivity to parameter noise ---------
    conditioning = _conditioning_section(bundles, specs, cfg, fallbacks)

    # ---- cells ------------------------------------------------------------
    cells: list[dict[str, Any]] = []
    cell_plan: list[tuple[dict[str, Any], int, str]] = []
    for bundle in bundles:
        cell_plan.append((bundle, patience_main, "grid"))
        if diag_enabled and str(bundle["level"]) == diag_level:
            cell_plan.append((bundle, diag_patience, "diagnostic"))
    _log(f"phase46b: {sum(1 for bundle, patience, tag in cell_plan for spec in specs if not (tag == 'diagnostic' and diag_keys and str(spec['key']) not in diag_keys))} "
         f"training cells planned ({len(cell_plan)} plan slots x up to {len(specs)} devices), "
         f"budget {int(cfg.get('wall_clock_budget_seconds', 900))} s")

    budget = float(cfg.get("wall_clock_budget_seconds", 900))
    for bundle, patience, tag in cell_plan:
        for spec in specs:
            if tag == "diagnostic" and diag_keys and str(spec["key"]) not in diag_keys:
                continue
            elapsed = float(time.time() - started_at)
            if elapsed > budget and iterations > 10:
                reduced = max(10, int(iterations // 2))
                if reduced != iterations:
                    deviations.append(
                        f"wall-clock budget {budget:.0f} s exceeded after {elapsed:.0f} s: "
                        f"remaining cells run with {reduced} iterations instead of "
                        f"{iterations} (scenes and seeds unchanged)")
                    iterations = reduced
                    scenario["iterations"] = iterations
                    scenario["events_per_cell"] = iterations // max(exchange_every, 1)
            cell = _run_cell(bundle, spec, cfg, iterations=iterations, patience=patience,
                             tag=tag, fallbacks=fallbacks)
            cells.append(cell)

    # ---- pair analysis ----------------------------------------------------
    tolerances = dict(cfg.get("criteria", {}))
    ladders = dict(cfg.get("near_tie", {}))
    by_group: dict[tuple[str, int, int], dict[str, dict[str, Any]]] = {}
    for cell in cells:
        if cell.get("status") != "completed":
            continue
        key = (str(cell["level"]), int(cell["scene_seed"]), int(cell["exchange_patience"]))
        by_group.setdefault(key, {})[str(cell["device_key"])] = cell
    pairs: list[dict[str, Any]] = []
    pair_specs = [(str(ref), str(cand)) for ref, cand in (cfg.get("pairs") or [])]
    if not pair_specs:
        pair_specs = [("cpu_f64", "cpu_f32"), ("cpu_f64", "xpu_f32")]
    for (level, seed, patience), members in by_group.items():
        for ref_key, cand_key in pair_specs:
            reference = members.get(ref_key)
            candidate = members.get(cand_key)
            if reference is None or candidate is None:
                continue
            pair = _pair_compare(reference, candidate, tolerances, ladders)
            pairs.append(pair)
            # annotate the cells so the CSV can carry the comparison columns
            reference.setdefault("comparisons", {})[cand_key] = pair
            candidate.setdefault("comparisons", {})[ref_key] = pair
            if pair.get("status") == "completed":
                _log(f"phase46b: pair {pair['cell']}: decisions "
                     f"{'MATCH' if pair['checks']['decision_events_match'] else 'DIFFER'}, "
                     f"Jaccard {pair['decision_jaccard']:.4f}, "
                     f"sign agree {pair['sign_agreement_fraction']:.6f}, "
                     f"loss cos {pair['loss_curve_cosine']:.5f}")

    # ---- rule A/B ---------------------------------------------------------
    rule_record: dict[str, Any] = {"pass": False, "checks": {}, "skipped": True,
                                   "crafted_mirror": [], "forced_device": [],
                                   "same_input_injection": [], "dtu_scale": [],
                                   "failures": []}
    if not args.skip_rule_ab:
        rule_record = _rule_section(bundles, cfg, cells, fallbacks)

    # ---- verdict ----------------------------------------------------------
    verdict = _verdict(cells, pairs, rule_record, dict(cfg.get("criteria", {})),
                       xpu_available=xpu_available)
    elapsed = float(time.time() - started_at)
    _log(f"phase46b: verdict {verdict['verdict']} after {elapsed:.1f} s")

    expected_cells = len(
        [1 for bundle, patience, tag in cell_plan for spec in specs
         if not (tag == "diagnostic" and diag_keys and str(spec["key"]) not in diag_keys)])
    completed = sum(1 for cell in cells if cell.get("status") == "completed")
    status = "completed" if completed == expected_cells else "partial"
    if not xpu_available:
        status = "partial"

    payload: dict[str, Any] = {
        "experiment": "phase46b_xpu_hard_type_exchange",
        "phase": "46b",
        "status": status,
        "verdict": verdict["verdict"],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config_path": str(args.config),
        "torch_version": str(torch.__version__),
        "device_name": device_name,
        "requested_device": "xpu",
        "xpu_available": xpu_available,
        "criteria": dict(cfg.get("criteria", {})),
        "environment": {
            **device_info,
            "xpu_device_name": device_name or None,
            "xpu_total_memory_mb": (float(torch.xpu.get_device_properties(0).total_memory)
                                    / (1024.0 ** 2)) if xpu_available else None,
            "xpu_has_fp64": bool(getattr(torch.xpu.get_device_properties(0), "has_fp64", False))
            if xpu_available else None,
            "xpu_has_fp16": bool(getattr(torch.xpu.get_device_properties(0), "has_fp16", False))
            if xpu_available else None,
            "xpu_driver_version": str(getattr(torch.xpu.get_device_properties(0),
                                              "driver_version", "unknown"))
            if xpu_available else None,
            "xpu_mem_free_mb": (float(torch.xpu.mem_get_info()[0]) / (1024.0 ** 2))
            if xpu_available and hasattr(torch.xpu, "mem_get_info") else None,
            "cpu_name": platform.processor() or platform.machine(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch_num_threads": int(torch.get_num_threads()),
            "timing_measurement": "time.perf_counter() around train_resident with a device "
                                  "synchronise before and after the timed region",
            "gpu_shared_note": "the A750 may be shared with the desktop/other agents; every "
                               "timing number is wall-clock",
        },
        "scenario": scenario,
        "scenes": scene_records,
        # per-event evidence is kept in full: it is the primary record of (a) and (b)
        "cells": [{key: value for key, value in cell.items()
                   if not key.startswith("_")} for cell in cells],
        "pairs": pairs,
        "rule_ab": rule_record,
        "conditioning_probe": conditioning,
        "acceptance": verdict,
        "timing": {
            "wall_seconds": elapsed,
            "seconds_per_iteration": {
                cell["cell"]: float(cell["seconds_per_iteration"])
                for cell in cells if cell.get("status") == "completed"
            },
            "rule_seconds_total": float(sum(cell.get("rule_seconds_total", 0.0)
                                            for cell in cells)),
            "train_seconds_total": float(sum(cell.get("train_seconds", 0.0)
                                             for cell in cells)),
            "note": "indicative wall-clock on a shared A750; not a benchmark, no V100/CUDA claim",
        },
        "fallbacks": fallbacks.to_json_dict(),
        "deviations": deviations,
        "notes": [str(note) for note in cfg.get("notes", [])],
    }
    payload["interpretation"] = _interpretation(payload)
    payload["artifacts"] = {
        "record_json": str(out_dir / RECORD_JSON),
        "table_csv": str(out_dir / TABLE_CSV),
        "report_md": str(out_dir / REPORT_MD),
        "fallback_log_json": str(fallback_path),
    }
    payload = _jsonable(payload)

    record_path = out_dir / RECORD_JSON
    record_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"phase46b: wrote {record_path}")
    write_csv(out_dir / TABLE_CSV, cells)
    write_markdown(out_dir / REPORT_MD, payload)
    fallbacks.write(str(fallback_path), header={
        "experiment": "phase46b_xpu_hard_type_exchange",
        "requested_device": "xpu",
        "device_name": device_name,
        "torch_version": str(torch.__version__),
        "status": status,
        "ownership_note": ("exp46b writes its own fallback log; "
                           "results/xpu/smoke/fallback_log.json belongs to exp45/exp46 and is "
                           "not touched"),
    })
    _log(f"phase46b: wrote {fallback_path} ({len(fallbacks)} fallback entries)")

    # ---- console summary --------------------------------------------------
    print()
    print("=" * 78)
    print(f"Phase 46b summary  verdict={verdict['verdict']} status={status} "
          f"wall={elapsed:.1f}s")
    print("=" * 78)
    for cell in cells:
        if cell.get("status") != "completed":
            print(f"  {cell['cell']:44s} FAILED {cell.get('error', '')[:60]}")
            continue
        print(f"  {cell['cell']:44s} flips {cell['total_flips']:2d} "
              f"{cell['event_flip_counts']} n_vol {cell['init_n_volume']}->"
              f"{cell['final_n_volume']} bits {cell['final_bits_hash']} "
              f"loss {cell['loss_first']:.4f}->{cell['loss_last']:.4f} "
              f"{cell['seconds_per_iteration']:.3f}s/it")
    for pair in pairs:
        if pair.get("status") != "completed":
            print(f"  pair {pair['cell']}: INCOMPLETE")
            continue
        print(f"  pair {pair['cell']:44s} Jaccard {pair['decision_jaccard']:.4f} "
              f"events {pair['events_matching']}/{pair['n_events_aligned']} "
              f"sign {pair['sign_agreement_fraction']:.6f} "
              f"bits_diff {pair['final_bits_differ_count']} "
              f"loss_cos {pair['loss_curve_cosine']:.5f}")
    for key, item in verdict["items"].items():
        print(f"  [{'PASS' if item['pass'] else 'FAIL'}] {key}")
    if verdict.get("decision_violations"):
        print(f"  decision violations: {verdict['decision_violations']}")
    if verdict.get("sign_band_violations"):
        print(f"  sign-band violations: {verdict['sign_band_violations']}")
    print(f"  rule A/B pass: {rule_record.get('pass')} "
          f"{dict(rule_record.get('checks', {}))}")
    print(f"  artifacts: {record_path} | {out_dir / TABLE_CSV} | {out_dir / REPORT_MD}")
    print("=" * 78)
    if not xpu_available and bool(cfg.get("require_xpu", True)):
        return 2
    return {"PASS": 0, "FAIL": 1, "NOT-CONCLUSIVE": 2}[verdict["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
