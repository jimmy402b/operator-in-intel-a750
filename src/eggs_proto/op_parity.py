"""Numerical parity harness for the CPU float64 oracle vs the XPU float32 port.

The manual (section 4.6) requires every migrated operator to be reported with
``max absolute error``, ``mean absolute error``, ``relative L2``, ``cosine
similarity``, ``NaN/Inf count`` and the ``shape``/``dtype`` of both operands.  This
module produces exactly those numbers from tensor pairs and keeps a row per
``(operator, scene, view, dtype-pair)`` so ``exp44`` can build
``op_forward.csv`` / ``op_backward.csv`` straight from it.

Design notes
------------
* The reference value is always materialised on the **CPU float64** oracle and
  the candidate on whatever backend is under test; ``compare`` copies the
  candidate to CPU once (`to_numpy`) and does the arithmetic in float64 so the
  comparison itself cannot add float32 rounding.
* A shape mismatch is *recorded* and the row is marked failed; it never raises
  from inside a comparison loop (one bad operator must not hide the others).
* NaN/Inf are counted on both operands.  A row with a non-finite operand is
  failed even if the finite entries agree.
* ``cosine`` is the flattened cosine similarity of the two vectors (used for
  gradient parity, where a per-parameter cosine is the manual's criterion).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .dtype_policy import DtypePolicy


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
@dataclass
class ParityMetrics:
    """Comparison of one reference/candidate pair."""

    name: str
    ref_shape: tuple[int, ...] = ()
    cand_shape: tuple[int, ...] = ()
    ref_dtype: str = ""
    cand_dtype: str = ""
    ref_device: str = ""
    cand_device: str = ""
    max_abs: float = float("nan")
    mean_abs: float = float("nan")
    rms: float = float("nan")
    rel_l2: float = float("nan")
    cosine: float = float("nan")
    ref_norm: float = float("nan")
    cand_norm: float = float("nan")
    ref_max_abs: float = float("nan")
    n_points: int = 0
    ref_nan: int = 0
    ref_inf: int = 0
    cand_nan: int = 0
    cand_inf: int = 0
    shape_ok: bool = True
    finite_ok: bool = True
    error: str = ""

    def to_row(self, **extra: Any) -> dict[str, Any]:
        row = {
            "name": self.name,
            "ref_shape": _shape_str(self.ref_shape),
            "cand_shape": _shape_str(self.cand_shape),
            "ref_dtype": self.ref_dtype,
            "cand_dtype": self.cand_dtype,
            "ref_device": self.ref_device,
            "cand_device": self.cand_device,
            "n_points": int(self.n_points),
            "max_abs": self.max_abs,
            "mean_abs": self.mean_abs,
            "rms": self.rms,
            "rel_l2": self.rel_l2,
            "cosine": self.cosine,
            "ref_norm": self.ref_norm,
            "ref_max_abs": self.ref_max_abs,
            "cand_norm": self.cand_norm,
            "ref_nan": int(self.ref_nan),
            "ref_inf": int(self.ref_inf),
            "cand_nan": int(self.cand_nan),
            "cand_inf": int(self.cand_inf),
            "shape_ok": bool(self.shape_ok),
            "finite_ok": bool(self.finite_ok),
            "error": self.error,
        }
        row.update(extra)
        return row


def _shape_str(shape: Sequence[int]) -> str:
    return "(" + ",".join(str(int(v)) for v in shape) + ")"


def _to_numpy(value: Any) -> tuple[np.ndarray, str, str]:
    """Copy any tensor/array to a float64 numpy array; return (array, dtype, device)."""
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float64), str(value.dtype), "cpu"
    if hasattr(value, "detach"):
        tensor = value.detach()
        dtype = str(tensor.dtype).replace("torch.", "")
        device = str(tensor.device)
        return tensor.to("cpu").to("cpu").numpy().astype(np.float64), dtype, device
    arr = np.asarray(value, dtype=np.float64)
    return arr, str(arr.dtype), "cpu"


def compare_arrays(
    name: str,
    reference: Any,
    candidate: Any,
    *,
    mask: Any | None = None,
) -> ParityMetrics:
    """Compute the manual's parity block for one operator output."""
    ref, ref_dtype, ref_device = _to_numpy(reference)
    cand, cand_dtype, cand_device = _to_numpy(candidate)
    metrics = ParityMetrics(
        name=str(name), ref_shape=tuple(ref.shape), cand_shape=tuple(cand.shape),
        ref_dtype=ref_dtype, cand_dtype=cand_dtype,
        ref_device=ref_device, cand_device=cand_device,
    )
    if ref.shape != cand.shape:
        metrics.shape_ok = False
        metrics.error = f"shape mismatch {ref.shape} vs {cand.shape}"
        metrics.ref_nan = int(np.isnan(ref).sum())
        metrics.ref_inf = int(np.isinf(ref).sum())
        metrics.cand_nan = int(np.isnan(cand).sum())
        metrics.cand_inf = int(np.isinf(cand).sum())
        return metrics
    if mask is not None:
        keep = np.asarray(mask, dtype=bool)
        if keep.shape != ref.shape:
            metrics.error = f"mask shape {keep.shape} != value shape {ref.shape}"
            return metrics
        ref = ref[keep]
        cand = cand[keep]
    metrics.ref_nan = int(np.isnan(ref).sum())
    metrics.ref_inf = int(np.isinf(ref).sum())
    metrics.cand_nan = int(np.isnan(cand).sum())
    metrics.cand_inf = int(np.isinf(cand).sum())
    metrics.n_points = int(ref.size)
    metrics.finite_ok = bool(
        metrics.ref_nan == 0 and metrics.ref_inf == 0
        and metrics.cand_nan == 0 and metrics.cand_inf == 0
    )
    if ref.size == 0:
        metrics.max_abs = metrics.mean_abs = metrics.rms = metrics.rel_l2 = 0.0
        metrics.cosine = 1.0
        return metrics
    diff = cand - ref
    finite = np.isfinite(diff)
    if not np.all(finite):
        # keep the report readable: errors only over the finite entries
        if not np.any(finite):
            metrics.error = "no finite difference entries"
            return metrics
        diff = diff[finite]
        ref_f = ref[finite]
        cand_f = cand[finite]
    else:
        ref_f, cand_f = ref, cand
    metrics.max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    metrics.mean_abs = float(np.mean(np.abs(diff))) if diff.size else 0.0
    metrics.rms = float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0
    metrics.ref_max_abs = float(np.max(np.abs(ref_f))) if ref_f.size else 0.0
    metrics.ref_norm = float(np.sqrt(np.sum(ref_f**2)))
    metrics.cand_norm = float(np.sqrt(np.sum(cand_f**2)))
    denom = metrics.ref_norm
    metrics.rel_l2 = float(np.sqrt(np.sum(diff**2)) / denom) if denom > 0.0 else (
        0.0 if metrics.rms == 0.0 else float("inf")
    )
    if metrics.ref_norm > 0.0 and metrics.cand_norm > 0.0:
        metrics.cosine = float(np.sum(ref_f * cand_f) / (metrics.ref_norm * metrics.cand_norm))
    elif metrics.ref_norm == 0.0 and metrics.cand_norm == 0.0:
        metrics.cosine = 1.0
    else:
        metrics.cosine = 0.0
    return metrics


# --------------------------------------------------------------------------- #
# harness
# --------------------------------------------------------------------------- #
@dataclass
class ParityRow:
    """A forward or backward comparison plus the context it was produced in."""

    phase: str                      # "forward" | "backward"
    operator: str
    scene: str
    view: str                       # "1ray_1prim", "1024rays_500prims", "overlap_heavy", ...
    pair: str                       # "cpu_f64->xpu_f32", "cpu_f32->xpu_f32", ...
    metrics: ParityMetrics
    tolerance_name: str = ""
    verdict: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_row(self) -> dict[str, Any]:
        row = self.metrics.to_row()
        row.update({
            "phase": self.phase,
            "operator": self.operator,
            "scene": self.scene,
            "view": self.view,
            "pair": self.pair,
            "tolerance_name": self.tolerance_name or self.operator,
            "notes": self.notes,
        })
        verdict = self.verdict or {}
        row["tolerance_atol"] = verdict.get("tolerance", {}).get("atol", float("nan"))
        row["tolerance_cos_min"] = verdict.get("tolerance", {}).get("cos_min", float("nan"))
        row["tolerance_rel_l2_max"] = verdict.get("tolerance", {}).get("rel_l2_max", float("nan"))
        for key, value in dict(verdict.get("checks", {})).items():
            row[f"check_{key}"] = value
        row["passed"] = verdict.get("passed")
        return row


class OpParityHarness:
    """Collects forward/backward parity rows and renders the report tables."""

    def __init__(self, policy: DtypePolicy | None = None) -> None:
        self.policy = policy or DtypePolicy()
        self.rows: list[ParityRow] = []
        self.metadata: dict[str, Any] = {}

    # ---- recording ------------------------------------------------------
    def compare_forward(
        self,
        operator: str,
        reference: Any,
        candidate: Any,
        *,
        scene: str = "",
        view: str = "",
        pair: str = "cpu_f64->xpu_f32",
        tolerance_name: str | None = None,
        notes: str = "",
        mask: Any | None = None,
    ) -> ParityRow:
        metrics = compare_arrays(operator, reference, candidate, mask=mask)
        return self._append("forward", operator, metrics, scene=scene, view=view, pair=pair,
                            tolerance_name=tolerance_name, notes=notes)

    def compare_backward(
        self,
        operator: str,
        reference_grads: Mapping[str, Any] | Any,
        candidate_grads: Mapping[str, Any] | Any,
        *,
        scene: str = "",
        view: str = "",
        pair: str = "cpu_f64->xpu_f32",
        tolerance_name: str = "gradient",
        notes: str = "",
    ) -> list[ParityRow]:
        """Compare per-parameter gradients (dicts) or a single flat gradient."""
        rows: list[ParityRow] = []
        if isinstance(reference_grads, Mapping) and isinstance(candidate_grads, Mapping):
            for key in sorted(set(reference_grads) & set(candidate_grads)):
                ref = reference_grads[key]
                cand = candidate_grads[key]
                if ref is None or cand is None:
                    continue
                metrics = compare_arrays(f"{operator}.grad[{key}]", ref, cand)
                rows.append(self._append("backward", operator, metrics, scene=scene, view=view,
                                         pair=pair, tolerance_name=tolerance_name,
                                         notes=notes, grad_param=str(key)))
            missing = sorted(set(reference_grads) ^ set(candidate_grads))
            if missing:
                self.metadata.setdefault("missing_grad_parameters", []).append(
                    {"operator": operator, "view": view, "parameters": missing}
                )
            return rows
        metrics = compare_arrays(f"{operator}.grad", reference_grads, candidate_grads)
        rows.append(self._append("backward", operator, metrics, scene=scene, view=view, pair=pair,
                                 tolerance_name=tolerance_name, notes=notes))
        return rows

    def _append(self, phase: str, operator: str, metrics: ParityMetrics, *, scene: str, view: str,
                pair: str, tolerance_name: str | None, notes: str,
                grad_param: str | None = None) -> ParityRow:
        tol_name = tolerance_name or operator
        verdict = self.policy.within(tol_name, {
            "max_abs": metrics.max_abs, "rel_l2": metrics.rel_l2, "cosine": metrics.cosine,
            "nan_count": metrics.cand_nan + metrics.ref_nan,
            "inf_count": metrics.cand_inf + metrics.ref_inf,
            # the reference magnitude lets the tolerance use atol + rtol*|ref_max|
            # instead of a fixed absolute bound on a large-magnitude intermediate
            "ref_max": metrics.ref_max_abs,
        })
        if not metrics.shape_ok:
            verdict["passed"] = False
            verdict.setdefault("checks", {})["shape_ok"] = False
        row = ParityRow(phase=phase, operator=operator, scene=scene, view=view, pair=pair,
                        metrics=metrics, tolerance_name=tol_name, verdict=verdict, notes=notes)
        if grad_param:
            row.metrics.name = f"{operator}.grad[{grad_param}]"
        self.rows.append(row)
        return row

    # ---- chunk / batch invariance --------------------------------------
    def compare_chunking(
        self,
        operator: str,
        result_a: Any,
        result_b: Any,
        *,
        chunk_a: int,
        chunk_b: int,
        scene: str = "",
        view: str = "",
        pair: str = "xpu_f32->xpu_f32",
    ) -> ParityRow:
        """Chunk-size invariance: the same operator at two ``ray_chunk`` values."""
        metrics = compare_arrays(operator, result_a, result_b)
        row = self._append("forward", operator, metrics, scene=scene, view=view, pair=pair,
                           tolerance_name=operator,
                           notes=f"chunk {chunk_a} vs {chunk_b}")
        row.view = f"chunk_{chunk_a}_vs_{chunk_b}"
        return row

    # ---- outputs --------------------------------------------------------
    def forward_rows(self) -> list[dict[str, Any]]:
        return [row.to_row() for row in self.rows if row.phase == "forward"]

    def backward_rows(self) -> list[dict[str, Any]]:
        return [row.to_row() for row in self.rows if row.phase == "backward"]

    def failing(self) -> list[ParityRow]:
        return [row for row in self.rows if row.verdict.get("passed") is False]

    def summary(self) -> dict[str, Any]:
        forward = [r for r in self.rows if r.phase == "forward"]
        backward = [r for r in self.rows if r.phase == "backward"]
        worst = {}
        for row in self.rows:
            key = f"{row.phase}:{row.operator}"
            current = worst.get(key)
            value = row.metrics.max_abs
            if current is None or (value == value and value > current["max_abs"]):
                worst[key] = {
                    "max_abs": value,
                    "rel_l2": row.metrics.rel_l2,
                    "cosine": row.metrics.cosine,
                    "view": row.view,
                    "pair": row.pair,
                }
        return {
            "n_rows": len(self.rows),
            "n_forward": len(forward),
            "n_backward": len(backward),
            "n_failed": len(self.failing()),
            "n_shape_mismatch": sum(1 for r in self.rows if not r.metrics.shape_ok),
            "n_non_finite": sum(1 for r in self.rows if not r.metrics.finite_ok),
            "worst_by_operator": worst,
            "metadata": dict(self.metadata),
        }

    def report_markdown(self, *, title: str = "CPU/XPU operator parity",
                        header: Mapping[str, Any] | None = None) -> str:
        lines: list[str] = [f"# {title}", ""]
        if header:
            for key, value in header.items():
                lines.append(f"- **{key}**: {value}")
            lines.append("")
        lines.append("## Verdict")
        summary = self.summary()
        lines.append(
            f"- rows: {summary['n_rows']} (forward {summary['n_forward']}, backward {summary['n_backward']})"
        )
        lines.append(f"- failed rows: {summary['n_failed']}")
        lines.append(f"- shape mismatches: {summary['n_shape_mismatch']}")
        lines.append(f"- rows with NaN/Inf: {summary['n_non_finite']}")
        lines.append("")
        lines.append("## Forward parity (worst row per operator)")
        lines.append("")
        lines.append("| operator | scene | view | pair | max abs | mean abs | rel L2 | cosine | NaN/Inf | verdict |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for row in self._worst_rows("forward"):
            m = row.metrics
            lines.append(
                f"| {row.operator} | {row.scene} | {row.view} | {row.pair} | {m.max_abs:.3e} | "
                f"{m.mean_abs:.3e} | {m.rel_l2:.3e} | {m.cosine:.6f} | "
                f"{m.cand_nan + m.cand_inf} | {'PASS' if row.verdict.get('passed') else 'FAIL'} |"
            )
        lines.append("")
        lines.append("## Backward (gradient) parity (worst row per operator)")
        lines.append("")
        lines.append("| operator | view | pair | max abs | rel L2 | cosine | verdict |")
        lines.append("|---|---|---|---|---|---|---|")
        for row in self._worst_rows("backward"):
            m = row.metrics
            lines.append(
                f"| {row.operator} | {row.view} | {row.pair} | {m.max_abs:.3e} | {m.rel_l2:.3e} | "
                f"{m.cosine:.6f} | {'PASS' if row.verdict.get('passed') else 'FAIL'} |"
            )
        lines.append("")
        failures = self.failing()
        lines.append("## Failures")
        if not failures:
            lines.append("")
            lines.append("None: every recorded row is inside its tolerance.")
        else:
            lines.append("")
            for row in failures:
                m = row.metrics
                lines.append(
                    f"- `{row.phase}:{row.operator}` ({row.view}, {row.pair}): max abs "
                    f"{m.max_abs:.3e}, rel L2 {m.rel_l2:.3e}, cos {m.cosine:.6f}"
                    + (f", error `{m.error}`" if m.error else "")
                )
        lines.append("")
        return "\n".join(lines)

    def _worst_rows(self, phase: str) -> list[ParityRow]:
        """Worst (largest max_abs) row per operator for the given phase."""
        best: dict[str, ParityRow] = {}
        for row in self.rows:
            if row.phase != phase:
                continue
            current = best.get(row.operator)
            value = row.metrics.max_abs
            if current is None or (value == value and value > current.metrics.max_abs):
                best[row.operator] = row
        return [best[key] for key in sorted(best)]


# --------------------------------------------------------------------------- #
# helpers used by exp44 / exp45
# --------------------------------------------------------------------------- #
def gradient_cosine(reference: Iterable[float] | Any, candidate: Iterable[float] | Any) -> float:
    """Flattened cosine similarity of two gradient collections (or one pair)."""
    ref, _d, _dv = _to_numpy(reference)
    cand, _d2, _dv2 = _to_numpy(candidate)
    ref = ref.reshape(-1)
    cand = cand.reshape(-1)
    if ref.shape != cand.shape:
        raise ValueError(f"gradient shape mismatch {ref.shape} vs {cand.shape}")
    denom = float(np.sqrt(np.sum(ref**2)) * np.sqrt(np.sum(cand**2)))
    if denom == 0.0:
        return 1.0 if np.allclose(ref, cand) else 0.0
    return float(np.sum(ref * cand) / denom)


def flatten_gradients(grads: Mapping[str, Any]) -> np.ndarray:
    """Concatenate a per-parameter gradient dict into one float64 vector."""
    parts = []
    for key in sorted(grads):
        value = grads[key]
        if value is None:
            continue
        array, _dt, _dv = _to_numpy(value)
        parts.append(array.reshape(-1))
    if not parts:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(parts)


def comparison_matrix(metrics: Sequence[ParityMetrics]) -> dict[str, float]:
    """Aggregate a set of parity metrics (used for one-line report summaries)."""
    if not metrics:
        return {"max_abs": float("nan"), "mean_abs": float("nan"), "rel_l2": float("nan"),
                "cosine": float("nan"), "count": 0.0}
    max_abs = np.nanmax([m.max_abs for m in metrics])
    mean_abs = float(np.nanmean([m.mean_abs for m in metrics]))
    rel_l2 = float(np.nanmax([m.rel_l2 for m in metrics]))
    cosines = [m.cosine for m in metrics if not math.isnan(m.cosine)]
    cosine = float(np.min(cosines)) if cosines else float("nan")
    return {"max_abs": float(max_abs), "mean_abs": mean_abs, "rel_l2": rel_l2,
            "cosine": cosine, "count": float(len(metrics))}
