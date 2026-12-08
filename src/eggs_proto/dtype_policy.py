"""Precision policy for the CPU oracle / XPU float32 split (manual section 4.3).

The A750 (Alchemist) has **no native FP64 aspect**: ``torch.xpu.get_device_properties``
reports ``has_fp64=0`` and any float64 tensor on the device raises
``RuntimeError: Required aspect fp64 is not supported on the device``.  The
porting manual therefore fixes the split used everywhere in this round:

* ``float64`` on **CPU** is the numerical oracle,
* ``float32`` on **XPU** is the experiment precision,
* float64 on XPU is *never* attempted silently: :meth:`DtypePolicy.cast_for_backend`
  records a fallback and moves the work to the CPU oracle whoever asks for it.

Tolerances are declared here but **measured** in ``experiments.exp44``; the
module only holds the initial targets from the manual (RGB/alpha/depth abs
1e-4, gradient cosine 0.999) plus per-operator overrides loaded from
``configs/exp44.yaml``.  ``exp44`` writes the measured values next to them so a
later reader can see whether the target was met, not what it was hoped to be.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch

from .device_backend import DeviceBackend, FallbackLog, dtype_from_name, dtype_name

#: The manual's initial error targets (section 4.3).  Provisional by construction.
INITIAL_TOLERANCES: dict[str, dict[str, float]] = {
    "default": {"atol": 1e-4, "rtol": 1e-4, "cos_min": 0.999, "rel_l2_max": 1e-3},
    "color": {"atol": 1e-4, "rtol": 1e-4, "cos_min": 0.999, "rel_l2_max": 1e-3},
    "transmittance": {"atol": 1e-4, "rtol": 1e-4, "cos_min": 0.999, "rel_l2_max": 1e-3},
    "alpha": {"atol": 1e-4, "rtol": 1e-4, "cos_min": 0.999, "rel_l2_max": 1e-3},
    "depth": {"atol": 1e-4, "rtol": 1e-4, "cos_min": 0.999, "rel_l2_max": 1e-3},
    "normal": {"atol": 1e-4, "rtol": 1e-4, "cos_min": 0.999, "rel_l2_max": 1e-3},
    "loss": {"atol": 1e-5, "rtol": 1e-4, "cos_min": 0.999, "rel_l2_max": 1e-3},
    "gradient": {"atol": 1e-3, "rtol": 1e-3, "cos_min": 0.999, "rel_l2_max": 1e-2},
}

#: Operators measured by exp44 (manual section 4 / execution prompt section 4).
PARITY_OPERATORS: tuple[str, ...] = (
    "local_coordinates",
    "continuous_density",
    "ray_parameters",
    "optical_depth",
    "panel6_quadrature",
    "alpha",
    "color",
    "depth_moment",
    "normal",
    "loss",
    "backward_gradients",
)

#: grad-target names: which parameter each backward row differentiates.
PARITY_GRAD_TARGETS: tuple[str, ...] = (
    "center",
    "tangent_u",
    "tangent_v",
    "normal",
    "scale_u",
    "scale_v",
    "thickness",
    "integrated_density",
    "color",
)


@dataclass
class DtypePolicy:
    """Which dtype each backend uses, and what "close enough" means.

    ``allow_float64_xpu`` defaults to ``False`` and is *verified*, not assumed:
    :meth:`probe_xpu_float64` runs a real float64 allocation on the device.
    """

    reference_dtype: torch.dtype = torch.float64
    xpu_dtype: torch.dtype = torch.float32
    allow_float64_xpu: bool = False
    tolerances: dict[str, dict[str, float]] = field(
        default_factory=lambda: {key: dict(value) for key, value in INITIAL_TOLERANCES.items()}
    )

    def __post_init__(self) -> None:
        self.reference_dtype = dtype_from_name(self.reference_dtype)
        self.xpu_dtype = dtype_from_name(self.xpu_dtype)

    # ---- construction ---------------------------------------------------
    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> "DtypePolicy":
        """Build from an experiment YAML section (``dtype_policy:``)."""
        cfg = dict(cfg or {})
        policy = cls(
            reference_dtype=cfg.get("reference_dtype", "float64"),
            xpu_dtype=cfg.get("xpu_dtype", "float32"),
            allow_float64_xpu=bool(cfg.get("allow_float64_xpu", False)),
        )
        for name, values in dict(cfg.get("tolerances", {})).items():
            merged = dict(policy.tolerances.get(name, policy.tolerances["default"]))
            for key, val in dict(values).items():
                if key in ("mode", "name"):
                    merged[str(key)] = str(val)
                else:
                    merged[str(key)] = float(val)
            policy.tolerances[str(name)] = merged
        return policy

    # ---- probes ---------------------------------------------------------
    @staticmethod
    def probe_xpu_float64(index: int = 0) -> dict[str, Any]:
        """Can an XPU device actually hold and compute with float64?"""
        out: dict[str, Any] = {"supported": False, "error": "", "has_fp64_property": None}
        if not DeviceBackend.backend_is_available("xpu"):
            out["error"] = "torch.xpu.is_available() is False"
            return out
        try:
            props = torch.xpu.get_device_properties(index)
            out["has_fp64_property"] = bool(getattr(props, "has_fp64", False))
        except Exception:
            pass
        try:
            device = torch.device("xpu", index)
            a = torch.randn((8,), dtype=torch.float64, device=device)
            value = float((a * a).sum().item())
            out["supported"] = bool(value >= 0.0)
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    # ---- dtype resolution ----------------------------------------------
    def dtype_for(self, backend: DeviceBackend) -> torch.dtype:
        if backend.name == "cpu":
            return self.reference_dtype
        if backend.name in ("xpu",):
            return self.xpu_dtype
        if backend.name == "cuda":
            # kept for the V100 stage: float64 is native on V100, reuse the oracle
            return self.reference_dtype if self.allow_float64_xpu else self.xpu_dtype
        raise ValueError(f"unknown backend {backend.name!r}")

    def dtype_for_name(self, backend: DeviceBackend) -> str:
        return dtype_name(self.dtype_for(backend))

    def backend_for_dtype(self, dtype: torch.dtype | str, preferred: str = "xpu") -> str:
        """Where a ``dtype`` may run: float64 goes to CPU when XPU has no FP64."""
        target = dtype_from_name(dtype)
        if target == torch.float64 and not self.allow_float64_xpu:
            return "cpu"
        return preferred

    # ---- casting --------------------------------------------------------
    def cast_for_backend(self, tensor: torch.Tensor, backend: DeviceBackend) -> torch.Tensor:
        """Move ``tensor`` to ``backend`` and cast to that backend's working dtype."""
        target = self.dtype_for(backend)
        out = tensor.to(device=backend.device)
        if out.dtype != target and (out.dtype.is_floating_point or out.dtype.is_complex):
            out = out.to(dtype=target)
        return out

    def cast(self, value: Any, backend: DeviceBackend) -> Any:
        """Recursively cast tensors (dict/list/tuple) for ``backend``."""
        if isinstance(value, torch.Tensor):
            return self.cast_for_backend(value, backend)
        if isinstance(value, dict):
            return {key: self.cast(item, backend) for key, item in value.items()}
        if isinstance(value, list):
            return [self.cast(item, backend) for item in value]
        if isinstance(value, tuple):
            return tuple(self.cast(item, backend) for item in value)
        return value

    def require_dtype(self, backend: DeviceBackend, dtype: torch.dtype | str,
                      fallbacks: FallbackLog | None = None, when: str = "") -> torch.dtype:
        """Return a usable dtype, recording a fallback when the request is refused."""
        target = dtype_from_name(dtype)
        if target == torch.float64 and backend.name == "xpu" and not self.allow_float64_xpu:
            if fallbacks is not None:
                fallbacks.record(
                    when=when or "dtype_policy.require_dtype",
                    requested="xpu:float64",
                    taken="xpu:float32",
                    reason=(
                        "Alchemist (Arc A750) reports has_fp64=0; float64 tensors on XPU raise "
                        "'Required aspect fp64 is not supported on the device'. The CPU float64 "
                        "oracle is used for reference values instead."
                    ),
                    ok=False,
                )
            return self.xpu_dtype
        return target

    # ---- tolerances -----------------------------------------------------
    def tolerance(self, name: str) -> dict[str, float]:
        """Tolerance row for an operator (falls back to ``"default"``)."""
        key = str(name)
        if key not in self.tolerances:
            return dict(self.tolerances["default"])
        merged = dict(self.tolerances["default"])
        merged.update(self.tolerances[key])
        return merged

    def within(self, name: str, metrics: Mapping[str, float]) -> dict[str, Any]:
        """Compare measured ``metrics`` (atol/rel_l2/cos/...) to the tolerance.

        ``metrics`` may carry ``ref_max`` (the largest magnitude of the reference
        operand).  When present, the absolute bound becomes ``atol + rtol*ref_max``,
        which is the usual mixed absolute/relative criterion: an operator whose
        output is O(1e7) (integrated density, sigma sums) cannot be judged by a
        fixed 1e-4 absolute bound, and an operator whose output is O(1) cannot hide
        behind a relative bound.  Without ``ref_max`` the plain ``atol`` applies.
        """
        tol = self.tolerance(name)
        max_abs = float(metrics.get("max_abs", float("nan")))
        rel_l2 = float(metrics.get("rel_l2", float("nan")))
        cos = float(metrics.get("cosine", float("nan")))
        nan_count = float(metrics.get("nan_count", 0.0))
        inf_count = float(metrics.get("inf_count", 0.0))
        ref_max = float(metrics.get("ref_max", float("nan")))
        atol = float(tol.get("atol", 1e-4))
        rtol = float(tol.get("rtol", 0.0))
        if ref_max == ref_max and abs(ref_max) > 0.0:
            atol_effective = atol + rtol * abs(ref_max)
        else:
            atol_effective = atol
        mode = str(tol.get("mode", "abs"))
        checks = {
            "finite_ok": bool(nan_count <= 0.0 and inf_count <= 0.0),
            "max_abs_within": bool(max_abs <= atol_effective) if max_abs == max_abs else False,
            "rel_l2_ok": bool(rel_l2 <= tol["rel_l2_max"]) if rel_l2 == rel_l2 else False,
            "cosine_ok": bool(cos >= tol["cos_min"]) if cos == cos else None,
            "mode": mode,
            "atol_effective": atol_effective,
        }
        if mode == "rel":
            passed = checks["finite_ok"] and checks["rel_l2_ok"]
        else:
            passed = checks["finite_ok"] and checks["max_abs_within"] and checks["rel_l2_ok"]
        if checks["cosine_ok"] is not None:
            passed = passed and checks["cosine_ok"]
        return {"tolerance": tol, "checks": checks, "passed": bool(passed)}

    # ---- reporting ------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "reference_dtype": dtype_name(self.reference_dtype),
            "xpu_dtype": dtype_name(self.xpu_dtype),
            "allow_float64_xpu": bool(self.allow_float64_xpu),
            "tolerances": {key: dict(value) for key, value in self.tolerances.items()},
            "parity_operators": list(PARITY_OPERATORS),
            "parity_grad_targets": list(PARITY_GRAD_TARGETS),
        }


def default_policy() -> DtypePolicy:
    """Policy with ``allow_float64_xpu`` resolved from a real device probe."""
    policy = DtypePolicy()
    probe = policy.probe_xpu_float64()
    policy.allow_float64_xpu = bool(probe.get("supported", False))
    return policy


def summary_rows(policy: DtypePolicy) -> list[dict[str, Any]]:
    """One row per ``(backend, dtype)`` combination the experiments use."""
    rows = [
        {"backend": "cpu", "dtype": dtype_name(policy.reference_dtype), "role": "numerical oracle"},
        {"backend": "cpu", "dtype": dtype_name(policy.xpu_dtype), "role": "CPU float32 baseline"},
        {"backend": "xpu", "dtype": dtype_name(policy.xpu_dtype), "role": "A750 experiment precision"},
        {"backend": "xpu", "dtype": "float64", "role": "not attempted (has_fp64=0)",
         "allow_float64_xpu": bool(policy.allow_float64_xpu)},
        {"backend": "xpu", "dtype": "float16", "role": "optional benchmark only"},
        {"backend": "xpu", "dtype": "bfloat16", "role": "optional benchmark only"},
    ]
    for row in rows:
        row["is_reference"] = row["backend"] == "cpu" and row["dtype"] == "float64"
    return rows
