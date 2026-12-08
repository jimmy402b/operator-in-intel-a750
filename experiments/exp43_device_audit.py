"""Phase 43 - platform audit before any XPU migration work.

Produces the two artefacts the experiment manual (section 6, Phase 43) asks for:

* ``results/xpu/audit/device_report.json`` -- OS / Python / PyTorch / XPU
  availability, Intel GPU identity + driver, memory, supported dtypes,
  autograd / Adam / ``torch.compile`` status, oneAPI-DPC++ status, and the
  recorded fallbacks;
* ``results/xpu/audit/operator_matrix.csv`` -- one row per operator the
  continuous surface-volume renderer actually calls, probed on the device.

If ``torch.xpu.is_available()`` is false the script still writes the full
installation diagnosis and exits non-zero: the manual forbids fabricating GPU
results, and a *missing* audit must be visible to whoever runs the pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import torch
import yaml

from eggs_proto.device_backend import DeviceBackend, FallbackLog, dtype_name
from eggs_proto.dtype_policy import DtypePolicy, summary_rows
from eggs_proto.xpu_compat import (
    OPERATOR_CATALOGUE,
    XpuCompat,
    default_compat,
    os_video_controllers,
)

RESULTS_DIR = Path("results/xpu/audit")


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise TypeError(f"config {path} must be a mapping")
    data.setdefault("experiment", "phase43")
    return data


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/exp43.yaml", help="YAML config path")
    parser.add_argument("--out-dir", default=None, help="override results directory")
    parser.add_argument("--device", default=None, choices=("xpu", "cpu"), help="probe device")
    parser.add_argument("--full-compile-probe", action="store_true",
                        help="actually run torch.compile on a tiny graph (slow)")
    parser.add_argument("--no-renderer-smoke", action="store_true",
                        help="skip the CPU/XPU renderer sanity check")
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- #
# system facts
# --------------------------------------------------------------------------- #
def _powershell(script: str) -> str:
    try:
        result = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                                capture_output=True, text=True, timeout=40)
        return (result.stdout or "").strip()
    except Exception as exc:  # pragma: no cover - platform dependent
        return f"<error: {type(exc).__name__}: {exc}>"


def system_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "cpu_count_logical": os.cpu_count(),
    }
    cpu_name = _powershell(
        "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"
    )
    if cpu_name and not cpu_name.startswith("<error"):
        info["cpu_name"] = cpu_name.splitlines()[0].strip()
    ram = _powershell(
        "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,2)"
    )
    try:
        info["total_ram_gb"] = float(ram)
    except Exception:
        info["total_ram_gb"] = None
    try:
        usage = os.statvfs(os.getcwd()) if hasattr(os, "statvfs") else None
        if usage is not None:
            info["disk_free_gb"] = round(usage.f_bavail * usage.f_frsize / 2**30, 2)
    except Exception:
        pass
    if "disk_free_gb" not in info:
        free = _powershell("[math]::Round((Get-PSDrive C).Free/1GB,2)")
        try:
            info["disk_free_gb"] = float(free)
        except Exception:
            info["disk_free_gb"] = None
    return info


def installed_packages() -> dict[str, str]:
    """Versions of the packages that matter for the XPU stack."""
    wanted = ("torch", "triton", "triton-xpu", "intel-sycl-rt", "intel-openmp", "mkl",
              "dpcpp-cpp-rt", "intel-opencl-rt", "numpy", "scipy", "pandas", "pyarrow",
              "matplotlib", "pyyaml")
    try:
        from importlib import metadata
    except Exception:  # pragma: no cover
        return {}
    out: dict[str, str] = {}
    for name in wanted:
        try:
            out[name] = metadata.version(name)
        except Exception:
            out[name] = ""
    return {key: value for key, value in out.items() if value}


# --------------------------------------------------------------------------- #
# renderer sanity (CPU oracle vs XPU float32)
# --------------------------------------------------------------------------- #
def renderer_sanity(device: str, cfg: Mapping[str, Any], fallbacks: FallbackLog) -> dict[str, Any]:
    """Small determinism/parity check: 3 renderers × 2 dtypes on a fixed scene."""
    from eggs_proto.continuous_renderer import (
        ContinuousRenderConfig,
        render_scene_continuous,
    )
    from eggs_proto.continuous_types import phase23_scene

    kinds = list(cfg.get("smoke_scenes", ["single_surface", "volume_volume_overlap"]))
    modes = list(cfg.get("smoke_modes", ["fast", "exact"]))
    n_rays = int(cfg.get("smoke_rays", 64))
    gl_nodes = int(cfg.get("smoke_gl_nodes", 6))
    out: dict[str, Any] = {"scenes": kinds, "modes": modes, "n_rays": n_rays, "cases": []}
    backend_xpu = DeviceBackend.backend_is_available("xpu")
    for kind in kinds:
        scene = phase23_scene(kind, seed=0, n_rays=n_rays)
        for mode in modes:
            base_cfg = ContinuousRenderConfig(mode=mode, gl_nodes=gl_nodes, max_active=32,
                                              ray_chunk=64, k_sigma_support=6.0,
                                              k_sigma_panel=6.0)
            results: dict[str, dict[str, Any]] = {}
            case: dict[str, Any] = {
                "scene": kind, "mode": mode, "n_rays": len(scene.rays),
                "n_primitives": scene.n_primitives,
            }
            for label, dev, dt in (("cpu_f64", "cpu", "float64"), ("cpu_f32", "cpu", "float32")):
                run_cfg = ContinuousRenderConfig(**{**base_cfg.as_dict(), "dtype": dt, "device": dev})
                t0 = time.perf_counter()
                out_r = render_scene_continuous(scene, run_cfg)
                elapsed = time.perf_counter() - t0
                results[label] = {"arrays": out_r.to_numpy(), "seconds": elapsed}
            if backend_xpu and device != "cpu":
                run_cfg = ContinuousRenderConfig(**{**base_cfg.as_dict(), "dtype": "float32", "device": "xpu"})
                try:
                    torch.xpu.synchronize()
                    t0 = time.perf_counter()
                    out_r = render_scene_continuous(scene, run_cfg)
                    torch.xpu.synchronize()
                    elapsed = time.perf_counter() - t0
                    results["xpu_f32"] = {"arrays": out_r.to_numpy(), "seconds": elapsed}
                    case["xpu_device"] = str(out_r.color.device)
                except Exception as exc:
                    fallbacks.record(when=f"exp43.renderer_sanity[{kind}/{mode}]",
                                     requested="xpu:float32", taken="cpu:float64",
                                     reason=f"{type(exc).__name__}: {exc}", ok=False)
                    case["xpu_error"] = f"{type(exc).__name__}: {exc}"
            elif device == "cpu":
                case["xpu_skipped"] = "device=cpu requested"
            else:
                fallbacks.record(when=f"exp43.renderer_sanity[{kind}/{mode}]",
                                 requested="xpu:float32", taken="cpu:float64",
                                 reason="torch.xpu.is_available() is False", ok=False)
                case["xpu_error"] = "XPU unavailable"
            if "xpu_f32" in results:
                import numpy as np

                ref = results["cpu_f64"]["arrays"]
                for key in ("color", "transmittance", "depth", "normal"):
                    diff = np.abs(np.asarray(ref[key], dtype=np.float64)
                                  - np.asarray(results["xpu_f32"]["arrays"][key], dtype=np.float64))
                    case.setdefault("xpu_vs_cpu_f64", {})[key] = {
                        "max_abs": float(diff.max()) if diff.size else 0.0,
                        "mean_abs": float(diff.mean()) if diff.size else 0.0,
                    }
                cpu32 = results["cpu_f32"]["arrays"]
                for key in ("color", "transmittance", "depth", "normal"):
                    diff = np.abs(np.asarray(cpu32[key], dtype=np.float64)
                                  - np.asarray(results["xpu_f32"]["arrays"][key], dtype=np.float64))
                    case.setdefault("xpu_vs_cpu_f32", {})[key] = {
                        "max_abs": float(diff.max()) if diff.size else 0.0,
                        "mean_abs": float(diff.mean()) if diff.size else 0.0,
                    }
            case["seconds"] = {key: float(value["seconds"]) for key, value in results.items()}
            out["cases"].append(case)
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir or cfg.get("results_dir") or RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = str(args.device or cfg.get("device", "xpu")).lower()
    probe_dtype = str(cfg.get("operator_probe_dtype", "float32"))
    full_compile = bool(args.full_compile_probe or cfg.get("full_compile_probe", False))

    compat = default_compat()
    compat.enabled = device != "cpu"
    started = time.time()

    report: dict[str, Any] = {
        "experiment": "phase43_device_audit",
        "phase": 43,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config_path": str(args.config),
        "requested_device": device,
        "system": system_info(),
        "packages": installed_packages(),
        "environment": compat.environment(),
        "display_adapters": os_video_controllers(),
        "xpu_available": compat.is_available(),
        "status": "ok" if compat.is_available() else "xpu_unavailable",
        "backend_availability": DeviceBackend.availability_report(),
        "device_count": compat.device_count(),
        "device_name": compat.device_name(),
        "driver_version": compat.driver_version(),
        "total_memory_mb": compat.total_memory_bytes() / 2**20,
        "device_properties": compat.properties(),
    }

    # ---- dtype / autograd / optimizer / compile ------------------------
    dtype_report: dict[str, Any] = {}
    for name in ("float32", "float64", "float16", "bfloat16"):
        dtype_report[name] = compat.probe_dtype(name)
    report["dtype_support"] = dtype_report
    report["autograd"] = compat.autograd_report()
    report["optimizer_adam"] = compat.optimizer_report()
    report["torch_compile"] = compat.torch_compile_report(full=full_compile)

    # ---- operator matrix ------------------------------------------------
    rows = compat.operator_matrix(dtype=probe_dtype)
    matrix = pd.DataFrame(rows)
    matrix_path = out_dir / "operator_matrix.csv"
    matrix.to_csv(matrix_path, index=False, encoding="utf-8")
    supported = int(matrix["supported"].sum()) if not matrix.empty else 0
    report["operator_matrix"] = {
        "path": str(matrix_path),
        "dtype": probe_dtype,
        "n_operators": int(len(matrix)),
        "n_supported": supported,
        "n_unsupported": int(len(matrix) - supported),
        "unsupported": [row["operator"] for row in rows if not row["supported"]],
        "unsupported_errors": {
            row["operator"]: row["error"] for row in rows if not row["supported"] and row["error"]
        },
        "probe_rows": rows,
    }

    # ---- CPU float32/float64 oracle sanity ------------------------------
    policy = DtypePolicy()
    policy.allow_float64_xpu = bool(dtype_report["float64"].get("supported", False))
    report["dtype_policy"] = policy.describe()
    report["dtype_matrix"] = summary_rows(policy)
    report["float64_on_xpu"] = DtypePolicy.probe_xpu_float64()

    # ---- renderer sanity ------------------------------------------------
    if not args.no_renderer_smoke and cfg.get("renderer_smoke", True):
        try:
            report["renderer_smoke"] = renderer_sanity(device, cfg, compat.fallbacks)
        except Exception as exc:  # pragma: no cover - recorded, not hidden
            report["renderer_smoke"] = {"error": f"{type(exc).__name__}: {exc}"}
            compat.record_fallback(when="exp43.renderer_smoke", requested="xpu:float32",
                                   taken="none", reason=f"{type(exc).__name__}: {exc}", ok=False)
    else:
        report["renderer_smoke"] = {"skipped": True}

    # ---- fallbacks / conclusion ----------------------------------------
    report["fallbacks"] = compat.fallbacks.to_json_dict()
    compat.write_fallbacks(str(out_dir / "fallback_log.json"),
                           header={"experiment": "phase43", "requested_device": device})

    gates = {
        "xpu_is_available": bool(compat.is_available()),
        "float32_forward_backward": bool(dtype_report["float32"].get("supported", False)),
        "float64_available_on_xpu": bool(dtype_report["float64"].get("supported", False)),
        "no_unsupported_required_operator": bool(
            not any(name in report["operator_matrix"]["unsupported"]
                    for name in cfg.get("required_operators", []))
        ),
        "autograd_on_xpu": bool(report["autograd"].get("supported", False)),
        "adam_on_xpu": bool(report["optimizer_adam"].get("supported", False)),
    }
    report["gates"] = gates
    report["android_note"] = ""
    report["verdict"] = {
        "audit_complete": True,
        "xpu_ready_for_migration": bool(all(gates[key] for key in
                                           ("xpu_is_available", "float32_forward_backward",
                                            "autograd_on_xpu"))),
        "blocking_items": [key for key, value in gates.items() if not value
                           and key not in ("float64_available_on_xpu",)],
        "notes": (
            "float64_available_on_xpu is expected False on Alchemist (has_fp64=0); the CPU "
            "float64 oracle therefore stays authoritative and all XPU work is float32."
        ),
    }
    report["elapsed_seconds"] = time.time() - started

    report_path = out_dir / "device_report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    # ---- console summary ------------------------------------------------
    print("=" * 78)
    print("Phase 43 - Intel Arc A750 XPU platform audit")
    print("=" * 78)
    print(f"torch            : {torch.__version__}")
    print(f"xpu available    : {compat.is_available()}")
    if compat.is_available():
        print(f"device           : {compat.device_name()} (count {compat.device_count()})")
        print(f"driver           : {compat.driver_version()} (Level-Zero runtime)")
        print(f"memory           : {compat.total_memory_bytes() / 2**20:.0f} MB")
        props = compat.properties()
        print(f"has_fp64/fp16    : {props.get('has_fp64')} / {props.get('has_fp16')}")
    else:
        print(f"reason           : {report['environment']['unavailable_reason']}")
    print(f"dtypes           : "
          + ", ".join(f"{key}={value['supported']}" for key, value in dtype_report.items()))
    print(f"autograd         : {report['autograd'].get('supported')}")
    print(f"adam             : {report['optimizer_adam'].get('supported')} "
          f"(state on device: {report['optimizer_adam'].get('state_on_device')})")
    print(f"torch.compile    : {report['torch_compile'].get('available')} "
          f"(compiled probe: {report['torch_compile'].get('compiled')})")
    print(f"operators        : {supported}/{len(rows)} supported "
          f"({len(rows) - supported} unsupported)")
    for row in rows:
        if not row["supported"]:
            print(f"  - {row['operator']:16s} {row['error']}")
    print(f"fallbacks        : {len(compat.fallbacks)} recorded")
    print(f"report           : {report_path}")
    print(f"operator matrix  : {matrix_path}")
    print(f"verdict          : xpu_ready_for_migration={report['verdict']['xpu_ready_for_migration']}")

    if not compat.is_available():
        print("\nXPU is NOT available: the migration experiments must not run. "
              "The installation diagnosis above is the deliverable for this phase.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
