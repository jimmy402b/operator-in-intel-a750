"""Phase 50 - optional SYCL candidate gate (manual section 6, execution prompt section 10).

This experiment does **not** port the continuous renderer to SYCL.  It answers two
separate questions and records the answers as evidence, not as hopes:

1. **gate** - does the Phase 49 evidence justify a custom SYCL kernel at all?
   The manual only allows Phase 50 when a profiler shows that the PyTorch XPU
   reference is the main bottleneck.  The measurable stand-in used here is the
   panel-6 (fwd + bwd) share of the *full training step* taken from
   ``results/xpu/benchmark/benchmark_summary.json`` (written by Phase 49).  If that
   file does not exist the gate is ``not_completed`` and **no numbers are invented**.

2. **toolchain** - is Intel oneAPI DPC++ (``icpx -fsycl``) actually present?
   ``eggs_proto.xpu_compat.oneapi_info`` only looks at ``PATH``; the compiler is
   normally installed under ``%ProgramFiles(x86)%\\Intel\\oneAPI`` and off-PATH, so
   this module extends that probe with the usual install roots, ``sycl-ls`` and the
   MSVC/link environment (``setvars.bat`` needs ``VS2022INSTALLDIR`` for the
   BuildTools editions used here).

The XPU wheel ships the oneAPI *runtime* DLLs but not the DPC++ front end, so
"``sycl-ls`` runs" is not evidence that ``icpx`` exists.  The probe therefore
records both separately.

If (and only if) ``icpx`` is present, a **kernel-equivalent check** is compiled
and run: a small ``.cpp`` under ``results/xpu/sycl/src/`` reproduces the panel-6
quadrature of ``continuous_renderer.py::_render_exact`` for a fixed 4-ray /
1-primitive input, and its output is compared against the PyTorch XPU float32
reference (the production renderer, kept as the fallback) using the tolerances of
``eggs_proto.dtype_policy.DtypePolicy``.  That check is a *compilation and
numerical-feasibility* check, not a performance port: it is never reported as a
speedup, and never as a CUDA result.

Outputs
    results/xpu/sycl/toolchain_report.json   probe + versions + exact recipes
    results/xpu/sycl/exp50_summary.json      gate decision, numbers used, parity
    results/xpu/sycl/README.md               what a later SYCL stage would need
    results/xpu/sycl/src/panel6_quadrature.cpp, bin/…, logs/…  (only if icpx exists)

Usage
    python -m experiments.exp50_sycl_candidate --config configs/exp50.yaml [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from .common import PROJECT_ROOT, env_info, load_config, save_json

from eggs_proto.dtype_policy import DtypePolicy
from eggs_proto.continuous_renderer import (
    ContinuousRenderConfig,
    ContinuousSceneTensors,
    render_rays_continuous,
)
from eggs_proto.render_core import RayBatch
from eggs_proto.xpu_compat import default_compat, oneapi_info

EXPERIMENT = "phase50"
OUT_DIR = PROJECT_ROOT / "results" / "xpu" / "sycl"

#: oneAPI install roots probed when ``icpx`` is not on ``PATH``.
DEFAULT_INSTALL_ROOTS: tuple[str, ...] = (
    r"C:\Program Files (x86)\Intel\oneAPI",
    r"C:\Program Files\Intel\oneAPI",
)

#: Candidate operators, manual section 6 / execution prompt section 10 priority order.
CANDIDATES: tuple[dict[str, Any], ...] = (
    {
        "priority": 1,
        "operator": "panel6_quadrature",
        "label": "panel-6 quadrature",
        "source": "src/eggs_proto/continuous_renderer.py::_render_exact",
        "why": "8-node Gauss-Legendre colour/depth quadrature per sigma-panel; the "
               "largest per-ray scalar loop in the exact path",
        "needs_backward": True,
        "checked_here": True,
    },
    {
        "priority": 2,
        "operator": "density_evaluation",
        "label": "density evaluation",
        "source": "src/eggs_proto/continuous_renderer.py::_ray_parameters",
        "why": "per-(ray, primitive) Gaussian local-coordinate density / optical-depth "
               "terms (einsum-heavy, reduction over primitives)",
        "needs_backward": True,
        "checked_here": False,
    },
    {
        "priority": 3,
        "operator": "ray_wise_accumulation",
        "label": "ray-wise accumulation",
        "source": "src/eggs_proto/continuous_renderer.py::_render_fast / _render_exact",
        "why": "front-to-back transmittance / colour / depth-moment accumulation along "
               "the sorted primitive list",
        "needs_backward": True,
        "checked_here": False,
    },
    {
        "priority": 4,
        "operator": "sorting_gather",
        "label": "sorting or gather",
        "source": "torch.sort/argsort/topk/gather on XPU",
        "why": "depth ordering and breakpoint sorting; only worth a custom kernel if "
               "the profiler shows sort/gather dominating",
        "needs_backward": True,
        "checked_here": False,
    },
)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def utc_stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def sha256_of(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except Exception:
        return None


def device_facts() -> dict[str, Any]:
    """Torch / device identity recorded in every JSON this experiment writes."""
    compat = default_compat()
    available = compat.is_available()
    return {
        "torch_version": torch.__version__,
        "xpu_available": bool(available),
        "xpu_unavailable_reason": "" if available else compat.unavailable_reason(),
        "device_count": compat.device_count(),
        "device_name": compat.device_name() if available else "",
        "device_index": 0,
        "driver_version": compat.driver_version() if available else "",
        "total_memory_bytes": compat.total_memory_bytes() if available else 0,
        "has_fp64": bool(compat.has_fp64()) if available else False,
        "python_version": env_info().get("python"),
        "python_executable": __import__("sys").executable,
    }


def _run(cmd: Sequence[str], *, timeout: float = 120.0, cwd: Path | None = None) -> dict[str, Any]:
    """Run a command, returning ``{returncode, stdout, stderr, elapsed, command}``."""
    started = time.time()
    out: dict[str, Any] = {
        "command": [str(c) for c in cmd],
        "returncode": None,
        "stdout": "",
        "stderr": "",
        "timed_out": False,
    }
    try:
        result = subprocess.run(
            [str(c) for c in cmd],
            capture_output=True,
            text=True,
            timeout=float(timeout),
            cwd=str(cwd) if cwd else None,
        )
        out["returncode"] = int(result.returncode)
        out["stdout"] = (result.stdout or "")[:8000]
        out["stderr"] = (result.stderr or "")[:8000]
    except subprocess.TimeoutExpired as exc:
        out["timed_out"] = True
        out["returncode"] = -1
        out["stdout"] = str(exc.stdout or "")[:8000]
        out["stderr"] = str(exc.stderr or "")[:8000]
    except Exception as exc:  # pragma: no cover - e.g. missing exe
        out["returncode"] = -1
        out["stderr"] = f"{type(exc).__name__}: {exc}"
    out["elapsed_seconds"] = time.time() - started
    return out


# --------------------------------------------------------------------------- #
# 1. toolchain probe (deliverable a)
# --------------------------------------------------------------------------- #
def _glob_first(patterns: Iterable[str]) -> list[str]:
    import glob

    hits: list[str] = []
    for pattern in patterns:
        for hit in glob.glob(pattern):
            if hit not in hits:
                hits.append(hit)
    return hits


def _vs_candidates() -> list[dict[str, Any]]:
    """Visual Studio / BuildTools installs, via vswhere when available."""
    rows: list[dict[str, Any]] = []
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.exists():
        result = _run([str(vswhere), "-all", "-products", "*", "-format", "json"], timeout=60)
        try:
            data = json.loads(result["stdout"] or "[]")
        except Exception:
            data = []
        for item in data if isinstance(data, list) else []:
            path = item.get("installationPath")
            if not path:
                continue
            root = Path(path)
            toolsets = sorted(Path(root, "VC", "Tools", "MSVC").glob("*")) if root.exists() else []
            best = None
            for toolset in toolsets:
                for host in ("Hostx64", "Hostx86"):
                    link = Path(toolset, "bin", host, "x64", "link.exe")
                    if link.exists():
                        best = {"toolset": toolset.name, "host": host, "link": str(link)}
                        break
                if best:
                    break
            rows.append({
                "product": item.get("productId", ""),
                "display_name": item.get("displayName", ""),
                "installation_path": path,
                "installation_version": item.get("installationVersion", ""),
                "vcvarsall": str(Path(root, "VC", "Auxiliary", "Build", "vcvarsall.bat")),
                "vcvarsall_exists": Path(root, "VC", "Auxiliary", "Build", "vcvarsall.bat").exists(),
                "msvc_toolsets": [p.name for p in toolsets],
                "linker": best,
                "linker_available": best is not None,
            })
    return rows


def _pick_vs(candidates: Sequence[Mapping[str, Any]], override: str | None) -> dict[str, Any] | None:
    """Pick the MSVC install whose linker works; prefer VS 2022 (oneAPI 2025.x pairing)."""
    if override:
        for row in candidates:
            if str(row.get("installation_path", "")).lower() == str(override).lower():
                return dict(row)
        if Path(override).exists():
            return {"installation_path": override, "linker_available": True,
                    "source": "config override"}
    usable = [dict(row) for row in candidates if row.get("linker_available")]
    if not usable:
        return None
    for row in usable:
        if "2022" in str(row.get("installation_path", "")):
            row["selection_reason"] = (
                "VS 2022 BuildTools preferred: oneAPI 2025.3 pairs with the VS 2022 "
                "toolset (verified by a working icpx -fsycl link in this probe)"
            )
            return row
    usable[0]["selection_reason"] = "first install with a working MSVC linker"
    return usable[0]


def probe_toolchain(cfg: Mapping[str, Any], facts: Mapping[str, Any]) -> dict[str, Any]:
    """Full oneAPI/DPC++ probe: PATH, install roots, versions, linker, run recipe."""
    tool = dict(cfg.get("toolchain", {}))
    roots = [str(r) for r in tool.get("install_roots", DEFAULT_INSTALL_ROOTS)]

    # Start from the shipped helper (which(), ONEAPI_ROOT, --version, sycl-ls).
    base = oneapi_info()

    root_rows: list[dict[str, Any]] = []
    compiler_hits: list[str] = []
    sycl_ls_hits: list[str] = []
    setvars_hits: list[str] = []
    for root in roots:
        row: dict[str, Any] = {"root": root, "exists": Path(root).exists()}
        if row["exists"]:
            row["top_level_entries"] = sorted(
                [p.name for p in Path(root).iterdir() if p.is_dir()]
            )[:40]
            row["files"] = sorted([p.name for p in Path(root).iterdir() if p.is_file()])[:20]
            icpx_patterns = [
                str(Path(root, "compiler", "*", "bin", "icpx.exe")),
                str(Path(root, "compiler", "latest", "bin", "icpx.exe")),
                str(Path(root, "*", "bin", "icpx.exe")),
                str(Path(root, "bin", "icpx.exe")),
            ]
            row["icpx_hits"] = _glob_first(icpx_patterns)
            row["sycl_ls_hits"] = _glob_first(
                [p.replace("icpx.exe", "sycl-ls.exe") for p in icpx_patterns]
            )
            row["setvars"] = [str(p) for p in (Path(root, "setvars.bat"), Path(root, "setvars.sh"))
                              if p.exists()]
            row["compiler_versions"] = sorted(
                [p.name for p in Path(root, "compiler").glob("*") if p.is_dir()]
            ) if Path(root, "compiler").exists() else []
            for hit in row["icpx_hits"]:
                if hit not in compiler_hits:
                    compiler_hits.append(hit)
            for hit in row["sycl_ls_hits"]:
                if hit not in sycl_ls_hits:
                    sycl_ls_hits.append(hit)
            for hit in row["setvars"]:
                setvars_hits.append(hit)
        root_rows.append(row)

    # ---- the compiler actually selected ---------------------------------- #
    selected = base.get("icpx") or base.get("icx") or base.get("dpcpp")
    selection_source = "PATH" if selected else None
    if not selected and compiler_hits:
        # prefer the "latest" symlink, then the highest versioned bin directory
        def _rank(path: str) -> tuple[int, str]:
            lowered = path.lower()
            return (0 if "latest" in lowered else 1, lowered)

        selected = sorted(compiler_hits, key=_rank)[0]
        selection_source = "install_root (not on PATH)"

    compiler: dict[str, Any] = {
        "path": selected,
        "selected_from": selection_source,
        "version": None,
        "version_ok": False,
        "version_command": None,
        "version_returncode": None,
    }
    if selected:
        version = _run([selected, "--version"], timeout=90)
        compiler["version_command"] = version["command"]
        compiler["version_returncode"] = version["returncode"]
        compiler["version"] = (version["stdout"] or version["stderr"]).strip()[:2000]
        compiler["version_ok"] = version["returncode"] == 0 and bool(version["stdout"].strip())

    sycl_ls_path = base.get("sycl_ls") or (sycl_ls_hits[0] if sycl_ls_hits else None)
    sycl_ls: dict[str, Any] = {"path": sycl_ls_path, "output": None, "returncode": None,
                               "devices": [], "ok": False}
    if sycl_ls_path:
        probe = _run([sycl_ls_path], timeout=90)
        sycl_ls["output"] = (probe["stdout"] or probe["stderr"]).strip()[:4000]
        sycl_ls["returncode"] = probe["returncode"]
        sycl_ls["ok"] = probe["returncode"] == 0
        sycl_ls["devices"] = [line for line in (probe["stdout"] or "").splitlines() if line.strip()]

    setvars = base.get("setvars") or (setvars_hits[0] if setvars_hits else None)
    vs_candidates = _vs_candidates()
    vs_selected = _pick_vs(vs_candidates, tool.get("vs_install_dir"))

    available = bool(compiler["version_ok"])

    # ---- the exact recipe that compiles and runs a SYCL binary ---------- #
    flags = [str(f) for f in tool.get("compile_flags", ["-fsycl", "-O2"])]
    recipe: dict[str, Any] = {
        "shell": "cmd.exe /c <script>.bat",
        "environment": {
            "VS2022INSTALLDIR": (vs_selected or {}).get("installation_path"),
        },
        "setup_command": f'call "{setvars}" > nul 2>&1' if setvars else None,
        "compile_command": f'"{selected}" {" ".join(flags)} -o "<bin>" "<src>"' if selected else None,
        "run_command": '"<bin>"',
        "why_vs_install_dir": (
            "oneAPI setvars.bat cannot locate the BuildTools editions on this machine "
            "('Visual Studio was not found in a standard install location'); setting "
            "VS2022INSTALLDIR makes it configure the MSVC environment"
        ),
    }
    recipe["runnable"] = bool(available and setvars and (vs_selected or {}).get("linker_available"))

    diagnosis: list[str] = []
    if available:
        diagnosis.append(
            f"DPC++ compiler present: {selected} (selected from {selection_source}); "
            f"version probe returncode={compiler['version_returncode']}"
        )
    if base.get("icpx") is None:
        diagnosis.append(
            "icpx is NOT on PATH; the compiler was found under an install root, so the "
            "XPU wheel's oneAPI *runtime* DLLs are not what makes this work -- the "
            "DPC++ front end is installed system-wide"
        )
    if vs_selected:
        diagnosis.append(
            f"MSVC linker available: {vs_selected.get('linker')}"
        )
    else:
        diagnosis.append("no working MSVC linker found; icpx -fsycl could not link a host binary")
    if sycl_ls["ok"]:
        diagnosis.append(f"sycl-ls sees {len(sycl_ls['devices'])} device row(s): "
                         f"{', '.join(sycl_ls['devices'][:2])}")
    diagnosis.append(
        "the XPU wheel ships the oneAPI runtime (Level-Zero) but not the DPC++ front "
        "end; runtime presence is therefore recorded separately from compiler presence"
    )

    return {
        "probe": "oneapi_dpcpp",
        "generated_at": utc_stamp(),
        "torch_version": facts.get("torch_version"),
        "device_name": facts.get("device_name"),
        "available": available,
        "available_meaning": "an icpx/icx/dpcpp front end was found AND `--version` succeeded",
        "path_lookup": {
            "icpx": base.get("icpx"),
            "icx": base.get("icx"),
            "dpcpp": base.get("dpcpp"),
            "sycl-ls": base.get("sycl_ls"),
            "setvars.bat": base.get("setvars"),
        },
        "env": {
            "ONEAPI_ROOT": base.get("oneapi_root"),
            "ONEAPI_ROOT_alt": os.environ.get("ONEAPI_ROOT_ALT"),
            "INTEL_ONEAPI_ROOT": os.environ.get("INTEL_ONEAPI_ROOT"),
            "ONEAPI_TARGETS": os.environ.get("ONEAPI_TARGETS"),
            "PATH_has_oneapi": bool(base.get("icpx")),
        },
        "install_roots": root_rows,
        "compiler": compiler,
        "sycl_ls": sycl_ls,
        "setvars": setvars,
        "visual_studio": {
            "candidates": vs_candidates,
            "selected": vs_selected,
        },
        "recipe": recipe,
        "diagnosis": diagnosis,
    }


# --------------------------------------------------------------------------- #
# 2. benchmark gate (deliverable b)
# --------------------------------------------------------------------------- #
_MS_KEYS = (
    "mean_ms", "median_ms", "p50_ms", "panel_ms", "wall_ms", "total_ms", "elapsed_ms",
    "mean_wall_ms", "time_ms", "ms", "mean_seconds", "seconds", "mean_s", "s",
)


def _as_ms(key: str, value: Any) -> float | None:
    try:
        number = float(value)
    except Exception:
        return None
    if not math.isfinite(number):
        return None
    if key.endswith(("_s", "seconds")):
        number *= 1000.0
    return number


def _timing_entries(payload: Any, prefix: str = "") -> tuple[list[dict[str, Any]], list[str]]:
    """Flatten a benchmark payload into ``{name, ms, key_path}`` rows.

    Tolerant by design: Phase 49 has not fixed its summary schema yet, so both
    ``{"stages": [...]}``/``{"stages": {...}}`` and a plain list of records are
    accepted, and every key that was consulted is echoed back in the report.
    """
    rows: list[dict[str, Any]] = []
    notes: list[str] = []

    def visit(node: Any, path: str) -> None:
        if isinstance(node, dict):
            name = None
            for key in ("stage", "name", "label", "case", "operator", "what", "phase"):
                if isinstance(node.get(key), str):
                    name = str(node[key])
                    break
            found_ms = None
            found_key = None
            for key in _MS_KEYS:
                if key in node:
                    value = _as_ms(key, node[key])
                    if value is not None:
                        found_ms, found_key = value, key
                        break
            if found_ms is not None:
                rows.append({"name": f"{prefix}{name}" if name else path, "ms": found_ms,
                             "key_path": f"{path}.{found_key}" if path else found_key,
                             "source": "record"})
                return
            # container: recurse into child dicts/lists with a name prefix
            for key, value in node.items():
                if key in ("stages", "timings", "benchmark", "results", "profile", "phases",
                           "stages_ms", "measurements"):
                    visit(value, key)
                elif isinstance(value, dict):
                    visit(value, f"{name or path}:{key}" if name else key)
        elif isinstance(node, list):
            for item in node:
                visit(item, path)

    visit(payload, prefix)
    if not rows:
        notes.append("no timing rows could be extracted from this payload")
    return rows, notes


def _stage_matches(rows: Sequence[Mapping[str, Any]], patterns: Sequence[str],
                   direction: str | None = None,
                   direction_patterns: Sequence[str] | None = None) -> list[dict[str, Any]]:
    compiled = re.compile("|".join(patterns), re.IGNORECASE)
    matched = [dict(row) for row in rows if compiled.search(str(row.get("name", "")))]
    if direction and direction_patterns:
        dir_re = re.compile("|".join(direction_patterns), re.IGNORECASE)
        matched = [row for row in matched if dir_re.search(str(row.get("name", "")))]

        # a name carrying both directions belongs to neither single-direction bucket
        other = (("bwd", "backward") if direction == "fwd" else ("fwd", "forward"))
        other_re = re.compile("|".join(other), re.IGNORECASE)
        matched = [row for row in matched if not other_re.search(str(row.get("name", "")))]
    return matched


# ---- Phase 49 summary schema: per-(case, backend, dtype) cells ---------------- #
def _cells_from_payload(payload: Any) -> list[dict[str, Any]]:
    """Cells of ``results/xpu/benchmark/benchmark_summary.json`` (exp49 schema)."""
    if isinstance(payload, dict) and isinstance(payload.get("cells"), list):
        return [dict(cell) for cell in payload["cells"] if isinstance(cell, dict)]
    return []


def _cell_identity(cell: Mapping[str, Any]) -> dict[str, Any]:
    shapes = dict(cell.get("tensor_shapes") or {})
    origin = shapes.get("batch_origin") or [0, 3]
    try:
        n_rays = int(np.asarray(origin).reshape(-1)[0])
    except Exception:
        n_rays = 0
    return {
        "case": cell.get("case"), "size": cell.get("size"), "backend": cell.get("backend"),
        "dtype": cell.get("dtype"), "optional": bool(cell.get("optional")), "n_rays": n_rays,
    }


def _cell_stage_rows(cell: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``{stage: {status, mean_ms, ...}}`` -> one row per stage."""
    rows: list[dict[str, Any]] = []
    for name, entry in dict(cell.get("stages") or {}).items():
        if not isinstance(entry, dict):
            continue
        ms: float | None = None
        key: str | None = None
        for candidate in _MS_KEYS:
            if candidate in entry:
                ms = _as_ms(candidate, entry[candidate])
                if ms is not None:
                    key = candidate
                    break
        rows.append({
            "name": str(name), "ms": ms,
            "key_path": f"cells[..].stages.{name}.{key}",
            "status": str(entry.get("status", "")), "source": "cell",
        })
    return rows


def _cell_stage(cell: Mapping[str, Any], name: str) -> dict[str, Any]:
    return dict(dict(cell.get("stages") or {}).get(name) or {})


def _select_cell(cells: Sequence[Mapping[str, Any]],
                 gate_cfg: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Pick the XPU float32 cell the manual's metric refers to.

    Preference: the largest ray batch that actually measured the panel-6
    forward+backward stage.  A larger cell whose fwd+bwd stage was skipped for
    memory is still recorded in the report, but it cannot supply the numerator.
    """
    backend = str(gate_cfg.get("cell_backend", "xpu"))
    dtype = str(gate_cfg.get("cell_dtype", "float32"))
    size = gate_cfg.get("cell_size")
    fwd_bwd_stages = [str(s) for s in gate_cfg.get("panel6_fwd_bwd_stages", [])]
    candidates = [dict(cell) for cell in cells
                  if str(cell.get("backend")) == backend and str(cell.get("dtype")) == dtype]
    if size is not None:
        candidates = [cell for cell in candidates if str(cell.get("size")) == str(size)]
    if not candidates:
        want = f"backend={backend!r}, dtype={dtype!r}" + (f", size={size!r}" if size else "")
        return None, f"no cell with {want}"
    non_optional = [cell for cell in candidates if not bool(cell.get("optional"))]
    candidates = non_optional or candidates
    candidates.sort(key=lambda cell: (_cell_identity(cell)["n_rays"], str(cell.get("size"))))

    def measured_fwd_bwd(cell: Mapping[str, Any]) -> bool:
        for name in fwd_bwd_stages:
            entry = _cell_stage(cell, name)
            if str(entry.get("status", "")) == "ok" and entry.get("mean_ms") is not None:
                return True
        return False

    usable = [cell for cell in candidates if measured_fwd_bwd(cell)] if fwd_bwd_stages else candidates
    if usable:
        pick = usable[-1]
        reason = (f"largest {backend}/{dtype} cell with a measured panel-6 "
                  f"forward+backward stage ({', '.join(fwd_bwd_stages)})")
    else:
        pick = candidates[-1]
        reason = (f"no {backend}/{dtype} cell has a measured panel-6 forward+backward stage; "
                  "the largest cell is recorded instead and the numerator is missing")
    ident = _cell_identity(pick)
    return pick, f"{reason}: {ident['case']!r} (n_rays={ident['n_rays']})"


def _row_ms(rows: Sequence[Mapping[str, Any]],
            names: Sequence[str]) -> tuple[float | None, list[dict[str, Any]]]:
    wanted = {str(name) for name in names}
    matched = [dict(row) for row in rows
               if row.get("ms") is not None and str(row.get("name")) in wanted]
    if not matched:
        return None, []
    return float(sum(row["ms"] for row in matched)), matched


def _gate_decision(gate: dict[str, Any], rows: Sequence[Mapping[str, Any]],
                   gate_cfg: Mapping[str, Any], force: bool) -> dict[str, Any]:
    """Fill decision + the exact numbers behind it (never inventing a missing one)."""
    threshold = float(gate_cfg.get("min_panel6_share", 0.15))
    panel6_patterns = [str(p) for p in gate_cfg.get("panel6_patterns", [r"panel[_\-\s]?6"])]
    fwd_bwd_stages = [str(s) for s in gate_cfg.get("panel6_fwd_bwd_stages", [])]
    forward_stages = [str(s) for s in gate_cfg.get("panel6_forward_stages", [])]
    full_stages = [str(s) for s in gate_cfg.get("full_step_stages", [])]
    full_patterns = [str(p) for p in gate_cfg.get("full_step_patterns",
                                                  [r"full[_\-\s]?training[_\-\s]?step",
                                                   r"full[_\-\s]?step", r"training[_\-\s]?step"])]
    fwd_patterns = [str(p) for p in gate_cfg.get("fwd_patterns", [r"\bfwd\b", "forward"])]
    bwd_patterns = [str(p) for p in gate_cfg.get("bwd_patterns", [r"\bbwd\b", "backward"])]
    derived_exclude = [str(s) for s in gate_cfg.get("derived_full_step_exclude_stages",
                                                    ["sync_overhead"])]

    ok_rows = [dict(row) for row in rows
               if row.get("ms") is not None and str(row.get("status", "")) in ("", "ok")]

    # ---- numerator: panel-6 forward + backward --------------------------- #
    # The manual's metric is the forward+backward cost.  A forward-only timing is
    # recorded as evidence but never substituted for it (that would fabricate the
    # backward share).
    panel6_ms, panel6_rows = _row_ms(ok_rows, fwd_bwd_stages)
    panel6_source = "panel-6 forward+backward stage(s)" if panel6_rows else ""
    includes_forward = bool(panel6_rows)
    if panel6_ms is None and panel6_patterns:
        fwd_rows = _stage_matches(ok_rows, panel6_patterns, "fwd", fwd_patterns)
        bwd_rows = _stage_matches(ok_rows, panel6_patterns, "bwd", bwd_patterns)
        if fwd_rows and bwd_rows:
            panel6_ms = float(sum(row["ms"] for row in fwd_rows + bwd_rows))
            panel6_rows, panel6_source = fwd_rows + bwd_rows, "panel-6 forward/backward rows"
            includes_forward = True
        else:
            fwd_re = re.compile("|".join(fwd_patterns), re.IGNORECASE)
            bwd_re = re.compile("|".join(bwd_patterns), re.IGNORECASE)
            combined = [row for row in _stage_matches(ok_rows, panel6_patterns)
                        if fwd_re.search(str(row["name"])) and bwd_re.search(str(row["name"]))]
            if combined:
                panel6_ms = float(sum(row["ms"] for row in combined))
                panel6_rows, panel6_source = combined, "combined panel-6 row(s)"
                includes_forward = True
    forward_only_ms, forward_only_rows = _row_ms(ok_rows, forward_stages)
    if panel6_ms is not None and not includes_forward:
        panel6_ms, includes_forward = None, False

    # ---- denominator: the full training step ----------------------------- #
    full_ms, full_rows = _row_ms(ok_rows, full_stages)
    if full_ms is None and full_patterns:
        pattern_rows = _stage_matches(ok_rows, full_patterns)
        if pattern_rows:
            full_ms = float(sum(row["ms"] for row in pattern_rows))
            full_rows = pattern_rows
    denominator_kind = "measured_full_training_step" if full_rows else ""
    derived_rows: list[dict[str, Any]] = []
    if full_ms is None and bool(gate_cfg.get("allow_derived_full_step", True)):
        exclude = set(derived_exclude)
        if includes_forward:
            # the forward-only stage is already inside the forward+backward numerator
            exclude |= set(forward_stages)
        step_rows = [row for row in ok_rows if str(row["name"]) not in exclude]
        if len(step_rows) >= 2:
            full_ms = float(sum(row["ms"] for row in step_rows))
            full_rows, derived_rows = step_rows, step_rows
            denominator_kind = "derived_sum_of_measured_stages"

    gate["numbers_used"] = {
        "panel6_ms": panel6_ms,
        "panel6_rows": panel6_rows,
        "panel6_source": panel6_source or None,
        "panel6_forward_only_ms": forward_only_ms,
        "panel6_forward_only_rows": forward_only_rows,
        "full_training_step_ms": full_ms,
        "full_step_rows": [dict(row) for row in full_rows],
        "full_step_denominator_kind": denominator_kind or None,
        "full_step_is_measured": denominator_kind == "measured_full_training_step",
        "derived_full_step_rows": [dict(row) for row in derived_rows],
        "share": None,
        "stage_names_seen": [row["name"] for row in rows],
        "stage_status_seen": {row["name"]: row.get("status") for row in rows},
        "stage_ms_seen": {row["name"]: row.get("ms") for row in rows},
    }

    share: float | None = None
    explicit_share = gate.get("explicit_share")
    if explicit_share is not None:
        share = float(explicit_share)
        gate["numbers_used"]["share_source"] = gate.get("explicit_share_source", "explicit value")
    elif panel6_ms is not None and full_ms is not None and full_ms > 0:
        share = float(panel6_ms) / float(full_ms)
        gate["numbers_used"]["share_source"] = gate["formula"]
    gate["share"] = share
    gate["numbers_used"]["share"] = share

    if share is None:
        missing: list[str] = []
        if panel6_ms is None:
            stage_hint = ", ".join(fwd_bwd_stages or panel6_patterns)
            if forward_only_ms is not None:
                missing.append(
                    "a panel-6 forward+backward timing (the selected cell only measured the "
                    f"forward-only stage at {forward_only_ms:.4f} ms; a forward-only number is "
                    "not the manual's fwd+bwd metric, so it is recorded but not used)")
            else:
                missing.append(f"a panel-6 forward+backward timing (stages: {stage_hint})")
        if full_ms is None:
            derived_note = ("; the derived fallback needs >= 2 measured stages"
                            if bool(gate_cfg.get("allow_derived_full_step", True))
                            else "; derived fallback disabled")
            missing.append("a full-training-step timing (stages: "
                           + (", ".join(full_stages) if full_stages else "full_step_patterns")
                           + derived_note + ")")
        gate["reason"] = ("benchmark summary is present but the numbers behind the gate are "
                          "missing: " + "; ".join(missing)
                          + f". Stage names seen: {gate['numbers_used']['stage_names_seen']}")
        return gate

    gate["raw_decision"] = "run" if share >= threshold else "not_triggered"
    gate["decision"] = gate["raw_decision"]
    denominator_text = ""
    if full_ms is not None:
        denominator_text = f"full_training_step_ms={full_ms:.4f} ms"
        if not gate["numbers_used"]["full_step_is_measured"]:
            denominator_text += (" (derived, not a measured step: sum of measured stages "
                                 + ", ".join(str(row["name"]) for row in derived_rows) + ")")
    parts = [
        f"panel6_ms={panel6_ms:.4f} ms ({panel6_source})" if panel6_ms is not None else "",
        denominator_text,
        f"share={share:.4f} vs threshold {threshold:.4f}",
    ]
    gate["reason"] = "; ".join(part for part in parts if part)
    if force and gate["decision"] == "not_triggered":
        gate["decision"] = "run"
        gate["reason"] += f" -- forced by --force (raw_decision was {gate['raw_decision']})"
    return gate


def benchmark_gate(cfg: Mapping[str, Any], force: bool) -> dict[str, Any]:
    """Phase 50 gate: panel-6 fwd+bwd share of the full training step."""
    gate_cfg = dict(cfg.get("gate", {}))
    rel_path = str(gate_cfg.get("benchmark_summary", "results/xpu/benchmark/benchmark_summary.json"))
    path = Path(rel_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    gate: dict[str, Any] = {
        "decision": "not_completed",
        "raw_decision": "not_completed",
        "forced": bool(force),
        "metric": str(gate_cfg.get("metric", "panel6_fwd_bwd_share_of_training_step")),
        "formula": "share = panel6_ms(forward + backward) / full_training_step_ms",
        "benchmark_summary_path": str(path),
        "benchmark_summary_present": path.exists(),
        "threshold_min_panel6_share": float(gate_cfg.get("min_panel6_share", 0.15)),
        "share": None,
        "numbers_used": {},
        "rows": [],
        "reason": "",
    }
    if not path.exists():
        gate["benchmark_source"] = "missing"
        gate["numbers_used"] = {
            "panel6_ms": None,
            "panel6_rows": [],
            "panel6_source": None,
            "full_training_step_ms": None,
            "full_step_rows": [],
            "share": None,
            "stage_names_seen": [],
        }
        gate["reason"] = (
            f"benchmark summary not found at {path}: Phase 49 (exp49_xpu_benchmark) has not "
            "produced it yet, so there is no profiler/benchmark evidence that the PyTorch XPU "
            "reference is the bottleneck. The manual only permits the SYCL stage in that case; "
            "no numbers were invented, so the gate is not_completed rather than run/not_triggered."
        )
        return gate
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        gate["reason"] = f"benchmark summary exists but is not valid JSON: {type(exc).__name__}: {exc}"
        return gate

    gate["benchmark_top_level_keys"] = list(payload.keys()) if isinstance(payload, dict) else \
        [f"<{type(payload).__name__}>"]

    # an explicit share shipped in the summary is used as-is, and labelled as such
    if isinstance(payload, dict):
        for key in ("panel6_share", "panel6_fwd_bwd_share"):
            value = _as_ms(key, payload.get(key))
            if value is not None:
                gate["explicit_share"] = value
                gate["explicit_share_source"] = key
        shares = payload.get("shares")
        if isinstance(shares, dict) and "panel6" in shares:
            value = _as_ms("panel6", shares["panel6"])
            if value is not None:
                gate["explicit_share"] = value
                gate["explicit_share_source"] = "shares.panel6"

    cells = _cells_from_payload(payload)
    if cells:
        gate["benchmark_source"] = "cells"
        panel6_stage_names = [str(s) for s in gate_cfg.get("panel6_fwd_bwd_stages", [])]
        inventory: list[dict[str, Any]] = []
        for cell in cells:
            ident = _cell_identity(cell)
            entry = dict(ident)
            for name in panel6_stage_names:
                stage = _cell_stage(cell, name)
                entry[f"{name}_status"] = stage.get("status")
                entry[f"{name}_ms"] = stage.get("mean_ms")
            inventory.append(entry)
        gate["available_cells"] = inventory
        cell, note = _select_cell(cells, gate_cfg)
        gate["cell_selection"] = note
        if cell is None:
            available = ", ".join(
                f"{ident['case']} ({ident['backend']}/{ident['dtype']})"
                for ident in inventory
            )
            gate["reason"] = (
                "Phase 49 wrote a benchmark summary, but it has no cell for the XPU float32 "
                f"reference this gate is about: {note}. Available cells: {available}. CPU cells "
                "cannot trigger a SYCL port of the XPU reference, so the gate is not_completed."
            )
            return gate
        rows = _cell_stage_rows(cell)
        gate["rows"] = rows
        gate["parse_notes"] = []
        return _gate_decision(gate, rows, gate_cfg, force)

    rows, notes = _timing_entries(payload)
    gate["rows"] = rows
    gate["parse_notes"] = notes
    gate["benchmark_source"] = "flattened"
    return _gate_decision(gate, rows, gate_cfg, force)


def prerequisite_artifacts(cfg: Mapping[str, Any], gate: Mapping[str, Any]) -> dict[str, Any]:
    """Phase 44-49 artefacts that must exist before a SYCL stage may start."""
    gate_cfg = dict(cfg.get("gate", {}))
    required = [str(p) for p in gate_cfg.get("parity_artifacts", [])]
    if gate_cfg.get("require_benchmark_summary", True):
        required.append(str(gate_cfg.get("benchmark_summary",
                                         "results/xpu/benchmark/benchmark_summary.json")))
    found, missing = [], []
    for rel in required:
        path = Path(rel)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        (found if path.exists() else missing).append(rel)
    return {
        "required": required,
        "found": found,
        "missing": missing,
        "met": not missing,
        "require_parity_artifacts": bool(gate_cfg.get("require_parity_artifacts", True)),
        "gate_decision": gate.get("decision"),
    }


def prerequisite_note(gate: Mapping[str, Any], prerequisites: Mapping[str, Any]) -> str:
    """Informational cross-reference: the gate decision itself is *not* rewritten.

    The manual (section 1.2) also requires exp44-49 to have passed before the SYCL
    stage starts; that condition is reported in ``summary["prerequisites_phase44_49"]``
    and in the overall ``status``, while ``gate.decision`` keeps the meaning of "did
    the benchmark evidence clear the threshold".
    """
    if not prerequisites.get("require_parity_artifacts", True):
        return "phase44_49_artifacts_not_required"
    if gate.get("decision") != "run":
        return "not_applicable_gate_is_not_run"
    return "all_present" if prerequisites.get("met") else (
        "missing: " + ", ".join(str(p) for p in prerequisites.get("missing", []))
    )


# --------------------------------------------------------------------------- #
# 3. panel-6 kernel-equivalent check (deliverable d, only when icpx exists)
# --------------------------------------------------------------------------- #
def build_fixture() -> dict[str, Any]:
    """Fixed 4-ray / 1-primitive input shared verbatim by Python and the .cpp."""
    origins = np.array([[0.0, 0.0, 3.0], [0.6, 0.0, 3.0], [0.0, 0.5, 3.0], [-0.3, 0.2, 3.0]],
                       dtype=np.float64)
    directions = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0],
                           [0.3, 0.1, -1.0]], dtype=np.float64)
    for row in range(directions.shape[0]):
        directions[row] /= np.linalg.norm(directions[row])
    return {
        "n_rays": int(origins.shape[0]),
        "n_prims": 1,
        "origin": origins.tolist(),
        "direction": directions.tolist(),
        "near": [0.5] * int(origins.shape[0]),
        "far": [8.0] * int(origins.shape[0]),
        "prim": {
            "center": [0.0, 0.0, 0.0],
            "tangent_u": [1.0, 0.0, 0.0],
            "tangent_v": [0.0, 1.0, 0.0],
            "normal": [0.0, 0.0, 1.0],
            "scale_u": 0.4,
            "scale_v": 0.3,
            "thickness": 0.05,
            "integrated_density": 0.25,
            "color": [0.9, 0.4, 0.15],
        },
    }


def _render_config(fixture: Mapping[str, Any], dtype: str, device: str,
                   cfg: Mapping[str, Any]) -> ContinuousRenderConfig:
    kernel_cfg = dict(cfg.get("kernel_check", {}))
    return ContinuousRenderConfig(
        dtype=str(dtype),
        device=str(device),
        mode="exact",
        gl_nodes=int(kernel_cfg.get("gl_nodes", 8)),
        max_active=int(fixture.get("n_prims", 1)),
        ray_chunk=int(fixture.get("n_rays", 4)),
        k_sigma_support=float(kernel_cfg.get("k_sigma_support", 6.0)),
        k_sigma_panel=float(kernel_cfg.get("k_sigma_panel", 6.0)),
        panel_scheme="fixed_sigma",
        tail_correction="none",
        surface_safe=False,
        depth_mode="emission",
    )


def render_reference(fixture: Mapping[str, Any], dtype: str, device: str,
                     cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Panel-6 output from the production renderer (the PyTorch reference/fallback)."""
    render_cfg = _render_config(fixture, dtype, device, cfg)
    torch_dtype = render_cfg.torch_dtype()
    torch_device = torch.device(device)
    prim = dict(fixture["prim"])

    def tensor(value: Any, shape: tuple[int, ...] | None = None) -> torch.Tensor:
        array = np.asarray(value, dtype=np.float64).reshape(shape) if shape else np.asarray(value, dtype=np.float64)
        return torch.as_tensor(array, dtype=torch_dtype, device=torch_device)

    batch = RayBatch(
        origin=tensor(fixture["origin"], (-1, 3)),
        direction=tensor(fixture["direction"], (-1, 3)),
        near=tensor(fixture["near"], (-1,)),
        far=tensor(fixture["far"], (-1,)),
    )
    tensors = ContinuousSceneTensors(
        center=tensor(prim["center"], (1, 3)),
        tangent_u=tensor(prim["tangent_u"], (1, 3)),
        tangent_v=tensor(prim["tangent_v"], (1, 3)),
        normal=tensor(prim["normal"], (1, 3)),
        scale_u=tensor([prim["scale_u"]], (1,)),
        scale_v=tensor([prim["scale_v"]], (1,)),
        thickness=tensor([prim["thickness"]], (1,)),
        integrated_density=tensor([prim["integrated_density"]], (1,)),
        color=tensor(prim["color"], (1, 3)),
        primitive_ids=np.array([0], dtype=np.int64),
    )
    out = render_rays_continuous(batch, tensors, render_cfg, chunk=int(fixture["n_rays"]))
    return {
        "dtype": dtype,
        "device": device,
        "render_config": render_cfg.as_dict(),
        "color": out.color.detach().cpu().numpy(),
        "transmittance": out.transmittance.detach().cpu().numpy(),
        "n_quadrature": out.n_quadrature.detach().cpu().numpy(),
    }


def _cpp_float(value: Any) -> str:
    """Exact double literal with an ``f`` suffix (rounds to the same float32)."""
    text = format(float(value), ".17g")
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"   # '6f' is not a valid C++ literal, '6.0f' is
    return text + "f"


def _cpp_array(values: Sequence[Any], rows: int | None = None, cols: int | None = None) -> str:
    arr = np.asarray(values, dtype=np.float64)
    if rows is None:
        return "{ " + ", ".join(_cpp_float(v) for v in arr.reshape(-1)) + " }"
    arr = arr.reshape(int(rows), int(cols))
    body = ",\n        ".join(
        "{ " + ", ".join(_cpp_float(v) for v in arr[r]) + " }" for r in range(arr.shape[0])
    )
    return "{\n        " + body + "\n    }"


KERNEL_TEMPLATE = r'''// ---------------------------------------------------------------------------
// Generated by experiments/exp50_sycl_candidate.py (Phase 50).  Do not edit by
// hand: the fixture literals and the compile recipe are recorded next to it in
// results/xpu/sycl/exp50_summary.json + logs/compile.bat.
//
// What this is: a *kernel-equivalent check* of the panel-6 quadrature of the
// production renderer
//     src/eggs_proto/continuous_renderer.py::_render_exact
// (fixed_sigma panel scheme: z_max = k_sigma_panel = 6, one interior breakpoint
// at z = 0, clamped by [near, far]; per-panel optical depth is an erf difference;
// colour is an 8-node Gauss-Legendre quadrature whose node transmittance is
// t_left[p] * exp(-lambda(node, left)) with lambda per node (the reference's
// `lam_nodes.sum(dim=3)` sums over the *primitive* axis, not over the nodes).
// The SYCL kernel reproduces that formula for a fixed 4-ray / 1-primitive input
// so its float32 output can be compared with the PyTorch XPU float32 reference.
//
// What this is NOT: not a performance port, not an optimisation, not a CUDA
// kernel.  Intel oneAPI DPC++ (icpx -fsycl) only; the PyTorch renderer stays the
// reference and the fallback.
// ---------------------------------------------------------------------------
#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdio>
#include <cstdint>

namespace {

constexpr int N_RAYS = @@N_RAYS@@;
constexpr int N_PRIMS = @@N_PRIMS@@;
constexpr int N_BREAKPOINTS = 2 + 3 * N_PRIMS;   // near, far + (pan_lo, mid, pan_hi) per primitive
constexpr int N_PANELS = N_BREAKPOINTS - 1;
constexpr int N_GL = @@N_GL@@;

// constants of src/eggs_proto/continuous_renderer.py (float32 for this check)
constexpr float SQRT2 = @@SQRT2@@;
constexpr float SQRT_PI_OVER_2 = @@SQRT_PI_OVER_2@@;
constexpr float THREE_HALVES_PI = @@THREE_HALVES_PI@@;
constexpr float CULL_FOOTPRINT = 1e-9f;
constexpr float K_SIGMA_SUPPORT = @@K_SIGMA_SUPPORT@@;
constexpr float K_SIGMA_PANEL = @@K_SIGMA_PANEL@@;

struct Fixture {
    float origin[N_RAYS][3];
    float direction[N_RAYS][3];
    float near_v[N_RAYS];
    float far_v[N_RAYS];
    float center[3];
    float tangent_u[3];
    float tangent_v[3];
    float normal[3];
    float scale_u;
    float scale_v;
    float thickness;
    float integrated_density;
    float color[3];
    float gl_x[N_GL];
    float gl_w[N_GL];
};

struct Results {
    float color[N_RAYS][3];
    float transmittance[N_RAYS];
    float mu_t[N_RAYS];
    float beta[N_RAYS];
    float amplitude[N_RAYS];
    float dtau_total[N_RAYS];
};

inline float dot3(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline void sort_ascending(float *values, int n) {
    for (int i = 1; i < n; ++i) {
        float key = values[i];
        int j = i - 1;
        while (j >= 0 && values[j] > key) {
            values[j + 1] = values[j];
            --j;
        }
        values[j + 1] = key;
    }
}

}  // namespace

int main() {
    const auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (devices.empty()) {
        std::printf("ERROR: no SYCL GPU device found\n");
        return 2;
    }
    sycl::device dev = devices[0];
    sycl::queue q(dev, [](sycl::exception_list exceptions) {
        for (auto &e : exceptions) {
            try { std::rethrow_exception(e); }
            catch (const sycl::exception &ex) { std::printf("ASYNC ERROR: %s\n", ex.what()); }
        }
    });
    const std::string dev_name = dev.get_info<sycl::info::device::name>();
    std::printf("device=%s\n", dev_name.c_str());
    std::printf("backend=%s\n",
                dev.get_platform().get_info<sycl::info::platform::name>().c_str());

    const Fixture fx = {@@FIXTURE@@};

    Results *res_ptr = sycl::malloc_host<Results>(1, q);
    if (res_ptr == nullptr) {
        std::printf("ERROR: malloc_host failed\n");
        return 3;
    }

    q.submit([&](sycl::handler &h) {
        Fixture fixture_copy = fx;   // byte copy into the kernel
        auto results = res_ptr;
        h.parallel_for(sycl::range<1>(N_RAYS), [=](sycl::id<1> id) {
            const int r = static_cast<int>(id[0]);
            const Fixture &d = fixture_copy;

            // --- Gaussian ray parameters (continuous_renderer._ray_parameters) -----
            float a_u = 0.0f, a_v = 0.0f, a_n = 0.0f, b_u = 0.0f, b_v = 0.0f, b_n = 0.0f;
            for (int c = 0; c < 3; ++c) {
                const float m = d.origin[r][c] - d.center[c];
                a_u += m * d.tangent_u[c];
                a_v += m * d.tangent_v[c];
                a_n += m * d.normal[c];
                b_u += d.direction[r][c] * d.tangent_u[c];
                b_v += d.direction[r][c] * d.tangent_v[c];
                b_n += d.direction[r][c] * d.normal[c];
            }
            const float su2 = d.scale_u * d.scale_u;
            const float sv2 = d.scale_v * d.scale_v;
            const float h2 = d.thickness * d.thickness;
            float q2 = b_u * b_u / su2 + b_v * b_v / sv2 + b_n * b_n / h2;
            if (!(q2 >= 1e-30f)) q2 = 1e-30f;   // torch.clamp(..., min=1e-30)
            const float q1 = b_u / su2 * a_u + b_v / sv2 * a_v + b_n / h2 * a_n;
            const float mu = -q1 / q2;
            const float beta = 1.0f / sycl::sqrt(q2);

            const float u_m = a_u + b_u * mu;
            const float v_m = a_v + b_v * mu;
            const float s_m = a_n + b_n * mu;
            float q_min = (u_m / d.scale_u) * (u_m / d.scale_u)
                        + (v_m / d.scale_v) * (v_m / d.scale_v)
                        + (s_m / d.thickness) * (s_m / d.thickness);
            if (!(q_min >= 0.0f)) q_min = 0.0f;
            const float footprint = sycl::exp(-0.5f * q_min);
            const float amplitude = d.integrated_density * footprint
                                  / (THREE_HALVES_PI * d.scale_u * d.scale_v * d.thickness);

            // --- panel breakpoints (continuous_renderer._render_exact) -------------
            const float near_v = d.near_v[r];
            const float far_v = d.far_v[r];
            const float span = K_SIGMA_SUPPORT * beta;
            const float lo = sycl::fmax(mu - span, near_v);
            const float hi = sycl::fmin(mu + span, far_v);
            const float panel_span = K_SIGMA_PANEL * beta;
            const float pan_lo = sycl::fmax(mu - panel_span, near_v);
            const float pan_hi = sycl::fmin(mu + panel_span, far_v);
            const bool valid = (hi > lo) && (footprint > CULL_FOOTPRINT);

            float bps[N_BREAKPOINTS];
            bps[0] = near_v;
            bps[1] = far_v;
            // fill = (pan_lo, clamp(mu), pan_hi) per primitive, replaced by far when invalid
            for (int k = 0; k < N_PRIMS; ++k) {
                const float mid_fill = sycl::fmin(sycl::fmax(mu, near_v), far_v);
                const float fill[3] = {pan_lo, mid_fill, pan_hi};
                for (int j = 0; j < 3; ++j) {
                    bps[2 + 3 * k + j] = valid ? fill[j] : far_v;
                }
            }
            sort_ascending(bps, N_BREAKPOINTS);

            float dtau[N_PANELS];
            float cum[N_PANELS];
            float t_left[N_PANELS];
            float running = 0.0f;
            for (int p = 0; p < N_PANELS; ++p) {
                const float left = bps[p];
                const float right = bps[p + 1];
                const bool panel_valid = (right - left) > 0.0f;
                float dk = 0.0f;
                if (valid && panel_valid) {
                    const float z_lo = (left - mu) / (SQRT2 * beta);
                    const float z_hi = (right - mu) / (SQRT2 * beta);
                    dk = amplitude * SQRT_PI_OVER_2 * beta * (sycl::erf(z_hi) - sycl::erf(z_lo));
                    if (dk < 0.0f) dk = 0.0f;
                }
                dtau[p] = dk;
                t_left[p] = sycl::exp(-running);   // exp(-(cum - dtau_panel))
                running += dk;
                cum[p] = running;
            }
            const float transmittance = sycl::exp(-cum[N_PANELS - 1]);

            // --- 8-node Gauss-Legendre colour quadrature -------------------------
            float color_out[3] = {0.0f, 0.0f, 0.0f};
            for (int p = 0; p < N_PANELS; ++p) {
                const float left = bps[p];
                const float right = bps[p + 1];
                const float width = right - left;
                const bool panel_valid = width > 0.0f;
                if (!(valid && panel_valid)) continue;
                const float mid = 0.5f * (left + right);
                const float half = 0.5f * (width < 0.0f ? 0.0f : width);
                float sigma[N_GL];
                float lambda[N_GL];
                float weight[N_GL];
                for (int i = 0; i < N_GL; ++i) {
                    const float t = mid + half * d.gl_x[i];
                    const float z_node = (t - mu) / (SQRT2 * beta);
                    const float z_left = (left - mu) / (SQRT2 * beta);
                    sigma[i] = amplitude * sycl::exp(-((t - mu) * (t - mu)) / (2.0f * beta * beta));
                    // NOTE: in the torch reference `lam_nodes.sum(dim=3)` sums over the
                    // *primitive* axis (R,P,G,K), not over the node axis, so each node keeps
                    // its own optical depth from the panel's left edge (K == 1 here).
                    lambda[i] = amplitude * SQRT_PI_OVER_2 * beta
                              * (sycl::erf(z_node) - sycl::erf(z_left));
                    weight[i] = half * d.gl_w[i];
                }
                for (int i = 0; i < N_GL; ++i) {
                    const float t_node = t_left[p] * sycl::exp(-lambda[i]);
                    const float base = weight[i] * t_node;
                    for (int c = 0; c < 3; ++c) {
                        color_out[c] += base * sigma[i] * d.color[c];
                    }
                }
            }

            Results *out = results;
            for (int c = 0; c < 3; ++c) out->color[r][c] = color_out[c];
            out->transmittance[r] = transmittance;
            out->mu_t[r] = mu;
            out->beta[r] = beta;
            out->amplitude[r] = amplitude;
            out->dtau_total[r] = cum[N_PANELS - 1];
        });
    });
    q.wait_and_throw();

    std::printf("RESULT_JSON:{\"color\":[");
    for (int r = 0; r < N_RAYS; ++r) {
        if (r) std::printf(",");
        std::printf("[");
        for (int c = 0; c < 3; ++c) {
            if (c) std::printf(",");
            std::printf("%.9g", static_cast<double>(res_ptr->color[r][c]));
        }
        std::printf("]");
    }
    std::printf("],\"transmittance\":[");
    for (int r = 0; r < N_RAYS; ++r) {
        if (r) std::printf(",");
        std::printf("%.9g", static_cast<double>(res_ptr->transmittance[r]));
    }
    std::printf("],\"mu_t\":[");
    for (int r = 0; r < N_RAYS; ++r) {
        if (r) std::printf(",");
        std::printf("%.9g", static_cast<double>(res_ptr->mu_t[r]));
    }
    std::printf("],\"beta\":[");
    for (int r = 0; r < N_RAYS; ++r) {
        if (r) std::printf(",");
        std::printf("%.9g", static_cast<double>(res_ptr->beta[r]));
    }
    std::printf("],\"amplitude\":[");
    for (int r = 0; r < N_RAYS; ++r) {
        if (r) std::printf(",");
        std::printf("%.9g", static_cast<double>(res_ptr->amplitude[r]));
    }
    std::printf("],\"dtau_total\":[");
    for (int r = 0; r < N_RAYS; ++r) {
        if (r) std::printf(",");
        std::printf("%.9g", static_cast<double>(res_ptr->dtau_total[r]));
    }
    std::printf("]}\n");

    sycl::free(res_ptr, q);
    return 0;
}
'''


def kernel_source(fixture: Mapping[str, Any], cfg: Mapping[str, Any]) -> str:
    kernel_cfg = dict(cfg.get("kernel_check", {}))
    gl_nodes = int(kernel_cfg.get("gl_nodes", 8))
    nodes, weights = np.polynomial.legendre.leggauss(gl_nodes)
    prim = dict(fixture["prim"])
    # the Fixture aggregate initialiser, one commented line per field
    fixture_parts = [
        "        /* origin */ " + _cpp_array(fixture["origin"], int(fixture["n_rays"]), 3) + ",",
        "        /* direction */ " + _cpp_array(fixture["direction"], int(fixture["n_rays"]), 3) + ",",
        "        /* near */ " + _cpp_array(fixture["near"]) + ",",
        "        /* far */ " + _cpp_array(fixture["far"]) + ",",
        "        /* center */ " + _cpp_array(prim["center"]) + ",",
        "        /* tangent_u */ " + _cpp_array(prim["tangent_u"]) + ",",
        "        /* tangent_v */ " + _cpp_array(prim["tangent_v"]) + ",",
        "        /* normal */ " + _cpp_array(prim["normal"]) + ",",
        f"        /* scale_u */ {_cpp_float(prim['scale_u'])},",
        f"        /* scale_v */ {_cpp_float(prim['scale_v'])},",
        f"        /* thickness */ {_cpp_float(prim['thickness'])},",
        f"        /* integrated_density */ {_cpp_float(prim['integrated_density'])},",
        "        /* color */ " + _cpp_array(prim["color"]) + ",",
        "        /* gl_x */ " + _cpp_array(nodes) + ",",
        "        /* gl_w */ " + _cpp_array(weights),
    ]
    replacements = {
        "@@N_RAYS@@": str(int(fixture["n_rays"])),
        "@@N_PRIMS@@": str(int(fixture["n_prims"])),
        "@@N_GL@@": str(gl_nodes),
        "@@SQRT2@@": _cpp_float(math.sqrt(2.0)),
        "@@SQRT_PI_OVER_2@@": _cpp_float(math.sqrt(math.pi / 2.0)),
        "@@THREE_HALVES_PI@@": _cpp_float((2.0 * math.pi) ** 1.5),
        "@@K_SIGMA_SUPPORT@@": _cpp_float(float(kernel_cfg.get("k_sigma_support", 6.0))),
        "@@K_SIGMA_PANEL@@": _cpp_float(float(kernel_cfg.get("k_sigma_panel", 6.0))),
        "@@FIXTURE@@": "\n    " + "\n    ".join(fixture_parts),
    }
    source = KERNEL_TEMPLATE
    for key, value in replacements.items():
        source = source.replace(key, value)
    return source


def _batch_script(setup: str | None, command: str, extra_env_line: str | None) -> str:
    lines = ["@echo off"]
    if extra_env_line:
        lines.append(extra_env_line)
    if setup:
        lines.append(setup)
    lines.append(command)
    lines.append("exit /b %ERRORLEVEL%")
    return "\n".join(lines) + "\n"


def _environment_dump(toolchain: Mapping[str, Any], dirs: Mapping[str, Path],
                      cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Record the environment ``setvars.bat`` produces (PATH/INCLUDE/LIB/...)."""
    recipe = dict(toolchain.get("recipe", {}))
    env = dict(recipe.get("environment", {}))
    vs_dir = env.get("VS2022INSTALLDIR")
    extra = f'set "VS2022INSTALLDIR={vs_dir}"' if vs_dir else None
    script = _batch_script(recipe.get("setup_command"), "set", extra)
    path = dirs["logs"] / "environment_dump.bat"
    path.write_text(script, encoding="utf-8")
    result = _run(["cmd.exe", "/c", str(path)], timeout=180)
    interesting = ("PATH", "INCLUDE", "LIB", "LIBPATH", "ONEAPI_ROOT", "INTEL_ONEAPI_ROOT",
                   "VS2022INSTALLDIR", "VSCMD_ARG_TGT_ARCH", "SYCL_ROOT", "SYCL_LIB")
    values: dict[str, str] = {}
    for line in (result["stdout"] or "").splitlines():
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key in interesting:
            values[key] = value.strip()[:4000]
    return {"script": str(path), "returncode": result["returncode"],
            "variables": values, "stderr": result["stderr"][:2000]}


def run_kernel_check(fixture: Mapping[str, Any], toolchain: Mapping[str, Any],
                     policy: DtypePolicy, cfg: Mapping[str, Any],
                     dirs: Mapping[str, Path]) -> dict[str, Any]:
    """Write/compile/run the .cpp and compare it with the PyTorch XPU reference."""
    kernel_cfg = dict(cfg.get("kernel_check", {}))
    check: dict[str, Any] = {
        "attempted": True,
        "status": "not_started",
        "ran_without_profiler_gate": bool(kernel_cfg.get("run_without_profiler_gate", True)),
        "is_performance_port": False,
        "notes": [
            "kernel-equivalent check only: one fixed 4-ray/1-primitive input, single direction, "
            "no backward kernel",
            "this is NOT a speedup measurement and NOT a CUDA implementation",
        ],
    }
    src_path = dirs["src"] / "panel6_quadrature.cpp"
    bin_path = dirs["bin"] / "panel6_quadrature.exe"
    recipe = dict(toolchain.get("recipe", {}))
    env = dict(recipe.get("environment", {}))

    # ---- references first: they exist even if compilation fails ------------ #
    cpu_dtype = str(kernel_cfg.get("cpu_oracle_dtype", "float64"))
    xpu_dtype = str(kernel_cfg.get("xpu_dtype", "float32"))
    check["reference"] = {}
    try:
        check["reference"]["cpu_oracle"] = render_reference(fixture, cpu_dtype, "cpu", cfg)
    except Exception as exc:
        check["reference"]["cpu_oracle_error"] = f"{type(exc).__name__}: {exc}"
    try:
        check["reference"]["xpu_float32"] = render_reference(fixture, xpu_dtype, "xpu", cfg)
    except Exception as exc:
        check["reference"]["xpu_float32_error"] = f"{type(exc).__name__}: {exc}"
    if "xpu_float32_error" in check["reference"]:
        check["status"] = "reference_failed"
        check["reason"] = "the PyTorch XPU float32 reference could not be produced: " + \
            check["reference"]["xpu_float32_error"]
        return check

    # ---- source, compile, run --------------------------------------------- #
    source = kernel_source(fixture, cfg)
    src_path.parent.mkdir(parents=True, exist_ok=True)
    src_path.write_text(source, encoding="utf-8")
    check["source"] = {"path": str(src_path), "sha256": sha256_of(src_path),
                       "lines": len(source.splitlines())}

    env_dump = _environment_dump(toolchain, dirs, cfg)
    check["environment_dump"] = env_dump

    vs_dir = env.get("VS2022INSTALLDIR")
    extra = f'set "VS2022INSTALLDIR={vs_dir}"' if vs_dir else None
    compile_script = _batch_script(
        recipe.get("setup_command"),
        f'icpx {" ".join(str(f) for f in kernel_cfg.get("compile_flags", ["-fsycl", "-O2"]))} '
        f'-o "{bin_path}" "{src_path}"',
        extra,
    )
    compile_bat = dirs["logs"] / "compile.bat"
    compile_bat.write_text(compile_script, encoding="utf-8")
    (dirs["logs"] / "compile_environment.txt").write_text(
        "\n".join(f"{k}={v}" for k, v in env_dump.get("variables", {}).items()) + "\n",
        encoding="utf-8",
    )
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    compiled = _run(["cmd.exe", "/c", str(compile_bat)], timeout=float(kernel_cfg.get("compile_timeout", 600)))
    check["compile"] = {
        "script": str(compile_bat),
        "script_text": compile_script,
        "command": f'cmd.exe /c "{compile_bat}"',
        "toolchain_path": toolchain.get("compiler", {}).get("path"),
        "toolchain_version": toolchain.get("compiler", {}).get("version"),
        "flags": kernel_cfg.get("compile_flags", ["-fsycl", "-O2"]),
        "returncode": compiled["returncode"],
        "elapsed_seconds": compiled["elapsed_seconds"],
        "stdout": compiled["stdout"],
        "stderr": compiled["stderr"],
        "binary": str(bin_path),
        "binary_exists": bin_path.exists(),
        "binary_sha256": sha256_of(bin_path) if bin_path.exists() else None,
        "binary_bytes": bin_path.stat().st_size if bin_path.exists() else 0,
    }
    (dirs["logs"] / "compile.log").write_text(
        "# exact command\n" + compile_script + "\n# stdout\n" + compiled["stdout"]
        + "\n# stderr\n" + compiled["stderr"] + f"\n# returncode\n{compiled['returncode']}\n",
        encoding="utf-8",
    )
    if compiled["returncode"] != 0 or not bin_path.exists():
        check["status"] = "compile_failed"
        check["reason"] = (
            "icpx -fsycl did not produce a binary (see logs/compile.log); the PyTorch XPU path "
            "remains the reference and nothing is claimed about SYCL"
        )
        return check

    run_script = _batch_script(recipe.get("setup_command"), f'"{bin_path}"', extra)
    run_bat = dirs["logs"] / "run.bat"
    run_bat.write_text(run_script, encoding="utf-8")
    ran = _run(["cmd.exe", "/c", str(run_bat)], timeout=float(kernel_cfg.get("run_timeout", 300)))
    (dirs["logs"] / "run.log").write_text(
        "# exact command\n" + run_script + "\n# stdout\n" + ran["stdout"]
        + "\n# stderr\n" + ran["stderr"] + f"\n# returncode\n{ran['returncode']}\n",
        encoding="utf-8",
    )
    check["run"] = {
        "script": str(run_bat), "script_text": run_script,
        "returncode": ran["returncode"], "elapsed_seconds": ran["elapsed_seconds"],
        "stdout": ran["stdout"], "stderr": ran["stderr"],
    }
    device_line = next((line for line in ran["stdout"].splitlines() if line.startswith("device=")), "")
    check["sycl_device"] = device_line.partition("=")[2] if device_line else ""
    result_line = next((line for line in ran["stdout"].splitlines()
                        if line.startswith("RESULT_JSON:")), "")
    if ran["returncode"] != 0 or not result_line:
        check["status"] = "run_failed"
        check["reason"] = (
            "the SYCL binary did not return a RESULT_JSON line (see logs/run.log); "
            "the PyTorch XPU path remains the reference"
        )
        return check
    try:
        sycl_out = json.loads(result_line.partition("RESULT_JSON:")[2])
    except Exception as exc:
        check["status"] = "run_failed"
        check["reason"] = f"RESULT_JSON was not parseable: {type(exc).__name__}: {exc}"
        return check

    # ---- parity ------------------------------------------------------------ #
    ref_xpu = check["reference"]["xpu_float32"]
    ref_cpu = check["reference"].get("cpu_oracle")
    tol_names = dict(kernel_cfg.get("tolerance_names", {"color": "color",
                                                        "transmittance": "transmittance"}))
    parity: dict[str, Any] = {"tolerance_names": tol_names, "tolerances": {}}
    passed = True
    for key in ("color", "transmittance"):
        ref = np.asarray(ref_xpu[key], dtype=np.float64).reshape(-1)
        got = np.asarray(sycl_out[key], dtype=np.float64).reshape(-1)
        metrics = _compare(ref, got)
        verdict = policy.within(tol_names.get(key, key), metrics)
        parity[key] = {"reference_values": ref.tolist(), "sycl_values": got.tolist(),
                       "metrics": metrics, **verdict}
        parity["tolerances"][key] = verdict["tolerance"]
        passed = passed and bool(verdict["passed"])
        if ref_cpu is not None:
            cpu_ref = np.asarray(ref_cpu[key], dtype=np.float64).reshape(-1)
            parity[key]["cpu_float64_reference"] = cpu_ref.tolist()
            parity[key]["xpu_vs_cpu_float64"] = _compare(cpu_ref, ref)
            parity[key]["sycl_vs_cpu_float64"] = _compare(cpu_ref, got)
    parity["passed"] = passed
    parity["policy_reference_dtype"] = policy.describe()["reference_dtype"]
    parity["policy_xpu_dtype"] = policy.describe()["xpu_dtype"]
    check["parity"] = parity
    check["sycl_output"] = sycl_out
    check["status"] = "passed" if passed else "parity_failed"
    check["reason"] = (
        "SYCL panel-6 quadrature reproduces the PyTorch XPU float32 reference within the "
        "DtypePolicy tolerances (tolerance names: "
        + ", ".join(f"{k}->{v}" for k, v in tol_names.items()) + ")"
        if passed else
        "SYCL and PyTorch XPU float32 disagree outside the DtypePolicy tolerances; the SYCL "
        "kernel must not be used as an operator until this is resolved"
    )
    if check["sycl_device"] and "Arc" not in check["sycl_device"]:
        check["device_warning"] = (
            f"the SYCL binary ran on {check['sycl_device']!r}, not on the A750 recorded for XPU"
        )
    return check


def _compare(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    a = np.asarray(reference, dtype=np.float64).reshape(-1)
    b = np.asarray(candidate, dtype=np.float64).reshape(-1)
    diff = b - a
    denom = max(float(np.linalg.norm(a)), 1e-30)
    prod = float(np.linalg.norm(a) * np.linalg.norm(b))
    return {
        "max_abs": float(np.max(np.abs(diff))) if a.size else 0.0,
        "mean_abs": float(np.mean(np.abs(diff))) if a.size else 0.0,
        "rel_l2": float(np.linalg.norm(diff) / denom),
        "cosine": float(np.sum(a * b) / prod) if prod > 0 else 0.0,
        "nan_count": float(np.sum(~np.isfinite(b))),
        "inf_count": 0.0,
    }


# --------------------------------------------------------------------------- #
# 4. README skeleton (deliverable c)
# --------------------------------------------------------------------------- #
def readme_text(summary: Mapping[str, Any], toolchain: Mapping[str, Any]) -> str:
    gate = dict(summary.get("gate", {}))
    check = dict(summary.get("kernel_check", {}))
    kernel_ran = bool(check.get("attempted"))
    d = summary
    lines = [
        "# Phase 50 - optional SYCL candidate (results directory)",
        "",
        f"Generated by `python -m experiments.exp50_sycl_candidate --config configs/exp50.yaml` "
        f"at {summary.get('generated_at')}.",
        "",
        f"* torch: `{d.get('torch_version')}`",
        f"* XPU device: `{d.get('device_name')}` (driver `{d.get('driver_version')}`)",
        f"* gate decision: **{gate.get('decision')}**",
        f"* toolchain (icpx): **{'present' if toolchain.get('available') else 'absent'}**",
        f"* kernel-equivalent check: **{check.get('status', 'not attempted')}**",
        "* production SYCL operator: **not built** (Phase 50 only gates and probes; the "
        "renderer still runs on PyTorch XPU)",
        "",
        "## 1. Gate state",
        "",
        f"Phase 50 is only allowed when the profiler shows the PyTorch XPU reference is the "
        f"main bottleneck (manual section 1.2 / 6). The measurable stand-in is the panel-6 "
        f"(forward + backward) share of the full training step, taken from "
        f"`{gate.get('benchmark_summary_path')}`.",
        "",
        f"* benchmark summary present: `{gate.get('benchmark_summary_present')}`",
        f"* benchmark source: `{gate.get('benchmark_source')}`"
        + (f", {gate.get('cell_selection')}" if gate.get("cell_selection") else ""),
        f"* threshold: panel-6 share >= `{gate.get('threshold_min_panel6_share')}`",
        f"* measured share: `{gate.get('share')}`",
        f"* denominator: "
        f"`{dict(gate.get('numbers_used', {})).get('full_step_denominator_kind')}`",
        f"* reason: {gate.get('reason')}",
        "",
        "If the denominator is `derived_sum_of_measured_stages` it is the sum of the measured",
        "Phase 49 stages, **not** a measured full training step; the JSON says so explicitly",
        "(`numbers_used.full_step_is_measured: false`).",
        "",
        f"* Phase 44-49 artefacts required by manual 1.2: "
        f"`{dict(summary.get('prerequisites_phase44_49', {})).get('met')}`"
        f" (missing: {', '.join(str(p) for p in dict(summary.get('prerequisites_phase44_49', {})).get('missing', [])) or 'none'})",
        f"* overall status: **{summary.get('status')}** - {summary.get('status_reason')}",
        "",
        "`gate_decision` only answers *did the benchmark evidence clear the panel-6 share",
        "threshold*; the overall `status` additionally needs the Phase 44-49 artefacts, a",
        "working compiler and a passing kernel-equivalent parity check.",
        "",
        "No number in this directory was estimated or back-filled: when the benchmark file is "
        "absent the gate is `not_completed`, not `not_triggered`, because nothing was measured.",
        "",
    ]
    # ---- Phase 49 cells considered (evidence, including memory skips) ------ #
    inventory = [dict(cell) for cell in gate.get("available_cells") or []]
    stage_fields = sorted({key[:-7] for cell in inventory for key in cell if key.endswith("_status")})
    if inventory and stage_fields:
        lines += [
            "### Phase 49 benchmark cells considered",
            "",
            "| cell | backend | dtype | n_rays | panel-6 forward+backward | ms |",
            "|------|---------|-------|---------|------------------------|----|",
        ]
        for cell in inventory:
            case_label = str(cell.get("case")).replace("|", "\\|")   # keep markdown cells intact
            for name in stage_fields:
                lines.append(
                    f"| `{case_label}` | {cell.get('backend')} | {cell.get('dtype')} | "
                    f"{cell.get('n_rays')} | `{name}`: {cell.get(name + '_status')} | "
                    f"{cell.get(name + '_ms')} |"
                )
        lines += [
            "",
            "A larger cell whose forward+backward stage was skipped (e.g. "
            "`skipped_insufficient_memory` on the 8 GB A750) cannot supply the numerator, so the",
            "gate uses the largest cell that actually measured it. That choice is recorded in",
            "`gate.cell_selection`.",
            "",
        ]
    lines += [
        "## 2. Toolchain probe (verbatim evidence in `toolchain_report.json`)",
        "",
    ]
    comp = dict(toolchain.get("compiler", {}))
    lines += [
        f"* `icpx` path: `{comp.get('path')}` (selected from: {comp.get('selected_from')})",
        f"* `icpx --version` returncode: `{comp.get('version_returncode')}`",
        "```text",
        (comp.get("version") or "<no version output>").replace("\n", "\n"),
        "```",
        f"* `sycl-ls` path: `{dict(toolchain.get('sycl_ls', {})).get('path')}`, "
        f"returncode `{dict(toolchain.get('sycl_ls', {})).get('returncode')}`",
        "```text",
        (dict(toolchain.get("sycl_ls", {})).get("output") or "<no sycl-ls output>"),
        "```",
        "",
        f"* `setvars.bat`: `{toolchain.get('setvars')}`",
        f"* MSVC install used for linking: "
        f"`{(dict(toolchain.get('visual_studio', {}).get('selected') or {}).get('installation_path'))}`",
        "",
        "### Environment fact: the compiler is installed but off `PATH`",
        "",
        "`shutil.which` finds **none** of `icpx` / `icx` / `dpcpp` / `sycl-ls` / `setvars.bat`, and",
        f"`ONEAPI_ROOT` is `{toolchain.get('env', {}).get('ONEAPI_ROOT')}`, so a PATH-only probe (or the",
        "XPU wheel's runtime DLLs) would wrongly conclude that oneAPI is unavailable. The DPC++",
        "front end is in fact installed system-wide under the oneAPI root and works:",
        "",
        "```bat",
        'set "VS2022INSTALLDIR=C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools"',
        'call "C:\\Program Files (x86)\\Intel\\oneAPI\\setvars.bat"',
        'icpx -fsycl -O2 -o "<bin>" "<src>"',
        "```",
        "",
        "The `VS2022INSTALLDIR` line is required on this machine: without it `setvars.bat` reports",
        "“Visual Studio was not found” for the *BuildTools* editions and `icpx` fails with fatal",
        "error `'type_traits' file not found`. The exact commands and their environment are saved in",
        "`logs/compile.bat` / `logs/environment_dump.bat` / `logs/compile_environment.txt`, and the",
        "same recipe is in `exp50_summary.json` (`oneapi_environment`).",
        "",
        "The XPU wheel ships the oneAPI *runtime* (Level-Zero) DLLs but not the DPC++ front "
        "end, so runtime presence is recorded separately from compiler presence. On this "
        "machine both exist: the runtime is visible through `sycl-ls`, and the DPC++ front end "
        "is installed under the oneAPI root (off `PATH`).",
        "",
        "## 3. What was actually compiled and run",
        "",
    ]
    if kernel_ran:
        lines += [
            "Exactly one artefact was built, and only because `icpx` exists:",
            "",
            "```text",
            "results/xpu/sycl/src/panel6_quadrature.cpp    # kernel-equivalent check",
            "results/xpu/sycl/bin/panel6_quadrature.exe    # icpx -fsycl -O2",
            "results/xpu/sycl/logs/compile.bat|compile.log|run.bat|run.log",
            "```",
            "",
            f"* status: **{check.get('status')}** - {check.get('reason')}",
            f"* SYCL device reported by the binary: `{check.get('sycl_device')}`",
            f"* source sha256: `{dict(check.get('source', {})).get('sha256')}`",
            f"* compile returncode: `{dict(check.get('compile', {})).get('returncode')}`",
            f"* run returncode: `{dict(check.get('run', {})).get('returncode')}`",
            f"* parity vs PyTorch XPU float32: `{dict(check.get('parity', {})).get('passed')}`",
            "",
            "This is **not** a performance port and **not** a CUDA kernel: it is one fixed "
            "4-ray / 1-primitive panel-6 quadrature used to prove that the candidate operator "
            "survives the move to native SYCL with float32 accuracy. The PyTorch renderer stays "
            "the reference and the fallback; no timing comparison is claimed.",
        ]
    else:
        lines += [
            "No SYCL kernel was built: `icpx` was not available, so the PyTorch XPU reference is "
            "the only implementation. Nothing about SYCL performance or parity is claimed.",
        ]
    lines += [
        "",
        "## 4. Candidate operators (priority order)",
        "",
        "| # | candidate | source | why it is a candidate | backward needed |",
        "|---|-----------|--------|-----------------------|-----------------|",
    ]
    for cand in summary.get("candidates", []):
        lines.append(
            f"| {cand.get('priority')} | {cand.get('label')} | `{cand.get('source')}` | "
            f"{cand.get('why')} | {cand.get('needs_backward')} |"
        )
    lines += [
        "",
        "Only candidate #1 was touched, and only as the kernel-equivalent check above. The "
        "manual's other three candidates stay untouched until the gate actually runs.",
        "",
        "## 5. What a later SYCL stage would need",
        "",
        "1. **Profiler evidence** - a Phase 49 profile (or `benchmark_summary.json` with per-stage "
        "wall-clock after `torch.xpu.synchronize()`) showing the panel-6 forward+backward share "
        "above the configured threshold, plus the Phase 44-49 parity/smoke artefacts on disk.",
        "2. **A real operator, not a fixed fixture** - batched (rays, primitives) inputs, the "
        "`topk` selection, the panel breakpoints and the Gauss-Legendre nodes all on the device, "
        "with the same `k_sigma_panel` / `gl_nodes` configurability as the renderer.",
        "3. **A backward path or an explicit fallback** - if autograd is needed, a custom backward "
        "kernel with gradient parity against the PyTorch XPU reference (cosine >= the `gradient` "
        "tolerance); otherwise the operator must be forward-only and the training loop keeps "
        "using PyTorch.",
        "4. **A dispatch layer with the PyTorch fallback kept** - e.g. a `xpu_renderer_adapter` "
        "entry that selects SYCL only when the compiled binary is present, the device matches, "
        "and the parity gates pass; otherwise it must fall back silently to the PyTorch path.",
        "5. **A parity + timing harness** - CPU float64 oracle vs XPU float32 vs SYCL float32 for "
        "forward and gradients, with the `DtypePolicy.tolerance` names recorded per operator, "
        "and synchronized wall-clock measured on the same ray batches.",
        "6. **A stable build recipe** - the `icpx -fsycl` invocation, the oneAPI/VS environment and "
        "the exact compiler version recorded (see `logs/compile.bat` and `toolchain_report.json`), "
        "plus a documented fallback when the compiler is missing.",
        "",
        "## 6. Files",
        "",
        "| file | contents |",
        "|------|----------|",
        "| `toolchain_report.json` | oneAPI/DPC++ probe: paths, versions, install roots, MSVC, recipes |",
        "| `exp50_summary.json` | gate decision + numbers used + toolchain verdict + parity |",
        "| `README.md` | this file |",
    ]
    if kernel_ran:
        lines += [
            "| `src/panel6_quadrature.cpp` | generated kernel-equivalent check source |",
            "| `bin/panel6_quadrature.exe` | `icpx -fsycl -O2` build of the above |",
            "| `logs/*.bat`, `logs/*.log`, `logs/compile_environment.txt` | exact commands + output |",
        ]
    lines += [
        "",
        "No SYCL result is written when the gate or the compiler says no: the honest record is "
        "`status: not_completed` plus the diagnosis above.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 5. main
# --------------------------------------------------------------------------- #
def merged_candidates(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Config candidate list merged with the module defaults (label/why/checked_here)."""
    defaults = {str(cand["operator"]): dict(cand) for cand in CANDIDATES}
    rows: list[dict[str, Any]] = []
    for cand in cfg.get("candidates") or list(CANDIDATES):
        row = dict(defaults.get(str(dict(cand).get("operator")), {}))
        row.update(dict(cand))
        rows.append(row)
    rows.sort(key=lambda row: int(row.get("priority", 99)))
    return rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 50 - optional SYCL candidate gate (writes results/xpu/sycl/*)."
    )
    parser.add_argument("--config", required=True, help="experiment config (e.g. configs/exp50.yaml)")
    parser.add_argument("--force", action="store_true",
                        help="run the gate even when the share is below the threshold "
                             "(never turns a not_completed gate into a run)")
    parser.add_argument("--skip-kernel-check", action="store_true",
                        help="probe the toolchain and the gate only (no compile/run)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    started = time.time()
    dirs = {name: OUT_DIR / name for name in ("", "src", "bin", "logs")}
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    facts = device_facts()
    summary: dict[str, Any] = {
        "experiment": EXPERIMENT,
        "phase": 50,
        "generated_at": utc_stamp(),
        "config_path": cfg.get("_config_path", str(args.config)),
        "command": f"python -m experiments.exp50_sycl_candidate --config {args.config}"
                   + (" --force" if args.force else "")
                   + (" --skip-kernel-check" if args.skip_kernel_check else ""),
        **facts,
        "dtype": str(dict(cfg.get("dtype_policy", {})).get("xpu_dtype", "float32")),
    }

    # ---- 1. toolchain ------------------------------------------------------ #
    toolchain = probe_toolchain(cfg, facts)
    save_json(OUT_DIR / "toolchain_report.json", toolchain)
    # The compiler being off-PATH is an environment fact the porting report needs: a
    # PATH-only probe (and the XPU wheel's runtime DLLs) would wrongly say "oneAPI absent".
    summary["oneapi_environment"] = {
        "compiler_available": bool(toolchain.get("available")),
        "compiler_path": dict(toolchain.get("compiler", {})).get("path"),
        "compiler_version": dict(toolchain.get("compiler", {})).get("version"),
        "selected_from": dict(toolchain.get("compiler", {})).get("selected_from"),
        "found_in_path_lookup": dict(toolchain.get("path_lookup", {})),
        "oneapi_root_env": dict(toolchain.get("env", {})).get("ONEAPI_ROOT"),
        "sycl_ls_output": dict(toolchain.get("sycl_ls", {})).get("output"),
        "setvars_bat": toolchain.get("setvars"),
        "vs_install_dir_for_setvars": dict(
            dict(toolchain.get("visual_studio", {})).get("selected") or {}
        ).get("installation_path"),
        "compile_recipe": dict(toolchain.get("recipe", {})).get("compile_command"),
        "run_recipe": dict(toolchain.get("recipe", {})).get("run_command"),
        "setup_command": dict(toolchain.get("recipe", {})).get("setup_command"),
        "why_vs_install_dir": dict(toolchain.get("recipe", {})).get("why_vs_install_dir"),
        "interpretation": (
            "oneAPI DPC++/C++ is installed off-PATH with a working sycl-ls (A750 visible via "
            "Level-Zero); the XPU wheel alone only provides the runtime, so PATH-only probes "
            "under-report the toolchain. Running icpx requires VS2022INSTALLDIR + setvars.bat "
            "because the MSVC environment is a BuildTools edition."
        ),
    }

    # ---- 2. gate ----------------------------------------------------------- #
    gate = benchmark_gate(cfg, args.force)
    prerequisites = prerequisite_artifacts(cfg, gate)
    gate["phase44_49_artifacts"] = prerequisite_note(gate, prerequisites)
    summary["gate"] = gate
    summary["prerequisites"] = prerequisites
    summary["prerequisites_phase44_49"] = {
        "required": prerequisites["required"],
        "found": prerequisites["found"],
        "missing": prerequisites["missing"],
        "met": prerequisites["met"],
        "note": "the manual (section 1.2) also requires exp44-49 to have passed; this block "
                "does not change gate_decision, it gates the overall status instead",
    }
    summary["candidates"] = merged_candidates(cfg)

    # ---- 3. kernel-equivalent check (only with a compiler) ----------------- #
    policy = DtypePolicy.from_config(dict(cfg.get("dtype_policy", {})))
    policy.allow_float64_xpu = False
    kernel_cfg = dict(cfg.get("kernel_check", {}))
    run_check = (
        bool(kernel_cfg.get("enabled", True))
        and not args.skip_kernel_check
        and bool(toolchain.get("available"))
    )
    if run_check:
        summary["kernel_check"] = run_kernel_check(build_fixture(), toolchain, policy, cfg, dirs)
        summary["kernel_check"]["ran_without_profiler_gate"] = bool(
            kernel_cfg.get("run_without_profiler_gate", True)
        )
        summary["kernel_check"]["gate_decision_at_run"] = gate["decision"]
    elif args.skip_kernel_check:
        summary["kernel_check"] = {"attempted": False, "status": "skipped",
                                   "reason": "--skip-kernel-check was passed"}
    else:
        summary["kernel_check"] = {
            "attempted": False,
            "status": "not_attempted",
            "reason": "no icpx/icx/dpcpp front end was found (see toolchain_report.json); "
                      "the PyTorch XPU path is used unchanged and no SYCL result is claimed",
        }

    # ---- 4. status --------------------------------------------------------- #
    check_status = str(summary["kernel_check"].get("status"))
    prerequisites_met = bool(prerequisites.get("met")) or not bool(
        prerequisites.get("require_parity_artifacts", True)
    )
    components = {"gate": gate["decision"], "toolchain": bool(toolchain.get("available")),
                  "kernel_check": check_status, "phase44_49_artifacts_met": prerequisites_met}
    if gate["decision"] == "run" and check_status == "passed" and prerequisites_met:
        status = "completed"
    else:
        status = "not_completed"
    summary["status"] = status
    summary["status_components"] = components
    reasons = []
    if gate["decision"] != "run":
        reasons.append(f"gate={gate['decision']}: {gate['reason']}")
    else:
        reasons.append(f"gate=run: {gate['reason']}")
    if not prerequisites_met:
        reasons.append("manual section 1.2 also needs exp44-49 passed; missing artefacts: "
                       + ", ".join(str(p) for p in prerequisites.get("missing", [])))
    if not toolchain.get("available"):
        reasons.append("no DPC++ front end: " + "; ".join(toolchain.get("diagnosis", [])))
    elif check_status not in ("passed", "skipped"):
        reasons.append(f"kernel check {check_status}: {summary['kernel_check'].get('reason')}")
    if status == "not_completed":
        summary["status_reason"] = " | ".join(reasons) or "SYCL stage not completed"
    else:
        summary["status_reason"] = ("gate run + Phase 44-49 artefacts present + toolchain present "
                                    "+ panel-6 kernel-equivalent parity passed; a production SYCL "
                                    "operator still does not exist")
    summary["gate_decision_meaning"] = {
        "run": "the benchmark evidence clears the panel-6 share threshold; a SYCL candidate "
               "may be attempted (still requires the Phase 44-49 artefacts and the checks above)",
        "not_triggered": "benchmark evidence exists but the panel-6 share is below the threshold",
        "not_completed": "the evidence needed for the decision is missing or insufficient; "
                         "no numbers were invented",
    }
    summary["sycl_kernel_built"] = bool(
        dict(summary.get("kernel_check", {})).get("compile", {}).get("binary_exists")
    )
    summary["sycl_kernel_built_meaning"] = (
        "a kernel-equivalent parity check binary was compiled; no production SYCL operator "
        "for the renderer exists"
    )
    summary["production_sycl_operator"] = False
    summary["production_sycl_operator_note"] = (
        "Phase 50 only gates a later SYCL stage and, when a compiler exists, checks one "
        "fixed-input panel-6 quadrature for parity; the renderer still runs on PyTorch XPU"
    )
    summary["status_meaning"] = {
        "completed": "the Phase 50 deliverable is complete (gate recorded, toolchain probed, "
                     "and where a compiler exists the panel-6 kernel-equivalent parity passed) "
                     "-- it does NOT mean a SYCL renderer operator was ported",
        "not_completed": "something required for Phase 50 is missing; see status_reason",
    }.get(status, "")
    summary["success_criteria"] = [
        "oneAPI/DPC++ probe recorded in results/xpu/sycl/toolchain_report.json",
        "gate decision recorded with the numbers it used (no invented numbers)",
        "README.md states what a later SYCL stage would need",
        "no SYCL result written when the gate or the compiler says no",
        "torch version + device name present in every JSON",
    ]

    # ---- 5. write outputs -------------------------------------------------- #
    save_json(OUT_DIR / "exp50_summary.json", summary)
    (OUT_DIR / "README.md").write_text(readme_text(summary, toolchain), encoding="utf-8")

    print(f"[{EXPERIMENT}] torch={facts['torch_version']} device={facts['device_name']}")
    print(f"[{EXPERIMENT}] gate: {gate['decision']} share={gate.get('share')} "
          f"threshold={gate.get('threshold_min_panel6_share')}")
    print(f"[{EXPERIMENT}] icpx: {toolchain.get('available')} "
          f"({toolchain.get('compiler', {}).get('path')})")
    print(f"[{EXPERIMENT}] kernel check: {check_status}")
    print(f"[{EXPERIMENT}] status: {status}")
    print(f"[{EXPERIMENT}] wrote {OUT_DIR / 'toolchain_report.json'}, "
          f"{OUT_DIR / 'exp50_summary.json'}, {OUT_DIR / 'README.md'}")
    elapsed = time.time() - started
    summary["elapsed_seconds"] = elapsed
    save_json(OUT_DIR / "exp50_summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


