"""Configuration loading, seeding, result I/O and environment capture."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results"
RAW = RESULTS / "raw"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
LOGS = RESULTS / "logs"
CONFIGS = PROJECT_ROOT / "configs"


# --------------------------------------------------------------------------- #
def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    if path.suffix in (".yaml", ".yml"):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    elif path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"unsupported config suffix {path.suffix}")
    if not isinstance(data, dict):
        raise ValueError("config root must be a mapping")
    data["_config_path"] = str(path)
    return data


def set_seed(seed: int) -> np.random.Generator:
    np.random.seed(int(seed))
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    try:
        import torch

        torch.manual_seed(int(seed))
    except Exception:  # pragma: no cover - torch is a hard dependency in practice
        pass
    return np.random.default_rng(int(seed))


def get_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


# --------------------------------------------------------------------------- #
def save_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return path


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)}")


def write_table(rows: Sequence[dict[str, Any]] | pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if path.suffix == ".csv":
        df.to_csv(path, index=False)
    elif path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif path.suffix == ".json":
        path.write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
    else:
        raise ValueError(f"unsupported table suffix {path.suffix}")
    return path


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"unsupported table suffix {path.suffix}")


# --------------------------------------------------------------------------- #
def git_commit(path: str | Path = PROJECT_ROOT) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def env_info(config: dict[str, Any] | None = None) -> dict[str, Any]:
    import scipy

    info = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "git_commit": git_commit(),
        "config": config,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
    except Exception:
        info["torch"] = None
    try:
        import matplotlib

        info["matplotlib"] = matplotlib.__version__
    except Exception:
        info["matplotlib"] = None
    return info


# --------------------------------------------------------------------------- #
@dataclass
class RunContext:
    """One experiment run: owns the output paths, config snapshot and log."""

    experiment: str
    config: dict[str, Any]
    run_id: str
    seed: int = 0

    def __post_init__(self) -> None:
        self.started = time.time()
        self.paths = {
            "raw": RAW / self.experiment,
            "tables": TABLES / self.experiment,
            "figures": FIGURES / self.experiment,
            "logs": LOGS / self.experiment,
        }
        for p in self.paths.values():
            p.mkdir(parents=True, exist_ok=True)
        self.log_lines: list[str] = []

    def path(self, kind: str, name: str) -> Path:
        return self.paths[kind] / name

    def log(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        self.log_lines.append(line)
        print(line, flush=True)

    def save_config(self) -> Path:
        payload = {
            "experiment": self.experiment,
            "run_id": self.run_id,
            "seed": self.seed,
            "environment": env_info(),
            "config": self.config,
        }
        return save_json(self.path("logs", "config_and_env.json"), payload)

    def finish(self, summary: dict[str, Any]) -> Path:
        elapsed = time.time() - self.started
        summary = {**summary, "elapsed_seconds": elapsed}
        save_json(self.path("logs", "summary.json"), summary)
        (self.path("logs", "run.log")).write_text("\n".join(self.log_lines), encoding="utf-8")
        return self.path("logs", "summary.json")
