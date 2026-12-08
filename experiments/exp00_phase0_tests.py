"""Phase 0: run the numerical checks and the unit tests, write the log JSON."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eggs_proto import phase0_checks  # noqa: E402
from eggs_proto.io_utils import LOGS, env_info, save_json  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-pytest", action="store_true")
    args = parser.parse_args(argv)

    started = time.time()
    results = phase0_checks.run_all()

    pytest_info: dict[str, object] = {}
    if not args.skip_pytest:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--tb=line",
                "tests",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        pytest_info = {
            "returncode": proc.returncode,
            "passed": proc.returncode == 0,
            "tail": "\n".join((proc.stdout or proc.stderr or "").strip().splitlines()[-25:]),
        }
    LOGS.mkdir(parents=True, exist_ok=True)
    payload = {
        "phase": 0,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": time.time() - started,
        "checks": results["checks"],
        "all_checks_passed": results["all_passed"],
        "pytest": pytest_info,
        "thresholds": {
            "integral_abs_error": phase0_checks.INTEGRAL_TOL,
            "gradient_cosine": phase0_checks.GRADIENT_COS_TOL,
            "oracle_vs_reference": phase0_checks.ORACLE_TOL,
        },
        "environment": env_info(),
    }
    path = save_json(LOGS / "phase0_tests.json", payload)
    print(f"phase 0 checks all passed: {results['all_passed']}")
    print(f"pytest passed: {pytest_info.get('passed')}")
    print(f"written: {path}")
    summary = {
        "check": {name: value.get("passed", False) for name, value in results["checks"].items()},
        "pytest_passed": pytest_info.get("passed"),
    }
    ok = bool(results["all_passed"]) and bool(pytest_info.get("passed", True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
