"""Reproduce the final model runs and report artifacts."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = Path(
    os.environ.get("PROJECT_RESULTS_ROOT", str(ROOT / "results-final-v2"))
)


def _run(*arguments: str) -> None:
    environment = os.environ.copy()
    environment["PROJECT_RESULTS_ROOT"] = str(RESULTS_ROOT)
    subprocess.run(
        [sys.executable, *arguments],
        cwd=ROOT,
        env=environment,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run the bounded final configuration.")
    args = parser.parse_args()
    if not args.quick:
        parser.error("Use --quick to run the bounded final configuration.")
    _run(
        "unicauca_reproduction.py",
        "--per-class-cap", "200", "--epochs", "12",
    )
    _run("cross_dataset_runs.py")
    _run("cross_dataset_xgb.py")
    _run("generate_final_reports.py")
    _run("diagnose_unicauca.py")
    _run("explainability_v2.py")
    _run("write_v2_summary.py")
    _run("-m", "unittest", "discover", "-s", "tests", "-v")
    _run("-m", "compileall", "-q", ".")


if __name__ == "__main__":
    main()