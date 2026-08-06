#!/usr/bin/env python3
"""Validate the single-repository recap layout without importing GPU packages."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sysconfig
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "QR production artifact": ROOT / "qr/submission.py",
    "Eigh production artifact": ROOT / "eigh/submission.py",
    "Eigh readable source": ROOT / "eigh/src/submission_parts/90_precompile_and_dispatch.py",
    "Cholesky production artifact": ROOT / "cholesky/submission.py",
    "Visualizer": ROOT / "visualizer/index.html",
    "Trace schema": ROOT / "demos/trace-schema.json",
}


def system_report() -> None:
    include_dir = Path(sysconfig.get_path("include") or "")
    header = include_dir / "Python.h"
    if header.is_file():
        print(f"Python C headers: {header}")
    else:
        print(
            f"Python C headers: MISSING ({header}); "
            "Triton first-launch compilation will fail"
        )
    tool = shutil.which("nvidia-smi")
    if tool is None:
        print("GPU: nvidia-smi not found")
        return
    completed = subprocess.run(
        [tool, "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        print("GPU: nvidia-smi returned an error")
        return
    for index, line in enumerate(filter(None, completed.stdout.splitlines())):
        print(f"GPU {index}: {line}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", action="store_true", help="also report visible GPUs")
    args = parser.parse_args()
    missing = [name for name, path in EXPECTED.items() if not path.is_file()]
    source_dirs = (ROOT / "qr", ROOT / "eigh", ROOT / "cholesky")
    nested = [path for directory in source_dirs for path in directory.rglob(".git")]
    if missing or nested:
        for name in missing:
            print(f"MISSING: {name}")
        for path in nested:
            print(f"NESTED GIT: {path.relative_to(ROOT)}")
        raise SystemExit(1)
    print(f"PASS: {len(EXPECTED)} recap entrypoints present; no nested repositories")
    if args.system:
        system_report()


if __name__ == "__main__":
    main()
