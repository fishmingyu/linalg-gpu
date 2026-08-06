#!/usr/bin/env python3
"""Create reproducible, isolated environments for every implementation."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON_VERSION = "3.12.13"
PROJECTS = ("qr", "eigh", "cholesky")


def run(command: list[str], env: dict[str, str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("projects", nargs="*", choices=PROJECTS)
    args = parser.parse_args()
    selected = args.projects or list(PROJECTS)
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv is required: https://docs.astral.sh/uv/")

    env = os.environ.copy()
    env["UV_CACHE_DIR"] = str(ROOT / ".uv-cache")
    env["UV_PYTHON_INSTALL_DIR"] = str(ROOT / ".python")
    run(
        [
            uv,
            "python",
            "install",
            PYTHON_VERSION,
            "--install-dir",
            env["UV_PYTHON_INSTALL_DIR"],
        ],
        env,
    )
    interpreter = subprocess.check_output(
        [uv, "python", "find", PYTHON_VERSION, "--managed-python"],
        cwd=ROOT,
        env=env,
        text=True,
    ).strip()
    header_probe = subprocess.check_output(
        [interpreter, "-c", "import sysconfig; print(sysconfig.get_path('include'))"],
        text=True,
    ).strip()
    header = Path(header_probe) / "Python.h"
    if not header.is_file():
        raise SystemExit(f"managed Python is missing required header: {header}")
    for project in selected:
        run([uv, "sync", "--project", str(ROOT / project), "--python", interpreter], env)
    print(f"PASS: environments ready with {interpreter}")


if __name__ == "__main__":
    main()
