#!/usr/bin/env python3
"""Emit machine and per-project package metadata as JSON."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def command(args: list[str]) -> str:
    if shutil.which(args[0]) is None:
        return ""
    result = subprocess.run(
        args, cwd=ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip()


def first_line(args: list[str]) -> str:
    output = command(args)
    return output.splitlines()[0] if output else ""


def project_versions(project: str) -> dict[str, object]:
    python = ROOT / project / ".venv/bin/python"
    if not python.is_file():
        return {"available": False}
    snippet = """import json
try:
 import torch
except Exception:
 torch = None
try:
 import triton
except Exception:
 triton = None
print(json.dumps({
 'available': True,
 'python': __import__('platform').python_version(),
 'torch': getattr(torch, '__version__', None),
 'torch_cuda': getattr(getattr(torch, 'version', None), 'cuda', None),
 'triton': getattr(triton, '__version__', None),
}))
"""
    return json.loads(subprocess.check_output([str(python), "-c", snippet], text=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = {
        "schema_version": 1,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "repository_commit": command(["git", "rev-parse", "HEAD"]),
        "repository_dirty": bool(command(["git", "status", "--porcelain"])),
        "host": {"platform": platform.platform(), "machine": platform.machine()},
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpus": command(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ]
        ).splitlines(),
        "tools": {
            "uv": command(["uv", "--version"]),
            "compiler": first_line(["cc", "--version"]),
            "nvidia_smi": first_line(["nvidia-smi", "--version"]),
        },
        "projects": {
            name: project_versions(name) for name in ("qr", "eigh", "cholesky")
        },
    }
    rendered = json.dumps(payload, indent=2) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(args.output)


if __name__ == "__main__":
    main()
