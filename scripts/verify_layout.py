#!/usr/bin/env python3
"""Validate the single-repository recap layout without importing GPU packages."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "Pages entrypoint": ROOT / "index.html",
    "Pages static marker": ROOT / ".nojekyll",
    "QR production artifact": ROOT / "qr/submission.py",
    "Eigh production artifact": ROOT / "eigh/submission.py",
    "Eigh harness": ROOT / "eigh/benchmarks/bench_eigh.py",
    "Cholesky production artifact": ROOT / "cholesky/submission.py",
    "Cholesky reference contract": ROOT / "cholesky/task.py",
    "Demo": ROOT / "demo/index.html",
    "Demo cover": ROOT / "demo/factor-art.js",
    "Demo mark": ROOT / "demo/mark.svg",
    "Demo layout": ROOT / "demo/style.css",
    "Demo lesson styles": ROOT / "demo/lessons.css",
    "Demo tutorial": ROOT / "demo/app.js",
    "Demo worked examples": ROOT / "demo/matrix-states.js",
    "Demo kernel explorer": ROOT / "demo/kernel-microscopes.js",
    "Trace schema": ROOT / "demo/trace-schema.json",
    "Reproduction guide": ROOT / "REPRODUCING.md",
    "Provenance ledger": ROOT / "PROVENANCE.md",
    "Citation metadata": ROOT / "CITATION.cff",
    "MIT license": ROOT / "LICENSE",
    "Third-party notices": ROOT / "THIRD_PARTY_NOTICES.md",
    "QR evidence": ROOT / "results/gb200/qr-public.json",
    "Eigh evidence": ROOT / "results/gb200/eigh-public.json",
    "Eigh correctness": ROOT / "results/gb200/eigh-correctness.json",
    "Cholesky evidence": ROOT / "results/gb200/cholesky-public-local.json",
    "Cholesky correctness": ROOT / "results/gb200/cholesky-correctness-local.json",
    "GPU MODE online snapshot": ROOT / "results/gb200/gpumode-online-snapshot.json",
}
FORBIDDEN_DIRECTORIES = ("linalg", "visualizer", "demos", "production")
PAGES_SOURCES = (
    ROOT / "index.html",
    ROOT / "demo/index.html",
    *sorted((ROOT / "demo").glob("*.js")),
    *sorted((ROOT / "demo").glob("*.css")),
)
ROOT_RELATIVE_PATTERNS = (
    re.compile(r'\b(?:src|href)=["\']/'),
    re.compile(r'\bfetch\(\s*[`"\']/'),
    re.compile(r'\burl\(\s*["\']?/'),
)


def system_report() -> None:
    for project in ("qr", "eigh", "cholesky"):
        interpreter = ROOT / project / ".venv/bin/python"
        if not interpreter.is_file():
            print(f"{project} Python: environment not created; run `make setup`")
            continue
        completed = subprocess.run(
            [
                str(interpreter),
                "-c",
                "import pathlib, sysconfig; "
                "print(pathlib.Path(sysconfig.get_path('include')) / 'Python.h')",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        header = Path(completed.stdout.strip())
        status = (
            "present"
            if completed.returncode == 0 and header.is_file()
            else "MISSING"
        )
        print(f"{project} Python C headers: {status} ({header})")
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
    forbidden = [name for name in FORBIDDEN_DIRECTORIES if (ROOT / name).exists()]
    source_dirs = (ROOT / "qr", ROOT / "eigh", ROOT / "cholesky")
    nested = [path for directory in source_dirs for path in directory.rglob(".git")]
    root_relative = [
        (path, lineno)
        for path in PAGES_SOURCES
        if path.is_file()
        for lineno, line in enumerate(path.read_text().splitlines(), 1)
        if any(pattern.search(line) for pattern in ROOT_RELATIVE_PATTERNS)
    ]
    if missing or nested or forbidden or root_relative:
        for name in missing:
            print(f"MISSING: {name}")
        for name in forbidden:
            print(f"FORBIDDEN WRAPPER/LEGACY DIRECTORY: {name}")
        for path in nested:
            print(f"NESTED GIT: {path.relative_to(ROOT)}")
        for path, lineno in root_relative:
            print(f"PAGES ROOT-RELATIVE URL: {path.relative_to(ROOT)}:{lineno}")
        raise SystemExit(1)
    print(
        f"PASS: {len(EXPECTED)} recap entrypoints present; "
        "no nested repositories or Pages root-relative URLs"
    )
    if args.system:
        system_report()


if __name__ == "__main__":
    main()
