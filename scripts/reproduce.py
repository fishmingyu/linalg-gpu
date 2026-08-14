#!/usr/bin/env python3
"""Run the curated smoke or public benchmark workflows."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = ("qr", "eigh", "cholesky")


def python_for(project: str) -> str:
    path = ROOT / project / ".venv/bin/python"
    if not path.is_file():
        raise SystemExit(f"missing {path.relative_to(ROOT)}; run `make setup` first")
    return str(path)


def run(project: str, args: list[str], *, pythonpath: bool = False) -> None:
    env = os.environ.copy()
    env["PATH"] = f"{ROOT / project / '.venv/bin'}:{env.get('PATH', '')}"
    if pythonpath:
        env["PYTHONPATH"] = str(ROOT / project)
    command = [python_for(project), *args]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT / project, env=env, check=True)


def smoke(selected: set[str]) -> None:
    if "qr" in selected:
        run("qr", ["benchmark.py", "--mode", "test", "--case", "20,32,1,dense,43214"])
    if "eigh" in selected:
        run(
            "eigh",
            [
                "benchmarks/bench_eigh.py",
                "--suite",
                "smoke-tests",
                "--mode",
                "test",
                "--continue-on-error",
            ],
            pythonpath=True,
        )
    if "cholesky" in selected:
        run("cholesky", ["smoke.py"])


def public(selected: set[str], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if "qr" in selected:
        run(
            "qr",
            [
                "benchmark.py",
                "--mode",
                "benchmark",
                "--max-repeats",
                "20",
                "--json-out",
                str(output / "qr-public.json"),
            ],
        )
    if "eigh" in selected:
        run(
            "eigh",
            [
                "benchmarks/bench_eigh.py",
                "--suite",
                "official-benchmarks",
                "--mode",
                "benchmark",
                "--leaderboard-prewarm",
                "--max-repeats",
                "20",
                "--json-out",
                str(output / "eigh-public.json"),
                "--continue-on-error",
            ],
            pythonpath=True,
        )
        run(
            "eigh",
            [
                "benchmarks/bench_eigh.py",
                "--suite",
                "official-tests",
                "--mode",
                "test",
                "--json-out",
                str(output / "eigh-correctness.json"),
                "--continue-on-error",
            ],
            pythonpath=True,
        )
    if "cholesky" in selected:
        run(
            "cholesky",
            [
                "run_official.py",
                "--bench",
                "--repeats",
                "200",
                "--no-recheck",
                "--json-out",
                str(output / "cholesky-public-local.json"),
            ],
        )
        run(
            "cholesky",
            [
                "run_official.py",
                "--correctness",
                "--json-out",
                str(output / "cholesky-correctness-local.json"),
            ],
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "public"))
    parser.add_argument("--algorithm", action="append", choices=ALGORITHMS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / ".build/reproduction")
    args = parser.parse_args()
    selected = set(args.algorithm or ALGORITHMS)
    if args.mode == "smoke":
        smoke(selected)
    else:
        public(selected, args.output_dir)


if __name__ == "__main__":
    main()
